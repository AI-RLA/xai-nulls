#!/bin/bash
#SBATCH --job-name=xai-nodc
#SBATCH --account=f_rla
#SBATCH --partition=compute
#SBATCH --gres=gpu:1g.20gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --signal=B:TERM@120
#SBATCH --output=logs/nodc_%j.out
#SBATCH --error=logs/nodc_%j.err

# Stability check: does any verdict on BRACOL/ViT-B/16 or CarrotWeeds/ViT-B/16 depend on
# vit_gradcam's all-zero maps? Scores the repaired arm (vit_gradcam_nodc, maps in
# results/explanations/<dataset>_vit_b16_nodc/) on all eighteen metrics with the same scorers and
# settings, then re-decides every cell with the repaired arm in vit_gradcam's place.
#
# Every step writes a `nodc`-tagged file under results/controls/ or results/partial/, and
# verdict_table.py --swap writes results/metric_verdicts_nodc.csv. The null maps are unchanged,
# including dataset_mean, which stays built from the shipped vit_gradcam maps - the swap changes
# one real arm and nothing else.
#
# Only localisation is re-run over every arm, because its screen() drops an image for all arms when
# any one arm's map is degenerate there; the 1g.20gb slice and ig-chunk 2 are evaluate.sbatch's.
# Order is cheapest first so a wiring error surfaces in minutes, not after the MPRT sweep.
#
# The dataset is the first argument, default bracol. The paper needs both runs:
#     sbatch src/slurm/nodc.sbatch                # BRACOL
#     sbatch src/slurm/nodc.sbatch carrotweeds
# If results/explanations/<dataset>_vit_b16_nodc/ does not exist yet the repaired maps are
# generated first (explain.py --methods vit_gradcam_nodc --tag nodc).
# verdict_table.py --swap re-decides every combo that has a _nodc directory, so after both runs
# results/metric_verdicts_nodc.csv carries both BRACOL and CarrotWeeds rows.

DATASET=${1:-bracol}
ARCH=vit_b16
ARM=vit_gradcam_nodc
TAG=nodc

cd "$SLURM_SUBMIT_DIR"
unset LD_LIBRARY_PATH  # keep system CUDA from shadowing the venv's bundled cu124 libs
source .venv/bin/activate

PY_PID=""
trap 'echo "[SLURM] TERM received -> forwarding to python (pid $PY_PID)"; kill -TERM "$PY_PID" 2>/dev/null' TERM

run() {
    echo "+ python $*" >&2
    python "$@" &
    PY_PID=$!
    wait "$PY_PID"
    local rc=$?
    [[ $rc -gt 128 ]] && { wait "$PY_PID"; rc=$?; }
    [[ $rc -eq 0 ]] || { echo "[FAIL] exit $rc: python $*" >&2; exit $rc; }
}

if [[ ! -f "results/explanations/${DATASET}_${ARCH}_${TAG}/attr_${ARM}.npy" ]]; then
    echo "== repaired maps missing: explain $ARM -> results/explanations/${DATASET}_${ARCH}_${TAG}/"
    run src/explain.py --dataset "$DATASET" --arch "$ARCH" --n-eval 500 --methods "$ARM" --tag "$TAG"
fi

echo "== complexity (CPU, seconds)"
run src/experiment_quantus_coverage.py --dataset "$DATASET" --arch "$ARCH" \
    --category complexity --methods "$ARM" --tag "$TAG"
echo "== axiomatic"
run src/experiment_quantus_coverage.py --dataset "$DATASET" --arch "$ARCH" \
    --category axiomatic --methods "$ARM" --tag "$TAG" --ig-chunk 2 --perturbations-per-eval 16
echo "== faithfulness, robustness, sparseness"
run src/evaluate_faithfulness.py --dataset "$DATASET" --arch "$ARCH" --methods "$ARM" \
    --tag "$TAG" --batch-size 16 --ig-chunk 2 --perturbations-per-eval 16
echo "== randomisation"
run src/experiment_quantus_coverage.py --dataset "$DATASET" --arch "$ARCH" \
    --category randomisation --methods "$ARM" --tag "$TAG" --ig-chunk 2 --perturbations-per-eval 16
echo "== localisation, every arm, $ARM in place of vit_gradcam"
run -W ignore src/experiment_quantus_localisation.py --dataset "$DATASET" --arch "$ARCH" \
    --tag "$TAG" --workers "${SLURM_CPUS_PER_TASK:-8}" --validate
echo "== verdicts, published vs swapped"
run src/verdict_table.py --swap "$TAG"

echo "nodc complete"
