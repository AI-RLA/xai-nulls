#!/bin/bash
#SBATCH --job-name=xai-content-f
#SBATCH --account=f_rla
#SBATCH --partition=compute
#SBATCH --gres=gpu:1g.20gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --array=0-9
#SBATCH --signal=B:TERM@120
#SBATCH --output=logs/content_f_%A_%a.out
#SBATCH --error=logs/content_f_%A_%a.err

# The image-only null maps of content_nulls.sbatch (Sobel edges, excess green, each native and
# @bl7) scored on the faithfulness, robustness and Sparseness metrics, on all ten models.
# Same knobs as nulls.sbatch. Writes
# results/controls/faithfulness_{scores,per_image}_<combo>_content.csv.
# random_model is left out: Max-Sensitivity re-runs the explainer, which for a stored
# random-weights map would silently use the trained model.
#
#   ID=$(sbatch --parsable src/slurm/content_faithfulness.sbatch)
#   sbatch --dependency=afterok:$ID src/slurm/verdicts.sbatch content

# Every array task gets its index from Slurm; without Slurm, use src/slurm/run_local.sh.
: "${SLURM_ARRAY_TASK_ID:?is unset - submit with sbatch, or run without Slurm via src/slurm/run_local.sh}"

COMBOS=("plantvillage resnet50" "plantvillage vit_b16" "deepweeds resnet50" "deepweeds vit_b16" \
        "plantseg resnet50" "plantseg vit_b16" "bracol resnet50" "bracol vit_b16" \
        "carrotweeds resnet50" "carrotweeds vit_b16")
MAPS="sobel,excess_green,sobel@bl7,excess_green@bl7"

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

read -r DATASET ARCH <<< "${COMBOS[$SLURM_ARRAY_TASK_ID]}"
EVAL_KNOBS="--batch-size 16 --ig-chunk 2 --perturbations-per-eval 16"

echo "== image-only null maps on faithfulness: $DATASET/$ARCH"
run src/explain.py --dataset "$DATASET" --arch "$ARCH" --n-eval 100 --methods "$MAPS" --tag content
run src/evaluate_faithfulness.py --dataset "$DATASET" --arch "$ARCH" --methods "$MAPS" \
    --tag content $EVAL_KNOBS
echo "task $SLURM_ARRAY_TASK_ID complete"
