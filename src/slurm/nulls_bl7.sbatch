#!/bin/bash
#SBATCH --job-name=xai-nullsbl7
#SBATCH --account=f_rla
#SBATCH --partition=compute
#SBATCH --gres=gpu:1g.20gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --array=0-5
#SBATCH --signal=B:TERM@120
#SBATCH --output=logs/nullsbl7_%A_%a.out
#SBATCH --error=logs/nullsbl7_%A_%a.err

# Null maps band-limited to a 7x7 grid, a resolution control: a Gaussian is smooth and
# Integrated Gradients is pixel-level, so part of a gap between them could be output resolution
# rather than content.
#
#   0-3   nulls@bl7 for PlantVillage/DeepWeeds
#   4-5   real methods and nulls @bl7 for PlantSeg
#
# Real @bl7 for tasks 0-3 comes from controls.sbatch tasks 4-7.
#
# Everything is derived from stored attributions where possible, so no real attribution is
# recomputed; the nulls are analytic. Cost is almost entirely the Quantus metrics.

# Every array task gets its index from Slurm; without Slurm, use src/slurm/run_local.sh.
: "${SLURM_ARRAY_TASK_ID:?is unset - submit with sbatch, or run without Slurm via src/slurm/run_local.sh}"

COMBOS=("plantvillage resnet50" "plantvillage vit_b16" "deepweeds resnet50" "deepweeds vit_b16" \
        "plantseg resnet50" "plantseg vit_b16")
CNN_BL="gradcam@bl7,integrated_gradients@bl7,kernelshap@bl7,lime@bl7"
VIT_BL="attention_rollout@bl7,vit_gradcam@bl7,integrated_gradients@bl7,kernelshap@bl7,lime@bl7"
NULLS_BL="constant@bl7,centred_gaussian@s20@bl7,centred_gaussian@s40@bl7,centred_gaussian@s56@bl7,centred_gaussian@s70@bl7,centred_gaussian@s100@bl7,random_uniform@bl7,dataset_mean@bl7"

cd "$SLURM_SUBMIT_DIR"
unset LD_LIBRARY_PATH
source .venv/bin/activate

PY_PID=""
trap 'echo "[SLURM] TERM received -> forwarding to python (pid $PY_PID)"; kill -TERM "$PY_PID" 2>/dev/null' TERM

run() {
    echo "+ python $*" >&2
    python "$@" &
    PY_PID=$!
    wait "$PY_PID"
    local rc=$?
    if [[ $rc -gt 128 ]]; then wait "$PY_PID"; rc=$?; fi
    [[ $rc -eq 0 ]] || { echo "[FAIL] exit $rc: python $*" >&2; exit $rc; }
}

TASK=$SLURM_ARRAY_TASK_ID
read -r DATASET ARCH <<< "${COMBOS[$TASK]}"
EVAL_KNOBS="--batch-size 16 --ig-chunk 2 --perturbations-per-eval 16"

if (( TASK >= 4 )); then
    [[ $ARCH == resnet50 ]] && BL=$CNN_BL || BL=$VIT_BL
    echo "== real methods @bl7: $DATASET/$ARCH"
    run src/explain.py --dataset "$DATASET" --arch "$ARCH" --methods "$BL" --tag bl7
    run src/evaluate_faithfulness.py --dataset "$DATASET" --arch "$ARCH" \
        --methods "$BL" --tag bl7 $EVAL_KNOBS
fi

echo "== null maps @bl7: $DATASET/$ARCH"
run src/explain.py --dataset "$DATASET" --arch "$ARCH" --n-eval 500 \
    --methods "$NULLS_BL" --tag nullsbl7
run src/evaluate_faithfulness.py --dataset "$DATASET" --arch "$ARCH" \
    --methods "$NULLS_BL" --tag nullsbl7 $EVAL_KNOBS

echo "task $TASK complete"
