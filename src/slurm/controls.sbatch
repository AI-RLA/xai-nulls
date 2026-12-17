#!/bin/bash
#SBATCH --job-name=xai-controls
#SBATCH --account=f_rla
#SBATCH --partition=compute
#SBATCH --gres=gpu:1g.20gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --array=0-11
#SBATCH --signal=B:TERM@120
#SBATCH --output=logs/controls_%A_%a.out
#SBATCH --error=logs/controls_%A_%a.err

# Control runs. Same MIG-slice sizing as evaluate.sbatch (see its measured memory table):
# 1g.20gb with --ig-chunk 2, because MaxSensitivity re-runs the explainer and is the only
# metric that can OOM a slice.
#
# Every task writes under a --tag/--out-tag into results/controls/.
#
#   0-3    content-free baselines (random_uniform, centred_gaussian) on all 5 metrics
#   4-7    band-limited (@bl7) variants: are the faithfulness rankings resolution-driven?
#   8-11   re-score the real methods with per-image output, for bootstrap CIs

# Every array task gets its index from Slurm; without Slurm, use src/slurm/run_local.sh.
: "${SLURM_ARRAY_TASK_ID:?is unset - submit with sbatch, or run without Slurm via src/slurm/run_local.sh}"

COMBOS=("plantvillage resnet50" "plantvillage vit_b16" "deepweeds resnet50" "deepweeds vit_b16")
CNN_BL="gradcam@bl7,integrated_gradients@bl7,kernelshap@bl7,lime@bl7"
VIT_BL="attention_rollout@bl7,vit_gradcam@bl7,integrated_gradients@bl7,kernelshap@bl7,lime@bl7"
BASELINES="random_uniform,centred_gaussian"

cd "$SLURM_SUBMIT_DIR"
unset LD_LIBRARY_PATH  # keep system CUDA from shadowing the venv's bundled cu124 libs
source .venv/bin/activate

# Forward the pre-walltime SIGTERM to whichever python is running, then block on its cleanup.
# A foreground child would delay trap handling until it exited, hence background + wait.
PY_PID=""
trap 'echo "[SLURM] TERM received -> forwarding to python (pid $PY_PID)"; kill -TERM "$PY_PID" 2>/dev/null' TERM

run() {
    echo "+ python $*" >&2
    python "$@" &
    PY_PID=$!
    wait "$PY_PID"
    local rc=$?
    if [[ $rc -gt 128 ]]; then
        wait "$PY_PID"   # let the handler finish freeing the GPU
        rc=$?
    fi
    [[ $rc -eq 0 ]] || { echo "[FAIL] exit $rc: python $*" >&2; exit $rc; }
}

TASK=$SLURM_ARRAY_TASK_ID
EVAL_KNOBS="--batch-size 16 --ig-chunk 2 --perturbations-per-eval 16"

if (( TASK <= 3 )); then
    read -r DATASET ARCH <<< "${COMBOS[$TASK]}"
    echo "== content-free baselines: $DATASET/$ARCH"
    run src/explain.py --dataset "$DATASET" --arch "$ARCH" --n-eval 500 \
        --methods "$BASELINES" --tag baselines
    run src/evaluate_faithfulness.py --dataset "$DATASET" --arch "$ARCH" \
        --methods "$BASELINES" --tag baselines $EVAL_KNOBS

elif (( TASK <= 7 )); then
    read -r DATASET ARCH <<< "${COMBOS[$TASK - 4]}"
    [[ $ARCH == resnet50 ]] && BL=$CNN_BL || BL=$VIT_BL
    echo "== band-limited faithfulness: $DATASET/$ARCH"
    # Derived from the stored attributions, so no attribution is recomputed here.
    run src/explain.py --dataset "$DATASET" --arch "$ARCH" --methods "$BL" --tag bl7
    run src/evaluate_faithfulness.py --dataset "$DATASET" --arch "$ARCH" \
        --methods "$BL" --tag bl7 $EVAL_KNOBS

else
    read -r DATASET ARCH <<< "${COMBOS[$TASK - 8]}"
    echo "== per-image scores for bootstrap CIs: $DATASET/$ARCH"
    # --out-tag only: reads the stored attributions, writes to results/controls/.
    run src/evaluate_faithfulness.py --dataset "$DATASET" --arch "$ARCH" \
        --out-tag ci $EVAL_KNOBS
fi

echo "task $TASK complete"
