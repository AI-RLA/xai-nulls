#!/bin/bash
#SBATCH --job-name=xai-repeats
#SBATCH --account=f_rla
#SBATCH --partition=compute
#SBATCH --gres=gpu:1g.20gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --array=0-19
# 0-19 = repeats 1 and 2 (k = 3 with the main run), the draws the paper uses.
#SBATCH --signal=B:TERM@120
#SBATCH --output=logs/repeats_%A_%a.out
#SBATCH --error=logs/repeats_%A_%a.err

# Repeat scoring of the faithfulness/robustness sweep: task = 10 * (repeat - 1) + combo, repeats
# 1 and 2, so k = 3 with the main run (tag `ci` / `rep` for real methods, `nulls` for the null
# maps). src/repeat_averaging.py averages the draws per image. Three metrics are unseeded
# (Faithfulness Correlation, Monotonicity, Max-Sensitivity); averaging k draws per image shrinks
# the metric's own noise by sqrt(k) and leaves the between-image variance untouched.
#
# Same commands as nulls.sbatch and evaluate.sbatch - same attributions, same images, same MIG
# knobs - only the output tag differs; output lands in results/controls/.
#
# Cost per task: real methods 0.5 h (ResNet50) to 2.3 h (ViT-B/16), nulls 0.7 to 1.7 h.

# Every array task gets its index from Slurm; without Slurm, use src/slurm/run_local.sh.
: "${SLURM_ARRAY_TASK_ID:?is unset - submit with sbatch, or run without Slurm via src/slurm/run_local.sh}"

COMBOS=("plantvillage resnet50" "plantvillage vit_b16" "deepweeds resnet50" "deepweeds vit_b16" \
        "plantseg resnet50" "plantseg vit_b16" "bracol resnet50" "bracol vit_b16" \
        "carrotweeds resnet50" "carrotweeds vit_b16")
NULLS="constant,centred_gaussian@s20,centred_gaussian@s40,centred_gaussian@s56,centred_gaussian@s70,centred_gaussian@s100,random_uniform,dataset_mean"

REP=$(( SLURM_ARRAY_TASK_ID / 10 + 1 ))
read -r DATASET ARCH <<< "${COMBOS[$(( SLURM_ARRAY_TASK_ID % 10 ))]}"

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
    if [[ $rc -gt 128 ]]; then
        wait "$PY_PID"   # let the handler finish freeing the GPU
        rc=$?
    fi
    [[ $rc -eq 0 ]] || { echo "[FAIL] exit $rc: python $*" >&2; exit $rc; }
}

EVAL_KNOBS="--batch-size 16 --ig-chunk 2 --perturbations-per-eval 16"

echo "== repeat $REP: $DATASET/$ARCH"
run src/evaluate_faithfulness.py --dataset "$DATASET" --arch "$ARCH" \
    --out-tag "k$REP" $EVAL_KNOBS
run src/evaluate_faithfulness.py --dataset "$DATASET" --arch "$ARCH" \
    --methods "$NULLS" --tag nulls --out-tag "nulls_k$REP" $EVAL_KNOBS
echo "task $SLURM_ARRAY_TASK_ID complete"
