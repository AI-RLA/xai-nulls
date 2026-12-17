#!/bin/bash
#SBATCH --job-name=xai-seeds
#SBATCH --account=f_rla
#SBATCH --partition=compute
#SBATCH --gres=gpu:ampere40:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --array=0-7%4
#SBATCH --signal=B:TERM@120
#SBATCH --output=logs/seeds_%A_%a.out
#SBATCH --error=logs/seeds_%A_%a.err

# Seeds 43 and 44 for the four PlantVillage/DeepWeeds models (seed 42 is the main run): train if
# the checkpoint is missing, then explain and score the real methods. %4 caps concurrency; the
# DeepWeeds training runs are the long pole (~5 h each).
#
# Every path is suffixed: train.py --tag, explain.py --ckpt-tag/--tag, evaluate --ckpt-tag/--tag.
# train.py *refuses* a non-42 seed without --tag, so this cannot overwrite the seed-42
# checkpoints, attributions or scores.

# Every array task gets its index from Slurm; without Slurm, use src/slurm/run_local.sh.
: "${SLURM_ARRAY_TASK_ID:?is unset - submit with sbatch, or run without Slurm via src/slurm/run_local.sh}"

COMBOS=("plantvillage resnet50" "plantvillage vit_b16" "deepweeds resnet50" "deepweeds vit_b16")
SEEDS=(43 44)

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
read -r DATASET ARCH <<< "${COMBOS[$((TASK % 4))]}"
SEED=${SEEDS[$((TASK / 4))]}
TAG="s${SEED}"

# Trains (same recipe as train.sbatch) unless the checkpoint exists, which is then reused.
if [[ -f data/checkpoints/${DATASET}_${ARCH}_${TAG}.pt ]]; then
    echo "== seed $SEED: $DATASET/$ARCH -> tag $TAG (checkpoint exists, resuming at explain)"
else
    echo "== seed $SEED: train $DATASET/$ARCH -> tag $TAG"
    run src/train.py --dataset "$DATASET" --arch "$ARCH" --epochs 15 --batch-size 64 \
        --seed "$SEED" --tag "$TAG" --num-workers "${SLURM_CPUS_PER_TASK:-8}"
fi
run src/explain.py --dataset "$DATASET" --arch "$ARCH" --n-eval 500 \
    --ckpt-tag "$TAG" --tag "$TAG" --ig-chunk 8
run src/evaluate_faithfulness.py --dataset "$DATASET" --arch "$ARCH" \
    --ckpt-tag "$TAG" --tag "$TAG" --batch-size 16 --ig-chunk 2 --perturbations-per-eval 16

echo "task $TASK ($DATASET/$ARCH seed $SEED) complete"
