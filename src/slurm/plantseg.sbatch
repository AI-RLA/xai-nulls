#!/bin/bash
#SBATCH --job-name=xai-plantseg
#SBATCH --account=f_rla
#SBATCH --partition=compute
#SBATCH --gres=gpu:ampere80:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --array=0-1
#SBATCH --signal=B:TERM@120
#SBATCH --output=logs/plantseg_%A_%a.out
#SBATCH --error=logs/plantseg_%A_%a.err

# PlantSeg: train, explain, score, null maps. Its annotations mark the diseased region.
#
# Prerequisite (CPU, seconds):  python src/build_plantseg.py
#
# One array task per architecture, each running the whole chain, so the two run concurrently.
# A full card rather than a MIG slice: training is in here too, and the dataset is small enough
# (2,612 training images) that the whole chain is far cheaper than the PlantVillage equivalent.
# To run on the 40GB cards:  sbatch --gres=gpu:ampere40:1 src/slurm/plantseg.sbatch

# Every array task gets its index from Slurm; without Slurm, use src/slurm/run_local.sh.
: "${SLURM_ARRAY_TASK_ID:?is unset - submit with sbatch, or run without Slurm via src/slurm/run_local.sh}"

ARCHES=("resnet50" "vit_b16")
ARCH=${ARCHES[$SLURM_ARRAY_TASK_ID]}
DATASET=plantseg
NULLS="constant,centred_gaussian@s20,centred_gaussian@s40,centred_gaussian@s56,centred_gaussian@s70,centred_gaussian@s100,random_uniform,dataset_mean"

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

# 30 epochs rather than train.sbatch's 15: PlantSeg's 15 classes have ~170 training images each,
# against PlantVillage's thousands, so an epoch is a much smaller step.
echo "== train: $DATASET/$ARCH"
run src/train.py --dataset "$DATASET" --arch "$ARCH" --epochs 30 --batch-size 32

# 500 of the 754 test images, matching the other datasets' eval pool.
echo "== explain (real methods): $DATASET/$ARCH"
run src/explain.py --dataset "$DATASET" --arch "$ARCH" --n-eval 500

echo "== evaluate (real methods): $DATASET/$ARCH"
run src/evaluate_faithfulness.py --dataset "$DATASET" --arch "$ARCH"

echo "== null maps: $DATASET/$ARCH"
run src/explain.py --dataset "$DATASET" --arch "$ARCH" --n-eval 500 \
    --methods "$NULLS" --tag nulls
run src/evaluate_faithfulness.py --dataset "$DATASET" --arch "$ARCH" \
    --methods "$NULLS" --tag nulls

# Repeat scoring: three of five metrics are unseeded, so a single number is quotable only
# as +/- drift. The attributions are already on disk, so this only re-runs the metrics.
echo "== repeat run for drift"
run src/evaluate_faithfulness.py --dataset "$DATASET" --arch "$ARCH" --out-tag rep
run src/evaluate_faithfulness.py --dataset "$DATASET" --arch "$ARCH" \
    --methods "$NULLS" --tag nulls --out-tag nulls_rep

echo "task $SLURM_ARRAY_TASK_ID ($ARCH) complete"
