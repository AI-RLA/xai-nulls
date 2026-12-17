#!/bin/bash
#SBATCH --job-name=xai-train
#SBATCH --account=f_rla
#SBATCH --partition=compute
#SBATCH --gres=gpu:ampere80:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --array=0-3
#SBATCH --signal=B:TERM@120
#SBATCH --output=logs/train_%A_%a.out
#SBATCH --error=logs/train_%A_%a.err

# --gres above is the default (an 80GB A100). To run on the 40GB cards instead, override at
# submit time (CLI wins over #SBATCH):
#   sbatch --gres=gpu:ampere40:1 src/slurm/train.sbatch
# 40GB fits batch-size 64 for resnet50; drop to 32 for vit_b16 if it OOMs.

# Every array task gets its index from Slurm; without Slurm, use src/slurm/run_local.sh.
: "${SLURM_ARRAY_TASK_ID:?is unset - submit with sbatch, or run without Slurm via src/slurm/run_local.sh}"

# Array index -> (dataset, arch) combo
COMBOS=("plantvillage resnet50" "plantvillage vit_b16" "deepweeds resnet50" "deepweeds vit_b16")
read -r DATASET ARCH <<< "${COMBOS[$SLURM_ARRAY_TASK_ID]}"

cd "$SLURM_SUBMIT_DIR"
unset LD_LIBRARY_PATH  # avoid system /usr/local/cuda/lib64 shadowing the venv's bundled cu124 libs
source .venv/bin/activate

# --signal=B:TERM@120 sends SIGTERM to *this shell* 120s before the walltime; forward it
# so python can checkpoint, join its DataLoader workers and free GPU memory. A foreground
# child would block trap handling until it exited, hence the background + wait dance.
trap 'echo "[SLURM] TERM received -> forwarding to python (pid $PY_PID)"; kill -TERM "$PY_PID" 2>/dev/null' TERM

echo "Training $ARCH on $DATASET (array task $SLURM_ARRAY_TASK_ID)"
python src/train.py --dataset "$DATASET" --arch "$ARCH" --epochs 15 --batch-size 64 &
PY_PID=$!

wait "$PY_PID"   # returns >128 immediately if the trap fired
EXIT=$?
if [[ $EXIT -gt 128 ]]; then
    wait "$PY_PID"   # block until python's cleanup actually finishes
    EXIT=$?
fi
exit "$EXIT"
