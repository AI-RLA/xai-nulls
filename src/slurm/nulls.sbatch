#!/bin/bash
#SBATCH --job-name=xai-nulls
#SBATCH --account=f_rla
#SBATCH --partition=compute
#SBATCH --gres=gpu:1g.20gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --array=0-3
#SBATCH --signal=B:TERM@120
#SBATCH --output=logs/nulls_%A_%a.out
#SBATCH --error=logs/nulls_%A_%a.err

# The eight null maps: explain and score them on the four PlantVillage/DeepWeeds models; writes
# results/controls/*_nulls.csv. Same MIG sizing as evaluate.sbatch (1g.20gb, --ig-chunk 2).
# `centred_gaussian` equals `centred_gaussian@s56`.

# Every array task gets its index from Slurm; without Slurm, use src/slurm/run_local.sh.
: "${SLURM_ARRAY_TASK_ID:?is unset - submit with sbatch, or run without Slurm via src/slurm/run_local.sh}"

COMBOS=("plantvillage resnet50" "plantvillage vit_b16" "deepweeds resnet50" "deepweeds vit_b16")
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

read -r DATASET ARCH <<< "${COMBOS[$SLURM_ARRAY_TASK_ID]}"
EVAL_KNOBS="--batch-size 16 --ig-chunk 2 --perturbations-per-eval 16"

echo "== null maps: $DATASET/$ARCH"
run src/explain.py --dataset "$DATASET" --arch "$ARCH" --n-eval 500 \
    --methods "$NULLS" --tag nulls
run src/evaluate_faithfulness.py --dataset "$DATASET" --arch "$ARCH" \
    --methods "$NULLS" --tag nulls $EVAL_KNOBS

# Second scoring run: three metrics are unseeded, so this measures their drift. The
# attributions are already on disk; this re-scores them.
run src/evaluate_faithfulness.py --dataset "$DATASET" --arch "$ARCH" \
    --methods "$NULLS" --tag nulls --out-tag nulls_rep $EVAL_KNOBS

echo "task $SLURM_ARRAY_TASK_ID complete"
