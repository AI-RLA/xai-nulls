#!/bin/bash
#SBATCH --job-name=xai-bracolvit
#SBATCH --account=f_rla
#SBATCH --partition=compute
#SBATCH --gres=gpu:ampere40:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --signal=B:TERM@120
#SBATCH --output=logs/bracolvit_%j.out
#SBATCH --error=logs/bracolvit_%j.err

# BRACOL, ViT-B/16: train, explain, score, null maps.
#
# Hyperparameters as the BRACOL ResNet50 job (bracol.sbatch: 40 epochs, batch 32, lr 3e-4), so
# the two differ only in architecture.
#
# Prerequisite (CPU): python src/build_bracol.py

DATASET=bracol
ARCH=vit_b16
NULLS="constant,centred_gaussian@s20,centred_gaussian@s40,centred_gaussian@s56,centred_gaussian@s70,centred_gaussian@s100,random_uniform,dataset_mean"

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

echo "== train: $DATASET/$ARCH"
run src/train.py --dataset "$DATASET" --arch "$ARCH" --epochs 40 --batch-size 32

# The test split is 254 images, so n-eval is the whole of it rather than 500 - as in bracol.sbatch.
# --ig-chunk 4, not bracol.sbatch's 8: this is a full 40 GiB card rather than evaluate.sbatch's
# 19.5 GiB slice, but ViT-B/16 IG costs ~1.45x ResNet50 per chunk element (7900 vs 5436 MiB at
# chunk=2), so 8 would run the card to ~30 GiB for no wall-clock worth having.
echo "== explain: $DATASET/$ARCH"
run src/explain.py --dataset "$DATASET" --arch "$ARCH" --n-eval 250 --ig-chunk 4

echo "== evaluate: $DATASET/$ARCH"
run src/evaluate_faithfulness.py --dataset "$DATASET" --arch "$ARCH" \
    --batch-size 16 --ig-chunk 2 --perturbations-per-eval 16

echo "== null maps: $DATASET/$ARCH"
run src/explain.py --dataset "$DATASET" --arch "$ARCH" --n-eval 250 --methods "$NULLS" --tag nulls --ig-chunk 4
run src/evaluate_faithfulness.py --dataset "$DATASET" --arch "$ARCH" --methods "$NULLS" \
    --tag nulls --batch-size 16 --ig-chunk 2 --perturbations-per-eval 16

# Three metrics are unseeded, so a single run of this row is not quotable on its own. The repeat gives the row its own drift estimate
# rather than borrowing the ResNet50 arm's.
echo "== repeat run for drift"
run src/evaluate_faithfulness.py --dataset "$DATASET" --arch "$ARCH" --out-tag rep \
    --batch-size 16 --ig-chunk 2 --perturbations-per-eval 16

echo "bracol vit_b16 complete"
