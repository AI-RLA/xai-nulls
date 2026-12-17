#!/bin/bash
#SBATCH --job-name=xai-bracol
#SBATCH --account=f_rla
#SBATCH --partition=compute
#SBATCH --gres=gpu:ampere40:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --signal=B:TERM@120
#SBATCH --output=logs/bracol_%j.out
#SBATCH --error=logs/bracol_%j.err

# BRACOL: train, explain, score, null maps. Its leaves carry a three-class mask (background /
# leaf / symptom), so off-the-plant and off-the-lesion can be scored on the same images and model.
#
# Prerequisite (CPU):  python src/build_bracol.py   (see that file for acquisition - use the
# authors' Drive mirror, NOT Mendeley, whose archive is truncated)
#
# ResNet50; bracol_vit.sbatch runs ViT-B/16 with the same hyperparameters (40 epochs).

DATASET=bracol
ARCH=resnet50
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

# Trains unless the checkpoint exists, then explains and scores.
if [[ -f data/checkpoints/${DATASET}_${ARCH}.pt ]]; then
    echo "== $DATASET/$ARCH (checkpoint exists, resuming at explain)"
else
    echo "== train: $DATASET/$ARCH"
    run src/train.py --dataset "$DATASET" --arch "$ARCH" --epochs 40 --batch-size 32
fi

# The test split is ~250 images, so n-eval is the whole of it rather than 500.
echo "== explain: $DATASET/$ARCH"
run src/explain.py --dataset "$DATASET" --arch "$ARCH" --n-eval 250 --ig-chunk 8

echo "== evaluate: $DATASET/$ARCH"
run src/evaluate_faithfulness.py --dataset "$DATASET" --arch "$ARCH" \
    --batch-size 16 --ig-chunk 2 --perturbations-per-eval 16

echo "== null maps: $DATASET/$ARCH"
run src/explain.py --dataset "$DATASET" --arch "$ARCH" --n-eval 250 --methods "$NULLS" --tag nulls --ig-chunk 8
run src/evaluate_faithfulness.py --dataset "$DATASET" --arch "$ARCH" --methods "$NULLS" \
    --tag nulls --batch-size 16 --ig-chunk 2 --perturbations-per-eval 16

echo "== repeat run for drift"
run src/evaluate_faithfulness.py --dataset "$DATASET" --arch "$ARCH" --out-tag rep \
    --batch-size 16 --ig-chunk 2 --perturbations-per-eval 16

echo "bracol complete"
