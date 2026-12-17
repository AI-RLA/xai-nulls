#!/bin/bash
#SBATCH --job-name=xai-carrotweeds
#SBATCH --account=f_rla
#SBATCH --partition=compute
#SBATCH --gres=gpu:ampere80:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --array=0-1
#SBATCH --signal=B:TERM@120
#SBATCH --output=logs/carrotweeds_%A_%a.out
#SBATCH --error=logs/carrotweeds_%A_%a.err

# CarrotWeeds: train, explain, score, null maps. The object is not centred by construction and
# the ground truth is a bounding box rather than a pixel mask.
#
# CarrotWeeds is a detection dataset of top-down carrot-field photographs,
# cut into one padded square chip per annotated plant (src/build_carrotweeds.py): the box covers
# ~25% of the chip, neighbouring plants of other classes sit inside the window as distractors, and
# chips near the photograph's edge are shifted off-centre rather than padded. It is also the only
# weed dataset in the project with localisation ground truth - DeepWeeds has none - so the
# localisation verdicts stop being a disease-dataset-only statement.
#
# Prerequisites (CPU):  sbatch src/slurm/carrotweeds_build.sbatch data
#                       sbatch src/slurm/carrotweeds_build.sbatch build
#
# One array task per architecture, each running the whole chain, so the two run concurrently -
# the plantseg.sbatch pattern. Training is the long stage: ~12k training chips at batch size 64
# is DeepWeeds' size, and DeepWeeds trained at ~20 min/epoch here, I/O-bound on JPEG decoding.
# Hence 16 loader workers and a full card. 15 epochs at batch size 64 gives ~2.8k gradient steps,
# the DeepWeeds budget.
#
# To run on the 40GB cards:  sbatch --gres=gpu:ampere40:1 src/slurm/carrotweeds.sbatch
# (then add --ig-chunk 4 to the explain lines, as bracol_vit.sbatch does).

# Every array task gets its index from Slurm; without Slurm, use src/slurm/run_local.sh.
: "${SLURM_ARRAY_TASK_ID:?is unset - submit with sbatch, or run without Slurm via src/slurm/run_local.sh}"

ARCHES=("resnet50" "vit_b16")
ARCH=${ARCHES[$SLURM_ARRAY_TASK_ID]}
DATASET=carrotweeds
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

[[ -f results/carrotweeds_manifest.csv ]] || { echo "[FAIL] run carrotweeds_build.sbatch build first" >&2; exit 1; }

if [[ -f data/checkpoints/${DATASET}_${ARCH}.pt && -f results/train_${DATASET}_${ARCH}.json ]]; then
    echo "== train: checkpoint exists, skipping (delete it to retrain)"
else
    echo "== train: $DATASET/$ARCH"
    run src/train.py --dataset "$DATASET" --arch "$ARCH" --epochs 15 --batch-size 64 \
        --num-workers "${SLURM_CPUS_PER_TASK:-8}"
fi

# 500 of the test chips, matching the other datasets' eval pool. The test split is seed-permuted
# in datasets.load_dataset (EVAL_PERMUTED_DATASETS) so the first 500 span all five classes rather
# than the first class directory.
echo "== explain (real methods): $DATASET/$ARCH"
run src/explain.py --dataset "$DATASET" --arch "$ARCH" --n-eval 500

echo "== evaluate (real methods): $DATASET/$ARCH"
run src/evaluate_faithfulness.py --dataset "$DATASET" --arch "$ARCH"

echo "== null maps: $DATASET/$ARCH"
run src/explain.py --dataset "$DATASET" --arch "$ARCH" --n-eval 500 \
    --methods "$NULLS" --tag nulls
run src/evaluate_faithfulness.py --dataset "$DATASET" --arch "$ARCH" \
    --methods "$NULLS" --tag nulls

# Repeat scoring: three of five metrics are unseeded. admissibility.py reads the rep file for
# the real methods, so this is not optional.
echo "== repeat run for drift"
run src/evaluate_faithfulness.py --dataset "$DATASET" --arch "$ARCH" --out-tag rep
run src/evaluate_faithfulness.py --dataset "$DATASET" --arch "$ARCH" \
    --methods "$NULLS" --tag nulls --out-tag nulls_rep

echo "task $SLURM_ARRAY_TASK_ID ($ARCH) complete"
