#!/bin/bash
#SBATCH --job-name=xai-seeds-t
#SBATCH --account=f_rla
#SBATCH --partition=compute
#SBATCH --gres=gpu:ampere40:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --array=0-11%6
#SBATCH --signal=B:TERM@120
#SBATCH --output=logs/seeds_t_%A_%a.out
#SBATCH --error=logs/seeds_t_%A_%a.err

# Seed check with the data split held fixed.
#
# The s43/s44 models of PlantVillage, DeepWeeds and BRACOL (seeds.sbatch, seeds_nulltest.sbatch)
# are trained with `train.py --seed 43`, which also re-draws the seeded random_split of these three datasets.
# explain.py explains the seed-42 test pool, so ~70% of the images they are scored on are in their
# training set. PlantSeg and CarrotWeeds have fixed splits and are unaffected.
#
# This trains the six affected models again with --split-seed 42 (seed 43/44 then moves only the
# initialisation and batch order, as it does for PlantSeg and CarrotWeeds) under the tag t43/t44,
# and repeats the null-map test exactly as seeds_nulltest.sbatch does. The s43/s44 files stay
# untouched. Localisation afterwards, CPU only:
#   sbatch --dependency=afterok:<this job> --array=0-7 src/slurm/seeds_localisation.sbatch fixedsplit
# then src/seed_verdicts.py (takes t4x for these three datasets).

# Every array task gets its index from Slurm; without Slurm, use src/slurm/run_local.sh.
: "${SLURM_ARRAY_TASK_ID:?is unset - submit with sbatch, or run without Slurm via src/slurm/run_local.sh}"

COMBOS=("plantvillage resnet50" "plantvillage vit_b16" "deepweeds resnet50" "deepweeds vit_b16"
        "bracol resnet50" "bracol vit_b16")
SEEDS=(43 44)
NULLS="constant,centred_gaussian@s20,centred_gaussian@s40,centred_gaussian@s56,centred_gaussian@s70,centred_gaussian@s100,random_uniform,dataset_mean"
METRICS="faithfulness_correlation,pixel_flipping,monotonicity,sparseness"

cd "$SLURM_SUBMIT_DIR"
unset LD_LIBRARY_PATH
source .venv/bin/activate

PY_PID=""
trap 'echo "[SLURM] TERM received -> forwarding to python (pid $PY_PID)"; kill -TERM "$PY_PID" 2>/dev/null' TERM

run() {
    echo "+ python $*" >&2
    python -u "$@" &
    PY_PID=$!
    wait "$PY_PID"
    local rc=$?
    if [[ $rc -gt 128 ]]; then wait "$PY_PID"; rc=$?; fi
    [[ $rc -eq 0 ]] || { echo "[FAIL] exit $rc: python $*" >&2; exit $rc; }
}

TASK=$SLURM_ARRAY_TASK_ID
read -r DATASET ARCH <<< "${COMBOS[$((TASK % 6))]}"
SEED=${SEEDS[$((TASK / 6))]}
TAG="t${SEED}"
COMBO="${DATASET}_${ARCH}"

# Tab. 1 recipe, as in the seed-42 runs (results/train_<combo>.json).
case "$DATASET" in
    bracol)   EPOCHS=40; BS=32 ;;
    *)        EPOCHS=15; BS=64 ;;
esac

echo "== seed $SEED, split 42: $COMBO -> tag $TAG"
if [[ -f data/checkpoints/${COMBO}_${TAG}.pt && -f results/train_${COMBO}_${TAG}.json ]]; then
    echo "== train: checkpoint exists, skipping"
else
    run src/train.py --dataset "$DATASET" --arch "$ARCH" --epochs "$EPOCHS" --batch-size "$BS" \
        --seed "$SEED" --split-seed 42 --tag "$TAG" --num-workers "${SLURM_CPUS_PER_TASK:-8}"
fi

if [[ -f results/explanations/${COMBO}_${TAG}/labels.npy ]]; then
    echo "== explain (real): exists, skipping"
else
    run src/explain.py --dataset "$DATASET" --arch "$ARCH" --n-eval 500 \
        --ckpt-tag "$TAG" --tag "$TAG" --ig-chunk 8
fi

if [[ -f results/controls/faithfulness_per_image_${COMBO}_${TAG}.csv ]]; then
    echo "== score (real): exists, skipping"
else
    run src/evaluate_faithfulness.py --dataset "$DATASET" --arch "$ARCH" \
        --ckpt-tag "$TAG" --tag "$TAG" --metrics "$METRICS" --batch-size 16 --ig-chunk 2
fi

run src/explain.py --dataset "$DATASET" --arch "$ARCH" --n-eval 500 --methods "$NULLS" \
    --ckpt-tag "$TAG" --tag "${TAG}nulls" --dataset-mean-from "$TAG"
run src/evaluate_faithfulness.py --dataset "$DATASET" --arch "$ARCH" --methods "$NULLS" \
    --ckpt-tag "$TAG" --tag "${TAG}nulls" --metrics "$METRICS" --batch-size 16 --ig-chunk 2

echo "task $TASK ($COMBO seed $SEED, split 42) complete"
