#!/bin/bash
#SBATCH --job-name=xai-seeds-null
#SBATCH --account=f_rla
#SBATCH --partition=compute
#SBATCH --gres=gpu:ampere40:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --array=0-19%6
#SBATCH --signal=B:TERM@120
#SBATCH --output=logs/seeds_null_%A_%a.out
#SBATCH --error=logs/seeds_null_%A_%a.err

# The null-map test on two further seeds (43, 44) of all ten models (Sect. 5.3). seeds.sbatch
# covers the PlantVillage/DeepWeeds checkpoints and their real-method scores; this adds:
#
#   train    BRACOL, PlantSeg, CarrotWeeds x both archs x seeds 43/44, with the Tab. 1 recipe
#            (skipped where the checkpoint exists, i.e. for the seeds.sbatch models)
#   explain  real methods, skipped where seeds.sbatch already wrote <combo>_s4x
#   explain  the eight nulls into <combo>_s4xnulls; dataset_mean from the seed's own Grad-CAM
#            (--dataset-mean-from), not from the seed-42 model
#   score    the open faithfulness metrics + Sparseness (deterministic, a provenance check) for
#            real methods and nulls. Max-Sensitivity is a fixed test and the slowest metric, so
#            it is left out (--metrics).
#
# Localisation on the seed models is CPU-only and runs afterwards: src/slurm/seeds_localisation.sbatch.
# Every output is suffixed s43/s44 or s43nulls/s44nulls; train.py and explain.py refuse a seed
# variant without --tag, so the seed-42 files are not touched.

# Every array task gets its index from Slurm; without Slurm, use src/slurm/run_local.sh.
: "${SLURM_ARRAY_TASK_ID:?is unset - submit with sbatch, or run without Slurm via src/slurm/run_local.sh}"

COMBOS=("plantvillage resnet50" "plantvillage vit_b16" "deepweeds resnet50" "deepweeds vit_b16"
        "bracol resnet50" "bracol vit_b16" "plantseg resnet50" "plantseg vit_b16"
        "carrotweeds resnet50" "carrotweeds vit_b16")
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
read -r DATASET ARCH <<< "${COMBOS[$((TASK % 10))]}"
SEED=${SEEDS[$((TASK / 10))]}
TAG="s${SEED}"
COMBO="${DATASET}_${ARCH}"

# Tab. 1 recipe, as in the seed-42 runs (results/train_<combo>.json).
case "$DATASET" in
    bracol)   EPOCHS=40; BS=32 ;;
    plantseg) EPOCHS=30; BS=32 ;;
    *)        EPOCHS=15; BS=64 ;;
esac

echo "== seed $SEED: $COMBO -> tag $TAG"
if [[ -f data/checkpoints/${COMBO}_${TAG}.pt && -f results/train_${COMBO}_${TAG}.json ]]; then
    echo "== train: checkpoint exists, skipping"
else
    run src/train.py --dataset "$DATASET" --arch "$ARCH" --epochs "$EPOCHS" --batch-size "$BS" \
        --seed "$SEED" --tag "$TAG" --num-workers "${SLURM_CPUS_PER_TASK:-8}"
fi

if [[ -f results/explanations/${COMBO}_${TAG}/labels.npy ]]; then
    echo "== explain (real): exists, skipping"
else
    run src/explain.py --dataset "$DATASET" --arch "$ARCH" --n-eval 500 \
        --ckpt-tag "$TAG" --tag "$TAG" --ig-chunk 8
fi

if [[ -f results/controls/faithfulness_per_image_${COMBO}_${TAG}.csv ]]; then
    echo "== score (real): exists, skipping (seeds.sbatch scored all five metrics)"
else
    run src/evaluate_faithfulness.py --dataset "$DATASET" --arch "$ARCH" \
        --ckpt-tag "$TAG" --tag "$TAG" --metrics "$METRICS" --batch-size 16 --ig-chunk 2
fi

run src/explain.py --dataset "$DATASET" --arch "$ARCH" --n-eval 500 --methods "$NULLS" \
    --ckpt-tag "$TAG" --tag "${TAG}nulls" --dataset-mean-from "$TAG"
run src/evaluate_faithfulness.py --dataset "$DATASET" --arch "$ARCH" --methods "$NULLS" \
    --ckpt-tag "$TAG" --tag "${TAG}nulls" --metrics "$METRICS" --batch-size 16 --ig-chunk 2

echo "task $TASK ($COMBO seed $SEED) complete"
