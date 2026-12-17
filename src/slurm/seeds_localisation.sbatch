#!/bin/bash
#SBATCH --job-name=xai-seeds-loc
#SBATCH --account=f_rla
#SBATCH --partition=compute
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --array=0-15
#SBATCH --signal=B:TERM@120
#SBATCH --output=logs/seeds_loc_%A_%a.out
#SBATCH --error=logs/seeds_loc_%A_%a.err

# Localisation on the seed-43/44 models (Sect. 5.3), CPU only.
# Needs src/slurm/seeds_nulltest.sbatch to have written results/explanations/<combo>_s4x:
#   sbatch --dependency=afterok:<seeds_nulltest job> src/slurm/seeds_localisation.sbatch
#
# Two runs per seed model, as for seed 42: the null maps alone (shipped and corrected verdicts;
# files _s4x) and with the image-only maps of content_nulls.sbatch (corrected_content; files
# _s4x_content). Same images and masks as the seed-42 run; real arms and dataset_mean from the seed model
# (experiment_quantus_localisation.py --ckpt-tag). The random-weights Grad-CAM does not depend on
# the trained seed and is reused from <combo>_randominit.
#
# Task t: combo t % 8, seed 43 + t / 8.

# Every array task gets its index from Slurm; without Slurm, use src/slurm/run_local.sh.
: "${SLURM_ARRAY_TASK_ID:?is unset - submit with sbatch, or run without Slurm via src/slurm/run_local.sh}"

COMBOS=("plantvillage resnet50" "plantvillage vit_b16" "plantseg resnet50" "plantseg vit_b16"
        "bracol resnet50" "bracol vit_b16" "carrotweeds resnet50" "carrotweeds vit_b16")
TASK=$SLURM_ARRAY_TASK_ID
if [[ "${1:-}" == "fixedsplit" ]]; then
    # The t43/t44 models of src/slurm/seeds_fixedsplit.sbatch (split held at 42): the two
    # seeded-split datasets with annotations. Submit with --array=0-7. Task t: combo t % 4,
    # seed 43 + t / 4.
    COMBOS=("plantvillage resnet50" "plantvillage vit_b16" "bracol resnet50" "bracol vit_b16")
    read -r DATASET ARCH <<< "${COMBOS[$((TASK % 4))]}"
    TAG="t$((43 + TASK / 4))"
else
    read -r DATASET ARCH <<< "${COMBOS[$((TASK % 8))]}"
    TAG="s$((43 + TASK / 8))"
fi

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
    [[ $rc -gt 128 ]] && { wait "$PY_PID"; rc=$?; }
    [[ $rc -eq 0 ]] || { echo "[FAIL] exit $rc: python $*" >&2; exit $rc; }
}

echo "== localisation, $DATASET/$ARCH $TAG: null maps"
run -W ignore src/experiment_quantus_localisation.py --dataset "$DATASET" --arch "$ARCH" \
    --ckpt-tag "$TAG" --workers "${SLURM_CPUS_PER_TASK:-8}" --validate
echo "== localisation, $DATASET/$ARCH $TAG: + image-only maps"
run -W ignore src/experiment_quantus_localisation.py --dataset "$DATASET" --arch "$ARCH" \
    --ckpt-tag "$TAG" --content-nulls --workers "${SLURM_CPUS_PER_TASK:-8}" --validate

echo "task $TASK ($DATASET/$ARCH $TAG) complete"
