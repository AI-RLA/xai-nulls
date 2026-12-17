#!/bin/bash
#SBATCH --job-name=xai-content
#SBATCH --account=f_rla
#SBATCH --partition=compute
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --array=0-7
#SBATCH --signal=B:TERM@120
#SBATCH --output=logs/content_%A_%a.out
#SBATCH --error=logs/content_%A_%a.err

# Localisation against null maps that use the image but not the trained model.
#
# The permutation correction sends every null map to zero by construction, so once corrected the
# null maps are no longer competitors and the corrected test reduces to "is the best method's
# score above zero". This adds three null maps the correction cannot zero - Sobel edges, excess
# green (each native and @bl7) and the combo's own Grad-CAM on random weights - and re-scores the
# six Quantus localisation metrics with them in the arm set.
#
# Two stages, because only the first needs a GPU and the second is ~45 min of CPU per combo:
#
#   ID=$(sbatch --parsable --gres=gpu:1g.20gb:1 --time=01:00:00 src/slurm/content_nulls.sbatch explain)
#   sbatch --dependency=afterok:$ID src/slurm/content_nulls.sbatch score
#
# explain  writes results/explanations/<combo>_randominit/ (an existing random-weights map is
#          reused, not recomputed). ViT uses vit_gradcam_nodc: shipped vit_gradcam's all-zero
#          maps would screen images out of every arm.
# score    experiment_quantus_localisation.py --content-nulls. Writes only _content-suffixed files
#          under results/controls/; quantus_localisation.csv and the per-image files behind
#          Tab. 2 are not touched.

# Every array task gets its index from Slurm; without Slurm, use src/slurm/run_local.sh.
: "${SLURM_ARRAY_TASK_ID:?is unset - submit with sbatch, or run without Slurm via src/slurm/run_local.sh}"

COMBOS=("plantvillage resnet50" "plantvillage vit_b16" "plantseg resnet50" "plantseg vit_b16" \
        "bracol resnet50" "bracol vit_b16" "carrotweeds resnet50" "carrotweeds vit_b16")
STAGE=${1:?usage: content_nulls.sbatch explain|score}
read -r DATASET ARCH <<< "${COMBOS[$SLURM_ARRAY_TASK_ID]}"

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
    [[ $rc -gt 128 ]] && { wait "$PY_PID"; rc=$?; }
    [[ $rc -eq 0 ]] || { echo "[FAIL] exit $rc: python $*" >&2; exit $rc; }
}

if [[ "$STAGE" == explain ]]; then
    [[ $ARCH == resnet50 ]] && ARM=gradcam || ARM=vit_gradcam_nodc
    if [[ -f "results/explanations/${DATASET}_${ARCH}_randominit/attr_${ARM}.npy" ]]; then
        echo "== random-weights $ARM for $DATASET/$ARCH already on disk, not recomputed"
    else
        echo "== random-weights $ARM: $DATASET/$ARCH"
        run src/explain.py --dataset "$DATASET" --arch "$ARCH" --n-eval 500 \
            --methods "$ARM" --weights random --tag randominit
    fi
elif [[ "$STAGE" == score ]]; then
    echo "== localisation with image-only null maps: $DATASET/$ARCH"
    # -W ignore: see paper_cpu.sbatch - sklearn warns once per AUC call on a full-frame mask.
    run -W ignore src/experiment_quantus_localisation.py --dataset "$DATASET" --arch "$ARCH" \
        --content-nulls --workers "${SLURM_CPUS_PER_TASK:-8}" --validate
else
    echo "unknown stage $STAGE" >&2; exit 2
fi

echo "task $SLURM_ARRAY_TASK_ID ($STAGE) complete"
