#!/bin/bash
#SBATCH --job-name=xai-n400
#SBATCH --account=f_rla
#SBATCH --partition=compute
#SBATCH --gres=gpu:1g.20gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --array=0-19
#SBATCH --signal=B:TERM@120
#SBATCH --output=logs/n400_%A_%a.out
#SBATCH --error=logs/n400_%A_%a.err

# The faithfulness tests at n = 400 instead of 100.
# Re-scores the stored attributions - results/explanations/<combo> (real methods) and
# <combo>_nulls (the eight nulls), both explained on 500 test images - on their first 400, into
# n400 / nulls_n400 files under results/controls/. BRACOL has 254 test images, so it is scored on
# all 254. Whole categories only: re-scoring just the undecided tests would be optional stopping.
#
# Only the three open faithfulness metrics + Sparseness (deterministic, the provenance check
# against the n = 100 files on their common images). No Max-Sensitivity, so a MIG slice is ample
# (see evaluate.sbatch: only Max-Sensitivity can OOM one). Verdicts: src/sample_size_verdicts.py.
#
# Task t: combo t % 10, arm set t / 10 (0 real, 1 nulls).

# Every array task gets its index from Slurm; without Slurm, use src/slurm/run_local.sh.
: "${SLURM_ARRAY_TASK_ID:?is unset - submit with sbatch, or run without Slurm via src/slurm/run_local.sh}"

COMBOS=("plantvillage resnet50" "plantvillage vit_b16" "deepweeds resnet50" "deepweeds vit_b16"
        "bracol resnet50" "bracol vit_b16" "plantseg resnet50" "plantseg vit_b16"
        "carrotweeds resnet50" "carrotweeds vit_b16")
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

if [[ $((TASK / 10)) -eq 0 ]]; then
    echo "== n = 400, real methods: $DATASET/$ARCH"
    run src/evaluate_faithfulness.py --dataset "$DATASET" --arch "$ARCH" --n-eval 400 \
        --out-tag n400 --metrics "$METRICS" --ig-chunk 2
else
    echo "== n = 400, nulls: $DATASET/$ARCH"
    run src/evaluate_faithfulness.py --dataset "$DATASET" --arch "$ARCH" --n-eval 400 \
        --methods "$NULLS" --tag nulls --out-tag nulls_n400 --metrics "$METRICS" --ig-chunk 2
fi
echo "task $TASK complete"
