#!/bin/bash
#SBATCH --job-name=xai-papercpu
#SBATCH --account=f_rla
#SBATCH --partition=compute
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --array=0-8
#SBATCH --signal=B:TERM@120
#SBATCH --output=logs/papercpu_%A_%a.out
#SBATCH --error=logs/papercpu_%A_%a.err

# Quantus localisation against the null maps (tasks 0-7) and selection-aware admissibility
# (task 8); CPU only. Deliberately no --gres: both are pure numpy/sklearn over the stored
# attributions, masks and per-image score CSVs.
#
# Tasks 0-7  src/experiment_quantus_localisation.py: the six localisation metrics Quantus
#            ships, scored against the null maps, raw and permutation-corrected.
#            Cost is n^2 metric calls per (arm, metric) = 40,000 at n=200, times 12 arms times 6
#            metrics; --workers 8 brings that to ~30 min per combo. --validate asserts the fast
#            path against Quantus's full Metric.__call__ path first and aborts on any mismatch,
#            so a Quantus upgrade cannot silently change what is being measured.
# Task 8     src/admissibility_selective.py: the admissibility table with the arm selection
#            inside the inference, both missing-data policies, both resolutions, plus the
#            null-family-size sensitivity curve. Minutes, not hours.
#
# Writes results/quantus_*.csv and results/admissibility_selective*.csv.

# Every array task gets its index from Slurm; without Slurm, use src/slurm/run_local.sh.
: "${SLURM_ARRAY_TASK_ID:?is unset - submit with sbatch, or run without Slurm via src/slurm/run_local.sh}"

COMBOS=("plantvillage resnet50" "plantvillage vit_b16" "plantseg resnet50" "plantseg vit_b16" \
        "bracol resnet50" "bracol vit_b16" "carrotweeds resnet50" "carrotweeds vit_b16")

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

if [[ "$SLURM_ARRAY_TASK_ID" -lt 8 ]]; then
    read -r DATASET ARCH <<< "${COMBOS[$SLURM_ARRAY_TASK_ID]}"
    echo "== Quantus localisation metrics x null maps: $DATASET/$ARCH"
    # -W ignore: sklearn emits an UndefinedMetricWarning per AUC call on a full-frame mask. Those
    # calls return NaN and are screened out by the script, which reports the count; left on, the
    # warnings alone run to hundreds of thousands of lines in the .err file.
    run -W ignore src/experiment_quantus_localisation.py --dataset "$DATASET" --arch "$ARCH" \
        --workers "${SLURM_CPUS_PER_TASK:-8}" --validate
else
    echo "== selection-aware admissibility, both missing-data policies, both resolutions"
    for MISSING in pairwise complete; do
        run src/admissibility_selective.py --missing "$MISSING" --n-boot 20000
        run src/admissibility_selective.py --missing "$MISSING" --n-boot 20000 --resolution bl7
    done
fi

echo "task $SLURM_ARRAY_TASK_ID complete"
