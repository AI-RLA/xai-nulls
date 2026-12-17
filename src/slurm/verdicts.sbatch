#!/bin/bash
#SBATCH --job-name=xai-verdicts
#SBATCH --account=f_rla
#SBATCH --partition=compute
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/verdicts_%j.out
#SBATCH --error=logs/verdicts_%j.err

# The unified verdict table behind the paper: all eighteen metrics through one gate.
# CPU-only and under a minute of arithmetic over stored per-image CSVs. Optional first argument:
# "test" runs the test suite instead, "figures" draws the paper's figures (src/figures_paper.py),
# "repeats" runs src/repeat_averaging.py once src/slurm/repeats.sbatch has finished,
# "gate" src/gate_robustness.py, "content" src/content_faithfulness_verdicts.py.
# "run <script> [args]" runs any other CPU-only script from the repo root under the same venv
# (admissibility.py, prior_correction.py --assert-gate, figures_*.py,
# experiment_quantus_coverage.py --category complexity). Pass --time/--cpus-per-task on the
# sbatch line when the default 30 min / 4 cores is too little (figures_datasets.py takes several
# minutes).

cd "$SLURM_SUBMIT_DIR"
unset LD_LIBRARY_PATH  # keep system CUDA from shadowing the venv's bundled cu124 libs
source .venv/bin/activate

if [[ "${1:-}" == "test" ]]; then
    shift
    python -m pytest "${@:-tests/}" -q
elif [[ "${1:-}" == "run" ]]; then
    shift
    echo "+ python $*" >&2
    python "$@"
elif [[ "${1:-}" == "figures" ]]; then
    python src/figures_paper.py
elif [[ "${1:-}" == "repeats" ]]; then
    python src/repeat_averaging.py
elif [[ "${1:-}" == "gate" ]]; then
    python src/gate_robustness.py
elif [[ "${1:-}" == "content" ]]; then
    python src/content_faithfulness_verdicts.py
else
    python src/verdict_table.py
fi
