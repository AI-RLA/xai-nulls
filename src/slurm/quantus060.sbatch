#!/bin/bash
#SBATCH --job-name=xai-quantus060
#SBATCH --account=f_rla
#SBATCH --partition=compute
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=logs/quantus060_%j.out
#SBATCH --error=logs/quantus060_%j.err

# Do the four Quantus defects of Sect. 5.1 persist in Quantus 0.6.0? The tripwire tests
# test_upstream_* in
# tests/test_quantus_coverage.py fail as soon as a defect is fixed. They run here under the project
# venv with quantus 0.6.0 installed alone (no deps) on node-local scratch and put first on the
# path, so torch, numpy and the rest stay exactly as in the published runs. The same tests are
# then run under the pinned 0.5.3 as the reference. Usage: sbatch src/slurm/quantus060.sbatch

set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
unset LD_LIBRARY_PATH
REPO="$SLURM_SUBMIT_DIR"
JOB_TMP="${JOB_TEMP_DIR:-$REPO/logs/quantus060_tmp_$SLURM_JOB_ID}/q060"
mkdir -p "$JOB_TMP"
trap 'rm -rf "$JOB_TMP"' EXIT

"$REPO/.venv/bin/python" -m pip install -q --no-deps --target "$JOB_TMP/pkg" quantus==0.6.0 || exit 1
echo "== quantus 0.6.0 declared requirements"
"$REPO/.venv/bin/python" - "$JOB_TMP/pkg" <<'EOF'
import sys, pathlib
meta = next(pathlib.Path(sys.argv[1]).glob("quantus-*.dist-info")) / "METADATA"
print("\n".join(l for l in meta.read_text().splitlines() if l.startswith(("Version", "Requires-Dist"))))
EOF

echo "== tripwires under quantus 0.6.0"
PYTHONPATH="$JOB_TMP/pkg" "$REPO/.venv/bin/python" -c "import quantus; print('quantus', quantus.__version__, quantus.__file__)"
PYTHONPATH="$JOB_TMP/pkg" "$REPO/.venv/bin/python" -m pytest tests/test_quantus_coverage.py -k upstream -v -p no:cacheprovider
echo "exit code under 0.6.0: $?"

echo "== tripwires under the pinned quantus (reference)"
"$REPO/.venv/bin/python" -c "import quantus; print('quantus', quantus.__version__)"
"$REPO/.venv/bin/python" -m pytest tests/test_quantus_coverage.py -k upstream -v -p no:cacheprovider
echo "exit code under the pinned version: $?"
