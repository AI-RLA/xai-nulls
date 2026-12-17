#!/bin/bash
#SBATCH --job-name=xai-pkgcheck
#SBATCH --account=f_rla
#SBATCH --partition=compute
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=logs/package_check_%j.out
#SBATCH --error=logs/package_check_%j.err

# Release check for xai_nulls (src/package_smoke.py): install a copy of xai_nulls/ into fresh venvs
# on node-local scratch, as a user of the released repository would, and run the README usage from
# outside the repository. Three installs: the wheel, `pip install` of the directory, and
# `pip install -e` (the mode the pyproject.toml comment names). Then the Quantus wrapper under the
# project venv with the installed copy first on the path. Usage: sbatch src/slurm/package_check.sbatch

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
unset LD_LIBRARY_PATH
REPO="$SLURM_SUBMIT_DIR"
SMOKE="$REPO/src/package_smoke.py"
JOB_TMP="${JOB_TEMP_DIR:-$REPO/logs/pkgcheck_tmp_$SLURM_JOB_ID}/pkgcheck"
mkdir -p "$JOB_TMP"
trap 'rm -rf "$JOB_TMP"' EXIT
cp -r "$REPO/xai_nulls" "$JOB_TMP/xai_nulls"
rm -rf "$JOB_TMP/xai_nulls/__pycache__" "$JOB_TMP/xai_nulls"/*.egg-info
cd "$JOB_TMP"

echo "== wheel contents"
python3.11 -m venv build-env && build-env/bin/pip install -q --upgrade pip setuptools wheel
build-env/bin/pip wheel -q --no-deps -w wheel ./xai_nulls
build-env/bin/python -m zipfile -l wheel/*.whl

for mode in wheel dir editable; do
    echo "== install: $mode"
    python3.11 -m venv "venv-$mode"
    "venv-$mode/bin/pip" install -q --upgrade pip
    case $mode in
        wheel)    "venv-$mode/bin/pip" install -q wheel/*.whl ;;
        dir)      "venv-$mode/bin/pip" install -q ./xai_nulls ;;
        editable) "venv-$mode/bin/pip" install -q -e ./xai_nulls ;;
    esac
    "venv-$mode/bin/pip" list 2>/dev/null | grep -iE 'xai|numpy'
    "venv-$mode/bin/python" "$SMOKE" core
done

echo "== quantus, project venv, installed copy first on the path"
build-env/bin/pip install -q --no-deps --target pkgonly wheel/*.whl  # the package alone: the clean venv's numpy must not shadow the project's
PYTHONPATH="$JOB_TMP/pkgonly" "$REPO/.venv/bin/python" "$SMOKE" quantus
echo "== the README's Quantus example, installed copy first on the path"
PYTHONPATH="$JOB_TMP/pkgonly" "$REPO/.venv/bin/python" "$JOB_TMP/xai_nulls/examples/quantus_example.py"
echo "== all package checks passed"
