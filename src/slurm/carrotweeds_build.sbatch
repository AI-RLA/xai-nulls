#!/bin/bash
#SBATCH --job-name=xai-cwbuild
#SBATCH --account=f_rla
#SBATCH --partition=compute
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --signal=B:TERM@120
#SBATCH --output=logs/cwbuild_%j.out
#SBATCH --error=logs/cwbuild_%j.err

# CarrotWeeds acquisition and chip build. CPU only; nothing here needs to run on the login node
# except the curl that fetches the archive (src/build_carrotweeds.py docstring).
#
#   sbatch src/slurm/carrotweeds_build.sbatch data    verify MD5, unzip, delete the zip   (~1 h)
#   sbatch src/slurm/carrotweeds_build.sbatch build   src/build_carrotweeds.py            (~15 min)
#
# "data" is deliberately conservative with a 35 GB archive: it refuses to
# start unless the peak (zip + extracted PNGs, ~70 GB) fits, deletes the zip only after the MD5
# matched AND the extracted tree has the file counts the Zenodo record states, and never touches
# anything outside data/carrotweeds_raw/. Re-running "data" after a successful run is a no-op.

STAGE=${1:?usage: carrotweeds_build.sbatch data|build}
ZIP=data/CarrotWeeds.zip
RAW=data/carrotweeds_raw
MD5_EXPECTED=5b2915ff375d4bbc1e61aefcb4d98627
ZIP_BYTES=35154959720
N_IMAGES=4121     # 3,266 labeled + 855 background, per the Zenodo record
N_XML=4121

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

if [[ "$STAGE" == data ]]; then
    if [[ -d "$RAW/CarrotWeeds/data/images" && ! -f "$ZIP" ]]; then
        echo "== already extracted and zip removed; nothing to do"; exit 0
    fi
    [[ -f "$ZIP" ]] || { echo "[FAIL] $ZIP missing - curl it on the login node first" >&2; exit 1; }
    SIZE=$(stat -c %s "$ZIP")
    [[ "$SIZE" -eq "$ZIP_BYTES" ]] || { echo "[FAIL] $ZIP is $SIZE bytes, expected $ZIP_BYTES (download incomplete?)" >&2; exit 1; }

    AVAIL_GB=$(df --output=avail -B1G . | tail -1 | tr -d ' ')
    echo "== free space: ${AVAIL_GB} GB (need ~36 GB for the extracted tree while the zip is still there)"
    [[ "$AVAIL_GB" -ge 40 ]] || { echo "[FAIL] only ${AVAIL_GB} GB free; need >= 40 GB" >&2; exit 1; }

    echo "== md5sum"
    echo "$MD5_EXPECTED  $ZIP" | md5sum -c - || { echo "[FAIL] MD5 mismatch - re-download" >&2; exit 1; }

    echo "== extract -> $RAW (python zipfile: the compute nodes have no unzip binary)"
    mkdir -p "$RAW"
    run -c "import sys, zipfile
z = zipfile.ZipFile(sys.argv[1])
names = z.namelist()
print(f'{len(names)} members', flush=True)
for i, n in enumerate(names, 1):
    z.extract(n, sys.argv[2])
    if i % 500 == 0: print(f'  {i}/{len(names)}', flush=True)
z.close()" "$ZIP" "$RAW"

    N_PNG=$(find "$RAW/CarrotWeeds/data/images" -name '*.png' | wc -l)
    N_XMLS=$(find "$RAW/CarrotWeeds/data/annotations" -name '*.xml' | wc -l)
    echo "== extracted: $N_PNG png, $N_XMLS xml"
    [[ "$N_PNG" -eq "$N_IMAGES" && "$N_XMLS" -eq "$N_XML" ]] \
        || { echo "[FAIL] expected $N_IMAGES png / $N_XML xml; zip kept" >&2; exit 1; }

    echo "== counts match the record; removing $ZIP"
    rm -f "$ZIP"
    du -sh "$RAW"; df -h . | tail -1
    echo "== sample image geometry:"
    file "$(find "$RAW/CarrotWeeds/data/images/labeled" -name '*.png' | head -1)" 2>/dev/null || true
    echo "== metadata:"; cat "$RAW/CarrotWeeds/metadata/metadata.yaml" 2>/dev/null | head -60
    echo "== classes:"; cat "$RAW/CarrotWeeds/metadata/classes.csv" 2>/dev/null
    echo "== first annotation:"; head -60 "$(find "$RAW/CarrotWeeds/data/annotations/labeled" -name '*.xml' | head -1)"

elif [[ "$STAGE" == build ]]; then
    shift
    echo "== build: src/build_carrotweeds.py $*"
    run src/build_carrotweeds.py --workers "${SLURM_CPUS_PER_TASK:-8}" "$@"
else
    echo "[FAIL] unknown stage '$STAGE'" >&2; exit 2
fi

echo "carrotweeds_build $STAGE complete"
