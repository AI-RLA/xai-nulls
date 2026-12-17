#!/bin/bash
#SBATCH --job-name=xai-coverage
#SBATCH --account=f_rla
#SBATCH --partition=compute
#SBATCH --gres=gpu:1g.20gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --array=0-19
#SBATCH --signal=B:TERM@120
#SBATCH --output=logs/coverage_%A_%a.out
#SBATCH --error=logs/coverage_%A_%a.err

# src/experiment_quantus_coverage.py: axiomatic and randomisation metrics on the ten models.
#
#   tasks 0-9    --category axiomatic       Completeness, NonSensitivity, InputInvariance
#   tasks 10-19  --category randomisation   MPRT, RandomLogit
#
# Complexity is CPU-only (Complexity and EffectiveComplexity read the stored maps and never call
# the model); per model:
#   sbatch src/slurm/verdicts.sbatch run src/experiment_quantus_coverage.py \
#          --dataset DATASET --arch ARCH --category complexity
#
# Cost. Axiomatic is one forward pass plus one extra explanation per image - comparable to a single
# evaluate.sbatch metric. Randomisation is the expensive one: MPRT re-explains the whole eval batch
# once per randomisable layer, 107 of them on ResNet50 and 75 on ViT-B/16, for every arm. At the
# script's default --n-eval 50 that is ~100k explanations per combo for the four or five real
# methods; the seven nulls are near-free because a content-free map never touches the model. The
# 1g.20gb slice and --ig-chunk 2 are inherited from evaluate.sbatch for the same reason: the only
# thing that can OOM a slice is a metric that re-runs the explainer, and MPRT is exactly that.
#
# Output: results/controls/coverage_per_image_*.csv and results/quantus_coverage.csv.
#
# Afterwards, rebuild the admissibility table so the six categories appear together:
#   sbatch src/slurm/verdicts.sbatch run src/admissibility.py --with-coverage

# Every array task gets its index from Slurm; without Slurm, use src/slurm/run_local.sh.
: "${SLURM_ARRAY_TASK_ID:?is unset - submit with sbatch, or run without Slurm via src/slurm/run_local.sh}"

COMBOS=("plantvillage resnet50" "plantvillage vit_b16" "deepweeds resnet50" "deepweeds vit_b16" \
        "plantseg resnet50" "plantseg vit_b16" "bracol resnet50" "bracol vit_b16" \
        "carrotweeds resnet50" "carrotweeds vit_b16")

if [[ "$SLURM_ARRAY_TASK_ID" -lt 10 ]]; then
    CATEGORY=axiomatic
    IDX="$SLURM_ARRAY_TASK_ID"
else
    CATEGORY=randomisation
    IDX=$((SLURM_ARRAY_TASK_ID - 10))
fi
read -r DATASET ARCH <<< "${COMBOS[$IDX]}"

cd "$SLURM_SUBMIT_DIR"
unset LD_LIBRARY_PATH  # keep system CUDA from shadowing the venv's bundled cu124 libs
source .venv/bin/activate

# --signal=B:TERM@120 signals *this shell* 120s before the walltime; forward it so python can free
# GPU memory before Slurm's SIGKILL. Background + wait, or the trap cannot fire until the child
# exits. Same dance as evaluate.sbatch.
trap 'echo "[SLURM] TERM received -> forwarding to python (pid $PY_PID)"; kill -TERM "$PY_PID" 2>/dev/null' TERM

echo "== $CATEGORY: $DATASET/$ARCH (array task $SLURM_ARRAY_TASK_ID)"
PROBE=()
# One combo prints the NonSensitivity configuration probe; running it ten times would just
# repeat the same three numbers.
[[ "$SLURM_ARRAY_TASK_ID" -eq 0 ]] && PROBE=(--probe-nonsensitivity)

python src/experiment_quantus_coverage.py --dataset "$DATASET" --arch "$ARCH" \
    --category "$CATEGORY" --ig-chunk 2 --perturbations-per-eval 16 "${PROBE[@]}" &
PY_PID=$!

wait "$PY_PID"
EXIT=$?
if [[ $EXIT -gt 128 ]]; then
    wait "$PY_PID"   # block until python's cleanup actually finishes
    EXIT=$?
fi
exit "$EXIT"
