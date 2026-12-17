#!/bin/bash
#SBATCH --job-name=xai-evaluate
#SBATCH --account=f_rla
#SBATCH --partition=compute
#SBATCH --gres=gpu:1g.20gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --array=0-3
#SBATCH --signal=B:TERM@120
#SBATCH --output=logs/evaluate_%A_%a.out
#SBATCH --error=logs/evaluate_%A_%a.err

# This step runs on a MIG slice (1/7 of an A100), not a whole card. Scoring is the most
# parallel stage of the pipeline and the least memory-hungry, so whole cards stay free for
# train/explain.
#
# Measured peaks (probe on real code paths, plantvillage, MaxSensitivity = worst case):
#
#            slice   usable   resnet50 IG        vit_b16 IG
#   1g.5gb    4.75 GiB   chunk=1: 2774 MiB   chunk=1: 4024 MiB   chunk>=2: OOM
#   1g.20gb  19.50 GiB   chunk=2: 5436 MiB   chunk=2: ~7900 MiB  chunk=8:  OOM
#                        chunk=4: 10726 MiB
#
# Hence 1g.20gb + --ig-chunk 2: the only metric that can OOM a slice is MaxSensitivity
# (the sole metric that re-runs the explainer); every other metric stays under 350 MiB
# whatever the knobs. 1g.5gb technically fits resnet50 but leaves vit_b16 at 85% of the
# slice - one fragmented allocation from failing - so it is not used here.
# chunk=2 over chunk=4 costs ~10% on IG (18.9s vs 17.1s) for 2x the headroom.
#
# --time is 24h, not 8h: a 1g.20gb slice is ~1/7 of an A100's SMs. Overriding back to a full
# card is still fine:
#   sbatch --gres=gpu:ampere80:1 --time=08:00:00 \
#          src/slurm/evaluate.sbatch     # then raise --ig-chunk below to 16

# Every array task gets its index from Slurm; without Slurm, use src/slurm/run_local.sh.
: "${SLURM_ARRAY_TASK_ID:?is unset - submit with sbatch, or run without Slurm via src/slurm/run_local.sh}"

COMBOS=("plantvillage resnet50" "plantvillage vit_b16" "deepweeds resnet50" "deepweeds vit_b16")
read -r DATASET ARCH <<< "${COMBOS[$SLURM_ARRAY_TASK_ID]}"

cd "$SLURM_SUBMIT_DIR"
unset LD_LIBRARY_PATH  # avoid system /usr/local/cuda/lib64 shadowing the venv's bundled cu124 libs
source .venv/bin/activate

# --signal=B:TERM@120 sends SIGTERM to *this shell* 120s before the walltime; forward it
# so python can free GPU memory and write partial scores. A foreground child would block
# trap handling until it exited, hence the background + wait dance.
trap 'echo "[SLURM] TERM received -> forwarding to python (pid $PY_PID)"; kill -TERM "$PY_PID" 2>/dev/null' TERM

echo "Evaluating faithfulness for $ARCH on $DATASET (array task $SLURM_ARRAY_TASK_ID)"
python src/evaluate_faithfulness.py --dataset "$DATASET" --arch "$ARCH" \
    --batch-size 16 --ig-chunk 2 --perturbations-per-eval 16 &
PY_PID=$!

wait "$PY_PID"   # returns >128 immediately if the trap fired
EXIT=$?
if [[ $EXIT -gt 128 ]]; then
    wait "$PY_PID"   # block until python's cleanup actually finishes
    EXIT=$?
fi
exit "$EXIT"
