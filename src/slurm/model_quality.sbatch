#!/bin/bash
#SBATCH --job-name=xai-modelq
#SBATCH --account=f_rla
#SBATCH --partition=compute
#SBATCH --gres=gpu:1g.20gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --array=0-10
#SBATCH --output=logs/modelq_%A_%a.out
#SBATCH --error=logs/modelq_%A_%a.err

# src/evaluate_models.py: balanced accuracy, macro-F1, per-class recall and confusion matrices on
# the held-out test split, for every checkpoint in data/checkpoints/ (the ten models plus the
# seed checkpoints). Inference only, so a 1g.20gb slice is plenty; the cost is reading the
# images, ~16k per PlantVillage checkpoint.
#
# Tasks 0-9 evaluate one dataset x backbone each; task 10 aggregates. Task 10 aborts if it runs
# before the others, so submit:
#     J=$(sbatch --parsable --array=0-9 src/slurm/model_quality.sbatch)
#     sbatch --array=10 --dependency=afterok:$J src/slurm/model_quality.sbatch

# Every array task gets its index from Slurm; without Slurm, use src/slurm/run_local.sh.
: "${SLURM_ARRAY_TASK_ID:?is unset - submit with sbatch, or run without Slurm via src/slurm/run_local.sh}"

COMBOS=("plantvillage resnet50" "plantvillage vit_b16" "deepweeds resnet50" "deepweeds vit_b16" \
        "plantseg resnet50" "plantseg vit_b16" "bracol resnet50" "bracol vit_b16" \
        "carrotweeds resnet50" "carrotweeds vit_b16")

cd "$SLURM_SUBMIT_DIR"
unset LD_LIBRARY_PATH  # keep system CUDA from shadowing the venv's bundled cu124 libs
source .venv/bin/activate

if [[ "$SLURM_ARRAY_TASK_ID" -eq 10 ]]; then
    python -u src/evaluate_models.py --aggregate
else
    read -r DATASET ARCH <<< "${COMBOS[$SLURM_ARRAY_TASK_ID]}"
    python -u src/evaluate_models.py --dataset "$DATASET" --arch "$ARCH" \
        --num-workers "${SLURM_CPUS_PER_TASK:-8}"
fi
