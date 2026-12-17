#!/bin/bash
#SBATCH --job-name=xai-rlnoise
#SBATCH --account=f_rla
#SBATCH --partition=compute
#SBATCH --gres=gpu:1g.20gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/rlnoise_%j.out
#SBATCH --error=logs/rlnoise_%j.err

# src/experiment_random_logit_noise.py: Random Logit scored against per-image-seeded uniform
# noise, the one null map coverage.sbatch has to exclude. All ten models in one job - the arm
# never runs the model, so the cost is ten checkpoint loads and the cold `import torch`.

cd "$SLURM_SUBMIT_DIR"
unset LD_LIBRARY_PATH  # keep system CUDA from shadowing the venv's bundled cu124 libs
source .venv/bin/activate
python -u src/experiment_random_logit_noise.py
