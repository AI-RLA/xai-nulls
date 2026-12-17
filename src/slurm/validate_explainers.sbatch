#!/bin/bash
#SBATCH --job-name=xai-refval
#SBATCH --account=f_rla
#SBATCH --partition=compute
#SBATCH --gres=gpu:1g.20gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/refval_%j.out
#SBATCH --error=logs/refval_%j.err

# src/validate_vit_explainers.py: our Attention Rollout and ViT-Grad-CAM against implementations
# we did not write (pytorch-grad-cam 1.5.4 and timm's own attention weights). Five ViT-B/16
# models x 48 images, inference plus one backward pass per image. Needs pytorch-grad-cam:
#   pip install grad-cam==1.5.4

cd "$SLURM_SUBMIT_DIR"
unset LD_LIBRARY_PATH  # keep system CUDA from shadowing the venv's bundled cu124 libs
source .venv/bin/activate
python -u src/validate_vit_explainers.py
