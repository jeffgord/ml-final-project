#!/bin/bash
# Runs utils/per_caption.py on a GPU. Submit from the repo root; all arguments go to utils.per_caption:
#   sbatch slurm/per_caption.sbatch --model calvet_fpasst --checkpoint checkpoints/t5_recipe1/best.pt
#SBATCH --job-name=per-caption
#SBATCH --account=torch_pr_1469_general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32GB
#SBATCH --time=0:30:00
#SBATCH --output=logs/%x-%j.out

singularity exec --nv --overlay conda-overlay.ext3:ro /share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif \
  /bin/bash -c 'source /ext3/env.sh && python -m utils.per_caption "$@"' _ "$@"
