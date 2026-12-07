#!/bin/bash
# Runs utils/evaluate.py on a GPU. Submit from the repo root; all arguments go to utils.evaluate:
#   sbatch slurm/evaluate.sbatch --model dual_encoder --checkpoint checkpoints/t1_recipe1/best.pt --record
#   sbatch slurm/evaluate.sbatch --salsa-checkpoint checkpoints/passt_roberta.ckpt
#SBATCH --job-name=evaluate
#SBATCH --account=torch_pr_1469_general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32GB
#SBATCH --time=0:30:00
#SBATCH --output=logs/%x-%j.out

singularity exec --nv --overlay conda-overlay.ext3:ro /share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif \
  /bin/bash -c 'source /ext3/env.sh && python -m utils.evaluate "$@"' _ "$@"
