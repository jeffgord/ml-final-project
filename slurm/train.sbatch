#!/bin/bash
# Trains one model with recipe 1. Submit from the repo root:
#   sbatch slurm/train.sbatch primus t1_recipe1
# (model name, run name, then any extra utils.train flags, e.g. --tacos). Checkpoints go to checkpoints/<run name>/.
#SBATCH --job-name=train
#SBATCH --account=torch_pr_1469_general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64GB
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out

singularity exec --nv --overlay conda-overlay.ext3:ro /share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif /bin/bash -c "
  source /ext3/env.sh
  python -m utils.train --model $1 --name $2 ${@:3}
"
