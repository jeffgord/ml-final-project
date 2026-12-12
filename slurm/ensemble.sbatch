#!/bin/bash
# Runs utils/ensemble.py on a GPU (scoring each model once; later runs reuse analysis/scores/). Submit from the repo
# root; all arguments go to utils.ensemble:
#   sbatch slurm/ensemble.sbatch t1=primus:/path/best.pt t5=fpasst_cross:checkpoints/t5_tacos/best.pt
#SBATCH --job-name=ensemble
#SBATCH --account=torch_pr_1469_general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48GB
#SBATCH --time=2:00:00
#SBATCH --output=logs/%x-%j.out

singularity exec --nv --overlay conda-overlay.ext3:ro /share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif \
  /bin/bash -c 'source /ext3/env.sh && python -m utils.ensemble "$@"' _ "$@"
