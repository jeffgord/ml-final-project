#!/bin/bash
#SBATCH --job-name=tacos-extra
#SBATCH --account=torch_pr_1469_general
#SBATCH --cpus-per-task=2
#SBATCH --mem=8GB
#SBATCH --time=2:00:00
#SBATCH --output=logs/%x-%j.out

singularity exec --overlay conda-overlay.ext3:ro /share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif \
  /bin/bash -c 'source /ext3/env.sh && python -m data.tacos_extra "$@"' _ "$@"
