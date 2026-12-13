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

# Arguments go to bash -c separately (after "_"), not inside the command string: "${@:3}" inside a double-quoted
# string splits into several words, and bash -c then dropped all but the first extra flag (e.g. the 2 of --seed 2).
overlay=conda-overlay.ext3
if [[ ! -f "$overlay" && -f ml_final.ext3 ]]; then
  overlay=ml_final.ext3
fi
singularity exec --nv --overlay "$overlay:ro" /share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif \
  /bin/bash -c 'source /ext3/env.sh && python -m utils.train --model "$1" --name "$2" "${@:3}"' _ "$@"
