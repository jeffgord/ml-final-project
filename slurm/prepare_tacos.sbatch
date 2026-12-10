#!/bin/bash
# Builds the 32 kHz TACOS cache (data/tacos_train_32k.hdf) once, on CPU, so training jobs don't spend GPU time
# decoding mp3s. Submit from the repo root after data/download_tacos.sh:  sbatch slurm/prepare_tacos.sbatch
#SBATCH --job-name=prepare-tacos
#SBATCH --account=torch_pr_1469_general
#SBATCH --cpus-per-task=4
#SBATCH --mem=32GB
#SBATCH --time=3:00:00
#SBATCH --output=logs/%x-%j.out

singularity exec --overlay conda-overlay.ext3:ro /share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif \
  /bin/bash -c 'source /ext3/env.sh && python -m data.tacos'
