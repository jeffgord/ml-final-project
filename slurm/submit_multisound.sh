#!/bin/bash
# Submit from the project root on NYU Torch.
set -eu
sbatch --job-name=t5-multisound slurm/train.sbatch fpasst_cross t5_multisound8 --tacos-multisound 8
