#!/bin/bash
# Downloads Clotho v2, salsa's checkpoint and the pretrained encoder weights into the repo.
# Submit from the repo root:  sbatch slurm/download.sbatch
# Close any read-write session on conda-overlay.ext3 first (this job opens it read-only).
#SBATCH --job-name=download
#SBATCH --account=torch_pr_1469_general
#SBATCH --cpus-per-task=2
#SBATCH --mem=8GB
#SBATCH --time=8:00:00
#SBATCH --output=logs/%x-%j.out

singularity exec --overlay conda-overlay.ext3:ro /share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif /bin/bash -c "
  source /ext3/env.sh
  set -e
  # skip Clotho when the team's shared copy (SHARED_DATA_DIR in data/clotho.py) is complete; LICENSE is fetched last
  [ -r /scratch/jg5837/ml-final-project/data/clotho_v2/LICENSE ] || data/download_clotho.sh
  checkpoints/download_salsa.sh
  python -c 'from models import Primus; Primus()'
  python -c 'from models.fpasst import FPaSST; FPaSST().load_pretrained()'
  echo 'All downloads finished.'
"
