#!/bin/bash
# Audio-LLM reranking (utils/rerank_llm.py). Download the LLM once on the login node first (about 16 GB):
#   singularity exec --overlay conda-overlay.ext3:ro /share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif \
#     /bin/bash -c 'source /ext3/env.sh && HF_HUB_OFFLINE=0 python -c "from huggingface_hub import snapshot_download; snapshot_download(\"Qwen/Qwen2-Audio-7B-Instruct\")"'
# Then: sbatch slurm/rerank_llm.sbatch --base t5tacos t3r2 --split val   (resumes from its cache if resubmitted)
#SBATCH --job-name=rerank_llm
#SBATCH --account=torch_pr_1469_general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64GB
#SBATCH --time=8:00:00
#SBATCH --output=logs/%x-%j.out

singularity exec --nv --overlay conda-overlay.ext3:ro /share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif \
  /bin/bash -c 'source /ext3/env.sh && HF_HUB_OFFLINE=1 python -m utils.rerank_llm "$@"' _ "$@"
