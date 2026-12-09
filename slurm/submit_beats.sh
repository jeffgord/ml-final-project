#!/usr/bin/env bash
# Queue preparation, Recipe 1 training and test evaluation. Run from any directory.
set -euo pipefail
cd "$(dirname "$0")/.."
case "${1:-}" in
  t6) models=(beats_dual); runs=(t6_recipe1) ;;
  t7) models=(calvet_beats); runs=(t7_recipe1) ;;
  both) models=(beats_dual calvet_beats); runs=(t6_recipe1 t7_recipe1) ;;
  *) echo "Usage: $0 t6|t7|both" >&2; exit 2 ;;
esac
for run in "${runs[@]}"; do
  if [[ -e "checkpoints/$run" ]]; then
    echo "checkpoints/$run already exists. Use the individual sbatch commands with a fresh run name." >&2
    exit 1
  fi
done

prep=$(sbatch --parsable slurm/prepare_beats.sbatch)
echo "Preparing weights and data: $prep"
for i in "${!models[@]}"; do
  model=${models[i]}
  run=${runs[i]}
  train=$(sbatch --parsable --export=ALL,HF_HUB_OFFLINE=1 --dependency="afterok:${prep%%;*}" slurm/train.sbatch "$model" "$run")
  echo "$run training: $train"
  sbatch --export=ALL,HF_HUB_OFFLINE=1 --dependency="afterok:${train%%;*}" slurm/evaluate.sbatch \
    --model "$model" --checkpoint "checkpoints/$run/best.pt" --record
done
