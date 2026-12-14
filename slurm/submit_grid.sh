#!/usr/bin/env bash
# Queues the stage-1 token grid (docs/core-study.md): 15 recipe-1 training runs, each followed by its Clotho test
# evaluation with --record. Run on Torch from any directory: bash slurm/submit_grid.sh [encoder...]
# (default: passt fpasst beats). Run names follow each encoder's baseline: t3_*, t5_*, t7b_*.
set -euo pipefail
cd "$(dirname "$0")/.."
for enc in ${@:-passt fpasst beats}; do
  case $enc in
    passt) base=passt_cross; prefix=t3 ;;
    fpasst) base=fpasst_cross; prefix=t5 ;;
    beats) base=beats2_cross; prefix=t7b ;;
    *) echo "Usage: $0 [passt] [fpasst] [beats]" >&2; exit 2 ;;
  esac
  for variant in _02tps _02tps_max _max _4tps _4tps_max; do
    model=$base$variant
    run=$prefix$variant
    if [[ -e "checkpoints/$run" ]]; then
      echo "skip $run: checkpoints/$run exists" >&2
      continue
    fi
    train=$(sbatch --parsable --job-name="$run" slurm/train.sbatch "$model" "$run")
    sbatch --parsable --time=2:00:00 --dependency="afterok:${train%%;*}" slurm/evaluate.sbatch \
      --model "$model" --checkpoint "checkpoints/$run/best.pt" --record >/dev/null
    echo "$run ($model): job $train, test evaluation queued after it"
  done
done
