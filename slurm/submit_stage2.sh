#!/usr/bin/env bash
# Queues the stage-2 head variants on T5 (docs/core-study.md): 6 recipe-1 training runs, each followed by its Clotho
# test evaluation with --record. Run on Torch from any directory: bash slurm/submit_stage2.sh
# Other runs the same way with MODEL:RUN pairs, e.g. bash slurm/submit_stage2.sh fpasst_cross_attn:t5_attn
set -euo pipefail
cd "$(dirname "$0")/.."
for pair in ${@:-fpasst_cross_4heads:t5_4heads fpasst_cross_16heads:t5_16heads fpasst_cross_2layer:t5_2layer_time \
            fpasst_cross_maxagg:t5_maxagg fpasst_cross_audioq:t5_audioq \
            fpasst_cross_selfattn_noskip:t5_selfattn_noskip}; do
  model=${pair%%:*}
  run=${pair#*:}
  if [[ -e "checkpoints/$run" ]]; then
    echo "skip $run: checkpoints/$run exists" >&2
    continue
  fi
  train=$(sbatch --parsable --job-name="$run" slurm/train.sbatch "$model" "$run")
  sbatch --parsable --dependency="afterok:${train%%;*}" slurm/evaluate.sbatch \
    --model "$model" --checkpoint "checkpoints/$run/best.pt" --record >/dev/null
  echo "$run ($model): job $train, test evaluation queued after it"
done
