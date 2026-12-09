# BEATs retrieval on Clotho

T6 (`beats_dual`) uses the same RoBERTa-large, dual-encoder head and Recipe 1 as T1 (`primus`). T7 (`calvet_beats`) uses the project's Calvet head with fine audio tokens. The matched PaSST model for T7 is T3. T6 versus T7 measures the combined change in head and token granularity within BEATs.

## Submit on NYU Torch

With Clotho and the Singularity overlay set up, run `slurm/submit_beats.sh t6` from the repo root for the direct PaSST comparison. Use `t7` for fine tokens or `both` to queue both experiments behind a shared preparation job. The launcher prints Slurm job IDs. The individual commands below perform the same steps for custom run names.

## Prepare on NYU Torch

From the repo root on scratch, with the overlay and Clotho set up as in [setup](../setup.md), submit the CPU preparation job once.

```bash
prep=$(sbatch --parsable slurm/prepare_beats.sbatch)
echo "$prep"
```

The job downloads pretrained Iter3 to `checkpoints/pretrained/BEATs_iter3.pt`, checks its SHA-256, strictly loads its weights, caches RoBERTa-large in the repo and opens each Clotho split. Before GPU training, both models score the first training clip against its five captions on CPU. Inspect `logs/prepare-beats-<job-id>.out` if it fails. Both models use the same BEATs checkpoint. The downloader uses a revision-pinned [weight mirror](https://huggingface.co/lpepino/beats_ckpts/tree/5b53b0404df452a3a607d7e67687227730e5bad1). The encoder implementation and MIT license come from [Microsoft's release](https://github.com/microsoft/unilm/tree/31c5b904ca1bf2afb4c234a6675c683a4e5fc7cd/beats).

## Train and evaluate

In the same shell, queue either or both pairs of jobs. If preparation completed in a previous session, set `prep` to that job ID or omit the preparation dependency. Each evaluation waits for successful training. Use a fresh run name for a new trial because training writes over files under the same run name.

```bash
export HF_HUB_OFFLINE=1
t6=$(sbatch --parsable --dependency=afterok:"$prep" slurm/train.sbatch beats_dual t6_recipe1)
sbatch --dependency=afterok:"$t6" slurm/evaluate.sbatch --model beats_dual --checkpoint checkpoints/t6_recipe1/best.pt --record

t7=$(sbatch --parsable --dependency=afterok:"$prep" slurm/train.sbatch calvet_beats t7_recipe1)
sbatch --dependency=afterok:"$t7" slurm/evaluate.sbatch --model calvet_beats --checkpoint checkpoints/t7_recipe1/best.pt --record
```

Recipe 1 uses batch 64, seed 409194 and 20 epochs. Validation mAP@10 selects the checkpoint. Read epoch metrics in `checkpoints/<run>/history.csv` and test metrics in the root [results.csv](../../results.csv). The recorded T1 test row is `primus,t1_recipe1,1`. Training and evaluation wall times and GPU memory for BEATs still need measuring on Torch. Use the first epoch's training and validation times to check the job time limit.

## Audio representation

The adapter resamples 32 kHz cache entries to 16 kHz in 10-second windows, skips empty windows and masks padded patches inside the encoder. T6 averages valid patches within each window and then averages the valid window embeddings, following T1's window aggregation. T7 restores the upstream time-major grid (62 time steps by 8 frequency bands), takes a padding-aware adaptive mean to 10 by 4, and adds sinusoidal positions indexed by seconds from the clip start. Its 120 token slots cover at most 30 seconds. Padded seconds are zeroed for the Calvet head's attention mask.

The adapter runs up to four windows at a time and recomputes encoder activations in backward to control memory. Every step still scores the full caption batch. The vendored backbone uses PyTorch's seeded random generator for LayerDrop so activation recomputation repeats the same choices.
