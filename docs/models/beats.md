# BEATs retrieval on Clotho

T6 (`beats_dual`) uses the same RoBERTa-large, dual-encoder head and Recipe 1 as T1 (`primus`). T7 (`beats_cross`) uses the project's Calvet head with fine audio tokens. The matched PaSST model for T7 is T3. T6 versus T7 measures the combined change in head and token granularity within BEATs.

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

t7=$(sbatch --parsable --dependency=afterok:"$prep" slurm/train.sbatch beats_cross t7_recipe1)
sbatch --dependency=afterok:"$t7" slurm/evaluate.sbatch --model beats_cross --checkpoint checkpoints/t7_recipe1/best.pt --record
```

Recipe 1 uses batch 64, seed 409194 and 20 epochs. Validation mAP@10 selects the checkpoint. Read epoch metrics in `checkpoints/<run>/history.csv` and test metrics in the root [results.csv](../../results.csv). The recorded T1 test row is `primus,t1_recipe1,1`. Training and evaluation wall times and GPU memory for BEATs still need measuring on Torch. Use the first epoch's training and validation times to check the job time limit.

## Audio representation

The adapter resamples 32 kHz cache entries to 16 kHz in 10-second windows, skips empty windows and masks padded patches inside the encoder. T6 averages valid patches within each window and then averages the valid window embeddings, following T1's window aggregation. T7 restores the upstream time-major grid (62 time steps by 8 frequency bands), takes a padding-aware adaptive mean to 10 by 4, and adds sinusoidal positions indexed by seconds from the clip start. Its 120 token slots cover at most 30 seconds. Padded seconds are zeroed for the Calvet head's attention mask.

The adapter runs up to four windows at a time and recomputes encoder activations in backward to control memory. Every step still scores the full caption batch. The vendored backbone uses PyTorch's seeded random generator for LayerDrop so activation recomputation repeats the same choices.

## Faster encoder: `beats2_dual` and `beats2_cross`

T6 took ~950 s per training epoch (T1, T2 and T5: ~220 s), so 20 epochs take ~5.5 h. [models/beats2.py](../../models/beats2.py) is the same BEATs Iter3 encoder with the same weights, made faster:

- Attention uses PyTorch's fused `scaled_dot_product_attention`, with BEATs' gated relative position bias and the padding mask passed as an additive mask, instead of the vendored fairseq code (separate `bmm`, float softmax and masking, keeping several L×L tensors per layer for backward).
- GELU runs in bfloat16; the vendored GELU upcast to float32 and kept a float32 copy of every 3072-wide hidden layer for backward.
- All windows of a batch go through the encoder at once. The old wrapper ran 4 windows at a time and recomputed the whole forward pass in backward (~1/3 more compute); the new one recomputes only the first `RECOMPUTE_LAYERS` of the 12 layers.

[models/beats2_dual.py](../../models/beats2_dual.py) (`beats2_dual`) is T6 with this encoder, otherwise unchanged. [models/beats2_cross.py](../../models/beats2_cross.py) (`beats2_cross`) is T7 with this encoder and with `models/fine_tokens.py`'s time encoding (scaled by 0.1) and per-second mask, the ones T3 and T5 use; `beats_cross` adds its own unscaled encoding, so its results are not comparable with T3/T5. Report BEATs results from `beats2_*` runs.

Checks (Dec 10, CPU, float32, random weights with Iter3's gated relative position bias and deep norm, since the weights are not on the laptop): in eval the new encoder's window and fine tokens match the old encoder's to ~1e-6, including a clip ending inside a window; in training (dropout off) gradients of the relative position bias, gate, FFN and patch embedding match to ~3e-6 relative, also with 6 layers recomputed. `beats2_cross` gives the same tokens and mask as `beats_cross` apart from the time encoding. MPS could not time it (adaptive pooling 62 → 10, and 16 GB is too little for the no-recompute version).

Benchmark on an L40S (Dec 10, `python -m models.beats2`, real Iter3 weights, 64 clips, fine tokens, encoder alone, bfloat16 forward + backward):

| Encoder | s/step | Peak memory |
| --- | --- | --- |
| old (`models/beats.py`) | 2.75 | 3.2 GB |
| new, recompute 0 layers | out of memory | |
| new, recompute 4 layers | 1.68 | 35.0 GB |
| new, recompute 8 layers | **1.57** | 21.3 GB |
| new, recompute 12 layers | 1.68 | 11.4 GB |

`RECOMPUTE_LAYERS` is 8: fastest, and ~28 GB with RoBERTa, head and AdamW. Recomputing 4 was no faster, probably from allocator pressure near the 48 GB limit (a guess). T6 took ~3.2 s per training step with the old encoder, so a `beats2_*` epoch should take ~2 s per step (~10 min, ~3.5 h for 20 epochs); check against the first epoch of a real run.

To re-check `RECOMPUTE_LAYERS` (e.g. on another GPU type), run the benchmark (it loads the real weights, times a training step of the old encoder and of the new one recomputing 0, 4, 8 and 12 layers at batch 64, and prints peak memory; real training adds ~7 GB for RoBERTa, the head and AdamW state):

```bash
srun --account=torch_pr_1469_general --gres=gpu:1 --cpus-per-task=8 --mem=32GB --time=0:30:00 singularity exec --nv --overlay conda-overlay.ext3:ro /share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif /bin/bash -c 'source /ext3/env.sh && python -m models.beats2'
```

Then train as above with `beats2_dual` / `beats2_cross` and fresh run names (e.g. `t6b_recipe1`, `t7b_recipe1`).
