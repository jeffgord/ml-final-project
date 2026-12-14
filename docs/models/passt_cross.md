# PaSST cross-attention with fine tokens (T3)

Code: [models/passt_cross.py](../../models/passt_cross.py), class `PaSSTCross`, registered as `passt_cross`. It is T2 ([calvet.md](calvet.md)) with T2's encoders, head and text tokens, but 120 audio tokens per 30 s clip instead of 3.

- **Audio tokens:** per 10 s window, PaSST's 8 freq × 62 time patch grid is average-pooled to 4 × 10 (1 token per second, 4 frequency rows; adaptive pooling, so time cells hold 6–7 patches and neighbouring cells share one). Windows are joined time-major with frequency fastest (token `4·second + row`, the same order as T7), the clip-level time encoding from `models/fine_tokens.py` (shared with T5) is added, and seconds past the end of the audio are masked with `second_mask`.
- **Patchout:** in training PaSST drops 15 of 62 time slices and 2 of 8 frequency rows. `PaSST.forward` now returns the token grid at full 8 × 62 size with zeros at dropped patches, plus a `kept` mask, so each cell averages only its kept patches by their original position. A cell with no kept patches (e.g. both rows of a frequency band dropped) is masked. In eval nothing is dropped.

```bash
sbatch slurm/train.sbatch passt_cross t3_recipe1
```
```bash
sbatch slurm/evaluate.sbatch --model passt_cross --checkpoint checkpoints/t3_recipe1/best.pt --record
```

Checks (Dec 10, CPU, random weights, stub text tokens): pooling matches a slow per-cell reference to 1e-7 with patchout rows and columns dropped; masks are right for full and half-length clips and for empty cells; a bf16 training step through a real PaSST gives finite scores and gradients in PaSST and the head; eval keeps 120 tokens for a 30 s clip and 60 for a 15 s one; T2's window tokens are unchanged by the `PaSST.forward` change. Not run on MPS: its adaptive pooling refuses non-divisible sizes (62 → 10); CUDA and CPU are fine. Not yet measured: GPU memory and time per training step.

## Sweep variants (recipe 1)

First part of the plan's T3 sweeps, one setting changed each, all in [models/passt_cross.py](../../models/passt_cross.py). Choose between them on validation mAP@10 (`checkpoints/<run>/history.csv`), not test; they go in a separate table from the main comparison.

| Registered name | Change from `passt_cross` | Tokens per 30 s clip |
| --- | --- | --- |
| `passt_cross_notime` | no clip-level time encoding (as T5's `fpasst_cross_notime`) | 120 |
| `passt_cross_1row` | 1 frequency row | 30 |
| `passt_cross_2rows` | 2 frequency rows | 60 |
| `passt_cross_8rows` | 8 frequency rows (no frequency pooling; a row dropped by patchout is masked) | 240 |
| `passt_cross_05tps` | 0.5 tokens per second | 60 |
| `passt_cross_2tps` | 2 tokens per second | 240 |
| `passt_cross_4heads` | 4 attention heads (of 256 dims) instead of 8 | 120 |
| `passt_cross_16heads` | 16 attention heads (of 64 dims) | 120 |
| `passt_cross_2layer` | two-layer head, `CalvetHead2` from [models/fpasst_cross.py](../../models/fpasst_cross.py) (second attention layer, queries = layer-1 output + the token's own text projection); comparable with T5's `fpasst_cross_notime_2layer` | 120 |

```bash
for v in notime 1row 2rows 8rows 05tps 2tps 4heads 16heads 2layer; do sbatch slurm/train.sbatch passt_cross_$v t3_$v; done
```

Still to write: head type (full transformer layer vs. `CalvetHead`), 3+ layers, how word scores are combined, and pooling type (average / max / learned).

## Diagnostic: window tokens + fine tokens (`passt_cross_windows`)

T3 scores below T2 and T1 on test (29.29 vs. 29.88 and 30.43). This variant gives the same head T2's 3 window tokens (PaSST's clip embedding, the mean of CLS and distillation, per 10 s window, no time encoding, as in T2) followed by T3's 120 fine tokens, 123 keys/values per clip. If it matches or beats T2, T3's fine tokens are missing the clip-level summary PaSST's CLS/distillation tokens carry. Recipe 1, run name `t3_windows`.

## Variant: learned caption-token weights (`passt_cross_weighted`, `fpasst_cross_weighted`)

Calvet & Toledano's score (eq. 7) is the plain mean of cos(T_i, H_i) over the caption's real tokens, so words like "a" or "the" count as much as "dog". `WeightedCalvetHead` (in `models/calvet.py`) instead weights each token by a softmax over the caption of a learned linear map of its RoBERTa output. The map starts at zero, so training starts from the paper's head. Variants exist for T3 (`passt_cross_weighted`, run `t3_weighted`) and T5 (`fpasst_cross_weighted` in `models/fpasst_cross.py`, run `t5_weighted`). Recipe 1. Seeds move test mAP@10 by up to ~1 point, so only a clearly larger gain means anything.
