# Core study: audio tokens and cross-attention head

Dec 13, 2026. This replaces the sweeps in [the old plan](implementation-plan.md); everything about the main experiments lives here now.

The report is built around the project's two modifications and their hyperparameters. Order pairs, TACOS, multisound and distillation are side experiments and stay out of the main tables.

**Design.** Two stages, in the order the model runs. Stage 1 is a full grid over the audio tokens (encoder × tokens per second × pooling), using Calvet & Toledano's head unchanged. Stage 2 tunes the head on the best stage-1 cell, changing one setting at a time from that baseline; winners are not chained. Everything uses recipe 1 with the default seed, picks its checkpoint on val, and is scored on Clotho test with a paired bootstrap CI against its stage baseline (`utils/bootstrap.py`). Limitations to state in the report: interactions between head settings are not tested, and stage-1 choices are not re-tuned after stage 2.

**Seed noise.** T3 with three seeds gets best val mAP@10 of 28.70, 28.71 and 29.36, and T5 with two gets 30.54 and 30.18. So differences under about 0.7 on val are within seed noise. Rule: keep the baseline setting unless an alternative beats it on val by more than that. Report every run either way.

**Why recipe 1.** All existing sweep runs are recipe 1, a TACOS epoch takes at least twice as long, and the deadline is Dec 15. Optional: retrain only the final model with `--tacos` as one extra, separately labeled row.

## Stage 1: audio tokens (paper's head)

A full grid: encoder × tokens per second (0.2, 1, 4) × pooling, with everything else fixed (Calvet & Toledano's head, 4 frequency rows for PaSST and BEATs, clip-level time encoding). Pooling is applied inside each 10 s window, over time (and over frequency within each of the 4 rows), so 0.2 tokens/s is 2 tokens per window (one per 5 s) and 4 tokens/s is 40 (480 per 30 s clip for PaSST and BEATs, 4× T3: check GPU memory on the first run). For scale, the paper (T2) is 0.1 tokens/s.

Reference rows outside the grid: T2 (Calvet & Toledano as published, ≤3 window tokens, `t2_recipe1` 29.32) and each encoder's dual encoder (T1, T4, `t6b_recipe1`).

Best val mAP@10, or "new" for runs still to train. Existing cells: `t3_recipe1`, `t5_recipe1`, `t7b_recipe1`.

**PaSST**

| Pooling | 0.2 tokens/s | 1 token/s | 4 tokens/s |
| --- | --- | --- | --- |
| Average | 28.83 | 28.70 | 28.65 |
| Max | 29.35 | 29.32 | 28.95 |

**fPaSST**

| Pooling | 0.2 tokens/s | 1 token/s | 4 tokens/s |
| --- | --- | --- | --- |
| Average | 29.96 | 30.54 | 30.30 |
| Max | 30.29 | 30.37 | 30.43 |

**BEATs**

| Pooling | 0.2 tokens/s | 1 token/s | 4 tokens/s |
| --- | --- | --- | --- |
| Average | new | 27.26 | new |
| Max | new | new | new |

Code: each encoder's cross model takes `tokens_per_second` and `pool` ('avg' or 'max'; max skips patches dropped by patchout or padding), and the grid is registered at the bottom of `models/__init__.py` as `<baseline>_02tps`, `_02tps_max`, `_max`, `_4tps`, `_4tps_max` (e.g. `fpasst_cross_4tps_max`). Submit all 15 on Torch with `bash slurm/submit_grid.sh` (or only some encoders: `bash slurm/submit_grid.sh fpasst passt`); each run is named after its baseline (`t3_`, `t5_`, `t7b_` + the suffix) and its test evaluation is queued after it with `--record`. Checked on CPU (Dec 13): token shapes and masks for all 15, average pooling unchanged, max pooling ignores dropped patches. Not yet run on a GPU, so watch memory on the 4 tokens/s runs.

15 new runs: 10 PaSST and fPaSST (about 1.2 h each at 1 token/s) and 5 BEATs (about 3.7 h each, `beats2_cross`); 4 tokens/s may be slower. The grid's best cell is the stage-2 baseline.

After the grid: attention pooling (one learned query per output token, attending over the patches in its cell) on each encoder's best token rate, 3 runs, compared with that rate's best fixed pooling. Best rates on val: PaSST 0.2 tokens/s, fPaSST 1 token/s, BEATs pending. Code: `pool = 'attn'` in `PaSSTCross`/`FPaSSTCross` (queries zero-initialized, so training starts from average pooling; dropped patches are skipped), registered as `passt_cross_02tps_attn` and `fpasst_cross_attn`, runs `t3_02tps_attn` and `t5_attn`, submitted with `bash slurm/submit_stage2.sh passt_cross_02tps_attn:t3_02tps_attn fpasst_cross_attn:t5_attn`. Checked on CPU (Dec 14): zero queries give exactly average pooling, gradients reach the queries. BEATs needs the same in `BeatsEncoder.pool_windows` once its best rate is known. Results (val): `t3_02tps_attn` 29.02 (vs 28.83 average, 29.35 max at 0.2 tokens/s), `t5_attn` 30.28 (vs 30.54 average, 30.37 max at 1 token/s).

Already run, outside the grid (supporting): PaSST at 0.5 and 2 tokens/s (`t3_05tps` 28.88, `t3_2tps` 29.23), PaSST frequency rows 1 / 2 / 8 (`t3_1row` 28.88, `t3_2rows` 28.96, `t3_8rows` 28.46), time encoding off (`t3_notime` 28.94, `t5_notime` 30.41), fPaSST at 5 tokens/s without time encoding (`t5_5tps` 30.54).

## Stage 2: head (on the best stage-1 cell)

Baseline: the best stage-1 cell, currently `t5_recipe1` (fPaSST, 1 token/s, average), unless another cell beats it by more than seed noise. Every stage-2 run uses that exact baseline.

| Question | Settings | Runs | Val mAP@10 (baseline `t5_recipe1` 30.54) |
| --- | --- | --- | --- |
| Heads | 4 / 8 / 16 | `t5_4heads`, `t5_16heads` | 30.21, 30.25 |
| Layers | 1 / 2 | `t5_2layer_time` | 30.75. `t5_2layer` exists, but without time encoding (30.37 vs `t5_notime` 30.41) |
| Aggregation over caption tokens | mean (eq. 7) / learned weights / max | `t5_weighted` (30.39), `t5_maxagg` | 30.39, 29.55 |
| Self-attention among caption tokens after cross-attention | off / on | `t5_selfattn_noskip` | 29.51. The first version, `t5_selfattn` (20.86), added each word's own projection W_q(T_i) to the head's output, so the output partly matched its own word whatever the audio (at initialization the score varied ~10× less across clips than the paper head's). The fix keeps W_q(T_i) as input to the self-attention but not in the output, and starts exactly as the paper's head |
| Attention direction | text queries (paper) / audio queries | `t5_audioq` | 26.85. Audio tokens attend to caption tokens, and the score is the mean cosine between each audio token and its output, over real (unmasked) audio tokens |

Code: `models/fpasst_cross.py` (bottom) with the new heads `MaxCalvetHead` and `AudioQueryCalvetHead` in `models/calvet.py`; registry names `fpasst_cross_4heads`, `_16heads`, `_2layer`, `_maxagg`, `_audioq`, `_selfattn_noskip`. Submit all 6 on Torch with `bash slurm/submit_stage2.sh` (skips runs that exist). Checked on CPU (Dec 13): shapes, padding masks, chunking and gradients. They are built on `t5_recipe1`'s settings; if the grid picks another cell, set its `tokens_per_second`/`pool` on these classes before submitting.

Repeated on PaSST's best stage-1 cell (0.2 tokens/s, max pooling, baseline `t3_02tps_max`, val 29.35), Dec 14: the same 7 head settings (including learned weights), registered as `passt_cross_02tps_max_<setting>` (`4heads`, `16heads`, `2layer`, `maxagg`, `audioq`, `selfattn_noskip`, `weighted`), runs `t3_02tps_max_<setting>`. Submit with `bash slurm/submit_stage2.sh` and those `MODEL:RUN` pairs. BEATs follows once its grid is in.

Cut on purpose: full transformer block, joint dimension, late fusion with a dual encoder.

## To do

- New runs: 15 in the grid, 3 attention-pooling, 6 in stage 2. Stage 2 waits for stage 1's best cell.
- Score every core run on test with `--record`, including the older T3 sweep runs that have no test row yet, so each has a `test_ranks.txt` for bootstrap.
- Report tables: the stage-1 grids as above, and stage 2 as one row per setting with val, test and the bootstrap difference vs its baseline.
