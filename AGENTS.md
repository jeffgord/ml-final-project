# AGENTS.md

Notes for coding agents (and teammates) working in this repo. The full plan is in [docs/implementation-plan.md](docs/implementation-plan.md); read it first.

## Project in one paragraph

NYU Machine Listening (CS-GY 6933) final project on DCASE language-based audio retrieval (text query → ranked Clotho clips). We rebuild Calvet & Torre's (DCASE 2025) cross-attention model on top of Primus & Widmer's public code ([salsa](https://github.com/OptimusPrimus/salsa)), then give the cross-attention finer audio tokens (PaSST patches, fPaSST frames, BEATs patches) instead of Calvet's ≤3 tokens per clip. Calvet & Torre released no code.

## Repo layout

- `references/`: upstream repos as git submodules, read-only, for looking at their code. Currently only `references/salsa` (pinned at `983b450`, Oct 2024). Never edit or run code inside `references/`.
- Code we run or modify is copied out of `references/` into our own tree. Copy only the files we actually use, and put one line at the top of each copied file naming the source path and commit, so `diff` against the submodule shows our changes.
- After cloning, run `git submodule update --init` (or clone with `--recursive`), otherwise `references/` is empty.
- salsa has no LICENSE file (checked at `983b450`), so keep the attribution lines on anything copied from it.

## Hard rules

- **Do not write report text.** The course requires the report to be in the team's own words, with no LLMs. Agents may help with code, figures, tables of numbers and checking facts, not report prose.
- **One fixed training recipe for every model in the main table** (see plan). Never compare models trained with different recipes in the same table block.
- **Report on the Clotho v2 test split** (1,045 clips, 5,225 captions). Validation split is for checkpoint selection only. Never train on test.
- **Only state facts you checked** in code or a paper; say when something is a guess.

## Facts checked in code

**salsa (Primus & Widmer)**
- PaSST wrapper: `return_sequence=False` (default) returns `(CLS + dist) / 2`, one vector per 10 s window. `return_sequence=True` returns the token grid `(B, freq, time, 768)`.
- `forward_audio` averages over frequency (`.mean(1)`). Clips are cut into 10 s windows (`segment_length=10`, `hop_length=10`).
- Environment: `environment.yml` is a full conda export pinned to Python 3.11 and CUDA 11.8 for linux-64, so it won't install as-is on a Mac.
- Temperature: `initial_tau=0.05`, frozen by default. Optional `sequence_model` transformer exists but has `num_layers=0` by default.
- Released checkpoint `passt_roberta.ckpt` (via `scripts/download_checkpoint.sh`): README expects **40.11 mAP@10** on Clotho test.
- Clotho-only training per README, single A40: stage 1 → **28.20**, stage 2 (distillation) → **29.94** mAP@10. Batch 64, 20 epochs, cosine decay, 1 warm-up epoch.
- Distillation targets are not shipped. Generate them with `cmd_generate_embeddings` from a trained checkpoint, then train with `distill_from=<model>`, `distill_weight`, `loss_weight`.
- AudioCaps audio is not publicly downloadable (README says to ask the author). WavCaps has a download script.

**PaSST (`passt_s_p16_s16_128_ap468`)**: 32 kHz, 128 mels, hop 320 (100 frames/s), 16×16 patches, no overlap → **8 freq × 62 time tokens per 10 s**, 768-dim.

**fPaSST** ([fschmid56/PretrainedSED](https://github.com/fschmid56/PretrainedSED), `models/frame_passt/`): 16 kHz input (so max 8 kHz), 128 mels, hop 160. A conv stem downsamples time by 4, then patches span the whole frequency axis → **1 × 250 tokens per 10 s (25/s, 40 ms)**, 768-dim. Time position embedding length is 250, so it still works in 10 s windows. `forward` returns frame tokens `x[:, 2:]` (CLS/dist dropped). Pretrained on AudioSet including frame-level (strong) labels; no audio–text checkpoint exists.

**DCASE 2025 baseline** (CPJKU/dcase2025_task6_baseline): PaSST output taken per 10 s segment (`[-1]`, "embedding, not token"), so ≤3 vectors per clip. This is the token granularity Calvet & Torre's attention operated on.

## Facts from papers

- **BEATs:** 8 × 62 patch tokens per 10 s (Schmid et al., arXiv 2409.09546, which also lists fPaSST at 250 tokens per 10 s). The PretrainedSED repo also has frame-level BEATs, ATST-F, M2D and ASiT checkpoints.
- **Calvet & Torre (DCASE 2025 workshop):** text tokens are queries, audio tokens are keys/values; 8 heads, joint dim 1024; caption score = mean cosine over text tokens. Trained end-to-end from pretrained PaSST + RoBERTa-large, not from a trained dual encoder. Adam, lr 2e-5 → 1e-7 cosine after 1 warm-up epoch; batch 64 for Clotho-only; then distillation following Primus. Token-level batch had to drop to 96 (from 128) on the full dataset for memory. Best single model was the dual encoder (41.66 mAP@10). Frozen encoders hurt a lot (token-level 24.18).
- **Primus & Widmer (DCASE 2024, 1st place):** L = L_sup + λ·L_dist, τ = 0.05, λ = 1; targets = averaged similarity matrices of 3 stage-1 models (PaSST, ATST, MobileNet + RoBERTa-large).
- **Clotho v2:** clips 15–30 s; train 3,839 clips / 19,195 captions; val and test 1,045 / 5,225 each. Each caption has one correct clip, so mAP@10 equals MRR@10.

## Design decisions already made

- Fine tokens: per 10 s window, adaptive average pool to **4 freq × 10 time** (1 token/s). fPaSST has no frequency axis → 1 × 10. Concatenate windows, add a clip-level time position encoding.
- Distillation teacher: salsa's released checkpoint, run once; the same targets for every model.
- Model list T1–T7 and priorities: see plan.

## Pitfalls

- Mixup, time shifting and random cropping can break captions about timing ("…at the end"). Prefer frequency masking, patchout or gain changes.
- Cross-attention scores every caption–clip pair (~5.5M on test). Batch the scoring, cache audio tokens and time it; don't assume dual-encoder speed.
- Raw PaSST patches are ~1,500 tokens per 30 s clip. Pool before attention or memory blows up.
- If WavCaps is added, drop clips that overlap with Clotho (DCASE rules forbid Freesound overlap with evaluation data).
- Expect ~28–30 mAP@10 with Clotho-only training. Lower than published numbers is expected, not a bug, as long as the released checkpoint reproduces 40.11 in our eval.
