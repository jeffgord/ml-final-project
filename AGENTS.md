# AGENTS.md

Notes for coding agents (and teammates) working in this repo. The full plan is in [docs/implementation-plan.md](docs/implementation-plan.md); read it first. General repo setup (local venv, NYU HPC environment, Clotho download) is in [docs/setup.md](docs/setup.md). How to run each model (weights, evaluation, checks) is in its own doc under [docs/models/](docs/models/), e.g. [docs/models/dual_encoder.md](docs/models/dual_encoder.md); add one per new model. Keep these in sync when commands or paths change.

## Project in one paragraph

NYU Machine Listening (CS-GY 6933) final project on DCASE language-based audio retrieval (text query → ranked Clotho clips). We rebuild Calvet & Torre's (DCASE 2025) cross-attention model on top of Primus & Widmer's public code ([salsa](https://github.com/OptimusPrimus/salsa)), then give the cross-attention finer audio tokens (PaSST patches, fPaSST frames, BEATs patches) instead of Calvet's ≤3 tokens per clip. Calvet & Torre released no code.

## Repo layout

- `references/`: upstream repos as git submodules, read-only, for looking at their code. Currently only `references/salsa` (pinned at `983b450`, Oct 2024). Never edit or run code inside `references/`.
- Code we run is adapted from `references/` into our own layout (`data/`, `models/`, `utils/`), rewritten freely to keep it small (no need to mirror upstream structure). Each adapted file starts with a comment naming the source files and commit.
- `data/clotho.py`: Clotho v2. `Clotho` has one item per clip (audio zero-padded to 30 s) and the 5 captions per clip in `.captions`; it is what evaluation uses. `ClothoCaptions(clips)` wraps it for training with one item per caption (`clip` = index of its clip). Reads from `SHARED_DATA_DIR` (hard-coded: Jeff's `/scratch/jg5837/ml-final-project/data` on Torch, readable by every Torch user via NFSv4 ACLs on `EVERYONE@`, see [docs/setup.md](docs/setup.md)) when that folder is visible, else from the repo's own `data/` (filled by `data/download_clotho.sh`). No other path configuration. Audio is resampled to 32 kHz once and cached in `<data dir>/clotho_v2_<split>_32k.hdf`; teammates only read Jeff's caches, so all three splits must already be cached there (they are, as of Dec 7). `slurm/download.sbatch` skips the Clotho download when the shared copy's `LICENSE` (downloaded last) is readable. Scratch purges files not accessed for 60 days.
- `models/`: one file per model. `models/__init__.py` has the `MODELS` registry (name → class), `load_model(name, state_dict_path)` and `load_salsa(path)`.
  - `models/passt.py`: PaSST-S (`passt_s_p16_s16_128_ap468`) and its log-mel front end. Parameter names match upstream so pretrained and salsa weights load. `forward` returns `(clip_embedding, token_grid)`.
  - `models/dual_encoder.py`: `DualEncoder` (T1) and `load_salsa_checkpoint` for `passt_roberta.ckpt` (renames salsa's keys, refuses checkpoints whose saved settings differ from what the model hard-codes).
- Model interface: every model implements `encode_audio(audio, audio_length)`, `encode_text(captions)` and `score(audio, text) -> (n_audio, n_text)`. `utils/evaluate.py` uses only these, so a cross-attention model fits by returning token sequences from the encoders and doing the attention in `score`.
- `utils/evaluate.py`: loads `--model NAME --checkpoint STATE_DICT` or `--salsa-checkpoint`, scores all captions against all clips, prints mAP@10, R@1/5/10 and encode/score times as JSON, and, with `--record`, appends a row to `results.csv` (repo root, committed) with date, git commit, an uncommitted-changes flag, and the training run name and recipe read from `run.json` next to `--checkpoint` (blank without one, e.g. salsa's checkpoint). Run with `python -m utils.evaluate ...`.
- `results.csv`: every evaluation run made with `--record`, one row each. Results tables in the report come from here, never retyped by hand. Keep it at the repo root (the user doesn't want a folder for a single file).
- `utils/train.py`: recipe 1 (salsa's Clotho-only stage 1). `python -m utils.train --model NAME --name RUN` trains on Clotho train with one item per caption, evaluates on val after every epoch with `utils.evaluate.evaluate`, prints val loss (the same contrastive loss on val in fixed shuffled batches of 64, from `evaluate(..., return_scores=True)`, no extra encoding; salsa logs this too but selects by mAP@10), and saves `checkpoints/<RUN>/best.pt` (best val mAP@10) and `last.pt` as state dicts. It also writes `checkpoints/<RUN>/run.json` at the start (run, model, `RECIPE` constant, seed, commit, Slurm job id, settings) and appends one row per epoch to `checkpoints/<RUN>/history.csv` (train/val loss, val metrics as fractions, end-of-epoch lr, train seconds, new-best flag). Only `*.pt` is git-ignored, so commit `run.json` and `history.csv` after a run. When recipe 2 is added, `RECIPE` must reflect what actually ran. It uses only `encode_audio`, `encode_text` and `score`, so new models need no training changes. Settings are module constants (batch 64, 20 epochs, AdamW lr 2e-5, cosine to 1e-7 by epoch 15, tau 0.05, bfloat16). On HPC: `sbatch slurm/train.sbatch MODEL RUN`. Then score the test split with `sbatch slurm/evaluate.sbatch --model MODEL --checkpoint checkpoints/<RUN>/best.pt --record`. First HPC run (T1, Dec 6, L40S): ~200 s of training per epoch (299 steps), validation ~7 s, so 20 epochs take about 70–80 min; caching train audio took 1 min 52 s and val 27 s on first use. Step-0 loss is ~4.2 (≈ ln 64, as expected at chance). Result (`checkpoints/t1_recipe1/best.pt`, seed 409194): best val mAP@10 29.94 (19th epoch, plateaued after the lr hit 1e-7 at epoch 15), test mAP@10 30.43 / R@1 18.45 / R@5 45.91 / R@10 60.42, vs. salsa's 28.20 (README) / 28.93 (paper). Training code checks out. That run predates `run.json`/`history.csv` (its curve is only in its Slurm log), and its test row was not in `results.csv` as of Dec 7.
- Run everything from the repo root with `python -m` (imports are `from data.clotho ...`, `from models ...`).
- HPC is NYU's Torch cluster. The team's Slurm account is `torch_pr_1469_general` (hard-code it in job scripts and docs). HPC steps are in [docs/setup.md](docs/setup.md).
- `.venv/`: the local Python environment (venv, not conda; git-ignored).
- `slurm/`: Slurm job scripts for NYU Torch: `download.sbatch`, `train.sbatch MODEL RUN`, and `evaluate.sbatch`, which passes all its arguments to `utils.evaluate` (no need for an interactive GPU shell). Submit from the repo root. Every job script writes its log to `logs/%x-%j.out` (`#SBATCH --output=logs/%x-%j.out`); `logs/` is git-ignored except `.gitkeep`, which keeps the folder (Slurm won't create it). `slurm/latest.sh` follows the newest log.
- `*.ext3`: Singularity overlay images for the HPC conda environment can live in the repo root (git-ignored).
- `checkpoints/`: downloaded or trained weights (git-ignored). `checkpoints/download_salsa.sh` fetches salsa's `passt_roberta.ckpt`. Pretrained encoder weights (PaSST via torch hub, RoBERTa via Hugging Face) download into `checkpoints/pretrained/` (`PRETRAINED_DIR` in `models/passt.py`, passed as `model_dir`/`cache_dir`).
- Data, checkpoints, caches and runs live inside the repo folder but never go in git (see `.gitignore`). No environment variables for paths, and nothing stored in `~/.cache`: the user wants everything inside the repo folder (environment variables break with several projects at once).
- `references/` is empty after a plain clone; run `git submodule update --init` only where you want to read upstream code. Our code never imports from it, so HPC doesn't need it.
- salsa has no LICENSE file (checked at `983b450`), so keep the attribution lines on anything copied from it.

## Hard rules

- **Do not write report text.** The course requires the report to be in the team's own words, with no LLMs. Agents may help with code, figures, tables of numbers and checking facts, not report prose.
- **One shared training recipe per comparison** (see plan). Never compare models trained with different recipes in the same table block. Within a recipe, encoder-specific settings may differ between encoders but must be identical for models that share an encoder (e.g. T1–T3), and every model gets the same tuning budget.
- **Report on the Clotho v2 test split** (1,045 clips, 5,225 captions). Validation split is for checkpoint selection only. Never train on test.
- **Only state facts you checked** in code or a paper; say when something is a guess.

## How to verify

- No local GPU. A smoke test with random weights, fake Clotho audio, a stub text encoder and a fake salsa checkpoint ran `utils/evaluate.py` end to end on CPU with both `--checkpoint` and `--salsa-checkpoint`, and the metric function gives 1.0 for perfect rankings and 0.5 mAP@10 when the right clip is always ranked 2nd. It is not in the repo; rerun something similar after big changes.
- Checked on HPC: PaSST's pretrained weights load strictly into `models/passt.py`. RoBERTa-large loads with only its unused `lm_head` keys reported as unexpected (expected: we use the encoder only).
- Checked on HPC (Dec 5, 2026, L40S): `passt_roberta.ckpt` loads (all weights matched; skipped only salsa-only `tau`, `audio_token`, `timing_tau`, `posencode.*`), and `python -m utils.evaluate --salsa-checkpoint checkpoints/passt_roberta.ckpt` gives mAP@10 40.08 / R@1 27.64 / R@5 57.00 / R@10 70.45, vs. salsa's README 40.11 / 27.69 / 57.05 / 70.50. Our evaluation pipeline reproduces salsa.
- Timing on that run: caching test audio 43 s (first run only), audio encoding 3 min 44 s for 1,045 clips (6.8 s per batch of 32), text 2 s for all 5,225 captions, scoring 0.4 s. The slow audio was the data loader's 8 worker processes: with none, encoding all 1,045 test clips takes 6.2 s (checked Dec 6). Per batch of 32 clips: reading from the HDF cache 0.15 s, PaSST forward 0.1 s in fp16 (0.34 s fp32), mel 0.006 s.

## Where our code differs from salsa

- Eval embeds each clip once and each caption once (salsa embeds every clip 5 times, once per caption). Results should be identical because eval is deterministic.
- Clips longer than 30 s are truncated instead of randomly cropped (Clotho clips are 15–30 s, so this should rarely matter).

## Facts checked in code

**salsa (Primus & Widmer)**
- PaSST wrapper: `return_sequence=False` (default) returns `(CLS + dist) / 2`, one vector per 10 s window. `return_sequence=True` returns the token grid `(B, freq, time, 768)`.
- `forward_audio` averages over frequency (`.mean(1)`). Clips are cut into 10 s windows (`segment_length=10`, `hop_length=10`).
- Code structure: one big entry script `experiments/ex_dcase24.py` (~1,200 lines) built on sacred (config via `with key=value`), PyTorch Lightning and wandb. It imports every dataset (Clotho, AudioCaps, WavCaps, AudioSet), so copying only the Clotho path means trimming imports.
- Eval command: `cmd_test_on_clothov2` loads the checkpoint with `strict=False` and runs `trainer.test` on the Clotho `evaluation` split. `strict=False` can hide missing weights, so check the load.
- Gotchas: `wandb.login()` runs at import time, even for eval (set `WANDB_MODE=offline` or `disabled` if you don't want an account). It imports `nltk.corpus.stopwords`, which needs the NLTK stopwords data downloaded. Data root is `directories.data_dir`, default the current directory, and it expects `<data_dir>/clotho_v2/{development,validation,evaluation}/` plus the caption and metadata CSVs (from `scripts/download_clothov2.sh`).
- Environment: `environment.yml` is a full conda export pinned to Python 3.11 and CUDA 11.8 for linux-64, so it won't install as-is on a Mac.
- Temperature: `initial_tau=0.05`, frozen by default. Optional `sequence_model` transformer exists but has `num_layers=0` by default.
- Released checkpoint `passt_roberta.ckpt` (via `scripts/download_checkpoint.sh`): README expects **40.11 mAP@10** on Clotho test.
- Clotho-only training per README, single A40: stage 1 → **28.20**, stage 2 (distillation) → **29.94** mAP@10. Batch 64, 20 epochs, 1 warm-up epoch, cosine decay ending at epoch 15 (`rampdown_stop=15`, then min_lr 1e-7), seed 409194. Learning rate is updated every step from the fractional epoch.
- Distillation targets are not shipped. Generate them with `cmd_generate_embeddings` from a trained checkpoint, then train with `distill_from=<model>`, `distill_weight`, `loss_weight`.
- AudioCaps audio is not publicly downloadable (README says to ask the author; unofficial YouTube scrapers exist). WavCaps has a download script.

**PaSST (`passt_s_p16_s16_128_ap468`)**: 32 kHz, 128 mels, hop 320 (100 frames/s), 16×16 patches, no overlap → **8 freq × 62 time tokens per 10 s**, 768-dim.

**fPaSST** ([fschmid56/PretrainedSED](https://github.com/fschmid56/PretrainedSED), `models/frame_passt/`): 16 kHz input (so max 8 kHz), 128 mels, hop 160. A conv stem downsamples time by 4, then patches span the whole frequency axis → **1 × 250 tokens per 10 s (25/s, 40 ms)**, 768-dim. Time position embedding length is 250, so it still works in 10 s windows. `forward` returns frame tokens `x[:, 2:]` (CLS/dist dropped). Pretrained on AudioSet including frame-level (strong) labels; no audio–text checkpoint exists.

**DCASE 2025 baseline** (CPJKU/dcase2025_task6_baseline): PaSST output taken per 10 s segment (`[-1]`, "embedding, not token"), so ≤3 vectors per clip. This is the token granularity Calvet & Torre's attention operated on.

## Facts from papers

- **BEATs:** 8 × 62 patch tokens per 10 s (Schmid et al., arXiv 2409.09546, which also lists fPaSST at 250 tokens per 10 s). The PretrainedSED repo also has frame-level BEATs, ATST-F, M2D and ASiT checkpoints.
- **Calvet & Torre (DCASE 2025 workshop):** text tokens are queries, audio tokens are keys/values; 8 heads, joint dim 1024; caption score = mean cosine over text tokens. Trained end-to-end from pretrained PaSST + RoBERTa-large, not from a trained dual encoder. Adam, lr 2e-5 → 1e-7 cosine after 1 warm-up epoch; batch 64 for Clotho-only; then distillation following Primus. Token-level batch had to drop to 96 (from 128) on the full dataset for memory. Best single model was the dual encoder (41.66 mAP@10). Frozen encoders hurt a lot (token-level 24.18).
- **Primus & Widmer (DCASE 2024, 1st place):** L = L_sup + λ·L_dist, τ = 0.05, λ = 1; targets = averaged similarity matrices of 3 stage-1 models (PaSST, ATST, MobileNet + RoBERTa-large).
- **Primus et al. paper (arXiv 2408.11641):** training data ClothoV2 (3,840 train clips), AudioCaps (51,308) and WavCaps (403,050, GPT-written captions), with WavCaps clips overlapping Clotho's evaluation splits removed. Clotho-only PaSST stage 1: 28.93 mAP@10; distilling from a 3-model ensemble gives 31.25, self-distillation from one model 30.18. Full-data recipe: pretrain on all three, then fine-tune on Clotho with L_sup + L_dist → PaSST 40.14 mAP@10 / R@1 27.69, which matches salsa's README numbers for the released checkpoint (the paper doesn't name the row as the release). Stage 1: Adam, 20 epochs, 1 warm-up epoch, lr 2e-5 → 1e-7 cosine, batch 64. No augmentation besides PaSST's patchout (and ATST frequency warping); no text augmentation.
- **TACOS (Primus et al., arXiv 2505.07609, WASPAA 2025):** 12,358 Freesound clips (15–30 s, 76.6 h) with 47,748 timestamped captions (one sound each) plus one GPT-4o-mini clip-level caption per file; 10,358 train / 2,000 test. Zenodo record 15379789, 1.6 GB with audio included; captions CC BY 4.0, audio under per-file Freesound licenses. Adding the clip-level captions to Clotho training gave +1.2 mAP@10 on Clotho test (29.29 → 30.53, ASiT encoder, single run). The paper excludes files overlapping Clotho's validation/test splits but doesn't say how; their loader drops IDs listed in a DCASE 2025 exclusion file.
- **Other caption datasets:** AudioCaps audio exists only on YouTube (unofficial scraper packages; some clips missing). MACS has 3,930 TAU urban-scene files with captions; its audio is a separate download.
- **Clotho v2:** clips 15–30 s; train 3,839 clips / 19,195 captions; val and test 1,045 / 5,225 each. Each caption has one correct clip, so mAP@10 equals MRR@10.

## Design decisions already made

- Fine tokens: per 10 s window, adaptive average pool to **4 freq × 10 time** (1 token/s). fPaSST has no frequency axis → 1 × 10. Concatenate windows, add a clip-level time position encoding.
- Two training recipes, settled Dec 6 (table in the plan): recipe 1 is salsa's Clotho-only stage 1 (fine-tune everything, contrastive loss, patch dropping, AdamW 2e-5, 20 epochs over captions); recipe 2 adds TACOS, order captions with reversed-order hard negatives, and a time-restricted loss for T3 (run with and without). One seed per model; bootstrap intervals on comparisons. No distillation in either recipe: the natural teacher (salsa's released checkpoint) has T1's architecture, so it isn't neutral between models. Distilling T1 and T3 is an extra experiment after recipe 1. Recipe 2 adds TACOS.
- Model list T1–T7 and priorities: see plan.

## Pitfalls

- Job logs are kept quiet on purpose: `models/dual_encoder.py` silences Hugging Face warnings, progress bars and RoBERTa's load report, and `utils/evaluate.py` shows progress bars only in an interactive shell. If a library problem seems hidden, turn these back on.
- Don't use DataLoader worker processes (`num_workers > 0`) without timing them. On HPC's Python 3.14 they start with `forkserver` and made audio encoding ~35× slower; they also can't copy a `Clotho` whose HDF file is already open ("h5py objects cannot be pickled") or a script piped in through stdin.

- Mixup, time shifting and random cropping can break captions about timing ("…at the end"). Prefer frequency masking, patchout or gain changes.
- Cross-attention scores every caption–clip pair (~5.5M on test). Batch the scoring, cache audio tokens and time it; don't assume dual-encoder speed.
- Raw PaSST patches are ~1,500 tokens per 30 s clip. Pool before attention or memory blows up.
- If WavCaps is added, drop clips that overlap with Clotho (DCASE rules forbid Freesound overlap with evaluation data).
- Expect ~28 mAP@10 for T1 with recipe 1 (salsa's Clotho-only stage 1: 28.20 README, 28.93 paper); that is the training-code check. Lower than published numbers is expected: those use AudioCaps, WavCaps and distillation.
