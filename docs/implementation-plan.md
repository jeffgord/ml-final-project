# LBAR Final Project: Implementation Plan

Dec 2, 2026

## Goal

We test whether cross-attention helps text-to-audio retrieval when the audio is split into many small tokens instead of a few big ones.

Calvet & Torre (DCASE 2025) added cross-attention between caption words and audio tokens. But their audio encoder (PaSST) gave only one token per 10 s window, so a 30 s clip had at most 3 tokens. That is too coarse for captions like "a baby crying at the end." They did not release code.

Our plan, as agreed with the professor:

1. Rebuild Calvet & Torre's cross-attention on top of Primus & Widmer's public code ([salsa](https://github.com/OptimusPrimus/salsa)).
2. Replace the 3 coarse tokens with finer tokens, and try more than one audio encoder (PaSST, fPaSST, BEATs).

## Training recipe (draft, not settled)

We haven't decided the training strategy yet. The settings below are a starting proposal. The one firm rule: every model in the main table uses the same recipe, so differences come from the architecture, not the training.

- **Data:** Clotho v2 training split only (3,839 clips, 19,195 captions). Validation split for picking checkpoints.
- **Settings:** salsa's stage-1 settings: batch size 64, 20 epochs, 1 warm-up epoch, then a cosine learning-rate decay. One fixed seed.
- **Loss:** the normal contrastive loss (L_sup) plus a distillation loss (L_dist), weighted equally.
- **Distillation targets:** run salsa's released checkpoint once over the training captions to get a caption–audio similarity matrix. Reuse that same matrix for every model. (Primus averaged 3 models for their targets; ours come from 1, so they are a bit weaker.)
- **Encoders are fine-tuned end-to-end**, like Calvet & Torre's main models. They also trained from pretrained encoders, not from a trained dual encoder.

Expect absolute scores around 28–30 mAP@10, not 40+. salsa's README reports 28.20 for PaSST stage 1 and 29.94 after distillation with Clotho-only training. That is the price of skipping the extra datasets, and it hits every model equally.

## Audio tokens

All fine-token models use the same token rate: 1 token per second, with 4 frequency rows where the encoder has them.

| Encoder | Raw output per 10 s | After pooling per 10 s | Tokens per 30 s clip |
| --- | --- | --- | --- |
| PaSST | 8 freq × 62 time | 4 × 10 | 120 |
| fPaSST | 1 × 250 time | 1 × 10 | 30 |
| BEATs | 8 freq × 62 time | 4 × 10 | 120 |

How it works:

1. Each encoder processes the clip in 10 s windows.
2. Inside each window, average-pool the token grid down to 4 × 10 (adaptive average pooling handles 62 not dividing evenly by 10).
3. Join the windows in order and add a clip-level time position encoding, so a token knows where it sits in the whole clip.

Why these choices:

- **Keep frequency rows** so PaSST and BEATs stay different from fPaSST, which has none.
- **1 token per second** is enough to tell "at the end" from "at the start," and keeps memory low (about 120 tokens vs. ~1,500 raw patches). Calvet & Torre had to shrink their batch size for memory even with 3 tokens.
- **Average pooling, not a learned pooler,** so the main comparison is about the encoder and token detail, not about how well an extra module trained.

Open question: after PaSST's transformer layers, each frequency row has mixed in information from the others. Whether keeping rows helps is something our experiments will show.

## Models

We fix this list now and train it in priority order. T1–T3 alone answer the main question; the rest are added if time allows.

| # | Encoder | Head | Audio tokens | Priority |
| --- | --- | --- | --- | --- |
| T1 | PaSST | Dual encoder | Pooled to one vector | Core |
| T2 | PaSST | Cross-attention | ≤3 window tokens (Calvet & Torre) | Core |
| T3 | PaSST | Cross-attention | 4 freq × 1/s | Core |
| T4 | fPaSST | Dual encoder | Pooled to one vector | Second |
| T5 | fPaSST | Cross-attention | 1/s | Second |
| T6 | BEATs | Dual encoder | Pooled to one vector | Stretch |
| T7 | BEATs | Cross-attention | 4 freq × 1/s | Stretch |

Each encoder gets a dual-encoder version. Without it, we couldn't tell whether a better score comes from the encoder or from cross-attention.

Reference rows (not trained by us):

- **2024 DCASE baseline:** 0.222 mAP@10, copied from the challenge page.
- **salsa released checkpoint:** we evaluate it ourselves (README expects 40.11 mAP@10). This checks our evaluation code, and it is also our distillation teacher.

## Evaluation

We report everything on the Clotho v2 test split (1,045 clips, 5,225 captions), the same split Primus & Widmer and Calvet & Torre use.

- **Metrics:** mAP@10 (the official DCASE metric), plus R@1, R@5 and R@10.
- **Timing subset:** test captions with timing words ("then," "followed by," "at the end"). This directly tests our motivation.
- **Scoring cost:** time to score the full test set. Cross-attention must score every caption–clip pair (about 5.5 million) instead of comparing precomputed vectors, so this is a real tradeoff worth reporting.
- Same evaluation script and seed for every model.

To check: that copied reference numbers (the 2024 baseline's 0.222) are on the same test split.

## Later experiments

Only after the core models are done.

**Hyperparameter sweeps, on T3 only:**

- Number of cross-attention layers and heads
- How word-level scores are combined into one caption score (mean, max, weighted)
- Token rate: 0.5, 1 or 2 per second
- Frequency rows: 1, 2, 4 or 8
- Pooling type: average vs. max vs. a small learned pooler (one learned query per 1 s × frequency-band cell). This tests whether averaging washes out short sounds.

**Scaling up, in this order:**

1. Data augmentation that keeps timing intact (frequency masking, patchout, gain changes, reworded captions). Avoid mixing clips or shifting time, which can break captions like "at the end."
2. Add WavCaps (salsa has a download script).
3. AudioCaps only if we can get the audio; salsa's README says it isn't publicly downloadable.

If we scale up, rerun at least T1–T3 under the new recipe and report them as a separate block. Never mix recipes in one comparison.

## First milestone

Once T1 scores around 28–30 mAP@10, the pipeline works. Every later model is mostly a new head or encoder on top of it.

- [x] Set up salsa on NYU HPC and download Clotho v2
- [x] Evaluate the released checkpoint and match 40.11 mAP@10 (got 40.08, Dec 5)
- [ ] Settle the training recipe
- [ ] Generate the distillation targets from the released checkpoint (if the recipe uses distillation)
- [ ] Train T1 with the fixed recipe
- [ ] Write the pooling module and cross-attention head, then train T2 and T3

Open questions: who owns which models, and our final deadline.

We should expect that cross-attention may not beat the dual encoder. Calvet & Torre's best single model was their dual encoder (41.66 mAP@10). The project guide says we are graded on design and analysis, not on beating SOTA, so a negative result is fine if we can explain it.
