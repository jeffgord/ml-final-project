# LBAR Final Project: Implementation Plan

Dec 2, 2026

## Goal

We test whether cross-attention helps text-to-audio retrieval when the audio is split into many small tokens instead of a few big ones.

Calvet & Torre (DCASE 2025) added cross-attention between caption words and audio tokens. But their audio encoder (PaSST) gave only one token per 10 s window, so a 30 s clip had at most 3 tokens. That is too coarse for captions like "a baby crying at the end." They did not release code.

Our plan, as agreed with the professor:

1. Rebuild Calvet & Torre's cross-attention on top of Primus & Widmer's public code ([salsa](https://github.com/OptimusPrimus/salsa)).
2. Replace the 3 coarse tokens with finer tokens, and try more than one audio encoder (PaSST, fPaSST, BEATs).

## Training recipes (settled Dec 6)

We have two recipes. Recipe 1 is the bare minimum that gives us enough for the write-up. Recipe 2 is a nice-to-have with more data and changes that give cross-attention a better chance to show its worth. Models trained with different recipes never go in the same comparison. Within a recipe, data, loss, optimizer, schedule and checkpoint choice are shared by every model; encoder-specific settings (such as PaSST's patch dropping) may differ between encoders but are identical for a dual encoder and the cross-attention models built on the same encoder, so their gap measures only the head. Any tuning gets the same budget for every model.


| Decision | Recipe 1 (minimum) | Recipe 2 (nice-to-have) |
| --- | --- | --- |
| 1. What gets trained | Fine-tune both encoders (PaSST and RoBERTa-large) end-to-end from their pretrained weights, as salsa and Calvet & Torre do | Same |
| 2. Training data | Clotho v2 training split only (3,839 clips, 19,195 captions); validation split for picking checkpoints | Clotho plus TACOS (12,358 Freesound clips, 1.6 GB on Zenodo), with clips that overlap Clotho's validation or test splits removed by Freesound ID |
| 3. Loss | salsa's contrastive loss: both directions, temperature 0.05 (frozen), captions of the same clip count as positives. No distillation | Same contrastive loss on Clotho captions and TACOS's clip-level captions. TACOS's timed captions are used in a time-restricted version for the cross-attention models: a timed caption may only attend to the audio tokens inside its time span. Train T3 both with and without this loss and report both |
| 4. Augmentation | salsa's only: PaSST patch dropping (15 of 62 time slices, 2 of 8 frequency rows) and random shifts of the log-mel frequency range. Because patches are dropped, T3's pooling groups output tokens by the time slice and frequency row they came from, not by their position in the shortened list (otherwise a "second 3" token can contain parts of second 4). Other encoders (fPaSST, BEATs) get their own usual regularisation | Recipe 1's, plus order captions built from TACOS: when one timed caption ends at least 1 s before another starts, join them with a template ("A, then B") as an extra caption for that clip. The reversed caption ("B, then A") is a hard negative that must score lower for the same clip. No LLM rewording, no extra audio augmentation, and never mixup or time shifting (they break timing captions) |
| 5. Optimizer and schedule | salsa's: AdamW without weight decay, learning rate 2e-5 for every parameter (new heads included), 1 linear warm-up epoch, then cosine decay to 1e-7 by epoch 15 and 1e-7 until epoch 20 (salsa README's stage-1 command has `rampdown_stop=15`); batch 64; bfloat16 mixed precision. An epoch is one pass over captions (19,195 items, so each clip is seen 5 times), as in salsa. Only if audio encoding can't be made fast: one item per clip with a random one of its captions (5× less work, no longer comparable with salsa's 28.20). If T3's loss falls much more slowly than T1's early on, raise the learning rate of all new layers in every model, not just T3's head | Same optimizer and schedule. Number of epochs decided after measuring training speed (an epoch is at least twice as long as recipe 1's) |
| 6. Checkpoint, seeds, tuning | Evaluate validation mAP@10 after every epoch (every 2–5 epochs if cross-attention validation turns out slow, the same for every model), keep the best checkpoint and also save the last. One seed per model, the same seed for all; training-to-training variation is not measured. Every comparison gets bootstrap confidence intervals over the test captions (free, no extra training). No tuning in the main comparison: every setting comes from salsa or Calvet & Torre. Sweeps on T3 pick settings on validation and go in a separate table | Same |

Why no distillation: salsa's released checkpoint, the obvious teacher, is a PaSST + RoBERTa dual encoder, the same architecture as T1. T1 can copy its scores almost exactly, while the cross-attention models are pulled toward dual-encoder rankings, so distillation is not neutral between the models we compare. It costs every model about 1–2 mAP@10 (salsa's Clotho-only distillation added 1.25 with a one-model teacher, 2.32 with three).

What to expect: recipe 1's T1 is exactly salsa's Clotho-only stage 1, which scored 28.20 (README) and 28.93 (paper) mAP@10. Getting close to that checks our training code.

Audio encoding is fast enough (fixed Dec 6): the slowness was the data loader's worker processes, and without them encoding the 1,045 test clips takes 6.2 s instead of 224 s. Training speed is not measured yet.

## Recipe 2 revision (proposed Dec 11, adopted Dec 12)

Proposed after recipe 1 and the distillation runs finished. Where it conflicts with the recipe-2 column above, this section wins once the team agrees. Numbers are Clotho test mAP@10 from `results.csv` and `utils/bootstrap.py`.

| Part | Proposal | Why |
| --- | --- | --- |
| Distillation | Leave out (as the original recipe 2). The `1+distill` runs stay a separate recipe-1 experiment | The teacher is a dual encoder that pools over time, so it likely scores "A, then B" and "B, then A" about the same (a guess until its order-test score is in), and distilling from it pushes students to ignore order, against what recipe 2 is for. On Clotho mAP@10 the gains were similar for every model (T1 +1.40, T3 +1.54, T5 +2.00; difference in gains vs T1: T3 +0.14 [−0.89, 1.18], T5 +0.60 [−0.47, 1.71]), but that measured retrieval, not order. Leaving it out costs every model about 1.5 points, which doesn't change comparisons within the recipe |
| TACOS clip-level captions | Keep (as `--tacos` now) | T4 27.61 → 29.66, T5-notime 29.89 → 31.17 (single runs) |
| Order clips | Built on the fly in the training loader from TACOS's timestamped events (`annotations_strong.csv`) and the existing `tacos_train_32k.hdf` cache: every epoch, a new event pair per eligible recording, joined in both orders. No precomputed WAVs or fixed pairs. The two clips of a pair are in the same batch, so each one's caption is the other's hard negative through the normal contrastive loss (no extra loss). Replaces the plan's "A, then B" caption on the original clip. Design below | The order is certain and is the only difference between the two clips. A recording with many events contributes a different pair each epoch. With random batches the two halves of a pair almost never meet |
| Order caption wording | Built on the fly from templates written by us (list below), no LLM rewording. One template per pair per epoch, the same for both clips with A and B swapped, so the captions differ only in order. Some templates and whole connectives held out for the order test only | With one template the model can match word position to play order without understanding the order words; reversed templates make it read the connective. Held-out connectives test generalization to unseen order words |
| Order test (new) | Precomputed once (fixed seed) so every model sees the same items: one pair per eligible recording of TACOS's test split (2,000 clips; `Tacos('test')` already drops the 34 that share a Freesound ID with Clotho val/eval, and the order test must also drop the 60 that share one with Clotho development, since every model trained on those; about 1,906 recordings left before requiring an eligible event pair), captions from held-out templates only. Scores per pair (2 clips × 2 captions), as CompA: audio→text (each clip scores its own caption above the other), text→audio (each caption scores its own clip above the other), group (both); 25%, 25%, 16.7% for random scores, but near 0 for an order-blind model, so also report the share of single comparisons right (50% when order-blind). Also split by template direction (play order vs reversed), since a model that only matches word position to play order passes one and fails the other. Run it on recipe-1 models as the baseline | Clotho test has few timing captions, so Clotho mAP@10 barely measures order |
| Outside order test (new) | CompA-order (Ghosh et al., ICLR 2024; github.com/Sreyan88/CompA): 400 instances, each two clips with captions of the same words in a different order, mostly real AudioSet audio; audio on Google Drive (linked from the README), no license stated, so evaluation only. Same three scores (its `evaluation/benchmark_eval.py` computes them for 2-pair rows; the 3-pair instances it mentions aren't handled there) | Shows our order results don't depend on our own templates and TACOS. AudioTime (arXiv 2407.02857) was considered and skipped: synthesized clips, GPT captions with exact timestamps, no reversed pairs |
| Time-restricted loss | Drop | The most complex part; the order test answers the same question more directly |
| Clip-level time encoding | Keep for T3/T5 | Made no difference on recipe 1 (T5 30.37 / 29.50 with, 29.89 without), but recipe 1 never needed order. Without it, cross-attention cannot tell which 10 s window comes first |
| Audio augmentation | Nothing new. Optional, fPaSST only: SpecAugment-style time and frequency masking as its counterpart of PaSST's patchout, only if a recipe-1 check on T4/T5 shows it helps | Frequency augmentation on fPaSST did not help on val (T4 27.50 vs 28.36, T5-notime 30.06 vs 30.41). Pitch shift, reverb, added noise, mixup, cropping and time shifts all contradict common Clotho captions ("high-pitched", "echoing", "in the rain", "at the end") |
| Models | T1, T2, T3, T4, T5, all retrained with the revised recipe (`t4_tacos` and `t5_tacos` used `2-data`, so they don't count). No BEATs | BEATs (T6/T7) trails by about 2 points and is the slowest per step |
| Settled Dec 12 | 20 epochs, `--tacos --order-pairs 8`, default seed 409194, runs `t1_recipe2` … `t5_recipe2` (recorded as `2-data+order8`). No extra ablation runs: `t4_tacos`/`t5_tacos` already give TACOS without order pairs for T4/T5 | The pilot `t5_order8` learned no order (see below), so these runs may all be order-blind; two pilots test whether order can be learned at all |

### Order clips: on-the-fly design

Pair selection, per recording and epoch (seeded by seed, epoch and recording, so runs are reproducible). Eligibility rules follow Leo's `data/tacos_extra.py`:

- Events come from `annotations_strong.csv`, restricted to the split's recordings (overlap with Clotho val/test already dropped). Skip events outside the real audio (past the cached clip's length) and events shorter than 1 s (they would be mostly fade).
- A pair must be separated by at least 1 s in the source, and neither event's text may also be annotated in the other's interval (otherwise the swapped caption is ambiguous). Identical texts are never paired.
- Skip pairs whose joined length is over 30 s (the model's input length), rather than cropping an event.
- Recordings with no eligible pair contribute nothing that epoch.

Building the clip: cut both events from the 32 kHz cache, apply a 0.5 s linear fade at each end of each event (shortened for short events), and join them with no gap, as Leo's script does. A short random silence between them is an option, not the default. The rest of the clip is zero-padded to 30 s like every other clip, and its `audio_length` is the joined length.

Batching: an order item is a pair (two clips, two captions) and fills two slots of a batch of 64. Every batch gets a fixed number of pairs (to be decided; enough that most batches contain several), and the rest is Clotho and TACOS clip-level captions as before. The two clips of a pair are different clips for the loss: each caption's only positive is its own clip. Don't put a pair in the same batch as the TACOS clip-level caption of the recording it came from, which describes both events and would be a false negative.


Code: `data/order.py` (pair selection, splicing, templates, `OrderPairs` for training, the order test), used by `utils/train.py --order-pairs N` (N pairs per batch; built Dec 11, checked on CPU only). It replaced Leo's online three-source clips (`--tacos-multisound`), which had no reversed partner in the batch. Leo's `data/tacos_extra.py` stays for exporting WAVs to listen to.

Recipe 2's training data is all three together, `--tacos --order-pairs N`: plain Clotho captions, plain TACOS clip-level captions, and order pairs built from TACOS's events. TACOS is used both ways because its clip-level captions help on their own (row above). The recipe-1 pilot (`t5_order8`) uses order pairs without `--tacos`, to measure their effect alone. Result (Dec 12): still order-blind (comparisons 49.6%, group 0%), Clotho test mAP@10 30.53 (vs 29.50 for `t5_seed2`, same seed). It did not even fit the training pairs: final train loss 0.53 vs 0.35 for `t5_seed2`, about the ln 2 × 16/64 ≈ 0.17 an order-blind model pays on the order slots. Follow-up pilots, same seed and data: `t5_order24` (24 pairs per batch) and `t5_order8_headlr10` (`--head-lr-mult 10`: 10× learning rate for everything outside the pretrained encoders, which the recipe table allows if new layers learn slowly). If one learns order, rerun recipe 2 with its setting. Results (Dec 12): neither does. `t5_order24`: comparisons 49.4%, Clotho test 26.91 (the order slots crowd out real captions). `t5_order8_headlr10`: comparisons 50.1%, Clotho test 30.39; its lower final train loss (0.46) did not carry over to the held-out test pairs. Recipe 2 itself (`t1_recipe2` … `t5_recipe2`) is order-blind too (comparisons 50.1–50.5%); its Clotho test mAP@10 is in `results.csv`.

### Order caption templates

A and B are the event texts in play order: lowercase the first letter of the event that doesn't start the sentence, strip trailing periods. Every template must read correctly with any clause ("a dog barks", "a car passes by"), so nothing that needs a noun phrase ("the sound of A") or another verb form ("a dog barking"). Nothing that reads as simultaneous ("A while B", "A as B").

Same order as play:

- A, then B
- A, and then B
- A, followed by B
- A, and afterwards B
- A, and later B
- A, after which B
- A before B
- First A, then B
- First A, and then B
- At first A, then B
- In the beginning A, and at the end B
- A, and once it stops, B
- A, and next B
- A, then eventually B

Reversed (B mentioned first, played second):

- B after A
- After A, B
- B, preceded by A
- B, but before that A
- B, and before that A
- B once A has stopped
- Before B, A
- B, but first A
- At the end B, after A
- B only after A

Still to do on the list: brainstorm more, then choose the held-out set (e.g. 3 of each direction, including whole connectives such as everything with "afterwards" or "once"). Check every template against a sample of real TACOS event texts, since some may be fragments rather than clauses.

To check before training: which order words Clotho's own captions use and how often (`utils/compare_captions.py` has the regex; Clotho isn't on the local machine), to match the templates to Clotho's style.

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

| # | Encoder | Head | Audio tokens | Priority | Owner | Code |
| --- | --- | --- | --- | --- | --- | --- |
| T1 | PaSST | Dual encoder | Pooled to one vector | Core | Jeff | [models/primus.py](../models/primus.py) |
| T2 | PaSST | Cross-attention | ≤3 window tokens (Calvet & Torre) | Core | Jeff | [models/calvet.py](../models/calvet.py) |
| T3 | PaSST | Cross-attention | 4 freq × 1/s | Core | Jeff | [models/passt_cross.py](../models/passt_cross.py) |
| T4 | fPaSST | Dual encoder | Pooled to one vector | Second | Gopika | [models/fpasst_dual.py](../models/fpasst_dual.py) |
| T5 | fPaSST | Cross-attention | 1/s | Second | Gopika | [models/fpasst_cross.py](../models/fpasst_cross.py) |
| T6 | BEATs | Dual encoder | Pooled to one vector | Stretch | Leo | [models/beats_dual.py](../models/beats_dual.py) |
| T7 | BEATs | Cross-attention | 4 freq × 1/s | Stretch | Leo | [models/beats_cross.py](../models/beats_cross.py) |

Each encoder gets a dual-encoder version. Without it, we couldn't tell whether a better score comes from the encoder or from cross-attention.

Reference rows (not trained by us):

- **2024 DCASE baseline:** 0.222 mAP@10, copied from the challenge page.
- **salsa released checkpoint:** we evaluate it ourselves (README expects 40.11 mAP@10). This checks our evaluation code, and it is the teacher for the distillation experiment after recipe 1.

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
- Head type: Calvet & Torre's bare head (one attention layer followed by linear maps, no residual, layer norm or feed-forward; `CalvetHead`) vs. a full transformer layer (residual connections, layer norm, feed-forward block). Their head's back-to-back linear layers add parameters but no expressive power, so this tests whether a standard layer does better with fine tokens.
- How word-level scores are combined into one caption score (mean, max, weighted)
- Token rate: 0.5, 1 or 2 per second
- Frequency rows: 1, 2, 4 or 8
- Pooling type: average vs. max vs. a small learned pooler (one learned query per 1 s × frequency-band cell). This tests whether averaging washes out short sounds.

**Distillation (after recipe 1):** distill T1 and T3 from salsa's released checkpoint (40.08 mAP@10 in our evaluation; trained on Clotho, AudioCaps and WavCaps), storing the teacher's clip and caption embeddings once. Use the result to decide whether recipe 2 should include distillation.

## First milestone

Once recipe 1's T1 scores about 28 mAP@10, the training code works. Every later model is mostly a new head or encoder on top of it.

- [x] Set up salsa on NYU HPC and download Clotho v2
- [x] Evaluate the released checkpoint and match 40.11 mAP@10 (got 40.08, Dec 5)
- [x] Settle both training recipes (Dec 6)
- [x] Speed up audio encoding (data-loader workers were the cause; 224 s → 6.2 s, Dec 6)
- [x] Write the recipe-1 training script (`utils/train.py`, Dec 6)
- [x] Train T1 with recipe 1 and check it reaches about 28 mAP@10 (salsa's Clotho-only stage 1): test 30.43, best val 29.94 at the 19th of 20 epochs (Dec 6)
- [ ] Write the pooling module and cross-attention head, then train T2 and T3

Deadline: Dec 15.

We should expect that cross-attention may not beat the dual encoder. Calvet & Torre's best single model was their dual encoder (41.66 mAP@10). The project guide says we are graded on design and analysis, not on beating SOTA, so a negative result is fine if we can explain it.
