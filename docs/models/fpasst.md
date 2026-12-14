# fPaSST models (T4 dual encoder, T5 cross-attention)

Encoder: [models/fpasst.py](../../models/fpasst.py), ported from [fschmid56/PretrainedSED](https://github.com/fschmid56/PretrainedSED) (`1aa47e4`, MIT) with the AudioSet-strong checkpoint `fpasst_strong_1.pt` (downloads to `checkpoints/pretrained/`; `slurm/download.sbatch` fetches it).

- **Input:** 10 s windows of our 32 kHz Clotho audio, resampled to 16 kHz inside `forward` (fPaSST was trained at 16 kHz). Mel front end as upstream: 128 mels, hop 160, n_fft 512, fmin/fmax jitter in training (fmax 7 kHz ± 1 kHz).
- **Output:** `(clip_embedding, tokens)`, tokens `(B, 250, 768)` (40 ms each). `clip_embedding` is the mean of the frame tokens, not CLS/dist: upstream drops CLS/dist and its weak head reads the frame mean, so CLS/dist weren't trained in the strong stage.
- **Regularisation:** fmin/fmax jitter only. No frame patchout (`FPaSSTWrapper` sets 0). PretrainedSED's own fine-tuning uses mixup/wavmix, which we never use (it breaks timing captions).

## T4: `fpasst_dual` ([models/fpasst_dual.py](../../models/fpasst_dual.py))

`DualEncoder(FPaSST())`: identical to T1 except the audio encoder.

## T5: `fpasst_cross` ([models/fpasst_cross.py](../../models/fpasst_cross.py))

T2's `CalvetHead` on fine tokens: per window, 250 frames average-pooled to 10 (exactly 25 frames each), 3 windows joined (30 tokens), plus the shared clip-level time encoding from [models/fine_tokens.py](../../models/fine_tokens.py) (fixed sinusoid × `TIME_ENCODING_SCALE`, a guess still to agree with T3). Seconds past the end of the audio are masked (`second_mask`).

## Ablation: `fpasst_cross_notime`

T5 without the clip-level time encoding (same everything else), to test whether the encoding matters. If scores match, drop it (and T3 needs none); if lower, keep it.

## Ablation: frequency augmentation (`fpasst_dual_aug`, `fpasst_cross_notime_aug`)

T4 and T5 (without time encoding) plus PretrainedSED's two frequency augmentations, each applied with p = 0.8 per batch in training as in fPaSST's AudioSet-strong pretraining (its fine-tuning script leaves both off): filter augmentation (3–5 random frequency bands, gains of ±6 dB interpolated across them, per clip) and frequency warping (a random 60–100% slice of the mel bins stretched back to 128, per batch). Neither touches time, so timing captions stay true. Separate table from recipe 1.

## Ablations on T5 without time encoding: token rate and head depth

- `fpasst_cross_notime_5tps`: 5 audio tokens per second (average of 5 frames = 0.2 s), 150 per clip, masked per 0.2 s.
- `fpasst_cross_notime_2layer`: `CalvetHead2`, a second cross-attention layer whose queries are each caption token's layer-1 output plus its own text projection (residual), with its own projections; then the paper's final projection and score. No norm or feed-forward, like the paper.

Compare with `fpasst_cross_notime` (val 30.41). Separate table from recipe 1.

## Variant: `fpasst_cross_selfattn` (self-attention among caption tokens)

T5 (with the clip-level time encoding) with `SelfAttnCalvetHead`. In Calvet's head each caption token attends to the audio on its own and the score averages per-token cosines, so no token can see where another token's match is in the clip, which order captions need ("A before B"). This head adds a step after cross-attention: x_i = W_O(cross-attention output) + W_q(T_i) (residual, so x_i still knows its word), then 8-head self-attention over the caption's real x_j with its own projections and a residual, y_i = x_i + W_Os(·), then the paper's W_o and eq. 7 against the raw T_i. No norm or feed-forward. W_Os starts at zero, so training starts from the one-layer head with a residual. The time encoding reaches x_i through the values, so it is kept on. Compare on val with `fpasst_cross` (`t5_recipe1`, `t5_seed2`) under recipe 1, and on the order test (needs `--order-pairs` to have any reason to learn order).

```bash
sbatch slurm/train.sbatch fpasst_cross_selfattn t5_selfattn
```

Checked on CPU (Dec 13, small random head): matches a slow per-pair implementation to 2e-8 (float32 score), padded caption tokens and audio seconds don't change scores, `AUDIO_CHUNK` doesn't change them, and every parameter gets a gradient. Not yet run on Torch (memory, speed).

## Training and evaluation (recipe 1, unchanged settings)

```bash
sbatch slurm/train.sbatch fpasst_dual t4_recipe1
sbatch slurm/train.sbatch fpasst_cross t5_recipe1
sbatch slurm/evaluate.sbatch --model fpasst_dual --checkpoint checkpoints/t4_recipe1/best.pt --record
sbatch slurm/evaluate.sbatch --model fpasst_cross --checkpoint checkpoints/t5_recipe1/best.pt --record
```

## Checks

- On CPU (Dec 7): `fpasst_strong_1.pt` loads strictly (after dropping its SED heads); outputs `(B, 768)` and `(B, 250, 768)` in eval and train mode. T4 and T5 run end to end with a stub text encoder; T5 keeps 30 tokens for a 30 s clip and 16 for 15.5 s, its pooled token equals a manual 25-frame mean plus time encoding, padded seconds don't change scores, and gradients reach the encoder and head.
- Not done: numerical comparison against upstream's own forward pass, GPU memory and speed.

For the optional T5 online three-source TACOS pilot, run `bash slurm/submit_multisound.sh` from the project root on Torch. See [TACOS Extra](../../data.md#three-source-training) for the batch mix and evaluation command.
