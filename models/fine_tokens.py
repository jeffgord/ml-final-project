# Shared pieces for the fine-token cross-attention models (T3, T5, T7; see docs/implementation-plan.md,
# "Audio tokens"): every model uses the same token rate and the same clip-level time encoding, so the
# comparison is about the encoder, not these choices.
import math

import torch

TOKENS_PER_SECOND = 1
WINDOW_SECONDS = 10
# Guess, to agree on with Jeff (T3 must use the same): a raw sinusoid has RMS 0.71, while fPaSST's pooled tokens
# have RMS ~0.54 and their second-to-second variation only ~0.05 (measured Dec 7 on synthetic audio, CPU).
# Unscaled, the encoding would dominate the keys, so it is scaled to the size of that variation.
TIME_ENCODING_SCALE = 0.1


def time_encoding(n, dim, device=None, tokens_per_second=TOKENS_PER_SECOND):
    """Fixed sinusoidal encoding (Vaswani et al.) of each token's second in the clip, (n, dim), times
    TIME_ENCODING_SCALE. Not learned: a new parameter would barely move at recipe 1's lr of 2e-5, and a fixed
    one adds nothing to tune."""
    position = torch.arange(n, device=device, dtype=torch.float32)[:, None] / tokens_per_second
    freq = torch.exp(torch.arange(0, dim, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / dim))
    pe = torch.zeros(n, dim, device=device)
    pe[:, 0::2], pe[:, 1::2] = torch.sin(position * freq), torch.cos(position * freq)
    return pe * TIME_ENCODING_SCALE


def second_mask(audio_length, n):
    """audio_length: (B,) fraction of the 30 s that is real audio. Returns (B, n) bool, True for tokens whose
    second starts inside the real audio (finer than the per-window mask T1/T2 use)."""
    n_real = torch.ceil(audio_length * n).long()
    return torch.arange(n, device=audio_length.device)[None] < n_real[:, None]
