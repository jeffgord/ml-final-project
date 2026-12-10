# Calvet & Torre's cross-attention retrieval model (T2), following Calvet & Torre, "Cross-modal Attention Architectures for
# Language-Based Audio Retrieval" (DCASE 2025 workshop), Section 2, eqs. 1-7: their token-level model.
# Encoders and audio tokens are T1's (models/primus.py); the head is new.
import math

import torch
import torch.nn as nn

from models.dual_encoder import DualEncoder
from models.passt import PaSST

AUDIO_CHUNK = 128  # clips scored at once; bounds memory when evaluation scores all clips against a caption batch


class CalvetHead(nn.Module):
    """Caption tokens attend to audio tokens; the caption-clip score is the mean cosine between each caption
    token T_i and its attention output H_i (eq. 7). One attention layer, no residual, norm or feed-forward,
    as in the paper. Parameters are named after the paper's symbols."""

    def __init__(self, text_dim=1024, audio_dim=768, dim=1024, heads=8):
        super().__init__()
        self.heads = heads
        self.W_q = nn.Linear(text_dim, dim)   # eq. 1
        self.W_k = nn.Linear(audio_dim, dim)  # eq. 2
        self.W_v = nn.Linear(audio_dim, dim)  # eq. 3
        # eq. 5: per-head projections W_i^Q, W_i^K, W_i^V (all heads in one matrix each)
        self.W_Q, self.W_K, self.W_V = nn.Linear(dim, dim), nn.Linear(dim, dim), nn.Linear(dim, dim)
        self.W_O = nn.Linear(dim, dim)        # eq. 4
        self.W_o = nn.Linear(dim, dim)        # eq. 6

    def split(self, x):
        """(B, L, dim) -> (B, heads, L, dim / heads)"""
        return x.unflatten(-1, (self.heads, -1)).transpose(1, 2)

    def forward(self, audio, audio_mask, text, text_mask):
        """audio: (n_audio, M, audio_dim), text: (n_text, N, text_dim), masks True for real tokens.
        Returns (n_audio, n_text): every caption scored against every clip."""
        q = self.split(self.W_Q(self.W_q(text)))  # (n_text, h, N, d_h)
        T = nn.functional.normalize(text.float(), dim=-1)
        scores = []
        for i in range(0, len(audio), AUDIO_CHUNK):
            a, a_mask = audio[i:i + AUDIO_CHUNK], audio_mask[i:i + AUDIO_CHUNK]
            k, v = self.split(self.W_K(self.W_k(a))), self.split(self.W_V(self.W_v(a)))  # (n_a, h, M, d_h)
            logits = torch.einsum('thnd,ahmd->athnm', q, k) / math.sqrt(q.shape[-1])
            logits = logits.masked_fill(~a_mask[:, None, None, None, :], float('-inf'))
            heads = torch.einsum('athnm,ahmd->atnhd', logits.softmax(-1), v).flatten(-2)  # (n_a, n_text, N, dim)
            H = nn.functional.normalize(self.W_o(self.W_O(heads)).float(), dim=-1)
            cos = (H * T).sum(-1)  # (n_a, n_text, N)
            scores.append((cos * text_mask).sum(-1) / text_mask.sum(-1))  # mean over real caption tokens
        return torch.cat(scores)


class CalvetWindows(DualEncoder):
    """T2: PaSST + RoBERTa-large, fine-tuned end to end like T1. Audio tokens are PaSST's clip embedding per
    10 s window (<=3 per clip, as in Calvet & Torre and the DCASE 2025 baseline); text tokens are RoBERTa's
    outputs for all caption tokens (max 32)."""

    head_class = CalvetHead  # subclasses may swap the head (e.g. T3's sweep variants)

    def __init__(self, audio_encoder=None):
        super().__init__(PaSST().load_pretrained() if audio_encoder is None else audio_encoder)
        del self.audio_proj, self.text_proj  # the head does its own projections
        self.head = self.head_class()

    # encode_* return token sequences with padding set to zero; score rebuilds the masks from the zeros
    # (real encoder outputs are never exactly zero), because utils/evaluate.py passes one tensor per side.
    def encode_audio(self, audio, audio_length):
        x, mask = self.window_embeddings(audio, audio_length)
        return x * mask[..., None]

    def encode_text(self, captions):
        x, mask = self.text_tokens(captions)
        return x * mask[..., None]

    def score(self, audio, text):
        return self.head(audio, audio.abs().sum(-1) > 0, text, text.abs().sum(-1) > 0)
