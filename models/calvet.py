# Calvet & Toledano's cross-attention retrieval model (T2), following Calvet & Toledano, "Cross-modal Attention Architectures for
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

    def token_weights(self, text, text_mask):
        """(n_text, N): how much each caption token's cosine counts in the score. Eq. 7: the plain mean over
        real tokens."""
        return text_mask.float() / text_mask.sum(-1, keepdim=True)

    def aggregate(self, cos, w):
        """(n_a, n_text, N) cosines and (n_text, N) token weights -> (n_a, n_text) scores. Eq. 7: weighted mean."""
        return (cos * w).sum(-1)

    def forward(self, audio, audio_mask, text, text_mask):
        """audio: (n_audio, M, audio_dim), text: (n_text, N, text_dim), masks True for real tokens.
        Returns (n_audio, n_text): every caption scored against every clip."""
        q = self.split(self.W_Q(self.W_q(text)))  # (n_text, h, N, d_h)
        T = nn.functional.normalize(text.float(), dim=-1)
        w = self.token_weights(text, text_mask)
        scores = []
        for i in range(0, len(audio), AUDIO_CHUNK):
            a, a_mask = audio[i:i + AUDIO_CHUNK], audio_mask[i:i + AUDIO_CHUNK]
            k, v = self.split(self.W_K(self.W_k(a))), self.split(self.W_V(self.W_v(a)))  # (n_a, h, M, d_h)
            logits = torch.einsum('thnd,ahmd->athnm', q, k) / math.sqrt(q.shape[-1])
            logits = logits.masked_fill(~a_mask[:, None, None, None, :], float('-inf'))
            heads = torch.einsum('athnm,ahmd->atnhd', logits.softmax(-1), v).flatten(-2)  # (n_a, n_text, N, dim)
            H = nn.functional.normalize(self.W_o(self.W_O(heads)).float(), dim=-1)
            cos = (H * T).sum(-1)  # (n_a, n_text, N)
            scores.append(self.aggregate(cos, w))  # weighted mean over real caption tokens
        return torch.cat(scores)


class WeightedCalvetHead(CalvetHead):
    """Our variant of eq. 7: each caption token's cosine is weighted by a learned importance, a linear map of
    its RoBERTa output with a softmax over the caption's real tokens, instead of the plain mean (so words like
    "a" or "the" can count less). The map starts at zero, so training starts from the paper's head."""

    def __init__(self, text_dim=1024, audio_dim=768, dim=1024, heads=8):
        super().__init__(text_dim, audio_dim, dim, heads)
        self.w_t = nn.Linear(text_dim, 1)
        nn.init.zeros_(self.w_t.weight)
        nn.init.zeros_(self.w_t.bias)

    def token_weights(self, text, text_mask):
        logits = self.w_t(text).float().squeeze(-1)
        return logits.masked_fill(~text_mask, float('-inf')).softmax(-1)


class MaxCalvetHead(CalvetHead):
    """Our variant of eq. 7: the score is the best-matching caption token's cosine (max over real tokens) instead
    of the mean. Same parameters as CalvetHead."""

    def aggregate(self, cos, w):
        return cos.masked_fill(w[None] == 0, float('-inf')).max(-1).values


class AudioQueryCalvetHead(CalvetHead):
    """Calvet & Toledano's head with the attention direction swapped: audio tokens are the queries and caption
    tokens the keys and values. Eqs. 1-6 with the roles of T and A exchanged (W_q now projects audio, W_k and W_v
    text, and W_o maps back to the audio dimension), and eq. 7 becomes the mean cosine between each real audio
    token A_j and its output H_j."""

    def __init__(self, text_dim=1024, audio_dim=768, dim=1024, heads=8):
        super().__init__(text_dim, audio_dim, dim, heads)
        self.W_q = nn.Linear(audio_dim, dim)
        self.W_k, self.W_v = nn.Linear(text_dim, dim), nn.Linear(text_dim, dim)
        self.W_o = nn.Linear(dim, audio_dim)

    def forward(self, audio, audio_mask, text, text_mask):
        k, v = self.split(self.W_K(self.W_k(text))), self.split(self.W_V(self.W_v(text)))  # (n_text, h, N, d_h)
        scores = []
        for i in range(0, len(audio), AUDIO_CHUNK):
            a, a_mask = audio[i:i + AUDIO_CHUNK], audio_mask[i:i + AUDIO_CHUNK]
            q = self.split(self.W_Q(self.W_q(a)))  # (n_a, h, M, d_h)
            logits = torch.einsum('ahmd,thnd->athmn', q, k) / math.sqrt(q.shape[-1])
            logits = logits.masked_fill(~text_mask[None, :, None, None, :], float('-inf'))
            heads = torch.einsum('athmn,thnd->atmhd', logits.softmax(-1), v).flatten(-2)  # (n_a, n_text, M, dim)
            H = nn.functional.normalize(self.W_o(self.W_O(heads)).float(), dim=-1)
            A = nn.functional.normalize(a.float(), dim=-1)
            cos = (H * A[:, None]).sum(-1)  # (n_a, n_text, M)
            w = a_mask.float() / a_mask.sum(-1, keepdim=True)
            scores.append((cos * w[:, None]).sum(-1))  # mean over real audio tokens
        return torch.cat(scores)


class CalvetWindows(DualEncoder):
    """T2: PaSST + RoBERTa-large, fine-tuned end to end like T1. Audio tokens are PaSST's clip embedding per
    10 s window (<=3 per clip, as in Calvet & Toledano and the DCASE 2025 baseline); text tokens are RoBERTa's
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
