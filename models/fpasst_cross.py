# T5: Calvet & Torre's cross-attention head (models/calvet.py) on fPaSST frame tokens pooled to 1 per second.
import math

import torch
import torch.nn as nn

from models.calvet import AUDIO_CHUNK, CalvetHead, WeightedCalvetHead
from models.dual_encoder import DualEncoder
from models.fine_tokens import TOKENS_PER_SECOND, WINDOW_SECONDS, second_mask, time_encoding
from models.fpasst import FPaSST
from models.passt import SAMPLE_RATE


class FPaSSTCross(DualEncoder):
    """fPaSST + RoBERTa-large, fine-tuned end to end. Audio tokens: per 10 s window, the 250 frame tokens
    (40 ms each) are average-pooled to 10 (exactly 25 frames each), windows are joined (30 tokens per 30 s
    clip), a fixed clip-level time encoding is added, and seconds past the end of the audio are masked.
    Text tokens and head are T2's."""

    use_time_encoding = True
    freq_augment = False
    tokens_per_second = TOKENS_PER_SECOND
    head_class = CalvetHead

    def __init__(self):
        super().__init__(FPaSST(freq_augment=self.freq_augment).load_pretrained())
        del self.audio_proj, self.text_proj  # the head does its own projections
        self.head = self.head_class()

    def audio_tokens(self, audio, audio_length):
        """Returns (B, 30 * tokens_per_second, 768) tokens and a matching bool mask."""
        B, n = len(audio), WINDOW_SECONDS * SAMPLE_RATE
        frames = self.audio_encoder(audio.unfold(1, n, n).reshape(-1, n))[1]  # (B * 3, 250, 768)
        x = nn.functional.adaptive_avg_pool1d(frames.transpose(1, 2), WINDOW_SECONDS * self.tokens_per_second)
        x = x.transpose(1, 2).reshape(B, -1, frames.shape[-1])  # (B, 30, 768)
        if self.use_time_encoding:
            x = x + time_encoding(x.shape[1], x.shape[2], x.device, self.tokens_per_second).to(x.dtype)
        return x, second_mask(audio_length, x.shape[1])

    # Same convention as CalvetWindows: padding is zeroed, score rebuilds masks from the zero rows.
    def encode_audio(self, audio, audio_length):
        x, mask = self.audio_tokens(audio, audio_length)
        return x * mask[..., None]

    def encode_text(self, captions):
        x, mask = self.text_tokens(captions)
        return x * mask[..., None]

    def score(self, audio, text):
        return self.head(audio, audio.abs().sum(-1) > 0, text, text.abs().sum(-1) > 0)


class FPaSSTCrossNoTime(FPaSSTCross):
    """Ablation of T5: identical, but no clip-level time encoding. Tokens still carry fPaSST's own position
    within their 10 s window, not which window they came from."""

    use_time_encoding = False


class FPaSSTCrossNoTimeAug(FPaSSTCrossNoTime):
    """T5 without time encoding (the version we keep), plus frequency augmentation as in FPaSSTDualAug."""

    freq_augment = True


class CalvetHead2(CalvetHead):
    """CalvetHead with a second cross-attention layer. Layer 1 is the paper's (eqs. 1-5). Layer 2: each caption
    token's query is its layer-1 output plus its own text projection W_q(T_i) (a residual, so the query still
    knows which word it is), and it attends over the same audio tokens with its own projections. The output goes
    through the paper's final W_o (eq. 6) and is scored against T_i as in eq. 7. No norm or feed-forward."""

    def __init__(self, text_dim=1024, audio_dim=768, dim=1024, heads=8):
        super().__init__(text_dim, audio_dim, dim, heads)
        self.W_Q2, self.W_K2, self.W_V2, self.W_O2 = (nn.Linear(dim, dim) for _ in range(4))

    def forward(self, audio, audio_mask, text, text_mask):
        t = self.W_q(text)                      # (n_text, N, dim)
        q1 = self.split(self.W_Q(t))            # (n_text, h, N, d_h)
        T = nn.functional.normalize(text.float(), dim=-1)
        scale = math.sqrt(q1.shape[-1])
        scores = []
        for i in range(0, len(audio), AUDIO_CHUNK):
            a, a_mask = audio[i:i + AUDIO_CHUNK], audio_mask[i:i + AUDIO_CHUNK]
            ka, va = self.W_k(a), self.W_v(a)
            mask = ~a_mask[:, None, None, None, :]
            # layer 1 (paper)
            logits = torch.einsum('thnd,ahmd->athnm', q1, self.split(self.W_K(ka))) / scale
            heads = torch.einsum('athnm,ahmd->atnhd', logits.masked_fill(mask, float('-inf')).softmax(-1),
                                 self.split(self.W_V(va))).flatten(-2)          # (n_a, n_text, N, dim)
            x = self.W_O(heads) + t[None]                                        # residual
            # layer 2: queries now depend on the (clip, caption) pair
            q2 = self.W_Q2(x).unflatten(-1, (self.heads, -1))                   # (n_a, n_text, N, h, d_h)
            logits = torch.einsum('atnhd,ahmd->athnm', q2, self.split(self.W_K2(ka))) / scale
            heads = torch.einsum('athnm,ahmd->atnhd', logits.masked_fill(mask, float('-inf')).softmax(-1),
                                 self.split(self.W_V2(va))).flatten(-2)
            H = nn.functional.normalize(self.W_o(self.W_O2(heads)).float(), dim=-1)
            cos = (H * T).sum(-1)
            scores.append((cos * text_mask).sum(-1) / text_mask.sum(-1))
        return torch.cat(scores)


class FPaSSTCrossNoTime5tps(FPaSSTCrossNoTime):
    """T5 without time encoding, at 5 audio tokens per second (5 frames = 0.2 s each, 150 per clip)."""

    tokens_per_second = 5


class FPaSSTCrossNoTime2Layer(FPaSSTCrossNoTime):
    """T5 without time encoding, with a two-layer head (CalvetHead2)."""

    head_class = CalvetHead2


class FPaSSTCrossWeighted(FPaSSTCross):
    """T5 with learned caption-token weights in the score (models.calvet.WeightedCalvetHead)."""
    head_class = WeightedCalvetHead
