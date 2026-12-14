# T5: Calvet & Toledano's cross-attention head (models/calvet.py) on fPaSST frame tokens pooled to 1 per second.
import math
from functools import partial

import torch
import torch.nn as nn

from models.calvet import AUDIO_CHUNK, AudioQueryCalvetHead, CalvetHead, MaxCalvetHead, WeightedCalvetHead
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
    pool = 'avg'  # or 'max' (docs/core-study.md grid), or 'attn' (learned query per cell)
    head_class = CalvetHead

    def __init__(self):
        super().__init__(FPaSST(freq_augment=self.freq_augment).load_pretrained())
        del self.audio_proj, self.text_proj  # the head does its own projections
        self.head = self.head_class()
        if self.pool == 'attn':  # one query per output token of a window, zero-init: starts as average pooling
            self.pool_query = nn.Parameter(torch.zeros(round(WINDOW_SECONDS * self.tokens_per_second), 768))

    def audio_tokens(self, audio, audio_length):
        """Returns (B, 30 * tokens_per_second, 768) tokens and a matching bool mask."""
        B, n = len(audio), WINDOW_SECONDS * SAMPLE_RATE
        frames = self.audio_encoder(audio.unfold(1, n, n).reshape(-1, n))[1]  # (B * 3, 250, 768)
        T = round(WINDOW_SECONDS * self.tokens_per_second)
        if self.pool == 'attn':  # softmax over the frames of each cell, scored by that cell's query
            assert frames.shape[1] % T == 0, 'attention pooling needs exact cells'
            f = frames.reshape(len(frames), T, -1, frames.shape[-1])  # (B * 3, T, frames per cell, 768)
            w = torch.einsum('btpd,td->btp', f.float(), self.pool_query.float()).softmax(-1)
            x = torch.einsum('btp,btpd->btd', w.to(f.dtype), f)
        else:
            pool = nn.functional.adaptive_max_pool1d if self.pool == 'max' else nn.functional.adaptive_avg_pool1d
            x = pool(frames.transpose(1, 2), T).transpose(1, 2)
        x = x.reshape(B, -1, frames.shape[-1])  # (B, 30, 768)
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


class SelfAttnCalvetHead(CalvetHead):
    """CalvetHead plus self-attention among the caption tokens after they have attended to the audio, so each
    word can see what (and, with the time encoding, when) the other words found in the clip. In Calvet's head
    every word is matched to the audio on its own, so nothing can compare where two words' matches are.

    x_i = W_O(cross-attention of T_i over the audio) + W_q(T_i)  (residual: x_i still knows which word it is)
    y_i = x_i + W_Os(multi-head self-attention over the caption's real x_j, own projections W_Qs, W_Ks, W_Vs)
    score: eq. 7 on H_i = W_o(y_i). No norm or feed-forward, like the paper. W_Os starts at zero, so training
    starts from the one-layer head with a residual.

    text_in_output = False (SelfAttnCalvetHeadNoSkip) drops W_q(T_i) from y: it still feeds the self-attention,
    but y_i = W_O(cross-attention) + W_Os(...). With it in y, each H_i partly matches its own T_i whatever the
    audio, and at initialization the score varies ~10x less across clips than CalvetHead's (checked on random
    inputs, Dec 13), which is the likely reason t5_selfattn reached only 20.86 val mAP@10."""

    text_in_output = True

    def __init__(self, text_dim=1024, audio_dim=768, dim=1024, heads=8):
        super().__init__(text_dim, audio_dim, dim, heads)
        self.W_Qs, self.W_Ks, self.W_Vs, self.W_Os = (nn.Linear(dim, dim) for _ in range(4))
        nn.init.zeros_(self.W_Os.weight)
        nn.init.zeros_(self.W_Os.bias)

    def forward(self, audio, audio_mask, text, text_mask):
        t = self.W_q(text)                      # (n_text, N, dim)
        q = self.split(self.W_Q(t))             # (n_text, h, N, d_h)
        T = nn.functional.normalize(text.float(), dim=-1)
        w = self.token_weights(text, text_mask)
        scores = []
        for i in range(0, len(audio), AUDIO_CHUNK):
            a, a_mask = audio[i:i + AUDIO_CHUNK], audio_mask[i:i + AUDIO_CHUNK]
            k, v = self.split(self.W_K(self.W_k(a))), self.split(self.W_V(self.W_v(a)))  # (n_a, h, M, d_h)
            logits = torch.einsum('thnd,ahmd->athnm', q, k) / math.sqrt(q.shape[-1])
            logits = logits.masked_fill(~a_mask[:, None, None, None, :], float('-inf'))
            heads = torch.einsum('athnm,ahmd->atnhd', logits.softmax(-1), v).flatten(-2)  # (n_a, n_text, N, dim)
            x_audio = self.W_O(heads).flatten(0, 1)
            x = x_audio + t.repeat(len(a), 1, 1)                                        # (n_a * n_text, N, dim)
            qs, ks, vs = (self.split(W(x)) for W in (self.W_Qs, self.W_Ks, self.W_Vs))  # (n_a * n_text, h, N, d_h)
            keep = text_mask.repeat(len(a), 1)[:, None, None, :]                       # attend to real words only
            s = nn.functional.scaled_dot_product_attention(qs, ks, vs, attn_mask=keep)
            y = (x if self.text_in_output else x_audio) + self.W_Os(s.transpose(1, 2).flatten(-2))
            H = nn.functional.normalize(self.W_o(y).float(), dim=-1).unflatten(0, (len(a), -1))
            scores.append(((H * T).sum(-1) * w).sum(-1))
        return torch.cat(scores)


class SelfAttnCalvetHeadNoSkip(SelfAttnCalvetHead):
    """SelfAttnCalvetHead without the caption word's own projection in the output (see text_in_output). Starts
    exactly as the paper's head, since W_Os is zero at initialization."""

    text_in_output = False


class FPaSSTCrossSelfAttn(FPaSSTCross):
    """T5 (with time encoding) with SelfAttnCalvetHead: caption tokens compare their audio matches."""

    head_class = SelfAttnCalvetHead


ORDER_LAMBDA = 1.0  # weight of the order penalty in the score; a fixed guess, not tuned


def order_penalty(p, audio_mask, text_mask):
    """How much a caption's word order disagrees with where its words look in the audio.

    p: (n_a, n_text, N, M) attention of each caption token over the audio tokens (heads averaged; 0 on padding).
    Each token's expected time is its attention-weighted audio-token index, scaled to [0, 1] over the clip's real
    tokens. A token counts by how peaked its attention is (1 - entropy / max entropy): "dog" looking at seconds
    3-4 counts, "the" spread over the clip does not. For every pair of counted tokens i < j in the caption, the
    penalty grows with how much later i looks than j. Returns (n_a, n_text) in [0, 1]: 0 when the words that look
    somewhere specific look at the audio in caption order."""
    n_real = audio_mask.sum(-1).clamp(min=2).float()[:, None, None]             # (n_a, 1, 1)
    pos = torch.arange(p.shape[-1], device=p.device, dtype=torch.float32)
    t = (p * pos).sum(-1) / (n_real - 1)                                       # (n_a, n_text, N) expected time
    entropy = -(p * p.clamp_min(1e-9).log()).sum(-1)
    peak = (1 - entropy / n_real.log()).clamp(0, 1) * text_mask[None]           # (n_a, n_text, N)
    N = p.shape[2]
    before = torch.triu(torch.ones(N, N, dtype=torch.bool, device=p.device), diagonal=1)  # i earlier than j
    pair = peak[..., :, None] * peak[..., None, :] * before                     # (n_a, n_text, N, N)
    late = (t[..., :, None] - t[..., None, :]).clamp(min=0)                      # i looks later than j
    # dividing by at least 0.1: with few peaked words the penalty shrinks instead of amplifying rounding noise
    return (pair * late).sum((-1, -2)) / pair.sum((-1, -2)).clamp_min(0.1)


class OrderCalvetHead(CalvetHead):
    """CalvetHead whose score also checks word order: eq. 7's score minus ORDER_LAMBDA * order_penalty. Calvet's
    score averages independent word-to-audio matches, so a caption with its events swapped scores almost the same;
    this term lowers the score when words that come earlier in the caption attend to later audio. Uses each audio
    token's index as its time, so it does not depend on the time encoding. Same parameters as CalvetHead."""

    order_lambda = ORDER_LAMBDA

    def forward(self, audio, audio_mask, text, text_mask):
        q = self.split(self.W_Q(self.W_q(text)))  # (n_text, h, N, d_h)
        T = nn.functional.normalize(text.float(), dim=-1)
        w = self.token_weights(text, text_mask)
        scores = []
        for i in range(0, len(audio), AUDIO_CHUNK):
            a, a_mask = audio[i:i + AUDIO_CHUNK], audio_mask[i:i + AUDIO_CHUNK]
            k, v = self.split(self.W_K(self.W_k(a))), self.split(self.W_V(self.W_v(a)))  # (n_a, h, M, d_h)
            logits = torch.einsum('thnd,ahmd->athnm', q, k) / math.sqrt(q.shape[-1])
            p = logits.masked_fill(~a_mask[:, None, None, None, :], float('-inf')).softmax(-1)
            heads = torch.einsum('athnm,ahmd->atnhd', p, v).flatten(-2)  # (n_a, n_text, N, dim)
            H = nn.functional.normalize(self.W_o(self.W_O(heads)).float(), dim=-1)
            cos = (H * T).sum(-1)  # (n_a, n_text, N)
            penalty = order_penalty(p.float().mean(2), a_mask, text_mask)
            scores.append((cos * w).sum(-1) - self.order_lambda * penalty)
        return torch.cat(scores)


class FPaSSTCrossOrder(FPaSSTCross):
    """T5 (with time encoding) with the order-aware score (OrderCalvetHead). Meant to be trained with
    --order-pairs, so it sees captions that differ only in order."""

    head_class = OrderCalvetHead


# Stage-2 head variants (docs/core-study.md): T5 with time encoding (the baseline, t5_recipe1), one head setting
# changed each. head_class partials are staticmethods: since Python 3.14 a partial binds like a method.
class FPaSSTCross4Heads(FPaSSTCross):
    head_class = staticmethod(partial(CalvetHead, heads=4))


class FPaSSTCross16Heads(FPaSSTCross):
    head_class = staticmethod(partial(CalvetHead, heads=16))


class FPaSSTCross2Layer(FPaSSTCross):
    head_class = CalvetHead2


class FPaSSTCrossMaxAgg(FPaSSTCross):
    """Score = max over caption tokens instead of eq. 7's mean (models.calvet.MaxCalvetHead)."""
    head_class = MaxCalvetHead


class FPaSSTCrossSelfAttnNoSkip(FPaSSTCross):
    """Self-attention among caption tokens after cross-attention, fixed (SelfAttnCalvetHeadNoSkip)."""
    head_class = SelfAttnCalvetHeadNoSkip


class FPaSSTCrossAudioQuery(FPaSSTCross):
    """Audio tokens attend to caption tokens (models.calvet.AudioQueryCalvetHead)."""
    head_class = AudioQueryCalvetHead
