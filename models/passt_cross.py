# T3: Calvet & Toledano's cross-attention head (models/calvet.py) on PaSST patch tokens pooled to 4 freq x 1 per second.
from functools import partial

import torch
import torch.nn as nn

from models.calvet import CalvetHead, CalvetWindows, WeightedCalvetHead
from models.fpasst_cross import CalvetHead2
from models.fine_tokens import TOKENS_PER_SECOND, WINDOW_SECONDS, second_mask, time_encoding
from models.passt import SAMPLE_RATE


class PaSSTCross(CalvetWindows):
    """T3: T2 with fine audio tokens. Per 10 s window, PaSST's 8 freq x 62 time patch grid is average-pooled to
    4 x 10 (1 token per second, 4 frequency rows); windows are joined (120 tokens per 30 s clip, time-major,
    frequency fastest), the clip-level time encoding is added, and seconds past the end of the audio are masked.
    During training, patchout drops patches; pooling averages only the kept patches of each cell by their
    original (freq, time) position, and cells with none kept are masked. Text tokens and head are T2's."""

    freq_rows = 4
    tokens_per_second = TOKENS_PER_SECOND
    pool = 'avg'  # or 'max' (docs/core-study.md grid), or 'attn' (learned query per cell)
    use_time_encoding = True

    def __init__(self):
        super().__init__()
        if self.pool == 'attn':  # one query per output token of a window, zero-init: starts as average pooling
            cells = (self.freq_rows, round(WINDOW_SECONDS * self.tokens_per_second))
            self.pool_query = nn.Parameter(torch.zeros(*cells, 768))

    def audio_tokens(self, audio, audio_length):
        """Returns (B, 120, 768) tokens and a matching bool mask (other sizes in the sweep variants below)."""
        n = WINDOW_SECONDS * SAMPLE_RATE
        _, grid, kept = self.audio_encoder(audio.unfold(1, n, n).reshape(-1, n))  # (B * 3, 8, 62, D), (8, 62)
        return self.fine_tokens(grid, kept, audio_length)

    def fine_tokens(self, grid, kept, audio_length):
        B = len(audio_length)
        cells = (self.freq_rows, round(WINDOW_SECONDS * self.tokens_per_second))
        weight = nn.functional.adaptive_avg_pool2d(kept[None, None].float(), cells)  # share of kept patches
        if self.pool == 'max':  # max over kept patches only; cells with none kept are masked below
            x = nn.functional.adaptive_max_pool2d(grid.permute(0, 3, 1, 2).masked_fill(~kept, float('-inf')), cells)
            x = x.masked_fill(weight == 0, 0)
        elif self.pool == 'attn':  # softmax over the kept patches of each cell, scored by that cell's query
            (F, T), D = cells, grid.shape[-1]
            R, C = grid.shape[1] // F, grid.shape[2] // T
            assert R * F == grid.shape[1] and C * T == grid.shape[2], 'attention pooling needs exact cells'
            g = grid.reshape(-1, F, R, T, C, D).transpose(2, 3).reshape(-1, F, T, R * C, D)
            k = kept.reshape(F, R, T, C).transpose(1, 2).reshape(F, T, R * C)
            w = torch.einsum('bftpd,ftd->bftp', g.float(), self.pool_query.float())
            w = w.masked_fill(~k, float('-inf')).softmax(-1).nan_to_num(0)  # cells with none kept: 0
            x = torch.einsum('bftp,bftpd->bdft', w.to(g.dtype), g)            # (B * 3, D, F, T)
        else:
            x = nn.functional.adaptive_avg_pool2d(grid.permute(0, 3, 1, 2), cells)    # (B * 3, D, 4, 10)
            x = (x / weight.clamp_min(1e-8)).to(grid.dtype)
        x = x.permute(0, 3, 2, 1).reshape(B, -1, grid.shape[-1])                   # (B, 120, D)
        n_steps = x.shape[1] // self.freq_rows  # time steps per clip
        if self.use_time_encoding:
            pe = time_encoding(n_steps, x.shape[-1], x.device, self.tokens_per_second)
            x = x + pe.repeat_interleave(self.freq_rows, 0).to(x.dtype)
        mask = second_mask(audio_length, n_steps).repeat_interleave(self.freq_rows, 1)
        cell_kept = (weight[0, 0] > 0).T.flatten().repeat(n_steps // cells[1])  # (120,), same order as x
        return x, mask & cell_kept

    def encode_audio(self, audio, audio_length):
        x, mask = self.audio_tokens(audio, audio_length)
        return x * mask[..., None]


# Sweep variants (recipe 1, docs/implementation-plan.md "Hyperparameter sweeps, on T3 only"): one setting changed each.
class PaSSTCrossNoTime(PaSSTCross):
    """No clip-level time encoding (as T5's ablation fpasst_cross_notime)."""
    use_time_encoding = False


class PaSSTCross1Row(PaSSTCross):
    freq_rows = 1


class PaSSTCross2Rows(PaSSTCross):
    freq_rows = 2


class PaSSTCross8Rows(PaSSTCross):
    """PaSST's full frequency resolution; a row dropped by patchout is masked in that step."""
    freq_rows = 8


class PaSSTCrossHalfTps(PaSSTCross):
    """0.5 tokens per second (2 s each)."""
    tokens_per_second = 0.5


class PaSSTCross2Tps(PaSSTCross):
    """2 tokens per second (0.5 s each, 3-4 patches)."""
    tokens_per_second = 2


class PaSSTCross4Heads(PaSSTCross):
    head_class = staticmethod(partial(CalvetHead, heads=4))  # staticmethod: since Python 3.14 a partial binds like a method


class PaSSTCross16Heads(PaSSTCross):
    head_class = staticmethod(partial(CalvetHead, heads=16))


class PaSSTCross2Layer(PaSSTCross):
    """Two-layer head (CalvetHead2, models/fpasst_cross.py), comparable with T5's fpasst_cross_notime_2layer."""
    head_class = CalvetHead2


class PaSSTCrossWindows(PaSSTCross):
    """Diagnostic: T2's 3 window tokens (PaSST's clip embedding per 10 s window, no time encoding, as in T2) followed
    by T3's 120 fine tokens, all as keys/values of the same head. Tests whether T3 lacks the clip-level summary that
    PaSST's CLS/distillation tokens give T2."""

    def audio_tokens(self, audio, audio_length):
        n = WINDOW_SECONDS * SAMPLE_RATE
        clip, grid, kept = self.audio_encoder(audio.unfold(1, n, n).reshape(-1, n))
        fine, fine_mask = self.fine_tokens(grid, kept, audio_length)
        windows = clip.reshape(len(audio), -1, clip.shape[-1]).to(fine.dtype)  # (B, 3, D)
        window_mask = second_mask(audio_length, windows.shape[1])  # window starts inside the audio, as T2's mask
        return torch.cat([windows, fine], 1), torch.cat([window_mask, fine_mask], 1)


class PaSSTCrossWeighted(PaSSTCross):
    """T3 with learned caption-token weights in the score (models.calvet.WeightedCalvetHead)."""
    head_class = WeightedCalvetHead
