"""Recipe-1 BEATs Iter3 retrieval models for Clotho (T6 and T7)."""
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint
from torchaudio.transforms import Resample

from models.beats_backbone.BEATs import BEATs, BEATsConfig
from models.calvet import CalvetWindows
from models.dual_encoder import DualEncoder, WINDOW_SECONDS
from models.passt import PRETRAINED_DIR, SAMPLE_RATE

WEIGHTS = Path(PRETRAINED_DIR) / 'BEATs_iter3.pt'
WINDOW_SAMPLES = SAMPLE_RATE * WINDOW_SECONDS
PATCH_TIMES = 62
PATCH_BANDS = 8


class BeatsEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        if not WEIGHTS.is_file():
            raise FileNotFoundError(f'Run checkpoints/download_beats.sh to prepare {WEIGHTS}')
        state = torch.load(WEIGHTS, map_location='cpu', weights_only=True)
        cfg = BEATsConfig(state['cfg'])
        if cfg.finetuned_model or cfg.input_patch_size != 16 or cfg.encoder_embed_dim != 768:
            raise ValueError('Expected the pretrained BEATs Iter3 encoder')
        self.model = BEATs(cfg)
        self.model.load_state_dict(state['model'], strict=True)
        self.resample = Resample(SAMPLE_RATE, 16000)

    def pool_windows(self, windows, lengths, fine):
        # Kaldi hop is 10 ms. Each time patch spans 16 hops and contains 8 frequency tokens.
        starts = torch.arange(PATCH_TIMES, device=windows.device) * (16 * SAMPLE_RATE // 100)
        valid = starts < lengths[:, None]
        mask = valid.repeat_interleave(PATCH_BANDS, dim=1)
        with torch.autocast(windows.device.type, enabled=False):
            waves = self.resample(windows.float())
        x, _ = self.model.extract_features(waves, patch_padding_mask=~mask)
        x = x.float().masked_fill(~mask[..., None], 0)
        if not fine:
            return (x.sum(1) / mask.sum(1, keepdim=True))[:, None]
        # Upstream flattens (time, frequency), with frequency varying fastest.
        grid = x.unflatten(1, (PATCH_TIMES, PATCH_BANDS)).permute(0, 3, 1, 2)
        pooled = F.adaptive_avg_pool2d(grid, (10, 4))
        weights = F.adaptive_avg_pool1d(valid.float()[:, None], 10)
        return (pooled / weights.clamp_min(1e-8)[..., None]).permute(0, 2, 3, 1).flatten(1, 2)

    def forward(self, audio, audio_length, fine=False):
        windows = audio.unfold(1, WINDOW_SAMPLES, WINDOW_SAMPLES)
        offsets = torch.arange(windows.size(1), device=audio.device) * WINDOW_SAMPLES
        lengths = ((audio_length * audio.size(1)).round().long()[:, None] - offsets).clamp(0, WINDOW_SAMPLES)
        valid = lengths > 0
        # Recompute small groups of windows in backward to keep the full contrastive batch.
        chunks = []
        for waves, sizes in zip(windows[valid].split(4), lengths[valid].split(4)):
            if self.training and torch.is_grad_enabled():
                chunks.append(checkpoint(self.pool_windows, waves, sizes, fine, use_reentrant=False))
            else:
                chunks.append(self.pool_windows(waves, sizes, fine))
        tokens = torch.cat(chunks)
        out = tokens.new_zeros((*lengths.shape, *tokens.shape[1:]))
        out[valid] = tokens
        return out, lengths


class BeatsDual(DualEncoder):
    def __init__(self):
        super().__init__(BeatsEncoder())

    def window_embeddings(self, audio, audio_length):
        windows, lengths = self.audio_encoder(audio, audio_length)
        return windows.squeeze(2), lengths > 0


class CalvetBeats(CalvetWindows):
    def __init__(self):
        super().__init__(BeatsEncoder())
        seconds = torch.arange(30)[:, None]
        scales = torch.exp(torch.arange(0, 768, 2) * (-math.log(10000) / 768))
        phases = seconds * scales
        self.register_buffer('time_positions', torch.stack((phases.sin(), phases.cos()), -1).flatten(1))

    def encode_audio(self, audio, audio_length):
        windows, lengths = self.audio_encoder(audio, audio_length, fine=True)
        valid = torch.arange(10, device=audio.device) * SAMPLE_RATE < lengths[..., None]
        tokens = windows.flatten(1, 2)
        positions = self.time_positions[:windows.size(1) * 10].repeat_interleave(4, dim=0)
        return (tokens + positions) * valid.flatten(1).repeat_interleave(4, dim=1)[..., None]
