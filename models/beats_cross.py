"""T7: Calvet & Toledano's cross-attention head (models/calvet.py) on BEATs Iter3 patch tokens pooled to 4 freq x 1 per second."""
import math

import torch

from models.beats import BeatsEncoder
from models.calvet import CalvetWindows
from models.passt import SAMPLE_RATE


class BeatsCross(CalvetWindows):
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
