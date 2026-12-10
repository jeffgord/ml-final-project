"""T7 with the faster BEATs encoder (models/beats2.py), and with the clip-level time encoding and per-second mask from
models/fine_tokens.py, which T3 and T5 use (models/beats_cross.py builds its own, unscaled encoding)."""
from models.beats2 import Beats2Encoder
from models.calvet import CalvetWindows
from models.fine_tokens import second_mask, time_encoding

FREQ_ROWS = 4


class Beats2Cross(CalvetWindows):
    """Per 10 s window, BEATs' 8 freq x 62 time patch grid is average-pooled to 4 x 10 over unpadded patches
    (models/beats.py's pool_windows), windows are joined time-major with frequency fastest (120 tokens per 30 s clip,
    the same order as T3), the shared time encoding is added and seconds past the end of the audio are masked."""

    def __init__(self):
        super().__init__(Beats2Encoder())

    def encode_audio(self, audio, audio_length):
        windows, _ = self.audio_encoder(audio, audio_length, fine=True)  # (B, 3, 40, 768)
        x = windows.flatten(1, 2)
        n_seconds = x.shape[1] // FREQ_ROWS
        x = x + time_encoding(n_seconds, x.shape[-1], x.device).repeat_interleave(FREQ_ROWS, 0).to(x.dtype)
        mask = second_mask(audio_length, n_seconds).repeat_interleave(FREQ_ROWS, 1)
        return x * mask[..., None]
