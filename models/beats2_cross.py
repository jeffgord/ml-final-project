"""T7 with the faster BEATs encoder (models/beats2.py), and with the clip-level time encoding and per-second mask from
models/fine_tokens.py, which T3 and T5 use (models/beats_cross.py builds its own, unscaled encoding)."""
from models.beats2 import RECOMPUTE_LAYERS, Beats2Encoder
from models.calvet import CalvetWindows
from models.fine_tokens import TOKENS_PER_SECOND, WINDOW_SECONDS, second_mask, time_encoding

FREQ_ROWS = 4


class Beats2Cross(CalvetWindows):
    """Per 10 s window, BEATs' 8 freq x 62 time patch grid is average-pooled to 4 x 10 over unpadded patches
    (models/beats.py's pool_windows), windows are joined time-major with frequency fastest (120 tokens per 30 s clip,
    the same order as T3), the shared time encoding is added and seconds past the end of the audio are masked."""

    tokens_per_second = TOKENS_PER_SECOND
    pool = 'avg'  # or 'max' (docs/core-study.md grid)
    recompute_layers = RECOMPUTE_LAYERS  # memory only: recomputing more layers gives the same outputs

    def __init__(self):
        super().__init__(Beats2Encoder(self.recompute_layers))
        self.audio_encoder.time_cells = round(WINDOW_SECONDS * self.tokens_per_second)
        self.audio_encoder.pool = self.pool

    def encode_audio(self, audio, audio_length):
        windows, _ = self.audio_encoder(audio, audio_length, fine=True)  # (B, 3, 4 * time cells, 768)
        x = windows.flatten(1, 2)
        n_steps = x.shape[1] // FREQ_ROWS
        pe = time_encoding(n_steps, x.shape[-1], x.device, self.tokens_per_second)
        x = x + pe.repeat_interleave(FREQ_ROWS, 0).to(x.dtype)
        mask = second_mask(audio_length, n_steps).repeat_interleave(FREQ_ROWS, 1)
        return x * mask[..., None]
