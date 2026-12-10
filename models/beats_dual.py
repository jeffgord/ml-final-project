"""T6: dual encoder (models/dual_encoder.py) on BEATs Iter3 window embeddings."""
from models.beats import BeatsEncoder
from models.dual_encoder import DualEncoder


class BeatsDual(DualEncoder):
    def __init__(self):
        super().__init__(BeatsEncoder())

    def window_embeddings(self, audio, audio_length):
        windows, lengths = self.audio_encoder(audio, audio_length)
        return windows.squeeze(2), lengths > 0
