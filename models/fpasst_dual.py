# T4: dual encoder on fPaSST, same head and text side as T1 (models/primus.py), only the audio encoder changes.
from models.dual_encoder import DualEncoder
from models.fpasst import FPaSST


class FPaSSTDual(DualEncoder):
    """fPaSST (AudioSet strong) + RoBERTa-large. Clip embedding per 10 s window = mean of its 250 frame tokens,
    averaged over windows that contain audio, projected to 1024 dims, cosine similarity (as T1)."""

    def __init__(self):
        super().__init__(FPaSST().load_pretrained())
