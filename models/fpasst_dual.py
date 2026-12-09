# T4: dual encoder on fPaSST, same head and text side as T1 (models/primus.py), only the audio encoder changes.
from models.dual_encoder import DualEncoder
from models.fpasst import FPaSST


class FPaSSTDual(DualEncoder):
    """fPaSST (AudioSet strong) + RoBERTa-large. Clip embedding per 10 s window = mean of its 250 frame tokens,
    averaged over windows that contain audio, projected to 1024 dims, cosine similarity (as T1)."""

    freq_augment = False

    def __init__(self):
        super().__init__(FPaSST(freq_augment=self.freq_augment).load_pretrained())


class FPaSSTDualAug(FPaSSTDual):
    """T4 plus frequency augmentation (filter augment and frequency warp, as in fPaSST's AudioSet pretraining).
    An ablation: fPaSST's own fine-tuning leaves both off."""

    freq_augment = True
