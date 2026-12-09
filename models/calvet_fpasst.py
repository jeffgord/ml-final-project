# T5: Calvet & Torre's cross-attention head (models/calvet.py) on fPaSST frame tokens pooled to 1 per second.
import torch.nn as nn

from models.calvet import CalvetHead
from models.dual_encoder import DualEncoder
from models.fine_tokens import TOKENS_PER_SECOND, WINDOW_SECONDS, second_mask, time_encoding
from models.fpasst import FPaSST
from models.passt import SAMPLE_RATE


class CalvetFPaSST(DualEncoder):
    """fPaSST + RoBERTa-large, fine-tuned end to end. Audio tokens: per 10 s window, the 250 frame tokens
    (40 ms each) are average-pooled to 10 (exactly 25 frames each), windows are joined (30 tokens per 30 s
    clip), a fixed clip-level time encoding is added, and seconds past the end of the audio are masked.
    Text tokens and head are T2's."""

    use_time_encoding = True
    freq_augment = False

    def __init__(self):
        super().__init__(FPaSST(freq_augment=self.freq_augment).load_pretrained())
        del self.audio_proj, self.text_proj  # the head does its own projections
        self.head = CalvetHead()

    def audio_tokens(self, audio, audio_length):
        """Returns (B, 30, 768) tokens and (B, 30) bool mask."""
        B, n = len(audio), WINDOW_SECONDS * SAMPLE_RATE
        frames = self.audio_encoder(audio.unfold(1, n, n).reshape(-1, n))[1]  # (B * 3, 250, 768)
        x = nn.functional.adaptive_avg_pool1d(frames.transpose(1, 2), WINDOW_SECONDS * TOKENS_PER_SECOND)
        x = x.transpose(1, 2).reshape(B, -1, frames.shape[-1])  # (B, 30, 768)
        if self.use_time_encoding:
            x = x + time_encoding(x.shape[1], x.shape[2], x.device).to(x.dtype)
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


class CalvetFPaSSTNoTime(CalvetFPaSST):
    """Ablation of T5: identical, but no clip-level time encoding. Tokens still carry fPaSST's own position
    within their 10 s window, not which window they came from."""

    use_time_encoding = False


class CalvetFPaSSTNoTimeAug(CalvetFPaSSTNoTime):
    """T5 without time encoding (the version we keep), plus frequency augmentation as in FPaSSTDualAug."""

    freq_augment = True
