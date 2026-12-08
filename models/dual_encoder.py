# Dual-encoder head for any audio encoder: audio and text each pooled to one vector, projected to a shared
# space and compared by cosine similarity. models/primus.py builds T1 from it. Adapted from references/salsa
# (983b450): experiments/ex_dcase24.py (AudioRetrievalModel with salsa's default and README settings),
# models/audio/base.py and models/text/sentence_embedding_models.py.
import string

import huggingface_hub
import torch
import torch.nn as nn
import transformers
from transformers import AutoModel, AutoTokenizer

from models.passt import PRETRAINED_DIR, SAMPLE_RATE

# Keep job logs readable: hide Hugging Face progress bars, Hub notices and RoBERTa's load report
# (it only lists the unused lm_head keys, which is expected; see AGENTS.md). Errors still show.
transformers.logging.set_verbosity_error()
transformers.logging.disable_progress_bar()
huggingface_hub.utils.logging.set_verbosity_error()
huggingface_hub.utils.disable_progress_bars()

WINDOW_SECONDS = 10
PUNCTUATION = str.maketrans('', '', string.punctuation)


class DualEncoder(nn.Module):
    """Every model implements encode_audio, encode_text and score, which is all utils/evaluate.py uses.
    Audio and text are encoded separately so evaluation can encode each clip and caption once.

    audio_encoder takes (B, 10 s of 32 kHz audio) and returns (clip_embedding (B, audio_dim), ...), as
    models/passt.py's PaSST does. The text side (RoBERTa-large, max 32 tokens) is salsa's."""

    def __init__(self, audio_encoder, audio_dim=768, text_model='roberta-large', embed_dim=1024,
                 max_caption_tokens=32):
        super().__init__()
        self.audio_encoder, self.audio_dim = audio_encoder, audio_dim
        self.text_encoder = AutoModel.from_pretrained(
            text_model, add_pooling_layer=False, hidden_dropout_prob=0.2, attention_probs_dropout_prob=0.2,
            cache_dir=PRETRAINED_DIR)
        self.tokenizer = AutoTokenizer.from_pretrained(text_model, cache_dir=PRETRAINED_DIR)
        self.max_caption_tokens = max_caption_tokens
        self.audio_proj = nn.Linear(audio_dim, embed_dim)
        self.text_proj = nn.Linear(self.text_encoder.config.hidden_size, embed_dim)

    def window_embeddings(self, audio, audio_length):
        """audio: (B, 30 s of samples), audio_length: (B,) fraction of real audio. Returns PaSST's clip
        embedding of each 10 s window, (B, 3, audio_dim), and which windows contain audio, (B, 3) bool."""
        B = len(audio)
        n = WINDOW_SECONDS * SAMPLE_RATE
        windows = audio.unfold(1, n, n).reshape(-1, n)  # (B * 3, n)
        x = self.audio_encoder(windows)[0].reshape(B, -1, self.audio_dim)
        n_windows = torch.ceil(audio_length * x.shape[1]).long()
        return x, torch.arange(x.shape[1], device=x.device)[None] < n_windows[:, None]

    def text_tokens(self, captions):
        """captions: list of B strings. Returns RoBERTa's output for every token, (B, max_caption_tokens,
        hidden), and which tokens are real (not padding), (B, max_caption_tokens) bool."""
        captions = [c.lower().translate(PUNCTUATION) for c in captions]
        tokens = self.tokenizer(captions, padding='max_length', max_length=self.max_caption_tokens,
                                truncation=True, return_tensors='pt').to(self.text_encoder.device)
        x = self.text_encoder(input_ids=tokens['input_ids'], attention_mask=tokens['attention_mask'])[0]
        return x, tokens['attention_mask'].bool()

    def encode_audio(self, audio, audio_length):
        """Returns (B, embed_dim): the mean over windows that contain audio."""
        x, mask = self.window_embeddings(audio, audio_length)
        mask = mask.float()
        x = (x * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)
        return self.audio_proj(x)

    def encode_text(self, captions):
        """Returns (B, embed_dim) from the first (<s>) token."""
        return self.text_proj(self.text_tokens(captions)[0][:, 0])

    def score(self, audio, text):
        """audio: (n_audio, d) from encode_audio, text: (n_text, d) from encode_text. Returns (n_audio, n_text)."""
        return similarity(audio, text)


def similarity(audio_embeddings, text_embeddings):
    """Cosine similarity, (n_audio, n_text)."""
    a = nn.functional.normalize(audio_embeddings.float(), dim=-1)
    t = nn.functional.normalize(text_embeddings.float(), dim=-1)
    return a @ t.T

