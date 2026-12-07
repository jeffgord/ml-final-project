# Dual-encoder retrieval model (T1). Adapted from references/salsa (983b450): experiments/ex_dcase24.py
# (AudioRetrievalModel with salsa's default and README settings), models/audio/base.py and
# models/text/sentence_embedding_models.py.
import pickle
import string

import huggingface_hub
import torch
import torch.nn as nn
import transformers
from transformers import AutoModel, AutoTokenizer

from models.passt import PRETRAINED_DIR, PaSST, SAMPLE_RATE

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
    Audio and text are encoded separately so evaluation can encode each clip and caption once."""

    def __init__(self, text_model='roberta-large', embed_dim=1024, s_patchout_t=15, s_patchout_f=2,
                 max_caption_tokens=32):
        super().__init__()
        self.audio_encoder = PaSST(s_patchout_t=s_patchout_t, s_patchout_f=s_patchout_f)
        self.audio_encoder.load_pretrained()
        self.text_encoder = AutoModel.from_pretrained(
            text_model, add_pooling_layer=False, hidden_dropout_prob=0.2, attention_probs_dropout_prob=0.2,
            cache_dir=PRETRAINED_DIR)
        self.tokenizer = AutoTokenizer.from_pretrained(text_model, cache_dir=PRETRAINED_DIR)
        self.max_caption_tokens = max_caption_tokens
        self.audio_proj = nn.Linear(768, embed_dim)
        self.text_proj = nn.Linear(self.text_encoder.config.hidden_size, embed_dim)

    def encode_audio(self, audio, audio_length):
        """audio: (B, 30 s of samples), audio_length: (B,) fraction of real audio. Returns (B, embed_dim)."""
        B = len(audio)
        n = WINDOW_SECONDS * SAMPLE_RATE
        windows = audio.unfold(1, n, n).reshape(-1, n)  # (B * 3, n)
        x = self.audio_encoder(windows)[0].reshape(B, -1, 768)  # one vector per 10 s window
        # average only over windows that contain audio
        n_windows = torch.ceil(audio_length * x.shape[1]).long()
        mask = (torch.arange(x.shape[1], device=x.device)[None] < n_windows[:, None]).float()
        x = (x * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)
        return self.audio_proj(x)

    def encode_text(self, captions):
        """captions: list of B strings. Returns (B, embed_dim) from the first (<s>) token."""
        captions = [c.lower().translate(PUNCTUATION) for c in captions]
        tokens = self.tokenizer(captions, padding='max_length', max_length=self.max_caption_tokens,
                                truncation=True, return_tensors='pt').to(self.audio_proj.weight.device)
        x = self.text_encoder(input_ids=tokens['input_ids'], attention_mask=tokens['attention_mask'])[0][:, 0]
        return self.text_proj(x)

    def score(self, audio, text):
        """audio: (n_audio, d) from encode_audio, text: (n_text, d) from encode_text. Returns (n_audio, n_text)."""
        return similarity(audio, text)


def similarity(audio_embeddings, text_embeddings):
    """Cosine similarity, (n_audio, n_text)."""
    a = nn.functional.normalize(audio_embeddings.float(), dim=-1)
    t = nn.functional.normalize(text_embeddings.float(), dim=-1)
    return a @ t.T


# --- loading salsa's released checkpoint (passt_roberta.ckpt) ---

# salsa settings our DualEncoder hard-codes; a checkpoint trained with other values would load but be wrong.
EXPECTED_SALSA_HPARAMS = {
    ('audio_features', 'model'): 'passt',
    ('audio_features', 'segment_length'): 10,
    ('audio_features', 'hop_length'): 10,
    ('audio_features', 'aggregate'): 'mean',
    ('audio_features', 'adopt_n_layers'): 0,
    ('audio_features', 'model_config', 'return_sequence'): False,
    ('audio_features', 'sequence_model', 'num_layers'): 0,
    ('sentence_features', 'model'): 'roberta-large',
    ('sentence_features', 'adopt_n_layers'): 0,
    ('sentence_features', 'use_first_token'): True,
    ('sentence_features', 'max_sentence_tokens'): 32,
    ('sentence_features', 'remove_punctuation'): True,
    ('shared_representation_size',): 1024,
    ('normalize',): True,
}

SALSA_KEY_PREFIXES = {
    'audio_embedding_model.model.model.': 'audio_encoder.',
    'sentence_embedding_model.': 'text_encoder.',
    'project_audio.0.': 'audio_proj.',
    'project_sentence.0.': 'text_proj.',
}


class _Unpickler(pickle.Unpickler):
    # Guess, not yet checked against the file: salsa saves its sacred config as hyperparameters, which
    # may pickle sacred's read-only containers. Map them to dict/list so sacred need not be installed.
    def find_class(self, module, name):
        if module.startswith('sacred'):
            return {'ReadOnlyDict': dict, 'ReadOnlyList': list}[name]
        return super().find_class(module, name)


class _PickleModule:
    Unpickler = _Unpickler
    load = pickle.load


def load_salsa_checkpoint(model, path):
    ckpt = torch.load(path, map_location='cpu', weights_only=False, pickle_module=_PickleModule)

    hparams = ckpt.get('hyper_parameters', {})
    for keys, expected in EXPECTED_SALSA_HPARAMS.items():
        value = hparams
        for k in keys:
            value = value.get(k, '<missing>') if isinstance(value, dict) else '<missing>'
        if value != expected:
            raise ValueError(f'checkpoint has {".".join(keys)}={value!r}, our model assumes {expected!r}')

    state, skipped = {}, []
    for k, v in ckpt['state_dict'].items():
        prefix = next((p for p in SALSA_KEY_PREFIXES if k.startswith(p)), None)
        if prefix is None:
            skipped.append(k)
        else:
            state[SALSA_KEY_PREFIXES[prefix] + k[len(prefix):]] = v
    missing, unexpected = model.load_state_dict(state, strict=False)
    # RoBERTa's position_ids buffer is saved by some transformers versions and not others.
    missing = [k for k in missing if not k.endswith('position_ids')]
    unexpected = [k for k in unexpected if not k.endswith('position_ids')]
    if missing or unexpected:
        raise ValueError(f'missing keys: {missing}\nunexpected keys: {unexpected}')
    print(f'Loaded {path}. Skipped salsa-only parameters: {skipped}')
