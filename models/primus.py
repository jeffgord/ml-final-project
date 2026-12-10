# T1: Primus & Widmer's dual encoder (salsa), PaSST + RoBERTa-large, and loading their released checkpoint
# passt_roberta.ckpt. Adapted from references/salsa (983b450): experiments/ex_dcase24.py (AudioRetrievalModel
# with salsa's default and README settings, cmd_test_on_clothov2).
import pickle

import torch

from models.dual_encoder import WINDOW_SECONDS, DualEncoder
from models.passt import SAMPLE_RATE, PaSST


class Primus(DualEncoder):
    """salsa's architecture: PaSST (pretrained on AudioSet, patch dropping 15 time / 2 freq) + RoBERTa-large,
    one vector each, projected to 1024 dims, cosine similarity."""

    def __init__(self):
        super().__init__(PaSST().load_pretrained())


class PrimusPatchMean(Primus):
    """Diagnostic: T1 with each window's vector taken as the mean of PaSST's patch tokens (the ones T3 pools; only
    patches kept by patchout) instead of the mean of the CLS and distillation tokens. Tests whether PaSST's patch
    tokens are weaker clip representations, like fPaSST's mean of frame tokens (T4)."""

    def window_embeddings(self, audio, audio_length):
        B, n = len(audio), WINDOW_SECONDS * SAMPLE_RATE
        _, grid, kept = self.audio_encoder(audio.unfold(1, n, n).reshape(-1, n))  # (B * 3, 8, 62, D)
        x = (grid.sum((1, 2)) / kept.sum()).reshape(B, -1, self.audio_dim)  # dropped patches are zeros
        n_windows = torch.ceil(audio_length * x.shape[1]).long()
        return x, torch.arange(x.shape[1], device=x.device)[None] < n_windows[:, None]


# salsa settings Primus hard-codes; a checkpoint trained with other values would load but be wrong.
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
