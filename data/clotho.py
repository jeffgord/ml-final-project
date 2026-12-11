# Clotho v2 dataset. Adapted from references/salsa (983b450): data/datasets/clotho_v2.py and
# data/datasets/dataset_base_classes.py (Clotho only, no mp3 compression, no sacred).
import os

import h5py
import librosa
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from models.passt import SAMPLE_RATE

# Jeff's copy on NYU Torch, shared read-only with the team (docs/setup.md), so teammates don't download Clotho.
# Used wherever it is readable; elsewhere (e.g. a laptop) the repo's own data/, filled by data/download_clotho.sh.
SHARED_DATA_DIR = '/scratch/jg5837/ml-final-project/data'
DATA_DIR = SHARED_DATA_DIR if os.path.isdir(SHARED_DATA_DIR) else os.path.dirname(os.path.abspath(__file__))
SPLITS = {'train': 'development', 'val': 'validation', 'test': 'evaluation'}
CLIP_SECONDS = 30  # every clip is zero-padded to 30 s (Clotho clips are 15-30 s)


class Clotho(torch.utils.data.Dataset):
    """One item per clip. Each clip has 5 captions.

    Audio is decoded and resampled to 32 kHz once, then cached in <DATA_DIR>/clotho_v2_<split>_32k.hdf.
    """

    def __init__(self, split, data_dir=DATA_DIR):
        self.split = SPLITS[split]
        root = os.path.join(data_dir, 'clotho_v2')
        captions = pd.read_csv(os.path.join(root, f'clotho_captions_{self.split}.csv'))
        self.files = list(captions['file_name'])
        self.captions = captions[[f'caption_{i}' for i in range(1, 6)]].values.tolist()
        self.cache = os.path.join(data_dir, f'clotho_v2_{self.split}_32k.hdf')
        if not os.path.exists(self.cache):
            self._build_cache(os.path.join(root, self.split))
        self.hdf = None  # opened lazily, once per data loader worker

    def _build_cache(self, audio_dir):
        tmp = self.cache + '.tmp'
        with h5py.File(tmp, 'w') as f:
            ds = f.create_dataset('audio', shape=(len(self.files),), dtype=h5py.vlen_dtype(np.float32))
            for i, name in enumerate(tqdm(self.files, desc=f'Caching {self.split} audio')):
                ds[i] = librosa.load(os.path.join(audio_dir, name), sr=SAMPLE_RATE, mono=True)[0]
        os.rename(tmp, self.cache)

    def __len__(self):
        return len(self.files)

    def audio(self, i):
        """Returns (waveform padded to 30 s, fraction of the 30 s that is real audio)."""
        if self.hdf is None:
            self.hdf = h5py.File(self.cache, 'r')
        n = CLIP_SECONDS * SAMPLE_RATE
        x = self.hdf['audio'][i][:n]
        padded = np.zeros(n, dtype=np.float32)
        padded[:len(x)] = x
        return torch.from_numpy(padded), len(x) / n

    def __getitem__(self, i):
        audio, length = self.audio(i)
        return {'audio': audio, 'audio_length': length, 'file': self.files[i], 'idx': i}


class ClothoCaptions(torch.utils.data.Dataset):
    """Training view of a Clotho split: one item per caption, as in salsa (clotho_v2.py), so an epoch sees
    each clip 5 times. Caption i belongs to clip i // 5."""

    def __init__(self, clips):
        self.clips = clips

    def __len__(self):
        return 5 * len(self.clips)

    def __getitem__(self, i):
        audio, length = self.clips.audio(i // 5)
        return {'audio': audio, 'audio_length': length, 'caption': self.clips.captions[i // 5][i % 5], 'clip': i // 5,
                'caption_idx': i}
