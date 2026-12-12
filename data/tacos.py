# TACOS (Primus et al., 2025; Zenodo record 15379789), for recipe 2's extra training data
# (docs/implementation-plan.md). Downloaded by data/download_tacos.sh. Only the weak (clip-level) captions are
# used: one caption per annotator per clip, like Clotho's captions. TACOS clips whose Freesound ID is in Clotho's
# validation or evaluation split are dropped, so no validation or test audio is trained on.
import os

import h5py
import librosa
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from data.clotho import CLIP_SECONDS
from models.passt import SAMPLE_RATE

# Gopika's copy on NYU Torch, shared read-only with the team like Jeff's Clotho (docs/setup.md). Elsewhere, the
# repo's own data/, filled by data/download_tacos.sh.
SHARED_DATA_DIR = '/scratch/gk1656/ml-final-project/data'
DATA_DIR = SHARED_DATA_DIR if os.path.isdir(os.path.join(SHARED_DATA_DIR, 'tacos')) \
    else os.path.dirname(os.path.abspath(__file__))
SPLITS = {'train': 'development_split.csv', 'test': 'test_split.csv'}


def split_files(root, split, extra_ids=()):
    """The split's TACOS files without those whose Freesound ID is in Clotho's validation or evaluation split (or in
    extra_ids). Returns (files as a pandas Series, the dropped files)."""
    files = pd.read_csv(encoding_errors="replace", filepath_or_buffer=os.path.join(root, SPLITS[split]))['filename']
    ids = pd.read_csv(encoding_errors="replace", filepath_or_buffer=os.path.join(root, 'metadata.csv')).set_index('filename')['freesound_id']
    drop = set(extra_ids)
    for s in ('validation', 'evaluation'):
        drop |= set(pd.to_numeric(pd.read_csv(encoding_errors="replace", filepath_or_buffer=os.path.join(root, f'clotho_metadata_{s}.csv'))['sound_id'], errors='coerce').dropna().astype(int))
    overlap = files[files.map(ids).isin(drop)]
    return files[~files.isin(overlap)], overlap


class Tacos(torch.utils.data.Dataset):
    """One item per clip, with its weak captions (usually 1, sometimes 2). Same interface as data.clotho.Clotho:
    .files, .captions (list of lists), .audio(i) -> (waveform padded to 30 s, fraction that is real audio).

    Audio is decoded and resampled to 32 kHz once, then cached in <DATA_DIR>/tacos_<split>_32k.hdf."""

    def __init__(self, split='train', data_dir=DATA_DIR):
        root = os.path.join(data_dir, 'tacos')
        files, overlap = split_files(root, split)
        weak = pd.read_csv(encoding_errors="replace", filepath_or_buffer=os.path.join(root, 'annotations_weak.csv')).groupby('filename')['text'].apply(list)
        files = files[files.isin(weak.index)]
        self.files = list(files)
        self.captions = [weak[f] for f in self.files]
        self.dropped_overlap = len(overlap)
        self.root = root
        self.cache = os.path.join(data_dir, f'tacos_{split}_32k.hdf')
        if not os.path.exists(self.cache):
            self._build_cache()
        with h5py.File(self.cache, 'r') as f:  # the cache must hold exactly these clips, in this order
            assert [n.decode() for n in f['files'][:]] == self.files, f'{self.cache} is stale; delete it and rerun'
        self.hdf = None

    def _build_cache(self):
        tmp = self.cache + '.tmp'
        seconds = []
        with h5py.File(tmp, 'w') as f:
            f.create_dataset('files', data=np.array(self.files, dtype='S'))
            ds = f.create_dataset('audio', shape=(len(self.files),), dtype=h5py.vlen_dtype(np.float32))
            for i, name in enumerate(tqdm(self.files, desc='Caching TACOS audio')):
                x = librosa.load(os.path.join(self.root, name), sr=SAMPLE_RATE, mono=True)[0]
                ds[i] = x
                seconds.append(len(x) / SAMPLE_RATE)
        os.rename(tmp, self.cache)
        s = np.array(seconds)
        print(f'Cached {len(s)} clips: {np.min(s):.1f}-{np.max(s):.1f} s (median {np.median(s):.1f}), '
              f'{(s > CLIP_SECONDS).sum()} longer than {CLIP_SECONDS} s (cut to {CLIP_SECONDS} s)', flush=True)

    def __len__(self):
        return len(self.files)

    def audio(self, i):
        """Returns (waveform padded to 30 s, fraction of the 30 s that is real audio), as Clotho.audio."""
        if self.hdf is None:
            self.hdf = h5py.File(self.cache, 'r')
        n = CLIP_SECONDS * SAMPLE_RATE
        x = self.hdf['audio'][i][:n]
        padded = np.zeros(n, dtype=np.float32)
        padded[:len(x)] = x
        return torch.from_numpy(padded), len(x) / n


class TacosCaptions(torch.utils.data.Dataset):
    """Training view: one item per (clip, weak caption), like data.clotho.ClothoCaptions. clip_offset shifts the
    clip ids past Clotho's, so the contrastive loss never treats a TACOS clip and a Clotho clip as the same."""

    def __init__(self, clips, clip_offset, caption_offset=None):
        self.clips = clips
        self.caption_offset = caption_offset  # --distill: caption_idx continues after Clotho's captions
        self.items = [(c, j) for c, caps in enumerate(clips.captions) for j in range(len(caps))]
        self.clip_offset = clip_offset

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        c, j = self.items[i]
        audio, length = self.clips.audio(c)
        return {'audio': audio, 'audio_length': length, 'caption': self.clips.captions[c][j],
                'clip': self.clip_offset + c,
                'caption_idx': -1 if self.caption_offset is None else self.caption_offset + i}


if __name__ == '__main__':  # builds the cache and prints a summary: python -m data.tacos
    clips = Tacos('train')
    n_caps = sum(len(c) for c in clips.captions)
    print(f'TACOS train: {len(clips)} clips, {n_caps} weak captions, {clips.dropped_overlap} clips dropped for '
          f'overlapping Clotho validation/evaluation')
    print('example:', clips.files[0], clips.captions[0])
