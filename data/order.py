# Order pairs from TACOS's timestamped events (docs/implementation-plan.md, "Recipe 2 revision"): two events of one
# recording, joined in both orders and captioned from a template, so the two clips and the two captions differ only
# in order. This file has the templates, the training pairs (OrderPairs, utils/train.py --order-pairs) and the
# TACOS-test order test (utils/evaluate_order.py scores it). Event reading is Leo's (data/tacos_extra.py); faded is
# his too, copied from data/tacos_extra.py at d9b3b38 (6d9687a replaced it with crossfades; the order-test cache was
# built with this one, so training pairs must use it too);
# OrderPairs.loader's batch mixing is adapted from his online multisound loader (6d9687a).
#
#   python -m data.order   # on Torch (CPU): writes data/tacos_order_test.csv (commit it) and builds the audio cache
import csv
import os
import random
from itertools import combinations
from pathlib import Path

import h5py
import librosa
import numpy as np
import pandas as pd
import torch
from torch.utils.data import ConcatDataset, DataLoader
from tqdm import tqdm

from data.clotho import CLIP_SECONDS, DATA_DIR as CLOTHO_DIR
from data.tacos import DATA_DIR as TACOS_DIR, split_files
from data.tacos_extra import Event, read_events
from models.passt import SAMPLE_RATE

HERE = os.path.dirname(os.path.abspath(__file__))
TEST_CSV = os.path.join(HERE, 'tacos_order_test.csv')  # the fixed test pairs, committed
TEST_CACHE = os.path.join(HERE, 'tacos_order_test_32k.hdf')  # their spliced audio, built per clone from the CSV
SEED = 409194
MIN_EVENT_SECONDS = 1  # shorter events would be mostly fade
MIN_GAP_SECONDS = 1    # between the two events in the source recording
FADE_SECONDS = 0.5

# {first} plays first. A template names the events in play order if {first} comes first in it ("forward"), else in
# reverse. Training and test templates share no connective ("afterwards", "later", "once", "before that" are test only).
TRAIN_TEMPLATES = [
    '{first}, then {second}',
    '{first}, and then {second}',
    '{first}, followed by {second}',
    '{first}, after which {second}',
    '{first} before {second}',
    'first {first}, then {second}',
    'first {first}, and then {second}',
    'at first {first}, then {second}',
    'in the beginning {first}, and at the end {second}',
    '{first}, and next {second}',
    '{first}, then eventually {second}',
    '{second} after {first}',
    'after {first}, {second}',
    '{second}, preceded by {first}',
    'before {second}, {first}',
    '{second}, but first {first}',
    'at the end {second}, after {first}',
    '{second} only after {first}',
]
TEST_TEMPLATES = [
    '{first}, and afterwards {second}',
    '{first}, and later {second}',
    '{first}, and once it stops, {second}',
    '{second}, but before that {first}',
    '{second}, and before that {first}',
    '{second} once {first} has stopped',
]


def is_forward(template):
    return template.index('{first}') < template.index('{second}')


def caption(template, first, second):
    """'A dog barks.' and 'A car passes.' with '{first}, then {second}' -> 'A dog barks, then a car passes.'"""
    def clean(t):
        t = t.strip().rstrip('.!?').strip()
        return t[:1].lower() + t[1:]
    s = template.format(first=clean(first), second=clean(second))
    return s[:1].upper() + s[1:] + '.'


def pick_pair(events, n_samples, rng):
    """A random (earlier, later) pair of the recording's events, or None. Both events are inside the first n_samples
    and at least MIN_EVENT_SECONDS long, they are MIN_GAP_SECONDS apart, joined they fit in CLIP_SECONDS, their texts
    differ, and neither text is also annotated during the other event (else the swapped caption is ambiguous)."""
    key = lambda e: e.text.casefold().rstrip('.!?')
    labels = {e: {key(o) for o in events if o.start < e.stop and e.start < o.stop} for e in events}
    ok = [e for e in events if e.stop <= n_samples and e.stop - e.start >= MIN_EVENT_SECONDS * SAMPLE_RATE]
    pairs = [(a, b) for a, b in combinations(ok, 2)
             if b.start - a.stop >= MIN_GAP_SECONDS * SAMPLE_RATE
             and (a.stop - a.start) + (b.stop - b.start) <= CLIP_SECONDS * SAMPLE_RATE
             and key(a) != key(b) and key(a) not in labels[b] and key(b) not in labels[a]]
    return rng.choice(pairs) if pairs else None



def faded(samples, fade_samples):
    """Apply a linear ramp at each end, with at least one unattenuated sample."""
    samples = samples.copy()
    n = min(fade_samples, (len(samples) - 1) // 2)
    if n:
        ramp = np.arange(n, dtype=np.float32) / n
        samples[:n] *= ramp
        samples[-n:] *= ramp[::-1]
    return samples


def splice(waveform, first, second):
    """The two events cut from waveform (numpy, 32 kHz), each faded in and out, joined with no gap."""
    fade = round(FADE_SECONDS * SAMPLE_RATE)
    return np.concatenate([faded(waveform[e.start:e.stop], fade) for e in (first, second)])


def build_test_csv():
    """One pair per eligible recording of TACOS test, without recordings that are also in Clotho (development,
    validation or evaluation, by Freesound ID), each with a random test template."""
    root = Path(TACOS_DIR) / 'tacos'
    dev = pd.read_csv(os.path.join(CLOTHO_DIR, 'clotho_v2', 'clotho_metadata_development.csv'), encoding_errors='replace')
    dev_ids = pd.to_numeric(dev['sound_id'], errors='coerce').dropna().astype(int)
    files, dropped = split_files(str(root), 'test', dev_ids)
    events = read_events(root, set(files))
    rng = random.Random(SEED)
    rows = []
    for name in tqdm(sorted(events), desc='Picking TACOS test pairs'):
        n = min(round(librosa.get_duration(path=root / name) * SAMPLE_RATE), CLIP_SECONDS * SAMPLE_RATE)
        pair = pick_pair(events[name], n, rng)
        if pair:
            a, b = pair
            rows.append({'filename': name, 'template': rng.choice(TEST_TEMPLATES),
                         'first_text': a.text, 'first_start': a.start, 'first_stop': a.stop,
                         'second_text': b.text, 'second_start': b.start, 'second_stop': b.stop})
    with open(TEST_CSV, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f'{len(rows)} pairs from {len(files)} TACOS test recordings ({len(dropped)} dropped as Clotho overlap, '
          f'{len(files) - len(events)} without timestamped events) -> {TEST_CSV}')


class OrderPairs(torch.utils.data.Dataset):
    """Training order pairs from tacos (a data.tacos.Tacos): its recordings' timestamped events, its audio cache.
    Item 2k plays pair k's two events in order, item 2k+1 reversed, captioned with the same random training template,
    so the two clips and the two captions differ only in order. loader() picks new pairs every epoch and puts both
    clips of a pair in one batch, where each caption is the other clip's hard negative under the contrastive loss."""

    def __init__(self, tacos, pairs_per_batch, seed, clip_offset):
        self.tacos, self.pairs_per_batch, self.seed, self.clip_offset = tacos, pairs_per_batch, seed, clip_offset
        events = read_events(Path(tacos.root), set(tacos.files))
        full = CLIP_SECONDS * SAMPLE_RATE
        self.recordings = [(i, events[f]) for i, f in enumerate(tacos.files)
                           if f in events and pick_pair(events[f], full, random.Random(0))]
        self.picks = []  # (recording, seed) per pair of the current epoch
        print(f'Order pairs: {len(self.recordings)} of {len(tacos)} TACOS train recordings have an eligible event pair',
              flush=True)

    def __len__(self):
        return 2 * len(self.picks)

    def __getitem__(self, i):
        k, reverse = divmod(i, 2)
        r, seed = self.picks[k]
        rng = random.Random(seed)  # both items of the pair redo the same choices
        while True:  # events past the end of the cached audio are rare; then take the next recording
            clip, events = self.recordings[r]
            padded, fraction = self.tacos.audio(clip)
            x = padded[:round(fraction * len(padded))].numpy()
            pair = pick_pair(events, len(x), rng)
            if pair:
                break
            r = (r + 1) % len(self.recordings)
        template = rng.choice(TRAIN_TEMPLATES)
        a, b = pair[::-1] if reverse else pair
        wave = splice(x, a, b)
        n = CLIP_SECONDS * SAMPLE_RATE
        audio = np.zeros(n, dtype=np.float32)
        audio[:len(wave)] = wave
        return {'audio': torch.from_numpy(audio), 'audio_length': len(wave) / n, 'caption': caption(template, a.text, b.text),
                'clip': self.clip_offset + i, 'caption_idx': -1}

    def loader(self, real, epoch, batch_size):
        """One epoch: as many batches as real alone fills, each with pairs_per_batch pairs (both clips) and the rest
        from real, drawn without replacement (so some real items wait for a later epoch). Pairs are new every epoch
        (one per recording while enough recordings are left) and reproducible from seed and epoch."""
        rng = random.Random(f'{self.seed}:{epoch}')
        steps = len(real) // batch_size
        n_pairs, n_real = steps * self.pairs_per_batch, batch_size - 2 * self.pairs_per_batch
        recordings = range(len(self.recordings))
        chosen = rng.sample(recordings, n_pairs) if n_pairs <= len(recordings) else rng.choices(recordings, k=n_pairs)
        self.picks = [(r, rng.getrandbits(64)) for r in chosen]
        real_items = rng.sample(range(len(real)), steps * n_real)
        batches = []
        for s in range(steps):
            pairs = range(s * self.pairs_per_batch, (s + 1) * self.pairs_per_batch)
            batch = real_items[s * n_real:(s + 1) * n_real] + [len(real) + 2 * k + j for k in pairs for j in (0, 1)]
            rng.shuffle(batch)
            batches.append(batch)
        return DataLoader(ConcatDataset([real, self]), batch_sampler=batches)


class TacosOrderTest(torch.utils.data.Dataset):
    """Two items per pair: item 2p plays pair p's events in order, item 2p+1 reversed. .captions[i] is item i's
    caption, .forward[p] whether pair p's template names the events in play order."""

    def __init__(self):
        self.rows = pd.read_csv(TEST_CSV).to_dict('records')
        events = [(Event(r['first_text'], r['first_start'], r['first_stop']),
                   Event(r['second_text'], r['second_start'], r['second_stop'])) for r in self.rows]
        self.captions = [caption(r['template'], *texts) for r, (a, b) in zip(self.rows, events)
                         for texts in ((a.text, b.text), (b.text, a.text))]
        self.forward = [is_forward(r['template']) for r in self.rows]
        if not os.path.exists(TEST_CACHE):
            self._build_cache(events)
        self.hdf = None

    def _build_cache(self, events):
        root = Path(TACOS_DIR) / 'tacos'
        tmp = TEST_CACHE + '.tmp'
        with h5py.File(tmp, 'w') as f:
            ds = f.create_dataset('audio', shape=(len(self),), dtype=h5py.vlen_dtype(np.float32))
            for p, (r, (a, b)) in enumerate(tqdm(list(zip(self.rows, events)), desc='Caching order-test audio')):
                x = librosa.load(root / r['filename'], sr=SAMPLE_RATE, mono=True)[0]
                ds[2 * p], ds[2 * p + 1] = splice(x, a, b), splice(x, b, a)
        os.rename(tmp, TEST_CACHE)

    def __len__(self):
        return 2 * len(self.rows)

    def __getitem__(self, i):
        if self.hdf is None:
            self.hdf = h5py.File(TEST_CACHE, 'r')
        n = CLIP_SECONDS * SAMPLE_RATE
        x = self.hdf['audio'][i][:n]
        padded = np.zeros(n, dtype=np.float32)
        padded[:len(x)] = x
        return {'audio': torch.from_numpy(padded), 'audio_length': len(x) / n}


if __name__ == '__main__':
    if not os.path.exists(TEST_CSV):
        build_test_csv()
    data = TacosOrderTest()
    print(f'{len(data.rows)} pairs, {sum(data.forward)} with play-order templates; example:', data.captions[:2])
