# Order pairs from TACOS's timestamped events (docs/implementation-plan.md, "Recipe 2 revision"): two events of one
# recording, joined in both orders and captioned from a template, so the two clips and the two captions differ only
# in order. This file has the templates and the TACOS-test order test (utils/evaluate_order.py scores it); the
# on-the-fly training pairs will reuse pick_pair, splice and caption. Event reading and fades are Leo's
# (data/tacos_extra.py).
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
from tqdm import tqdm

from data.clotho import CLIP_SECONDS, DATA_DIR as CLOTHO_DIR
from data.tacos import DATA_DIR as TACOS_DIR, split_files
from data.tacos_extra import Event, faded, read_events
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
