"""Build Clotho-format synthetic clips from three distinct TACOS training recordings."""
import argparse
import csv
from pathlib import Path
import random
import sys
import re
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import soundfile as sf

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.tacos import DATA_DIR, Tacos
from data.tacos_extra import TRANSITIONS, crossfade, linked_caption, read_events
from data.tacos_overlap import eligible_files
from models.passt import SAMPLE_RATE

# Match the timed description as well as the recording's category. A background
# event in a "Piano" recording need not itself be piano music.
SOUNDS = {
    'Dog Bark': (r'\bbark', 'a dog barking'),
    'Cat Meow': (r'\bmeow', 'a cat meowing'),
    'Bird Chirp': (r'\b(?:bird|chirp)', 'bird calls'),
    'Footsteps': (r'\b(?:footstep|footfall)', 'footsteps'),
    'Speech': (r'\b(?:speak|talk|speech|conversation)', 'human speech'),
    'Clapping': (r'\bclap', 'clapping'),
    'Laughter': (r'\blaugh', 'laughter'),
    'Guitar': (r'\bguitar', 'a guitar'),
    'Piano': (r'\bpiano', 'a piano'),
    'Drums': (r'\bdrum', 'drumming'),
    'Bell': (r'\bbells?\b', 'a bell ringing'),
    'Trumpet': (r'\btrumpet', 'a trumpet'),
    'Motorcycle': (r'\b(?:motorcycle|motorbike)', 'a motorcycle'),
    'Helicopter': (r'\bhelicopter', 'a helicopter'),
    'Train': (r'\btrain\b', 'a train'),
    'Chainsaw': (r'\bchain\s?saw', 'a chainsaw'),
    'Sewing Machine': (r'\bsewing machine', 'a sewing machine'),
    'Siren': (r'\bsiren', 'a siren'),
    'Rain': (r'\brain', 'rain'),
    'Thunder': (r'\bthunder', 'thunder'),
    'Wind': (r'\bwind\b', 'wind'),
    'Waves': (r'\b(?:waves?|surf)\b', 'waves'),
}


def captions(types, texts, rng):
    a, b, c = [SOUNDS[t][1] for t in types]
    templates = [
        f'You hear {a}, followed by {b} and then {c}.',
        f'After {a}, the listener hears {b} and finally {c}.',
        f'The recording starts with {a}, shifts to {b}, and ends with {c}.',
        f'Between {a} at the beginning and {c} at the end, the listener hears {b}.',
        f'The sound of {a} opens the clip. It gives way to {b} and eventually {c}.',
        f'The sequence moves from {a} to {b} before concluding with {c}.',
        f'The opening sound is {a}. It gives way to {b}, with {c} closing the clip.',
        f'First comes the sound of {a}. The next sound is {b}, and the last is {c}.',
        f'Listen for {a} at the start, {b} in the middle, and {c} at the end.',
        f'The sound of {a} precedes {b}. The clip finishes with {c}.',
        f'There are three successive sounds, {a}, then {b}, and lastly {c}.',
        f'Before the closing sound of {c}, you hear {a} followed by {b}.',
    ]
    return rng.sample(templates, 4) + [linked_caption(texts, rng.sample(TRANSITIONS, 2))]


class MultisoundSampler:
    """Shared event index and waveform synthesis for offline export and online training."""

    def __init__(self, clips):
        self.clips = clips
        root = Path(clips.root)
        meta = pd.read_csv(root / 'metadata.csv', encoding_errors='replace').set_index('filename')
        events = read_events(root, eligible_files(meta, clips.files))
        pool = {}
        for idx, name in enumerate(clips.files):
            kind = meta.at[name, 'subclass']
            if kind not in SOUNDS:
                continue
            for e in events.get(name, []):
                if (2 * SAMPLE_RATE <= e.stop - e.start <= 12 * SAMPLE_RATE and e.stop <= 30 * SAMPLE_RATE
                        and len(e.text.split()) <= 8 and re.search(SOUNDS[kind][0], e.text, re.I)):
                    pool.setdefault(kind, []).append((idx, e))
        if len(pool) < 3:
            raise ValueError('Fewer than three eligible sound categories')
        self.meta = meta
        self.pool = pool
        self.kinds = sorted(pool)

    def sample(self, rng, used=None):
        for attempt in range(1000):
            kinds = rng.sample(self.kinds, 3)
            chosen = [rng.choice(self.pool[k]) for k in kinds]
            names = [self.clips.files[idx] for idx, _ in chosen]
            if len(set(self.meta.loc[names, 'freesound_id'])) != 3 or (used is not None and tuple(chosen) in used):
                continue
            crossfade_samples = SAMPLE_RATE // 2
            length = sum(e.stop - e.start for _, e in chosen) - 2 * crossfade_samples
            if not 15 * SAMPLE_RATE <= length <= 30 * SAMPLE_RATE:
                continue
            parts = []
            for idx, e in chosen:
                waveform, fraction = self.clips.audio(idx)
                if e.stop > round(len(waveform) * fraction):
                    break
                x = waveform[e.start:e.stop].numpy()
                rms = np.sqrt(np.mean(x*x))
                if rms < 0.001:
                    break
                gain = min(10**(12/20), 10**(-24/20) / rms, 0.95 / np.max(np.abs(x)))
                parts.append(x * gain)
            if len(parts) == 3:
                break
        else:
            raise ValueError('Unable to sample a valid triple after 1000 attempts')
        if used is not None:
            used.add(tuple(chosen))
        texts = captions(kinds, [e.text for _, e in chosen], rng)
        return crossfade(parts, crossfade_samples), texts, list(zip(chosen, names, kinds))


def generate(clips, output, count, seed):
    if count < 1:
        raise ValueError('--count must be positive')
    if output.exists():
        raise FileExistsError(f'Choose a new output directory: {output}')
    rng = random.Random(seed)
    sampler = MultisoundSampler(clips)
    used = set()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / 'dataset'
        root = stage / 'clotho_v2'
        audio = root / 'development'
        audio.mkdir(parents=True)
        with (root / 'clotho_captions_development.csv').open('w', newline='', encoding='utf8') as labels, \
                (stage / 'sources.csv').open('w', newline='', encoding='utf8') as sources:
            writer, provenance = csv.writer(labels), csv.writer(sources)
            writer.writerow(['file_name'] + [f'caption_{i}' for i in range(1, 6)])
            provenance.writerow(['file_name','order','source_file','freesound_id','subclass','original_text','author','license'])
            for i in range(count):
                waveform, texts, sources_used = sampler.sample(rng, used)
                filename = f'tacos_multi_{i+1:06}.wav'
                sf.write(audio / filename, waveform, SAMPLE_RATE, subtype='PCM_24')
                writer.writerow([filename, *texts])
                for pos, ((_, e), name, kind) in enumerate(sources_used, 1):
                    src = sampler.meta.loc[name]
                    provenance.writerow([filename,pos,name,src.freesound_id,kind,e.text,src.manufacturer,src.license])
        stage.rename(output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--count', type=int, default=8)
    parser.add_argument('--seed', type=int, default=409194)
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parent/'tacos_extra'/'multisound')
    args = parser.parse_args()
    if not (Path(DATA_DIR) / 'tacos_train_32k.hdf').is_file():
        parser.error('Prepare the TACOS training cache first (python -m data.tacos)')
    clips = Tacos('train')
    try:
        generate(clips, args.output, args.count, args.seed)
    finally:
        if clips.hdf is not None:
            clips.hdf.close()
    print(f'Wrote {args.count} clips to {args.output}')
