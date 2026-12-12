"""Generate paired A-then-B / B-then-A training clips from timestamped TACOS events."""
import argparse
import csv
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
import random
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import soundfile as sf

from data.tacos_overlap import eligible_files
from data.tacos import DATA_DIR, Tacos
from models.passt import SAMPLE_RATE

OUTPUT = Path(__file__).resolve().parent / 'tacos_extra' / 'train'


@dataclass(frozen=True)
class Event:
    text: str
    start: int  # inclusive source sample at 32 kHz
    stop: int   # exclusive


def read_events(root, train_files):
    table = pd.read_csv(root / 'annotations_strong.csv', usecols=['filename', 'text', 'onset', 'offset'])
    table = table[table.filename.isin(train_files)].dropna().copy()
    for key in ('onset', 'offset'):
        table[key] = pd.to_numeric(table[key], errors='coerce')
    table = table[np.isfinite(table.onset) & np.isfinite(table.offset) & (table.onset >= 0)
                  & (table.offset > table.onset)]
    events = {}
    for filename, rows in table.groupby('filename'):
        unique = set()
        for row in rows.itertuples():
            text = row.text.strip()
            start, stop = round(row.onset * SAMPLE_RATE), round(row.offset * SAMPLE_RATE)
            if text and stop - start >= 3:
                unique.add(Event(text, start, stop))
        events[filename] = sorted(unique, key=lambda e: (e.start, e.stop, e.text))
    return events


def choose_pair(events, length, rng):
    # A sentence annotated in both intervals would make the swapped caption ambiguous.
    def labels_in(event):
        return {other.text.casefold().rstrip('.!?') for other in events
                if other.start < event.stop and event.start < other.stop}

    eligible = [e for e in events if e.stop <= length]
    labels = {e: labels_in(e) for e in eligible}
    pairs = [(a, b) for a, b in combinations(eligible, 2)
             if b.start >= a.stop
             and a.text.casefold().rstrip('.!?') not in labels[b]
             and b.text.casefold().rstrip('.!?') not in labels[a]]
    return rng.choice(pairs) if pairs else None


def overlap_size(left, right, requested):
    return min(requested, left // 2, right // 2)


def crossfade(parts, requested):
    """Linear overlap-add with complementary gains; reserve half of each part per join."""
    result = parts[0].copy()
    edge = min(requested, len(result) // 2)
    result[:edge] *= np.arange(edge, dtype=np.float32) / max(edge, 1)
    for left, right in zip(parts, parts[1:]):
        n = overlap_size(len(left), len(right), requested)
        if n:
            weight = (np.arange(n, dtype=np.float32) + 0.5) / n
            result[-n:] = result[-n:] * (1 - weight) + right[:n] * weight
        result = np.concatenate((result, right[n:]))
    edge = min(requested, len(parts[-1]) // 2)
    if edge:
        result[-edge:] *= np.arange(edge - 1, -1, -1, dtype=np.float32) / edge
    return result


TRANSITIONS = ('Then', 'Next', 'After that', 'Shortly afterward', 'Following this',
               'A moment later', 'Soon afterward', 'In the next part')


def linked_caption(texts, transitions):
    sentences = [texts[0].strip().rstrip('.!?')]
    for text, connector in zip(texts[1:], transitions):
        clause = text.strip().rstrip('.!?')
        if clause.startswith(('A ', 'An ', 'The ')):
            clause = clause[0].lower() + clause[1:]
        sentences.append(f'{connector}, {clause}')
    return '. '.join(sentences) + '.'


def generate(clips, output, seed=409194, fade_seconds=0.5, max_pairs=None):
    if not np.isfinite(fade_seconds) or fade_seconds < 0:
        raise ValueError('fade_seconds must be finite and nonnegative')
    if max_pairs is not None and max_pairs < 1:
        raise ValueError('max_pairs must be positive')
    if output.exists():
        raise FileExistsError(f'{output} already exists; choose a new --output')
    root = Path(clips.root)
    sources = pd.read_csv(root / 'metadata.csv', encoding_errors='replace',
                          usecols=['filename', 'freesound_id', 'manufacturer', 'license']).set_index('filename')
    events = read_events(root, eligible_files(sources, clips.files))
    indices = list(range(len(clips)))
    rng = random.Random(seed)
    rng.shuffle(indices)
    fade_samples = round(fade_seconds * SAMPLE_RATE)
    output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with TemporaryDirectory(dir=output.parent, prefix='.tacos-extra-') as tmp:
        staged = Path(tmp) / 'dataset'
        audio_dir = staged / 'audio'
        audio_dir.mkdir(parents=True)
        with (staged / 'manifest.csv').open('w', encoding='utf-8', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=[
                'filename', 'caption', 'pair_id', 'order', 'source_filename', 'freesound_id',
                'source_author', 'source_license', 'first_text', 'first_start_sample', 'first_stop_sample',
                'second_text', 'second_start_sample', 'second_stop_sample',
                'join_sample', 'crossfade_samples', 'num_samples', 'sample_rate', 'fade_seconds'])
            writer.writeheader()
            for index in indices:
                source = clips.files[index]
                candidates = events.get(source, [])
                if len(candidates) < 2:
                    continue
                waveform, fraction = clips.audio(index)
                pair = choose_pair(candidates, round(len(waveform) * fraction), rng)
                if pair is None:
                    continue
                segments = {e: waveform[e.start:e.stop].numpy() for e in pair}
                connector = rng.choice(TRANSITIONS)
                overlap = overlap_size(*(len(segments[e]) for e in pair), fade_samples)
                for order, (first, second) in [('ab', pair), ('ba', pair[::-1])]:
                    filename = f'audio/{index:06d}_{order}.wav'
                    audio = crossfade([segments[first], segments[second]], fade_samples)
                    sf.write(staged / filename, audio, SAMPLE_RATE, subtype='FLOAT')
                    caption = linked_caption([first.text, second.text], [connector])
                    writer.writerow(dict(filename=filename, caption=caption, pair_id=index, order=order,
                                         source_filename=source, freesound_id=sources.at[source, 'freesound_id'],
                                         source_author=sources.at[source, 'manufacturer'], source_license=sources.at[source, 'license'],
                                         first_text=first.text, first_start_sample=first.start, first_stop_sample=first.stop,
                                         second_text=second.text, second_start_sample=second.start, second_stop_sample=second.stop,
                                         join_sample=len(segments[first]) - overlap, crossfade_samples=overlap, num_samples=len(audio),
                                         sample_rate=SAMPLE_RATE, fade_seconds=fade_seconds))
                count += 1
                if count == max_pairs:
                    break
        if not count:
            raise ValueError('No eligible event pairs in the filtered TACOS training split')
        staged.rename(output)
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT, help='new directory for WAVs and manifest.csv')
    parser.add_argument('--max-pairs', type=int, help='maximum source recordings (two outputs per pair)')
    parser.add_argument('--seed', type=int, default=409194)
    parser.add_argument('--fade-seconds', type=float, default=0.5, help='requested crossfade duration at each join and fade at the outer edges')
    args = parser.parse_args()
    cache = Path(DATA_DIR) / 'tacos_train_32k.hdf'
    if not cache.is_file():
        parser.error(f'Missing prepared training cache {cache}. See docs/setup.md (TACOS).')
    clips = Tacos('train')
    try:
        count = generate(clips, args.output, args.seed, args.fade_seconds, args.max_pairs)
    finally:
        if clips.hdf is not None:
            clips.hdf.close()
    print(f'Wrote {2 * count} clips from {count} TACOS training recordings to {args.output}')


if __name__ == '__main__':
    main()
