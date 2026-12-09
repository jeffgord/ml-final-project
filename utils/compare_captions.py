# Compares models caption by caption: mean AP@10 per caption group, the difference between two models with a
# paired bootstrap 95% interval, and the captions where they disagree most. CPU only; reads utils/per_caption.py's
# CSVs. Groups are simple keyword rules on the caption text (GROUPS below), so they can be read and checked.
#
#   python -m utils.compare_captions analysis/t4_recipe1_val.csv analysis/t5_recipe1_val.csv
# The first file is the baseline: differences are (each other model) - (first model).
import argparse
import os
import re

import numpy as np
import pandas as pd

# name -> regex on the lowercased caption (whole words)
GROUPS = {
    'order (then, before, after...)': r'\b(?:then|before|after|afterwards|followed|later|finally|until|eventually)\b',
    'start/end (begins, starts, ends)': r'\b(?:begins?|starts?|ends?|stops?|beginning|end)\b',
    'simultaneous (while, as, during)': r'\b(?:while|during|meanwhile|simultaneously)\b|\bat the same time\b',
    'speech (talk, voice, people)': r'\b(?:talk\w*|speak\w*|voices?|people|person|man|woman|men|women|conversation|chatter\w*)\b',
    'music (music, sing, instrument)': r'\b(?:music\w*|sing\w*|song|instrument\w*|guitar|piano|drums?|melody)\b',
    'water and rain': r'\b(?:water|rain\w*|stream|river|waves?|ocean|splash\w*|drip\w*|pour\w*)\b',
    'birds and animals': r'\b(?:birds?|chirp\w*|tweet\w*|dogs?|bark\w*|animals?|insects?|crickets?|frogs?)\b',
    'vehicles and traffic': r'\b(?:cars?|vehicles?|traffic|engines?|trains?|trucks?|motor\w*|bus|planes?|horns?)\b',
    'wind': r'\b(?:wind\w*|breeze|gust\w*)\b',
}


def add_groups(df):
    text = df['caption'].str.lower()
    g = {name: text.str.contains(rx, regex=True) for name, rx in GROUPS.items()}
    words = text.str.split().str.len()
    g['short caption (<=10 words)'] = words <= 10
    g['long caption (>15 words)'] = words > 15
    g['short clip (<20 s)'] = df['clip_seconds'] < 20
    g['full-length clip (>=29 s)'] = df['clip_seconds'] >= 29
    g['all captions'] = pd.Series(True, index=df.index)
    return pd.DataFrame(g)


def paired_bootstrap(a, b, n=1000, seed=0):
    """95% interval of mean(b - a), resampling captions with replacement (the same captions for both models)."""
    d = b - a
    idx = np.random.default_rng(seed).integers(0, len(d), (n, len(d)))
    means = d[idx].mean(1)
    return np.percentile(means, [2.5, 97.5])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('csvs', nargs='+', help='utils/per_caption.py outputs for the same split; first = baseline')
    parser.add_argument('--examples', type=int, default=8, help='captions to show where models disagree most')
    args = parser.parse_args()

    names = [os.path.basename(p).rsplit('_', 1)[0] for p in args.csvs]
    dfs = [pd.read_csv(p) for p in args.csvs]
    for df in dfs[1:]:
        assert (df['caption'] == dfs[0]['caption']).all(), 'files must come from the same split'
    base = dfs[0]
    groups = add_groups(base)

    rows = []
    for g in groups.columns:
        m = groups[g].values
        if not m.any():
            continue
        row = {'group': g, 'n': int(m.sum())}
        for name, df in zip(names, dfs):
            row[name] = 100 * df['ap10'].values[m].mean()
        for name, df in zip(names[1:], dfs[1:]):
            lo, hi = paired_bootstrap(base['ap10'].values[m], df['ap10'].values[m])
            row[f'{name} - {names[0]}'] = f'{100 * (df["ap10"].values[m] - base["ap10"].values[m]).mean():+.2f} [{100 * lo:+.1f}, {100 * hi:+.1f}]'
        rows.append(row)
    pd.set_option('display.width', 250, 'display.max_columns', 20, 'display.max_colwidth', 120)
    print('Mean AP@10 (%) per caption group. Differences: mean [95% paired bootstrap]; an interval containing 0')
    print('means the models are not distinguishable on that group. Groups overlap; one caption can be in several.\n')
    print(pd.DataFrame(rows).round(2).to_string(index=False))

    for name, df in zip(names[1:], dfs[1:]):
        diff = df['ap10'] - base['ap10']
        show = base[['caption', 'clip_seconds']].assign(**{f'rank {names[0]}': base['rank'], f'rank {name}': df['rank']})
        print(f'\nCaptions where {name} beats {names[0]} most:')
        print(show.loc[diff.sort_values(ascending=False).index[:args.examples]].to_string(index=False))
        print(f'\nCaptions where {name} loses to {names[0]} most:')
        print(show.loc[diff.sort_values().index[:args.examples]].to_string(index=False))
