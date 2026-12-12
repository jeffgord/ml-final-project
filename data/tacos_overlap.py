"""Rebuild the TACOS/Clotho overlap inventory from the released split metadata."""
from pathlib import Path
import re

import pandas as pd

ROOT = Path(__file__).resolve().parent
REPORT = ROOT.parent / 'docs' / 'tacos_clotho_overlap.csv'


def name_key(name):
    return re.sub(r'[^a-z0-9]', '', Path(str(name)).stem.casefold())


def build_report(root):
    tacos = pd.read_csv(root / 'metadata.csv', encoding_errors='replace')
    splits = pd.concat([pd.read_csv(root / f'{s}_split.csv').assign(tacos_split=s)
                        for s in ('development', 'test')])
    tacos = tacos.merge(splits, validate='one_to_one')
    if len(tacos) != 12358 or tacos.freesound_id.isna().any():
        raise ValueError('Expected metadata for all 12,358 TACOS recordings')
    rows = []
    for split, expected in [('development', 3839), ('validation', 1045), ('evaluation', 1045)]:
        clotho = pd.read_csv(root / f'clotho_metadata_{split}.csv', encoding_errors='replace')
        if len(clotho) != expected:
            raise ValueError(f'Incomplete Clotho {split} metadata')
        ids = pd.to_numeric(clotho.sound_id, errors='coerce')
        known = tacos.merge(clotho.assign(freesound_id=ids)[['file_name','freesound_id']], on='freesound_id')
        rows.append(known.assign(clotho_split=split, match='freesound_id'))
        for filename in clotho.loc[ids.isna(), 'file_name']:
            matches = tacos[tacos.title.map(name_key) == name_key(filename)]
            rows.append(matches.assign(file_name=filename, clotho_split=split, match='title_candidate'))
    columns = ['freesound_id','filename','tacos_split','file_name','clotho_split','match']
    return pd.concat(rows)[columns].sort_values(['clotho_split','freesound_id','filename'])


def eligible_files(metadata, train_files):
    blocked = set(pd.read_csv(REPORT).freesound_id)
    ids = pd.to_numeric(metadata.loc[train_files, 'freesound_id'], errors='raise')
    return set(ids.index[ids.notna() & ~ids.isin(blocked)])


if __name__ == '__main__':
    report = build_report(ROOT / 'tacos')
    report.to_csv(REPORT, index=False)
    print(report.groupby(['match', 'clotho_split', 'tacos_split']).size())
