# Writes docs/results.md, an overview of every model's status and results, from results.csv, ensemble_results.csv
# (utils/ensemble.py and utils/rerank_llm.py with --record) and each run's checkpoints/<run>/run.json and history.csv. Numbers are never typed by hand; rerun after each new result:
#   python -m utils.summarize
# Standard library only, so it runs anywhere.
import csv
import datetime
import glob
import json
import os

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
OUT = os.path.join(ROOT, 'docs', 'results.md')

# registered model name -> (plan id, encoder, head, audio tokens); see docs/implementation-plan.md, "Models"
MODELS = {
    'primus': ('T1', 'PaSST', 'dual encoder', '1 vector'),
    'calvet_windows': ('T2', 'PaSST', 'Calvet cross-attention', '≤3 windows'),
    'passt_cross': ('T3', 'PaSST', 'Calvet cross-attention', '4 freq × 1/s'),
    'fpasst_dual': ('T4', 'fPaSST', 'dual encoder', '1 vector'),
    'fpasst_cross': ('T5', 'fPaSST', 'Calvet cross-attention', '1/s'),
    'beats2_dual': ('T6', 'BEATs', 'dual encoder', '1 vector'),
    'beats2_cross': ('T7', 'BEATs', 'Calvet cross-attention', '4 freq × 1/s'),
}
# older or ablation versions: name -> (plan id it varies, what differs)
VARIANTS = {
    'passt_cross_notime': ('T3', 'no clip-level time encoding'),
    'passt_cross_1row': ('T3', '1 frequency row'),
    'passt_cross_2rows': ('T3', '2 frequency rows'),
    'passt_cross_8rows': ('T3', '8 frequency rows (no frequency pooling)'),
    'passt_cross_05tps': ('T3', '0.5 tokens/s'),
    'passt_cross_2tps': ('T3', '2 tokens/s'),
    'passt_cross_4heads': ('T3', '4 attention heads'),
    'passt_cross_16heads': ('T3', '16 attention heads'),
    'passt_cross_2layer': ('T3', '2-layer head (CalvetHead2)'),
    'passt_cross_windows': ('T3', "T2's 3 window tokens + T3's 120 fine tokens (diagnostic)"),
    'passt_cross_weighted': ('T3', 'learned caption-token weights in the score'),
    'fpasst_cross_weighted': ('T5', 'learned caption-token weights in the score'),
    'primus_patchmean': ('T1', 'window vector = mean of PaSST patch tokens, not CLS/dist (diagnostic)'),
    'beats_dual': ('T6', 'old BEATs encoder (models/beats.py), slower; same model'),
    'beats_cross': ('T7', 'old BEATs encoder, unscaled time encoding (not comparable with T3/T5)'),
    'fpasst_cross_notime': ('T5', 'no clip-level time encoding'),
    'fpasst_cross_notime_aug': ('T5', 'no time encoding, frequency augmentation'),
    'fpasst_cross_notime_5tps': ('T5', 'no time encoding, 5 tokens/s'),
    'fpasst_cross_notime_2layer': ('T5', 'no time encoding, 2-layer head'),
    'fpasst_dual_aug': ('T4', 'frequency augmentation'),
    'fpasst_cross_selfattn': ('T5', 'self-attention among caption tokens after cross-attention'),
    'fpasst_cross_order': ('T5', 'order-aware head: attention-order penalty in the score'),
    'calvet_fpasst_notime_aug': ('T5', 'old name of fpasst_cross_notime_aug'),
}
VARIANTS.update({  # stage-2 head variants on T5 (docs/core-study.md)
    'fpasst_cross_4heads': ('T5', '4 attention heads'),
    'fpasst_cross_16heads': ('T5', '16 attention heads'),
    'fpasst_cross_2layer': ('T5', '2-layer head (CalvetHead2)'),
    'fpasst_cross_maxagg': ('T5', 'max over caption tokens instead of mean (eq. 7)'),
    'fpasst_cross_audioq': ('T5', 'audio tokens as queries, caption tokens as keys/values'),
    'fpasst_cross_selfattn_noskip': ('T5', 'self-attention among caption tokens, no word skip in the output'),
    'passt_cross_02tps_attn': ('T3', '0.2 tokens/s, attention pooling'),
    'fpasst_cross_attn': ('T5', 'attention pooling'),
})
# token grid (docs/core-study.md): 0.2 / 4 tokens/s and max pooling for T3, T5, T7
for _name, _id in [('passt_cross', 'T3'), ('fpasst_cross', 'T5'), ('beats2_cross', 'T7')]:
    for _suffix, _what in [('_02tps', '0.2 tokens/s'), ('_02tps_max', '0.2 tokens/s, max pooling'),
                           ('_max', 'max pooling'), ('_4tps', '4 tokens/s'), ('_4tps_max', '4 tokens/s, max pooling')]:
        VARIANTS[_name + _suffix] = (_id, _what)
# stage-2 head variants repeated on PaSST's best stage-1 cell (0.2 tokens/s, max pooling)
for _suffix in ('4heads', '16heads', '2layer', 'maxagg', 'audioq', 'selfattn_noskip', 'weighted'):
    VARIANTS['passt_cross_02tps_max_' + _suffix] = ('T3', '0.2 tokens/s, max pooling; ' + VARIANTS['fpasst_cross_' + _suffix][1])
    VARIANTS['beats2_cross_02tps_max_' + _suffix] = ('T7', '0.2 tokens/s, max pooling; ' + VARIANTS['fpasst_cross_' + _suffix][1])
# published numbers (mAP@10 on Clotho v2 test), for orientation only: different training data or recipes
PUBLISHED = [
    ('salsa (Primus & Widmer), Clotho-only stage 1, PaSST dual encoder', '28.20 (README) / 28.93 (paper)'),
    ('Calvet & Toledano, Clotho-only, dual encoder / token-level attention', '30.41 / 29.58'),
    ('salsa released checkpoint (Clotho + AudioCaps + WavCaps + distillation)', '40.11 (README)'),
]


def pct(x):
    return f'{100 * float(x):.2f}' if x not in (None, '') else '—'


def load_runs():
    """run name -> {'model', 'recipe', 'best' (best val row of history.csv), 'epochs'}"""
    runs = {}
    for path in glob.glob(os.path.join(ROOT, 'checkpoints', '*', 'run.json')):
        with open(path) as f:
            info = json.load(f)
        history_path = os.path.join(os.path.dirname(path), 'history.csv')
        history = list(csv.DictReader(open(history_path))) if os.path.exists(history_path) else []
        best = max(history, key=lambda r: float(r['mAP@10'])) if history else None
        runs[info['run']] = {'model': info['model'], 'recipe': str(info['recipe']), 'best': best,
                             'epochs': len(history), 'total_epochs': info['settings']['epochs']}
    return runs


def load_tests():
    """Latest test row of results.csv per (model, run)."""
    rows = {}
    with open(os.path.join(ROOT, 'results.csv'), newline='') as f:
        for r in csv.DictReader(f):
            if r['split'] == 'test':
                rows[(r['model'], r['run'])] = r  # later rows win
    return rows


def load_ensembles():
    """Rows of ensemble_results.csv, in the order they were recorded (empty if there is none yet)."""
    path = os.path.join(ROOT, 'ensemble_results.csv')
    if not os.path.exists(path):
        return []
    with open(path, newline='') as f:
        return list(csv.DictReader(f))


def main_run(test_rows):
    """The model's main recipe-1 run: the one named *_recipe1, else the first without 'seed' in its name.
    The others (more seeds) are listed beside it rather than replacing it."""
    for pick in (lambda r: r['run'].endswith('_recipe1'), lambda r: 'seed' not in r['run'], lambda r: True):
        main = [r for r in test_rows if pick(r)]
        if main:
            return main[0]


def main():
    runs, tests = load_runs(), load_tests()
    lines = [
        '# Results so far',
        '',
        f'Generated by `python -m utils.summarize` on {datetime.date.today()} from `results.csv` and '
        '`checkpoints/<run>/{run.json,history.csv}`. Do not edit by hand; rerun it after each new result. Only runs '
        'whose files are committed show up. mAP@10 and recalls in %, Clotho v2 test unless marked val.',
        '',
        '## Status (recipe 1)',
        '',
        '| # | Model | Encoder | Head | Audio tokens | Status | Test mAP@10 | Variants on test |',
        '| --- | --- | --- | --- | --- | --- | --- | --- |',
    ]
    for name, (tid, enc, head, tokens) in MODELS.items():
        model_runs = [r for r, v in runs.items() if v['model'] == name and v['recipe'] == '1']
        test = [r for k, r in tests.items() if k[0] == name and r['recipe'] == '1']
        if test:
            status = 'done'
        elif model_runs:
            v = runs[model_runs[0]]
            status = f'trained {v["epochs"]}/{v["total_epochs"]} epochs, no test row'
        else:
            status = 'not trained yet'
        variants = ', '.join(f'`{k[0]}` {pct(r["mAP@10"])}' for k, r in tests.items()
                             if VARIANTS.get(k[0], ('',))[0] == tid and r['recipe'] == '1')
        main = main_run(test) if test else None
        seeds = [r for r in test if r is not main]
        value = '—' if main is None else pct(main['mAP@10']) + (
            f' (other seeds: {", ".join(pct(r["mAP@10"]) for r in seeds)})' if seeds else '')
        lines.append(f'| {tid} | `{name}` | {enc} | {head} | {tokens} | {status} | {value} | {variants or "—"} |')

    lines += [
        '',
        '## Test results',
        '',
        '| # | Model | Run | Recipe | Test mAP@10 | R@1 | R@5 | R@10 | Best val mAP@10 (epoch) | Score time (s) | Commit |',
        '| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |',
    ]
    def plan_id(model):
        return MODELS.get(model, VARIANTS.get(model, ('ref',)))[0]

    # by plan id, the main model before its variants
    for (model, run), r in sorted(tests.items(), key=lambda kv: (plan_id(kv[0][0]) != 'ref', plan_id(kv[0][0]),
                                                                 kv[0][0] not in MODELS, kv[0][1])):
        tid = plan_id(model)
        best = runs.get(run, {}).get('best')
        val = f'{pct(best["mAP@10"])} ({best["epoch"]})' if best else '—'
        commit = r['commit'] + (' (dirty)' if r['uncommitted_changes'] == 'True' else '')
        lines.append(f'| {tid} | `{model}` | {run or "—"} | {r["recipe"] or "—"} | **{pct(r["mAP@10"])}** | '
                     f'{pct(r["R@1"])} | {pct(r["R@5"])} | {pct(r["R@10"])} | {val} | {r["score_seconds"]} | {commit} |')

    ensembles = load_ensembles()
    if ensembles:
        lines += ['', '## Ensembles and reranking', '',
                  'Scores of several trained models, standardised per caption and averaged. Inverted softmax uses '
                  'all test captions at once (transductive); the Qwen2-Audio-7B-Instruct reranker is zero-shot and '
                  'scores each caption on its own. Setups, temperatures and rerank weights are chosen on val.', '',
                  '| System | Members | Selection | Inverted softmax t | Rerank weight | Val mAP@10 | Test mAP@10 | '
                  'R@1 | R@5 | R@10 | Commit |',
                  '| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |']
        for r in ensembles:
            commit = r['commit'] + (' (dirty)' if r['uncommitted_changes'] == 'True' else '')
            val = pct(r['val_mAP@10']) if r['val_mAP@10'] not in ('', 'nan') else '—'
            lines.append(f'| {r["system"]} | {r["members"]} | {r["selection"]} | {r["inverted_softmax"] or "—"} | '
                         f'{r["rerank_weight"] or "—"} | {val} | **{pct(r["mAP@10"])}** | {pct(r["R@1"])} | '
                         f'{pct(r["R@5"])} | {pct(r["R@10"])} | {commit} |')

    val_only = [(run, v) for run, v in runs.items() if not any(k[1] == run for k in tests)]
    if val_only:
        lines += ['', '## Trained, not yet on test (val only)', '',
                  '| # | Model | Run | Recipe | Epochs | Best val mAP@10 (epoch) |', '| --- | --- | --- | --- | --- | --- |']
        for run, v in sorted(val_only):
            tid = MODELS.get(v['model'], VARIANTS.get(v['model'], ('?',)))[0]
            best = f'{pct(v["best"]["mAP@10"])} ({v["best"]["epoch"]})' if v['best'] else '—'
            lines.append(f'| {tid} | `{v["model"]}` | {run} | {v["recipe"]} | {v["epochs"]}/{v["total_epochs"]} | {best} |')

    lines += ['', '## Variants', '', '| Model | Varies | What differs |', '| --- | --- | --- |']
    lines += [f'| `{name}` | {tid} | {what} |' for name, (tid, what) in VARIANTS.items()]
    lines += ['', '## Published numbers (orientation only)', '', '| Source | mAP@10 |', '| --- | --- |']
    lines += [f'| {src} | {num} |' for src, num in PUBLISHED]

    with open(OUT, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print(f'wrote {os.path.relpath(OUT, ROOT)}')


if __name__ == '__main__':
    main()
