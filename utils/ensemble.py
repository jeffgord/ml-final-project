# Ensembles of trained models, chosen on validation, reported once on test.
#
# Each model scores every caption against every clip on val and test (cached in analysis/scores/, so each model is
# computed once). Scores are standardised per caption (dual-encoder cosines and cross-attention scores are on
# different scales), then every subset of the given models is averaged with equal weights, with or without inverted
# softmax (Smith et al. 2017: each clip's scores are normalised over all captions, which demotes "hub" clips that
# score high for many captions; it uses the whole set of captions at once). The best setup on val is printed with
# its single test number; test numbers for the other setups are never printed, so test is not used to choose.
#
# With --record, test results go to ensemble_results.csv (utils/summarize.py adds them to docs/results.md).
#
#   python -m utils.ensemble t1=primus:/scratch/jg5837/ml-final-project/checkpoints/t1_recipe2/best.pt \
#       t5=fpasst_cross:checkpoints/t5_tacos_distill/best.pt t3=passt_cross:/scratch/jg5837/.../t3_recipe2/best.pt
import argparse
import itertools
import os

import torch

from data.clotho import Clotho
from models import MODELS, load_model
from utils.evaluate import DEVICE, evaluate, record, retrieval_metrics, training_run

SCORE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'analysis', 'scores')
ENSEMBLE_CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'ensemble_results.csv')
TEMPERATURES = [None, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]  # None = no inverted softmax


def scores_for(name, model_name, checkpoint, split, clips, batch_size):
    """(n_captions, n_clips) scores, cached as analysis/scores/<name>_<split>.pt."""
    path = os.path.join(SCORE_DIR, f'{name}_{split}.pt')
    if os.path.exists(path):
        cached = torch.load(path)
        assert cached['checkpoint'] == os.path.abspath(checkpoint), f'{path} was made from another checkpoint'
        return cached['scores']
    model = load_model(model_name, checkpoint).to(DEVICE)
    _, s = evaluate(model, clips, batch_size, return_scores=True)
    s = s.float().cpu()
    os.makedirs(SCORE_DIR, exist_ok=True)
    torch.save({'checkpoint': os.path.abspath(checkpoint), 'model': model_name, 'scores': s}, path)
    del model
    torch.cuda.empty_cache()
    return s


def standardise(s):
    """Per caption (row): zero mean, unit spread over clips."""
    return (s - s.mean(1, keepdim=True)) / s.std(1, keepdim=True).clamp_min(1e-6)


def inverted_softmax(s, t):
    """Each clip's column normalised over captions: s/t - logsumexp_captions(s/t). Ranks per caption change only
    through the per-clip term, so clips that score high for every caption move down."""
    return s / t - torch.logsumexp(s / t, dim=0, keepdim=True)


def m_ap(s, target):
    return 100 * retrieval_metrics(s, target)['mAP@10']


def members(names):
    """Training-run names of cached score files (e.g. t5_tacos_distill), for results tables."""
    runs = []
    for n in names:
        checkpoint = torch.load(os.path.join(SCORE_DIR, f'{n}_val.pt'))['checkpoint']
        runs.append(training_run(checkpoint)['run'] or n)
    return ' + '.join(runs)


def record_ensemble(system, names, selection, val_map, test_scores, target, temperature=None, rerank_weight=None):
    """Appends one ensemble/reranking test result to ensemble_results.csv (read by utils/summarize.py)."""
    record({'system': system, 'members': members(names), 'selection': selection,
            'inverted_softmax': '' if temperature is None else temperature,
            'rerank_weight': '' if rerank_weight is None else rerank_weight, 'val_mAP@10': val_map / 100,
            'split': 'test', **retrieval_metrics(test_scores, target)}, path=ENSEMBLE_CSV)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('models', nargs='+', help='name=registered_model:checkpoint, e.g. t5=fpasst_cross:path/best.pt')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--record', action='store_true',
                        help='append to ensemble_results.csv: all given models averaged (with and without inverted '
                             'softmax, its temperature chosen on val) and the best subset on val')
    args = parser.parse_args()

    specs = []
    for m in args.models:
        name, rest = m.split('=', 1)
        model_name, checkpoint = rest.split(':', 1)
        assert model_name in MODELS, f'unknown model {model_name}'
        specs.append((name, model_name, checkpoint))

    data = {}
    for split in ('val', 'test'):
        clips = Clotho(split)
        target = torch.arange(len(clips)).repeat_interleave(5)
        data[split] = (target, {n: standardise(scores_for(n, m, c, split, clips, args.batch_size)) for n, m, c in specs})

    names = [n for n, _, _ in specs]
    target, val = data['val']
    rows = []
    for k in range(1, len(names) + 1):
        for subset in itertools.combinations(names, k):
            s = sum(val[n] for n in subset) / len(subset)
            for t in TEMPERATURES:
                rows.append((m_ap(s if t is None else inverted_softmax(s, t), target), subset, t))
    rows.sort(key=lambda r: -r[0])

    print('Validation mAP@10 (chosen on this split; test is printed only for the best setup):')
    singles = {r[1][0]: r[0] for r in rows if len(r[1]) == 1 and r[2] is None}
    for n in names:
        print(f'  single {n:<12} {singles[n]:.2f}')
    print('  top setups:')
    for v, subset, t in rows[:10]:
        print(f'    {v:.2f}  {" + ".join(subset):<40} inverted softmax: {"off" if t is None else f"t={t}"}')

    best_v, best_subset, best_t = rows[0]
    target, test = data['test']
    s = sum(test[n] for n in best_subset) / len(best_subset)
    if best_t is not None:
        s = inverted_softmax(s, best_t)
    print(f'\nChosen on val: {" + ".join(best_subset)}, inverted softmax {"off" if best_t is None else f"t={best_t}"} '
          f'(val {best_v:.2f})')
    print(f'TEST mAP@10: {m_ap(s, target):.2f}')

    if args.record:
        val_target = data['val'][0]
        all_val = sum(val[n] for n in names) / len(names)
        all_test = sum(test[n] for n in names) / len(names)
        record_ensemble('ensemble (average)', names, 'all given models', m_ap(all_val, val_target), all_test, target)
        t_val, t = max((m_ap(inverted_softmax(all_val, t), val_target), t) for t in TEMPERATURES if t is not None)
        record_ensemble('ensemble + inverted softmax', names, f'all given models, t chosen on val', t_val,
                        inverted_softmax(all_test, t), target, temperature=t)
        record_ensemble('ensemble' + ('' if best_t is None else ' + inverted softmax'), best_subset,
                        f'best subset of {len(names)} on val', best_v, s, target, temperature=best_t)
        print(f'recorded 3 rows in {os.path.relpath(ENSEMBLE_CSV)}')
