# Paired bootstrap confidence intervals for test mAP@10 differences, from the <split>_ranks.txt files that
# utils.evaluate writes next to each checkpoint. Resamples clips (each with its 5 captions), the same clips for
# every run, so differences are paired. Runs joined by + are averaged (several seeds of one model).
#
#   python -m utils.bootstrap t5_distill t1_distill                     # A - B
#   python -m utils.bootstrap t5_distill t5_recipe1+t5_seed2 \
#                             t1_distill t1_recipe1+t1_seed2            # (A - B) - (C - D)
import argparse
import os

import numpy as np

CHECKPOINTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'checkpoints')


def per_clip_ap(group, split):
    """Mean over the group's runs of each caption's AP@10 (reciprocal rank if in the top 10), averaged per clip."""
    aps = []
    for run in group.split('+'):
        ranks = np.loadtxt(os.path.join(CHECKPOINTS, run, f'{split}_ranks.txt'))
        aps.append(np.where(ranks <= 10, 1 / ranks, 0))
    return np.mean(aps, axis=0).reshape(-1, 5).mean(axis=1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('groups', nargs='+', help='A B for A - B, or A B C D for (A - B) - (C - D)')
    parser.add_argument('--split', default='test', choices=['val', 'test'])
    parser.add_argument('--samples', type=int, default=10000)
    args = parser.parse_args()
    if len(args.groups) not in (2, 4):
        parser.error('give 2 or 4 groups')

    a, b, *cd = [per_clip_ap(g, args.split) for g in args.groups]
    diff = a - b - (cd[0] - cd[1] if cd else 0)  # per clip
    idx = np.random.default_rng(0).integers(len(diff), size=(args.samples, len(diff)))
    boot = diff[idx].mean(axis=1) * 100
    low, high = np.percentile(boot, [2.5, 97.5])
    for g, ap in zip(args.groups, [a, b, *cd]):
        print(f'{g}: mAP@10 {ap.mean() * 100:.2f}')
    print(f'difference: {diff.mean() * 100:+.2f} mAP@10, 95% CI [{low:+.2f}, {high:+.2f}], '
          f'share of resamples <= 0: {(boot <= 0).mean():.3f}')
