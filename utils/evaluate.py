# Evaluate a model on Clotho v2 (test split by default). With --record, the run is appended to results.csv.
#
#   python -m utils.evaluate --model primus --checkpoint weights.pt
#   python -m utils.evaluate --salsa-checkpoint checkpoints/passt_roberta.ckpt
#
# With --checkpoint, the rank of each caption's correct clip is also written to <split>_ranks.txt next to the
# checkpoint (one line per caption, caption k belongs to clip k // 5), for utils.bootstrap. Commit it with the run.
import argparse
import csv
import datetime
import json
import os
import subprocess
import sys
import time

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.clotho import Clotho
from models import MODELS, load_model, load_salsa

RESULTS_CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results.csv')
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
SHOW_PROGRESS = sys.stderr.isatty()  # progress bars only in an interactive shell, not in job logs


def autocast(enabled=True):
    return torch.autocast('cuda', dtype=torch.float16, enabled=enabled and DEVICE == 'cuda')


@torch.no_grad()
def encode_clips(model, clips, batch_size, fp16=True):
    model.eval()
    out = []
    # No worker processes: reading from the HDF cache is fast, and on Python 3.14 workers made encoding ~35x slower.
    for b in tqdm(DataLoader(clips, batch_size), desc='audio', disable=not SHOW_PROGRESS):
        with autocast(fp16):
            out.append(model.encode_audio(b['audio'].to(DEVICE), b['audio_length'].to(DEVICE)).float())
    return torch.cat(out)


@torch.no_grad()
def encode_captions(model, captions, batch_size, fp16=True):
    model.eval()
    out = []
    for i in tqdm(range(0, len(captions), batch_size), desc='text', disable=not SHOW_PROGRESS):
        with autocast(fp16):
            out.append(model.encode_text(captions[i:i + batch_size]).float())
    return torch.cat(out)


def retrieval_metrics(scores, target):
    """scores: (n_captions, n_clips), target: (n_captions,) index of the correct clip.
    Each caption has one correct clip, so mAP@10 is the reciprocal rank if it is in the top 10, else 0."""
    hits = scores.topk(10, dim=1).indices == target[:, None]
    rank = hits.float().argmax(dim=1) + 1
    return {
        'mAP@10': torch.where(hits.any(dim=1), 1 / rank, 0.).mean().item(),
        'R@1': hits[:, :1].any(dim=1).float().mean().item(),
        'R@5': hits[:, :5].any(dim=1).float().mean().item(),
        'R@10': hits.any(dim=1).float().mean().item(),
    }


@torch.no_grad()
def evaluate(model, clips, batch_size=32, return_scores=False):
    """Scores every caption against every clip. Also times encoding and scoring separately, since
    cross-attention models cannot precompute a single vector per clip. With return_scores, also returns the
    (n_captions, n_clips) score matrix (caption k belongs to clip k // 5)."""
    start = time.time()
    audio = encode_clips(model, clips, batch_size)
    text = encode_captions(model, [c for cs in clips.captions for c in cs], batch_size)
    encoded = time.time()
    with autocast():
        scores = torch.cat([model.score(audio, text[i:i + batch_size]).float().cpu()
                            for i in range(0, len(text), batch_size)], dim=1).T  # (n_captions, n_clips)
    target = torch.arange(len(clips)).repeat_interleave(5)  # caption k belongs to clip k // 5
    metrics = retrieval_metrics(scores, target)
    metrics['encode_seconds'] = round(encoded - start, 1)
    metrics['score_seconds'] = round(time.time() - encoded, 1)
    return (metrics, scores) if return_scores else metrics


def git_state():
    """The current commit and whether tracked files have uncommitted changes, so numbers trace back to code."""
    git = lambda *a: subprocess.run(['git', *a], capture_output=True, text=True,
                                    cwd=os.path.dirname(RESULTS_CSV)).stdout.strip()
    return {'commit': git('rev-parse', '--short', 'HEAD'),
            'uncommitted_changes': bool(git('status', '--porcelain', '--untracked-files=no'))}


def training_run(checkpoint):
    """Run name and recipe from the run.json that utils.train writes next to its checkpoints (blank otherwise)."""
    path = os.path.join(os.path.dirname(checkpoint), 'run.json')
    if not os.path.exists(path):
        return {'run': '', 'recipe': ''}
    with open(path) as f:
        run = json.load(f)
    return {'run': run['run'], 'recipe': run['recipe']}


def record(row, path=RESULTS_CSV):
    """Appends one evaluation to results.csv (or another CSV of the same kind)."""
    row = {'date': datetime.datetime.now().isoformat(timespec='seconds'), **git_state(), **row}
    new = not os.path.exists(path)
    with open(path, 'a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if new:
            writer.writeheader()
        writer.writerow(row)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    weights = parser.add_mutually_exclusive_group(required=True)
    weights.add_argument('--checkpoint', help='state dict for --model')
    weights.add_argument('--salsa-checkpoint', help="salsa's released passt_roberta.ckpt")
    parser.add_argument('--model', choices=list(MODELS), help='required with --checkpoint')
    parser.add_argument('--split', default='test', choices=['val', 'test'])
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--record', action='store_true', help='append this run to results.csv')
    args = parser.parse_args()

    if args.checkpoint and not args.model:
        parser.error('--checkpoint needs --model')
    model = load_salsa(args.salsa_checkpoint) if args.salsa_checkpoint else load_model(args.model, args.checkpoint)
    metrics, scores = evaluate(model.to(DEVICE), Clotho(args.split), args.batch_size, return_scores=True)
    print(json.dumps(metrics))
    if args.checkpoint:
        correct = scores.gather(1, torch.arange(len(scores))[:, None] // 5)
        ranks = (scores > correct).sum(dim=1) + 1
        with open(os.path.join(os.path.dirname(args.checkpoint), f'{args.split}_ranks.txt'), 'w') as f:
            f.writelines(f'{r}\n' for r in ranks.tolist())
    if args.record:
        checkpoint = args.checkpoint or args.salsa_checkpoint
        record({'model': args.model or 'salsa_released', **training_run(checkpoint), 'checkpoint': checkpoint,
                'split': args.split, **metrics})
