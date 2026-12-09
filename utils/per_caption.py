# Saves one row per caption (rank of the correct clip, AP@10) for a model on a Clotho split, for error analysis
# (utils/compare_captions.py) and paired bootstrap confidence intervals. Validation by default: decisions made
# from this analysis must not look at the test split.
#
#   python -m utils.per_caption --model calvet_fpasst --checkpoint checkpoints/t5_recipe1/best.pt
#   -> analysis/t5_recipe1_val.csv
import argparse
import os

import pandas as pd
import torch

from data.clotho import CLIP_SECONDS, Clotho
from models import MODELS, load_model
from utils.evaluate import DEVICE, evaluate, retrieval_metrics

ANALYSIS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'analysis')


def per_caption(scores, clips):
    """scores: (n_captions, n_clips), caption k belongs to clip k // 5. Returns a DataFrame, one row per caption."""
    target = torch.arange(len(clips)).repeat_interleave(5)
    correct = scores[torch.arange(len(target)), target]
    rank = (scores > correct[:, None]).sum(1) + 1  # 1 = correct clip ranked first
    seconds = [clips.audio(i)[1] * CLIP_SECONDS for i in range(len(clips))]
    return pd.DataFrame({
        'caption_idx': range(len(target)),
        'clip_idx': target.numpy(),
        'file': [clips.files[i] for i in target],
        'clip_seconds': [round(seconds[i], 2) for i in target],
        'caption': [c for cs in clips.captions for c in cs],
        'rank': rank.numpy(),
        'ap10': torch.where(rank <= 10, 1 / rank.float(), 0.).numpy(),
    })


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True, choices=list(MODELS))
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--split', default='val', choices=['val', 'test'])
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--name', help='output name (default: the checkpoint folder, e.g. t5_recipe1)')
    args = parser.parse_args()

    clips = Clotho(args.split)
    model = load_model(args.model, args.checkpoint).to(DEVICE)
    metrics, scores = evaluate(model, clips, args.batch_size, return_scores=True)
    df = per_caption(scores, clips)
    # Same numbers as utils.evaluate, as a check that the per-caption rows are right.
    official = retrieval_metrics(scores, torch.tensor(df['clip_idx'].values))['mAP@10']
    print(f'per-caption mAP@10 {100 * df["ap10"].mean():.3f} vs evaluator {100 * official:.3f} (differs only through tied scores)')
    name = args.name or os.path.basename(os.path.dirname(os.path.abspath(args.checkpoint)))
    os.makedirs(ANALYSIS_DIR, exist_ok=True)
    out = os.path.join(ANALYSIS_DIR, f'{name}_{args.split}.csv')
    df.to_csv(out, index=False)
    print(f'{args.model} {args.split}: mAP@10 {100 * df["ap10"].mean():.2f}, {len(df)} captions -> {out}')
