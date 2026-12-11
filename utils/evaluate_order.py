# Order test: for each pair (two clips with the same two events in opposite orders, two captions that differ only in
# order; data/order.py), the three scores of CompA (Ghosh et al., ICLR 2024; their evaluation/benchmark_eval.py):
# audio->text (each clip scores its own caption higher), text->audio (each caption scores its own clip higher) and
# group (both). These are 25%, 25% and 16.7% for random independent scores, but near 0 for a model that ignores
# order: it prefers the same caption for both clips (and the same clip for both captions), so one of the two
# comparisons always fails (as in Winoground and CompA, where models score below 25%). 'comparisons' is the share
# of the four single comparisons that are right: 50% for an order-blind model. Runs in fp32, because the scores
# within a pair are nearly equal; 'ties' is the share of pairs with any exactly tied comparison (tied counts as
# wrong). With --record, appends a row to order_results.csv.
#
#   python -m utils.evaluate_order --model primus --checkpoint checkpoints/t1_recipe1/best.pt --record
import argparse
import json
import os

import torch

from data.order import TacosOrderTest
from models import MODELS, load_model, load_salsa
from utils.evaluate import DEVICE, encode_captions, encode_clips, record, training_run

ORDER_CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'order_results.csv')


@torch.no_grad()
def order_scores(model, data, batch_size=32):
    audio = encode_clips(model, data, batch_size, fp16=False)
    text = encode_captions(model, data.captions, batch_size, fp16=False)
    # s[p, a, t]: pair p's clip a (0 = in order) against its caption t
    s = torch.stack([model.score(audio[i:i + 2], text[i:i + 2]).float().cpu() for i in range(0, len(data), 2)])
    ties = (s[:, 0, 0] == s[:, 0, 1]) | (s[:, 1, 1] == s[:, 1, 0]) | (s[:, 0, 0] == s[:, 1, 0]) | (s[:, 1, 1] == s[:, 0, 1])
    right = torch.stack([s[:, 0, 0] > s[:, 0, 1], s[:, 1, 1] > s[:, 1, 0], s[:, 0, 0] > s[:, 1, 0], s[:, 1, 1] > s[:, 0, 1]])
    a2t, t2a = right[0] & right[1], right[2] & right[3]
    group = a2t & t2a
    forward = torch.tensor(data.forward)
    return {'comparisons': right.float().mean().item(), 'audio_to_text': a2t.float().mean().item(), 'text_to_audio': t2a.float().mean().item(),
            'group': group.float().mean().item(), 'group_forward_templates': group[forward].float().mean().item(),
            'group_reversed_templates': group[~forward].float().mean().item(), 'ties': ties.float().mean().item(),
            'pairs': len(s)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    weights = parser.add_mutually_exclusive_group(required=True)
    weights.add_argument('--checkpoint', help='state dict for --model')
    weights.add_argument('--salsa-checkpoint', help="salsa's released passt_roberta.ckpt")
    parser.add_argument('--model', choices=list(MODELS), help='required with --checkpoint')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--record', action='store_true', help='append this run to order_results.csv')
    args = parser.parse_args()

    if args.checkpoint and not args.model:
        parser.error('--checkpoint needs --model')
    model = load_salsa(args.salsa_checkpoint) if args.salsa_checkpoint else load_model(args.model, args.checkpoint)
    metrics = order_scores(model.to(DEVICE), TacosOrderTest(), args.batch_size)
    print(json.dumps(metrics))
    if args.record:
        checkpoint = args.checkpoint or args.salsa_checkpoint
        record({'model': args.model or 'salsa_released', **training_run(checkpoint), 'checkpoint': checkpoint,
                'test': 'tacos_order', **metrics}, ORDER_CSV)
