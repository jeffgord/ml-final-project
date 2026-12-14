# Reranks each caption's top-K clips with an audio LLM (Qwen2-Audio-7B-Instruct, zero-shot): for every (caption,
# candidate clip) it asks "does the audio match this description? yes or no" and uses log P(yes) - log P(no).
# The final score inside the top K is  z(base) + w * z(LLM)  (both standardised over that caption's K candidates);
# clips outside the top K keep their order below. w = 0 is the base ranking, a large w is the LLM alone.
#
# Base scores come from utils/ensemble.py's cache (analysis/scores/<name>_<split>.pt): one name, or several
# averaged after per-caption standardisation, as in the ensemble. Run utils.ensemble with those models first.
#
# Validation first: every w is printed, the best is reported. Test is run separately, with that w only:
#   python -m utils.rerank_llm --base t5tacos t3r2 --split val
#   python -m utils.rerank_llm --base t5tacos t3r2 --split test --weight 0.5 --record --val-map 37.34
#
# LLM scores are cached in analysis/llm/ and saved as they are computed, so an interrupted job resumes.
import argparse
import os

import numpy as np
import torch
from scipy.signal import resample_poly

from data.clotho import Clotho
from utils.ensemble import SCORE_DIR, inverted_softmax, m_ap, record_ensemble, standardise

LLM = 'Qwen/Qwen2-Audio-7B-Instruct'
LLM_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'analysis', 'llm')
WEIGHTS = [0, 0.1, 0.25, 0.5, 1, 2, 4, 1000]  # 1000 = LLM alone (base only breaks exact ties)
PROMPT = 'Does the audio match this description: "{}"? Answer yes or no.'
SAVE_EVERY = 50  # batches


def base_scores(names, split, temperature=None):
    s = [standardise(torch.load(os.path.join(SCORE_DIR, f'{n}_{split}.pt'))['scores']) for n in names]
    s = sum(s) / len(s)
    return s if temperature is None else inverted_softmax(s, temperature)


def load_llm():
    from transformers import AutoProcessor, Qwen2AudioForConditionalGeneration
    processor = AutoProcessor.from_pretrained(LLM)
    processor.tokenizer.padding_side = 'left'  # so the last position is every prompt's answer position
    model = Qwen2AudioForConditionalGeneration.from_pretrained(LLM, torch_dtype=torch.float16).to('cuda')  # no device_map: accelerate isn't installed
    model.eval()
    first = lambda words: sorted({processor.tokenizer.encode(w, add_special_tokens=False)[0] for w in words})
    return processor, model, first(['Yes', 'yes']), first(['No', 'no'])


def audio_16k(clips, i):
    x, fraction = clips.audio(i)
    x = x[:round(fraction * len(x))].numpy()  # real audio only, no padding
    return resample_poly(x, 1, 2).astype(np.float32)  # Clotho cache is 32 kHz, Qwen2-Audio expects 16 kHz


@torch.no_grad()
def llm_margins(processor, model, yes, no, audio, captions):
    """log P(yes) - log P(no) for one clip and a list of captions."""
    convs = [[{'role': 'user', 'content': [{'type': 'audio', 'audio_url': 'clip'},
                                            {'type': 'text', 'text': PROMPT.format(c)}]}] for c in captions]
    texts = [processor.apply_chat_template(c, add_generation_prompt=True, tokenize=False) for c in convs]
    audios = [audio] * len(captions)
    try:
        inputs = processor(text=texts, audio=audios, sampling_rate=16000, return_tensors='pt', padding=True)
    except TypeError:  # older transformers name the argument audios
        inputs = processor(text=texts, audios=audios, sampling_rate=16000, return_tensors='pt', padding=True)
    inputs = inputs.to('cuda')
    if 'input_features' in inputs:
        inputs['input_features'] = inputs['input_features'].half()
    logp = model(**inputs).logits[:, -1].float().log_softmax(-1)
    return (torch.logsumexp(logp[:, yes], -1) - torch.logsumexp(logp[:, no], -1)).cpu()


def reuse(margins, top, path):
    """Fills margins for (caption, clip) pairs already scored in another cache file (the LLM score of a pair
    doesn't depend on the base ranking), so only new candidates go to the LLM."""
    old = torch.load(path)
    known = {(c, j): v for c, (row, vals) in enumerate(zip(old['top'].tolist(), old['margins'].tolist()))
             for j, v in zip(row, vals) if v == v}
    for c, row in enumerate(top.tolist()):
        for j, clip in enumerate(row):
            if (c, clip) in known:
                margins[c, j] = known[c, clip]


def compute_llm(split, names, k, batch_size, temperature=None):
    """(n_captions, K) margins for each caption's top-K clips under the base scores, cached and resumable."""
    clips = Clotho(split)
    base = base_scores(names, split, temperature)
    top = base.topk(k, dim=1).indices
    tag = '' if temperature is None else f'_is{temperature}'
    path = os.path.join(LLM_DIR, f'{"+".join(names)}{tag}_{split}_k{k}.pt')
    if os.path.exists(path):
        cache = torch.load(path)
        assert torch.equal(cache['top'], top), f'{path} was made from other base scores'
        margins = cache['margins']
    else:
        margins = torch.full(top.shape, float('nan'))
        plain = os.path.join(LLM_DIR, f'{"+".join(names)}_{split}_k{k}.pt')
        if tag and os.path.exists(plain):
            reuse(margins, top, plain)
    todo = torch.isnan(margins).nonzero().tolist()
    print(f'{split}: {len(todo)} of {margins.numel()} (caption, clip) pairs left for the LLM', flush=True)
    if todo:
        processor, model, yes, no = load_llm()
        captions = [c for cs in clips.captions for c in cs]
        by_clip = {}
        for c, j in todo:
            by_clip.setdefault(top[c, j].item(), []).append((c, j))
        os.makedirs(LLM_DIR, exist_ok=True)
        n_batches = 0
        for done, (clip, pairs) in enumerate(sorted(by_clip.items())):
            audio = audio_16k(clips, clip)
            for b in range(0, len(pairs), batch_size):
                chunk = pairs[b:b + batch_size]
                m = llm_margins(processor, model, yes, no, audio, [captions[c] for c, _ in chunk])
                for (c, j), v in zip(chunk, m):
                    margins[c, j] = v
                n_batches += 1
                if n_batches % SAVE_EVERY == 0:
                    torch.save({'top': top, 'margins': margins}, path)
            if done % 100 == 0:
                print(f'  clip {done}/{len(by_clip)}', flush=True)
        torch.save({'top': top, 'margins': margins}, path)
    return base, top, margins


def rerank(base, top, margins, w):
    """Scores where each caption's top K are reordered by z(base) + w * z(LLM) and stay above every other clip."""
    zs = lambda x: (x - x.mean(1, keepdim=True)) / x.std(1, keepdim=True).clamp_min(1e-6)
    inside = zs(base.gather(1, top)) + w * zs(margins)
    out = base.clone()
    offset = base.max() - base.min() + inside.max() - inside.min() + 1
    out.scatter_(1, top, inside + offset)  # rows: the top K now sit above everything else, in the new order
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--base', nargs='+', required=True, help='names cached by utils.ensemble, e.g. t5tacos t3r2')
    parser.add_argument('--split', default='val', choices=['val', 'test'])
    parser.add_argument('--weight', type=float, help='required for test: the w chosen on val')
    parser.add_argument('--k', type=int, default=10, help='candidates reranked per caption')
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--inverted-softmax', type=float, metavar='T',
                        help='apply inverted softmax (temperature T, e.g. 0.5) to the base before reranking')
    parser.add_argument('--val-map', type=float, help='with --record: the val mAP@10 that chose --weight, for the table')
    parser.add_argument('--record', action='store_true', help='test only: append to ensemble_results.csv')
    args = parser.parse_args()
    assert args.split == 'val' or args.weight is not None, 'choose --weight on val first'

    base, top, margins = compute_llm(args.split, args.base, args.k, args.batch_size, args.inverted_softmax)
    target = torch.arange(base.shape[1]).repeat_interleave(5)
    print(f'\nbase {" + ".join(args.base)}{"" if args.inverted_softmax is None else f" + inverted softmax t={args.inverted_softmax}"} ({args.split}): mAP@10 {m_ap(base, target):.2f}')
    if args.split == 'val':
        results = [(m_ap(rerank(base, top, margins, w), target), w) for w in WEIGHTS]
        for v, w in results:
            print(f'  w={w:<6} mAP@10 {v:.2f}' + ('  (LLM alone)' if w == 1000 else ''))
        best_v, best_w = max(results)
        print(f'\nChosen on val: w={best_w} (val {best_v:.2f}). Test: --split test --weight {best_w} (same --inverted-softmax)')
    else:
        final = rerank(base, top, margins, args.weight)
        print(f'TEST mAP@10 with w={args.weight}: {m_ap(final, target):.2f}')
        if args.record:
            system = ('ensemble' if len(args.base) > 1 else 'single') + \
                ('' if args.inverted_softmax is None else ' + inverted softmax') + ' + Qwen2-Audio rerank'
            record_ensemble(system, args.base, f'all given models; rerank top {args.k}, weight chosen on val',
                            args.val_map if args.val_map is not None else float('nan'), final, target,
                            temperature=args.inverted_softmax, rerank_weight=args.weight)
            print('recorded in ensemble_results.csv')
