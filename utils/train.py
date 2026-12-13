# Train a model on Clotho v2 with recipe 1 (see docs/implementation-plan.md): salsa's Clotho-only stage 1.
# Adapted from references/salsa (983b450): experiments/ex_dcase24.py (training_step, update_lr,
# default_config and the README's stage-1 command), data/data_loader.py (get_train_data_loader); --distill from
# training_step's distill_weight branch and cmd_generate_embeddings.
#
#   python -m utils.train --model primus --name t1_recipe1
#
# Saves checkpoints/<name>/best.pt (best validation mAP@10) and checkpoints/<name>/last.pt, as state dicts
# for utils.evaluate --model NAME --checkpoint PATH. Next to them (small, committed to git): run.json (model,
# recipe, seed, commit, settings; utils.evaluate --record copies run and recipe into results.csv) and
# history.csv (one row per epoch: losses, validation metrics, learning rate, time), written as training goes.
import argparse
import csv
import datetime
import json
import math
import os
import time

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data.clotho import Clotho, ClothoCaptions
from data.order import OrderPairs
from data.tacos import Tacos, TacosCaptions
from models import MODELS, load_salsa
from utils.evaluate import DEVICE, encode_captions, encode_clips, evaluate, git_state

CHECKPOINT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'checkpoints')
RECIPE = 1             # training recipe, see docs/implementation-plan.md
BATCH_SIZE = 64
EPOCHS = 20
LR, MIN_LR = 2e-5, 1e-7
WARMUP_EPOCHS = 1      # linear warm-up from 0
RAMPDOWN_STOP = 15     # cosine decay from epoch 1 to 15, then MIN_LR (salsa README: rampdown_stop=15)
TAU = 0.05             # fixed temperature
SALSA_CHECKPOINT = os.path.join(CHECKPOINT_DIR, 'passt_roberta.ckpt')  # --distill's teacher
DISTILL_TARGETS = os.path.join(CHECKPOINT_DIR, 'distill_salsa_clotho_train.pt')  # its cached embeddings
DISTILL_TARGETS_TACOS = os.path.join(CHECKPOINT_DIR, 'distill_salsa_tacos_train.pt')  # same, TACOS train


def learning_rate(epoch):
    """epoch is fractional (updated every step, as in salsa)."""
    if epoch < WARMUP_EPOCHS:
        return LR * epoch / WARMUP_EPOCHS
    if epoch < RAMPDOWN_STOP:
        return MIN_LR + (LR - MIN_LR) * 0.5 * (1 + math.cos(math.pi * (epoch - WARMUP_EPOCHS) / (RAMPDOWN_STOP - WARMUP_EPOCHS)))
    return MIN_LR


def contrastive_loss(scores, clip):
    """salsa's symmetric loss. scores: (n_audio, n_text) for the batch's pairs. Every caption of the same clip
    counts as a positive (a batch can hold the same clip twice)."""
    positive = clip[:, None] == clip[None, :]
    scores = scores / TAU
    return -0.5 * (scores.log_softmax(0)[positive].mean() + scores.log_softmax(1)[positive].mean())


@torch.no_grad()
def encode_tacos(teacher, tacos, batch_size=32):
    """The teacher's embeddings of every TACOS train clip (in clip order) and weak caption (flattened in the
    same order as data.tacos.TacosCaptions' items)."""
    teacher.eval()
    audio, text = [], []
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
        for i in range(0, len(tacos), batch_size):
            xs = [tacos.audio(j) for j in range(i, min(i + batch_size, len(tacos)))]
            a = torch.stack([x[0] for x in xs]).to(DEVICE)
            n = torch.tensor([x[1] for x in xs], device=DEVICE)
            audio.append(teacher.encode_audio(a, n).float().cpu())
        captions = [c for cs in tacos.captions for c in cs]
        for i in range(0, len(captions), batch_size):
            text.append(teacher.encode_text(captions[i:i + batch_size]).float().cpu())
    return torch.cat(audio), torch.cat(text)


def teacher_embeddings(train_clips, tacos=None):
    """--distill's targets: salsa's released model's normalized embeddings of every Clotho train clip (in clip
    order) and caption (caption i of clip i // 5), as salsa's cmd_generate_embeddings. Computed once, then cached."""
    if not os.path.exists(DISTILL_TARGETS):
        print('Encoding Clotho train with salsa\'s checkpoint for distillation...', flush=True)
        teacher = load_salsa(SALSA_CHECKPOINT).to(DEVICE)
        audio = encode_clips(teacher, train_clips, 32)
        text = encode_captions(teacher, [c for cs in train_clips.captions for c in cs], 32)
        tmp = f'{DISTILL_TARGETS}.{os.getpid()}'  # jobs starting together each write their own, then swap it in
        torch.save({'audio': F.normalize(audio, dim=-1).cpu(), 'text': F.normalize(text, dim=-1).cpu()}, tmp)
        os.replace(tmp, DISTILL_TARGETS)
        del teacher
        torch.cuda.empty_cache()
    targets = torch.load(DISTILL_TARGETS)
    if tacos is not None:  # TACOS after Clotho: clip ids and caption_idx continue after Clotho's
        if not os.path.exists(DISTILL_TARGETS_TACOS):
            print('Encoding TACOS train with salsa\'s checkpoint for distillation...', flush=True)
            teacher = load_salsa(SALSA_CHECKPOINT).to(DEVICE)
            audio, text = encode_tacos(teacher, tacos)
            tmp = f'{DISTILL_TARGETS_TACOS}.{os.getpid()}'
            torch.save({'audio': F.normalize(audio, dim=-1), 'text': F.normalize(text, dim=-1)}, tmp)
            os.replace(tmp, DISTILL_TARGETS_TACOS)
            del teacher
            torch.cuda.empty_cache()
        extra = torch.load(DISTILL_TARGETS_TACOS)
        assert len(extra['audio']) == len(tacos), f'{DISTILL_TARGETS_TACOS} is stale; delete it and rerun'
        assert len(extra['text']) == sum(len(c) for c in tacos.captions), f'{DISTILL_TARGETS_TACOS} is stale'
        targets = {k: torch.cat([targets[k], extra[k]]) for k in ('audio', 'text')}
    return targets


def distill_loss(scores, teacher_audio, teacher_text):
    """salsa's distillation term: cross-entropy from the student's batch scores (n_audio, n_text) to the softmax
    of the teacher's cosine similarities over the same pairs, both divided by TAU, in both directions."""
    target = teacher_audio @ teacher_text.T / TAU
    scores = scores / TAU
    return 0.5 * (F.cross_entropy(scores, target.softmax(1)) + F.cross_entropy(scores.T, target.T.softmax(1)))


def val_loss(scores):
    """The training loss on validation, from evaluate's (n_captions, n_clips) scores: captions in shuffled
    batches of BATCH_SIZE with their clips, as in training (salsa logs the same, with batches of 32). The
    shuffle is fixed so epochs are comparable. Runs in eval mode (no patch dropping or dropout), so it is
    usually below the training loss: compare trends."""
    order = torch.randperm(len(scores), generator=torch.Generator().manual_seed(0))
    losses = []
    for i in range(0, len(order) - BATCH_SIZE + 1, BATCH_SIZE):
        captions = order[i:i + BATCH_SIZE]
        clips = captions // 5
        losses.append(contrastive_loss(scores[captions][:, clips].T, clips).item())
    return sum(losses) / len(losses)


def minutes(seconds):
    return f'{int(seconds // 60)}m{int(seconds % 60):02d}s'


def train(model, train_clips, val_clips, out_dir, epochs=EPOCHS, extra_captions=None, distill=None, online=None,
          head_lr_mult=1.0):
    """distill: teacher_embeddings(train_clips) to add distill_loss to the contrastive loss with weight 1
    (Primus & Widmer's L_sup + L_dist), or None. head_lr_mult scales the learning rate of every parameter outside
    the pretrained audio and text encoders (projections, cross-attention heads, time encodings)."""
    os.makedirs(out_dir, exist_ok=True)
    history = os.path.join(out_dir, 'history.csv')
    model.to(DEVICE)
    pretrained = [p for n, p in model.named_parameters() if n.startswith(('audio_encoder.', 'text_encoder.'))]
    new = [p for n, p in model.named_parameters() if not n.startswith(('audio_encoder.', 'text_encoder.'))]
    optimizer = torch.optim.AdamW([{'params': pretrained, 'mult': 1.0}, {'params': new, 'mult': head_lr_mult}],
                                  lr=LR, weight_decay=0.0)
    # No worker processes: on HPC's Python 3.14 they made data loading far slower (see AGENTS.md).
    captions = ClothoCaptions(train_clips)
    if extra_captions is not None:  # recipe 2's data: more (audio, caption) pairs, clip ids past Clotho's
        captions = torch.utils.data.ConcatDataset([captions, extra_captions])
    loader = DataLoader(captions, BATCH_SIZE, shuffle=True, drop_last=True)
    best, best_epoch, run_start = -1.0, 0, time.time()
    print(f'{len(loader.dataset)} captions, {len(loader)} steps per epoch, {epochs} epochs, '
          f'checkpoints in {os.path.normpath(out_dir)}', flush=True)
    for epoch in range(1, epochs + 1):
        if online is not None:
            loader = online.loader(captions, epoch, BATCH_SIZE)
        model.train()
        start, losses = time.time(), []
        for step, b in enumerate(loader):
            for group in optimizer.param_groups:
                group['lr'] = group['mult'] * learning_rate(epoch - 1 + step / len(loader))
            with torch.autocast(DEVICE, dtype=torch.bfloat16, enabled=DEVICE == 'cuda'):
                audio = model.encode_audio(b['audio'].to(DEVICE), b['audio_length'].to(DEVICE))
                text = model.encode_text(b['caption'])
                scores = model.score(audio, text).float()
                loss = contrastive_loss(scores, b['clip'].to(DEVICE))
                if distill is not None:
                    loss = loss + distill_loss(scores, distill['audio'][b['clip']].to(DEVICE),
                                               distill['text'][b['caption_idx']].to(DEVICE))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
            if (step + 1) % 50 == 0:
                print(f'  epoch {epoch:2d}  step {step + 1:3d}/{len(loader)}  loss {sum(losses[-50:]) / 50:.3f}  '
                      f'lr {optimizer.param_groups[0]["lr"]:.1e}  {minutes(time.time() - start)}', flush=True)
        train_seconds = time.time() - start

        m, scores = evaluate(model, val_clips, return_scores=True)
        torch.save(model.state_dict(), os.path.join(out_dir, 'last.pt'))
        new_best = m['mAP@10'] > best
        if new_best:
            best, best_epoch = m['mAP@10'], epoch
            torch.save(model.state_dict(), os.path.join(out_dir, 'best.pt'))
        row = {'epoch': epoch, 'train_loss': sum(losses) / len(losses), 'val_loss': val_loss(scores),
               **{k: m[k] for k in ['mAP@10', 'R@1', 'R@5', 'R@10']},
               'lr_end': optimizer.param_groups[0]['lr'], 'train_seconds': round(train_seconds, 1), 'best': new_best}
        with open(history, 'w' if epoch == 1 else 'a', newline='') as f:  # a rerun under the same name starts over
            writer = csv.DictWriter(f, fieldnames=list(row))
            if epoch == 1:
                writer.writeheader()
            writer.writerow(row)
        print(f'epoch {epoch:2d}/{epochs}  train loss {row["train_loss"]:.3f}  ({minutes(train_seconds)})\n'
              f'  val loss {row["val_loss"]:.3f}  mAP@10 {100 * m["mAP@10"]:.2f}  R@1 {100 * m["R@1"]:.2f}  '
              f'R@5 {100 * m["R@5"]:.2f}  R@10 {100 * m["R@10"]:.2f}' + ('\n  * new best, saved\n' if new_best else '\n'),
              flush=True)
    print(f'Done in {minutes(time.time() - run_start)}. Best val mAP@10 {100 * best:.2f} at epoch {best_epoch}.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True, choices=list(MODELS))
    parser.add_argument('--name', required=True, help='run name; checkpoints go to checkpoints/<name>/')
    parser.add_argument('--seed', type=int, default=409194)  # salsa README's stage-1 seed
    parser.add_argument('--tacos', action='store_true',
                        help="add TACOS's weak captions (data/tacos.py) to Clotho's: recipe 2's data, everything else "
                             'as recipe 1; recorded as recipe "2-data"')
    splice = parser.add_mutually_exclusive_group()
    splice.add_argument('--tacos-multisound', type=int, nargs='?', const=8, default=0, metavar='N',
                        help='replace N real caption examples per batch with online three-source splices '
                             '(default 8 when enabled)')
    splice.add_argument('--order-pairs', type=int, default=0, metavar='N',
                        help='put N order pairs (data/order.py: two TACOS events in both orders, 2N clips) in every '
                             'batch in place of real captions; recorded as recipe "<recipe>+order<N>"')
    parser.add_argument('--head-lr-mult', type=float, default=1.0, metavar='M',
                        help='multiply the learning rate of everything outside the pretrained encoders by M; recorded '
                             'as recipe "<recipe>+headlr<M>"')
    parser.add_argument('--distill', action='store_true',
                        help="add salsa's distillation loss with its released checkpoint as teacher (weight 1); "
                             'recorded as recipe "1+distill"')
    args = parser.parse_args()
    if not 0 <= 2 * args.order_pairs < BATCH_SIZE:
        parser.error(f'--order-pairs must be between 0 and {BATCH_SIZE // 2 - 1}')
    if not 0 <= args.tacos_multisound < BATCH_SIZE:
        parser.error(f'--tacos-multisound must be between 0 and {BATCH_SIZE - 1}')
    if args.distill and args.tacos_multisound:
        parser.error('--distill has no teacher targets for online multisound clips')
    if args.distill and args.order_pairs:
        parser.error('--distill has no teacher targets for order pairs')

    torch.manual_seed(args.seed)
    out_dir = os.path.join(CHECKPOINT_DIR, args.name)
    os.makedirs(out_dir, exist_ok=True)
    recipe = '2-data' if args.tacos else RECIPE
    if args.distill:
        recipe = f'{recipe}+distill'
    if args.order_pairs:
        recipe = f'{recipe}+order{args.order_pairs}'
    if args.tacos_multisound:
        recipe = f'{recipe}+multisound{args.tacos_multisound}'
    if args.head_lr_mult != 1:
        recipe = f'{recipe}+headlr{args.head_lr_mult:g}'
    with open(os.path.join(out_dir, 'run.json'), 'w') as f:
        json.dump({'run': args.name, 'model': args.model, 'recipe': recipe, 'seed': args.seed,
                   'started': datetime.datetime.now().isoformat(timespec='seconds'), **git_state(),
                   'slurm_job': os.environ.get('SLURM_JOB_ID'),
                   'settings': {'online_multisound_per_batch': args.tacos_multisound,
                                'order_pairs_per_batch': args.order_pairs, 'head_lr_mult': args.head_lr_mult, 'batch_size': BATCH_SIZE, 'epochs': EPOCHS, 'lr': LR, 'min_lr': MIN_LR,
                                'warmup_epochs': WARMUP_EPOCHS, 'rampdown_stop': RAMPDOWN_STOP, 'tau': TAU}},
                  f, indent=2)
    train_clips = Clotho('train')
    tacos = Tacos('train') if args.tacos or args.order_pairs or args.tacos_multisound else None
    extra = TacosCaptions(tacos, clip_offset=len(train_clips),
                          caption_offset=5 * len(train_clips) if args.distill else None) if args.tacos else None
    online = None
    if args.order_pairs:
        online = OrderPairs(tacos, args.order_pairs, args.seed, len(train_clips) + len(tacos))
    elif args.tacos_multisound:
        from data.online_multisound import OnlineMix
        online = OnlineMix(tacos, args.tacos_multisound, args.seed, len(train_clips) + len(tacos))
    distill = teacher_embeddings(train_clips, tacos if args.tacos else None) if args.distill else None
    train(MODELS[args.model](), train_clips, Clotho('val'), out_dir, extra_captions=extra, distill=distill, online=online,
          head_lr_mult=args.head_lr_mult)
