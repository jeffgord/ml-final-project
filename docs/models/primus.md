# Primus & Widmer's dual encoder (T1)

PaSST audio encoder + RoBERTa-large text encoder, each projected to 1024 dimensions and compared by cosine similarity. Same architecture as Primus & Widmer's released salsa model. Code: [models/primus.py](../../models/primus.py), registered as `primus`. It is the generic dual-encoder head in [models/dual_encoder.py](../../models/dual_encoder.py) with PaSST plugged in; other dual encoders (fPaSST, BEATs) reuse that head with their own encoder.

Assumes the repo is set up as in [setup.md](../setup.md), Clotho is downloaded, and (on HPC) you are in a GPU shell (setup step 5), at the repo root.

## Weights

- **Pretrained encoders** (PaSST about 0.3 GB, RoBERTa-large about 1.4 GB) download into `checkpoints/pretrained/` on first use. If GPU nodes have no internet, build the model once in a CPU job first:

  ```bash
  python -c "from models import Primus; Primus()"
  ```

- **salsa's released checkpoint**, used to check our evaluation code (below) and planned as the distillation teacher:

  ```bash
  checkpoints/download_salsa.sh
  ```

  This downloads 5 parts and joins them into `checkpoints/passt_roberta.ckpt`.

## Check: reproduce salsa's result

Run this first, before trusting any of our numbers:

```bash
python -m utils.evaluate --salsa-checkpoint checkpoints/passt_roberta.ckpt
```

salsa's README expects:

| mAP@10 | R@1 | R@5 | R@10 |
| --- | --- | --- | --- |
| 40.11 | 27.69 | 57.05 | 70.50 |

The script prints fractions (0.4011 = 40.11). Our first run on Torch (L40S) gave 40.08 / 27.64 / 57.00 / 70.45, so differences of about 0.05 are normal. A large gap means something in our data loading, model or metrics is wrong.

That run took about 5 minutes: 43 s to cache the test audio (first run only) and about 4 minutes to encode the audio.

## Evaluate our own weights

For a weights file saved with `torch.save(model.state_dict(), path)`:

```bash
python -m utils.evaluate --model primus --checkpoint path/to/weights.pt
```

Or, without an interactive GPU shell, as a job from the repo root (any `utils.evaluate` arguments work; the output goes to the job log, see `slurm/latest.sh`):

```bash
sbatch slurm/evaluate.sbatch --model primus --checkpoint path/to/weights.pt
```

It scores every test caption against every test clip and prints one line of JSON: mAP@10, R@1, R@5, R@10 and how long encoding and scoring took. Add `--split val` for the validation split.

Add `--record` to append the run as a row to `results.csv` in the repo root (date, git commit, whether there were uncommitted changes, model, training run and recipe, checkpoint, split, metrics, timings; run and recipe come from the `run.json` next to the checkpoint and are blank without one). Use it for runs you want to keep, then commit the file: it is the source for our results tables. Pull first, since teammates append to the same file.

The first run on a split is slower: it resamples that split's audio to 32 kHz and caches it in `data/clotho_v2_<split>_32k.hdf`. Later runs reuse the cache.

## Training

Recipe 1 (see [the plan](../implementation-plan.md)), from the repo root on HPC:

```bash
sbatch slurm/train.sbatch primus t1_recipe1
```

Follow it with `slurm/latest.sh`: every 50 steps it prints the average loss of those steps and the time into the epoch, and after each epoch one line with train loss, epoch time, validation loss and validation metrics (in %), marked `* new best, saved` when `best.pt` is updated. Validation loss is the training loss on validation batches of 64, without patch dropping or dropout, so it usually sits below the training loss; watch whether it stops falling or rises (overfitting). The checkpoint is still chosen by validation mAP@10, as in salsa. The first run caches the train split's audio. Checkpoints go to `checkpoints/t1_recipe1/` (`best.pt` by val mAP@10, `last.pt`). The same folder gets `run.json` (model, recipe, seed, git commit, Slurm job id, settings), written at the start, and `history.csv`, one row per epoch with train and val loss, val metrics (fractions, not %), the learning rate at the end of the epoch, training time and whether it was a new best, written after every epoch so it can be read while training runs. Weights are git-ignored but these two files are not: commit them once the run is done, so the team has the curves and results.csv rows can be traced to their run. Then score the test split:

```bash
sbatch slurm/evaluate.sbatch --model primus --checkpoint checkpoints/t1_recipe1/best.pt --record
```

Expect about 28 mAP@10 (salsa's Clotho-only stage 1).

## If something goes wrong

- **Out of GPU memory**: lower `--batch-size` (default 32).

Loading salsa's checkpoint:

- **`ValueError: checkpoint has ... our model assumes ...`**: the checkpoint was trained with settings our `Primus` doesn't implement. Don't work around it; tell the team.
- **`missing keys` / `unexpected keys`**: weight names don't line up between salsa's checkpoint and our model. Post the full message.
- **An error about `sacred` while loading the checkpoint**: salsa saved its config with the `sacred` library, and our loader's workaround for this hasn't been tested on the real file yet. As a quick fix, `pip install sacred` and rerun, then tell the team so we can fix the loader.

## Diagnostic: patch-mean dual encoder (`primus_patchmean`)

T1 with each 10 s window's vector taken as the mean of PaSST's patch tokens (the ones T3 pools; in training only the patches kept by patchout) instead of the mean of the CLS and distillation tokens. Everything else is T1's. If it scores well below T1, PaSST's patch tokens are weaker clip representations than its CLS/distillation tokens, which would fit fPaSST's dual encoder (mean of frame tokens, T4) landing at 27.6. Recipe 1, run name `t1_patchmean`.
