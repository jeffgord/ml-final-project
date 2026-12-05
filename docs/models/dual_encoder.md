# Dual encoder (T1)

PaSST audio encoder + RoBERTa-large text encoder, each projected to 1024 dimensions and compared by cosine similarity. Same architecture as Primus & Widmer's released salsa model. Code: [models/dual_encoder.py](../../models/dual_encoder.py), registered as `dual_encoder`.

Assumes the repo is set up as in [setup.md](../setup.md), Clotho is downloaded, and (on HPC) you are in a GPU shell (setup step 5), at the repo root.

## Weights

- **Pretrained encoders** (PaSST about 0.3 GB, RoBERTa-large about 1.4 GB) download into `checkpoints/pretrained/` on first use. If GPU nodes have no internet, build the model once in a CPU job first:

  ```bash
  python -c "from models import DualEncoder; DualEncoder()"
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
python -m utils.evaluate --model dual_encoder --checkpoint path/to/weights.pt
```

It scores every test caption against every test clip and prints one line of JSON: mAP@10, R@1, R@5, R@10 and how long encoding and scoring took. Add `--split val` for the validation split.

Every run also appends a row to `results.csv` in the repo root (date, git commit, whether there were uncommitted changes, model, checkpoint, split, metrics, timings). Commit it after runs you want to keep: it is the source for our results tables. Pull first, since teammates append to the same file.

The first run on a split is slower: it resamples that split's audio to 32 kHz and caches it in `data/clotho_v2_<split>_32k.hdf`. Later runs reuse the cache.

## Training

Not written yet: the training recipe isn't settled (see [the plan](../implementation-plan.md)).

## If something goes wrong

- **Out of GPU memory**: lower `--batch-size` (default 32).
- **Data loader errors or slowness**: set `--workers` to the number of CPU cores your job requested (default 8).

Loading salsa's checkpoint:

- **`ValueError: checkpoint has ... our model assumes ...`**: the checkpoint was trained with settings our `DualEncoder` doesn't implement. Don't work around it; tell the team.
- **`missing keys` / `unexpected keys`**: weight names don't line up between salsa's checkpoint and our model. Post the full message.
- **An error about `sacred` while loading the checkpoint**: salsa saved its config with the `sacred` library, and our loader's workaround for this hasn't been tested on the real file yet. As a quick fix, `pip install sacred` and rerun, then tell the team so we can fix the loader.
