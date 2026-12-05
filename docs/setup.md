# Setup

How to set up this repo: the environment, datasets and model weights, and how to run an evaluation. When you add something that needs setup (a new dataset, encoder weights, job scripts), add a section for it here.

**Status: not yet tested end to end.** The code has only run locally on CPU with fake data. Nobody has followed these steps on HPC yet. If you're the first, fix anything that's wrong here (and add the real HPC paths and a job script), then remove this note.

## Clone the repo

```bash
git clone --recursive https://github.com/jeffgord/ml-final-project.git
cd ml-final-project
```

If you already cloned without `--recursive`, run `git submodule update --init`. Otherwise `references/salsa` is empty. (It is only there to read salsa's code; nothing runs from it.)

## Python environment

Use Python 3.14: our code has run with Python 3.14 and PyTorch 2.11 (CPU only, so far). Avoid newer Python releases until librosa's numba dependency and PyTorch's CUDA builds support them. If pytorch.org has no CUDA build for 3.14 that matches your GPU nodes, 3.13 or 3.12 is fine. Use conda or venv, whichever you like:

```bash
conda create -n lbar python=3.14
conda activate lbar
```

Install a CUDA build of PyTorch and torchaudio first, using the command from [pytorch.org](https://pytorch.org/get-started/locally/) that matches the GPU node's CUDA version. Then install the rest:

```bash
pip install -r requirements.txt
```

## Storage

Datasets, checkpoints and caches are large and must not go in git. Put them on scratch storage (not your home directory, which usually has a small quota) and point an environment variable at it:

```bash
export DATA=/path/to/scratch/lbar
mkdir -p $DATA
```

The first run also downloads pretrained weights (PaSST via torch hub, RoBERTa-large via Hugging Face) into your home directory by default. To keep those on scratch too:

```bash
export TORCH_HOME=$DATA/cache/torch
export HF_HOME=$DATA/cache/huggingface
```

Put these `export` lines in your job scripts or shell profile so every run uses the same folders.

## Datasets

### Clotho v2

Used for everything: training, validation and the test results we report.


From [Zenodo record 4783391](https://zenodo.org/records/4783391) (same files as salsa's `scripts/download_clothov2.sh`). Extracting needs `7z` (package `p7zip`).

```bash
mkdir -p $DATA/clotho_v2 && cd $DATA/clotho_v2
for f in clotho_audio_development.7z clotho_audio_validation.7z clotho_audio_evaluation.7z \
         clotho_captions_development.csv clotho_captions_validation.csv clotho_captions_evaluation.csv LICENSE; do
  wget -nc https://zenodo.org/records/4783391/files/$f
done
for f in *.7z; do 7z x $f; done && rm *.7z
cd -
```

You should end up with:

```
$DATA/clotho_v2/
  development/   validation/   evaluation/        (the .wav files)
  clotho_captions_development.csv
  clotho_captions_validation.csv
  clotho_captions_evaluation.csv
```

## Model weights

Pretrained encoder weights (PaSST, RoBERTa-large) download automatically on first use (see Storage). Weights that need a manual download are listed here.

### salsa's released checkpoint (`passt_roberta.ckpt`)

Primus & Widmer's trained dual encoder. We use it to check our evaluation code (see below) and it is planned as the distillation teacher. It comes in 5 parts that are joined into one file (same as salsa's `scripts/download_checkpoint.sh`):

```bash
cd $DATA
wget https://cloud.cp.jku.at/index.php/s/pMWRbJzXqFPPzgD/download/passt_roberta.1.ckpt
wget https://cloud.cp.jku.at/index.php/s/aMDLmLTZH4jCHwq/download/passt_roberta.2.ckpt
wget https://cloud.cp.jku.at/index.php/s/3kKiQJFk45R7S5k/download/passt_roberta.3.ckpt
wget https://cloud.cp.jku.at/index.php/s/ijLwzPAQrqKRf5P/download/passt_roberta.4.ckpt
wget https://cloud.cp.jku.at/index.php/s/Np4A5nobAkaSGpY/download/passt_roberta.5.ckpt
cat passt_roberta.*.ckpt > passt_roberta.ckpt && rm passt_roberta.[1-5].ckpt
cd -
```

## Running an evaluation

On a GPU node, from the repo root, give a model name (see `MODELS` in `models/__init__.py`) and a weights file saved with `torch.save(model.state_dict(), path)`:

```bash
python -m utils.evaluate --data-dir $DATA --model dual_encoder --checkpoint path/to/weights.pt
```

It scores every test caption against every test clip and prints one line of JSON: mAP@10, R@1, R@5, R@10 (as fractions, so 0.4011 = 40.11) and how long encoding and scoring took. Add `--split val` to use the validation split.

The first run on a split is slower: it resamples that split's audio to 32 kHz and caches it in `$DATA/clotho_v2_<split>_32k.hdf`. Later runs reuse the cache.

### Check: salsa's checkpoint

Before trusting any of our numbers, run salsa's released checkpoint through the same script:

```bash
python -m utils.evaluate --data-dir $DATA --salsa-checkpoint $DATA/passt_roberta.ckpt
```

salsa's README expects:

| mAP@10 | R@1 | R@5 | R@10 |
| --- | --- | --- | --- |
| 40.11 | 27.69 | 57.05 | 70.50 |

Small differences in the last digit are fine. A large gap means something in our data loading, model or metrics is wrong.

## If something goes wrong

- **Out of GPU memory**: lower `--batch-size` (default 32).
- **Data loader errors or slowness**: try `--workers` equal to the number of CPU cores your job requested (default 8).

Loading salsa's checkpoint:

- **`ValueError: checkpoint has ... our model assumes ...`**: the checkpoint was trained with settings our `DualEncoder` doesn't implement. Don't work around it; tell the team.
- **`missing keys` / `unexpected keys`**: weight names don't line up between salsa's checkpoint and our model. Post the full message.
- **An error about `sacred` while loading the checkpoint**: salsa saved its config with the `sacred` library, and our loader's workaround for this hasn't been tested on the real file yet. As a quick fix, `pip install sacred` and rerun, then tell the team so we can fix the loader.
