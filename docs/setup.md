# Setup

How to set up this repo: the environment, datasets and model weights, and how to run an evaluation. When you add something that needs setup (a new dataset, encoder weights, job scripts), add a section for it here.

**Status: not yet tested end to end.** The code has only run locally on CPU with fake data. Nobody has followed these steps on HPC yet. If you're the first, fix anything that's wrong here (and add the real HPC paths and a job script), then remove this note.

## Clone the repo

Datasets and all model weights are downloaded into the repo itself (`data/clotho_v2/`, `checkpoints/`, both ignored by git), so clone it somewhere with room for them. On HPC that means scratch storage, not your home directory.

```bash
git clone https://github.com/jeffgord/ml-final-project.git
cd ml-final-project
```

`references/salsa` stays empty, which is fine: it is upstream code for reading only, and nothing runs from it. On a machine where you want to read it (e.g. your laptop), run `git submodule update --init`.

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

## Datasets

### Clotho v2

Used for everything: training, validation and the test results we report. Needs `wget` and `7z` (package `p7zip`; on HPC try `module avail p7zip`, or `conda install -c conda-forge p7zip`).

```bash
data/download_clotho.sh
```

This downloads from [Zenodo record 4783391](https://zenodo.org/records/4783391) into `data/clotho_v2/` (audio in `development/`, `validation/`, `evaluation/`, plus the caption CSVs). It is safe to rerun if a download breaks. The code reads Clotho from there; there is no path to configure.

## Model weights

### Pretrained encoders (automatic)

PaSST's AudioSet weights (about 0.3 GB, via torch hub) and RoBERTa-large (about 1.4 GB, via Hugging Face) download automatically into `checkpoints/pretrained/` the first time a model is built.

On many clusters the GPU nodes have no internet. If so, build the model once on the login node to download them, from the repo root:

```bash
python -c "from models import DualEncoder; DualEncoder()"
```

### salsa's released checkpoint

Primus & Widmer's trained dual encoder. We use it to check our evaluation code (see below), and it is planned as the distillation teacher.

```bash
checkpoints/download_salsa.sh
```

This downloads 5 parts and joins them into `checkpoints/passt_roberta.ckpt`.

## Running an evaluation

On a GPU node, from the repo root, give a model name (see `MODELS` in `models/__init__.py`) and a weights file saved with `torch.save(model.state_dict(), path)`:

```bash
python -m utils.evaluate --model dual_encoder --checkpoint path/to/weights.pt
```

It scores every test caption against every test clip and prints one line of JSON: mAP@10, R@1, R@5, R@10 (as fractions, so 0.4011 = 40.11) and how long encoding and scoring took. Add `--split val` to use the validation split.

The first run on a split is slower: it resamples that split's audio to 32 kHz and caches it in `data/clotho_v2_<split>_32k.hdf`. Later runs reuse the cache.

### Check: salsa's checkpoint

Before trusting any of our numbers, run salsa's released checkpoint through the same script:

```bash
python -m utils.evaluate --salsa-checkpoint checkpoints/passt_roberta.ckpt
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
