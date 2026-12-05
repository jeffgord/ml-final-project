# Setup

How to get the code running and check it against salsa's released checkpoint. The first goal is to reproduce **40.11 mAP@10** on the Clotho v2 test split. If that works, the data loading, model and metrics are all correct.

**Status: not yet tested end to end.** The code has only run locally on CPU with fake data. Nobody has followed these steps on HPC yet. If you're the first, fix anything that's wrong here (and add the real HPC paths and a job script), then remove this note.

## 1. Clone the repo

```bash
git clone --recursive https://github.com/jeffgord/ml-final-project.git
cd ml-final-project
```

If you already cloned without `--recursive`, run `git submodule update --init`. Otherwise `references/salsa` is empty. (It is only there to read salsa's code; nothing runs from it.)

## 2. Python environment

salsa used Python 3.11 with PyTorch 2.3; our code has also run with Python 3.14 and PyTorch 2.11 (CPU only, so far). Use conda or venv, whichever you like:

```bash
conda create -n lbar python=3.11
conda activate lbar
```

Install a CUDA build of PyTorch and torchaudio first, using the command from [pytorch.org](https://pytorch.org/get-started/locally/) that matches the GPU node's CUDA version. Then install the rest:

```bash
pip install -r requirements.txt
```

## 3. Choose a data folder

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

## 4. Download Clotho v2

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

## 5. Download salsa's released checkpoint

It comes in 5 parts that are joined into one file (same as salsa's `scripts/download_checkpoint.sh`):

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

## 6. Run the evaluation

On a GPU node, from the repo root:

```bash
python -m utils.evaluate --data-dir $DATA --salsa-checkpoint $DATA/passt_roberta.ckpt
```

The first run is slower: it downloads the pretrained weights and resamples the test audio to 32 kHz, caching it in `$DATA/clotho_v2_evaluation_32k.hdf`. Later runs reuse the cache.

It prints one line of JSON. salsa's README expects:

| mAP@10 | R@1 | R@5 | R@10 |
| --- | --- | --- | --- |
| 40.11 | 27.69 | 57.05 | 70.50 |

Our script prints fractions (0.4011 = 40.11). Small differences in the last digit are fine; a large gap means something is wrong.

To evaluate one of our own models instead, pass `--model <name> --checkpoint <weights.pt>`, where the file was saved with `torch.save(model.state_dict(), path)`. Add `--split val` to use the validation split.

## If something goes wrong

- **`ValueError: checkpoint has ... our model assumes ...`**: the checkpoint was trained with settings our `DualEncoder` doesn't implement. Don't work around it; tell the team.
- **`missing keys` / `unexpected keys`**: weight names don't line up between salsa's checkpoint and our model. Post the full message.
- **An error about `sacred` while loading the checkpoint**: salsa saved its config with the `sacred` library, and our loader's workaround for this hasn't been tested on the real file yet. As a quick fix, `pip install sacred` and rerun, then tell the team so we can fix the loader.
- **Out of GPU memory**: lower `--batch-size` (default 32).
- **Data loader errors or slowness**: try `--workers` equal to the number of CPU cores your job requested (default 8).
