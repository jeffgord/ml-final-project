# Setup

How to set up this repo: locally for writing and reading code, and on NYU HPC for running things on a GPU. How to run each model is in its own doc under [docs/models/](models/). When you add something every model needs (a new dataset, a shared tool), add it here.

**Status:** the HPC steps worked end to end on Dec 5, 2026 (download, install, and the dual encoder check on an L40S). If something here is wrong for you, fix it.

Everything the code needs (datasets, model weights, caches) is downloaded into the repo folder itself, under `data/` and `checkpoints/`, which git ignores. There are no paths or environment variables to configure.

## Local setup

For writing code and reading upstream code. There's no GPU locally, so real evaluations and training run on HPC.

### Clone, including references

```bash
git clone --recursive https://github.com/jeffgord/ml-final-project.git
cd ml-final-project
```

`--recursive` also fetches `references/salsa`, Primus & Widmer's code, which we read when writing our own (nothing runs from it). If you already cloned without it, run `git submodule update --init`.

### Python environment

Use Python 3.14: our code has run with Python 3.14 and PyTorch 2.11 (CPU only, so far). Avoid newer Python releases until librosa's numba dependency and PyTorch's CUDA builds support them.

Create a virtual environment in the repo root, named `.venv` (git ignores it):

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install torch torchaudio
python -m pip install -r requirements.txt
```

You usually don't need Clotho locally. If you do, the same download script works (see [Datasets](#datasets)).

## NYU HPC (Torch)

For running evaluations and training on a GPU.

**Our Slurm account is `torch_pr_1469_general`.** Every job needs `--account=torch_pr_1469_general`.

### 1. Clone onto scratch

Datasets and weights live inside the repo, so clone it on scratch storage, not in your home directory. No `--recursive`: `references/` isn't needed here.

```bash
git clone https://github.com/jeffgord/ml-final-project.git
cd ml-final-project
```

### 2. Create the conda environment (once)

The environment lives in a Singularity overlay file in the repo root, named `conda-overlay.ext3` (git ignores `*.ext3`). Create it with NYU's Open OnDemand app: [Create Conda Overlay](https://ood.torch.hpc.nyu.edu/pun/sys/dashboard/batch_connect/sys/create_conda_overlay/session_contexts/new). Settings:

- **Environment Name:** `conda-overlay` (the file becomes `conda-overlay.ext3`)
- **Python Version:** 3.14 (see [Python environment](#python-environment) for why not newer)
- **Overlay File Size:** `25GB-500K`
- **Account:** `torch_pr_1469_general`
- **Install Jupyter Kernel:** only if you want to use this environment from Jupyter on Open OnDemand

It takes about 5 minutes and saves the overlay in your scratch folder, not the repo, so move it in from the repo root afterwards:

```bash
mv $SCRATCH/conda-overlay.ext3 .
```

### 3. Install packages (once)

Installing is too heavy for the login node, so start an interactive job (no GPU needed), then open the overlay read-write from the repo root. `--fakeroot` is needed for read-write overlays on Torch.

```bash
srun --account=torch_pr_1469_general --cpus-per-task=4 --mem=16GB --time=1:00:00 --pty /bin/bash
singularity exec --fakeroot --overlay conda-overlay.ext3:rw /share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif /bin/bash
source /ext3/env.sh
```

Inside the container, install PyTorch with CUDA 12.8 (the image's version), then the rest:

```bash
python -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
which 7z || conda install -c conda-forge p7zip
python -c "import torch, torchaudio, transformers, librosa, h5py; print(torch.__version__, torch.version.cuda)"
```

Use `python -m pip`, not plain `pip`, so packages go into the overlay's Python even if another `pip` comes first on your `PATH`. The last line should print a CUDA version, not `None` (`None` means you got the CPU-only build).

### 4. Download the data (once)

The downloads take a while, so submit them as a batch job, which keeps running after you log out. Leave the read-write container first (`exit`), since the job opens the overlay read-only. From the repo root on the login node:

```bash
sbatch slurm/download.sbatch
```

This runs `data/download_clotho.sh` (skipped if you can read Jeff's shared copy, see [Clotho v2](#clotho-v2)), `checkpoints/download_salsa.sh` and builds the dual encoder once to fetch the pretrained PaSST and RoBERTa weights. Check progress with `squeue --me`, and follow the log with `slurm/latest.sh`; it ends with `All downloads finished.` If the job stops early, submit it again: the scripts resume partial downloads.

### 5. Get a GPU shell

To run anything on a GPU, start a GPU job and open the overlay read-only (`:ro`, so several jobs can share it) with `--nv` for GPU access:

```bash
srun --account=torch_pr_1469_general --gres=gpu:1 --cpus-per-task=8 --mem=32GB --time=1:00:00 --pty /bin/bash
singularity exec --nv --overlay conda-overlay.ext3:ro /share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif /bin/bash
source /ext3/env.sh
```

Then run the commands from the model's doc, from the repo root.

### Not yet confirmed on Torch

- Whether GPU nodes can reach the internet (CPU interactive-job nodes can: `pip` works there).
- The job sizes above.

## Datasets

### Clotho v2

Used for everything: training, validation and the test results we report. Needs `wget` and `7z`.

```bash
data/download_clotho.sh
```

This downloads from [Zenodo record 4783391](https://zenodo.org/records/4783391) into `data/clotho_v2/` (audio in `development/`, `validation/`, `evaluation/`, plus the caption CSVs). It is safe to rerun if a download breaks.

**On Torch, teammates don't need their own copy.** `data/clotho.py` reads Jeff's copy at `/scratch/jg5837/ml-final-project/data` (`SHARED_DATA_DIR`) whenever that folder is visible to you, including the 32 kHz caches, and only falls back to your own `data/` otherwise. To check you have access, run `ls /scratch/jg5837/ml-final-project/data/clotho_v2` on a login node: you should see the caption CSVs and the three audio folders. If you get "Permission denied", the sharing below hasn't been done (or was undone); tell Jeff.

How it is shared (Jeff ran this once on a login node). These are NFSv4 ACLs, as in NYU's [Sharing Data on HPC](https://services.rt.nyu.edu/docs/hpc/storage/sharing_data_on_hpc/), for every Torch user (`EVERYONE@`), so teammates need no setup. The first two lines let anyone pass through the parent folders (`x`) without listing them; the last gives read-only access to everything under `data/`, including files added later:

```bash
nfs4_setfacl -a "A::EVERYONE@:x" /scratch/jg5837
nfs4_setfacl -a "A::EVERYONE@:x" /scratch/jg5837/ml-final-project
nfs4_setfacl -R -a "A:df:EVERYONE@:RX" /scratch/jg5837/ml-final-project/data
```

`nfs4_getfacl /scratch/jg5837/ml-final-project/data` shows the access list. Scratch deletes files that haven't been read for 60 days, which normal use prevents.

## Pretrained weights

Pretrained encoders (e.g. PaSST, RoBERTa-large) download automatically into `checkpoints/pretrained/` the first time a model is built, and are reused after that. If GPU nodes turn out to have no internet, build the model once in the step-3 job first; each model's doc has the command.

For BEATs, submit the CPU preparation job before training. It installs the Iter3 weights in the same repo-local cache. See [BEATs training and evaluation](models/beats.md).

## TACOS (recipe 2's extra data)

`data/download_tacos.sh` downloads TACOS (Zenodo record 15379789, 1.6 GB, 12,358 clips) into `data/tacos/`, plus Clotho's validation and evaluation metadata, whose Freesound IDs `data/tacos.py` uses to drop overlapping TACOS clips. Then `sbatch slurm/prepare_tacos.sbatch` builds the 32 kHz cache (`data/tacos_train_32k.hdf`) on CPU. Train with TACOS added by passing `--tacos`: `sbatch slurm/train.sbatch MODEL RUN --tacos` (recorded as recipe `2-data`: Clotho + TACOS weak captions, everything else as recipe 1).

On Torch, `data/tacos.py` reads Gopika's copy at `/scratch/gk1656/ml-final-project/data` when it is visible, cache included, shared like Clotho:

    nfs4_setfacl -a "A::EVERYONE@:x" /scratch/gk1656
    nfs4_setfacl -a "A::EVERYONE@:x" /scratch/gk1656/ml-final-project
    nfs4_setfacl -R -a "A:df:EVERYONE@:RX" /scratch/gk1656/ml-final-project/data/tacos
    nfs4_setfacl -a "A::EVERYONE@:R" /scratch/gk1656/ml-final-project/data/tacos_train_32k.hdf

### TACOS event splices

From your repo root on Torch, generate a small listening sample or the full extra training dataset on a CPU node:

```bash
sbatch slurm/tacos_extra.sbatch --max-pairs 8 --output data/tacos_extra/preview
sbatch slurm/tacos_extra.sbatch
```

Inside the project Python environment the equivalent entry point is `python -m data.tacos_extra`. It reads `annotations_strong.csv` and the existing 32 kHz training cache using the shared TACOS location above. The default output is your own `data/tacos_extra/train/`. Use a fresh output directory for another build. The Slurm log reports the actual number of WAVs written.

For each eligible recording in the overlap-filtered TACOS training set, a seeded sampler (default 409194) picks one pair of different event descriptions whose annotated intervals are separated by at least one second. It skips intervals outside the available audio and pairs where either description is also annotated in the other interval. Each cropped segment gets a linear fade in and out of 0.5 s (`--fade-seconds`), shortened if needed to retain a full-amplitude sample. Both orders are concatenated end to end, with no overlap or inserted silence. Each output has the sum of the two segment durations.

`audio/` holds mono 32 kHz WAV files. In `manifest.csv`, each filename identifies a distinct clip with its matching caption. The two orders share a `pair_id` for tracing their origin. The manifest includes the original texts in playback order, source filename, Freesound ID, author, license, source sample ranges (start inclusive, stop exclusive), and the output join position in samples. Spot-check paired WAVs against their captions: simultaneous background sounds inside an annotated interval remain audible. This script exports a separate training dataset; the existing `--tacos` flag still loads weak captions from original recordings.
