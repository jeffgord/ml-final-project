# Setup

How to set up this repo: locally for writing and reading code, and on NYU HPC for running things on a GPU. How to run each model is in its own doc under [docs/models/](models/). When you add something every model needs (a new dataset, a shared tool), add it here.

**Status: not yet tested end to end.** Nobody has followed the HPC steps all the way yet. If you're the first, fix anything that's wrong here, then remove this note.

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

This runs `data/download_clotho.sh`, `checkpoints/download_salsa.sh` and builds the dual encoder once to fetch the pretrained PaSST and RoBERTa weights. Check progress with `squeue --me` and `tail -f slurm-download-<job id>.out`; the log ends with `All downloads finished.` If the job stops early, submit it again: the scripts resume partial downloads.

### 5. Get a GPU shell

To run anything on a GPU, start a GPU job and open the overlay read-only (`:ro`, so several jobs can share it) with `--nv` for GPU access:

```bash
srun --account=torch_pr_1469_general --gres=gpu:1 --cpus-per-task=8 --mem=32GB --time=1:00:00 --pty /bin/bash
singularity exec --nv --overlay conda-overlay.ext3:ro /share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif /bin/bash
source /ext3/env.sh
```

Then run the commands from the model's doc, from the repo root.

### Not yet confirmed on Torch

- That the `cu128` PyTorch build runs on the GPU nodes (it installs fine with Python 3.14 in the overlay; `nvidia-smi` on a GPU node shows the highest CUDA version the driver supports).
- Whether GPU nodes can reach the internet (CPU interactive-job nodes can: `pip` works there).
- The job sizes above.

## Datasets

### Clotho v2

Used for everything: training, validation and the test results we report. Needs `wget` and `7z`.

```bash
data/download_clotho.sh
```

This downloads from [Zenodo record 4783391](https://zenodo.org/records/4783391) into `data/clotho_v2/` (audio in `development/`, `validation/`, `evaluation/`, plus the caption CSVs). It is safe to rerun if a download breaks.

## Pretrained weights

Pretrained encoders (e.g. PaSST, RoBERTa-large) download automatically into `checkpoints/pretrained/` the first time a model is built, and are reused after that. If GPU nodes turn out to have no internet, build the model once in the step-3 job first; each model's doc has the command.
