# Fine audio tokens for cross-attention audio retrieval

Code for our NYU Machine Listening (CS-GY 6933) final project on DCASE language-based audio retrieval: given a text query, rank the Clotho v2 clips that match it. We rebuild Calvet & Toledano's (DCASE 2025) cross-attention retrieval model on top of Primus & Widmer's public code ([salsa](https://github.com/OptimusPrimus/salsa)), then give the cross-attention finer audio tokens (PaSST patches, fPaSST frames, BEATs patches) instead of the ≤3 tokens per clip of the original model. Every model is compared with a dual encoder on the same audio encoder, trained with the same recipe, and scored on the Clotho v2 test split (mAP@10, R@1/5/10).

## Models

| # | Audio encoder | Head | Audio tokens | Registry name | Code |
| --- | --- | --- | --- | --- | --- |
| T1 | PaSST | Dual encoder | One vector per clip | `primus` | [models/primus.py](models/primus.py) |
| T2 | PaSST | Cross-attention | ≤3 window tokens (Calvet & Toledano) | `calvet_windows` | [models/calvet.py](models/calvet.py) |
| T3 | PaSST | Cross-attention | 4 freq × 1 per second | `passt_cross` | [models/passt_cross.py](models/passt_cross.py) |
| T4 | fPaSST | Dual encoder | One vector per clip | `fpasst_dual` | [models/fpasst_dual.py](models/fpasst_dual.py) |
| T5 | fPaSST | Cross-attention | 1 per second | `fpasst_cross` | [models/fpasst_cross.py](models/fpasst_cross.py) |
| T6 | BEATs | Dual encoder | One vector per clip | `beats2_dual` | [models/beats2_dual.py](models/beats2_dual.py) |
| T7 | BEATs | Cross-attention | 4 freq × 1 per second | `beats2_cross` | [models/beats2_cross.py](models/beats2_cross.py) |

Ablation variants (token rate, pooling, head changes) are registered in [models/\_\_init\_\_.py](models/__init__.py) and defined in the same file as the model they modify.

## Repository structure

- [data/](data/): datasets. `clotho.py` (Clotho v2, cached at 32 kHz), `tacos.py` (TACOS clip-level captions, with clips overlapping Clotho val/test removed), `order.py` (temporal-order training pairs and the order test), TACOS splicing scripts, download scripts, and caption-group labels for Clotho val/test. See [data.md](data.md) for the TACOS-derived data.
- [models/](models/): one file per model. `passt.py`, `fpasst.py`, `beats.py`/`beats2.py` are the audio encoders; `dual_encoder.py` is the shared dual-encoder (RoBERTa-large text side); `calvet.py` is the cross-attention head (Calvet & Toledano's equations) and its variants; `fine_tokens.py` is the time encoding and masking shared by the fine-token models; `beats_backbone/` is Microsoft's BEATs code (MIT license).
- [utils/](utils/): `train.py` (training, recipe 1 plus options for TACOS, order pairs and distillation), `evaluate.py` (Clotho retrieval metrics), `evaluate_order.py` (temporal-order test), `bootstrap.py` (paired bootstrap confidence intervals), `ensemble.py`, `per_caption.py` and `compare_captions.py` (error analysis), `rerank_llm.py` (audio-LLM reranking), `summarize.py` (builds [docs/results.md](docs/results.md)).
- [slurm/](slurm/): job scripts for NYU's Torch cluster (download, train, evaluate, and submit scripts for each experiment grid).
- [checkpoints/](checkpoints/): one folder per training run with `run.json` (settings, commit) and `history.csv` (per-epoch losses and validation metrics) and, once evaluated, `test_ranks.txt`. Weights are not in git; `download_salsa.sh` and `download_beats.sh` fetch the pretrained ones.
- [analysis/](analysis/): per-caption ranks and ensemble results used for error analysis.
- [figures/](figures/): figures and the scripts that make them.
- [docs/](docs/): [setup](docs/setup.md), the [experiment plan](docs/core-study.md) (with the earlier [implementation plan](docs/implementation-plan.md)), one doc per model under [docs/models/](docs/models/), and the generated [results overview](docs/results.md).
- `results.csv`, `order_results.csv`, `ensemble_results.csv`: every recorded evaluation, one row each, with date, commit and run name.
- `references/salsa`: Primus & Widmer's code as a git submodule, for reading only; nothing imports from it.

## Quick start

Setup (local and NYU HPC) is in [docs/setup.md](docs/setup.md). Datasets and weights download into the repo folder (`data/`, `checkpoints/`); there are no paths to configure. Run everything from the repo root:

```bash
python -m utils.train --model fpasst_cross --name my_run
```

```bash
python -m utils.evaluate --model fpasst_cross --checkpoint checkpoints/my_run/best.pt
```

On Torch, the same commands run as `sbatch slurm/train.sbatch MODEL RUN` and `sbatch slurm/evaluate.sbatch --model MODEL --checkpoint checkpoints/RUN/best.pt --record`.

## Acknowledgements

Training and evaluation are adapted from [salsa](https://github.com/OptimusPrimus/salsa) (Primus & Widmer); adapted files name their source at the top. fPaSST comes from [PretrainedSED](https://github.com/fschmid56/PretrainedSED), PaSST from [kkoutini/PaSST](https://github.com/kkoutini/PaSST), BEATs from [microsoft/unilm](https://github.com/microsoft/unilm/tree/master/beats). Data: [Clotho v2](https://zenodo.org/records/4783391) and [TACOS](https://zenodo.org/records/15379789).
