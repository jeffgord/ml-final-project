# TACOS Extra

TACOS Extra exports synthetic training audio from timestamped TACOS event descriptions. It has two generators. The **three-source** generator produces Clotho-format training data. The **paired-order** generator produces a diagnostic dataset for testing event order.

## Sources and exclusions

Both generators read the existing 32 kHz TACOS training cache and strong annotations, then apply the [TACOS–Clotho exclusion inventory](docs/tacos_clotho_overlap.csv) before selecting source events. This covers Clotho **train, validation and test**, including conservative title candidates for missing IDs. See the [overlap audit](docs/tacos_clotho_overlap.md) for counts, methods and limitations. The original audio and shared cache remain available for reproducing previous experiments. Build new outputs in a fresh directory to apply these rules to a previously generated batch.

## Three-source clips

From the project root, with the training cache prepared:

```bash
.venv/bin/python data/tacos_multisound.py --count 8 --seed 409194 --output data/tacos_extra/multi_new
```

Each mono WAV contains three annotated segments from three distinct Freesound recordings and three distinct TACOS subclasses. A class-specific keyword must also match the event description. The generator samples segments lasting 2–12 seconds and checks the **final** 15–30 second duration after subtracting the two crossfades. Segment RMS is adjusted toward −24 dBFS with a +12 dB gain limit and a 0.95 peak ceiling before mixing.

Each join uses a 0.5-second linear crossfade. The outgoing signal falls as the incoming signal rises over the same samples; their gains sum to one. The beginning and end of the complete clip also fade. There is no inserted silence.

The export includes `clotho_v2/development/*.wav` and `clotho_v2/clotho_captions_development.csv` with exactly `file_name,caption_1,caption_2,caption_3,caption_4,caption_5`. Four distinct templates are sampled per row from twelve sentence patterns. The fifth caption combines the original event descriptions with two different temporal connectors. The random seed controls sampling and wording. Labels contain no timestamps. A separate `sources.csv` records source IDs, order, descriptions and credits. Load the export using `Clotho('train', data_dir=output_directory)`.

## Paired-order clips

```bash
.venv/bin/python -m data.tacos_extra --max-pairs 8 --fade-seconds 0.5 --output data/tacos_extra/pairs_new
# On Torch, from the repo root
sbatch slurm/tacos_extra.sbatch --max-pairs 8 --output data/tacos_extra/pairs_new
```

This mode selects two non-overlapping events from the same allowed recording. Adjacent intervals qualify. It writes both playback orders, using the same sampled connector for the two labels so wording alone does not reveal the order. Crossfades are capped at half the length of the shorter segment. A zero fade duration gives a direct splice. In `manifest.csv`, `join_sample` marks the start of the incoming segment and `crossfade_samples` gives the actual overlap. The output length equals the sum of the two segment lengths minus this overlap.

For either generator, source annotations can include audible background events. Audition samples before training. The team's existing `--tacos` runs used original recordings and clip-level captions; adding TACOS Extra to a training run is a separate experiment.

## Online training

### Three-source training

From the repo root on Torch, with the shared TACOS train cache, Clotho splits, fPaSST weights and the project environment available:

```bash
bash slurm/submit_multisound.sh
# After training finishes
sbatch slurm/evaluate.sbatch --model fpasst_cross --checkpoint checkpoints/t5_multisound8/best.pt --record
```

This pilot uses the same fPaSST cross-attention model, default seed (409194), optimizer and number of updates as the Clotho-only T5 control. Each batch contains 56 Clotho caption examples and 8 synthetic caption examples. The loader draws a new pool of seeded three-source clips each epoch and samples their five caption views. It generates the waveform and text on demand in memory. Validation and test use the original Clotho splits.

To change the mix or run name, use `sbatch slurm/train.sbatch fpasst_cross RUN --tacos-multisound N` (1–63 examples per batch). Include `--tacos` to mix real TACOS weak captions into the real-caption pool as a separate experiment. Use a different run name for each trial. The online modes are mutually exclusive; distillation has no cached teacher targets for synthetic examples. Training and Clotho evaluation accept either project-root overlay name, `conda-overlay.ext3` or `ml_final.ext3`, containing the project environment at `/ext3/env.sh`.

#### Clotho v2 test results (Dec 13, 2026)

For [`t5_multisound8`](checkpoints/t5_multisound8/run.json) (recipe `1+multisound8`), validation mAP@10 peaked at 30.44% in [epoch 12](checkpoints/t5_multisound8/history.csv). The table shows that checkpoint's [test metrics](results.csv) across [5,225 captions](checkpoints/t5_multisound8/test_ranks.txt).

| mAP@10 (%) | R@1 (%) | R@5 (%) | R@10 (%) |
| ---: | ---: | ---: | ---: |
| 29.96 | 18.64 | 45.67 | 59.81 |

Test mAP@10 was 0.41 percentage points lower than the Clotho-only control (`t5_recipe1`, 30.37%). Both runs used seed 409194. The evaluation recorded uncommitted changes at `a522810`.

### Paired-order training

`--order-pairs N` (in `utils/train.py`, built in `OrderPairs` in `data/order.py`) puts N order pairs in every batch of 64: two events of one TACOS train recording, joined in both orders, captioned from one random training template with the events swapped, so each caption is the other clip's hard negative. Pairs are new every epoch and reproducible from the seed. Each epoch has as many batches as the real captions alone fill; the 2N pair clips take the place of real captions, which are drawn without replacement. The run records its recipe as e.g. `1+order8`. For a recipe-1 pilot on T5:

```bash
sbatch slurm/train.sbatch fpasst_cross t5_order8 --order-pairs 8
```

Compare it with a recipe-1 T5 run on the order test (`utils/evaluate_order.py`) and Clotho test. The offline generators above are unchanged and still export WAVs for listening.
