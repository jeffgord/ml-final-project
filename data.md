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

Add `--tacos-multisound` to generate three-source clips on demand. With no number it replaces eight of each 64 caption examples. Pass an integer from 1 to 63 to change the mix. Omitting the flag or passing zero uses the original loader. For the existing TACOS weak-caption T5 control and an online run with the same model:

```bash
sbatch slurm/train.sbatch fpasst_cross_notime t5_tacos_online8 --tacos --tacos-multisound 8
```

Compare against the recorded `t5_tacos` control. With both flags, real captions come from Clotho train and TACOS weak captions. With only the multisound flag the real captions come from Clotho train. Each epoch uses the control's number of full batches; synthetic slots replace real slots. Real captions are sampled without replacement within an epoch. Each epoch gets fresh deterministic splice seeds. All five caption views of a synthetic clip reconstruct the same audio and share a clip ID; the last group may contribute fewer than five examples. Validation and test still use original Clotho. Distillation supports Clotho-only targets and cannot be combined with online splices.

Source indexing happens once. Audio generation uses the offline sampler and the TACOS train cache without writing WAVs or reading a preview directory. An enabled run records its mix in `run.json` and its recipe (e.g. `2-data+multisound8`). Use a fresh run name.
