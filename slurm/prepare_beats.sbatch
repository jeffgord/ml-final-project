#!/bin/bash
#SBATCH --job-name=prepare-beats
#SBATCH --account=torch_pr_1469_general
#SBATCH --cpus-per-task=4
#SBATCH --mem=16GB
#SBATCH --time=2:00:00
#SBATCH --output=logs/%x-%j.out

set -eu
singularity exec --overlay conda-overlay.ext3:ro /share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif \
  /bin/bash -e <<'CONTAINER'
source /ext3/env.sh
checkpoints/download_beats.sh
python - <<'PYTHON'
import torch

from data.clotho import Clotho
from models import MODELS

torch.set_num_threads(4)
train = Clotho('train')
print('Split sizes:', len(train), len(Clotho('val')), len(Clotho('test')), flush=True)
item = train[0]
audio = item['audio'][None]
length = torch.tensor([item['audio_length']], dtype=torch.float64)
with torch.no_grad():
    for name in ('beats_dual', 'calvet_beats'):
        model = MODELS[name]().eval()
        scores = model.score(model.encode_audio(audio, length), model.encode_text(train.captions[0]))
        if scores.shape != (1, 5) or not torch.isfinite(scores).all():
            raise RuntimeError(f'{name} failed its first-clip retrieval check')
        print(name, 'passed the Clotho retrieval check', flush=True)
        del model
PYTHON
CONTAINER
