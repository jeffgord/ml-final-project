#!/usr/bin/env bash
# Downloads Clotho v2 into data/clotho_v2/ (from Zenodo record 4783391, same files as
# references/salsa/scripts/download_clothov2.sh). Needs wget and 7z. Safe to rerun.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p clotho_v2 && cd clotho_v2

for split in development validation evaluation; do
  wget -nc "https://zenodo.org/records/4783391/files/clotho_captions_${split}.csv"
  if [ ! -d "$split" ]; then
    wget -nc "https://zenodo.org/records/4783391/files/clotho_audio_${split}.7z"
    7z x "clotho_audio_${split}.7z"
    rm "clotho_audio_${split}.7z"
  fi
done
wget -nc https://zenodo.org/records/4783391/files/LICENSE
