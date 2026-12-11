#!/usr/bin/env bash
# Downloads Clotho v2 into data/clotho_v2/ (from Zenodo record 4783391, same files as
# references/salsa/scripts/download_clothov2.sh). Needs wget and 7z. Safe to rerun: wget -c resumes partial files.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p clotho_v2 && cd clotho_v2

for split in development validation evaluation; do
  wget -c "https://zenodo.org/records/4783391/files/clotho_captions_${split}.csv"
  wget -c "https://zenodo.org/records/4783391/files/clotho_metadata_${split}.csv"  # Freesound IDs, for TACOS overlap
  # the archive is deleted only after a full extraction, so if it is still here, redo the extraction
  if [ ! -d "$split" ] || [ -f "clotho_audio_${split}.7z" ]; then
    wget -c "https://zenodo.org/records/4783391/files/clotho_audio_${split}.7z"
    7z x -aoa "clotho_audio_${split}.7z"
    rm "clotho_audio_${split}.7z"
  fi
done
wget -c https://zenodo.org/records/4783391/files/LICENSE
