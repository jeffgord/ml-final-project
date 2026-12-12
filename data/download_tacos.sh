#!/bin/bash
# Downloads TACOS (Primus et al., 2025; Zenodo record 15379789) into data/tacos/, plus Clotho v2's validation and
# evaluation metadata (Zenodo record 4783391), whose Freesound IDs are used to drop TACOS clips that overlap
# Clotho's validation or test splits (recipe 2 in docs/implementation-plan.md). Needs wget and unzip.
# Safe to rerun: wget -c resumes partial files, and audio.zip is only unpacked once.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p tacos && cd tacos

for f in metadata.csv annotations_strong.csv annotations_weak.csv development_split.csv test_split.csv; do
  wget -c "https://zenodo.org/records/15379789/files/${f}"
done
for split in development validation evaluation; do
  wget -c "https://zenodo.org/records/4783391/files/clotho_metadata_${split}.csv"
done
if [ "$(ls -- *.mp3 2>/dev/null | wc -l)" -lt 12358 ]; then  # audio.zip unpacks its mp3s right here
  wget -c "https://zenodo.org/records/15379789/files/audio.zip"
  unzip -q -o audio.zip
  rm audio.zip
fi

echo "Files:"; ls
for f in *.csv; do echo "== $f ($(wc -l < "$f") lines)"; head -3 "$f"; done
echo "Audio files: $(ls -- *.mp3 | wc -l)"
