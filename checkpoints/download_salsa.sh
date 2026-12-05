#!/usr/bin/env bash
# Downloads salsa's released checkpoint to checkpoints/passt_roberta.ckpt (same files as
# references/salsa/scripts/download_checkpoint.sh: 5 parts joined into one). Safe to rerun.
set -euo pipefail
cd "$(dirname "$0")"
[ -f passt_roberta.ckpt ] && { echo "checkpoints/passt_roberta.ckpt already exists"; exit 0; }

wget -nc https://cloud.cp.jku.at/index.php/s/pMWRbJzXqFPPzgD/download/passt_roberta.1.ckpt
wget -nc https://cloud.cp.jku.at/index.php/s/aMDLmLTZH4jCHwq/download/passt_roberta.2.ckpt
wget -nc https://cloud.cp.jku.at/index.php/s/3kKiQJFk45R7S5k/download/passt_roberta.3.ckpt
wget -nc https://cloud.cp.jku.at/index.php/s/ijLwzPAQrqKRf5P/download/passt_roberta.4.ckpt
wget -nc https://cloud.cp.jku.at/index.php/s/Np4A5nobAkaSGpY/download/passt_roberta.5.ckpt
cat passt_roberta.[1-5].ckpt > passt_roberta.ckpt
rm passt_roberta.[1-5].ckpt
