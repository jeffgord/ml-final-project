#!/usr/bin/env bash
# Pretrained Iter3 checkpoint from a pinned mirror of the Microsoft release.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p pretrained
file=pretrained/BEATs_iter3.pt
digest=8d1b234032a9ccff353612dc6c20982346dc2968b205b79d97303eb5e77bfb34
verify() {
  local actual
  if command -v shasum >/dev/null; then
    actual=$(shasum -a 256 "$1")
  else
    actual=$(sha256sum "$1")
  fi
  [[ ${actual%% *} == "$digest" ]]
}
if [[ -f "$file" ]] && verify "$file"; then exit 0; fi
tmp=$(mktemp "$file.XXXXXX")
trap 'rm -f "$tmp"' EXIT
curl --fail --location --retry 3 --output "$tmp" \
  https://huggingface.co/lpepino/beats_ckpts/resolve/5b53b0404df452a3a607d7e67687227730e5bad1/BEATs_iter3.pt
verify "$tmp"
mv "$tmp" "$file"
