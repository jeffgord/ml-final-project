#!/usr/bin/env bash
# Follows the log of the most recently started job:  slurm/latest.sh
cd "$(dirname "$0")/.."
latest=$(ls -t logs/*.out 2>/dev/null | head -1)
[ -n "$latest" ] || { echo "no logs in logs/ yet"; exit 1; }
echo "==> $latest"
tail -f "$latest"
