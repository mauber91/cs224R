#!/usr/bin/env bash
# Run full MBPP collection without Mac sleep interrupting the job.
# Usage: ./scripts/run_collect.sh
# Logs: data/collect.log

set -euo pipefail
cd "$(dirname "$0")/.."

LOG="${LOG:-data/collect.log}"
mkdir -p data

echo "Starting collection at $(date). Log: $LOG"
echo "Preventing sleep until this job finishes (plug in power)."

# -d: display sleep off, -i: idle sleep off, -m: disk sleep off, -s: system sleep off
exec caffeinate -dims \
  uv run python scripts/01_collect.py \
    --split all \
    --temperature 0.0 \
    --resume \
  2>&1 | tee -a "$LOG"
