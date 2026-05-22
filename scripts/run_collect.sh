#!/usr/bin/env bash
# Run full MBPP collection without Mac sleep interrupting the job.
#
# Usage:
#   ./scripts/run_collect.sh                    # both locals (7B+9B) + OPENROUTER_MODEL
#   ./scripts/run_collect.sh --all-expensive      # locals once + 4 CSVs (deepseek,qwen,claude,gpt)
#   ./scripts/run_collect.sh --local-only       # DGX only, no OpenRouter
#   EXPENSIVE_PRESET=gpt ./scripts/run_collect.sh
#   ./scripts/run_collect.sh --expensive-preset claude
#
# Logs: data/collect_<preset>.log

set -euo pipefail
cd "$(dirname "$0")/.."

PRESET="${EXPENSIVE_PRESET:-}"
EXTRA_ARGS=("$@")
if [[ -n "$PRESET" ]]; then
  EXTRA_ARGS=(--expensive-preset "$PRESET" "${EXTRA_ARGS[@]}")
fi

TAG="${PRESET:-default}"
LOG="${LOG:-data/collect_${TAG}.log}"
mkdir -p data

echo "Starting collection at $(date). Log: $LOG"
if [[ -n "$PRESET" ]]; then
  echo "Expensive preset: $PRESET"
fi
echo "Preventing sleep until this job finishes (plug in power)."

exec caffeinate -dims \
  uv run python scripts/01_collect.py \
    --split all \
    --temperature 0.0 \
    --resume \
    "${EXTRA_ARGS[@]}" \
  2>&1 | tee -a "$LOG"
