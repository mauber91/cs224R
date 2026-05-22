#!/usr/bin/env bash
# Full matrix: both DGX locals (7B :8000, 9B :8001) + all four OpenRouter presets.
#
# Outputs:
#   data/generations_all.jsonl   (shared cache, --resume)
#   data/mbpp_routing_deepseek.csv
#   data/mbpp_routing_qwen.csv
#   data/mbpp_routing_claude.csv
#   data/mbpp_routing_gpt.csv
#
# Usage:
#   ./scripts/collect_all_models.sh
#   ./scripts/collect_all_models.sh --limit 20   # smoke test

set -euo pipefail
cd "$(dirname "$0")/.."

LOG="${LOG:-data/collect_all_models.log}"
mkdir -p data

echo "Starting full collection at $(date). Log: $LOG"
echo "Locals: 7B + 9B | Expensive: deepseek, qwen, claude, gpt"

exec caffeinate -dims \
  uv run python scripts/01_collect.py \
    --split all \
    --temperature 0.0 \
    --seed 0 \
    --local both \
    --all-expensive \
    --resume \
    "$@" \
  2>&1 | tee -a "$LOG"
