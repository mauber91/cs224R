# Cost-Aware Contextual Bandit Routing for Code Generation

CS224R final project — Mauricio Berlanga.

**Research log:** [`docs/research_log.md`](docs/research_log.md) — findings, hypotheses, fixes (update after each experiment).

## Environment (uv)

```bash
cd milestone
uv sync
cp .env.example .env   # HF_TOKEN, OPENROUTER_*, DGX URLs below
```

**DGX Spark (Tailscale `gx10` or `100.82.97.34`):**
| Port | Model | Role |
|------|-------|------|
| `:8000/v1` | `Qwen/Qwen2.5-Coder-7B-Instruct` | cheap |
| `:8001/v1` | `Qwen/Qwen3.5-9B` | mid (optional, multi-action later) |

```bash
source .venv/bin/activate
```

## MBPP dataset

```python
from routing import load_mbpp_sanitized
tasks = load_mbpp_sanitized(split="all")  # 427 tasks
```

## Milestone pipeline

```bash
# List OpenRouter expensive presets from .env
uv run python scripts/01_collect.py --list-expensive-presets

# 1. Sanity checks
uv run python scripts/smoke_mbpp.py
uv run python scripts/smoke_executor.py --limit 10
uv run python scripts/smoke_model_client.py --cheap --mid
uv run python scripts/smoke_model_client.py --expensive --expensive-preset gpt

# Compare all four expensive models on 20 tasks (quick)
uv run python scripts/compare_expensive_models.py --limit 20

# 2. Collect real generations (DGX + OpenRouter)
uv run python scripts/01_collect.py --split all --temperature 0.0 --resume --expensive-preset gpt
# or: EXPENSIVE_PRESET=claude ./scripts/run_collect.sh
# writes data/mbpp_routing_<preset>.csv and data/generations_<preset>.jsonl

# Fallback: pipeline validation without APIs
uv run python scripts/build_validation_dataset.py

# 3. Baselines + figures
uv run python scripts/02_baselines.py
uv run python scripts/03_supervised_router.py --lambda 0.5

# 4. Report PDF
cd report && pdflatex milestone.tex
```

Outputs: `data/mbpp_routing_*.csv`, `data/generations_*.jsonl`, `data/token_ledger.csv`, `results/baselines.csv`, `results/pareto.pdf`, `report/milestone.pdf`.

```bash
# Token totals + estimated USD (set PRICE_* in .env first)
uv run python scripts/summarize_tokens.py
```

## Layout

| Path | Purpose |
|------|---------|
| `routing/` | MBPP loader, executor, models, policies, metrics, plotting |
| `scripts/` | Collection, baselines, smoke tests |
| `data/` | Generated datasets (gitignored CSV/JSONL) |
| `results/` | Figures and metric tables |
| `report/` | Milestone / final LaTeX |
