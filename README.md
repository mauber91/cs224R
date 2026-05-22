# Cost-Aware Contextual Bandit Routing for Code Generation

CS224R final project — Mauricio Berlanga.

## Environment (uv)

```bash
cd milestone
uv sync
source .venv/bin/activate   # or: uv run python scripts/...
```

Copy API keys:

```bash
cp .env.example .env
# edit .env — never commit .env
```

## Layout

| Path | Purpose |
|------|---------|
| `routing/` | Core library (MBPP, executor, models, policies) |
| `scripts/` | Collection and evaluation scripts |
| `data/` | Generated datasets (gitignored CSV/JSONL) |
| `results/` | Figures and metric tables |
| `report/` | Milestone / final LaTeX |
