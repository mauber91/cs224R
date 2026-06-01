# CS224R Milestone Dashboard

Interactive React dashboard for cost-aware bandit routing experiment data (MBPP sanitized, 427 tasks).

## Quick start

```bash
cd webapp
npm install
npm run prepare-data   # copies CSV/JSON from ../data and ../results
npm run dev            # http://localhost:5173
```

## Pages

| Route | Content |
|-------|---------|
| `/` | KPI overview and key findings |
| `/models` | Pass rates, token/cost charts, pricing table |
| `/baselines` | Interactive Pareto, regret vs λ, score-gap histogram |
| `/tasks` | AG Grid task table (virtualized) + code detail drawer |
| `/audit` | Empty-code audit, token cap findings |

## Data pipeline

`npm run prepare-data` runs [`../scripts/build_webapp_data.py`](../scripts/build_webapp_data.py), which:

- Copies `data/mbpp_routing_*.csv`, `results/baselines*.csv`, `data/token_ledger.csv`
- Builds `public/data/generations_summary.json` from `generations_all.jsonl`
- Writes `public/data/manifest.json` (λ grid, model metadata, pricing)

Re-run after updating experiment CSVs or re-running `02_baselines.py`.

## Stack

- Vite + React + TypeScript
- Tailwind CSS v4
- Plotly (interactive charts)
- TanStack Table (unused legacy `DataTable`; Tasks uses AG Grid)
- AG Grid Community (Tasks page — row virtualization, quick filter)
- Client-side oracle/baseline recompute in `src/lib/routing.ts` (parity with Python)

## Tests

```bash
npm test
```

## Build

```bash
npm run build
npm run preview
```

Static output in `dist/` — no API keys required (read-only local data).
