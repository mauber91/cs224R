# Cost-Aware Contextual Bandit Routing for Code Generation

CS224R final project — Mauricio Berlanga.

**Research log:** [`docs/research_log.md`](docs/research_log.md) — findings, hypotheses, fixes (update after each experiment).

Research design documents:

- [`docs/prompt_router_from_scratch_plan.md`](docs/prompt_router_from_scratch_plan.md): clean-slate plan for the original prompt-only local-versus-flagship router.
- [`docs/hybrid_code_router_plan.md`](docs/hybrid_code_router_plan.md): two-stage prompt router plus verifier-aware escalation system.

The benchmark-neutral Stage 1 outcome dataset can be smoke-tested entirely
from cached artifacts:

```bash
HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 \
  uv run python scripts/27_export_model_outcomes.py
```

See `data/model_outcomes/mbpp_cached_smoke/manifest.json` for split counts,
provenance status, and artifact checksums.

## Prospective publication study (v2)

The stronger, publication-oriented study is specified in
[`docs/research_protocol_v2.md`](docs/research_protocol_v2.md). Its
machine-readable configuration is
[`experiments/research_v2/manifest.json`](experiments/research_v2/manifest.json).
The manifest is intentionally marked `draft`; definitive collection must not
begin until every `TBD_BEFORE_FREEZE` value is resolved and the status is
changed to `frozen`.

Validate the draft and dry-run its deterministic verifier allocations:

```bash
uv run python scripts/22_validate_research_v2.py
```

Before any definitive collection, require the stronger frozen-manifest gate:

```bash
uv run python scripts/22_validate_research_v2.py --require-frozen
```

The first implemented v2 component lives in
[`routing/verifier_conditions.py`](routing/verifier_conditions.py). It supports
held-out-safe verifier budgets and reproducible false-positive,
false-negative, and missing-feedback ablations without new model calls.

Rescore a bounded, two-local-model sample from the existing generation cache:

```bash
HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 \
  uv run python scripts/23_rescore_research_v2.py \
  --limit-tasks 50 \
  --model Qwen/Qwen2.5-Coder-7B-Instruct \
  --model Qwen/Qwen3.5-9B
```

This is an infrastructure smoke, not a paper result. It uses one cached
generation per task and MBPP's small assertion set. The v2 scorer holds one
deterministically selected evaluation assertion fixed across every verifier
condition, preventing verifier coverage from changing the outcome measure.

Fresh v2 generations use a full SHA-256 cache identity over benchmark and
model revisions, task, prompt, generation configuration, replicate, and seed.
The collection command is intentionally freeze-gated and bounded to at most 50
MBPP infrastructure-smoke tasks:

```bash
# Refuses to contact a model while the manifest is still a draft.
uv run python scripts/24_collect_research_v2_smoke.py --limit-tasks 30 --resume

# After freeze, explicitly opt into the strong cloud arm and its spend.
uv run python scripts/24_collect_research_v2_smoke.py \
  --limit-tasks 30 --arm cheap --arm strong --allow-cloud-spend --resume
```

The collector passes the frozen temperature, `top_p`, output-token limit, and
seed to both local and OpenAI-compatible cloud endpoints. These outputs remain
marked as discarded infrastructure smoke data and cannot enter paper analyses.

Prepare the pinned LiveCodeBench primary task set before inference:

```bash
# Small schema/download-path smoke; these artifacts are not frozen.
uv run python scripts/25_prepare_livecodebench.py --limit 3

# Full 443-row eligibility ledger and release-safe task manifest.
uv run python scripts/25_prepare_livecodebench.py
```

The adapter loads pinned official JSONL files without executing remote dataset
code. Public tests become verifier candidates; private test contents stay in
memory for evaluation while emitted task manifests contain only their stable
SHA-256 identities.

Adapter-to-evaluator parity uses a reviewed reference fixture only; the
official evaluator is not a security sandbox:

```bash
git clone https://github.com/LiveCodeBench/LiveCodeBench /tmp/LiveCodeBench
git -C /tmp/LiveCodeBench checkout 28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24
uv run python scripts/26_verify_livecodebench_parity.py \
  --official-repo /tmp/LiveCodeBench --execute-trusted-reference
```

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

## Reproduce and verify

Run the unit tests from the locked development environment:

```bash
uv sync --group dev
uv run pytest -q
```

The final paper and its derived analysis artifacts live in `final_report/`.
Rebuild the final analysis from the cached local artifacts, then compile the paper:

```bash
uv run python scripts/20_final_report_analyses.py
cd final_report
pdflatex final.tex
bibtex final
pdflatex final.tex
pdflatex final.tex
```

Raw generations and large result CSVs are intentionally gitignored. A full
rerun therefore requires the corresponding `data/` and `results/` artifacts,
or fresh model collection using the pipeline below.

## Collection pipeline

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

# Leakage-safe verifier-aware analysis from cached generations
HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 \
  uv run python scripts/04_rescore_visible_hidden.py

# 4. Milestone report PDF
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
| `report/` | Milestone LaTeX |
| `final_report/` | Final paper, figures, and report tables |

## Expanded final-project direction

See [`docs/expanded_project_plan.md`](docs/expanded_project_plan.md) for the
verifier-aware multi-tier routing roadmap. The first cached-data extensions are:

```bash
# Logistic oracle-imitation router across the registered lambda grid
uv run python scripts/03_supervised_router.py \
  --input data/mbpp_routing_qwen.csv \
  --cheap-arm 7b

# Visible verifier test separated from held-out MBPP assertions
HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 \
  uv run python scripts/04_rescore_visible_hidden.py

# Cached three-arm oracle: local 7B, local 9B, API
uv run python scripts/05_multiarm_oracle.py

# Small nonlinear prompt-only baseline, five seeds
uv run python scripts/06_supervised_mlp_router.py

# Learned three-arm prompt-only router, five seeds
uv run python scripts/07_supervised_multiarm_mlp_router.py

# Student-authored prompt-only REINFORCE router, five seeds
uv run python scripts/10_reinforce_router_student.py

# Export leakage-safe semantic-router data and fine-tune the 149M primary router
uv run python scripts/08_export_router_dataset.py --mode verifier-binary
uv run python scripts/09_train_modernbert_router.py \
  --dataset-dir data/router_datasets/verifier-binary/lambda_0p5

# Full ModernBERT sweep (local GPU; use Modal for production runs)
uv run python scripts/sweep_modernbert_router.py --export-datasets --modes verifier-binary

# Primary small-LM router: Qwen3.5-0.8B LoRA SFT
uv run python scripts/11_train_qwen_router.py \
  --dataset-dir data/router_datasets/verifier-binary/lambda_0p5
modal run cloud/modal_train_qwen_router.py
modal run --detach cloud/modal_train_qwen_router.py --run-smoke-sweep
modal run --detach cloud/modal_train_qwen_router.py --run-multiseed-sweep
modal run --detach cloud/modal_train_qwen_router.py --run-frontier-sweep
modal run --detach cloud/modal_train_qwen_router.py --run-lambda-0p125-multiseed-sweep
modal run --detach cloud/modal_train_qwen_router.py --run-reinforce-smoke
modal run --detach cloud/modal_train_qwen_router.py --run-corrected-sft-reevaluation
modal run --detach cloud/modal_train_qwen_router.py --run-reinforce-multiseed-sweep
modal run --detach cloud/modal_train_qwen_router.py --run-reinforce-ablation-sweep
modal run --detach cloud/modal_train_qwen_router.py --spawn-reinforce-ablation-sweep

# Collect downloaded Qwen metrics artifacts into a report-ready CSV
uv run python scripts/12_collect_qwen_router_metrics.py \
  --artifact-root /tmp/cs224r-qwen-multiseed/verifier-binary
uv run python scripts/16_collect_qwen_reinforce_metrics.py \
  --artifact-root /tmp/cs224r-qwen-reinforce-multiseed
uv run python scripts/16_collect_qwen_reinforce_metrics.py \
  --artifact-root /tmp/cs224r-qwen-reinforce-ablations \
  --output results/qwen_reinforce_ablations.csv
uv run python scripts/13_plot_qwen_router_pareto.py

# Pinned Modal L40S; persists model artifacts to cs224r-routing-artifacts
# Use --detach so the job keeps running if you close the laptop or terminal
modal run --detach cloud/modal_train_modernbert.py
modal run --detach cloud/modal_train_modernbert.py --sweep-all
modal run --detach cloud/modal_train_modernbert.py --spawn-sweep-all
modal run --detach cloud/modal_train_qwen_router.py
uv run python scripts/17_collect_modernbert_metrics.py \
  --artifact-root /tmp/cs224r-modernbert-verifier \
  --output results/modernbert_router.csv

# Modal GPU smoke test and EvalPlus integration notes
modal run cloud/modal_gpu_smoke.py
modal run --detach cloud/modal_evalplus_generalization.py --spawn
```

Generated outputs:

- `results/supervised_router.csv`
- `data/mbpp_visible_hidden_qwen.csv`
- `results/cheap_then_escalate.csv`
- `results/multiarm_oracle.csv`
- `results/supervised_mlp_router.csv`
- `results/supervised_multiarm_mlp_router.csv`
- `results/modernbert_router.csv`
- `results/qwen_router.csv`
- `results/qwen_reinforce_router.csv`

See [`docs/evalplus_modal.md`](docs/evalplus_modal.md) before spending Modal
credits or adding EvalPlus+ benchmark data.
