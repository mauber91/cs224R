# OpenRouter API Run Log

Chronological record of every OpenRouter API call campaign for the CS224R
cost-aware routing project. Dollar costs come from `data/token_ledger.csv` and
`data/generations_all.jsonl` (priced via `.env.example` rates). Where calls were
not ledgered, costs are **estimated** from token rates and task counts.

## Totals

| Category | API calls | Cost (USD) | Notes |
|----------|----------:|-----------:|-------|
| MBPP full matrix (4 presets × 427 tasks) | 1,708 | **$6.88** | Canonical routing cache |
| EvalPlus / Sonnet 4.6 strong arm (full) | 164 | **$0.75** | HumanEval+ + MBPP+ |
| Expensive-preset smoke (30 tasks × 4 models) | ~120 | **~$0.48** | Not in ledger; estimated |
| v0 DeepSeek collection (superseded) | ~427 | **~$0.22** | Pre-fix pipeline; not in final cache |
| EvalPlus Sonnet smoke (`--limit 2`) | 4 | **~$0.01** | Negligible |
| Connectivity smokes | <10 | **~$0.00** | `smoke_model_client.py` |
| **Grand total (OpenRouter)** | | **~$8.34** | |

### Spend by model (MBPP matrix + EvalPlus Sonnet)

| Model | Preset | MBPP cost | EvalPlus Sonnet | Combined |
|-------|--------|----------:|----------------:|---------:|
| `anthropic/claude-sonnet-4.6` | `claude` | $0.53 | $0.75 | **$1.28** |
| `deepseek/deepseek-v4-pro` | `deepseek` | $0.22 | — | $0.22 |
| `openai/gpt-5.3-codex` | `gpt` | $1.59 | — | $1.59 |
| `qwen/qwen3.7-max` | `qwen` | $4.54 | — | $4.54 |

Qwen3.7-Max dominates MBPP API spend because of very long completions
(587k output tokens vs. 25k for Claude on the same 427 tasks).

## Pricing reference

From [`.env.example`](../.env.example) (OpenRouter list prices, 2026-05-23):

| Preset | Model | Input ($/1M) | Output ($/1M) |
|--------|-------|-------------:|----------------:|
| `claude` | `anthropic/claude-sonnet-4.6` | $3.00 | $15.00 |
| `deepseek` | `deepseek/deepseek-v4-pro` | $0.435 | $0.87 |
| `gpt` | `openai/gpt-5.3-codex` | $1.75 | $14.00 |
| `qwen` | `qwen/qwen3.7-max` | $2.50 | $7.50 |

Costs are computed by `routing/token_usage.py` and appended to
`data/token_ledger.csv` after each `01_collect.py` preset pass.

## How runs are tracked

| Script | Ledger? | Output |
|--------|---------|--------|
| `scripts/01_collect.py` | Yes | `data/generations_all.jsonl`, `data/mbpp_routing_{preset}.csv` |
| `scripts/compare_expensive_models.py` | No | stdout pass rates only |
| `scripts/18_evalplus_generalization.py` | No | `results/evalplus_*` + Modal volume artifacts |
| `scripts/smoke_model_client.py` | No | connectivity check |

OpenRouter endpoint: `https://openrouter.ai/api/v1` (see `OPENROUTER_BASE_URL`).

---

## 2026-05-22 — v0 collection and pipeline debugging

### v0 full-matrix attempt — DeepSeek expensive arm ([001](research_log.md#001-low-pass-rates-and-expensive--cheap))

| Field | Value |
|-------|-------|
| **Command** | `uv run python scripts/01_collect.py` (early pipeline, pre-fix) |
| **Model** | `deepseek/deepseek-v4-pro` |
| **Tasks** | 427 MBPP-sanitized |
| **Duration** | Unknown (superseded before final ledger) |
| **Cost** | **~$0.22** estimated (same token profile as final DeepSeek pass) |
| **Reason** | Initial cheap-vs-expensive data collection |
| **Result** | **Failed assumption**: expensive pass rate ~6.4% ≤ cheap ~7.7%. Root cause was pipeline bugs (fence extraction, truncation, prompt), not model capability. Data in `generations_v0.jsonl` (no longer in repo). |

### Expensive preset smoke — 30-task head-to-head ([004](research_log.md#004-expensive-preset-smoke-n30))

| Field | Value |
|-------|-------|
| **Command** | `uv run python scripts/compare_expensive_models.py --limit 30` |
| **Models** | All four presets (`deepseek`, `qwen`, `claude`, `gpt`) |
| **API calls** | ~120 (30 tasks × 4 models) |
| **Duration** | ~5–10 min estimated (sequential, no ledger) |
| **Cost** | **~$0.48** estimated |
| **Reason** | Validate prompt/extraction/`max_tokens` fixes before paying for full 427×4 matrix |
| **Result** | Pass@1 (30 tasks): Qwen **96.7%**, GPT **93.3%**, Claude **90.0%**, DeepSeek **70.0%**. Justified full collection; preferred Qwen/GPT as expensive arms for routing |

**Per-model smoke cost estimate** (30/427 × full-pass cost):

| Preset | Est. cost |
|--------|----------:|
| `claude` | $0.04 |
| `deepseek` | $0.02 |
| `gpt` | $0.11 |
| `qwen` | $0.32 |

---

## 2026-05-23 — Full MBPP six-model matrix

Single caffeinated run via `./scripts/collect_all_models.sh` ([003](research_log.md#003-six-model-collection-matrix), [006](research_log.md#006-full-run-early-results-claude)):

```bash
./scripts/collect_all_models.sh --resume
# ≡ uv run python scripts/01_collect.py --split all --local both --all-expensive --resume
```

Locals (7B + 9B on DGX vLLM) ran once; each OpenRouter preset added 427 new
expensive completions to the shared `data/generations_all.jsonl` cache.

### Claude Sonnet 4.6 — expensive pass

| Field | Value |
|-------|-------|
| **Run ID** | `20260523T013032Z_claude` |
| **Command** | `--expensive-preset claude` (within `--all-expensive`) |
| **API calls** | 427 |
| **Tokens** | 52,422 in / 24,685 out |
| **Duration** | **~12 min** (~1.7 s/task per [006](research_log.md#006-full-run-early-results-claude)) |
| **Cost** | **$0.53** |
| **Reason** | First expensive preset in full matrix; primary report strong arm |
| **Result** | Pass@all **91.1%**, mean score **0.940** on held-out MBPP tests |

### DeepSeek V4 Pro — expensive pass

| Field | Value |
|-------|-------|
| **Run ID** | `20260523T030240Z_deepseek` |
| **Completed** | 2026-05-23 03:02 UTC |
| **API calls** | 427 |
| **Tokens** | 49,822 in / 229,800 out |
| **Duration** | **~92 min** (03:02 − 01:30 UTC vs. prior preset) |
| **Cost** | **$0.22** |
| **Reason** | Cheapest OpenRouter preset; baseline for cost-sensitive routing |
| **Result** | Pass@all **65.8%** — weakest expensive arm; 90 empty completions noted in [007](research_log.md#007-expensive-max_tokens-truncation-audit) |

### GPT-5.3 Codex — expensive pass

| Field | Value |
|-------|-------|
| **Run ID** | `20260523T033802Z_gpt` |
| **Completed** | 2026-05-23 03:38 UTC |
| **API calls** | 427 |
| **Tokens** | 49,754 in / 107,599 out |
| **Duration** | **~36 min** |
| **Cost** | **$1.59** |
| **Reason** | Mid-tier expensive arm for preset comparison |
| **Result** | Pass@all **94.1%**; 4 tasks returned empty 2048-token completions (tasks 430, 229, 802, 617) |

### Qwen3.7 Max — expensive pass

| Field | Value |
|-------|-------|
| **Run ID** | `20260523T051546Z_qwen` |
| **Completed** | 2026-05-23 05:15 UTC |
| **API calls** | 427 |
| **Tokens** | 53,820 in / 587,624 out |
| **Duration** | **~98 min** (slowest preset; verbose outputs) |
| **Cost** | **$4.54** |
| **Reason** | Highest-quality expensive arm on MBPP slice |
| **Result** | Pass@all **95.6%**, mean score **0.979**; 0 empty responses despite very high billed output tokens |

### Full matrix summary

| Preset | Pass@all | Mean score | Cost | Wall time | $/task |
|--------|---------:|-----------:|-----:|----------:|-------:|
| `qwen` | 95.6% | 0.979 | $4.54 | ~98 min | $0.011 |
| `gpt` | 94.1% | 0.964 | $1.59 | ~36 min | $0.004 |
| `claude` | 91.1% | 0.940 | $0.53 | ~12 min | $0.001 |
| `deepseek` | 65.8% | 0.682 | $0.22 | ~92 min* | $0.001 |

\*DeepSeek wall time inflated by long outputs and occasional slow responses; not throughput-limited by OpenRouter rate limits in logs.

**Outputs:** `data/mbpp_routing_{claude,deepseek,gpt,qwen}.csv`, shared
`data/generations_all.jsonl` (2,562 records = 427 × 6 arms).

Downstream routing experiments use these **cached** completions — learned routers
and baselines do not make additional OpenRouter calls at evaluation time.

---

## 2026-06-03 — EvalPlus generalization (Sonnet 4.6 strong arm)

GPU Modal job `ap-VxPJTShbpaZX3jbWk5HAXq` generated cheap 7B + 14B completions.
The Sonnet follow-up reuses cheap 7B records and calls OpenRouter only for the
**strong** arm ([029](research_log.md#029-evalplus-with-sonnet-46-as-the-strong-arm)).

### Sonnet smoke — 2 tasks per dataset

| Field | Value |
|-------|-------|
| **Command** | `modal run --detach cloud/modal_evalplus_generalization.py --cpu --spawn --limit 2 --strong-backend openrouter --strong-openrouter-preset claude ...` |
| **API calls** | 4 (2 HumanEval+ + 2 MBPP+) |
| **Duration** | <1 min |
| **Cost** | **~$0.01** estimated |
| **Reason** | Validate OpenRouter path, `python-dotenv`, and HumanEval indentation fix |
| **Result** | `smoke_limit2_v3` passed end-to-end |

### Sonnet full — HumanEval+ and MBPP+

| Field | Value |
|-------|-------|
| **Command** | `modal run --detach cloud/modal_evalplus_generalization.py --cpu --spawn --output-slug qwen25coder_7b_vs_sonnet46 --strong-backend openrouter --strong-openrouter-preset claude --cheap-records-slug qwen25coder_7b_vs_14b --strong-max-tokens 1024` |
| **Modal app** | `ap-8nMpPcoMFz0ubXNOGuID1H` |
| **API calls** | 164 (greedy, one completion per EvalPlus task) |
| **Duration** | ~10–20 min estimated (CPU Modal orchestration + API latency) |
| **Cost** | **$0.7485** |
| **Reason** | Realistic premium strong arm for generalization story (replaces weak 14B) |
| **Result** | Cheap-then-escalate matches always-Sonnet on HumanEval+ (**0.915**) at **19%** normalized API cost; MBPP+ **0.825** vs always-Sonnet **0.823** at **23%** cost |

**Token breakdown** (Sonnet 4.6 strong-arm generations only):

| Dataset | Prompt tokens | Completion tokens | API cost |
|---------|-------------:|------------------:|---------:|
| HumanEval+ | 35,932 | 13,106 | $0.3044 |
| MBPP+ | 47,309 | 20,146 | $0.4441 |
| **Total** | **83,241** | **33,252** | **$0.7485** |

**Local artifacts:** `results/evalplus_sonnet46_generalization.json`,
`results/evalplus_sonnet46_humaneval_routing_rows.csv`,
`results/evalplus_sonnet46_mbpp_routing_rows.csv`.

The learned Qwen EvalPlus evaluation ([030](research_log.md#030-learned-qwen-router-on-evalplus--sonnet-46))
and five-seed ensemble ([031](research_log.md#031-five-seed-qwen-ensemble-vs-cheap-then-escalate))
score **cached** Sonnet rows — no additional OpenRouter spend.

---

## Negligible / non-ledgered calls

| When | Command | Purpose | Est. cost |
|------|---------|---------|----------|
| 2026-05-22+ | `uv run python scripts/smoke_model_client.py --expensive` | API connectivity check | <$0.01 |
| 2026-05-22 | `uv run python scripts/01_collect.py --limit 20 --expensive-preset deepseek` | Documented smoke; may not have been executed | ~$0.01 if run |
| Ongoing | OpenRouter preset listing / config probes | Development | <$0.01 |

---

## Quick reference — all ledgered MBPP runs

| Completed (UTC) | Run ID | Preset | Calls | In / out tokens | Cost | Duration |
|-----------------|--------|--------|------:|-----------------|-----:|----------|
| 2026-05-23 01:30 | `20260523T013032Z_claude` | `claude` | 427 | 52.4k / 24.7k | $0.53 | ~12 min |
| 2026-05-23 03:02 | `20260523T030240Z_deepseek` | `deepseek` | 427 | 49.8k / 229.8k | $0.22 | ~92 min |
| 2026-05-23 03:38 | `20260523T033802Z_gpt` | `gpt` | 427 | 49.8k / 107.6k | $1.59 | ~36 min |
| 2026-05-23 05:15 | `20260523T051546Z_qwen` | `qwen` | 427 | 53.8k / 587.6k | $4.54 | ~98 min |

---

## Relationship to Modal spend

OpenRouter API costs are **separate** from Modal GPU/CPU billing documented in
[`modal_run_log.md`](modal_run_log.md). The EvalPlus Sonnet collection used a
**CPU Modal** wrapper (`--cpu`) to orchestrate OpenRouter calls; Modal charged
~$0.01 for that job while OpenRouter charged $0.75 for the tokens.

Combined project inference spend (approximate):

| Provider | Amount |
|----------|-------:|
| Modal | $6.93 |
| OpenRouter | ~$8.34 |
| **Total** | **~$15.27** |

---

## Regenerating this log

```bash
# MBPP matrix costs from shared generation cache
python3 -c "
import json
from pathlib import Path
PRICES = {
    'anthropic/claude-sonnet-4.6': (3, 15),
    'deepseek/deepseek-v4-pro': (0.435, 0.87),
    'openai/gpt-5.3-codex': (1.75, 14),
    'qwen/qwen3.7-max': (2.5, 7.5),
}
for line in Path('data/generations_all.jsonl').open():
    r = json.loads(line)
    ...
"

# Token ledger summary
uv run python scripts/summarize_tokens.py

# Research narrative
# docs/research_log.md entries 001–007, 029–031
```
