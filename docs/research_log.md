# Research Log — Cost-Aware Bandit Routing for Code Generation

Chronological ledger of findings, hypotheses, fixes, and outcomes.  
Use this for the milestone/final report (methods pitfalls, ablations) and to avoid re-discovering the same issues.

**Format:** Each entry is dated, tagged, and has **Observation → Hypothesis → Action → Outcome** (outcome filled when known).

**Why Markdown (not a notebook)?**
- Diffs cleanly in git; reads well in the IDE and on Gradescope.
- Narrative + tables fit a “lab notebook” without mixing one-off cells.
- Analysis notebooks can still be added later under `notebooks/` for plots; this file stays the source of truth for *decisions*.

---

## Index

| ID | Date | Topic | Status |
|----|------|-------|--------|
| [001](#001-low-pass-rates-and-expensive--cheap) | 2026-05-22 | Low pass rates; expensive ≤ cheap | Superseded by 004–006 (v0 only) |
| [002](#002-token-usage-ledger) | 2026-05-22 | Token / cost tracking per run | Implemented |
| [003](#003-six-model-collection-matrix) | 2026-05-22 | 2 local + 4 OpenRouter CSVs | Done |
| [004](#004-expensive-preset-smoke-n30) | 2026-05-22 | OpenRouter head-to-head (30 tasks) | Done |
| [005](#005-dgx-vllm-dual-serve-tuning) | 2026-05-22 | vLLM + client tuning for 7B/9B | Deployed; locals complete |
| [006](#006-full-run-early-results-claude) | 2026-05-23 | Full matrix pass rates | Done (4 CSVs) |
| [007](#007-expensive-max_tokens-truncation-audit) | 2026-05-23 | `EXPENSIVE_MAX_TOKENS=2048` skew check | Done — cap not material for Claude/GPT |
| [008](#008-verifier-aware-cheap-first-routing-on-cached-mbpp-completions) | 2026-05-31 | Cheap-then-escalate baseline | Done |
| [009](#009-prompt-only-logistic-oracle-imitation-remains-weak-after-calibration) | 2026-05-31 | Logistic oracle imitation | Done — weak |
| [010](#010-cached-three-arm-oracle-validates-a-local-mid-tier) | 2026-05-31 | Three-arm oracle + mid-tier | Done |
| [011](#011-small-nonlinear-prompt-router-does-not-close-the-verifier-gap) | 2026-05-31 | Nonlinear prompt MLP | Done — gap remains |
| [012](#012-naive-three-arm-prompt-routing-underperforms-binary-calibration) | 2026-05-31 | Three-arm prompt routing | Done — underperforms binary |
| [013](#013-a-149m-verifier-aware-semantic-router-is-viable) | 2026-05-31 | ModernBERT semantic router | Promising (n=1 seed) |
| [014](#014-qwen35-08b-is-the-primary-small-lm-router-target) | 2026-05-31 | Qwen3.5-0.8B LoRA router target | Decision recorded |
| [015](#015-prompt-only-reinforce-collapses-to-always-cheap) | 2026-05-31 | Minimal REINFORCE @ λ=0.5 | Done — collapses to always-cheap |
| [016](#016-reinforce-hardening-and-qwen35-lora-preflight) | 2026-06-01 | REINFORCE hardening + Qwen preflight | Done |
| [017](#017-first-detached-qwen35-08b-lora-router-smoke-run) | 2026-06-01 | First detached Qwen LoRA run | Done |
| [018](#018-detached-qwen35-08b-lambda-smoke-sweep) | 2026-06-01 | Qwen lambda smoke sweep | Done — transition identified |
| [019](#019-detached-qwen35-08b-multi-seed-expansion) | 2026-06-01 | Qwen multi-seed expansion | Done — seed variance measured |
| [020](#020-detached-qwen35-08b-frontier-refinement) | 2026-06-01 | Qwen frontier refinement | Done — transition narrowed |
| [021](#021-held-out-qwen-pareto-figure) | 2026-06-02 | Held-out Qwen Pareto figure | Superseded by 023 |
| [022](#022-detached-qwen35-08b-lambda-0125-expansion) | 2026-06-02 | Qwen lambda-0.125 expansion | Superseded by 023 |
| [023](#023-qwen-right-padding-scoring-bug-and-reinforce-preflight) | 2026-06-02 | Qwen scoring fix + REINFORCE smoke | Done |
| [024](#024-detached-qwen-reinforce-multi-seed-expansion) | 2026-06-02 | Qwen REINFORCE multi-seed expansion | Done — no robust gain |
| [025](#025-detached-qwen-reinforce-variance-control-ablations) | 2026-06-02 | Qwen REINFORCE variance-control ablations | Done |
| [026](#026-detached-modernbert-verifier-sweep) | 2026-06-02 | ModernBERT verifier-aware sweep | Done |
| [027](#027-router-training-method-decision-notes) | 2026-06-02 | Router training method decision notes | Done |
| [028](#028-detached-evalplus--humaneval-generalization) | 2026-06-02 | EvalPlus / HumanEval+ generalization | Done |
| [029](#029-evalplus-with-sonnet-46-as-the-strong-arm) | 2026-06-02 | EvalPlus with Sonnet 4.6 strong arm | Done |
| [030](#030-learned-qwen-router-on-evalplus--sonnet-46) | 2026-06-02 | Learned Qwen router on EvalPlus / Sonnet 4.6 | Done |
| [031](#031-five-seed-qwen-ensemble-vs-cheap-then-escalate) | 2026-06-08 | Five-seed Qwen ensemble + recalibration | Done |

---

## 001 — Low pass rates and expensive ≤ cheap

**Date:** 2026-05-22  
**Tags:** `data-quality`, `pipeline`, `openrouter`, `deepseek`

### Observation

Full collection on **427 MBPP-sanitized** tasks (`01_collect.py`, `temperature=0.0`):

| Model | Role | Pass rate |
|-------|------|-----------|
| `Qwen/Qwen2.5-Coder-7B-Instruct` (DGX :8000) | cheap | **~7.7%** |
| `deepseek/deepseek-v4-pro` (OpenRouter) | expensive | **~6.4%** |

- **92.7%** of tasks: same score on both sides (usually **both fail**).
- Cheap wins head-to-head on **19** tasks; expensive on **12**.
- Expensive-only passes: **12**; cheap-only: **18**.

This contradicts the project assumption that the expensive arm is clearly stronger on unit-tested code.

### Diagnosis (from `generations_v0.jsonl` + CSV)

| Issue | Count (expensive) | Notes |
|-------|-------------------|--------|
| `extract_code` leaves ` ```python ` in body when fence unclosed | **13** → syntax_error | Pipeline bug, not model incompetence |
| Completion at **1024** token cap | **59** tasks | Truncated mid-function |
| Empty / near-empty completion | **21** | score = 0 |
| Longer outputs (median ~409 vs ~270 chars) | — | Docstrings, extra logic |

Cheap model: **0** fence leaks; **0** empty codes in the same run.

### Hypothesis

1. **Pipeline** (extraction + truncation + prompt) explains most of the expensive underperformance, not “MBPP tests are insufficient” (both models see the same tests).
2. **Model fit:** general reasoning model (DeepSeek V4 Pro) vs code-specialized 7B hurts even after pipeline fixes.
3. **Benchmark:** sanitized MBPP at pass@1 ≈ 7% for both suggests prompting/format is the bottleneck before routing can matter.

### Action (fixes 1–4 — code applied 2026-05-22)

| # | Fix | Implementation |
|---|-----|----------------|
| 1 | Robust `extract_code()` for unclosed fences | `routing/models.py` |
| 2 | Strict system prompt (no docstring/comments/extra prose) | `routing/models.py` — `CODE_SYSTEM_PROMPT` |
| 3 | Raise `max_tokens` for expensive calls (2048) | `EXPENSIVE_MAX_TOKENS` in `routing/models.py` |
| 4 | Append first MBPP assertion to user prompt | `MBPPTask.full_prompt(include_visible_test=True)` |

**Planned validation (not run yet):**
```bash
uv run python scripts/compare_expensive_models.py --limit 30
uv run python scripts/01_collect.py --expensive-only --expensive-preset deepseek --resume --limit 30
```

**Planned comparisons:** `--expensive-preset gpt` and `claude` on same 30 tasks before full 427 re-run.

### Outcome

v0 numbers only. Superseded by [004](#004-expensive-preset-smoke-n30) (30-task smoke) and [006](#006-full-run-early-results-claude) (full locals + Claude). Fixes 1–4 remain in code for all arms.

---

## 002 — Token usage ledger

**Date:** 2026-05-22  
**Tags:** `infra`, `cost`, `tokens`

### Observation

Need per-run, per-model **input/output token** totals to compare cheap (local) vs expensive (OpenRouter) and compute dollar cost for the final report.

### Action

- Every generation in `data/generations_*.jsonl` already stores `prompt_tokens`, `completion_tokens`.
- `01_collect.py` now writes token columns on `mbpp_routing_*.csv` and appends **`data/token_ledger.csv`** after each run.
- `scripts/summarize_tokens.py` rebuilds summaries from any JSONL (including old `generations_v0.jsonl`).
- Optional `.env` prices: `OPENROUTER_<PRESET>_PRICE_INPUT_PER_1M` / `_OUTPUT_PER_1M`, `CHEAP_PRICE_*` (0 for local).

### Usage

```bash
uv run python scripts/summarize_tokens.py
uv run python scripts/summarize_tokens.py --jsonl data/generations_v0.jsonl --append-ledger
```

### Outcome

*Fill in after full matrix; run `uv run python scripts/summarize_tokens.py`.*

OpenRouter **$/1M token** rates recorded in `.env.example` (2026-05-23):

| Preset | Model | Input | Output |
|--------|-------|------:|-------:|
| claude | anthropic/claude-sonnet-4.6 | $3.00 | $15.00 |
| deepseek | deepseek/deepseek-v4-pro | $0.435 | $0.87 |
| gpt | openai/gpt-5.3-codex | $1.75 | $14.00 |
| qwen | qwen/qwen3.7-max | $2.50 | $7.50 |

Locals (7B/9B on Spark): `CHEAP_PRICE_*_7B/_9B = 0` unless amortizing GPU hourly cost.

**Example — Claude pass only** (427 tasks, 52,422 in / 24,685 out from token ledger):

`cost ≈ 52.4k×3/1M + 24.7k×15/1M ≈ $0.53` for the expensive arm of that CSV.

---

## 003 — Six-model collection matrix

**Date:** 2026-05-22  
**Tags:** `infra`, `models`, `collection`

### Observation

Milestone routing should compare **two local tiers** (cheap code 7B on :8000, Qwen3.5-9B on :8001) against **four OpenRouter** presets without re-running locals for each expensive model.

### Action

- `routing/local_models.py`: `--local both|7b|9b`; CSV columns `cheap_7b_*`, `cheap_9b_*`.
- `scripts/01_collect.py`: locals once → shared `data/generations_all.jsonl`; **7B + 9B in parallel** (`ThreadPoolExecutor`, `--local-sequential` to opt out); expensive pass per preset; `--all-expensive` → four CSVs.
- `scripts/collect_all_models.sh`: caffeinated full matrix run.
- Token roles: `local_7b`, `local_9b` in `token_usage.py`.

### Usage

```bash
# Smoke (20 tasks, one expensive preset)
uv run python scripts/01_collect.py --limit 20 --expensive-preset deepseek

# Full matrix (427 tasks, ~hours + API cost)
./scripts/collect_all_models.sh
```

`.env` uses `CHEAP_*_7B` / `CHEAP_*_9B` (legacy `CHEAP_*` / `MID_*` still work).

### Outcome

Full matrix started via `./scripts/collect_all_models.sh --resume`. Locals complete; expensive presets running (see [005](#005-dgx-vllm-dual-serve-tuning), [006](#006-full-run-early-results-claude)).

---

## 005 — DGX vLLM dual-serve tuning (7B + 9B)

**Date:** 2026-05-22  
**Tags:** `infra`, `dgx`, `vllm`, `collection`, `latency`

Canonical launch commands: **`docs/dgx_vllm.md`**.

### Observation

**Initial 9B serve** (coexisting with Coder-7B):

```bash
# :8001 — first version
--gpu-memory-utilization 0.15 --max-model-len 16384 --max-num-seqs 8
# (no prefix cache, thinking default-on)
```

**Initial 7B serve:**

```bash
# :8000
--gpu-memory-utilization 0.25 --max-model-len 8192 --max-num-seqs 4 --enforce-eager
```

During `collect_all_models.sh` with parallel locals (`--local both`):

| Symptom | 7B | 9B |
|---------|----|----|
| tqdm pace | ~5–7 s/task | **~84–168 s/task** (0–2 tasks in 5+ min) |
| `completion_tokens` in JSONL | ~48 avg | **1024 then 512 on every row** (cap hit) |
| `/metrics` `num_requests_waiting` | 0 | 0 |
| `/metrics` TTFT | ~0.15 s | ~0.22 s |
| `/metrics` e2e latency | ~8.7 s | **~69–84 s** |

**Hypothesis at the time:** GPU contention from parallel threads. **Rejected:** both servers healthy, no queue; 9B had fast TTFT but long decode — runaway generation, not scheduler backlog.

**Root cause:** Qwen3.5 **thinking on by default** + weak respect for `stop=["\n```", ...]` → client filled `max_tokens` (1024, later 512) every request. Not a broken `:8001` endpoint (`curl /v1/models` OK).

### Action

**1. Final vLLM configs (GB10, both stable ~12.5 tok/s, ~58 GB / 121 GB combined)**

| | **Coder 7B** `:8000` | **Qwen3.5 9B** `:8001` |
|--|----------------------|-------------------------|
| `gpu-memory-utilization` | **0.15** | **0.25** |
| `max-model-len` | **4096** | **4096** |
| `max-num-seqs` | 4 | 4 |
| Other | `--enforce-eager` | `--enable-prefix-caching`, `--default-chat-template-kwargs '{"enable_thinking": false}'` |

```bash
# 7B — final
python -m vllm.entrypoints.openai.api_server \
  --model Qwen/Qwen2.5-Coder-7B-Instruct \
  --port 8000 --host 0.0.0.0 --dtype auto --trust-remote-code \
  --gpu-memory-utilization 0.15 --max-model-len 4096 --max-num-seqs 4 \
  --enforce-eager

# 9B — final
python -m vllm.entrypoints.openai.api_server \
  --model Qwen/Qwen3.5-9B \
  --port 8001 --host 0.0.0.0 --dtype auto --trust-remote-code \
  --gpu-memory-utilization 0.25 --max-model-len 4096 --max-num-seqs 4 \
  --enable-prefix-caching \
  --default-chat-template-kwargs '{"enable_thinking": false}'
```

**2. Client-side (`routing/models.py`)**

| Setting | Value | Why |
|---------|-------|-----|
| `MID_MAX_TOKENS` | **256** (was 1024 via `CHEAP_MAX_TOKENS`) | Stop paying for 512+ token ramble when stops fail |
| `MID_EXTRA_BODY` | `enable_thinking: false` | Per-request backup if server template ignores flag |
| Parallel locals | `ThreadPoolExecutor` in `01_collect.py` | OK on Spark once 9B decode fixed; `--local-sequential` fallback |
| `.env` names | `CHEAP_*_7B`, `CHEAP_*_9B` | `routing/config.py` + legacy `CHEAP_*` / `MID_*` fallbacks |

**3. Data hygiene**

Purged all `Qwen/Qwen3.5-9B` rows from `data/generations_all.jsonl` that hit 512/1024 tokens (backup: `generations_all.jsonl.bak`). Re-ran with `--resume`.

**4. Diagnostics commands used**

```bash
curl -s http://100.82.97.34:8000/metrics | rg 'num_requests_waiting|e2e_request_latency|generation_tokens'
curl -s http://100.82.97.34:8001/metrics | rg 'num_requests_waiting|e2e_request_latency|generation_tokens'
```

### Outcome

After purge + final vLLM + client caps:

| Arm | Pace | `completion_tokens` | Notes |
|-----|------|---------------------|--------|
| 7B | ~2–7 s/task | ~48 avg | Prefix cache ~54% hits on 7B during earlier probe |
| 9B | **~10 s/task** | **~56 avg** (18–104) | Down from 84–168 s; no longer hits 256 cap every row |

Both models **~12.3–12.7 tok/s** on GB10 when probed under load. Dual-serve is viable for milestone collection.

**Lesson:** For routing experiments, tune **server thinking off + client max_tokens** before blaming dual-serve or GPU util. Raising `gpu-memory-utilization` alone does not fix runaway decode.

---

## 004 — Expensive preset smoke (n=30)

**Date:** 2026-05-22  
**Tags:** `models`, `expensive`, `smoke`

### Observation

After prompt/extraction/`max_tokens` fixes, 30-task head-to-head on MBPP (post-fix pipeline) shows expensive models **well above** the old v0 DeepSeek run (~6% pass).

### Action

```bash
uv run python scripts/compare_expensive_models.py --limit 30
```

### Outcome

| Preset | Model | Pass@1 (30) | syntax | empty |
|--------|-------|---------------|--------|-------|
| qwen | qwen/qwen3.7-max | **96.7%** | 0 | 0 |
| gpt | openai/gpt-5.3-codex | 93.3% | 0 | 1 |
| claude | anthropic/claude-sonnet-4.6 | 90.0% | 0 | 0 |
| deepseek | deepseek/deepseek-v4-pro | 70.0% | 4 | 7 |

**Takeaway:** Prefer **qwen** or **gpt** as the expensive arm for routing/Pareto; DeepSeek still weakest on this slice. Next: full collection with both locals + `--all-expensive`.

---

## 006 — Full run early results (Claude CSV)

**Date:** 2026-05-23  
**Tags:** `results`, `mbpp`, `collection`

### Observation

`./scripts/collect_all_models.sh --resume` completed **locals** (427×7B, 427×9B) and all four expensive passes. Claude ~12 min (~1.7 s/task); see [007](#007-expensive-max_tokens-truncation-audit) for cap analysis.

Pass rates on **427 tasks** from `data/mbpp_routing_claude.csv` (`test_score` = fraction of unit tests passed; 3 tests per task):

| Arm | Pass all tests (1.0) | Mean score | Full fail (0) |
|-----|----------------------|------------|---------------|
| **Claude Sonnet 4.6** | **91.1%** | 0.940 | 3.5% |
| **7B Coder** | **78.5%** | 0.831 | 11.9% |
| **9B Qwen3.5** | **74.5%** | 0.786 | 17.1% |

Compare to v0 ([001](#001-low-pass-rates-and-expensive--cheap)): cheap ~7.7%, expensive DeepSeek ~6.4% — pipeline + vLLM + model matrix fixes moved locals to **~75–79%** and Claude to **~91%**.

### Action

- Logged vLLM journey in [005](#005-dgx-vllm-dual-serve-tuning).
- After all four `mbpp_routing_{preset}.csv` exist: run `02_baselines.py` per preset (column names `cheap_7b_*`, `cheap_9b_*`).
- Update `report/milestone.tex` with these pass rates and dual-serve setup.

### Outcome

Full matrix complete — four CSVs at 427 rows each. Baselines: `uv run python scripts/02_baselines.py --all-presets --cheap-arm 7b` → `results/baselines_{preset}.csv`, `pareto_qwen.pdf` copied to `results/pareto.pdf`. Report recompiled with real numbers.

| Expensive preset | Pass all tests | Mean score |
|------------------|----------------|------------|
| qwen | **95.6%** | 0.979 |
| gpt | **94.1%** | 0.964 |
| claude | **91.1%** | 0.940 |
| deepseek | **65.8%** | 0.682 |

Locals (same across CSVs): 7B **78.5%**, 9B **74.5%** pass@all.

**Baselines (7B vs Qwen, $\lambda=0.5$):** oracle mean score 0.94 @ 0.13 norm.\ cost; always-cheap 0.83; always-expensive 0.98; prompt-length 0.92 @ 0.59 cost.

**API spend (427 tasks × 4):** Claude \$0.53, DeepSeek \$0.22, GPT \$1.59, Qwen \$4.54 (total $\approx$\$6.9).

Truncation audit: [007](#007-expensive-max_tokens-truncation-audit).

---

## 007 — Expensive `max_tokens` truncation audit

**Date:** 2026-05-23  
**Tags:** `data-quality`, `openrouter`, `tokens`, `max_tokens`

### Observation

Concern that **`EXPENSIVE_MAX_TOKENS=2048`** (`routing/models.py`) truncates expensive models mid-function and **skews pass rates**, especially GPT-5.3-codex (high billed output vs Claude).

Client sends `max_tokens=2048` to OpenRouter; we store `completion_tokens` from `usage` and visible text from `message.content` only.

### Audit (427 tasks × 4 expensive models, `generations_all.jsonl`)

**Summary table** — “at cap” = `completion_tokens ≥ 2040`:

| Model | At cap | ≥1024 tok | Empty code | Pass@all (all) | Pass@all (below cap) | Pass@all (at cap) | Median out | Max out |
|-------|--------|-----------|------------|--------------|----------------------|-------------------|------------|---------|
| **Claude Sonnet** | **0** | 0 | 0 | 91.1% | 91.1% | — | 39 | 914 |
| **GPT-5.3-codex** | **4** (0.9%) | 12 | **4** | 94.1% | **95.0%** | **0%** | 165 | 2048 |
| **DeepSeek v4** | 20 | 56 | **90** (21%) | 65.8% | 67.6% | 30.0% | 327 | 11000 |
| **Qwen 3.7-max** | 64 | 180 | 0 | 95.6% | 97.0% | 87.5% | 883 | 55313 |

**GPT cap-hit tasks** (all empty `raw_text` / `code`, score 0, billed 2048 tokens): **430, 229, 802, 617**. Failure mode is **empty response**, not visible mid-code truncation.

**Heuristic truncation check** (GPT tasks with ≥1000 tokens and non-empty code, n=9): code ends with normal `return` statements; **0** looked syntactically cut off.

**OpenRouter quirk:** DeepSeek/Qwen often report **`completion_tokens` ≫ 2048** (e.g. 11k, 55k) despite client `max_tokens=2048` — billed usage is not a hard “stopped at client cap” indicator. May include hidden/reasoning tokens.

### Hypothesis

1. **Claude / GPT on MBPP:** 2048 is **generous** for single-function tasks (Claude max 914 out; median 39). Cap is **not** the dominant skew.
2. **GPT vs Claude token gap:** mostly **verbosity** (median 165 vs 39 out) + **4 empty 2048-token calls**, not widespread truncation of otherwise-good code.
3. **DeepSeek:** **21% empty codes** hurt scores far more than cap; separate pipeline/model issue ([001](#001-low-pass-rates-and-expensive--cheap) echoes).
4. **Qwen:** high token counts but **0 empty**; pass@all still **95.6%** — cap not clearly limiting quality.

### Action

- **Report claim:** 2048 is adequate for milestone MBPP; note GPT empty-cap edge case (4 tasks) and DeepSeek empty-rate.
- **Optional follow-up:** re-run tasks 430, 229, 802, 617 with `max_tokens=4096` + log `finish_reason` (low priority; ≤0.9% of GPT tasks).
- **Future:** store `finish_reason` in JSONL for expensive calls.

### Outcome

**2048 does not materially skew Claude/GPT pass rates** on this run. Largest quality hits: GPT **4 empty cap fills** (−~0.9% pass vs below-cap GPT), DeepSeek **90 empties**. Token/cost story unchanged: GPT ~4× Claude output tokens ([002](#002-token-usage-ledger) pricing).

---

## 008 — Verifier-aware cheap-first routing on cached MBPP completions

**Date:** 2026-05-31
**Tags:** `results`, `routing`, `verifier`, `cheap-first`, `bootstrap`

### Observation

The milestone prompt shows each model the first MBPP assertion. The original
score used all assertions, so a verifier-aware routing experiment must separate
that visible assertion from held-out evaluation assertions.

### Action

- Added `routing/visible_eval.py` and `scripts/04_rescore_visible_hidden.py`.
- Re-executed cached 7B and Qwen 3.7 Max completions against:
  - visible verifier: first MBPP assertion
  - held-out score: remaining MBPP assertions
- Added `apply_cheap_then_escalate`: always run 7B, then run API iff the cheap
  visible verifier score is below 1.0. Sequential cost pays for both calls.
- Added paired-bootstrap 95% confidence intervals over tasks.

### Outcome

On 427 cached MBPP-sanitized tasks:

| Policy | Hidden score | API-call rate | Avg. normalized cost |
|--------|-------------:|--------------:|---------------------:|
| Cheap then escalate | **0.9582** | **16.9%** | **0.2572** |

At $\lambda=0.5$, reward is **0.8296**, regret to the hidden-test binary oracle
is **0.0515**, and the hidden-score paired-bootstrap 95% CI is
**[0.9395, 0.9746]**.

The visible verifier is highly informative:

- Cheap visible failure: API escalation has large expected hidden-score gain.
- Cheap visible pass: API escalation has little expected hidden-score gain.

This should become a headline verifier-grounded baseline and be validated with
MBPP-EvalPlus / HumanEval+ augmented hidden tests.

---

## 009 — Prompt-only logistic oracle imitation remains weak after calibration

**Date:** 2026-05-31
**Tags:** `results`, `supervised`, `routing`, `calibration`

### Observation

`scripts/03_supervised_router.py` could not consume milestone multi-arm CSVs
because it skipped the binary adapter used by `scripts/02_baselines.py`.

### Action

- Added multi-arm adaptation and the full registered lambda sweep.
- Fit on `train`, selected the probability threshold that maximizes reward on
  `{validation, prompt}`, and evaluated once on held-out `test`.
- Added paired-bootstrap 95% confidence intervals.

### Outcome

Before calibration at $\lambda=0.5$, the classifier escalated on 37.7% of
held-out tasks and had regret 0.2688. After validation-reward threshold
calibration:

| Metric | Value |
|--------|------:|
| Held-out split mean score | 0.8638 |
| API-call rate | 7.4% |
| Avg. normalized cost | 0.2445 |
| Reward | 0.7416 |
| Regret to oracle | 0.1497 |

Only 16.7% of training labels select API at this lambda. Calibration reduces
wasted escalation but prompt-only features still miss useful API calls. Next:
semantic router features and verifier-aware inputs.

---

## 010 — Cached three-arm oracle validates a local mid-tier

**Date:** 2026-05-31
**Tags:** `results`, `routing`, `multi-arm`, `oracle`, `local-models`

### Observation

The milestone collected both local 7B and local 9B completions, but the
headline analysis intentionally stayed binary. Before collecting a new 1.5B
tier, evaluate whether the existing 9B arm changes the achievable frontier.

### Action

- Added `routing/multiarm.py` and `scripts/05_multiarm_oracle.py`.
- Compared hindsight oracles over `{7B, API}` and `{7B, 9B, API}`.
- Added paired-bootstrap 95% confidence intervals.

### Outcome

At $\lambda=0.5$:

| Oracle action set | Mean score | Avg. normalized API cost | API selection |
|-------------------|-----------:|-------------------------:|--------------:|
| `{7B, API}` | 0.9413 | 0.1212 | 12.9% |
| `{7B, 9B, API}` | **0.9512** | **0.0600** | **6.1%** |

The three-arm oracle selects 9B on **9.6%** of tasks. Even though 9B has lower
aggregate pass rate than 7B, it solves a complementary task subset and halves
API cost at this operating point. This justifies a learned multi-tier router.

The headline result currently treats owned local inference as zero dollar API
cost. The final report must include local-latency and nonzero-local-cost
sensitivity analyses.

---

## 011 — Small nonlinear prompt router does not close the verifier gap

**Date:** 2026-05-31
**Tags:** `results`, `supervised`, `mlp`, `routing`

### Observation

Before adding a pretrained semantic router, test whether a nonlinear policy
over the milestone prompt features materially improves over logistic routing.

### Action

- Added shared router feature and threshold-calibration modules.
- Added `scripts/06_supervised_mlp_router.py`.
- Trained a two-hidden-layer MLP over five seeds and the full lambda grid.

### Outcome

At $\lambda=0.5$, the five-seed MLP mean is:

| Metric | Mean |
|--------|-----:|
| Held-out score | 0.8578 |
| API-call rate | 6.4% |
| Avg. normalized cost | 0.2125 |
| Reward | 0.7516 |
| Regret to oracle | 0.1397 |

The nonlinear prompt-only baseline is slightly better than calibrated logistic
routing on reward and regret, but it remains far behind verifier-aware
cheap-then-escalate. The next learned-policy question is whether semantic
representations or verifier-aware state can close that gap.

---

## 012 — Naive three-arm prompt routing underperforms binary calibration

**Date:** 2026-05-31
**Tags:** `results`, `supervised`, `mlp`, `routing`, `multi-arm`

### Observation

The three-arm oracle improves the frontier by using the local 9B model on a
complementary task subset. Test whether a small prompt-feature MLP can recover
that advantage without semantic representations.

### Action

- Generalized `routing/multiarm.py` to evaluate arbitrary action vectors.
- Added `scripts/07_supervised_multiarm_mlp_router.py`.
- Trained a weighted three-class oracle-imitation MLP over five seeds and the
  full lambda grid using the cached `{7B, 9B, API}` outcomes.

### Outcome

At $\lambda=0.5$, the five-seed mean is:

| Metric | Mean |
|--------|-----:|
| Held-out score | 0.8482 |
| API-call rate | 9.6% |
| 9B-call rate | 29.6% |
| Avg. normalized cost | 0.2262 |
| Reward | 0.7352 |
| Regret to three-arm oracle | 0.1931 |

This is worse than the binary MLP reward of 0.7516. The 9B arm is useful in
principle, but weighted prompt-feature imitation over-routes and does not
identify its complementary subset reliably. The next multi-tier experiment
should use semantic representations and reward-aware calibration rather than
adding more prompt-feature tuning.

---

## 013 — A 149M verifier-aware semantic router is viable

**Date:** 2026-05-31
**Tags:** `results`, `supervised`, `modernbert`, `routing`, `modal`, `verifier`

### Observation

Prompt-feature baselines cannot identify useful escalations reliably. Before
spending compute on a 1.5B LoRA router, test a compact encoder pretrained on
text and code with verifier-aware state.

### Action

- Added leakage-safe prompt-only and verifier-aware router JSONL exports.
- Added a reward-calibrated ModernBERT sequence-classification trainer.
- Added a pinned Modal L40S training wrapper with persisted volume artifacts.
- Fine-tuned `answerdotai/ModernBERT-base` (149M parameters) for one
  verifier-aware seed at $\lambda=0.5$.

### Outcome

The first held-out seed is:

| Metric | Value |
|--------|------:|
| Hidden-test mean score | 0.8735 |
| Hidden-test pass-all rate | 0.8444 |
| Escalation rate | 2.72% |
| Avg. normalized sequential cost | 0.0315 |
| Reward | 0.8578 |
| Regret to verifier-aware oracle | 0.0367 |

The validation-calibrated escalation threshold is 0.7425. This is a promising
feasibility result, not a final claim: run at least five seeds, add prompt-only
ModernBERT, and report bootstrap confidence intervals before using it as the
headline learned-router result.

Artifacts are persisted in the Modal volume `cs224r-routing-artifacts`.

---

## 014 — Qwen3.5-0.8B is the primary small-LM router target

**Date:** 2026-05-31
**Tags:** `design`, `routing`, `qwen3.5`, `lora`, `modal`

### Observation

ModernBERT is a strong efficient encoder baseline, but the intended project
story is a fine-tuned small language model acting as the router. Official Qwen
checkpoints now include `Qwen/Qwen3.5-0.8B` and `Qwen/Qwen3.5-2B`.

### Decision

- Use `Qwen/Qwen3.5-0.8B` as the primary LoRA router.
- Use `Qwen/Qwen3.5-2B` as the capacity-scaling ablation.
- Keep ModernBERT as the cheap encoder baseline.
- Start with text-only LoRA SFT producing `LOCAL` or `API`.
- Add the REINFORCE update only after the supervised Qwen
  router is stable.

The 0.8B checkpoint keeps the deployable-router claim clean and leaves enough
Modal budget for five-seed prompt-only and verifier-aware experiments. The 2B
checkpoint tests whether extra router capacity closes a meaningful part of
the remaining oracle gap.

---

## 015 — Prompt-only REINFORCE collapses to always-cheap

**Date:** 2026-05-31
**Tags:** `results`, `reinforce`, `routing`, `bandit`, `collapse`

### Observation

Implemented the minimal student-owned REINFORCE router in
`scripts/10_reinforce_router_student.py` per
`docs/reinforce_student_implementation_guide.md`: Bernoulli policy over nine
prompt features, sampled-action loss with a detached batch-mean baseline, 1000
epochs, five seeds, full registered λ grid. Output:
`results/reinforce_router.csv`.

At **λ = 0.5**, all five seeds produced **identical** held-out test metrics:

| Metric | REINFORCE (5 seeds) | Binary oracle | Always-cheap |
|--------|--------------------:|--------------:|-------------:|
| Pass rate (test) | **0.8482** | 0.9429 | 0.8482 |
| Norm. cost | **0.0000** | 0.1032 | 0.0000 |
| Reward | **0.8482** | 0.8913 | 0.8482 |
| Expensive-call rate | **0.0000** | 0.1089 | 0.0000 |
| Regret to oracle | **0.0431** | 0.0000 | 0.0431 |

All values in this table use the same held-out **test** split of 257 tasks.
Cheap-then-escalate remains a separate verifier-aware reference: hidden-test
score 0.9582, sequential normalized cost 0.2572, and reward 0.8296
([008](#008-verifier-aware-cheap-first-routing-on-cached-mbpp-completions)).

Calibration selected **threshold = 1.0** for every seed at λ = 0.5, i.e. never
escalate after training.

### Diagnosis

Post-training diagnostics (seed 0, λ = 0.5) show **logit collapse**:

| Split | Mean P(expensive) | Max P(expensive) | % tasks with P > 0.1 |
|-------|----------------:|---------------:|---------------------:|
| Train | 0.00018 | — | 0% |
| Calib | 0.00014 | 0.00070 | 0% |
| Test | 0.00015 | 0.00071 | 0% |

Training trace (same run):

| Epoch | Mean P(expensive) | Sampled expensive rate |
|------:|------------------:|---------------------:|
| 0 | 0.53 | 0.61 |
| 100 | 0.08 | 0.08 |
| 200 | 0.01 | 0.01 |
| 999 | 0.00018 | **0.00** |

Root cause is **reward structure at λ = 0.5 on the training split**, not a
bug in the bandit tensor builder:

- Mean per-arm reward on train: **cheap 0.792**, **expensive 0.514**
  (expensive wins on score for ~16.7% of tasks, but λ·cost makes cheap better
  on average).
- REINFORCE with a batch-mean baseline therefore pushes logits strongly
  negative; after ~200 epochs the policy never samples expensive during
  training.
- Threshold calibration on near-zero probabilities selects **never escalate**,
  reproducing always-cheap exactly on test (pass 0.8482).

REINFORCE regret equals held-out always-cheap regret (0.043) and remains far
above oracle regret (0.000). Cheap-then-escalate uses a different
verifier-aware sequential setting.

### Hypothesis

1. **Prompt-only REINFORCE cannot discover sparse escalation** when the
   cost penalty dominates average reward and exploration dies early.
2. **Variance reduction is insufficient** with a batch-mean baseline on 120
   training tasks; no entropy bonus was used (per student guide).
3. **Verifier-aware or semantic state** (or supervised warm-start) is needed
   before REINFORCE can improve on cheap-then-escalate.

### Action

- Logged finding for final report; do **not** treat this run as a failed
  implementation — it validates the guide's warning that REINFORCE may
  underperform supervised oracle-imitation in low-data settings.
- Modal wrapper added: `cloud/modal_train_reinforce_router.py` (reproducible
  re-runs on L40S).
- Diagnostics persist to `results/reinforce_router_diagnostics.csv`.
- Planned ablations (after Qwen SFT router is stable, per [014](#014-qwen35-08b-is-the-primary-small-lm-router-target)):
  - entropy bonus on Bernoulli policy;
  - learned baseline / per-feature baseline;
  - lower λ only (λ = 0.05–0.2 where expensive reward is less penalized);
  - verifier-aware REINFORCE with sequential state;
  - warm-start from supervised MLP or Qwen LoRA before REINFORCE fine-tuning.

### Outcome

**Minimal prompt-only REINFORCE collapses to always-cheap at λ = 0.5.** Useful
negative result for the final report: direct reward optimization with nine
prompt features does not beat verifier-aware cheap-then-escalate and does not
approach the binary oracle. Next: supervised Qwen3.5-0.8B LoRA router, then
optional REINFORCE fine-tuning on top of a non-degenerate policy.

---

## 016 — REINFORCE hardening and Qwen3.5 LoRA preflight

**Date:** 2026-06-01
**Tags:** `reinforce`, `qwen3.5`, `lora`, `modal`, `testing`, `reproducibility`

### Observation

Before launching paid Qwen3.5 LoRA training, harden the student-owned
REINFORCE result and validate the Qwen router against the actual official
tokenizer.

### Action

- Added deterministic REINFORCE behavioral tests:
  - preferred expensive action becomes selected;
  - preferred cheap action becomes selected;
  - sampled-action reward lookup is correct;
  - batch-mean baseline is detached;
  - output summary contains report metrics.
- Added `results/reinforce_router_diagnostics.csv` with training traces every
  50 epochs and regenerated the 8-lambda, 5-seed sweep.
- Corrected the held-out comparison in [015](#015-prompt-only-reinforce-collapses-to-always-cheap):
  train has 120 tasks, calibration has 50 tasks, and test has 257 tasks.
- Updated the Qwen Modal image to a Qwen3.5-capable stack:
  `transformers==5.9.0`, `peft==0.19.1`, and `accelerate==1.13.0`.
- Replaced the language-modeling collator with a label-preserving sequence
  collator so SFT loss applies only to the router decision token.
- Downloaded the official `Qwen/Qwen3.5-0.8B` tokenizer for preflight.

### Finding

The initial `ACCEPT` / `ESCALATE` action vocabulary was invalid for cheap
next-token scoring:

| Action text | Number of tokenizer tokens |
|-------------|---------------------------:|
| `ACCEPT` | 1 |
| `ESCALATE` | 3 |

Use the balanced single-token actions instead:

| Router action | Tokenizer text | Token ID |
|---------------|----------------|---------:|
| Keep local result | ` LOCAL` | 41088 |
| Escalate to API | ` API` | 5165 |

The router prefix is now:

```text
Router decision (LOCAL or API):
```

### Outcome

- Local verification passes: 20 tests, `compileall`, and `git diff --check`.
- Qwen3.5 causal-LM mapping is available under local Transformers 5.9.0.
- The first paid Qwen L40S smoke run has not started yet. Two interrupted
  foreground launch attempts left no active Modal app. Launch future Modal
  compute with `modal run --detach ...` and confirm the app ID in this log.

---

## 017 — First detached Qwen3.5-0.8B LoRA router smoke run

**Date:** 2026-06-01
**Tags:** `qwen3.5`, `lora`, `modal`, `router`, `results`

### Action

Launched the first verifier-aware Qwen router smoke seed with:

```bash
modal run --detach cloud/modal_train_qwen_router.py
```

Modal app:

```text
ap-BZsYyjqyvb5cS1F9si3uMm
```

Configuration:

| Setting | Value |
|---------|-------|
| Router | `Qwen/Qwen3.5-0.8B` |
| Input mode | `verifier-binary` |
| Lambda | 0.5 |
| Seed | 0 |
| LoRA rank / alpha | 16 / 32 |
| Epochs | 3 |
| GPU | Modal L40S |
| Artifacts | Modal volume `cs224r-routing-artifacts` |

The pinned image used `transformers==5.9.0`, `peft==0.19.1`,
`accelerate==1.13.0`, and `torch==2.7.1`. Optional flash linear-attention
libraries were absent, so Transformers used its Torch fallback.

### Outcome

Training completed successfully in 62.95 seconds. Validation loss improved:

```text
epoch 1: 0.3412
epoch 2: 0.1718
epoch 3: 0.1004
```

Held-out metrics:

| Metric | Value |
|--------|------:|
| Hidden-test mean score | 0.8502 |
| Hidden-test pass-all rate | 0.8210 |
| Escalation rate | 0.00% |
| Avg. normalized sequential cost | 0.0000 |
| Reward | 0.8502 |
| Regret to verifier-aware oracle | 0.0443 |
| Calibrated threshold | 1.0 |

The first seed routes no API calls after validation calibration, but its logits
do **not** collapse. On the held-out test split:

| `P(API)` statistic | Value |
|--------------------|------:|
| Mean | 0.7720 |
| Median | 0.9988 |
| 90th percentile | 0.9999 |
| Maximum | 1.0000 |
| Fraction above 0.5 | 77.8% |

The calibrated threshold becomes 1.0 because API escalation is not
reward-positive on the lambda-0.5 validation split. This is different from the
prompt-only REINFORCE collapse in [015](#015-prompt-only-reinforce-collapses-to-always-cheap).

The smoke result validates the Qwen LoRA training path, tokenizer actions,
evaluation, bootstrap intervals, detached execution, and artifact persistence.
It is not yet a useful routing policy.

### Next experiment

Before running the full 8-lambda by 5-seed Qwen grid:

1. Inspect validation and test `P(API)` distributions for this seed.
2. Run a small detached verifier-aware sweep at lambda `{0.05, 0.1, 0.2, 0.5}`
   with seed `0`.
3. Decide whether class weighting, balanced sampling, or a reward-aware
   fine-tuning objective is required before multi-seed expansion.

---

## 018 — Detached Qwen3.5-0.8B lambda smoke sweep

**Date:** 2026-06-01
**Tags:** `qwen3.5`, `lora`, `modal`, `router`, `sweep`, `results`

### Action

Added a sequential detached smoke-sweep entrypoint and launched:

```bash
modal run --detach cloud/modal_train_qwen_router.py --run-smoke-sweep
```

Modal app:

```text
ap-Or6qcbbYEkvZ7qByxVozty
```

The app stopped cleanly with zero running tasks. Artifacts persisted under:

```text
qwen_router/verifier-binary/lambda_0p05/seed_0
qwen_router/verifier-binary/lambda_0p1/seed_0
qwen_router/verifier-binary/lambda_0p2/seed_0
qwen_router/verifier-binary/lambda_0p5/seed_0
```

### Outcome

Held-out test results:

| Lambda | Mean score | Norm. cost | Reward | API rate | Threshold | Regret to oracle |
|-------:|-----------:|-----------:|-------:|---------:|----------:|-----------------:|
| 0.05 | 0.9728 | 0.8371 | **0.9309** | 82.1% | 0.020332 | 0.0383 |
| 0.10 | 0.9689 | 0.8463 | **0.8842** | 82.5% | 0.007577 | 0.0737 |
| 0.20 | 0.8580 | 0.0143 | **0.8551** | 3.5% | 0.999913 | 0.0819 |
| 0.50 | 0.8502 | 0.0000 | **0.8502** | 0.0% | 1.000000 | 0.0443 |

The router is non-degenerate at lower cost penalties. Validation calibration
reveals a sharp operating-point transition between lambda 0.10 and 0.20:
the calibrated policy changes from escalating roughly 82% of tasks to only
3.5%. At lambda 0.50 it becomes always-local.

This transition is a routing-policy result, not an SFT failure. The same
supervised target trains a discriminative `P(API)` score, while threshold
calibration selects different operating points for different lambda values.

### Next experiment

- Run a detached five-seed expansion at lambda `{0.05, 0.10, 0.20}`.
- Add intermediate lambda `{0.125, 0.15, 0.175}` if the final report needs a
  clearer cost-reward frontier around the transition.
- Defer class weighting, balanced sampling, and reward-aware fine-tuning until
  the seed variance is known. The current smoke sweep does not justify changing
  the supervised objective yet.

---

## 019 — Detached Qwen3.5-0.8B multi-seed expansion

**Date:** 2026-06-01
**Tags:** `qwen3.5`, `lora`, `modal`, `router`, `sweep`, `results`

### Action

After [018](#018-detached-qwen35-08b-lambda-smoke-sweep) identified the useful
operating points, launched a detached sequential expansion:

```bash
modal run --detach cloud/modal_train_qwen_router.py --run-multiseed-sweep
```

Modal app:

```text
ap-hrMD1t65NjyuORdUH4ZsxL
```

This run fills seeds `{1, 2, 3, 4}` for lambda `{0.05, 0.10, 0.20}`. Seed `0`
already exists from the smoke sweep, so the expansion runs 12 additional LoRA
fine-tunes rather than recomputing all 15.

### Outcome

The app stopped cleanly with zero running tasks. Combined with seed `0` from
[018](#018-detached-qwen35-08b-lambda-smoke-sweep), the expansion yields:

| Lambda | Mean score | Norm. cost | Reward | API rate | Regret to oracle |
|-------:|-----------:|-----------:|-------:|---------:|-----------------:|
| 0.05 | 0.9572 +/- 0.0283 | 0.6706 +/- 0.2741 | **0.9237 +/- 0.0156** | 68.6% +/- 28.2% | 0.0456 +/- 0.0156 |
| 0.10 | 0.9685 +/- 0.0056 | 0.7380 +/- 0.1233 | **0.8947 +/- 0.0092** | 81.1% +/- 3.7% | 0.0633 +/- 0.0092 |
| 0.20 | 0.8525 +/- 0.0035 | 0.0160 +/- 0.0131 | **0.8493 +/- 0.0036** | 2.6% +/- 1.8% | 0.0877 +/- 0.0036 |

Values are mean +/- sample standard deviation over five seeds.

Lambda 0.10 is the most stable useful operating point in this sweep. Lambda
0.20 consistently calibrates to an almost-local policy. Lambda 0.05 has higher
mean reward under its lower cost penalty but is less stable: seed `4`
calibrates to 18.3% API calls while seeds `0` through `3` escalate roughly
80% of tasks.

The calibrated threshold itself is not stable across seeds, especially at
lambda 0.05 and 0.10. Report cost and API-call rate alongside threshold; do not
interpret the raw threshold in isolation.

### Next experiment

- Treat lambda 0.10 as the primary supervised Qwen operating point.
- Run a small detached seed-0 frontier refinement at lambda
  `{0.125, 0.15, 0.175}` before spending credits on additional multi-seed runs.
- Compare the resulting frontier against ModernBERT and cheap-then-escalate.
- Add reward-aware or REINFORCE fine-tuning only after the supervised frontier
  is characterized.

---

## 020 — Detached Qwen3.5-0.8B frontier refinement

**Date:** 2026-06-01
**Tags:** `qwen3.5`, `lora`, `modal`, `router`, `frontier`, `results`

### Action

The broad Modal-volume download used for [019](#019-detached-qwen35-08b-multi-seed-expansion)
started pulling checkpoint files and was stopped after 1.9 GB. Added:

- compact JSON summary persistence for future Modal sweeps;
- `scripts/12_collect_qwen_router_metrics.py` to generate
  `results/qwen_router.csv` from downloaded metrics files only;
- intermediate verifier-aware datasets for lambda `{0.125, 0.15, 0.175}`.

The local CSV contains 16 completed records: five seeds for lambda
`{0.05, 0.10, 0.20}` and the seed-0 lambda-0.50 smoke result.

Launched the seed-0 transition-region refinement:

```bash
modal run --detach cloud/modal_train_qwen_router.py --run-frontier-sweep
```

Modal app:

```text
ap-QvtCG33Y1CcSq6QD1wtBVE
```

### Outcome

The detached app completed successfully and persisted
`qwen_router/verifier-binary/frontier_summary.json`.
Regenerated `results/qwen_router.csv` with 19 records, then deleted the
temporary 1.9 GB local checkpoint-tree download. The authoritative model
artifacts remain on the Modal volume.

Seed-0 held-out test results:

| Lambda | Mean score | Norm. cost | Reward | API rate | Threshold | Regret to oracle |
|-------:|-----------:|-----------:|-------:|---------:|----------:|-----------------:|
| 0.125 | 0.8891 | 0.2470 | **0.8582** | 33.9% | 0.999196 | 0.0941 |
| 0.150 | 0.8502 | 0.0273 | **0.8461** | 3.9% | 0.999972 | 0.1006 |
| 0.175 | 0.8560 | 0.0596 | **0.8456** | 9.7% | 0.999910 | 0.0959 |

The sharp calibration transition begins immediately above lambda 0.10.
Lambda 0.125 retains a meaningful intermediate policy, while lambda 0.15 and
0.175 are already close to always-local. The frontier is not monotonic in API
rate for one seed because the supervised model and validation calibration are
noisy on a small split.

### Next experiment

- Compare Qwen, ModernBERT, cheap-then-escalate, and oracle frontiers in one
  report-ready table or plot.
- If time permits, expand lambda 0.125 to five seeds; it is the only newly
  refined point likely to add useful frontier information.
- Then begin supervised-Qwen warm-started reward-aware fine-tuning or
  REINFORCE as the next research ablation.

---

## 021 — Held-out Qwen Pareto figure

**Date:** 2026-06-02
**Tags:** `qwen3.5`, `router`, `pareto`, `plot`, `report`

### Action

Added `scripts/13_plot_qwen_router_pareto.py` and generated:

```text
results/qwen_router_pareto.png
results/qwen_router_pareto.pdf
```

The plot uses the same held-out 257-task verifier-aware test split for every
point. It overlays the Qwen LoRA operating points and seed variability with
fixed references and the verifier oracle frontier.

### Outcome

Held-out reference points:

| Policy | Mean sequential cost | Hidden-test mean score |
|--------|---------------------:|-----------------------:|
| Always local | 0.0000 | 0.8502 |
| Cheap-then-escalate | 0.2316 | 0.9650 |
| Always API after local | 1.0551 | 0.9767 |

The graph makes the main finding visible: supervised Qwen routing produces
cost-sensitive operating points, but the deterministic cheap-then-escalate
baseline remains stronger than the current learned router frontier. The next
reward-aware or REINFORCE stage should target that gap.

---

## 022 — Detached Qwen3.5-0.8B lambda-0.125 expansion

**Date:** 2026-06-02
**Tags:** `qwen3.5`, `lora`, `modal`, `router`, `sweep`, `results`

### Action

Added a targeted detached sweep for seeds `{1, 2, 3, 4}` at lambda `0.125`.
Seed `0` already exists from [020](#020-detached-qwen35-08b-frontier-refinement),
so it is not recomputed. The run persists:

```text
qwen_router/verifier-binary/lambda_0p125_multiseed_summary.json
```

### Outcome

Launched detached:

```bash
modal run --detach cloud/modal_train_qwen_router.py --run-lambda-0p125-multiseed-sweep
```

Modal app:

```text
ap-1vd3pLvAXjkSrcO0saOG8c
```

The app stopped cleanly with zero running tasks. Merged the compact summary
into `results/qwen_router.csv`, which now contains 23 records, and regenerated
`results/qwen_router_pareto.{png,pdf}`.

Five-seed held-out results:

| Metric | Mean +/- sample SD |
|--------|-------------------:|
| Hidden-test mean score | 0.8872 +/- 0.0476 |
| Norm. sequential cost | 0.2145 +/- 0.2581 |
| Reward | **0.8603 +/- 0.0157** |
| API rate | 27.9% +/- 31.3% |
| Regret to oracle | 0.0920 +/- 0.0157 |

The lambda-0.125 operating point is not stable across seeds:

| Seed | Mean score | Norm. cost | API rate | Threshold |
|-----:|-----------:|-----------:|---------:|----------:|
| 0 | 0.8891 | 0.2470 | 33.9% | 0.999196 |
| 1 | 0.8638 | 0.0561 | 7.8% | 0.999497 |
| 2 | 0.9689 | 0.6520 | 80.2% | 0.012432 |
| 3 | 0.8560 | 0.0728 | 10.1% | 0.999726 |
| 4 | 0.8580 | 0.0446 | 7.4% | 0.999699 |

The seed-0 intermediate point was not representative. Supervised
oracle-imitation alone does not reliably learn a stable selective escalation
policy in the transition region. This strengthens the case for the next
ablation: initialize from supervised Qwen LoRA and optimize the routing reward
directly.

---

## 023 — Qwen right-padding scoring bug and REINFORCE preflight

**Date:** 2026-06-02
**Tags:** `qwen3.5`, `lora`, `reinforce`, `bug`, `padding`, `preflight`

### Observation

During the warm-started REINFORCE implementation audit, found that batched
Qwen next-token evaluation used:

```python
model(**encoded).logits[:, -1, :]
```

The official `Qwen/Qwen3.5-0.8B` tokenizer reports `padding_side="right"`.
For shorter prompts in a padded batch, `-1` is therefore a padding position,
not the final prompt token.

### Action

- Added `last_non_padding_logits(...)` and changed Qwen evaluation to gather
  each row's final non-padding position.
- Added a regression test with unequal right-padded sequence lengths.
- Added `routing/qwen_reinforce_router.py` and
  `scripts/14_train_qwen_reinforce_router.py`.
- Added a detached Modal smoke entrypoint:

```bash
modal run --detach cloud/modal_train_qwen_router.py --run-reinforce-smoke
```

### Outcome

Local validation passes: 24 tests, `compileall`, and `git diff --check`.

Launched detached:

```bash
modal run --detach cloud/modal_train_qwen_router.py --run-reinforce-smoke
```

Modal app:

```text
ap-oFULWbvslUSxNMiZF2tOPw
```

The first smoke attempt stopped before any optimizer step: corrected scoring
returned `bfloat16` probabilities, which NumPy does not accept directly.
Cast the evaluation probability tensor to `float32` at the NumPy boundary.

Relaunched detached:

```text
ap-tsEf26RyWreyGASYw2zFwx
```

Previously reported Qwen LoRA probabilities, metrics, and the earlier Qwen
Pareto figure were stale until adapters were reevaluated with corrected
scoring.

The corrected REINFORCE smoke completed successfully:

| Metric | Corrected supervised warm start | After 5 REINFORCE epochs |
|--------|--------------------------------:|-------------------------:|
| Hidden-test mean score | 0.9650 | 0.9650 |
| Norm. sequential cost | 0.2829 | 0.2609 |
| Reward | 0.9296 | **0.9324** |
| API rate | 20.2% | 19.5% |
| Regret to oracle | 0.0227 | **0.0199** |

The reward update preserves quality and reduces cost slightly. Diagnostics
show nonzero gradients and no collapse: mean sampled API rate remains
approximately 21-24% during optimization.

Launched detached corrected reevaluation for all 23 persisted supervised SFT
adapters:

```bash
modal run --detach cloud/modal_train_qwen_router.py --run-corrected-sft-reevaluation
```

Modal app:

```text
ap-u1ywrTaeV4ayAg7tIKCJpC
```

The corrected reevaluation completed successfully and persisted:

```text
qwen_router/verifier-binary/corrected_sft_summary.json
```

Regenerated `results/qwen_router.csv` with all 23 corrected SFT records,
generated `results/qwen_reinforce_router.csv`, and rebuilt
`results/qwen_router_pareto.{png,pdf}`.

Corrected supervised Qwen LoRA aggregate results:

| Lambda | Mean score | Norm. cost | Reward | API rate | Regret to oracle |
|-------:|-----------:|-----------:|-------:|---------:|-----------------:|
| 0.05 | 0.9626 +/- 0.0052 | 0.3648 +/- 0.1306 | **0.9444 +/- 0.0050** | 19.1% +/- 3.8% | 0.0248 +/- 0.0050 |
| 0.10 | 0.9611 +/- 0.0132 | 0.3669 +/- 0.1438 | **0.9244 +/- 0.0077** | 22.2% +/- 6.5% | 0.0336 +/- 0.0077 |
| 0.125 | 0.9642 +/- 0.0017 | 0.3168 +/- 0.1012 | **0.9246 +/- 0.0119** | 20.6% +/- 3.7% | 0.0277 +/- 0.0119 |
| 0.20 | 0.9377 +/- 0.0235 | 0.1771 +/- 0.0738 | **0.9023 +/- 0.0102** | 12.6% +/- 4.9% | 0.0347 +/- 0.0102 |

Values are mean +/- sample standard deviation over five seeds. Lambda `0.15`,
`0.175`, and `0.50` remain seed-0 refinement points.

### Finding

The right-padding bug caused the apparent unstable transition reported in
[022](#022-detached-qwen35-08b-lambda-0125-expansion). Correct scoring shows a
substantially more stable supervised router. At lambda `0.125`, five-seed API
usage is `20.6% +/- 3.7%`, not `27.9% +/- 31.3%`.

The first warm-started REINFORCE smoke update is directionally useful: relative
to its corrected supervised seed-0 warm start, it preserves hidden-test score
`0.9650` while reducing sequential cost from `0.2829` to `0.2609`. Its reward
improves from `0.9296` to `0.9324`. It does not yet beat deterministic
cheap-then-escalate, which has score `0.9650` at cost `0.2316`.

---

## 024 — Detached Qwen REINFORCE multi-seed expansion

**Date:** 2026-06-02
**Tags:** `qwen3.5`, `lora`, `reinforce`, `modal`, `sweep`, `results`

### Action

Added a detached four-run expansion for seeds `{1, 2, 3, 4}` at lambda
`0.125`. Each reward update warm-starts from the matching supervised SFT
adapter and uses the same seed for the REINFORCE sampling stream. Seed `0`
already exists from [023](#023-qwen-right-padding-scoring-bug-and-reinforce-preflight).

### Outcome

Launched detached:

```bash
modal run --detach cloud/modal_train_qwen_router.py --run-reinforce-multiseed-sweep
```

Modal app:

```text
ap-rWhvMma44Yx50RxBxGMeC7
```

Completed successfully. All detached Modal apps are stopped with zero active
tasks. Merged seed `0` from [023](#023-qwen-right-padding-scoring-bug-and-reinforce-preflight)
with the four-run expansion and regenerated:

```text
results/qwen_reinforce_router.csv
results/qwen_router_pareto.png
results/qwen_router_pareto.pdf
```

Five-seed aggregate:

| Metric | Corrected supervised warm start | After 5 REINFORCE epochs | Mean delta |
|--------|--------------------------------:|-------------------------:|-----------:|
| Hidden-test mean score | 0.9642 +/- 0.0017 | 0.9634 +/- 0.0059 | -0.0008 |
| Norm. sequential cost | 0.3168 +/- 0.1012 | 0.3260 +/- 0.1237 | +0.0092 |
| Reward | **0.9246 +/- 0.0119** | 0.9227 +/- 0.0120 | -0.0019 |
| API rate | 20.6% +/- 3.7% | 20.9% +/- 4.5% | +0.3 pp |
| Regret to oracle | **0.0277 +/- 0.0119** | 0.0296 +/- 0.0120 | +0.0019 |

Values are mean +/- sample standard deviation. Reward improves in only `2/5`
seeds: seed `0` gains `+0.0027` and seed `4` gains `+0.0004`. Seeds `1`, `2`,
and `3` regress by `-0.0024`, `-0.0034`, and `-0.0070`, respectively.

### Finding

The minimal warm-started Qwen REINFORCE update is functional but does not
provide a robust held-out gain. The seed-0 smoke result was directionally
useful, but the five-seed expansion slightly reduces mean reward and increases
mean cost. Retain this as a negative ablation for the final report rather than
selecting it as the primary router.

The corrected supervised Qwen LoRA router remains the primary learned-router
result. If further REINFORCE iteration is funded, test variance-control
ablations before spending on larger models: lower learning rate or fewer
epochs, an entropy bonus, and a learned value baseline.

---

## 025 — Detached Qwen REINFORCE variance-control ablations

**Date:** 2026-06-02
**Tags:** `qwen3.5`, `lora`, `reinforce`, `modal`, `ablation`, `results`

### Observation

The default warm-started REINFORCE update in
[024](#024-detached-qwen-reinforce-multi-seed-expansion) was functional but not
robust: mean reward decreased by `0.0019`, and only `2/5` seeds improved.

### Hypothesis

The update may be too noisy or too large for the small offline training split.
Three low-cost variance-control changes are worth testing before trying a
larger router:

- fewer epochs;
- lower learning rate;
- entropy regularization.

### Action

Added an entropy bonus to `routing/qwen_reinforce_router.py`, exposed it via
`scripts/14_train_qwen_reinforce_router.py`, and added a detached Modal
ablation matrix at lambda `0.125` over seeds `{0, 1, 2, 3, 4}`:

| Variant | Epochs | LR | Entropy coef |
|---------|-------:|---:|-------------:|
| `ep3_lr1e-5_entropy0` | 3 | 1e-5 | 0.00 |
| `ep5_lr5e-6_entropy0` | 5 | 5e-6 | 0.00 |
| `ep5_lr1e-5_entropy0p01` | 5 | 1e-5 | 0.01 |
| `ep5_lr5e-6_entropy0p01` | 5 | 5e-6 | 0.01 |

Artifacts will be stored under:

```text
qwen_reinforce_ablations/verifier-binary/lambda_0p125/
```

### Outcome

Launch command:

```bash
modal run --detach cloud/modal_train_qwen_router.py --run-reinforce-ablation-sweep
```

Modal app:

```text
ap-7aByoUIhkdmg7f0n27NBfS
```

This first app was canceled after the local Modal stream was terminated and
only persisted three `ep3_lr1e-5_entropy0` seed artifacts. Added resume-skip
logic so relaunching will reuse completed metrics and continue the matrix.
Relaunched with a spawn-based entrypoint:

```bash
modal run --detach cloud/modal_train_qwen_router.py --spawn-reinforce-ablation-sweep
```

Relaunch app and function call:

```text
ap-zSMjL5zuotOyOD01TOZ54T
fc-01KT5A5MQG1C5X1HBE0N6YSM96
```

Completed successfully. Collected `20` records into:

```text
results/qwen_reinforce_ablations.csv
```

Five-seed aggregate:

| Variant | Reward | Mean reward delta | Improved seeds | Cost | Score | API rate |
|---------|-------:|------------------:|---------------:|-----:|------:|---------:|
| `ep3_lr1e-5_entropy0` | 0.9236 +/- 0.0097 | -0.0010 | 2/5 | 0.3185 | 0.9634 | 20.7% |
| `ep5_lr1e-5_entropy0p01` | 0.9239 +/- 0.0092 | -0.0007 | 3/5 | 0.3037 | 0.9619 | 19.5% |
| `ep5_lr5e-6_entropy0` | **0.9258 +/- 0.0113** | **+0.0012** | **4/5** | 0.3201 | 0.9658 | 20.9% |
| `ep5_lr5e-6_entropy0p01` | 0.9232 +/- 0.0094 | -0.0014 | 2/5 | 0.2903 | 0.9595 | 18.6% |

### Finding

Lowering the REINFORCE learning rate to `5e-6` improves stability. The best
variant, `ep5_lr5e-6_entropy0`, improves mean reward by `+0.0012` and improves
`4/5` seeds. Entropy `0.01` did not help at either learning rate. This is a
useful secondary result, but the gain remains small; the corrected supervised
Qwen LoRA router is still the safer primary result unless future ranking or
expected-reward objectives outperform it.

---

## 026 — Detached ModernBERT verifier sweep

**Date:** 2026-06-02
**Tags:** `modernbert`, `semantic-router`, `modal`, `sweep`, `results`

### Observation

The corrected Qwen LoRA router is the current primary learned-router result,
but ModernBERT remains the efficient encoder baseline. Earlier ModernBERT
evidence was promising but not yet collected as a full verifier-aware
multi-seed frontier across the refined lambda grid.

### Action

Updated the ModernBERT Modal sweep to include the refined lambda points
`0.125`, `0.15`, and `0.175`, preserve bootstrap CI fields in
`metrics.json`, write a Modal `sweep_summary.json`, and added
`scripts/17_collect_modernbert_metrics.py`.

Planned detached run:

```bash
modal run --detach cloud/modal_train_modernbert.py --mode verifier-binary --sweep-all
```

This runs `11` lambda values x `5` seeds = `55` compact-router trainings.
Artifacts will be stored under:

```text
modernbert_router/verifier-binary/
```

### Outcome

Launched detached:

```bash
modal run --detach cloud/modal_train_modernbert.py --mode verifier-binary --sweep-all
```

Modal app:

```text
ap-oyZ2UPzkBR18sLqCRPNopv
```

This first app was canceled after the local Modal stream was terminated.
Added resume-skip logic and a spawn-based launch flag so completed artifacts
are reused on relaunch.

Relaunched with:

```bash
modal run --detach cloud/modal_train_modernbert.py --mode verifier-binary --spawn-sweep-all
```

Relaunch app and function call:

```text
ap-JdofnnKLuAq2sjh1J3ALYP
fc-01KT5A7MNB9CGJQT9KM8J92MJH
```

Completed successfully. Collected `55` records into:

```text
results/modernbert_router.csv
```

Five-seed verifier-aware ModernBERT aggregate:

| Lambda | Score | Reward | Cost | API rate | Regret |
|-------:|------:|-------:|-----:|---------:|-------:|
| 0.00 | 0.9677 | **0.9677 +/- 0.0090** | 0.6144 | 45.8% | 0.0128 |
| 0.05 | 0.9529 | **0.9434 +/- 0.0123** | 0.1912 | 13.8% | 0.0259 |
| 0.10 | 0.9498 | **0.9309 +/- 0.0106** | 0.1894 | 13.2% | 0.0271 |
| 0.125 | 0.9136 | **0.9149 +/- 0.0239** | 0.1514 | 11.3% | 0.0374 |
| 0.15 | 0.9393 | **0.9244 +/- 0.0048** | 0.2186 | 14.8% | 0.0223 |
| 0.175 | 0.9268 | **0.9134 +/- 0.0099** | 0.1838 | 13.0% | 0.0281 |
| 0.20 | 0.9498 | **0.9134 +/- 0.0041** | 0.1820 | 13.4% | 0.0236 |
| 0.50 | 0.8759 | **0.8580 +/- 0.0091** | 0.0357 | 3.1% | 0.0365 |
| 1.00 | 0.8521 | **0.8440 +/- 0.0138** | 0.0081 | 0.8% | 0.0236 |
| 2.00 | 0.8502 | **0.8502 +/- 0.0000** | 0.0000 | 0.0% | 0.0026 |
| 5.00 | 0.8502 | **0.8502 +/- 0.0000** | 0.0000 | 0.0% | 0.0000 |

### Finding

ModernBERT is a strong efficient baseline but does not replace Qwen LoRA as the
headline learned router. It is attractive at low cost operating points and
provides a useful contrast: the encoder router is cheaper to train and run, but
the corrected Qwen LoRA frontier remains stronger around the lambda `0.05` to
`0.125` region.

---

## 027 — Router training method decision notes

**Date:** 2026-06-02
**Tags:** `methods`, `router`, `classification`, `ranking`, `offline-bandit`

### Observation

Vanilla REINFORCE is implemented and useful as an ablation, but the routing
dataset is a full-information offline two-action problem: both `LOCAL` and
`API` rewards are available for every cached task.

### Action

Created two method-selection artifacts for choosing the next router objective:

```text
docs/router_training_method_options.md
docs/router_training_method_options.html
```

The options covered are:

- cost-sensitive supervised classification with reward-gap weighting;
- pairwise ranking / preference learning;
- offline contextual bandit expected-reward optimization.

### Outcome

Recommended order for future experiments:

1. reward-gap-weighted Qwen LoRA classification;
2. weighted pairwise ranking;
3. direct expected-reward optimization with entropy and optional KL-to-SFT
   regularization.

---

## 028 — Detached EvalPlus / HumanEval+ generalization

**Date:** 2026-06-02
**Tags:** `evalplus`, `humaneval+`, `mbpp+`, `modal`, `generalization`

### Observation

The milestone explicitly called for EvalPlus / HumanEval+ held-out evaluation.
For routing, this requires more than aggregate pass@1: we need cheap and strong
model completions, base-test verifier outcomes, plus-test held-out outcomes,
and routing-policy cost/reward summaries.

### Action

Added:

```text
scripts/18_evalplus_generalization.py
cloud/modal_evalplus_generalization.py
```

The Modal job runs EvalPlus `humaneval` and `mbpp`, generates one greedy sample
per task for:

```text
cheap:  Qwen/Qwen2.5-Coder-7B-Instruct
strong: Qwen/Qwen2.5-Coder-14B-Instruct
```

It scores base and plus tests separately and evaluates:

- always cheap;
- always strong;
- cheap-then-escalate using cheap base-test failure as the visible verifier;
- sequential hindsight oracle.

Artifacts are persisted under:

```text
evalplus_generalization/qwen25coder_7b_vs_14b/
```

### Outcome

Smoke launches:

```text
ap-S5CSsoD13F7jndS6UpAkKe
ap-ImLL1C29gAsevYwPJBSdac
ap-4Ro0OqmtcatniZZFVBOTkd
ap-EVmNsjukIuckkvVoAlzlXh
```

The first smoke exposed a missing `python-dotenv` dependency. Later smokes
exposed and fixed HumanEval body-only completion indentation: Qwen 14B returned
an indented function body for `HumanEval/0`, and the generic code extractor had
stripped that indentation before appending it to the EvalPlus prompt.

The final smoke `smoke_limit2_v3` completed end-to-end for two HumanEval+ and
two MBPP+ tasks.

Full detached launch:

```bash
modal run --detach cloud/modal_evalplus_generalization.py --spawn
```

Modal app and function call:

```text
ap-VxPJTShbpaZX3jbWk5HAXq
fc-01KT5F2C6A5MY7N70AT3XJED1P
```

Completed and downloaded from Modal volume `cs224r-routing-artifacts`.

Local artifacts:

```text
results/evalplus_generalization.csv
results/evalplus_generalization.json
results/evalplus_humaneval_routing_rows.csv
results/evalplus_mbpp_routing_rows.csv
```

Held-out plus-test summary at `lambda=0`:

| Dataset | Policy | Plus score | Norm. cost | Escalation |
|---------|--------|------------|------------|------------|
| HumanEval+ | always cheap | 0.7927 | 0.4569 | 0.0% |
| HumanEval+ | always strong | 0.7805 | 1.0000 | 100.0% |
| HumanEval+ | cheap-then-escalate | **0.8354** | 0.6435 | 14.6% |
| HumanEval+ | sequential oracle | 0.8415 | 0.4986 | 4.9% |
| MBPP+ | always cheap | 0.7249 | 0.4010 | 0.0% |
| MBPP+ | always strong | 0.7593 | 1.0000 | 100.0% |
| MBPP+ | cheap-then-escalate | **0.7937** | 0.6269 | 17.7% |
| MBPP+ | sequential oracle | 0.8333 | 0.5339 | 10.8% |

Takeaway: the verifier-aware cheap-first rule generalizes beyond the original
MBPP-sanitized cache. It improves plus-test score over both single-arm baselines
on HumanEval+ and MBPP+ while avoiding most strong-model calls. This supports
the final poster/report claim that visible unit-test feedback is a strong
routing signal; it does not by itself prove the learned Qwen router generalizes
to EvalPlus because the EvalPlus run evaluates deterministic routing baselines
and the hindsight oracle.

---

## 029 — EvalPlus with Sonnet 4.6 as the strong arm

**Date:** 2026-06-02
**Tags:** `evalplus`, `humaneval+`, `mbpp+`, `openrouter`, `sonnet`, `generalization`

### Observation

The 7B vs. 14B EvalPlus run in [028](#028-detached-evalplus--humaneval-generalization)
was controlled but did not create a large enough quality gap: Qwen2.5-Coder-14B
was only modestly better on MBPP+ and slightly worse than 7B on HumanEval+.
For the final story, the strong arm should look like the realistic premium model
used in deployment.

### Action

Extended `scripts/18_evalplus_generalization.py` to support an OpenRouter-backed
strong arm and dollar-cost normalization when API token costs are available.
Added a CPU Modal path in `cloud/modal_evalplus_generalization.py`, using the
Modal secret `openrouter` and reusing the already-scored cheap 7B EvalPlus
records from [028](#028-detached-evalplus--humaneval-generalization).

Smoke launch:

```bash
modal run --detach cloud/modal_evalplus_generalization.py \
  --cpu --spawn \
  --output-slug sonnet46_smoke_limit2 \
  --limit 2 \
  --strong-backend openrouter \
  --strong-openrouter-preset claude \
  --cheap-records-slug qwen25coder_7b_vs_14b \
  --strong-max-tokens 1024
```

Full launch:

```bash
modal run --detach cloud/modal_evalplus_generalization.py \
  --cpu --spawn \
  --output-slug qwen25coder_7b_vs_sonnet46 \
  --strong-backend openrouter \
  --strong-openrouter-preset claude \
  --cheap-records-slug qwen25coder_7b_vs_14b \
  --strong-max-tokens 1024
```

Modal app/function:

```text
ap-8nMpPcoMFz0ubXNOGuID1H
fc-01KT5PYDB2YYH79Q9QX2RD5YJQ
```

Local artifacts:

```text
results/evalplus_sonnet46_generalization.csv
results/evalplus_sonnet46_generalization.json
results/evalplus_sonnet46_humaneval_routing_rows.csv
results/evalplus_sonnet46_mbpp_routing_rows.csv
```

### Outcome

Held-out plus-test summary at `lambda=0` with normalized dollar cost:

| Dataset | Policy | Plus score | Norm. API cost | Escalation |
|---------|--------|------------|----------------|------------|
| HumanEval+ | always cheap | 0.7927 | 0.0000 | 0.0% |
| HumanEval+ | always Sonnet 4.6 | 0.9146 | 1.0000 | 100.0% |
| HumanEval+ | cheap-then-escalate | **0.9146** | **0.1921** | 14.6% |
| HumanEval+ | sequential oracle | 0.9329 | 0.1871 | 14.0% |
| MBPP+ | always cheap | 0.7249 | 0.0000 | 0.0% |
| MBPP+ | always Sonnet 4.6 | 0.8228 | 1.0000 | 100.0% |
| MBPP+ | cheap-then-escalate | **0.8254** | **0.2292** | 17.7% |
| MBPP+ | sequential oracle | 0.8624 | 0.1531 | 13.8% |

Token/API cost:

| Dataset | Prompt tokens | Completion tokens | Sonnet API cost |
|---------|---------------:|------------------:|----------------:|
| HumanEval+ | 35,932 | 13,106 | $0.3044 |
| MBPP+ | 47,309 | 20,146 | $0.4441 |
| Total | 83,241 | 33,252 | $0.7485 |

Takeaway: Sonnet 4.6 is a better final-report strong arm than Qwen2.5-Coder-14B.
It creates the intended cheap-vs-premium gap while remaining cheap enough to
evaluate. The verifier-aware cheap-first policy matches or slightly beats
always-Sonnet quality at about 19-23% of normalized API cost.

---

## 030 — Learned Qwen router on EvalPlus / Sonnet 4.6

**Date:** 2026-06-02
**Tags:** `evalplus`, `qwen3.5`, `lora`, `generalization`, `calibration`

### Observation

The poster initially stated that the learned Qwen router had not been evaluated
on EvalPlus/Sonnet. Since [029](#029-evalplus-with-sonnet-46-as-the-strong-arm)
now provides a clean premium strong arm, we can directly test whether the
MBPP-trained Qwen3.5-0.8B verifier-aware router transfers without recalibration.

### Action

Added:

```text
scripts/19_evaluate_qwen_router_evalplus.py
```

and a Modal entrypoint in:

```text
cloud/modal_train_qwen_router.py
```

The script builds EvalPlus verifier-aware router examples from the
Qwen2.5-Coder-7B cheap completions and Sonnet 4.6 routing rows:

```text
[task]
...
[cheap candidate]
...
[visible verifier]
score: ...
error: ...
latency_s: ...
Router decision (LOCAL or API):
```

It evaluates the five persisted `lambda_0p125` Qwen LoRA adapters using their
original MBPP-sanitized validation thresholds. No EvalPlus recalibration is
performed.

Detached launch:

```bash
modal run --detach cloud/modal_train_qwen_router.py --spawn-evalplus-sonnet-eval
```

Modal app/function:

```text
ap-s3kVqmGFgtkGdosatjenVF
fc-01KT5SX59AKA5CP8V2QHJYXDKR
```

Local artifacts:

```text
results/qwen_evalplus_sonnet46.csv
results/qwen_evalplus_sonnet46.json
results/qwen_evalplus_sonnet46_predictions/
```

### Outcome

Evaluation uses `lambda=0.125`, matching the Qwen frontier operating point.

Best seed by reward:

| Dataset | Seed | Score | Norm. API cost | Reward | Escalation |
|---------|-----:|------:|---------------:|-------:|-----------:|
| HumanEval+ | 0 | 0.9146 | 0.2096 | 0.8884 | 16.5% |
| MBPP+ | 0 | 0.8228 | 0.2488 | 0.7917 | 19.8% |
| Combined | 0 | 0.8506 | 0.2369 | 0.8209 | 18.8% |

Corresponding deterministic baselines at `lambda=0.125`:

| Dataset | Policy | Score | Norm. API cost | Reward | Escalation |
|---------|--------|------:|---------------:|-------:|-----------:|
| HumanEval+ | cheap-then-escalate | 0.9146 | 0.1921 | 0.8906 | 14.6% |
| HumanEval+ | oracle sequential | 0.9329 | 0.1871 | 0.9095 | 14.0% |
| MBPP+ | cheap-then-escalate | 0.8254 | 0.2292 | 0.7967 | 17.7% |
| MBPP+ | oracle sequential | 0.8624 | 0.1531 | 0.8433 | 13.8% |

Across all five seeds:

| Dataset | Mean score | Mean cost | Mean reward | Mean escalation | Notable failure |
|---------|-----------:|----------:|------------:|----------------:|-----------------|
| HumanEval+ | 0.8927 | 0.2737 | 0.8585 | 22.4% | seed 3 under-escalates |
| MBPP+ | 0.8058 | 0.2566 | 0.7737 | 20.9% | seed 3 under-escalates |
| Combined | 0.8328 | 0.2617 | 0.8001 | 21.3% | seed 3 under-escalates |

Takeaway: the learned Qwen router transfers partially, with seed 0 close to the
deterministic cheap-then-escalate baseline. However, it does not beat the simple
visible-test rule on EvalPlus/Sonnet, and seed 3 shows a clear threshold
calibration shift: the MBPP-calibrated threshold `0.53125` under-escalates on
EvalPlus. This strengthens the final-report conclusion that verifier feedback is
the dominant signal, while learned routers need more robust calibration for
cross-benchmark deployment.

---

## 031 — Five-seed Qwen ensemble vs cheap-then-escalate

**Date:** 2026-06-08
**Tags:** `qwen3.5`, `ensemble`, `calibration`, `modal`, `results`, `cheap-first`

### Action

Implemented five-seed probability ensembling with validation recalibration:

- [`routing/qwen_ensemble.py`](../routing/qwen_ensemble.py)
- [`scripts/21_evaluate_qwen_ensemble.py`](../scripts/21_evaluate_qwen_ensemble.py)
- Modal entrypoint: `modal run --detach cloud/modal_train_qwen_router.py --spawn-qwen-ensemble-eval`

Modal app `ap-h2Ei3jCBg7Y3S2aRtV4Bu6` completed successfully. Artifacts on volume
`qwen_router_ensemble/verifier-binary/lambda_0p125/`.

Full comparison table:
[`results/qwen_ensemble/comparison_vs_cheap_then_escalate.md`](../results/qwen_ensemble/comparison_vs_cheap_then_escalate.md)

### Outcome

At **λ = 0.125** (verifier-binary Qwen3.5-0.8B LoRA, seeds 0–4):

**MBPP held-out test**

| Policy | Pass rate | Norm. cost | Reward | Esc. | Regret |
|--------|----------:|-----------:|-------:|-----:|-------:|
| cheap-then-escalate | **0.958** | **0.257** | 0.926 | **16.9%** | **0.018** |
| Qwen single-seed mean | 0.965 | 0.317 | 0.925 | 20.6% | 0.028 |
| Qwen 5-seed ensemble + recal | 0.965 | 0.305 | **0.927** | 21.8% | 0.025 |

Ensemble improves reward only marginally (+0.001 vs cheap-then-escalate) at higher
cost (+0.048 normalized) and higher escalation (+5 pp). Cheap-then-escalate remains
the stronger verifier-aware default on in-domain MBPP.

**EvalPlus HumanEval+ (test split)**

| Policy | Pass rate | Norm. cost | Reward | Esc. |
|--------|----------:|-----------:|-------:|-----:|
| cheap-then-escalate (full) | 0.915 | 0.192 | 0.891 | 14.6% |
| Qwen 5-seed ensemble + EvalPlus recal | **0.919** | **0.139** | **0.901** | 14.0% |

This is the clearest ensemble win: after EvalPlus validation recalibration, the
learned router matches or beats cheap-then-escalate on pass rate while using less
normalized API cost.

**EvalPlus MBPP+ and combined (test split)**

Ensemble + recal does **not** beat cheap-then-escalate on MBPP+ (0.817 vs 0.825
pass) or combined reward (0.821 vs 0.825).

### Takeaway

1. **Ensembling helps stability** on MBPP (lower regret vs single-seed mean) but
   does not displace cheap-then-escalate in-domain.
2. **Recalibration is mandatory for transfer** — HumanEval+ improves sharply;
   MBPP+ does not.
3. **Cheap-then-escalate remains the production default** for verifier-aware
   routing; ensemble + recal is an optional refinement when deploying learned
   Qwen routers cross-benchmark.

Supports pivot in [`docs/code_router_plan.md`](code_router_plan.md): verifier
cascade as default; learned routers need calibration infrastructure, not just
more SFT.

---

## 032 — Mentor feedback: novelty positioning and external baselines

**Date:** 2026-07-01  
**Tags:** `related-work`, `external-baselines`, `positioning`, `report`

### Observation

Course feedback requested stronger related-work positioning (explicit X/Y/Z contrasts vs.
FrugalGPT, RouteLLM, CodeT, self-debugging), a clearer central contribution claim, adapted
external baseline comparisons, and honest framing of when learned routers do and do not beat
cheap-then-escalate.

### Action

- Expanded `final_report/final.tex` Related Work with positioning table and X/Y/Z contrasts.
- Reframed contributions around verifier-aware post-generation routing as the central claim.
- Added `routing/external_baselines.py`, `scripts/22_external_baselines.py`, and
  `scripts/23_error_type_routing_analysis.py`.
- Implemented FrugalGPT-analog (pre-gen length + post-gen soft threshold) and RouteLLM-analog
  (prompt logistic) policies plus hybrid verifier+learned baseline.
- Promoted HumanEval+ ensemble+recal win into `tab:ensemble`; added SWE-bench future-work
  paragraph in Limitations.
- Updated `poster/main.tex` messaging to match.

### Outcome

Reproducible external-baseline and borderline-task analysis scripts; report now positions the
project against prior routing/cascade/execution-feedback literature and reports both the
HumanEval+ learned-router win and MBPP/MBPP+ negative transfer honestly.

---

```markdown
## NNN — Title

**Date:** YYYY-MM-DD  
**Tags:** `tag1`, `tag2`

### Observation
...

### Hypothesis
...

### Action
...

### Outcome
...
```
