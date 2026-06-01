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
- Start with text-only LoRA SFT producing `ACCEPT` or `ESCALATE`.
- Add the student-authored REINFORCE update only after the supervised Qwen
  router is stable.

The 0.8B checkpoint keeps the deployable-router claim clean and leaves enough
Modal budget for five-seed prompt-only and verifier-aware experiments. The 2B
checkpoint tests whether extra router capacity closes a meaningful part of
the remaining oracle gap.

---

## Template for new entries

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
