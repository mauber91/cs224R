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
| [001](#001-low-pass-rates-and-expensive--cheap) | 2026-05-22 | Low pass rates; expensive ≤ cheap | Fixes 1–4 applied; re-run pending |
| [002](#002-token-usage-ledger) | 2026-05-22 | Token / cost tracking per run | Implemented |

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

*Pending re-collection after fixes 1–4.*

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

*Fill in after setting OpenRouter $/1M rates in `.env` and summarizing the DeepSeek run.*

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

*Pending full `collect_all_models.sh` after local smoke.*

---

## 004b — Dual vLLM on DGX Spark

**Date:** 2026-05-22  
**Tags:** `infra`, `dgx`, `vllm`

### Observation

7B and 9B run side-by-side: Coder-7B `:8000` (`gpu-memory-utilization 0.25`, `enforce-eager`, 8K ctx) + Qwen3.5-9B `:8001` (`0.15`, 16K ctx). `/metrics` showed no queueing; 9B slowness was client `max_tokens=1024` fill, not coexistence failure.

### Action

- Documented launch lines in `docs/dgx_vllm.md`.
- `MID_MAX_TOKENS=512` for 9B client in `routing/models.py`.

### Outcome

Both models stable on GB10 (~58 GB / 121 GB combined). ~12.3 tok/s (7B) and ~12.7 tok/s (9B). Final vLLM flags in `docs/dgx_vllm.md` (7B: 0.15 eager 4K; 9B: 0.25 prefix-cache thinking-off 4K).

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
