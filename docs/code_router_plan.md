# Code Router Plan

**Pre-generation code-routing model — publishable, industry-usable, Walmart-deployable**

## Overview

Build **`code-router`**: a small, code-specialized classifier that reads a coding prompt (no execution) and predicts whether a **CHEAP self-hosted model** is sufficient or an **EXPENSIVE API model** is needed. Train on public benchmarks for reproducibility/publishability, package as a tier-configurable library with a hybrid (self-hosted cheap + API expensive) serving adapter, and ship a deployment track for company-wide adoption.

## Confirmed scope

| Decision | Choice |
|----------|--------|
| **Tiers** | Hybrid — self-hosted cheap model + external API expensive model |
| **Data** | Public coding benchmarks only (fully publishable, reproducible) |
| **Routing** | Pre-generation, prompt-only at inference (offline pass/fail logs only used to build training labels) |

---

## Why this differs from the graded report

The CS224R report's headline policy was a **post-generation verifier cascade** (`cheap-then-escalate`), which is near-oracle but requires running code. This pivot targets the harder, more broadly useful **pre-generation** regime, where the report's own evidence shows prompt-only routers are weak.

The contribution is making that prompt-only router actually good via:

- Code-specialized backbone
- Outcome-derived labels with reward-gap weighting
- Ensemble + calibration
- Multi-benchmark training

```mermaid
flowchart LR
    P[Coding prompt] --> R["code-router (<=1.5B, prompt-only)"]
    R -->|cheap sufficient| C[Self-hosted cheap model]
    R -->|needs expensive| E[API expensive model]
    C --> O[Code output]
    E --> O
    L[Offline pass/fail logs] -.training labels.-> R
```

---

## Phase 1 — Data foundation (prompt-only, multi-benchmark)

**Goal:** A clean prompt-only routing dataset across several public benchmarks with outcome-derived labels.

### Tasks

- Reuse [`scripts/01_collect.py`](../scripts/01_collect.py) to log CHEAP and EXPENSIVE outcomes per prompt; reuse the JSONL cache keyed by `(model_id, task_id, temperature, seed, prompt_hash)`.
- Add benchmarks beyond MBPP/EvalPlus: at minimum **LiveCodeBench** or **BigCodeBench** (harder, less saturated), to diversify difficulty.
- Extend [`routing/router_dataset.py`](../routing/router_dataset.py) `prompt_binary_example` to emit production-grade labels:
  - **`cheap_sufficient`** = 1 if cheap passes hidden/plus tests, else 0
  - **`needs_expensive`** = 1 if cheap fails AND expensive passes; drop ambiguous rows (both fail, or tie)
  - Keep **`reward_gap`** = `escalate_reward - accept_reward` for weighting/ranking
- Export via [`scripts/08_export_router_dataset.py`](../scripts/08_export_router_dataset.py) `--mode prompt-binary`; the input text is **prompt + light static metadata only** (language, n_visible_tests, signature count) — never cheap code or verifier output.

### Label definitions

| Label | Definition | Use |
|-------|------------|-----|
| `cheap_sufficient` | Cheap model gets full pass (hidden/plus tests) | "Can we skip expensive?" |
| `needs_expensive` | Cheap fails, expensive passes | Direct routing target |
| `reward_gap` | `score_expensive - score_cheap` | Weighting / ranking loss |

---

## Phase 2 — Model: code-specialized classifier

**Goal:** Pick a small backbone with the right inductive bias for code difficulty.

### Primary model

- **`Qwen2.5-Coder-0.5B` / `1.5B`** with a 2-logit sequence-classification head (not generative LOCAL/API tokens).
- This is a **new training path**; current [`routing/qwen_router.py`](../routing/qwen_router.py) does next-token decoding, which is an awkward fit for classification.

### Baselines (for the paper)

| Baseline | Source |
|----------|--------|
| ModernBERT-base | [`routing/semantic_router.py`](../routing/semantic_router.py) `train_modernbert_router` |
| Logistic + hand features | [`scripts/03_supervised_router.py`](../scripts/03_supervised_router.py), [`routing/router_features.py`](../routing/router_features.py) |

### Reuse from existing repo

- Calibration / eval / bootstrap: [`routing/router_calibration.py`](../routing/router_calibration.py), [`routing/bootstrap.py`](../routing/bootstrap.py)
- Ensemble helpers: [`routing/qwen_ensemble.py`](../routing/qwen_ensemble.py)

---

## Phase 3 — Training objective + calibration

**Goal:** Overcome class imbalance and calibration shift (the two failure modes the report identified).

### Training

- Replace plain SFT/CE with **reward-gap-weighted loss** and/or **pairwise ranking loss** (see [`docs/router_training_method_options.md`](router_training_method_options.md)).
- Optionally: offline expected-reward objective.
- **No REINFORCE as primary** — sparse rewards + offline full-information favor supervised/ranking methods.
- Hard-example emphasis on the slice where prompts are deceptively easy (cheap looks fine but fails) vs genuinely hard.

### Calibration (first-class subsystem)

- 3–5 seed probability ensemble
- Per-benchmark validation threshold
- Operating point set by target escalation budget or λ

---

## Phase 4 — Evaluation (publication-grade)

**Goal:** Rigorous, multi-benchmark, honest-about-limits results.

### Metrics

- **Pareto:** pass rate vs normalized cost; also **dollar cost** and **latency P50/P99** (hybrid tiers make dollars meaningful)
- **Baselines:** always-cheap, always-expensive, prompt-length heuristic, logistic features, RouteLLM-style prompt router
- **Transfer:** train on subset of benchmarks, test held-out benchmark; report calibration with/without recalibration
- **Stats:** paired-bootstrap 95% CIs ([`routing/bootstrap.py`](../routing/bootstrap.py)), seed std across 5 seeds

### Headline target framing

> "At X% of always-expensive quality, route to expensive on only Y% of prompts vs Z% for the length heuristic."

### What we do NOT claim

- Prompt-only will **not** beat a verifier cascade (different information).
- Success = beating length/logistic/RouteLLM-style baselines and recovering meaningful oracle savings.

---

## Phase 5 — Library packaging (`code-router`)

**Goal:** One-import, tier-configurable, industry-usable package (aligns with [`docs/post_paper_plan.md`](post_paper_plan.md)).

### API sketch

```python
from code_router import Router
from code_router.clients import VLLMClient, OpenRouterClient

router = Router(
    policy="prompt_classifier",
    cheap=VLLMClient(base_url="...", model="Qwen2.5-Coder-7B-Instruct"),
    expensive=OpenRouterClient(model="anthropic/claude-sonnet-4"),
    calibrate_on=validation_set,
    ensemble_seeds=[0, 1, 2, 3, 4],
)

decision = router.route(prompt)
# -> {tier: "cheap"|"expensive", p_expensive: float, threshold: float}
```

### Deliverables

- Client adapters for hybrid setup: self-hosted cheap (vLLM/OpenAI-compatible) + API expensive (OpenRouter/Anthropic/OpenAI), reusing patterns in [`routing/config.py`](../routing/config.py)
- Outcome logging hook for continuous improvement
- Eval helpers ported from phase-1 scripts
- Reproduction recipe on Modal (extend [`cloud/modal_train_qwen_router.py`](../cloud/modal_train_qwen_router.py))
- Pinned deps; `reproduce_paper.py`

### Non-goals (v0.1)

- No web UI / dashboard
- No model fine-tuning (routing only)
- No async/streaming API
- No PyPI before README has two end-to-end examples that run on a fresh machine in under 10 minutes

---

## Phase 6 — Walmart deployment track

**Goal:** Clear path to company-wide adoption without compromising the public paper.

### Architecture

- **Hybrid serving:** cheap tier in-house (data stays internal); expensive tier via approved API vendor with data-handling controls
- **Budget/SLA controls:** configurable escalation budget, max-spend guardrails, fallback-to-cheap on API failure/timeout
- **Monitoring:** log prompt features, decision, `p_expensive`, and (when available) downstream accept/edit/CI signals for periodic recalibration on internal traffic

### Rollout

1. **Shadow mode** — log decisions without changing routing
2. **A/B** vs always-expensive and vs length heuristic
3. **Phased enablement** by team/product

### Internal fine-tune (separate track)

- Not part of the public paper
- Reuses same `code-router` code and API
- Trains on Walmart-internal prompts/logs when available

---

## Phase 7 — Publication

**Goal:** Workshop / short-paper-ready artifact.

### Claim

> A code-specialized sub-1.5B prompt-only router, trained on offline outcome labels, recovers a large fraction of oracle cost savings on held-out coding benchmarks without runtime verification; we characterize where it helps and the calibration recipe required.

### Required content

- Ablations: no code-specialization, no ensemble, no recalibration, prompt-only vs +metadata
- Paired-bootstrap CIs, transfer results
- Open weights + reproduction script

### Honest scope

Pre-generation routing is an open problem; we advance it. We do **not** claim to beat verifier cascades where execution is available.

---

## Key risks / honest expectations

| Risk | Mitigation |
|------|------------|
| Prompt-only won't beat verifier cascade | Different information; success = beat prompt baselines |
| Vague greenfield prompts hard | Broader training distribution (more benchmarks) |
| Calibration shift across benchmarks/traffic | Ensemble + per-target recalibration mandatory |

---

## Suggested timeline

| Phase | Focus | Deliverable |
|-------|-------|-------------|
| 1 | Data | Multi-benchmark prompt-only JSONL with `cheap_sufficient` labels |
| 2 | Model | Qwen2.5-Coder classification-head trainer |
| 3 | Training | Reward-gap / ranking loss + ensemble calibration |
| 4 | Eval | Pareto + baselines + CIs + transfer |
| 5 | Library | `code-router` package + reproduction |
| 6 | Walmart | Shadow → A/B → rollout playbook |
| 7 | Paper | Workshop submission + open weights |

---

## First concrete step

1. Export a **prompt-only, multi-benchmark dataset** with `cheap_sufficient` / `needs_expensive` labels from the existing cache.
2. Train a **`Qwen2.5-Coder-0.5B` classification-head router** with reward-gap weighting.
3. Compare against ModernBERT and logistic baselines with bootstrap CIs.

---

## Related docs

- [`docs/post_paper_plan.md`](post_paper_plan.md) — library API draft, verifier abstraction
- [`docs/router_training_method_options.md`](router_training_method_options.md) — weighted CE, ranking loss, expected-reward objectives
- [`docs/research_log.md`](research_log.md) — phase-1 experiment history
