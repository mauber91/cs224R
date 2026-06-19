# Qwen Five-Seed Ensemble vs Cheap-Then-Escalate

**Modal run:** `evaluate_qwen_ensemble_adapters` (detached)  
**App:** `ap-h2Ei3jCBg7Y3S2aRtV4Bu6`  
**Artifacts:** `cs224r-routing-artifacts/qwen_router_ensemble/verifier-binary/lambda_0p125/`  
**Local summary:** [`summary.json`](summary.json)  
**Operating point:** λ = 0.125, verifier-binary Qwen3.5-0.8B LoRA (seeds 0–4)

## Method notes

| Policy | Inference signal | Calibration |
|--------|------------------|-------------|
| **cheap-then-escalate** | Run cheap model first; escalate if **visible** unit tests fail | None (deterministic rule) |
| **Qwen single-seed mean** | Prompt + cheap code + visible verifier → learned LOCAL/API | Per-seed MBPP validation threshold |
| **Qwen 5-seed ensemble + recal** | Same verifier-aware state; **mean P(API)** over 5 adapters | Single threshold on validation split |

**EvalPlus caveat:** Qwen ensemble numbers below use the **held-out test split** (`stable_split` on task_id). Cheap-then-escalate baselines use the **full benchmark** from [`evalplus_sonnet46_generalization.json`](../evalplus_sonnet46_generalization.json) and [entry 030](../../docs/research_log.md#030-learned-qwen-router-on-evalplus--sonnet-46) — not identical splits, but directionally comparable.

**MBPP:** Both policies evaluated on the same held-out test split from `data/router_datasets/verifier-binary/lambda_0p125/`.

---

## MBPP-sanitized (held-out test, n ≈ 103)

| Policy | Pass rate | Norm. cost | Reward @ λ=0.125 | Esc. rate | Regret |
|--------|----------:|-----------:|-----------------:|----------:|-------:|
| **cheap-then-escalate** | **0.958** | **0.257** | 0.926 | **16.9%** | **0.018** |
| Qwen single-seed mean | 0.965 | 0.317 | 0.925 | 20.6% | 0.028 |
| Qwen 5-seed ensemble + recal | 0.965 | 0.305 | **0.927** | 21.8% | 0.025 |

**vs cheap-then-escalate:** Ensemble improves reward marginally (+0.001) but uses **more API calls** (+5 pp escalation) and **higher cost** (+0.048 normalized). Cheap-then-escalate still wins on pass rate at lower cost. Ensemble reduces regret vs single-seed mean (−0.003) and cost (−0.012).

---

## EvalPlus HumanEval+ (164 tasks)

| Policy | Pass rate | Norm. cost | Reward @ λ=0.125 | Esc. rate | Regret |
|--------|----------:|-----------:|-----------------:|----------:|-------:|
| cheap-then-escalate (full) | 0.915 | 0.192 | 0.891 | 14.6% | — |
| Qwen single-seed mean (test split) | 0.919 | 0.258 | 0.886 | 24.9% | 0.025 |
| Qwen ensemble + MBPP threshold (test) | 0.893 | 0.274 | 0.858 | 22.4% | 0.051 |
| **Qwen 5-seed ensemble + EvalPlus recal (test)** | **0.919** | **0.139** | **0.901** | **14.0%** | **0.010** |

**vs cheap-then-escalate:** After EvalPlus validation recalibration, ensemble **matches** cheap-then-escalate pass rate (0.919 vs 0.915) at **lower cost** (0.139 vs 0.192) and **higher reward** (0.901 vs 0.891). This is the clearest win for ensemble + recalibration. Without recalibration (MBPP threshold), the learned router underperforms.

---

## EvalPlus MBPP+ (378 tasks)

| Policy | Pass rate | Norm. cost | Reward @ λ=0.125 | Esc. rate | Regret |
|--------|----------:|-----------:|-----------------:|----------:|-------:|
| cheap-then-escalate (full) | **0.825** | 0.229 | **0.797** | 17.7% | — |
| Qwen single-seed mean (test split) | 0.817 | 0.211 | 0.790 | 15.9% | 0.046 |
| Qwen ensemble + MBPP threshold (test) | 0.825 | 0.229 | 0.797 | 17.7% | 0.047 |
| Qwen 5-seed ensemble + EvalPlus recal (test) | 0.817 | 0.199 | 0.792 | 14.7% | 0.050 |

**vs cheap-then-escalate:** Ensemble + recal does **not** beat the simple rule on MBPP+ (lower pass, similar reward). Cheap-then-escalate remains strongest here.

---

## EvalPlus combined (542 tasks, test split)

| Policy | Pass rate | Norm. cost | Reward @ λ=0.125 | Esc. rate | Regret |
|--------|----------:|-----------:|-----------------:|----------:|-------:|
| cheap-then-escalate (full, λ=0.125) | 0.852 | 0.218 | 0.825 | 16.8% | — |
| Qwen single-seed mean (test split) | 0.848 | 0.177 | 0.826 | 14.2% | 0.038 |
| Qwen ensemble + MBPP threshold (test) | 0.852 | 0.218 | 0.825 | 16.8% | 0.038 |
| Qwen 5-seed ensemble + EvalPlus recal (test) | 0.845 | 0.190 | 0.821 | 15.5% | 0.043 |

**vs cheap-then-escalate:** On combined EvalPlus test split, ensemble + recal **does not** beat cheap-then-escalate on reward or pass rate. Single-seed mean achieves similar reward at lower cost but with split mismatch vs full-benchmark baseline.

---

## Summary verdict

| Benchmark | Best policy | Takeaway |
|-----------|-------------|----------|
| MBPP (in-domain) | **cheap-then-escalate** | Near-oracle at lower cost; ensemble only ties on reward |
| HumanEval+ (transfer) | **ensemble + EvalPlus recal** | Beats cheap-then-escalate on reward and cost after recalibration |
| MBPP+ (transfer) | **cheap-then-escalate** | Simple rule still wins |
| Combined EvalPlus | **cheap-then-escalate** | No learned advantage after recalibration |

**Bottom line:** Five-seed ensembling + validation recalibration is a **deployment win on HumanEval+** (fixes calibration shift) but **does not replace cheap-then-escalate** as the default verifier-aware policy on MBPP or MBPP+. For cross-benchmark deployment, treat recalibration as mandatory; ensembling alone is insufficient.

---

## Cheap-then-escalate baseline sources

| Benchmark | Source |
|-----------|--------|
| MBPP | [`final_report/tables/local_cost_sensitivity.csv`](../../final_report/tables/local_cost_sensitivity.csv) @ λ=0, local_cost=0; reward @ λ=0.125 = score − 0.125 × cost |
| EvalPlus | [`evalplus_sonnet46_generalization.json`](../evalplus_sonnet46_generalization.json) + [research log 030](../../docs/research_log.md#030-learned-qwen-router-on-evalplus--sonnet-46) @ λ=0.125 |

## Qwen ensemble source

Generated by [`scripts/21_evaluate_qwen_ensemble.py`](../scripts/21_evaluate_qwen_ensemble.py) via Modal on 2026-06-08.
