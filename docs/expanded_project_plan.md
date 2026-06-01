# Expanded Final Project Plan - Verifier-Aware Multi-Tier Routing

## Research question

Can a compact routing policy approach the quality of strong code-generation
models while reducing dollar cost and latency by using frozen generation
models, executable verifiers, and sequential escalation?

The final project should distinguish three increasingly capable settings:

1. **Prompt-only binary routing:** choose between local 7B and API before
   generation.
2. **Verifier-aware binary routing:** run local 7B, execute visible tests, then
   accept or escalate to API.
3. **Verifier-aware multi-tier routing:** choose or escalate among local 1.5B,
   local 7B, local 9B, and API.

The milestone's binary MBPP study remains the reference baseline. New work
extends it; do not repeat the completed six-model MBPP collection unless a
generation setting changes.

## Policy families

| Policy | Inputs | Training | Purpose |
|---|---|---|---|
| Always cheap / always API | none | none | Endpoint baselines |
| Prompt length heuristic | prompt length | none | Simple deployable baseline |
| Cheap then escalate | visible verifier score | none | Strong verifier-aware baseline |
| Logistic oracle imitation | prompt features, lambda | supervised | Low-capacity learned baseline |
| Compact neural router | prompt, visible tests, lambda | supervised | Semantic routing model |
| Qwen3.5 router | same as neural router | LoRA SFT | Primary small-LM router |
| REINFORCE router | same as neural router | contextual bandit | Direct reward optimization |
| Sequential router | prompt, generated code, verifier state, lambda | supervised + offline RL | Multi-step extension |

Generation models stay frozen. "Training the router" means fitting one of the
policy models above, including optional LoRA fine-tuning of a sub-2B router
model. Fine-tuning the code-generation models is out of scope unless the
routing study is already complete.

## Data contracts

Every generated completion should be cached using:

```text
(benchmark, task_id, model_id, temperature, seed, prompt_hash, generation_config_hash)
```

Every scored completion should retain:

```text
visible_score, hidden_score, full_score, error_type, timeout,
prompt_tokens, completion_tokens, latency_s, finish_reason, cost_usd
```

Visible verifier tests must never be included in the held-out score. MBPP
experiments use the first assertion shown in the prompt as visible and the
remaining assertions as held out. Final claims should use MBPP-EvalPlus and
HumanEval+ because their augmented hidden tests reduce leakage risk.

## Evaluation

Report the pre-registered lambda grid:

```text
{0, 0.05, 0.1, 0.2, 0.5, 1, 2, 5}
```

For each policy and lambda, report:

- hidden-test score and pass-all rate
- normalized cost and raw USD
- latency
- expensive-call rate
- reward and regret to oracle
- missed escalations and wasted escalations
- paired-bootstrap 95% confidence intervals over tasks

Use one documented normalized-cost scale across figures. Also report raw USD
and latency so conclusions are not artifacts of normalization.

## Experiment sequence

### Phase 1 - Cached MBPP analysis

1. Repair supervised binary routing on the milestone CSVs.
2. Rescore cached MBPP generations with visible/hidden separation.
3. Add cheap-then-escalate to the baseline suite.
4. Add paired bootstrap confidence intervals.
5. Train prompt-only supervised and REINFORCE routers across lambda.

The repository provides `routing/bandit_data.py` as the tested data boundary
for REINFORCE. The policy-gradient update itself is student-authored to comply
with the course AI tools policy for essential RL algorithm implementation.

### Phase 2 - Compact neural router

1. Add a compact encoder classifier as the primary neural router.
2. Add verifier-aware features: visible score, error type, generated-code
   length, latency, and optional completion embedding.
3. Compare prompt-only and verifier-aware variants.
4. Run at least five seeds and calibrate escalation thresholds on validation
   tasks.
5. Fine-tune `Qwen/Qwen3.5-0.8B` with LoRA as the primary small-LM router.
6. Fine-tune `Qwen/Qwen3.5-2B` as the capacity-scaling ablation.

The first encoder baseline is `answerdotai/ModernBERT-base` (149M parameters):
it is small enough for cheap multi-seed runs and was pretrained on text and
code. Keep it as an efficient baseline, not the headline learned router.

The headline learned router should be `Qwen/Qwen3.5-0.8B`: it is a genuinely
small language model while remaining comfortably below the 2B target. Use
`Qwen/Qwen3.5-2B` to test whether additional router capacity materially
improves the quality-cost frontier. Start with text-only LoRA SFT that emits
`ACCEPT` or `ESCALATE`; do not include images or hidden-test outcomes in the
router input. Add the student-authored REINFORCE update only after SFT is
stable.

### Phase 3 - Multi-tier and sequential routing

1. Reuse cached `{7B, 9B, API}` outcomes for an immediate three-arm study.
2. Optionally collect a smallest local generation tier on Modal or DGX. This
   is separate from fine-tuning Qwen3.5 as the router.
3. Evaluate whether adding that generation tier improves the oracle and
   learned-policy frontiers.
4. Add sequential policies that observe verifier state before escalating.
5. Compare one-step contextual-bandit and multi-step formulations.

### Phase 4 - Held-out benchmarks and reproducibility

1. Add MBPP-EvalPlus rescoring.
2. Add HumanEval+ held-out collection.
3. Pin Modal image dependencies and model revisions.
4. Re-run final open-model experiments on Modal.
5. Freeze artifacts for poster and final report.

## Modal budget

Use the $500 credit primarily for reproducible inference:

| Workload | Budget |
|---|---:|
| MBPP-EvalPlus / HumanEval+ open-model inference | $150 |
| Small-tier generation collection and multi-seed runs | $100 |
| Compact-router training and ablations | $75 |
| Pinned reproduction runs | $100 |
| Buffer | $75 |

## Immediate definition of done

- `scripts/03_supervised_router.py` runs against `data/mbpp_routing_qwen.csv`.
- Cached MBPP rows have separate visible and hidden scores.
- Cheap-then-escalate metrics are reproducible from a script.
- Binary policy tables cover the full lambda grid.
- Confidence intervals and tests protect metric calculations.
