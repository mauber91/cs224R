# Prompt-Only Code-Model Router: Clean-Slate Plan

## 1. Objective

Build a router that reads a coding task before any solution is generated and
selects the model with the best expected cost-quality utility.

The initial action set is binary:

- `LOCAL`: an inexpensive locally hosted code model;
- `FLAGSHIP`: a stronger hosted model with greater monetary cost and latency.

The router should not learn an abstract `simple` versus `complex` label.
Difficulty is model-dependent: a task may be easy for one local model but hard
for another. Instead, the router predicts each candidate model's probability
of solving the task and derives the action from those predictions.

For task `x` and model `m`, define:

```text
utility(x, m; lambda) = P(pass | x, m) - lambda * expected_cost(x, m)
```

The selected model is:

```text
argmax_m utility(x, m; lambda)
```

The same predictions can also support a constrained decision rule: choose the
cheapest model whose calibrated success probability exceeds a required quality
threshold.

## 2. Research questions

1. How accurately can task text alone predict whether each generation model
   will pass private tests?
2. How much cost can prompt-only routing save at a fixed quality target?
3. Does model-conditional outcome prediction transfer to a new benchmark or a
   changed model pair?
4. Does a compact encoder router perform as well as a small causal language
   model while adding less latency?
5. Which task families produce genuine model complementarity rather than a
   simple global ranking of models?

## 3. Predeclared experimental setting

Before new collection, freeze:

- exact benchmark repositories, revisions, task filters, and evaluators;
- exact local and flagship model revisions;
- prompts and system messages;
- generation seeds, temperature, top-p, token limits, and retry policy;
- execution limits and sandbox image;
- token prices, local GPU accounting, and latency measurement rules;
- the primary quality target or cost penalty;
- train, calibration, and test partitions;
- primary router and baseline list.

The primary model pair must have a meaningful capability and cost gap. A pilot
should reject pairs whose measured quality ordering is unstable, such as two
nearby local models that frequently trade places across small samples.

## 4. Data design

### 4.1 Benchmarks

Use multiple sources so the router is not trained on a few hundred nearly
homogeneous tasks.

- LiveCodeBench: temporally recent primary evaluation.
- BigCodeBench: replication and broader task structure.
- EvalPlus: continuity and auxiliary training data where licensing permits.
- Existing MBPP artifacts: development and regression testing only.

The pinned LiveCodeBench v4-v6 adapter in this repository currently provides
442 eligible tasks with public verifier tests and fixed private evaluation
tests. For the prompt-only study, only the prompt and task metadata are router
inputs; private outcomes are labels.

### 4.2 Outcome matrix

Collect a full-information matrix rather than only logging the model chosen by
the router:

```text
task x candidate model x generation replicate
```

For each cell retain:

- exact prompt and prompt hash;
- benchmark and model revisions;
- generation seed and configuration hash;
- raw generation and extracted code;
- private pass-all and fractional test score;
- error class and timeout status;
- prompt and completion tokens;
- monetary and normalized cost;
- generation and evaluation latency.

Use at least three generation replicates per task and model. Five replicates
are preferable for the smaller model-selection pilot because they give a less
discrete estimate of success probability.

### 4.3 Partitions

Split by task, never by generation. Every replicate and model outcome for one
task must remain in the same partition.

Prefer a temporal design:

- training: older tasks and auxiliary benchmarks;
- calibration: later tasks not used for model fitting;
- primary test: newest frozen task window;
- transfer test: separate benchmark and second model pair.

No threshold, feature, or architecture choice may use primary-test outcomes.

## 5. Learning targets

### 5.1 Primary target

For every task-model pair, estimate a calibrated probability of private
pass-all:

```text
p_local = P(local model passes all private tests | task)
p_flagship = P(flagship model passes all private tests | task)
```

Train on replicate-level binary outcomes or a beta-binomial target. Avoid
reducing all replicates to one brittle hard label.

### 5.2 Auxiliary targets

Optional multi-task heads may predict:

- expected fractional test score;
- probability of syntax, runtime, timeout, and wrong-answer failures;
- expected output tokens;
- expected generation latency;
- expected monetary cost.

These heads should be retained only if validation shows that they improve
calibration or routing utility.

### 5.3 Loss

Begin with calibrated binary cross-entropy or Brier loss. Add reward-gap
weighting so consequential examples matter more:

```text
weight(x) = abs(realized_utility_local - realized_utility_flagship)
```

Tasks where both models succeed or both fail receive less weight than tasks
where selecting the wrong model changes quality substantially.

Do not begin with policy gradients. Because outcomes from every action are
collected offline, supervised outcome modeling uses more information and is
easier to validate.

## 6. Router architecture ladder

Evaluate architectures in increasing complexity:

1. prompt-length and task-metadata heuristic;
2. logistic regression on handcrafted prompt features;
3. gradient-boosted trees on the same features;
4. frozen text/code embeddings plus logistic or MLP heads;
5. ModernBERT-base with per-model probability heads;
6. Qwen3-Embedding-0.6B with a compact prediction head;
7. Qwen3.5-0.8B LoRA with a classification or regression head.

The primary deployment-oriented candidate should be an encoder model because
the task is classification rather than generation. ModernBERT-base is a useful
149M starting point. Qwen3.5-0.8B remains an important comparison because the
repository already contains a functioning LoRA pipeline and prior results.

For the Qwen router, prefer explicit probability heads over predicting the
next vocabulary token `LOCAL` or `API`. The latter works, but its probabilities
were seed-sensitive and required benchmark-specific threshold calibration.

## 7. Model-conditional formulation

Avoid hard-coding one output neuron per permanent model if transfer to new
models is part of the claim. Score a task-model pair:

```text
[task]
problem statement and starter code

[candidate model]
model family, size, context limit, cost tier, serving type
```

The router outputs the probability that this candidate will solve the task.
At inference, score each available model and apply the utility rule.

Compare this transferable formulation against the simpler pair-specific
two-head model. The pair-specific model may perform better in distribution and
is a valid deployment choice even if the model-conditional version transfers
better.

## 8. Baselines and oracles

Required policies:

- always local;
- always flagship;
- random routing at matched flagship-call rate;
- prompt-length threshold;
- metadata/feature logistic regression;
- gradient-boosted feature router;
- compact encoder router;
- Qwen3.5-0.8B LoRA router;
- hindsight per-generation oracle;
- hindsight task-level oracle using expected replicate outcomes.

Report both oracle definitions. A per-generation oracle is an optimistic upper
bound, whereas the task-level oracle better reflects what a prompt router could
learn from task semantics.

## 9. Calibration and decision policy

Fit the representation and prediction heads on training data. Perform
temperature scaling, isotonic regression, or threshold selection only on the
calibration split.

Report:

- reliability curves;
- expected calibration error;
- Brier score;
- calibration slope and intercept;
- calibration drift across benchmarks and time windows.

Do not choose a separate arbitrary hard-label model for every cost penalty.
Predict outcomes once, then sweep `lambda` or the quality constraint using the
same calibrated probabilities.

## 10. Evaluation

### 10.1 Primary outcomes

- private pass-all rate;
- normalized and dollar cost;
- end-to-end latency, including router inference;
- reward across the frozen lambda grid;
- regret to task-level and per-generation oracles;
- flagship-call rate;
- missed flagship calls: local selected when only flagship succeeds;
- wasted flagship calls: flagship selected when local succeeds.

### 10.2 Statistical analysis

Use paired hierarchical bootstrap intervals:

1. resample tasks;
2. resample generation replicates within tasks;
3. recompute router decisions and paired policy differences;
4. report percentile confidence intervals.

Router training seeds are a separate source of uncertainty. Report at least
five seeds for neural routers, but do not count those seeds as additional
benchmark tasks.

### 10.3 Stress tests

- temporal out-of-distribution tasks;
- cross-benchmark transfer;
- changed local model;
- changed flagship provider;
- price changes without retraining;
- prompt truncation and long tasks;
- calibration set size;
- model-family and difficulty subgroups;
- router latency and quantization.

## 11. Implementation phases

### Phase A: protocol and infrastructure

- freeze benchmark and model pair;
- complete the untrusted-code sandbox;
- validate evaluator parity;
- extend the generation contract to all selected benchmarks;
- add completeness and checksum audits.

Exit gate: every task-model-replicate request can be reproduced and evaluated
without manual intervention.

### Phase B: model-pair pilot

- collect 30-50 discarded tasks across candidate models;
- verify capability gap, costs, latency, and error logging;
- reject unstable or non-complementary model pairs;
- estimate definitive collection cost.

Exit gate: frozen pair has both a meaningful average gap and enough
task-specific complementarity for routing.

### Phase C: definitive outcome collection

- collect all frozen tasks, models, and replicates;
- produce the task-model outcome matrix;
- audit missing rows before analysis;
- freeze the resulting cache.

Exit gate: no unexplained missing generation or evaluation rows.

### Phase D: router training

- train non-neural baselines first;
- train encoder outcome predictors;
- train Qwen3.5-0.8B comparison;
- calibrate on the frozen calibration split;
- lock all decision thresholds.

Exit gate: no primary-test outcome has been inspected.

### Phase E: final evaluation

- compute paired frontiers and confidence intervals;
- measure calibration and router overhead;
- run model-pair and benchmark replication;
- analyze consequential routing errors;
- release task-level decisions and artifact checksums.

## 12. Reuse from the current repository

Reuse directly:

- `routing/generation_contract.py` for immutable generation identity;
- `routing/models.py` and local/OpenRouter clients;
- `routing/livecodebench.py` and the 442-task eligibility ledger;
- `routing/bootstrap.py`, `routing/metrics.py`, and oracle policies;
- `routing/qwen_router.py` as the Qwen comparison implementation;
- `routing/router_calibration.py` as the initial calibration layer;
- existing cached MBPP and EvalPlus results for regression tests;
- token, cost, and latency ledgers.

Refactor:

- replace lambda-specific hard action labels with per-model outcome targets;
- replace `LOCAL`/`API` next-token scoring with calibrated probability heads;
- generalize integer MBPP task IDs to benchmark-qualified string IDs;
- train jointly across multiple benchmarks;
- incorporate replicate-level outcomes;
- include router inference cost and latency in policy evaluation.

Retain only as secondary evidence:

- legacy MBPP headline results;
- prompt-feature models trained on one generation per task;
- REINFORCE experiments;
- the local 7B-versus-9B pairing unless a new pilot validates its ordering.

### Implemented Stage 1 dataset contract

The first clean-slate component is now available in
`routing/model_outcomes.py`. It defines:

- one validated outcome row per benchmark, task, model, and replicate;
- immutable generation and prompt provenance;
- pass-all and fractional-score targets;
- token, dollar, normalized-cost, and latency targets;
- deterministic task-grouped `train`, `calibration`, and `test` partitions;
- replicate aggregation into soft task-model success targets;
- split-level artifact counts and SHA-256 checksums;
- explicit separation between `complete_v2` and `legacy_incomplete` rows.

The existing cached MBPP smoke can validate the format without inference:

```bash
HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 \
  uv run python scripts/27_export_model_outcomes.py
```

This writes replicate outcomes and aggregated targets under
`data/model_outcomes/mbpp_cached_smoke/`. Those records have one replicate and
legacy incomplete generation metadata, so they are regression fixtures rather
than definitive training data. Fresh LiveCodeBench collection will use the
strict v2 conversion path and must contain only `complete_v2` outcomes.

## 13. Success criteria

The project succeeds scientifically if it produces a clear answer, including a
negative answer, to all three questions:

1. Is there enough model complementarity for routing to matter?
2. Does the learned router beat simple baselines under paired uncertainty?
3. Does the result transfer across time, benchmarks, or model pairs?

A deployment-quality result additionally requires:

- a calibrated quality guarantee;
- lower total cost at the target quality;
- router overhead small relative to the savings;
- safe fallback under missing inputs or distribution shift;
- periodic recalibration and drift monitoring.
