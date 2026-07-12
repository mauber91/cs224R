# Hybrid Code Router: Prompt Routing Plus Verifier-Aware Escalation

## 1. Objective

Build a two-stage routing system that combines the original prompt-only router
with the strongest lesson from the existing project: executable feedback from
a cheap model attempt is often more informative than task text alone.

The system may:

1. send clearly difficult tasks directly to the flagship model;
2. attempt likely-solvable tasks with the local model;
3. inspect the local solution using public tests or another verifier;
4. accept the local solution or escalate to the flagship model.

This design can avoid both kinds of waste:

- running the local model on a task that almost certainly requires the
  flagship model;
- calling the flagship model when the local solution is already correct.

## 2. System flow

```text
Coding task
    |
    v
Prompt router: estimate local and flagship success
    |
    +-- direct flagship ------------------------------+
    |                                                 |
    +-- attempt local                                  |
             |                                        |
             v                                        |
       Local generation                               |
             |                                        |
             v                                        |
       Public verifier                                |
             |                                        |
             +-- confidently accept local             |
             |                                        |
             +-- escalate to flagship ----------------+
                                                      |
                                                      v
                                                   Result
```

Private benchmark tests are never visible to either decision stage. They are
used only for final evaluation.

## 3. Decision stages

### 3.1 Stage 1: prompt router

Inputs:

- problem statement;
- starter code;
- language and platform;
- prompt length and structural features;
- candidate-model metadata;
- user quality, cost, and latency constraints.

Outputs:

- estimated local success probability;
- estimated flagship success probability;
- estimated local and flagship cost and latency;
- uncertainty or out-of-distribution score.

Actions:

- `DIRECT_FLAGSHIP`;
- `TRY_LOCAL`.

The direct-flagship threshold is calibrated on validation data. High router
uncertainty should favor the safer action specified by the deployment policy.

### 3.2 Stage 2: verifier-aware accept/escalate policy

This stage runs only after `TRY_LOCAL`.

Inputs:

- original task;
- local generated code;
- syntax or compilation result;
- public-test outcomes and fractional score;
- verifier error type;
- generation confidence signals where available;
- observed local tokens and latency;
- Stage 1 probability and uncertainty.

Actions:

- `ACCEPT_LOCAL`;
- `ESCALATE_FLAGSHIP`.

Begin with the deterministic rule `escalate if any reliable public test fails`.
Train a learned Stage 2 policy only if validation shows useful ambiguity from
partial, missing, or noisy verifier feedback.

## 4. Policy definitions

Let:

- `c_r` be prompt-router cost;
- `c_l` be local-generation cost;
- `c_v` be verifier cost;
- `c_f` be flagship-generation cost;
- `s_l` and `s_f` be private-test outcomes.

The realized hybrid cost is:

```text
direct flagship: c_r + c_f
accept local:    c_r + c_l + c_v
escalate:        c_r + c_l + c_v + c_f
```

The hybrid policy must be evaluated against these full costs. The local attempt
is not free when escalation occurs.

The reward is:

```text
private_quality - lambda * total_cost
```

Latency should be reported separately because sequential local-then-flagship
execution can have acceptable dollar cost but poor tail latency.

## 5. Data requirements

The hybrid system requires the same full task-model outcome matrix as the
prompt-only plan, plus verifier traces for every local generation.

For each task and replicate retain:

- local and flagship generations;
- private evaluation outcome for both models;
- all public-test outcomes for the local generation;
- syntax, runtime, timeout, and missing-verifier states;
- verifier allocation and condition;
- token, dollar, and latency measurements for every stage;
- deterministic corruption metadata for verifier-noise experiments.

The LiveCodeBench adapter already exposes public tests as verifier candidates
and keeps all private tests fixed for evaluation. This is the correct benchmark
boundary for the hybrid system.

## 6. Training decomposition

Train the system in separable modules before considering end-to-end learning.

### Module A: model outcome predictor

Predict per-model private success from the prompt. This is identical to the
prompt-only plan and supports the Stage 1 action.

### Module B: local-solution quality predictor

Predict whether the local generation will pass private tests from:

- task text;
- generated code;
- public verifier results;
- error and confidence signals.

Train this predictor on private outcomes while ensuring private test content is
never part of the input.

### Module C: decision layer

Compute actions from calibrated outcome estimates and explicit costs. Avoid
training an opaque monolithic policy until the modular version is established.

For example:

```text
if P(local pass | prompt) < direct_threshold:
    DIRECT_FLAGSHIP
else:
    run local and verifier
    if P(local pass | task, code, verifier) >= accept_threshold:
        ACCEPT_LOCAL
    else:
        ESCALATE_FLAGSHIP
```

Both thresholds are selected on validation data to maximize frozen utility or
satisfy a quality constraint.

## 7. Router architecture

### Stage 1

Use the architecture ladder from the prompt-only plan:

- feature-based logistic and tree baselines;
- ModernBERT-base outcome predictor;
- Qwen3-Embedding-0.6B plus MLP;
- Qwen3.5-0.8B LoRA comparison.

### Stage 2

Compare:

1. deterministic public-test rule;
2. logistic model on verifier/error features;
3. encoder over task plus local code plus verifier summary;
4. Qwen3.5-0.8B LoRA using the existing verifier-aware input format.

Stage 2 may benefit more from Qwen3.5-0.8B than Stage 1 because it must jointly
interpret natural language, generated code, and failure evidence. Still include
router inference cost and latency.

## 8. Verifier conditions

Evaluate the hybrid system under prospectively defined information regimes:

- prompt only;
- syntax or compilation only;
- one public test;
- 25% of public tests;
- 50% of public tests;
- all public tests;
- false-positive verifier noise;
- false-negative verifier noise;
- missing verifier outcomes.

For LiveCodeBench, every condition uses a deterministic subset of public tests.
All private tests remain unchanged. This makes verifier coverage an input
ablation rather than a change to the evaluation endpoint.

## 9. Required baselines

- always local;
- always flagship;
- prompt router only;
- local then deterministic verifier escalation;
- local then learned verifier-aware escalation;
- full hybrid prompt router plus deterministic Stage 2;
- full hybrid prompt router plus learned Stage 2;
- hindsight prompt-only oracle;
- hindsight sequential oracle.

The most important comparisons are:

1. hybrid versus prompt-only router;
2. hybrid versus cheap-then-escalate;
3. learned Stage 2 versus deterministic verifier rule;
4. hybrid versus always flagship under the quality guardrail.

## 10. Evaluation metrics

Quality and cost:

- private pass-all and fractional score;
- dollar and normalized cost;
- reward and regret;
- local attempt rate;
- direct-flagship rate;
- post-local escalation rate;
- total flagship-call rate.

Latency:

- prompt-router latency;
- local generation latency;
- verifier latency;
- flagship latency;
- end-to-end median, p90, and p99 latency;
- latency conditioned on each path.

Routing errors:

- avoidable local attempts;
- direct-flagship calls where local would pass;
- accepted local failures;
- wasted escalations after correct local solutions;
- verifier false positives and false negatives;
- out-of-distribution fallback frequency.

## 11. Experimental hypotheses

- H1: Prompt routing reduces latency by sending a subset of clearly difficult
  tasks directly to the flagship model.
- H2: Verifier-aware Stage 2 recovers quality lost by imperfect prompt-only
  routing.
- H3: With reliable and sufficiently broad public tests, the deterministic
  Stage 2 rule matches or beats learned Stage 2 policies.
- H4: Learned Stage 2 policies become useful under partial, noisy, or missing
  verifier feedback.
- H5: The full hybrid improves utility only when local-generation latency or
  cost is large enough that skipping obvious local failures matters.

H5 is essential. If local generation is nearly free and latency is irrelevant,
cheap-then-escalate may remain the rational default.

## 12. Implementation phases

### Phase A: shared infrastructure

- complete the execution sandbox;
- freeze LiveCodeBench and replication adapters;
- freeze model pair and prices;
- collect a discarded end-to-end smoke;
- validate immutable generation and verifier records.

### Phase B: outcome collection

- collect local and flagship generations for every task and replicate;
- run every local generation on all public verifier candidates;
- run both model generations on fixed private tests;
- audit completeness and freeze caches.

### Phase C: Stage 1 router

- train per-model outcome predictors;
- calibrate probabilities;
- freeze the direct-flagship decision rule;
- evaluate prompt-only routing without Stage 2.

### Phase D: deterministic hybrid

- implement Stage 1 plus deterministic public-test escalation;
- measure all three execution paths;
- compare against always-local, always-flagship, and cheap-then-escalate.

This phase establishes whether the hybrid idea adds value before training a
second neural policy.

### Phase E: learned Stage 2

- train local-solution quality predictors;
- calibrate accept/escalate thresholds;
- evaluate verifier-coverage and reliability conditions;
- retain the learned policy only where it improves paired utility.

### Phase F: replication

- repeat core conditions on BigCodeBench;
- use a different local/flagship pair;
- test temporal and model-pair transfer;
- report recalibration requirements explicitly.

## 13. Deployment state machine

Implement explicit states rather than one opaque function:

```text
RECEIVED
  -> ROUTER_SCORED
  -> DIRECT_FLAGSHIP
  -> LOCAL_GENERATED
  -> VERIFIED
  -> ACCEPTED_LOCAL | ESCALATED
  -> COMPLETED | INFRASTRUCTURE_FAILURE
```

Every transition records:

- task and model revisions;
- probability estimates and uncertainty;
- selected action and threshold version;
- verifier condition and result;
- costs and latencies accumulated so far;
- retry and failure classification.

Frozen fallback behavior is required for:

- router timeout;
- local-provider failure;
- verifier timeout or missing result;
- flagship-provider failure;
- out-of-distribution score above threshold.

## 14. Reuse from the current repository

Already aligned with the hybrid design:

- `routing/router_dataset.py` contains both prompt-only and verifier-aware
  example formats;
- `routing/qwen_router.py` trains a Qwen3.5-0.8B verifier-aware policy;
- `routing/verifier_conditions.py` defines deterministic coverage and noise;
- `routing/research_v2_eval.py` rescores cached generations by condition;
- `routing/livecodebench.py` enforces public/private isolation;
- `routing/policies.py` includes cheap-then-escalate;
- `routing/bootstrap.py` and metrics support paired comparisons;
- generation contracts and model clients already record reproducible requests.

Required changes:

- replace MBPP-specific evaluation interfaces with benchmark-neutral tasks;
- add sandbox-backed stdin and functional evaluation;
- add the Stage 1 per-model outcome predictor;
- combine Stage 1 and Stage 2 into a cost-accounted state machine;
- include router and verifier overhead in every policy row;
- use generation replicates and hierarchical uncertainty;
- train jointly across benchmarks and calibrate prospectively.

## 15. Decision gates

1. Do not train routers until the generation matrix passes completeness checks.
2. Do not add learned Stage 2 complexity unless the deterministic hybrid leaves
   measurable regret under weak or noisy verification.
3. Do not claim savings without including local, router, verifier, and latency
   costs.
4. Do not claim transfer without a new benchmark or model pair.
5. Do not choose thresholds on the primary test set.
6. Do not execute untrusted generations outside the publication sandbox.

## 16. Success criteria

The hybrid is successful if it satisfies the frozen quality guardrail and
improves at least one operational objective with paired confidence:

- lower monetary cost than always flagship;
- lower tail latency than cheap-then-escalate;
- higher reward than the prompt-only router;
- lower accepted-local failure rate than prompt-only routing;
- robustness to partial or noisy verifier information.

If the hybrid cannot beat cheap-then-escalate after including its own router
overhead, that is still a useful result: it identifies when a learned
pre-routing stage is unnecessary.

