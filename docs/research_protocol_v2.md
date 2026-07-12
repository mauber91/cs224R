# Research Protocol v2: Verifier-Aware Code-Model Cascades

**Status:** Draft; not collection-ready  
**Machine-readable specification:** `experiments/research_v2/manifest.json`  
**Freeze rule:** no new model outputs may be collected until the manifest is
`frozen`, every `TBD_BEFORE_FREEZE` value is resolved, and the frozen commit is
recorded below.

**Frozen commit:** not yet assigned

## 1. Research question

How do verifier coverage and verifier reliability determine the cost-quality
frontier of code-model cascades, and when does learned routing add value beyond
a deterministic verifier rule?

The existing CS224R report is a validated internal baseline. It is not the
prospective experiment for this protocol and will not be used to tune the v2
primary analysis.

## 2. Intended contribution

The target contribution is an empirical account of when verifier-aware
cascading is simple and when it requires learning:

> Reliable executable feedback may collapse two-model routing to a threshold
> rule; learned routing should become useful only when verifier coverage is
> incomplete, missing, or asymmetrically noisy.

The paper will emphasize the relationship between verifier information and
routing regret, not the number of router architectures trained.

## 3. Prospectively specified hypotheses

- **H1 — Coverage:** Increasing visible-test coverage reduces regret to the
  sequential oracle, with diminishing returns after a benchmark-dependent
  coverage threshold.
- **H2 — False positives:** A verifier false positive (incorrect code appears
  to pass) primarily increases hidden-quality loss through missed escalation.
- **H3 — False negatives:** A verifier false negative (correct code appears to
  fail) primarily increases cost and latency through wasted escalation.
- **H4 — Value of learning:** A learned verifier-aware router improves reward
  over cheap-then-escalate primarily under incomplete, missing, or noisy
  verifier feedback; it should not be expected to win when the verifier is
  reliable and sufficiently informative.
- **H5 — Transfer:** The direction of H1–H4 transfers across at least two fresh
  benchmarks and two meaningfully different cheap/strong model pairs.

## 4. Primary analysis

The frozen manifest will identify one primary benchmark and one primary model
pair. Current intended defaults are:

- benchmark: a pinned recent LiveCodeBench snapshot;
- policy comparison: learned verifier-aware router minus
  cheap-then-escalate;
- primary endpoint: paired reward difference at `lambda = 0.125`;
- quality guardrail: 3-percentage-point absolute non-inferiority margin;
- uncertainty: 5,000 hierarchical bootstrap resamples;
- decision rule for reward improvement: lower 95% CI bound greater than zero;
- decision rule for quality non-inferiority: lower 95% CI bound greater than
  `-0.03`.

These values are not frozen while the manifest remains in `draft` status.
They may be changed only before any new generation is collected, with the
reason recorded in the change log.

## 5. Benchmarks and sampling

### 5.1 Primary benchmark

A recent LiveCodeBench snapshot is preferred because temporal freshness helps
address contamination and saturation concerns. The current draft pins the
official `livecodebench/code_generation_lite` repository at commit
`0fe84c3912ea0c4d4a78037083943e8f0c4dd505`, config `v4_v6`, split `test`.
This config contains the 443 additions from releases v4 through v6 rather than
the older cumulative tasks. The official evaluator is pinned at LiveCodeBench
commit `28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24`.

The adapter loads the three pinned JSONL release files directly instead of
executing the dataset repository's Python loading script. Eligible tasks must
have `contest_date >= 2024-08-01`, at least one public verifier candidate and
one private evaluation test, use one consistent supported test type, and
include `metadata.func_name` for functional tests. The date rule excludes one
anomalous older task from the v4-v6 additions, leaving 442 eligible tasks.
Public tests are never included in the primary evaluation endpoint; all
private tests remain fixed across verifier conditions.

Full preparation inspected 443 rows and retained 442. The eligibility ledger
SHA-256 is `33313d53021c4e873c5d4812586d0e1a44199966e5ebf6a074215ee4b5d5eb76`;
the release-safe task manifest SHA-256 is
`a8658bf13a883ada30728d7c7df3dfd18db2fafbe1167332f2f70a6381634d00`.
The task window is 2024-08-10 through 2025-04-06 after applying the cutoff.

The frozen preparation artifacts will record:

- exact dataset repository and immutable revision;
- release/snapshot window;
- languages included;
- task filters and exclusions;
- expected eligible task count;
- official evaluator revision;
- how tests are transformed into candidate-visible and held-out sets.

### 5.2 Replication benchmark

BigCodeBench is the intended replication benchmark if its evaluator permits a
clean deterministic visible/hidden split. Record the same provenance fields as
the primary benchmark.

### 5.3 Continuity benchmark

Cached HumanEval+ and MBPP+ results remain a continuity analysis only. They do
not count as fresh confirmation of the prospective hypotheses.

### 5.4 Eligibility

A task must retain at least one held-out test under every verifier condition
included in the primary analysis. Eligibility is determined before generation
and held constant across policies and model arms.

## 6. Models and generation

The frozen protocol will specify:

- one primary cheap/strong model pair;
- one replication pair using a different cheap-model family and strong-model
  provider;
- immutable model revisions or dated provider identifiers;
- identical task prompts within each benchmark/model arm;
- three generation replicates per task and model;
- seeds `{0, 1, 2}`, temperature `0.2`, top-p `0.95`, and maximum 2,048 output
  tokens unless changed before freeze;
- retry, refusal, truncation, and provider-error handling;
- token, dollar, latency, and local-serving-cost accounting.

Generation models remain frozen. Router training never alters a generation
model.

## 7. Verifier conditions

Test allocation is deterministic by hashed `(selection_seed, task_id,
test_identity)`, not test-list order. Every condition reserves at least one
held-out test. The evaluation reserve is selected once per task and held fixed
across all verifier conditions; tests not exposed under a lower-coverage
condition are unused verifier candidates, not additional evaluation tests.
This prevents the outcome measure from changing as verifier coverage changes.

The planned conditions are:

1. prompt only;
2. syntax/compilation only;
3. one visible test;
4. 25% visible tests;
5. 50% visible tests;
6. maximum visible tests while retaining the hidden reserve;
7. one visible test with 10% false positives;
8. one visible test with 10% false negatives;
9. one visible test with 10% missing outcomes.

Noise is applied deterministically after computing the true verifier outcome.
False-positive, false-negative, and missingness mechanisms are analyzed
separately because they imply different operational costs.

## 8. Policies

Required policies:

- always cheap;
- always strong;
- prompt-length heuristic;
- token-confidence cascade;
- cheap-then-escalate;
- learned post-generation quality estimator;
- learned verifier-aware router;
- one compatible modern cascade-routing baseline;
- hindsight sequential oracle.

Additional learned routers require a hypothesis-driven reason. They may not be
added solely because an existing method does not win.

The missing-verifier action for each policy must be frozen before collection.

## 9. Outcomes and estimands

For every task, generation replicate, policy, verifier condition, and model
pair, retain:

- hidden pass-all and fractional score;
- selected action and escalation path;
- verifier score, pass/fail, error type, and corruption type;
- prompt and completion tokens;
- raw dollar cost and normalized strong-model API spend;
- verifier, generation, and end-to-end latency;
- reward at the primary lambda;
- regret to the sequential oracle;
- missed and wasted escalations.

Primary estimands are paired policy differences on identical task/replicate
rows. Aggregate policy confidence intervals alone are insufficient for primary
claims.

## 10. Statistical analysis

The primary analysis uses hierarchical resampling:

1. resample eligible tasks with replacement;
2. within each sampled task, resample generation replicates;
3. recompute paired policy differences;
4. report the percentile 95% interval over 5,000 resamples.

Router-training seed variation is reported separately and is not treated as
additional benchmark tasks. The primary hypothesis is tested once. Other
verifier conditions, model pairs, benchmarks, lambdas, and subgroup analyses
are labeled secondary; they receive effect sizes and intervals without
confirmatory language.

Before unblinding primary results, the analysis code must pass synthetic tests
covering pairing, resampling grain, missing observations, and non-inferiority
decisions.

## 11. Exclusions and failures

Pre-generation exclusions:

- insufficient tests to preserve the hidden reserve;
- malformed task or official evaluator;
- unsupported language/runtime under the frozen execution environment.

Post-generation failures remain in the denominator unless the frozen retry
policy explicitly classifies them as infrastructure failures. Timeouts,
syntax errors, refusals, and truncated generations are outcomes, not silent
exclusions.

All excluded task identifiers and reasons will be published.

## 12. Reproducibility and safety

Every generation cache key includes benchmark revision, task id, model
revision, prompt hash, generation configuration hash, replicate, and seed.
The generation configuration hash covers temperature, top-p, maximum output
tokens, system prompt, and stop sequences. The replicate seed is also stored
directly and passed to the provider. A cache hit is valid only on the complete
immutable identity; legacy cache keys are not accepted by v2 collection.

The release must include:

- frozen manifest and commit hash;
- task eligibility ledger;
- raw generations where licensing permits;
- per-test verifier allocations;
- per-task policy outcomes;
- model/router artifacts and calibration thresholds;
- token, cost, and latency ledgers;
- checksums and one cached-data reproduction command.

Generated code must execute in an actual resource-constrained sandbox with
network disabled, a read-only base filesystem, an unprivileged user, and CPU,
memory, wall-time, and process limits. A Python `-I` subprocess alone is not
described as a sandbox.

## 13. Decision gates

1. **Freeze gate:** no new inference until the manifest validates with
   `--require-frozen`.
2. **Collection gate:** run a small infrastructure smoke whose outcomes are
   discarded before the primary collection.
3. **Integrity gate:** verify row counts, cache completeness, evaluator
   revisions, and task pairing before analysis.
4. **Scientific gate:** investigate verifier error asymmetry before expanding
   router capacity.
5. **Publication gate:** release only after external readers can reproduce all
   tables from cached artifacts.

## 14. Decision policy after results

- If learned routing improves reward only under weak/noisy verification, the
  paper reports the verifier-quality regime in which learning pays.
- If the deterministic rule remains best everywhere, the paper becomes a
  careful negative result about unnecessary routing complexity.
- If effects do not transfer across model pairs or benchmarks, the paper
  reports the moderators rather than averaging them away.
- If the primary result contradicts the hypotheses, the protocol and analysis
  remain unchanged; the interpretation changes.

## 15. Change control

Before freeze, append every substantive change here. After freeze, changes to
the primary benchmark, model pair, endpoint, lambda, margin, eligibility,
generation configuration, or analysis require a protocol deviation record and
cannot be presented as prospectively specified.

| Date | Status | Change | Reason |
|---|---|---|---|
| 2026-07-11 | Draft | Created v2 protocol and manifest | Start prospective extension |
| 2026-07-11 | Draft | Fixed a common per-task evaluation reserve across verifier conditions | Remove outcome-set confounding from the coverage ablation |
| 2026-07-11 | Draft | Added immutable generation identities and provider-facing seed/top-p controls | Prevent incompatible generations from sharing a cache entry |
| 2026-07-11 | Draft | Pinned LiveCodeBench v4-v6 data and official evaluator; added a public/private adapter and eligibility ledger | Establish a fresh primary task set without verifier/evaluation leakage |

## 16. Unresolved decisions before freeze

- Pin the exact LiveCodeBench snapshot and task filter.
- Confirm BigCodeBench test-splitting feasibility and immutable revision.
- Select and pin both model pairs.
- Specify provider retry and infrastructure-failure rules.
- Define local GPU amortization and latency measurement.
- Choose the missing-verifier fallback for each policy.
- Select a container/sandbox runtime for untrusted code.
- Estimate collection cost from an outcome-discarded smoke test.

## 17. Development sequence

1. validate the draft manifest and verifier allocations;
2. implement benchmark adapters that expose stable task/test identities;
3. implement the sandboxed evaluator and eligibility ledger;
4. implement generation-replicate cache contracts;
5. implement policy adapters and hierarchical paired analysis;
6. freeze the manifest;
7. run and discard the infrastructure smoke;
8. begin primary collection.
