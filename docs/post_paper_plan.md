# Post-Paper Plan — Verifier-Grounded Routing as a Deployable Primitive

> **Phase boundary: DO NOT WORK ON BEFORE 2026-06-09.**
>
> Phase 1 (academic paper) runs through the CS224R final report submission on
> 2026-06-08. Nothing in this document is permitted to influence phase-1 scope,
> phase-1 experimental design, or anything submitted for a grade. This file
> exists so that artifact-shaped ideas have somewhere to live without leaking
> into the academic optimization function.
>
> If you find yourself tempted to start any item below before 2026-06-09,
> close this file and go work on the paper.

---

## 0. Why this file exists

While drafting the milestone, "make this academically rigorous" and "make this
useful as a tool" started competing for the same hours. The decision was to
sequence them:

- **Phase 1 (now → 2026-06-08):** course-shaped paper. MBPP / MBPP-EvalPlus /
  HumanEval+, oracle-imitation router, REINFORCE bandit, cheap-then-escalate
  composite, regret-to-oracle Pareto plot, paired-bootstrap CIs, AI Tools
  Disclosure. Submit, get graded.
- **Phase 2 (2026-06-09 → indefinite):** turn the validated findings into a
  small Python library that someone outside the class can install, configure,
  and use in production-shaped settings.

Reasons for this order (recorded so future-you doesn't relitigate):

1. The paper constrains the API. Designing the library before the experiments
   would shape it against guesses; designing it after means the abstractions
   are shaped by what actually carried weight.
2. Academic rigor degrades under feature pressure. Keeping the phases separate
   protects the paper from compromises it doesn't need.
3. Negative results survive the transition cleanly: "REINFORCE underperformed
   supervised on this scale" is a clean paper finding *and* a clean library
   default (`policy="supervised"` ships as recommended).
4. Sequencing increases the probability either ships. Most "research + tool"
   projects ship neither.

---

## 1. Mission for the library

One sentence: **make verifier-grounded cost-quality routing a one-import,
no-training default for code-generating systems.**

Three deployment archetypes the library should serve well:

- **Coding agents** (Aider, Cline, OpenHands, Continue, internal copilots).
  Have a verifier (tests, type checker, linter) and a cost budget. Today wire
  routing themselves with ad-hoc heuristics.
- **Batch code generation** (data labeling pipelines, synthetic data,
  bulk refactors). Cost-sensitive, latency-tolerant, verifier-amenable.
- **Research / eval pipelines.** People reproducing routing results or
  studying inference economics on their own benchmarks.

Non-goals (explicit, to keep scope honest):

- Not a serving system. Wraps existing clients (vLLM, OpenAI, Anthropic,
  OpenRouter); does not replace them.
- Not a fine-tuning framework. Routes between *given* models; does not train
  them.
- Not a benchmark suite. Ships eval helpers, but `pip install evalplus` and
  similar remain the source of truth for benchmark data.
- Not a UI. CLI for reproduction recipes only.

---

## 2. Library API draft (subject to phase-1 findings)

```python
from verifier_router import Router
from verifier_router.clients import VLLMClient, OpenRouterClient
from verifier_router.verifiers import RunPythonTests, SyntaxValid, RunPyright
from verifier_router.policies import (
    CheapThenEscalate,      # no-training default
    SupervisedRouter,       # logistic-regression / small MLP, fits on logged data
    ReinforceRouter,        # contextual bandit, REINFORCE with baseline
)

router = Router(
    actions={
        "1.5b": VLLMClient("Qwen/Qwen2.5-Coder-1.5B-Instruct", port=8002),
        "7b":   VLLMClient("Qwen/Qwen2.5-Coder-7B-Instruct",   port=8000),
        "api":  OpenRouterClient("openai/gpt-5.3-codex"),
    },
    verifier=RunPythonTests(timeout_s=10),
    policy=CheapThenEscalate(min_visible_pass_rate=1.0),
    cost_per_1m={"1.5b": (0.0, 0.0), "7b": (0.0, 0.0), "api": (5.0, 15.0)},
)

result = router.generate(prompt, tests=visible_tests, lambda_cost=0.3)
# result.code, result.action_taken, result.cost_usd, result.latency_s,
# result.verifier_score, result.escalation_chain
```

Design constraints:

- **Synchronous API first**, async wrapper later. Most users of the academic
  numbers are running offline batches.
- **No global state.** A `Router` instance is the entire context.
- **Bring-your-own clients.** The library does not download models or hold
  API keys. If a user wants `vllm`, they run `vllm` themselves and point the
  client at it.
- **Verifiers compose.** A `CompositeVerifier([SyntaxValid(), RunPyright(), RunPythonTests()])`
  computes a weighted score and short-circuits on hard failures.
- **Result objects expose the chain**, including which actions were tried,
  which verifiers fired, and the per-step costs/latencies. Practitioners
  inspect this; researchers log it.

---

## 3. Reusable pieces from the phase-1 codebase

When the refactor starts, expect roughly this mapping from the existing
`routing/` package to the library layout. Treat the phase-1 code as a
**reference implementation that informed the design**, not as the
to-be-published code.

| Phase-1 module                      | Phase-2 destination                              |
|-------------------------------------|--------------------------------------------------|
| `routing/models.py`                 | `verifier_router/clients/{openrouter,openai,anthropic}.py` |
| `routing/local_models.py`           | `verifier_router/clients/vllm.py`                |
| `routing/executor.py`               | `verifier_router/verifiers/python_tests.py`      |
| `routing/policies.py`               | `verifier_router/policies/{always,oracle,length_heuristic,cheap_then_escalate}.py` |
| `routing/metrics.py`                | `verifier_router/eval/{pareto,regret,bootstrap}.py` |
| `routing/plotting.py`               | `verifier_router/eval/plotting.py`               |
| `routing/token_usage.py`            | `verifier_router/clients/_cost.py`               |
| `routing/config.py`                 | replaced by per-instance config; no globals      |
| `routing/openrouter_presets.py`     | `verifier_router/clients/_openrouter_presets.py` (optional) |
| `routing/mbpp.py`                   | `verifier_router/eval/datasets/mbpp.py`          |
| `scripts/01_collect.py`             | `examples/collect_routing_dataset.py`            |
| `scripts/compare_expensive_models.py` | `examples/compare_expensive_models.py`         |

The `Router` class is new: phase-1 has policies-over-CSV, phase-2 has policies
over a live action set. The CSV-based oracle/regret analysis stays as
`verifier_router.eval.from_log`.

---

## 4. Policies to ship (and which to recommend)

Recommendation will be set by phase-1 results. Pre-registered intuitions:

1. **`CheapThenEscalate(min_visible_pass_rate=1.0)`** — default. No training.
   Run cheap, evaluate against visible tests / cheap verifier, escalate iff
   the cheap verifier fails. Pareto-dominates always-expensive on cost in
   every regime where cheap has nontrivial pass rate. This is the policy
   practitioners can deploy on day one.
2. **`SupervisedRouter`** — logistic regression / small MLP trained on logged
   `(features, action, reward)` tuples. Cheap to train, cheap to serve, scales
   to multi-action. Likely the best-performing trainable policy at this
   scale; if phase-1 confirms, it ships as `policy="supervised"`.
3. **`ReinforceRouter`** — contextual bandit, REINFORCE with constant or
   per-action baseline. Ships as available; only set as default if phase-1
   shows it materially beats supervised on held-out tasks (it likely won't at
   ~400 tasks, and that's fine).
4. **`AlwaysCheap` / `AlwaysExpensive` / `Random` / `LengthHeuristic`** —
   ship as baselines for the eval module. Not for production use.
5. **`OracleRouter`** — uses observed per-action rewards to pick the best
   action; ships only inside the eval module since it requires ground-truth
   rewards.

Open question for phase-1 to answer: does adding a *cheap-cheap* tier
(Qwen2.5-Coder-1.5B) in front of the 7B materially improve the Pareto over
binary cheap-vs-expensive? If yes, the library defaults to a 3-tier action
space example.

---

## 5. Verifier abstraction

The library's most underexplored leverage point. Phase-1 has only
`RunPythonTests`. Phase-2 ships at minimum:

- `SyntaxValid` — `ast.parse`. Microseconds. Free pre-filter.
- `RunPyright` / `RunMypy` — type-check the generated code. Cheap, catches a
  large fraction of trivially-wrong outputs.
- `RunRuff` — linter pass / fail (configurable severity).
- `RunPythonTests` — already implemented.
- `RunPytest` — convenience wrapper for projects that already use pytest.
- `CompositeVerifier([...])` — weighted composition with optional
  short-circuit on hard failures.
- `LLMJudge` — last-resort, optional, off by default. Documented as
  drift-prone; included for users whose tasks have no executable verifier.

API:

```python
class Verifier(Protocol):
    def score(self, code: str, context: VerifierContext) -> VerifierResult: ...

@dataclass
class VerifierResult:
    score: float            # in [0, 1]
    passed: bool            # for short-circuiting cascades
    detail: dict            # error messages, partial counts, etc.
    cost_s: float           # wall time, for cascade accounting
```

This is the abstraction practitioners need most. None of the existing routing
libraries (RouteLLM, FrugalGPT-style routers) treat verifiers as first-class
objects; they all assume the reward is a learned judge or a held-out preference
signal. Verifier-first is the differentiation.

---

## 6. Cost model

Two views, both shipped:

- **Normalized cost (research view).** `cost_cheap ∈ [0, 1]`,
  `cost_expensive = 1`. λ has a clean "willing-to-pay" interpretation. This is
  the academic plot.
- **Dollar cost (deployment view).** Configurable per-action `(input_per_1m,
  output_per_1m)` in USD. For local models, default to `(0.0, 0.0)` with an
  optional `serving_cost_per_hour` for amortized hardware. The deployment plot
  reports cost-per-1k-completions in dollars.

A separate **latency view** is shipped because real interactive systems care
about P50/P99 latency more than dollars. The eval module produces both
Pareto plots from the same data.

---

## 7. Reproducibility recipe

`examples/reproduce_paper.py` runs end-to-end on Modal:

```bash
modal run examples/reproduce_paper.py --benchmark mbpp --models default
modal run examples/reproduce_paper.py --benchmark mbpp_plus --models default
modal run examples/reproduce_paper.py --benchmark humaneval_plus --models default
```

Each command pulls pinned model checkpoints, runs the full collect → score →
oracle → policy → plot pipeline, and uploads results to a `results/` volume.
The Modal image is pinned via `modal.Image.debian_slim().pip_install(...)`
with explicit versions. Total reproduction cost target: under \$20 of credit.

This is what turns "the paper says X" into "you can rerun and verify X."

---

## 8. Anti-scope-creep list

The "useful" motivation reliably triggers these failure modes. Pre-emptive
no-list:

1. **No web UI / dashboard / playground.** A user who wants a UI builds it on
   top of the API in an afternoon.
2. **No expansion of the action set "to support every model on OpenRouter."**
   Ship 2 cheap (1.5B, 7B) + 3 expensive (gpt, claude, qwen). Document how
   to add more in 10 lines. Move on.
3. **No model fine-tuning.** Routing is the project. Fine-tuning is a
   different paper.
4. **No new datasets in phase 2.** Phase-1 datasets are the supported set.
   Practitioners bring their own data via the library API.
5. **No "make REINFORCE win" engineering.** If supervised beats REINFORCE at
   this scale, ship supervised as default and report it honestly.
6. **No async / streaming API in v0.1.** Add in v0.2 if there's demand.
7. **No PyPI release before the README has two end-to-end examples that run
   on a fresh machine in under 10 minutes each.**

---

## 9. Suggested timeline (post 2026-06-09)

| Week | Dates           | Deliverable                                                     |
|------|-----------------|-----------------------------------------------------------------|
| 1    | 2026-06-09 → 15 | Library skeleton, `Router` + `VLLMClient` + `OpenRouterClient` + `RunPythonTests` + `CheapThenEscalate`. End-to-end smoke on 10 MBPP tasks. |
| 2    | 2026-06-16 → 22 | `SupervisedRouter`, verifier composition, `examples/` directory, README v1, eval module ports from phase-1. |
| 3    | 2026-06-23 → 29 | `ReinforceRouter`, dollar-cost + latency Pareto helpers, Modal reproduction recipe. |
| 4    | 2026-06-30 → 06 | CI on a small fixture, type hints, docstrings, `pyproject.toml`, MIT license, v0.1.0 tag. |
| ?    | when good       | PyPI release, blog post, file issues against Aider / Cline asking if they'd use it. |

No deadline pressure. Ship when good, not on a calendar.

---

## 10. Open questions that depend on phase-1 findings

These are explicitly *not* to be answered until phase-1 data is in. Recording
them so they don't get lost.

1. Is the 3-tier `{1.5B, 7B, expensive}` action space materially better than
   `{7B, expensive}` on the Pareto? If yes, the library's default example is
   3-tier; if no, binary stays default.
2. Does REINFORCE close the gap to supervised at ~400 tasks, or only at
   ~1k+? Determines whether `ReinforceRouter` is recommended or shipped as
   "available, expect more data."
3. Does `cheap-then-escalate` Pareto-dominate the trainable routers, or is
   there a regime where a trained router beats the composite policy on cost?
   Determines the recommended-policy decision tree in the README.
4. Are visible-test pass rate features sufficient, or do logged completion
   embeddings materially help the supervised router? Determines whether the
   library ships an embedding-feature helper.
5. How sensitive is the routing decision to cost normalization choice? If
   robust, the library can ship one default cost model; if fragile, document
   a sensitivity-analysis recipe.
6. Does the router trained on MBPP generalize to HumanEval+ without retraining?
   Determines whether "transferability" deserves a section in the README.

---

## 11. What's allowed during phase 1 that helps phase 2 anyway

Some refactors *also* improve the phase-1 experiments. These are allowed
opportunistically (not forced):

- Cleanly separating policies from clients (already mostly done in
  `routing/policies.py`). Makes ablations easier and the phase-2 port shorter.
- Type hints on public functions in `routing/`. Free, makes phase-2 port
  mechanical.
- Caching generations to JSONL keyed by `(model_id, task_id, temperature, seed,
  prompt_hash)`. Already done. Keep it; phase-2 will reuse the format.
- A `Verifier`-shaped wrapper around `executor.run_tests()` if it falls out of
  a phase-1 refactor naturally. Do not introduce one for phase-2 reasons alone.

If a refactor's *only* justification is "this helps phase 2," defer it.

---

## 12. Phase-1 commitments to keep out of submitted artifacts

To preserve optionality, the following must NOT appear in:

- the milestone PDF (2026-05-23)
- the final report PDF (2026-06-08)
- the poster (2026-06-03)
- any other graded artifact

Forbidden content:

- "We will release this as a library."
- "We are building a tool for practitioners."
- Any API sketch, package name, or PyPI promise.
- Any roadmap that extends past the final report submission.

The graded artifacts describe a research project. Phase 2 is a private
commitment. If phase 2 ships, it cites the paper; the paper does not promise
phase 2.

---

## 13. Decision log (append-only)

- **2026-05-22**: file created. Decision to sequence paper-then-library taken
  during milestone planning. No work permitted on this file's contents before
  2026-06-09.
