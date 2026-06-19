# Poster Video Key Points

Use this as a cue sheet while recording. It follows the full script in `docs/poster_video_script.md`, but keeps only the main points for each section.

---

## 0:00-0:35 — Opening and Big Picture

- Project: **Cost-Aware Bandit Routing for Code Generation**.
- Problem: strong code models are accurate but expensive; small local models are cheap but fail on harder tasks.
- Goal: decide when to keep the cheap local answer and when to escalate to a stronger model.
- Framing: cost-sensitive contextual bandit.

## 0:35-1:20 — Objective and Bandit Framing

- Reward:

```text
R(x, a) = quality(x, a) - lambda * cost(a)
```

- `quality`: whether generated code passes tests.
- `cost`: normalized cost of selected action.
- `lambda`: controls quality-cost tradeoff.
- Actions:

```text
LOCAL = keep cheap 7B completion
API = escalate to strong model
```

- Main idea: route based on both the coding task and cheap model behavior.

## 1:20-2:10 — Why Code Routing Is Special

- Code generation has executable feedback through visible unit tests.
- Run cheap model first, then observe whether visible tests pass.
- Router state:

```text
task prompt
cheap completion
visible unit-test score
visible error signal
```

- This is stronger than prompt-only routing because the router sees actual cheap-model behavior.
- Key thesis: verifier feedback is the main routing signal.

## 2:10-3:05 — Methods Compared

- Simple baselines:

```text
always cheap
always strong
random matched
prompt-length heuristic
```

- Verifier-aware baselines:

```text
cheap-then-escalate
sequential hindsight oracle
```

- Learned routers:

```text
prompt-feature routers
ModernBERT semantic router
Qwen3.5-0.8B LoRA router
REINFORCE router
```

- Cheap-then-escalate rule: keep cheap answer if visible tests pass; escalate if visible tests fail.
- Qwen router: small language model trained to output `LOCAL` or `API`.
- REINFORCE: directly optimizes cost-sensitive routing reward, but was unstable.

## 3:05-4:20 — Milestone MBPP Sweep and Main Result

- Benchmark: MBPP-sanitized, 427 tasks.
- Milestone dataset: one greedy completion per task per model, scored in isolated Python subprocess with 10-second timeout.
- Two small local models on DGX Spark:

```text
Qwen2.5-Coder-7B: 78.5% all-pass, 0.83 mean score
Qwen3.5-9B: 74.5% all-pass, 0.79 mean score
```

- Strong OpenRouter models:

```text
Claude Sonnet 4.6: 91.1% all-pass, 0.94 mean score
GPT-5.3 Codex: 94.1% all-pass, 0.96 mean score
Qwen 3.7 Max: 95.6% all-pass, 0.98 mean score
DeepSeek V4 Pro: 65.8% all-pass, 0.68 mean score
```

- DeepSeek was diagnostic because extraction / hidden-token anomalies made it unreliable for routing conclusions.
- Main milestone lesson: cost and model size did not perfectly predict quality.
- Routing opportunity: 343/427 tasks were ties, but the expensive model strictly won on 82 tasks.
- Always cheap: lowest cost, lower pass rate.
- Always strong: highest pass rate, full cost.
- Oracle: best possible frontier if both outcomes were known.
- Cheap-then-escalate:

```text
pass rate: 0.958
cost: 0.257
```

- Best learned Qwen router:

```text
pass rate: 0.961
cost: 0.224
```

- Interpretation: learned routing is viable, but visible tests explain much of the gain.
- Prompt-only routing is weaker.

## 4:20-5:20 — EvalPlus / Sonnet Generalization

- Generalization benchmark: HumanEval+ and MBPP+.
- Cheap model:

```text
Qwen2.5-Coder-7B-Instruct
```

- Strong model:

```text
Claude Sonnet 4.6 via OpenRouter
```

- HumanEval+:

```text
always cheap: 0.793
always Sonnet: 0.915
cheap-then-escalate: 0.915 at 0.192 cost
```

- MBPP+:

```text
always cheap: 0.725
always Sonnet: 0.823
cheap-then-escalate: 0.825 at 0.229 cost
```

- Key claim: approximately Sonnet-level quality at about 19-23% normalized API cost.
- Actual Sonnet API spend for this run: about $0.75.

## 5:20-6:05 — Learned Qwen Router on EvalPlus

- Test: does the MBPP-trained Qwen router transfer to EvalPlus/Sonnet?
- Best transferred seed, combined HumanEval+ and MBPP+:

```text
score: 0.851
cost: 0.237
escalation rate: 18.8%
```

- It gets close to cheap-then-escalate but does not beat it.
- Main failure mode: calibration shift.
- Some seeds became too conservative and under-escalated.
- Takeaway: learned routers need calibration or broader training data.

## 6:05-6:40 — REINFORCE and Failure Modes

- Prompt-only REINFORCE often collapsed to always-cheap.
- Reason: expensive-only wins are sparse, and cost penalties make early conservative behavior self-reinforcing.
- Warm-starting from supervised Qwen helped, but gains were small and unstable.
- Best interpretation: direct policy-gradient routing is fragile in this setting, not impossible.

## 6:40-7:05 — Limitations and Takeaway

- Limitation 1: headline cost treats local inference as zero API cost.
- Limitation 2: learned Qwen router transfers only partially without recalibration.
- Limitation 3: results are strongest for coding tasks with executable verifier feedback.
- Final takeaway: cost-aware code routing works best when it uses verifier feedback.
- Core message: cheap local model + visible tests can avoid most expensive API calls while preserving strong-model quality.
