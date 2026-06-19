# Work Presentation Slide Outline: Cost-Aware Routing for Code Generation

Audience: software engineers familiar with AI/LLMs at a high level, but not necessarily with model routing, reinforcement learning, contextual bandits, or verifier-aware evaluation.

Suggested length: 25-35 minutes plus questions.

## Slide 1 - Title

Title: Cost-Aware Routing for Code Generation

Subtitle: How to get near-frontier coding quality while avoiding most expensive API calls.

Content:

- Project goal: decide when a cheap local code model is good enough, and when to escalate to a stronger API model.
- One-sentence result: for code tasks with unit tests, a simple verifier-aware routing rule preserved strong-model quality while using the expensive model on only a minority of prompts.

Speaker note:

- Frame this as an engineering cost-quality problem, not just an academic RL project.

## Slide 2 - The Practical Problem

Title: Strong Code Models Are Useful, But Expensive

Content:

- Frontier models like Claude Sonnet, GPT Codex, or other large API models are accurate, but cost more and add latency.
- Smaller local models are cheaper and easier to control, but fail more often on hard coding tasks.
- Many coding prompts do not need the strongest model.
- The question: can we automatically send easy tasks to the cheap model and hard tasks to the expensive model?

Simple definitions:

- Local model: a model we run ourselves, usually cheaper per request.
- API model: a hosted external model, usually stronger but more expensive.
- Routing: choosing which model or path handles a request.

Suggested visual:

- Two paths from a coding prompt: cheap local model vs expensive API model, with cost and quality labels.

## Slide 3 - Project In One Diagram

Title: The Router Sits Between the User Prompt and the Models

Content:

```text
Coding prompt
    |
    v
Cheap local model generates code
    |
    v
Run visible unit tests
    |
    v
Router decides:
    - keep cheap answer
    - escalate to expensive model
```

Key idea:

- Code generation gives us something normal text generation often does not: executable feedback.
- We can run tests on the cheap answer before deciding whether to spend money on the expensive model.

Simple definitions:

- Visible unit tests: tests the router is allowed to see and use.
- Hidden tests: tests held back for final evaluation, so we do not cheat.
- Verifier: something that checks an answer automatically, here a unit-test runner.

## Slide 4 - Why Code Routing Is Special

Title: Code Can Be Checked Before We Escalate

Content:

- In many LLM tasks, we only have the prompt and maybe model confidence.
- In code, we can often execute the generated solution.
- If the cheap answer fails visible tests, that is a strong signal to escalate.
- If the cheap answer passes visible tests, escalation is often unnecessary.

Simple definitions:

- Prompt-only routing: deciding from the prompt alone, before seeing any generated code.
- Verifier-aware routing: deciding after observing whether the cheap generated code passes visible checks.

Suggested visual:

- Compare two routers:
  - prompt-only router sees only "Write a Python function..."
  - verifier-aware router sees prompt, generated code, test result, and error type.

## Slide 5 - The Research Framing

Title: A Cost-Sensitive Decision Problem

Content:

The router optimizes a simple reward:

```text
reward = quality - lambda * cost
```

- Quality: did the selected answer pass the hidden tests?
- Cost: how expensive was the route?
- Lambda: how much we care about saving cost versus maximizing quality.

Simple definitions:

- Reward: the score we ask the policy to maximize.
- Lambda: a knob that controls the cost-quality tradeoff.
- Policy: the decision rule used by the router.
- Contextual bandit: a one-step decision problem where we see context, choose one action, and receive a reward.

How to explain contextual bandit simply:

- "For each prompt, the router sees context, chooses LOCAL or API, and gets a score. It is like a simplified RL problem with one decision, not a long game."

## Slide 6 - Where Reinforcement Learning Fits

Title: This Used RL Ideas, But The Best Method Was Simpler

Content:

- RL usually means learning actions from rewards.
- Here, the action is simple:
  - LOCAL: keep the cheap answer.
  - API: call the expensive model.
- I tried direct policy-gradient training with REINFORCE.
- It was unstable because the reward signal is sparse and the dataset is small.
- Supervised imitation of the best offline decision was more stable.

Simple definitions:

- Reinforcement learning: learning what action to take by receiving rewards or penalties.
- REINFORCE: a classic policy-gradient RL algorithm that updates the policy based on sampled rewards.
- Sparse reward: useful feedback happens rarely, making learning harder.
- Supervised learning: training from known labels, like "for this prompt, the best action was API."

Main takeaway:

- RL framing was useful for the objective and evaluation, but direct RL training was not the best tool for this offline routing setup.

## Slide 7 - Models and Baselines

Title: What I Compared

Content:

Generation models:

- Cheap model: Qwen2.5-Coder-7B-Instruct, run locally.
- Expensive model for MBPP: Qwen 3.7 Max via OpenRouter.
- Expensive model for held-out EvalPlus: Claude Sonnet 4.6.

Routing policies:

- Always cheap: never escalate.
- Always expensive: always call the strong model.
- Prompt-length heuristic: escalate longer prompts.
- Cheap-then-escalate: escalate only if visible tests fail.
- Learned routers: logistic/MLP, ModernBERT, Qwen3.5-0.8B LoRA, REINFORCE.
- Oracle: an impossible upper bound that knows both outcomes in hindsight.

Simple definitions:

- Baseline: a simple comparison method that a new method should beat.
- Oracle: a "best possible" reference that uses information unavailable at deployment.
- LoRA: a lightweight way to fine-tune a model by training small adapter weights instead of the whole model.

## Slide 8 - Dataset and Evaluation Setup

Title: How The Router Was Tested

Content:

- Development benchmark: MBPP-sanitized, 427 Python programming tasks.
- Held-out benchmarks: HumanEval+ and MBPP+ from EvalPlus.
- Each model generated code with greedy decoding.
- Code was executed in an isolated Python subprocess with a timeout.
- Visible tests were used by the router.
- Hidden or plus tests were used only for final scoring.

Simple definitions:

- Benchmark: a standardized dataset used to compare methods.
- MBPP: a set of small Python programming tasks.
- HumanEval: another Python coding benchmark.
- EvalPlus: stricter versions of coding benchmarks with additional hidden tests.
- Greedy decoding: the model always picks the most likely next token, making runs more deterministic.

Suggested visual:

- Dataset split diagram: prompt plus visible test goes to router; hidden tests are locked away for scoring.

## Slide 9 - First Finding: There Is A Routing Opportunity

Title: Most Tasks Did Not Need The Expensive Model

Content:

- On 427 MBPP tasks:
  - 343 tasks had tied scores between cheap and expensive models.
  - The expensive model strictly won on 82 tasks.
- This means a router does not need to call the expensive model every time.
- The hard part is identifying the minority of tasks where escalation matters.

Suggested visual:

- Bar chart:
  - "Tie" = 343 tasks.
  - "Expensive wins" = 82 tasks.
  - Optionally include "cheap wins" if shown in the source figure.

Speaker note:

- Emphasize that routing only works if easy and hard prompts can be separated. The project found that visible test results separate them much better than prompt text alone.

## Slide 10 - Main MBPP Result

Title: Simple Verifier-Aware Routing Nearly Matched The Oracle

Content:

On MBPP-sanitized:

- Cheap local model alone: 78.5% all-pass.
- Expensive model alone: 95.6% all-pass.
- Cheap-then-escalate:
  - 95.8% hidden pass rate.
  - 25.7% normalized cost.
  - 16.9% escalation rate.
- Best learned Qwen router point:
  - 96.1% pass rate.
  - 22.4% normalized cost.
  - more seed and calibration sensitivity.

Simple definitions:

- Pass rate: fraction of tasks where the generated code passes all evaluation tests.
- Normalized cost: cost scaled so always using the expensive model is around 1.0.
- Escalation rate: fraction of tasks sent to the expensive model.
- Calibration: choosing the right threshold so predicted probabilities map to the desired operating behavior.

Suggested visual:

- Cost-quality scatter plot:
  - always cheap at low cost and lower quality.
  - always expensive at high cost and high quality.
  - cheap-then-escalate near high quality at much lower cost.

## Slide 11 - Held-Out Result: EvalPlus With Claude Sonnet 4.6

Title: The Simple Rule Generalized

Content:

HumanEval+:

- Always cheap: 0.793 pass rate.
- Always Sonnet: 0.915 pass rate at full cost.
- Cheap-then-escalate: 0.915 pass rate at 0.192 cost.

MBPP+:

- Always cheap: 0.725 pass rate.
- Always Sonnet: 0.823 pass rate at full cost.
- Cheap-then-escalate: 0.825 pass rate at 0.229 cost.

Headline:

- Cheap-then-escalate matched Sonnet-level quality at roughly 19-23% of normalized API spend.

Simple definitions:

- Generalization: performance on data not used to develop or tune the method.
- Plus tests: extra hidden tests added by EvalPlus to make benchmark scoring more reliable.

Suggested visual:

- Two grouped bars, HumanEval+ and MBPP+, showing pass rate and cost for always cheap, always Sonnet, and cheap-then-escalate.

## Slide 12 - What The Learned Router Added

Title: Learned Routing Worked, But Needed Care

Content:

- The Qwen3.5-0.8B LoRA router learned to output LOCAL or API.
- It could find competitive cost-quality points.
- It did not reliably dominate the simple cheap-then-escalate rule.
- It was sensitive to:
  - random seed,
  - probability threshold,
  - benchmark shift.
- Recalibrating on EvalPlus improved five-seed combined score from 0.833 to 0.889.

Simple definitions:

- Seed: the random initialization used in training; different seeds can lead to different trained models.
- Threshold: the cutoff above which the router escalates.
- Distribution shift: when the deployment data differs from the training data.

Speaker note:

- The learned router is not useless. It is promising, but not something I would deploy without calibration, monitoring, and fallback rules.

## Slide 13 - Why REINFORCE Struggled

Title: Direct RL Was Fragile Here

Content:

- Prompt-only REINFORCE often collapsed to always-cheap when cost penalties were high.
- At low cost penalties, it tended to over-escalate.
- Warm-starting from supervised Qwen helped, but did not produce a robust gain.
- In this project, supervised oracle imitation was the better default because both actions' outcomes were already logged offline.

Simple definitions:

- Policy gradient: an RL method that changes the policy to make rewarded actions more likely.
- Collapse: when training falls into a trivial behavior, like always choosing cheap.
- Offline dataset: a fixed dataset collected before training, rather than live exploration during training.
- Oracle imitation: training the model to copy the best hindsight decision available in the logged data.

Key lesson:

- If we can cheaply label the best action from logs, supervised learning can beat direct RL in stability.

## Slide 14 - Engineering Architecture

Title: What A Production Version Could Look Like

Content:

```text
Request
  -> cheap local code model
  -> sandboxed visible tests
  -> routing policy
       -> accept local result
       -> or call approved strong API model
  -> response
  -> logs for monitoring and recalibration
```

Engineering considerations:

- Sandboxing: generated code must run in a constrained environment.
- Timeouts: prevent infinite loops or expensive execution.
- Budget controls: cap escalation rate or spend.
- Observability: log prompt metadata, decision, test result, latency, cost, and downstream quality signals.
- Recalibration: periodically update thresholds using recent traffic.

Simple definitions:

- Sandbox: an isolated environment for running untrusted code safely.
- SLA: a service-level agreement, often around latency and availability.
- Shadow mode: running the router without changing production behavior, just logging what it would have done.

## Slide 15 - What I Would Deploy First

Title: Deploy The Simple Verifier Rule Before A Learned Router

Content:

Recommended first version:

- Run the cheap local model.
- Run visible unit tests in a sandbox.
- If tests pass, return the cheap result.
- If tests fail, escalate to the strong model.
- Add spend limits and monitoring.
- Run in shadow mode before serving real traffic.

Why this first:

- Simple and explainable.
- Strong empirical result.
- No model-training dependency.
- Easier to debug.
- Learned routers can be added later as optional refinements.

Speaker note:

- This is the main work-relevant conclusion: the strongest practical path is not necessarily the most complex ML method.

## Slide 16 - Limitations

Title: What This Does Not Prove Yet

Content:

- Results are strongest for Python tasks with executable unit tests.
- Local inference was often treated as zero API cost; real GPU cost and latency need careful accounting.
- The learned router needs recalibration when benchmarks or traffic distributions change.
- The project focused mainly on binary routing: cheap local vs expensive API.
- Production prompts may be messier than benchmark prompts.

Simple definitions:

- Binary routing: choosing between two actions or model tiers.
- Multi-tier routing: choosing among more than two model options, such as 1.5B, 7B, 9B, and API.

Suggested visual:

- "Known good" box: coding tasks with tests.
- "Needs more work" box: open-ended coding, multi-language, production traffic, multi-tier routing.

## Slide 17 - Future Work

Title: Where I Would Take This Next

Content:

- Add true latency and GPU amortization into the cost model.
- Train on more benchmarks to reduce calibration shift.
- Extend from binary routing to multi-tier routing.
- Use reward-gap-weighted supervised training so the router focuses on high-impact mistakes.
- Test on internal coding tasks in shadow mode.
- Explore domains beyond code where verifiers exist, such as SQL, data transformations, config generation, or tests themselves.

Simple definitions:

- GPU amortization: spreading hardware cost across many requests to estimate real per-request cost.
- Reward gap: how much better one routing action is than another on a specific task.
- High-impact mistake: a wrong routing decision that loses a lot of quality or wastes a lot of cost.

## Slide 18 - Final Takeaway

Title: The Best Signal Was Not The Prompt, It Was The Test Result

Content:

- Prompt-only routing was weak.
- Verifier-aware routing was strong.
- A simple cheap-then-escalate rule matched strong-model quality on held-out EvalPlus at about 19-23% of normalized API cost.
- Learned routers are promising but need calibration and monitoring.
- Direct RL was a useful experiment, but supervised methods were more stable in this offline setting.

Closing line:

- For code generation, the practical recipe is: start cheap, verify, escalate only when the cheap answer gives evidence that it failed.

## Optional Backup Slide - Glossary

Use this if questions reveal that the audience wants more ML background.

- LLM: a language model trained to predict and generate text or code.
- Router: a component that chooses which model or path should handle a request.
- Context: the information available when making a decision.
- Action: the choice the router makes, such as LOCAL or API.
- Reward: the score assigned to an action.
- Contextual bandit: a one-decision RL-style problem: observe context, choose action, get reward.
- RL: learning from rewards instead of fixed labels.
- REINFORCE: a policy-gradient RL algorithm that increases the probability of actions that got good rewards.
- Supervised learning: learning from labeled examples.
- Oracle: an impossible best-case decision rule used as an upper bound.
- Calibration: adjusting thresholds so model scores lead to the right decisions.
- Verifier: an automated checker, such as unit tests for code.
- Hidden tests: tests used for final evaluation but not available to the router.
- LoRA: lightweight fine-tuning through small adapter weights.

## Optional Backup Slide - The Core Formula

Title: Cost-Quality Objective

Content:

```text
R(x, a) = quality(x, a) - lambda * cost(a)
```

How to read it:

- `x` is the coding task.
- `a` is the action: keep local or call API.
- `quality` is whether the chosen answer passes tests.
- `cost` is normalized spend or latency.
- `lambda` says how much we care about cost.

Plain-English version:

- "Choose the action that gives the best quality after subtracting a cost penalty."

