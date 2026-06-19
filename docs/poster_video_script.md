# Poster Video Script — Cost-Aware Bandit Routing for Code Generation

Target length: 5-7 minutes  
Recommended delivery: speak naturally, do not read every number in every table. Use the poster as the visual anchor and point to sections as you speak.

---

## 0:00-0:35 — Opening and Big Picture

Hi, my name is Mauricio Berlanga, and my project is **Cost-Aware Bandit Routing for Code Generation**.

The big-picture problem is that strong code models are accurate but expensive, while smaller local models are cheap but fail on some tasks. If we always use the small model, we save cost but lose quality. If we always use the strongest model, we get good quality but pay unnecessary API cost on easy tasks.

So the main question is: **can we learn or design a router that decides when the cheap local answer is good enough and when it is worth escalating to a stronger model?**

In this project, I frame that as a cost-sensitive contextual bandit problem.

---

## 0:35-1:20 — Objective and Bandit Framing

The reward is:

```text
R(x, a) = quality(x, a) - lambda * cost(a)
```

Here, `x` is a coding problem, `a` is the routing action, quality is whether the generated code passes tests, and cost is the normalized cost of using the selected model.

The lambda parameter controls the tradeoff. When lambda is small, the router should care more about quality. When lambda is large, it should become more conservative about expensive calls.

The actions are simple:

```text
LOCAL: keep the cheap 7B completion
API: escalate to a stronger model
```

The core project contribution is studying this routing problem in a setting where code generation has a useful extra signal: **visible unit tests**.

---

## 1:20-2:10 — Why Code Routing Is Special

A lot of LLM routing work uses prompt features, model confidence, or prompt length. But code generation gives us something more concrete.

We can run the cheap model first, execute visible unit tests, and observe whether the cheap completion appears correct. That creates a verifier-aware routing state.

The router state is:

```text
task prompt
cheap 7B completion
visible unit-test score
visible error signal
```

Then the router decides whether to keep the local result or call the stronger API model.

This is different from prompt-only routing because the decision is made after observing the cheap model’s actual behavior on tests. That is why the poster emphasizes that verifier feedback is the main signal.

---

## 2:10-3:05 — Methods Compared

I compared several policies.

First, simple baselines:

```text
always cheap
always strong
random matched
prompt-length heuristic
```

Then oracle and verifier-aware policies:

```text
cheap-then-escalate
sequential hindsight oracle
```

The cheap-then-escalate baseline is deterministic: it keeps the cheap answer if visible tests pass, and escalates if visible tests fail.

Then I trained learned routers:

```text
prompt-feature routers
ModernBERT semantic router
Qwen3.5-0.8B LoRA router
REINFORCE policy-gradient router
```

The Qwen router is a small language model fine-tuned to output either `LOCAL` or `API`. It sees the same verifier-aware state as the cheap-then-escalate policy.

For REINFORCE, I used the sampled routing action, the cost-sensitive reward, and a variance-reduced baseline. The important finding is that direct policy-gradient optimization was unstable in this sparse-reward setting.

---

## 3:05-4:20 — Milestone MBPP Sweep and Main Result

The main development benchmark is MBPP-sanitized with 427 tasks.

The milestone first built the logged dataset that made the rest of the project possible. I evaluated two small local models served with vLLM on DGX Spark:

```text
Qwen2.5-Coder-7B
Qwen3.5-9B
```

and four stronger OpenRouter models:

```text
Claude Sonnet 4.6
DeepSeek V4 Pro
GPT-5.3 Codex
Qwen 3.7 Max
```

Each model produced one greedy completion per task, and I scored the generated code in an isolated Python subprocess with a 10-second timeout. The two local models reached about 75 to 79 percent all-tests pass rate. The stronger API models varied a lot: Claude reached about 91 percent, GPT about 94 percent, and Qwen 3.7 Max about 96 percent. DeepSeek was much lower because of extraction and hidden-token anomalies, so I treated it as diagnostic rather than a primary routing model.

That milestone sweep gave two important findings. First, bigger or more expensive was not automatically better. Second, most tasks were ties: the cheap and expensive models had the same score on 343 out of 427 tasks, while the expensive model strictly won on 82 tasks. That is exactly the routing opportunity: most API calls are unnecessary, but a minority of tasks really benefit from escalation.

The simplified frontier in the middle of the poster shows the routing result. Always cheap is low cost but lower quality. Always strong has high quality but full cost. The oracle shows the best possible routing frontier if we knew the outcome of both model choices.

The verifier-aware cheap-then-escalate policy reaches about:

```text
0.958 hidden-test pass rate
0.257 normalized sequential cost
```

The best learned Qwen router point is close:

```text
0.961 hidden-test pass rate
0.224 normalized sequential cost
```

So the learned router is viable, but the broader lesson is that the visible verifier signal is doing a lot of the work. Prompt-only routing was much weaker, and the learned router was sensitive to calibration and random seed.

---

## 4:20-5:20 — EvalPlus / Sonnet Generalization

To test generalization beyond MBPP-sanitized, I ran EvalPlus using HumanEval+ and MBPP+.

For this run, the cheap model is:

```text
Qwen2.5-Coder-7B-Instruct
```

and the strong model is:

```text
Claude Sonnet 4.6 through OpenRouter
```

I used Sonnet because it performed very well in the earlier expensive-model comparison and used relatively few tokens.

The key result is that cheap-then-escalate matches or slightly beats always-Sonnet quality while using far less normalized API cost.

On HumanEval+:

```text
always cheap: 0.793
always Sonnet: 0.915
cheap-then-escalate: 0.915 at 0.192 normalized API cost
```

On MBPP+:

```text
always cheap: 0.725
always Sonnet: 0.823
cheap-then-escalate: 0.825 at 0.229 normalized API cost
```

So the headline result is: **we can get approximately Sonnet-level quality at about 19-23 percent of normalized API cost**.

The actual Sonnet spend for the EvalPlus run was also small, about 75 cents total, which supports the practicality of this evaluation.

---

## 5:20-6:05 — Learned Qwen Router on EvalPlus

I also evaluated the learned Qwen router on the EvalPlus/Sonnet setting.

This is important because the learned router was trained on MBPP-sanitized, so this tests whether it transfers to a different benchmark and a different strong model.

The best Qwen seed transferred partially. On the combined HumanEval+ and MBPP+ set, the best seed achieved:

```text
score: 0.851
normalized API cost: 0.237
escalation rate: 18.8 percent
```

That is close to the deterministic cheap-then-escalate rule, but it does not beat it.

One important failure mode is calibration shift. A seed that worked well on MBPP became too conservative on EvalPlus and under-escalated. This suggests that learned routers may need benchmark-specific calibration or more robust training, while visible-test failure remains a strong and stable rule.

---

## 6:05-6:40 — REINFORCE and Failure Modes

The REINFORCE experiments were also informative.

The initial prompt-only REINFORCE policy collapsed to always-cheap, especially when the cost penalty was high. This happened because expensive-only wins are sparse, and if exploration dies early, the policy learns that cheap is usually safer on average.

Warm-starting from the supervised Qwen router helped, but the improvements were small and unstable. The best ablation improved mean reward only slightly over supervised Qwen.

So the conclusion is not that REINFORCE is impossible here. The conclusion is that naive policy-gradient training is fragile when rewards are sparse, the dataset is small, and calibration matters.

---

## 6:40-7:05 — Limitations and Takeaway

There are three main limitations.

First, the headline cost treats local inference as zero API cost. That is reasonable for API-spend analysis, but the final report should also include latency or local GPU cost sensitivity.

Second, the learned Qwen router transfers only partially to EvalPlus/Sonnet and does not beat the simple visible-test rule without recalibration.

Third, the experiments use unit-test pass rate as quality, so the conclusions are strongest for coding tasks where verifier feedback is available.

The main takeaway is: **for code generation, cost-aware routing works best when it uses verifier feedback.** A cheap local model plus visible tests can avoid most expensive API calls while preserving strong-model quality.
