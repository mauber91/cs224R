Start with the offline dataset/evaluation harness, not the RL algorithm.

Your proposal depends on this pipeline: run a cheap model and a stronger model on the same unit-tested coding tasks, record test_score and cost, then train routers from those outcomes. That dataset is the foundation for everything else in the proposal.

Step 1 — Pick the benchmark and make tests run

Start with MBPP, not HumanEval.

Why MBPP first:

More examples.
Simple function-level Python tasks.
Easier to split into train/validation/test.
Less infrastructure than repo-level benchmarks.

Your first milestone should be:

Given one MBPP task, generate code, execute the tests, and return pass/fail or test pass fraction.

Before touching RL, make this work end-to-end.

Deliverable:

task_id
prompt
generated_code
tests_passed
tests_total
test_score
runtime_error / syntax_error / timeout
Step 2 — Choose cheap and expensive models

Keep it simple.

For the cheap model, use one small local/open model:

Qwen2.5-Coder 1.5B or 3B
DeepSeek-Coder 1.3B/6.7B
StarCoder2 3B

For the expensive model, use one stronger model:

GPT-4.1-mini / GPT-4.1 / Claude / Gemini
or a larger local model if you want to avoid API costs

For the project, you don’t need the absolute best model. You need a meaningful quality/cost gap.

Start with:

cheap = Qwen2.5-Coder-1.5B or 3B
expensive = GPT-4.1-mini or another strong API coding model
Step 3 — Generate the logged routing dataset

For each MBPP task:

run cheap model once
run expensive model once
run tests on both
record score_cheap, score_expensive
record cost_cheap, cost_expensive

This gives you the offline contextual bandit dataset promised in your proposal. Your reward is:

R = test_score - λ * cost

which is exactly how you framed the project.

At this stage, do not train anything yet. Just collect enough clean rows.

A good first target:

100–200 MBPP tasks
2 models
1 sample per model
unit-test score
token/cost estimate
Step 4 — Build dumb baselines first

Before REINFORCE, implement:

always cheap
always expensive
random routing
prompt-length heuristic
oracle router

The oracle router is important:

oracle_action = argmax(score_model - λ * cost_model)

It tells you the best possible routing performance if the router made perfect decisions. This gives you an upper bound.

Your first table should look like:

Policy              Pass Rate   Avg Cost   Reward   Expensive Calls
Always cheap        ...
Always expensive    ...
Random              ...
Length heuristic    ...
Oracle              ...

This will immediately tell you whether the project has signal.

Step 5 — Train the supervised router

Train this before the RL router.

Input features:

prompt length
number of tests
function signature length
number of constraints
keywords like sort, graph, recursion, DP, string, list, math
maybe embedding features later

Label:

best action under R = test_score - λ * cost

Use logistic regression or a tiny MLP.

This is your oracle-imitation router, which you explicitly promised in the proposal.

Step 6 — Then implement REINFORCE contextual bandit

Only after the supervised router and baselines work.

Policy:

πθ(a | s)

Action:

0 = cheap
1 = expensive

Reward:

R(s, a) = test_score(s, a) - λ * cost(a)

Update:

∇θ log πθ(a|s) * (R - b)

That matches the equation in your submitted proposal.

Do not use PPO. It is unnecessary for a one-step contextual bandit.

Step 7 — Make the main plot

Your final report needs one killer plot:

x-axis: average cost
y-axis: pass rate

Each point comes from a different λ.

Compare:

always cheap
always expensive
heuristic
supervised router
REINFORCE router
oracle

That plot directly answers your research question: whether learned routing improves the cost-quality tradeoff. Your proposal already says this is the main evaluation.

Immediate next 3 days

I’d do this in order:

Day 1: Set up MBPP loading + test execution.
Day 2: Run one cheap model on 20 tasks and debug parsing/execution.
Day 3: Run both cheap and expensive models on 50–100 tasks and build the first baseline table.

Do not start with the router. The router is the easy part. The hard part is getting reliable code generation, extraction, sandboxed test execution, and scoring.

Your first real checkpoint

You’re in good shape once you can produce a CSV like:

task_id,prompt,cheap_output,expensive_output,cheap_score,expensive_score,cheap_cost,expensive_cost

From there, the rest becomes normal ML/RL experimentation.