# Student Guide: Implement the REINFORCE Router

## Why this file exists

This is a step-by-step guide for writing the essential REINFORCE update
yourself. The course guidelines allow AI assistance for standard coding tasks,
data pipelines, and minor debugging, but expect essential deep-RL algorithm
code to be written independently. Include this use of AI in the final report's
AI Tools Disclosure.

Do not start by fine-tuning Qwen. First implement and verify a small
prompt-feature MLP policy. Once its REINFORCE update is correct, reuse the same
objective for the Qwen3.5 router.

## Initial scope

Implement one-step, prompt-only, binary contextual-bandit routing:

| Item | Value |
|---|---|
| Context | Nine prompt features from `routing/router_features.py` |
| Action `0` | Use local 7B generation |
| Action `1` | Use expensive API generation |
| Reward | `score - lambda * normalized_cost` |
| Policy | Small MLP producing one Bernoulli logit |
| Training split | `train` only |
| Threshold calibration | `validation` and `prompt` only |
| Final metrics | `test` only |

Do **not** train against oracle action labels. That would be supervised oracle
imitation, which is already implemented in `scripts/06_supervised_mlp_router.py`.
REINFORCE must sample an action from its current policy and optimize the reward
observed for that sampled action.

## Existing code to reuse

Read these files before writing code:

- `routing/bandit_data.py`
- `routing/router_features.py`
- `routing/routing_csv.py`
- `routing/metrics.py`
- `routing/policies.py`
- `routing/supervised.py`
- `routing/bootstrap.py`
- `scripts/06_supervised_mlp_router.py`
- `tests/test_routing_metrics.py`

The important existing boundary is:

```python
batch = build_binary_logged_bandit(df, lam)
```

It returns:

| Field | Shape | Meaning |
|---|---:|---|
| `batch.contexts` | `[n_tasks, 9]` | Prompt feature vectors |
| `batch.scores` | `[n_tasks, 2]` | Logged cheap and expensive scores |
| `batch.costs` | `[n_tasks, 2]` | Logged normalized costs |
| `batch.rewards` | `[n_tasks, 2]` | `scores - lambda * costs` |

Both arms were executed during collection, so the full reward matrix exists
offline. During REINFORCE training, still sample exactly one action per task
and index only the corresponding reward. Use the other arm only for evaluation
and oracle-regret reporting.

## The mathematical update

For task `i`:

```text
x_i                  context vector
z_i = policy(x_i)    one scalar logit
a_i ~ pi(. | x_i)    sampled Bernoulli action
r_i = R[i, a_i]      reward for the sampled action
b                    detached baseline
A_i = r_i - b        advantage
```

The objective to maximize is:

```text
J(theta) = mean_i [ A_i * log pi_theta(a_i | x_i) ]
```

PyTorch optimizers minimize a loss, so your loss must be the negative of that
objective:

```text
L(theta) = -mean_i [ A_i * log pi_theta(a_i | x_i) ]
```

The baseline reduces variance. It must not receive gradients. Start with the
mean sampled reward of the current batch:

```text
b = mean_i(r_i), detached from autograd
```

Do not add entropy bonuses, learned critics, multi-step returns, or Qwen LoRA
until this minimal version passes the tests below.

## Step 1: Create the training script

Create:

```text
scripts/10_reinforce_router_student.py
```

Use `scripts/06_supervised_mlp_router.py` as the structural template. Keep its:

- argument parsing
- project paths
- CSV loading
- `prepare_binary_routing_df(...)`
- `normalize_costs(...)`
- train / calibration / test split discipline
- `StandardScaler`
- `PromptMLPRouter`
- held-out summary pattern
- five-seed loop
- lambda-grid loop
- CSV output

Change the default output to:

```text
results/reinforce_router.csv
```

Recommended initial arguments:

```text
--epochs 1000
--learning-rate 0.001
--bootstrap-resamples 2000
--seeds 0 1 2 3 4
```

Add an optional:

```text
--gradient-clip 1.0
```

## Step 2: Build bandit batches

After normalizing the dataframe and splitting it, construct a logged bandit
batch separately for each lambda:

```python
train_bandit = build_binary_logged_bandit(train, lam)
```

Scale contexts using training statistics only:

```text
fit scaler on train_bandit.contexts
transform train contexts
transform calibration prompt features
transform test prompt features
```

Convert the scaled training contexts and reward matrix into float tensors:

```text
x_train shape       [n_train, 9]
reward_matrix shape [n_train, 2]
```

Add assertions for both shapes before training.

## Step 3: Write the policy

Reuse the MLP shape from `PromptMLPRouter`:

```text
Linear(9, hidden_dim)
ReLU
Linear(hidden_dim, hidden_dim)
ReLU
Linear(hidden_dim, 1)
```

Its forward pass returns one scalar logit per task:

```text
logits shape [n_train]
```

Use:

```python
torch.distributions.Bernoulli(logits=logits)
```

This distribution gives you:

- `.sample()` for actions
- `.log_prob(actions)` for sampled-action log probabilities
- `.entropy()` later, if an entropy ablation becomes necessary
- `torch.sigmoid(logits)` for escalation probabilities during evaluation

## Step 4: Write the student-owned REINFORCE block

Inside each training epoch:

1. Run the policy on all training contexts to get logits.
2. Construct a Bernoulli distribution from the logits.
3. Sample one binary action per task.
4. Convert sampled actions to integer indices for reward lookup.
5. Gather one selected reward per task from the `[n_train, 2]` reward matrix.
6. Compute a scalar baseline from selected rewards and detach it.
7. Compute one advantage per task.
8. Ask the distribution for each sampled action's log probability.
9. Translate the loss equation above into PyTorch yourself.
10. Zero gradients.
11. Backpropagate.
12. Clip gradients with the configured maximum norm.
13. Step the optimizer.

Leave a short comment above your update:

```python
# Student-authored REINFORCE objective: maximize sampled reward advantage.
```

The few lines for steps 6 through 9 are the essential RL implementation.
Write them yourself. If the loss is correct:

- higher-than-baseline sampled reward increases that action's probability
- lower-than-baseline sampled reward decreases that action's probability
- the baseline tensor has no gradient path

## Step 5: Add minimal diagnostics

Every 50 epochs, record:

| Diagnostic | Why |
|---|---|
| Mean selected reward | Detect learning direction |
| Baseline value | Verify scale |
| Mean advantage | Should be near zero with batch-mean baseline |
| Mean escalation probability | Detect collapse to one action |
| Sampled escalation rate | Compare behavior with probabilities |
| Gradient norm | Detect exploding or zero gradients |
| Loss | Useful for debugging, but not the research metric |

Do not decide whether the policy is good from training loss alone. The
research metric is held-out reward after validation calibration.

## Step 6: Evaluate without test leakage

After training:

1. Switch to `model.eval()`.
2. Use `torch.no_grad()`.
3. Compute escalation probabilities for calibration rows.
4. Compute escalation probabilities for test rows.
5. Choose a reward-maximizing threshold on calibration rows only:

```python
threshold, calibration_reward = choose_reward_threshold(
    calibration,
    calibration_probability,
    lam,
)
```

6. Apply the frozen threshold to test probabilities:

```python
applied = apply_probability_policy(test, test_probability, threshold)
```

7. Report:

```python
evaluate_policy(applied, lam)
paired_bootstrap_policy_metrics(applied, lam, ...)
```

Store at least:

```text
policy
lambda
seed
threshold
calibration_reward
pass_rate
avg_cost_norm
avg_reward
expensive_call_rate
regret_to_oracle
bootstrap interval columns
```

## Step 7: Add tests before running experiments

Create:

```text
tests/test_reinforce_student.py
```

Write focused tests for the behavior of your update. Keep the tests tiny and
deterministic.

### Test A: preferred expensive action becomes more probable

Use one repeated context and rewards:

```text
cheap reward     0.0
expensive reward 1.0
```

Record escalation probability before training. Run your update repeatedly.
Assert escalation probability increased materially.

### Test B: preferred cheap action becomes more probable

Use one repeated context and rewards:

```text
cheap reward     1.0
expensive reward 0.0
```

Record escalation probability before training. Run your update repeatedly.
Assert escalation probability decreased materially.

### Test C: selected reward lookup is correct

Use:

```text
rewards =
[
  [0.1, 0.9],
  [0.7, 0.2],
]

actions = [1, 0]
```

Assert selected rewards equal:

```text
[0.9, 0.7]
```

### Test D: baseline is detached

After constructing your baseline, assert it does not require gradients.

### Test E: output CSV schema

Run a short smoke configuration and assert the output includes the metric
columns listed in Step 6.

Run:

```bash
.venv/bin/python -m unittest discover -s tests -v
```

Do not start the full seed sweep until all tests pass.

## Step 8: Run a smoke experiment

Use one lambda, one seed, and fewer epochs first:

```bash
.venv/bin/python scripts/10_reinforce_router_student.py \
  --input data/mbpp_routing_qwen.csv \
  --cheap-arm 7b \
  --epochs 200 \
  --seeds 0 \
  --bootstrap-resamples 200
```

Inspect:

- Did the script complete?
- Is escalation probability finite?
- Is the held-out reward finite?
- Is the expensive-call rate between `0` and `1`?
- Did the policy collapse to always cheap or always expensive?
- Is regret non-negative?

Collapse is not automatically a bug. At high lambda, always cheap may be the
correct behavior. At lambda `0`, always expensive may be reasonable.

## Step 9: Run the registered experiment grid

After the smoke run and tests pass:

```bash
.venv/bin/python scripts/10_reinforce_router_student.py \
  --input data/mbpp_routing_qwen.csv \
  --cheap-arm 7b \
  --epochs 1000 \
  --seeds 0 1 2 3 4 \
  --bootstrap-resamples 2000
```

The script should evaluate the lambda grid already registered in
`routing/config.py`:

```text
{0, 0.05, 0.1, 0.2, 0.5, 1, 2, 5}
```

Compare:

```text
results/reinforce_router.csv
results/supervised_router.csv
results/supervised_mlp_router.csv
results/cheap_then_escalate.csv
```

It is acceptable if REINFORCE underperforms supervised imitation. With roughly
400 tasks, that is a plausible and reportable result. Do not tune solely to
force REINFORCE to win.

## Step 10: Extend to verifier-aware state

Only after the prompt-only implementation is correct:

1. Add a new builder instead of changing `build_binary_logged_bandit(...)`.
2. Use the leakage-safe rows from:

```text
data/mbpp_visible_hidden_qwen.csv
```

3. Construct context features from:

```text
prompt features
cheap visible score
cheap visible error type
cheap code length
cheap latency
```

4. Define actions:

```text
0 = accept cheap result
1 = escalate after cheap result
```

5. Use hidden scores only for rewards:

```text
accept reward =
    cheap_hidden_score
    - lambda * cheap_cost_norm

escalate reward =
    expensive_hidden_score
    - lambda * (cheap_cost_norm + expensive_cost_norm)
```

The sequential escalation reward pays for both generations. Hidden scores must
never enter the policy context.

Write new leakage tests before running verifier-aware REINFORCE.

## Step 11: Extend the objective to Qwen3.5 LoRA

Only after:

- prompt-only MLP REINFORCE passes tests
- verifier-aware MLP REINFORCE passes leakage checks
- supervised `Qwen/Qwen3.5-0.8B` LoRA SFT is stable

Then reuse the same objective with Qwen token probabilities:

| MLP version | Qwen version |
|---|---|
| Bernoulli action | Generate or score `LOCAL` / `API` |
| Bernoulli action log probability | Log probability of selected action token |
| Indexed logged reward | Same indexed logged reward |
| Detached reward baseline | Same detached baseline |
| Policy-gradient loss | Same mathematical loss |

Start with `Qwen/Qwen3.5-0.8B`. Use `Qwen/Qwen3.5-2B` only as the scaling
ablation. Keep the input text-only even though Qwen3.5 supports multimodal
inputs.

Do not attempt Qwen REINFORCE until the MLP test suite proves that the sampled
action, reward lookup, detached baseline, and loss direction are correct.

## Common bugs

| Symptom | Likely cause | Check |
|---|---|---|
| Reward never changes | No optimizer step or zero gradient | Gradient norm |
| Policy learns the worse action | Missing negative sign in loss | Tests A and B |
| Runtime shape error in reward lookup | Actions not converted to integer indices | Tensor dtypes and shapes |
| Baseline changes gradients incorrectly | Baseline not detached | Test D |
| Implausibly strong test result | Test rows used for threshold tuning | Split discipline |
| Verifier-aware cost too low | API escalation did not include cheap cost | Sequential reward formula |
| Verifier-aware result leaks | Hidden score included in context | Leakage test |
| Every seed differs wildly | Variance too high | Verify baseline, lower LR, then consider entropy |
| Always cheap at high lambda | Possibly correct | Compare with oracle and always-cheap |
| Always expensive at lambda zero | Possibly correct | Compare with oracle and always-expensive |

## Definition of done

The first REINFORCE milestone is complete when:

- `scripts/10_reinforce_router_student.py` exists
- your student-authored update is clearly marked
- deterministic behavioral tests pass
- all existing tests still pass
- the prompt-only binary lambda grid runs for five seeds
- `results/reinforce_router.csv` is generated
- results are compared with supervised MLP and cheap-then-escalate
- a research-log entry records the outcome, including negative results
- the final report AI Tools Disclosure states that AI provided implementation
  guidance and debugging support while the essential REINFORCE update was
  written independently
