# Router Training Method Options

This note compares three alternatives to vanilla REINFORCE for the current
cost-aware `LOCAL` vs `API` router. The setting is an offline, full-information
two-action routing problem:

```text
context = task prompt plus optional verifier-visible state
actions = {LOCAL, API}
reward(action) = hidden_score(action) - lambda * normalized_cost(action)
```

Because the cached dataset contains outcomes for both `LOCAL` and `API`, the
router does not need to discover rewards through exploration. Methods that use
both logged rewards directly should be more stable than sampled REINFORCE.

## Option 1 - Cost-Sensitive Supervised Classification

### Core idea

For each example, compute the realized reward of each route:

```text
reward_local = local_score - lambda * local_cost
reward_api   = api_score   - lambda * api_cost
```

Then label the example with the reward-maximizing action:

```text
label = LOCAL if reward_local >= reward_api
label = API otherwise
```

For Qwen LoRA, this is the current SFT-style setup: the model receives the
router input and learns to emit the single-token decision `LOCAL` or `API`.

### Better variant: reward-gap weighting

The plain label discards how much the better action wins by. A tiny API win and
a huge API win become identical labels. Use the absolute reward gap as a sample
weight:

```text
gap = reward_api - reward_local
weight = abs(gap)
```

Weighted cross entropy:

```text
loss = weight * CE(router_logits, label)
```

This makes high-consequence routing decisions dominate training while
down-weighting examples where either route is nearly equivalent.

### Why it fits this project

- It directly optimizes the cost-sensitive action labels defined by the
  project objective.
- It is stable and easy to explain in the final report.
- It works with existing Qwen LoRA infrastructure.
- It can be swept over lambda values and calibrated on validation tasks.
- It is the strongest default method when the deadline matters.

### Risks

- Hard labels can be brittle when `reward_local` and `reward_api` are almost
  tied.
- If hidden-test outcomes are noisy, the router may overfit small reward gaps.
- It does not explicitly model uncertainty unless calibration is added after
  training.

### Implementation sketch

1. Extend the router dataset rows with:

   ```text
   reward_gap = escalate_reward - accept_reward
   sample_weight = abs(reward_gap)
   label = 1 if reward_gap > 0 else 0
   ```

2. Modify Qwen training to compute token-level cross entropy per example.

3. Multiply each example's loss by `sample_weight`.

4. Normalize by mean weight to keep loss scale stable:

   ```text
   loss = (weight * per_example_loss).sum() / weight.sum()
   ```

5. Keep the existing validation threshold calibration.

### Best use

Use this as the next practical Qwen method if the goal is to improve the
primary learned router with minimal added risk.

## Option 3 - Pairwise Ranking / Preference Learning

### Core idea

Instead of training the model to output a hard class label, train it so the
preferred action receives a higher logit than the non-preferred action.

The router produces two logits:

```text
logit_local
logit_api
```

Compute:

```text
delta = reward_api - reward_local
margin_logit = logit_api - logit_local
target_sign = +1 if delta > 0 else -1
```

Ranking loss:

```text
loss = softplus(-target_sign * margin_logit)
```

Reward-gap-weighted ranking loss:

```text
loss = abs(delta) * softplus(-target_sign * margin_logit)
```

### Why it fits this project

- It uses both action rewards naturally.
- It optimizes the relative ordering that matters for routing.
- It is lower variance than REINFORCE because there is no sampled action.
- It fits the current Qwen scoring helper, which already extracts `LOCAL` and
  `API` logits.
- It is a clean bridge between supervised learning and preference optimization.

### Difference from classification

Classification asks:

```text
Did the model assign the correct label?
```

Ranking asks:

```text
Is the better action scored above the worse action?
```

That makes ranking especially appropriate when only the relative action choice
matters and when reward magnitudes should affect confidence.

### Risks

- Requires a custom training loop rather than the current simple SFT collator.
- If the model becomes overconfident, threshold calibration may still be needed.
- It may not improve much over weighted classification if the dataset is small.

### Implementation sketch

1. Reuse `decision_pair_logits(...)` to get the two action logits for each
   prompt.

2. Build a reward tensor:

   ```text
   rewards = [accept_reward, escalate_reward]
   delta = rewards[:, API] - rewards[:, LOCAL]
   ```

3. Compute:

   ```text
   margin = logits[:, API] - logits[:, LOCAL]
   sign = where(delta > 0, +1, -1)
   weight = abs(delta)
   loss = mean(weight * softplus(-sign * margin))
   ```

4. Train the LoRA adapter with AdamW, gradient clipping, and the same validation
   threshold calibration used by SFT.

5. Evaluate on the same held-out test split and compare reward/regret.

### Best use

Use this if we want a stronger method than weighted classification while still
avoiding RL sampling variance.

## Option 6 - Offline Contextual Bandit / Full-Information Policy Optimization

### Core idea

Frame the router as a contextual bandit policy:

```text
pi(a | context) = router probability of action a
```

Since both action rewards are known offline, optimize expected reward directly:

```text
p_local, p_api = softmax(router_logits)
expected_reward = p_local * reward_local + p_api * reward_api
loss = -expected_reward
```

This is an RL-style objective without REINFORCE sampling noise.

### Why it fits this project

- It optimizes the actual expected routing reward.
- It uses both logged rewards for every example.
- It avoids sampled-action variance.
- It keeps the policy probabilistic, which is useful for threshold calibration.
- It is easy to explain as an offline contextual bandit with full-information
  rewards.

### Useful variants

#### Direct expected-reward loss

```text
loss = -mean(sum_a pi(a | x) * reward_a)
```

This is the cleanest version.

#### Advantage-weighted regression

Compute action advantages against a baseline:

```text
baseline = mean(reward_local, reward_api)
adv_local = reward_local - baseline
adv_api = reward_api - baseline
```

Train only on positive advantages:

```text
loss = -relu(adv_local) * log p_local
       -relu(adv_api)   * log p_api
```

This pushes probability toward above-baseline actions.

#### Conservative policy improvement

Only push strongly toward `API` when its advantage exceeds a margin:

```text
choose API only if reward_api - reward_local > margin
```

This protects against overreacting to noisy or tiny reward differences.

### Risks

- Direct expected-reward optimization can become overconfident quickly.
- It can exploit noise in hidden-test scores if regularization is weak.
- It may need entropy regularization or KL-to-SFT regularization to remain
  stable.
- It is slightly harder to frame for a course audience than cost-sensitive SFT,
  though still much cleaner than vanilla REINFORCE.

### Implementation sketch

1. Reuse `decision_pair_logits(...)`.

2. Compute action probabilities:

   ```text
   probs = softmax(pair_logits)
   ```

3. Compute reward matrix:

   ```text
   rewards = [[accept_reward, escalate_reward], ...]
   ```

4. Optimize:

   ```text
   expected_reward = (probs * rewards).sum(dim=1)
   entropy = Categorical(probs).entropy()
   loss = -expected_reward.mean() - entropy_coef * entropy.mean()
   ```

5. Optional: add KL regularization to keep the policy near the supervised SFT
   router:

   ```text
   loss += kl_coef * KL(pi_current || pi_sft)
   ```

6. Calibrate threshold and evaluate exactly like the SFT and REINFORCE runs.

### Best use

Use this if we want the most principled RL-adjacent alternative to REINFORCE.
It is likely more stable than sampled REINFORCE because it uses full offline
reward information.

## Recommendation

| Rank | Method | Reason |
|------|--------|--------|
| 1 | Reward-gap-weighted classification | Lowest risk, easiest to implement, report-friendly |
| 2 | Pairwise ranking | Stronger objective while remaining stable |
| 3 | Direct expected-reward optimization | Most principled RL-style alternative, but needs regularization |

Recommended experiment order:

1. Implement reward-gap-weighted Qwen LoRA.
2. If it improves or ties SFT, implement pairwise ranking.
3. If ranking is stable, try direct expected-reward optimization with entropy
   and optional KL-to-SFT regularization.

