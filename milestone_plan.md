# Milestone Execution Plan — Cost-Aware Contextual Bandit Routing for Code Generation

**Author:** Mauricio Berlanga (`mberlanga@stanford.edu`)
**Milestone due:** Fri 5/22/26, 9 PM PT (Gradescope, one-page PDF)
**Today:** Thu 5/21/26
**Template:** `CS224R Project Milestone Template/cs224r_milestone_2026.tex`

**Compute available:**
- Local PC: RTX 4090 (24 GB VRAM) + 64 GB DDR5 — primary milestone workhorse.
- NVIDIA DGX Spark (GB10, ~128 GB unified memory) — serves bigger "expensive" local models in 4-/8-bit; or fine-tuning.
- Modal: $500 credit — reproducible cloud batch inference / training; backup if local breaks.
- Stanford cloud credit: $500 — keep as final-report safety net.

This changes the plan: the cheap model goes **local on the 4090** (no API risk), the expensive model can be **either a local 32B-class model on DGX Spark or a frontier API**, and many-sample / multi-model experiments that were "stretch" become baseline.

---

## 0. What the milestone must contain (from the guidelines)

The milestone is **one page**, graded lightly, and must answer three questions:

1. **What experiments have you conducted so far?** (must include details on *at least one* experiment performed since the proposal; can be unsuccessful, but you have to have actually attempted something).
2. **Are there any changes to the research hypothesis or objective** based on initial findings?
3. **Concrete steps to bring the project from where it is now to completion.**

Also required by the guidelines:

- Names of all project members on the report (just you).
- Figures are encouraged.
- An **AI Tools Disclosure** section (small, near the end).

That is the entire grading surface. Optimize the next ~24 hours for: (a) producing one real, defensible experiment, and (b) writing it up cleanly on one page.

---

## 1. Strategic framing for the milestone

Your proposal commits you to: an offline contextual-bandit dataset on MBPP/HumanEval, an oracle-imitation supervised router, a REINFORCE contextual-bandit router, and a cost-vs.-pass-rate Pareto plot against baselines.

For the milestone you do **not** need any router trained. The most credible "one experiment" at this stage is the **logged routing dataset itself, with the baseline + oracle table computed on it.** This:

- Is directly on the critical path (Steps 1–4 of `maybeplan.md`).
- Demonstrates the harness works end-to-end (parsing, sandboxed execution, scoring).
- Produces an honest signal about whether the cost-quality gap exists at all — which materially affects what you should claim in the final report.
- Gives you a real figure (Pareto-style scatter or a simple bar chart) for the one-pager.

If that is not finishable today, the fallback is **a smaller version of the same experiment** (e.g., 50 MBPP tasks, cheap model only, with a synthetic/estimated expensive-model cost) and a discussion of failure modes (parsing errors, timeouts, etc.). The guidelines explicitly allow unsuccessful experiments as long as you discuss why.

---

## 2. Execution plan for the next ~24 hours

The plan is split into a **mandatory path** (must finish to submit a real milestone) and an **stretch path** (nice-to-have, do only if mandatory is done).

### 2.1 Mandatory path (target: finish code by ~6 PM, writeup by ~9 PM tonight)

**M1. Repo + environment skeleton (~30 min).**

- `git init` a small project repo: `routing/`, `data/`, `results/`, `scripts/`, `report/`.
- Pin a Python env (`uv`, `conda`, or `venv`) with: `datasets`, `transformers` (only if using a local HF model), `openai` or `anthropic` (for expensive model), `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `tqdm`, `pyyaml`.
- A single `.env` for API keys; never commit it.

**M2. MBPP loader + safe test executor (~1–2 hr). This is the riskiest piece.**

- Load MBPP from `datasets` (`mbpp` or `mbpp/sanitized`). Sanitized has ~427 cleaner tasks; pick **sanitized**.
- For each task: prompt, `test_list`, `test_setup_code`, `code` (reference solution).
- Implement `run_tests(generated_code, test_list, test_setup_code) -> dict` that:
  - Writes a tempfile with `generated_code + "\n" + test_setup_code + "\n" + "\n".join(test_list)`.
  - Runs in a subprocess with a hard wall-clock timeout (e.g., 10 s) and CPU/memory limits if easy (`resource.setrlimit` on macOS/Linux).
  - Catches `SyntaxError`, runtime exceptions, timeouts, and returns: `tests_passed`, `tests_total`, `test_score`, `error_type`.
- Smoke-test it on the **reference solution** for 10 tasks — they should all pass. If they do not, your harness is wrong, not the model.

**M3. Cheap and expensive model wrappers (~1 hr).**

- `cheap_model.generate(prompt) -> (code_str, n_input_tokens, n_output_tokens, latency_s)`.
- `expensive_model.generate(prompt) -> same`.
- Use a fixed extraction policy: take the first fenced ```python block; if none, take the raw completion. Document the policy in the report so failures are attributable.
- **Concrete choices given your hardware:**
  - **Cheap (local, 4090):** `Qwen2.5-Coder-7B-Instruct` (fp16 ≈ 14 GB, fits comfortably in 24 GB) served via **vLLM** for batched inference. Optionally also keep `Qwen2.5-Coder-1.5B-Instruct` cached for a 3-way action space later. vLLM gives you `usage.prompt_tokens` / `usage.completion_tokens` directly so cost accounting is clean.
  - **Expensive (pick one for the milestone — go with whichever is faster to stand up tonight):**
    1. **API (lowest risk for tomorrow):** `gpt-4.1` or `claude-sonnet-4`. Strong, no infra. Costs <$5 for 100 tasks.
    2. **Local on DGX Spark:** `Qwen2.5-Coder-32B-Instruct` in 4-bit (AWQ/GPTQ) or fp8 — fits in 128 GB unified memory with room to spare. Strong "expensive" model, fully reproducible, no API risk. Slower per token than the 4090 cheap model, which is exactly the cost asymmetry you want.
  - **Recommendation for the milestone:** cheap = Qwen2.5-Coder-7B local on 4090, expensive = API (gpt-4.1 or claude-sonnet-4). After the milestone, swap expensive to local-32B on DGX Spark and report both pairings in the final.
- **Cost model with mixed local+API:** define a single normalized cost so the bandit framing is clean:
  - For API models: `cost = input_tokens * p_in + output_tokens * p_out` (dollars).
  - For local models: `cost = α_local * (input_tokens + β * output_tokens)` where `α_local` is a per-token dollar-equivalent on rented H100/A100 hourly pricing, or equivalently energy + amortized hardware. Document the choice; the qualitative results should be insensitive to it.
  - Then set `cost_cheap_normalized = cost / cost_expensive` so `cost_expensive = 1` and λ has a clean "willing-to-pay" interpretation. Report all λ values in this normalized space.

**M4. Generate the logged dataset (~30 min wall on 4090 + API time).**

- Target: **all ~427 MBPP-sanitized tasks**, 1 sample per model at `temperature=0.0`. This is now cheap with local cheap model — batched vLLM does the whole MBPP-sanitized set in ~5–10 minutes on a 4090. Run the full set rather than 100; it costs you nothing extra and gives much better statistics. API cost for the expensive model on 427 tasks is still <$15.
- Save a CSV: `task_id, prompt, cheap_code, expensive_code, cheap_score, expensive_score, cheap_cost, expensive_cost, cheap_error, expensive_error, cheap_latency, expensive_latency`.
- Commit the CSV under `data/mbpp_routing_v0.csv`.
- **Also save raw generations as JSONL** (`data/generations_v0.jsonl`) so you can re-score later without re-running inference.

**M5. Compute baselines + oracle table (~30 min).**

- Implement five policies as pure functions over the CSV: `always_cheap`, `always_expensive`, `random_p=expensive_rate_of_oracle`, `prompt_length_heuristic` (escalate if `len(prompt) > median`), `oracle(λ) = argmax_a (score_a - λ * cost_a)`.
- Sweep λ over ~8 values (e.g., `[0, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0]`) and compute, for each policy: average pass rate, average normalized cost, average reward, expensive-call rate.
- Produce **one figure**: the cost-vs-pass-rate scatter with the oracle frontier, baselines as points, λ-sweep traced for any policy that depends on λ.

**M6. Writeup (~1.5–2 hr).**

- Fill in `cs224r_milestone_2026.tex`. Map content to required questions:
  - **Experiments** → describe M2–M5 honestly: dataset size, model versions, temperature, timeout, scoring rule, cost model. Include the figure. Include a small results table.
  - **Changes to hypothesis** → either "no changes; initial data confirms a meaningful cheap-vs-expensive cost-quality gap" or, if the gap is small, explicitly say so and adjust scope (see §3).
  - **Next steps** → supervised oracle-imitation router → REINFORCE bandit router → larger N, multiple samples, HumanEval as held-out → final Pareto plot vs. all baselines.
- Add a small **AI Tools Disclosure** sentence at the bottom (e.g., "ChatGPT/Claude were used for boilerplate around data loading, sandboxed test execution, and LaTeX formatting; the experimental design, RL formulation, and analysis are my own.").
- Strictly keep to one page. Use `\vspace{-…}` if needed, but do not shrink the font below the template default.

**M7. Sanity + submission (~30 min).**

- Re-read the one-pager out loud.
- Check that names, course code, and project title are present.
- Export PDF. Submit to Gradescope.

### 2.2 Stretch path (only if M1–M7 are done with time to spare)

With the 4090, several of these are now cheap enough that you should attempt them tonight if the mandatory path finishes early:

- **S1.** Train a logistic-regression oracle-imitation router on `[prompt_len, sig_len, n_tests, has_loop, has_recursion, …]` with label `oracle(λ=fixed)`; report held-out pass-rate/cost and overlay on the figure. ~20 minutes; **strongly recommended.**
- **S2.** `n_samples=10` per task at `temperature=0.6` for the cheap model only (cheap to do locally; expensive stays at `n=1` until post-milestone). Use this to compute `pass@k` for the cheap model and a "cheap self-consistency" feature. Free signal.
- **S3.** Add a **third action**: `cheap-then-maybe-escalate` (run cheap once, escalate iff cheap fails *visible* MBPP tests). Compute its (score, cost) per task; add it as an extra policy on the Pareto plot. This is the most interesting result you can produce tonight and matches a real-world routing pattern. Cost = `cost_cheap + (1[visible-fail]) * cost_expensive`.
- **S4.** A second figure: per-task histogram of `score_expensive - score_cheap`, to motivate routing visually.

### 2.3 Fallback plan if local inference, test execution, or APIs break

You now have three layers of fallback; the milestone is hard to lose to infra failure.

- **Fallback A — vLLM/4090 won't cooperate:** swap cheap model to **Modal** with the same Qwen2.5-Coder-7B image (Modal has prebuilt vLLM templates and bills per-second of GPU). $500 credit is more than enough; budget <$10 for the milestone.
- **Fallback B — expensive API down or rate-limited:** swap to a local 32B on DGX Spark (Qwen2.5-Coder-32B in 4-bit) — slower but functional. Document the swap.
- **Fallback C — everything is on fire:** drop expensive-model calls; use the MBPP **reference solution** as a stand-in for `expensive_score = 1` (with a documented caveat). Frame as "pipeline + oracle-upper-bound study"; satisfies the "at least one experiment" bar.

---

## 3. What to actually claim in §"Changes to hypothesis"

Three likely scenarios; pick the one your data supports:

- **A. The gap is large.** "Oracle reward dominates always-cheap and always-expensive across λ; the project hypothesis stands. Next step is to learn a router that approaches the oracle."
- **B. The gap is small (cheap ≈ expensive on MBPP-sanitized).** This is plausible for sanitized MBPP. Pivot: extend to HumanEval or MBPP-EvalPlus, or to a 3-way action space (cheap, cheap+self-test-then-escalate, expensive). This is exactly the proposal's noted extension.
- **C. Expensive ≫ cheap, but cost is also ≫.** Hypothesis unchanged; emphasize Pareto framing.

Do not invent a hypothesis change you cannot defend with your CSV.

---

## 4. Suggested final-quarter timeline (post-milestone, for context)

| Week | Dates | Deliverable |
|---|---|---|
| Now | 5/21–5/22 | Milestone: pipeline + full MBPP-sanitized dataset + baselines + oracle + ideally supervised router |
| 1 | 5/23–5/29 | Expand action space to ≥3 actions (`{1.5B, 7B, 32B/API}` and/or `cheap-then-escalate`); HumanEval+ added as held-out; `n_samples=10` per model; add `cheap_visible_test_pass_rate` as a feature |
| 2 | 5/30–6/2 | REINFORCE contextual bandit + variance-reduced baseline `b`; multi-model Pareto plot; ablations (feature set, λ sweep, action space); paired-bootstrap CIs |
| Poster | 6/3 | Print poster with 1 method figure + 1 Pareto figure + 1 takeaway figure |
| Final | 6/4–6/8 | Write final report; rerun seeds for stability; freeze numbers; submit |

---

## 5. Opinion on the project (separate, as requested)

A few candid takes — the proposal is solid for the course, but there are real risks worth naming.

- **The framing is good, but the "novelty" is thin if the writeup is just "MBPP + oracle-imitation vs. REINFORCE on two models."** The course rubric explicitly accepts "applying a method to an underexplored application domain where the adaptation is non-trivial." Verifier-based reward (unit tests) is your differentiation from RouteLLM/FrugalGPT/LLM-Bandit. Lean into it in the final report: make a clear argument that *because* the reward is grounded in execution rather than a learned judge or preference signal, the bandit's behavior is qualitatively different (e.g., it can be calibrated, you can compute exact regret against the oracle, you can analyze failure modes per error class — syntax vs. runtime vs. semantic). Without this framing the project reads like a re-application of routing to a new dataset, which is the "weak" version per the guidelines.

- **Contextual bandits on MBPP may have very weak learning signal.** With ~400 tasks, one routing decision each, and a binary action, REINFORCE has very little to chew on relative to a logistic-regression oracle-imitator. Don't be surprised if **REINFORCE ≤ supervised oracle-imitation** on held-out tasks. That's actually a publishable finding: in low-data verifier-rewarded routing, off-policy / supervised methods dominate. Frame the comparison honestly rather than trying to make REINFORCE "win."

- **Cost normalization is the silent killer.** If you measure cost in raw dollars or raw tokens, the λ sweep range becomes opaque and reviewer-unfriendly. Normalize cost so that `cost_cheap ∈ [0,1]` with `cost_expensive = 1`. Then λ has a clean interpretation: "how many expensive-call-cost units I'd pay for one unit of pass-rate." Report λ values in this normalized space throughout.

- **MBPP-sanitized may not differentiate models enough.** Strong API models often hit >80–90% pass@1 on sanitized MBPP, which compresses the gap and weakens the routing signal. If you see this in your milestone data, **switch to HumanEval+ or MBPP-EvalPlus** (the augmented test suites). They expose more semantic bugs. This is the single highest-leverage decision you'll make this quarter.

- **Your compute changes the ambition ceiling, but not the milestone.** With a 4090 + DGX Spark + $500 Modal, the constraint is no longer "can I afford the inference" — it's "what's the most interesting routing problem I can frame given infinite tries." For the milestone, this just means: run all 427 MBPP-sanitized tasks instead of 100, use a real local cheap model instead of an API stand-in, and treat the supervised router as in-scope tonight. For the final report, it means you can credibly do a **multi-model action space** (e.g., 1.5B / 7B / 32B) — which is qualitatively a richer problem than binary routing and is exactly the kind of "non-trivial adaptation" the rubric rewards. **Don't waste it by also doing only binary routing.**

- **Resist the temptation to fine-tune the cheap model with RL.** DGX Spark + 4090 makes RL-fine-tuning a 7B coder model with verifier reward (à la a small RLVR/RLEF setup) technically feasible. **Do not do this for this project.** It's a different paper, it explodes scope, and the value-add over routing is small for the grading rubric. Note it as future work in the final report and move on.

- **Sandboxed execution will eat more time than you expect.** Subprocess + timeout + import allow-list + stdout suppression + matplotlib `Agg` backend + handling tasks that try to read files. Budget for it. (Compute doesn't help here — this is engineering time.)

---

## 6. Concrete suggestions (separate, as requested)

Ordered by leverage on final grade.

1. **Cheap-first routing as the headline extension.** Your proposal already mentions this as "possible." Promote it to the main experiment in the final report: compare *prompt-only routing* (route from task features alone) vs. *cheap-first routing* (run cheap, observe whether visible tests pass, then decide to escalate). The latter is conceptually richer and matches how real coding agents actually work (the cheap call is "free information"). It also gives you a much more interesting cost-quality frontier.

2. **Add a verifier-aware feature: `cheap_visible_test_pass_rate`.** MBPP tasks include 3 visible tests in the prompt area; you can run the cheap output against the visible tests *before* the held-out tests. That single feature will likely be the strongest predictor of escalation. Mention this in the milestone "next steps" so it's already on the record.

3. **Use HumanEval (or HumanEval+) strictly as a held-out distribution.** Train router on MBPP, evaluate on HumanEval. This frames the project as a *generalization* study, not just an in-distribution routing study, and is much harder for a reviewer to dismiss as "tuning to MBPP."

4. **Report regret-to-oracle, not just pass rate.** `regret(π) = reward_oracle - reward_π`. It's the right metric for the bandit framing and gives a single scalar to compare policies at each λ. This is the single most "course-appropriate" metric you can report.

5. **Use a paired bootstrap CI on every number.** With ~100–400 tasks, bare point estimates are noisy. A simple paired bootstrap over tasks (resample task indices, recompute per-policy reward) gives 95% CIs that take ~10 lines of NumPy and make the report look serious.

6. **Decouple the action space from the cost model.** Even if you only have two models, structure the code as `policy(s) -> distribution over actions`, `actions -> (cost(a), generation(a))`. This makes 3-way (`{cheap, expensive, cheap-then-maybe-expensive}`) trivial to add and is the most likely "stretch" extension to actually pay off.

7. **Cache everything aggressively.** Hash `(model_id, task_id, temperature, seed, prompt)` → cache completion + test result on disk. JSON-lines is enough. Matters even more with local models: a 4090 OOM or driver hiccup mid-run is annoying; resuming from a cache is one line of code.

11. **Use Modal as your reproducibility receipt, not your daily driver.** Develop iteratively on the 4090 because the feedback loop is faster. But for the *final* numbers in the report, run the same script on Modal with a pinned image (`modal.Image.debian_slim().pip_install(...)`) so the experiments are bit-exactly reproducible and your mentor / a TA could in principle rerun them. The $500 credit makes this nearly free.

12. **DGX Spark is the right place for the "expensive" local model in the final report.** It has the unified memory (~128 GB) to host 32B–70B coder models in 4-/8-bit while the 4090 serves the cheap model in parallel. This gives you a fully *local* cost-asymmetric pair (no API dependence in the final numbers), which is a nice reproducibility story for the writeup. Use the API expensive model only for the milestone and as a sanity check later.

13. **Multi-model action space is the highest-leverage scope expansion your hardware unlocks.** A 3-way action `{Qwen2.5-Coder-1.5B, 7B, 32B}` (all local, all reproducible) lets you study *how* the router uses cost asymmetry — does it use the mid-tier as a hedge? Does it ever pick 1.5B over 7B? This is much more interesting than binary cheap/expensive and is the obvious thing to do in week 1 post-milestone.

8. **Pre-register your λ values and metrics in the milestone.** Writing "we will report pass rate, expensive-call rate, and regret at λ ∈ {0, 0.1, 0.5, 1.0, 2.0}" in the milestone protects you from accusations of metric-fishing in the final report and is the kind of small thing project mentors notice positively.

9. **AI Tools Disclosure: be specific, not generic.** The guidelines say it doesn't affect the grade, but a precise disclosure ("used Claude/ChatGPT for sandboxing boilerplate, MBPP loader scaffolding, and LaTeX; implemented REINFORCE + reward computation + analysis myself") reads more credibly than a vague one.

10. **Push to GitHub now, even if private.** Tagging a `milestone` commit timestamped before the deadline gives you a clean artifact to point to in the final report and the poster.

---

## 7. Risks / things that can derail this

- API rate limits or outages mid-run → cache + retry with exponential backoff; fall back to local-32B on DGX Spark if needed.
- vLLM / CUDA / driver issues on 4090 → fall back to Modal with a prebuilt vLLM image; budget <$10 for the milestone.
- MBPP test execution edge cases (tasks that import `sys`, use `input()`, leak state) → enforce subprocess + timeout + `-I` (isolated) flag for Python.
- Token / API cost overruns → cap total spend (`<$15` for the milestone is plenty); print running cost after every call.
- One-page overflow on the LaTeX template → write the figure caption tight; avoid `\lipsum`; trim references; the template's default headers already eat space.
- Scope creep from "I have a 4090, let me also fine-tune the cheap model" → say no. Routing is the project.

---

## 8. Concrete file structure to create today

```
milestone/
├── routing/
│   ├── __init__.py
│   ├── mbpp.py             # loader
│   ├── executor.py         # safe test runner
│   ├── models.py           # cheap/expensive wrappers
│   ├── policies.py         # baselines + oracle
│   ├── metrics.py          # pass rate, cost, reward, regret
│   └── plotting.py
├── scripts/
│   ├── 01_collect.py       # writes data/mbpp_routing_v0.csv
│   ├── 02_baselines.py     # writes results/baselines.csv + figure
│   └── 03_make_figure.py
├── data/
│   └── mbpp_routing_v0.csv
├── results/
│   ├── baselines.csv
│   └── pareto.pdf
├── report/
│   └── milestone.tex       # copy of provided template, filled in
└── README.md
```

Keep it boring. Boring code finishes on time.

---

## 9. Definition of "done" for tomorrow

You can submit the milestone when **all** of these are true:

- [ ] `data/mbpp_routing_v0.csv` exists with **all ~427 MBPP-sanitized rows** (raised from 100 given local compute) and no obvious holes.
- [ ] `data/generations_v0.jsonl` archived (raw generations, for re-scoring later).
- [ ] `results/baselines.csv` shows ≥5 policies × ≥3 λ values.
- [ ] `results/pareto.pdf` is included as a figure in the report.
- [ ] **Stretch but recommended:** supervised oracle-imitation logistic-regression router trained and overlaid on the Pareto plot.
- [ ] The one-page PDF answers all three required questions explicitly.
- [ ] AI Tools Disclosure is present.
- [ ] Name and project title are on the report.
- [ ] PDF is submitted to Gradescope under "Milestone Report" before 9 PM PT 5/22/26.

Everything beyond this is a bonus.
