# Modal Run Log

Chronological record of every Modal job launched for the CS224R cost-aware routing
project. Costs are **actual workspace billing** from `modal billing report`
(2026-05-25 through 2026-06-20). Durations are **estimated** from billed Modal
compute unless a wall-clock time was logged in [`research_log.md`](research_log.md).

## Totals

| Category | Apps | Modal cost | Notes |
|----------|-----:|-----------:|-------|
| GPU smoke tests | 2 | $0.00 | `modal_gpu_smoke.py` |
| ModernBERT router training | 11 | $2.30 | L40S fine-tunes + sweeps |
| Qwen3.5 LoRA router training | 14 | $2.57 | SFT, REINFORCE, eval, ensemble |
| EvalPlus generalization | 7 | $2.44 | GPU 7B/14B + CPU/OpenRouter Sonnet |
| **Modal subtotal** | **32** | **$6.93** | |
| OpenRouter (Sonnet 4.6 strong arm) | — | $0.75 | Billed by OpenRouter, not Modal |
| **Grand total (Modal + Sonnet API)** | | **$7.68** | |

By Modal app:

| App | Modal cost |
|-----|----------:|
| `cs224r-modernbert-router` | $2.30 |
| `cs224r-qwen-router` | $2.57 |
| `cs224r-evalplus-generalization` | $2.44 |
| `cs224r-routing-gpu-smoke` | $0.00 |

## How costs and durations are reported

- **Modal GPU jobs** use pinned **NVIDIA L40S** (`$1.95/hr` list rate, per-second
  billing). Where no wall time was logged, duration ≈ `cost ÷ $1.95`.
- **Modal CPU jobs** (EvalPlus Sonnet collection) bill CPU/memory only; GPU-equivalent
  minutes are not meaningful — wall time is inferred from cost only.
- **OpenRouter API spend** on Sonnet 4.6 is separate from Modal and comes from
  token counts in [research log entry 029](research_log.md#029-evalplus-with-sonnet-46-as-the-strong-arm).
- **Interrupted local launches** (foreground `modal run` without `--detach`) may
  incur no billable app or only partial image-build cost.
- Dashboard links: `https://modal.com/apps/mberla/main/<app-id>`

Artifacts persist on Modal volume `cs224r-routing-artifacts`.

---

## 2026-05-31 — Infrastructure and ModernBERT feasibility

### GPU smoke test

| Field | Value |
|-------|-------|
| **Command** | `modal run cloud/modal_gpu_smoke.py` |
| **App IDs** | `ap-hd7k5KdzUdihNoJIbkD9N3`, `ap-B1QFFCJRLCrBXFqkye2IUz` |
| **Duration** | ~2–5 s each (image + CUDA check) |
| **Modal cost** | **$0.00** |
| **Reason** | Verify Modal auth, L40S availability, and PyTorch CUDA before paid training |
| **Result** | GPU smoke passed; L40S container boots and reports device name |

### ModernBERT — first verifier-aware seed (research log [013](research_log.md#013-a-149m-verifier-aware-semantic-router-is-viable))

| Field | Value |
|-------|-------|
| **Command** | `modal run cloud/modal_train_modernbert.py` |
| **App ID** | `ap-o5wGZbzDaO5RQne79R4cDU` (primary); several shorter retries same day |
| **Duration** | ~4 min billed (~1 seed × 8 epochs) |
| **Modal cost** | **$0.13** (primary run) + **$0.13** across failed/retried launches |
| **Reason** | Test whether a 149M encoder router can learn verifier-aware escalation |
| **Config** | `answerdotai/ModernBERT-base`, `verifier-binary`, λ=0.5, seed 0 |
| **Result** | Promising single-seed feasibility: hidden-test score **0.8735**, escalation **2.7%**, regret **0.0367**. Motivated full multi-seed sweep |

### ModernBERT — early retries / image builds

| App ID | Modal cost | Duration (est.) | Notes |
|--------|----------:|----------------:|-------|
| `ap-0I5zPfBAxSwSvCt3XGLIRL` | $0.04 | ~1.3 min | Short retry or partial run |
| `ap-JkjVWv1MdUEWaXOL2awJqj` | $0.04 | ~1.3 min | Short retry or partial run |
| `ap-v33bjYwfcyf9K506qJFi5A` | $0.04 | ~1.2 min | Short retry or partial run |
| `ap-2hYZyEpntY7fDqzGFTA6Ph` | $0.00 | ~0.1 min | Failed/canceled quickly |
| `ap-tRXBN1WYien3xdMUtY0T4L` | $0.00 | ~0.1 min | Failed/canceled quickly |
| `ap-v1wKbIehcHdvDLRdUMH1lS` | $0.00 | ~0.1 min | Failed/canceled quickly |

---

## 2026-06-01 — Qwen3.5 LoRA router sweeps

### First Qwen smoke — validate training path ([017](research_log.md#017-first-detached-qwen35-08b-lora-router-smoke-run))

| Field | Value |
|-------|-------|
| **Command** | `modal run --detach cloud/modal_train_qwen_router.py` |
| **App ID** | `ap-BZsYyjqyvb5cS1F9si3uMm` |
| **Duration** | **63 s** training (logged) · ~1.8 min billed (incl. cold start) |
| **Modal cost** | **$0.06** |
| **Reason** | First paid Qwen3.5-0.8B LoRA run after tokenizer/padding preflight |
| **Config** | `Qwen/Qwen3.5-0.8B`, verifier-binary, λ=0.5, seed 0, 3 epochs, LoRA r=16 |
| **Result** | Training path works (val loss 0.34→0.10). Policy degenerates to always-local after calibration (0% API). Logits healthy — not REINFORCE-style collapse |

### Lambda smoke sweep — find operating-point transition ([018](research_log.md#018-detached-qwen35-08b-lambda-smoke-sweep))

| Field | Value |
|-------|-------|
| **Command** | `modal run --detach cloud/modal_train_qwen_router.py --run-smoke-sweep` |
| **App ID** | `ap-Or6qcbbYEkvZ7qByxVozty` |
| **Duration** | ~6.3 min billed (4 λ × seed 0) |
| **Modal cost** | **$0.21** |
| **Reason** | Map λ={0.05, 0.10, 0.20, 0.50} before five-seed expansion |
| **Result** | Sharp transition between λ=0.10 (~82% API) and λ=0.20 (~3.5% API). Best reward at λ=0.05 (**0.9309**) |

### Multi-seed expansion ([019](research_log.md#019-detached-qwen35-08b-multi-seed-expansion))

| Field | Value |
|-------|-------|
| **Command** | `modal run --detach cloud/modal_train_qwen_router.py --run-multiseed-sweep` |
| **App ID** | `ap-hrMD1t65NjyuORdUH4ZsxL` |
| **Duration** | ~10.6 min billed (12 additional trainings: seeds 1–4 × λ 0.05/0.10/0.20) |
| **Modal cost** | **$0.34** |
| **Reason** | Measure seed variance at promising λ values |
| **Result** | λ=0.10 most stable (reward **0.8947 ± 0.009**). λ=0.05 high mean but seed 4 diverges (18% vs ~80% API) |

### Frontier refinement — transition region ([020](research_log.md#020-detached-qwen35-08b-frontier-refinement))

| Field | Value |
|-------|-------|
| **Command** | `modal run --detach cloud/modal_train_qwen_router.py --run-frontier-sweep` |
| **App ID** | `ap-QvtCG33Y1CcSq6QD1wtBVE` |
| **Duration** | ~4.6 min billed (3 λ × seed 0) |
| **Modal cost** | **$0.15** |
| **Reason** | Refine λ={0.125, 0.15, 0.175} between stable and always-local regimes |
| **Result** | λ=0.125 retains intermediate policy (33.9% API, reward **0.8582**). Frontier non-monotonic on one seed |

### ModernBERT full verifier sweep ([026](research_log.md#026-detached-modernbert-verifier-sweep)) — first attempt

| Field | Value |
|-------|-------|
| **Command** | `modal run --detach cloud/modal_train_modernbert.py --sweep-all` |
| **App ID** | `ap-6WrC2i8buALsqHD9WsfepJ` |
| **Duration** | **~41 min** billed (55 trainings: 11 λ × 5 seeds) |
| **Modal cost** | **$1.32** |
| **Reason** | Full encoder baseline frontier for final report comparison |
| **Result** | Completed 55-record sweep. Best reward λ=0.05 (**0.9434 ± 0.012**). Strong cheap baseline but weaker than corrected Qwen frontier |

---

## 2026-06-02 — Padding fix, REINFORCE, ModernBERT resume

### Lambda 0.125 multi-seed expansion ([022](research_log.md#022-detached-qwen35-08b-lambda-0125-expansion))

| Field | Value |
|-------|-------|
| **Command** | `modal run --detach cloud/modal_train_qwen_router.py --run-lambda-0p125-multiseed-sweep` |
| **App ID** | `ap-1vd3pLvAXjkSrcO0saOG8c` |
| **Duration** | ~4.2 min billed (4 seeds) |
| **Modal cost** | **$0.14** |
| **Reason** | Five-seed coverage at primary frontier λ=0.125 |
| **Result** | High seed variance (API 7.8%–80.2%). Later superseded after padding bug fix ([023](research_log.md#023-qwen-right-padding-scoring-bug-and-reinforce-preflight)) |

### REINFORCE smoke — failed then succeeded ([023](research_log.md#023-qwen-right-padding-scoring-bug-and-reinforce-preflight))

| Field | Value |
|-------|-------|
| **Command** | `modal run --detach cloud/modal_train_qwen_router.py --run-reinforce-smoke` |
| **App IDs** | `ap-oFULWbvslUSxNMiZF2tOPw` (failed), `ap-tsEf26RyWreyGASYw2zFwx` (success) |
| **Duration** | ~0.5 min (failed) · ~1.4 min (success) |
| **Modal cost** | **$0.06** combined |
| **Reason** | Warm-start REINFORCE from supervised λ=0.125 adapter after fixing right-padding logits bug |
| **Result** | First attempt crashed on `bfloat16`→NumPy cast. Relaunch: reward **0.9324** vs warm-start **0.9296**; score preserved at **0.9650**, cost reduced |

### Corrected SFT re-evaluation — all 23 adapters ([023](research_log.md#023-qwen-right-padding-scoring-bug-and-reinforce-preflight))

| Field | Value |
|-------|-------|
| **Command** | `modal run --detach cloud/modal_train_qwen_router.py --run-corrected-sft-reevaluation` |
| **App ID** | `ap-u1ywrTaeV4ayAg7tIKCJpC` |
| **Duration** | ~7.8 min billed (23 adapter eval passes, no retraining) |
| **Modal cost** | **$0.25** |
| **Reason** | Re-score all persisted Qwen SFT checkpoints with fixed `last_non_padding_logits` |
| **Result** | Stabilized frontier: λ=0.125 API usage **20.6% ± 3.7%** (was 27.9% ± 31.3%). Invalidated apparent transition-region instability |

### REINFORCE multi-seed expansion ([024](research_log.md#024-detached-qwen-reinforce-multi-seed-expansion))

| Field | Value |
|-------|-------|
| **Command** | `modal run --detach cloud/modal_train_qwen_router.py --run-reinforce-multiseed-sweep` |
| **App ID** | `ap-rWhvMma44Yx50RxBxGMeC7` |
| **Duration** | ~3.7 min billed (4 seeds × 5 REINFORCE epochs) |
| **Modal cost** | **$0.12** |
| **Reason** | Test whether seed-0 REINFORCE gain holds across seeds |
| **Result** | **Negative ablation**: mean reward −0.0019, only 2/5 seeds improve. Supervised Qwen remains primary |

### REINFORCE variance-control ablations ([025](research_log.md#025-detached-qwen-reinforce-variance-control-ablations))

| Field | Value |
|-------|-------|
| **Command** | `modal run --detach cloud/modal_train_qwen_router.py --run-reinforce-ablation-sweep` then `--spawn-reinforce-ablation-sweep` |
| **App IDs** | `ap-7aByoUIhkdmg7f0n27NBfS` (canceled, 3/20), `ap-zSMjL5zuotOyOD01TOZ54T` (complete) |
| **Duration** | ~3.8 min (partial) + ~13.4 min (full matrix) |
| **Modal cost** | **$0.56** combined |
| **Reason** | Test LR/epoch/entropy ablations after noisy default REINFORCE |
| **Result** | Best variant `ep5_lr5e-6_entropy0`: mean reward **+0.0012**, 4/5 seeds improve. Small gain; supervised SFT still safer headline |

### ModernBERT sweep — canceled then resumed ([026](research_log.md#026-detached-modernbert-verifier-sweep))

| Field | Value |
|-------|-------|
| **Command** | `modal run --detach cloud/modal_train_modernbert.py --spawn-sweep-all` |
| **App IDs** | `ap-oyZ2UPzkBR18sLqCRPNopv` (canceled), `ap-JdofnnKLuAq2sjh1J3ALYP` (resumed) |
| **Duration** | ~3.2 min (partial) + ~18.9 min (resume with skip) |
| **Modal cost** | **$0.72** combined |
| **Reason** | Resume after local stream disconnect; reuse completed metrics via resume-skip |
| **Result** | Final `results/modernbert_router.csv` with 55 records. Overlaps partially with `ap-6WrC2i8buALsqHD9WsfepJ` from 2026-06-01 |

---

## 2026-06-03 — EvalPlus generalization and cross-benchmark eval

### EvalPlus smoke iterations ([028](research_log.md#028-detached-evalplus--humaneval-generalization))

| App ID | Modal cost | Duration (est.) | Reason / result |
|--------|----------:|----------------:|-----------------|
| `ap-S5CSsoD13F7jndS6UpAkKe` | $0.05 | ~1.4 min | Missing `python-dotenv` dependency |
| `ap-ImLL1C29gAsevYwPJBSdac` | $0.20 | ~6.3 min | HumanEval body-indent extraction bug |
| `ap-4Ro0OqmtcatniZZFVBOTkd` | $0.20 | ~6.1 min | Further smoke debugging |
| `ap-EVmNsjukIuckkvVoAlzlXh` | $0.21 | ~6.5 min | `smoke_limit2_v3` — 2 HE+ + 2 MBPP+ tasks end-to-end |
| `ap-nbF3QyPxvo6ksy6UbxhlTH` | $0.00 | ~0.1 min | Trivial/canceled |

### EvalPlus full GPU run — Qwen 7B vs 14B ([028](research_log.md#028-detached-evalplus--humaneval-generalization))

| Field | Value |
|-------|-------|
| **Command** | `modal run --detach cloud/modal_evalplus_generalization.py --spawn` |
| **App ID** | `ap-VxPJTShbpaZX3jbWk5HAXq` |
| **Duration** | **~48 min** billed (L40S: greedy codegen + EvalPlus scoring, 164 tasks × 2 models) |
| **Modal cost** | **$1.57** |
| **Reason** | Held-out HumanEval+ / MBPP+ generalization with deterministic routing baselines |
| **Result** | Cheap-then-escalate beats both single arms on plus-test: HE+ **0.835** vs 0.793/0.781; MBPP+ **0.794** vs 0.725/0.759 |

### EvalPlus Sonnet 4.6 strong arm — CPU Modal + OpenRouter ([029](research_log.md#029-evalplus-with-sonnet-46-as-the-strong-arm))

| Field | Value |
|-------|-------|
| **Command** | `modal run --detach cloud/modal_evalplus_generalization.py --cpu --spawn --strong-backend openrouter ...` |
| **App ID** | `ap-8nMpPcoMFz0ubXNOGuID1H` |
| **Duration** | ~0.4 min Modal CPU billed (reuses cheap 7B records from prior run) |
| **Modal cost** | **$0.01** |
| **OpenRouter API cost** | **$0.75** (83k prompt + 33k completion tokens on Claude Sonnet 4.6) |
| **Reason** | Replace weak 14B strong arm with realistic premium model for final-report story |
| **Result** | Cheap-then-escalate matches always-Sonnet on HE+ (**0.915**) at **19%** normalized API cost. MBPP+ **0.825** vs always-Sonnet **0.823** at **23%** cost |

### Learned Qwen router on EvalPlus / Sonnet ([030](research_log.md#030-learned-qwen-router-on-evalplus--sonnet-46))

| Field | Value |
|-------|-------|
| **Command** | `modal run --detach cloud/modal_train_qwen_router.py --spawn-evalplus-sonnet-eval` |
| **App ID** | `ap-s3kVqmGFgtkGdosatjenVF` |
| **Duration** | ~3.0 min billed (5-seed λ=0.125 inference on EvalPlus examples) |
| **Modal cost** | **$0.10** |
| **Reason** | Test zero-shot transfer of MBPP-trained Qwen router to EvalPlus/Sonnet setting |
| **Result** | Partial transfer: seed 0 near cheap-then-escalate; seed 3 under-escalates. Does not beat deterministic verifier rule |

---

## 2026-06-08 — Five-seed ensemble evaluation

### Qwen ensemble + recalibration ([031](research_log.md#031-five-seed-qwen-ensemble-vs-cheap-then-escalate))

| Field | Value |
|-------|-------|
| **Command** | `modal run --detach cloud/modal_train_qwen_router.py --spawn-qwen-ensemble-eval` |
| **App ID** | `ap-h2Ei3jCBg7Y3S2aRtV4Bu6` |
| **Duration** | ~12.3 min billed (ensemble inference + MBPP/EvalPlus recalibration) |
| **Modal cost** | **$0.40** |
| **Reason** | Test whether five-seed probability ensembling with validation recalibration beats cheap-then-escalate |
| **Result** | MBPP: ensemble +0.001 reward vs CTE but +5 pp escalation — CTE still wins in-domain. EvalPlus HE+: ensemble **0.919** pass at **0.139** cost vs CTE **0.915** at **0.192** after recalibration. MBPP+ ensemble does not beat CTE |

---

## Runs with no (or negligible) Modal billing

| Date | Command / script | Reason | Outcome |
|------|------------------|--------|---------|
| 2026-06-01 | `modal run cloud/modal_train_qwen_router.py` (foreground, ×2) | Pre-smoke launch attempts | Interrupted before paid GPU work ([016](research_log.md#016-reinforce-hardening-and-qwen35-lora-preflight)) |
| — | `cloud/modal_train_reinforce_router.py` | Prompt-only REINFORCE on Modal | Wrapper added; **student REINFORCE ran locally** (`scripts/10_reinforce_router_student.py`), not on Modal |

---

## Quick reference — all billed app IDs

| Date | App ID | Script | Modal $ | Est. duration |
|------|--------|--------|--------:|--------------:|
| 2026-05-31 | `ap-hd7k5KdzUdihNoJIbkD9N3` | gpu-smoke | 0.00 | ~2 s |
| 2026-05-31 | `ap-B1QFFCJRLCrBXFqkye2IUz` | gpu-smoke | 0.00 | ~5 s |
| 2026-05-31 | `ap-o5wGZbzDaO5RQne79R4cDU` | modernbert | 0.13 | ~4 min |
| 2026-05-31 | `ap-0I5zPfBAxSwSvCt3XGLIRL` | modernbert | 0.04 | ~1 min |
| 2026-05-31 | `ap-JkjVWv1MdUEWaXOL2awJqj` | modernbert | 0.04 | ~1 min |
| 2026-05-31 | `ap-v33bjYwfcyf9K506qJFi5A` | modernbert | 0.04 | ~1 min |
| 2026-05-31 | `ap-2hYZyEpntY7fDqzGFTA6Ph` | modernbert | 0.00 | <1 min |
| 2026-05-31 | `ap-tRXBN1WYien3xdMUtY0T4L` | modernbert | 0.00 | <1 min |
| 2026-05-31 | `ap-v1wKbIehcHdvDLRdUMH1lS` | modernbert | 0.00 | <1 min |
| 2026-06-01 | `ap-6WrC2i8buALsqHD9WsfepJ` | modernbert sweep | 1.32 | ~41 min |
| 2026-06-01 | `ap-BZsYyjqyvb5cS1F9si3uMm` | qwen smoke | 0.06 | ~1 min |
| 2026-06-01 | `ap-Or6qcbbYEkvZ7qByxVozty` | qwen λ smoke | 0.21 | ~6 min |
| 2026-06-01 | `ap-hrMD1t65NjyuORdUH4ZsxL` | qwen multiseed | 0.34 | ~11 min |
| 2026-06-01 | `ap-QvtCG33Y1CcSq6QD1wtBVE` | qwen frontier | 0.15 | ~5 min |
| 2026-06-02 | `ap-1vd3pLvAXjkSrcO0saOG8c` | qwen λ0.125 multiseed | 0.14 | ~4 min |
| 2026-06-02 | `ap-oFULWbvslUSxNMiZF2tOPw` | qwen REINFORCE smoke (fail) | 0.01 | <1 min |
| 2026-06-02 | `ap-tsEf26RyWreyGASYw2zFwx` | qwen REINFORCE smoke | 0.05 | ~1 min |
| 2026-06-02 | `ap-u1ywrTaeV4ayAg7tIKCJpC` | qwen SFT re-eval | 0.25 | ~8 min |
| 2026-06-02 | `ap-rWhvMma44Yx50RxBxGMeC7` | qwen REINFORCE multiseed | 0.12 | ~4 min |
| 2026-06-02 | `ap-7aByoUIhkdmg7f0n27NBfS` | qwen REINFORCE ablation (partial) | 0.12 | ~4 min |
| 2026-06-02 | `ap-zSMjL5zuotOyOD01TOZ54T` | qwen REINFORCE ablation (full) | 0.44 | ~13 min |
| 2026-06-02 | `ap-oyZ2UPzkBR18sLqCRPNopv` | modernbert sweep (canceled) | 0.10 | ~3 min |
| 2026-06-02 | `ap-JdofnnKLuAq2sjh1J3ALYP` | modernbert sweep (resume) | 0.61 | ~19 min |
| 2026-06-03 | `ap-S5CSsoD13F7jndS6UpAkKe` | evalplus smoke | 0.05 | ~1 min |
| 2026-06-03 | `ap-ImLL1C29gAsevYwPJBSdac` | evalplus smoke | 0.20 | ~6 min |
| 2026-06-03 | `ap-4Ro0OqmtcatniZZFVBOTkd` | evalplus smoke | 0.20 | ~6 min |
| 2026-06-03 | `ap-EVmNsjukIuckkvVoAlzlXh` | evalplus smoke | 0.21 | ~7 min |
| 2026-06-03 | `ap-nbF3QyPxvo6ksy6UbxhlTH` | evalplus smoke | 0.00 | <1 min |
| 2026-06-03 | `ap-VxPJTShbpaZX3jbWk5HAXq` | evalplus full 7B/14B | 1.57 | ~48 min |
| 2026-06-03 | `ap-8nMpPcoMFz0ubXNOGuID1H` | evalplus Sonnet CPU | 0.01 | <1 min Modal + **$0.75 API** |
| 2026-06-03 | `ap-s3kVqmGFgtkGdosatjenVF` | qwen EvalPlus eval | 0.10 | ~3 min |
| 2026-06-08 | `ap-h2Ei3jCBg7Y3S2aRtV4Bu6` | qwen ensemble eval | 0.40 | ~12 min |

---

## Regenerating this log

```bash
# Refresh billed costs (adjust date range as needed)
uv run modal billing report --start 2026-05-25 --end 2026-06-20 --json

# Reconcile against research narrative
# docs/research_log.md entries 013–031
```
