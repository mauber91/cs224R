# EvalPlus and Modal Reproduction Runbook

## Purpose

Use EvalPlus for rigorous MBPP+ and HumanEval+ evaluation, and use Modal as the
pinned cloud reproduction target for open-model inference. Local DGX iteration
remains faster for development.

Primary sources:

- [EvalPlus repository](https://github.com/evalplus/evalplus)
- [Modal introduction](https://modal.com/docs/guide)
- [Modal GPU guide](https://modal.com/docs/guide/gpu)

## Local setup

Install the Modal SDK and authenticate:

```bash
uv pip install "modal==1.4.3"
uv run modal setup
```

Run the pinned L40S smoke test:

```bash
uv run modal run cloud/modal_gpu_smoke.py
```

Run the first verifier-aware compact-router seed:

```bash
uv run modal run cloud/modal_train_modernbert.py
```

The job uploads only `routing/`, `scripts/`, and exported router JSONL, then
persists model artifacts to the `cs224r-routing-artifacts` Modal volume.

Modal documents `L40S` as a good inference starting point because it offers
48 GB GPU memory with a favorable cost/performance tradeoff. Escalate to H100
only when model size or measured throughput requires it.

## EvalPlus stable setup

The current stable PyPI package is `evalplus==0.3.1`:

```bash
uv pip install "evalplus[vllm]==0.3.1"
```

EvalPlus supports `humaneval` and `mbpp`, evaluates both base and augmented
tests, and can target an OpenAI-compatible vLLM server:

```bash
evalplus.evaluate \
  --model "Qwen/Qwen2.5-Coder-7B-Instruct" \
  --dataset mbpp \
  --base-url http://100.82.97.34:8000/v1 \
  --backend openai \
  --greedy
```

Use the equivalent `--dataset humaneval` command for HumanEval+.

## Integration plan

1. Run EvalPlus against the existing DGX 7B vLLM server as a smoke test.
2. Add an EvalPlus-compatible OpenRouter adapter or generate JSONL samples
   through the existing clients.
3. Record base-test and plus-test scores separately.
4. Add the chosen smallest generation tier to a pinned Modal L40S inference
   job. Keep this separate from the Qwen3.5 router fine-tuning jobs.
5. Persist generated samples and scored outputs to a Modal volume.
6. Copy final artifacts back into `data/` and `results/`.

## Reproducibility rules

- Pin Python package versions and model revisions.
- Save prompt hashes, generation settings, token counts, latency, and
  `finish_reason`.
- Keep generated samples immutable; rescore without regenerating whenever
  evaluation logic changes.
- Use Modal for final reproducibility runs, not every local iteration.
