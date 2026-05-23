# DGX Spark — dual local vLLM (7B + 9B)

Two OpenAI-compatible servers on Tailscale (`100.82.97.34` or `gx10`). Collection uses `CHEAP_*_7B` / `CHEAP_*_9B` in `.env` (ports 8000 / 8001).

**Hardware:** GB10, ~121 GB unified memory. Both models run simultaneously on one GPU.

## Final deployed config (2026-05-22)

| | **Coder 7B** `:8000` | **Qwen3.5 9B** `:8001` |
|--|----------------------|-------------------------|
| **Speed** | ~12.3 tok/s | ~12.7 tok/s |
| **Context** | 4096 | 4096 |
| **`gpu-memory-utilization`** | 0.15 | 0.25 |
| **Other** | `--enforce-eager` | prefix cache, thinking off |
| **Combined VRAM** | ~58 GB / 121 GB | (shared) |

## Qwen2.5-Coder-7B (`:8000`)

```bash
python -m vllm.entrypoints.openai.api_server \
  --model Qwen/Qwen2.5-Coder-7B-Instruct \
  --port 8000 \
  --host 0.0.0.0 \
  --dtype auto \
  --trust-remote-code \
  --gpu-memory-utilization 0.15 \
  --max-model-len 4096 \
  --max-num-seqs 4 \
  --enforce-eager
```

- **`--enforce-eager`**: lower VRAM footprint; 9B gets the larger memory slice (0.25).
- **4K context**: sufficient for MBPP; matches 9B for consistent KV behavior.

## Qwen3.5-9B (`:8001`)

```bash
python -m vllm.entrypoints.openai.api_server \
  --model Qwen/Qwen3.5-9B \
  --port 8001 \
  --host 0.0.0.0 \
  --dtype auto \
  --trust-remote-code \
  --gpu-memory-utilization 0.25 \
  --max-model-len 4096 \
  --max-num-seqs 4 \
  --enable-prefix-caching \
  --default-chat-template-kwargs '{"enable_thinking": false}'
```

- **`enable_thinking: false`**: code-only generation; client also sends this via `extra_body`.
- **`--enable-prefix-caching`**: reuse system/instruction prefix across MBPP tasks.
- **No `--enforce-eager`**: CUDA graphs for better 9B throughput.

## Client-side collection settings

| Arm | Env | Client `max_tokens` | Notes |
|-----|-----|---------------------|--------|
| 7B | `CHEAP_MODEL_7B` | 1024 | ~50 tok/request typical; respects stop sequences |
| 9B | `CHEAP_MODEL_9B` | **256** + `enable_thinking: false` | Safety cap if model doesn’t stop; raise to 384 if truncations appear |

Parallel locals: `01_collect.py --local both` (two threads, one per port).

```bash
./scripts/collect_all_models.sh --resume
```

## Health checks

```bash
curl -s http://100.82.97.34:8000/v1/models | head
curl -s http://100.82.97.34:8001/v1/models | head
curl -s http://100.82.97.34:8000/metrics | rg 'num_requests_waiting|e2e_request_latency|generation_tokens_total|prefix_cache'
curl -s http://100.82.97.34:8001/metrics | rg 'num_requests_waiting|e2e_request_latency|generation_tokens_total|prefix_cache'
```

## Tuning history

- **Problem:** 9B hit client `max_tokens` every request (1024 → 512) at ~6 tok/s effective → 84–168 s/task. Root cause: thinking on + weak stops, not dual-serve failure.
- **Fix:** Server `enable_thinking: false`, prefix caching, 4K context, client `MID_MAX_TOKENS=256`.
- **Result:** Both arms ~12.5 tok/s, stable dual-serve at ~58 GB combined.
