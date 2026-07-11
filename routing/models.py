"""OpenAI-compatible clients for DGX Spark vLLM and OpenRouter."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass

from openai import OpenAI

from routing.config import (
    CheapModelConfig,
    ExpensiveModelConfig,
    MidModelConfig,
    OPENROUTER_BASE_URL,
    cheap_base_url_candidates,
    load_config,
)


@dataclass(frozen=True)
class GenerationResult:
    model_id: str
    raw_text: str
    code: str
    prompt_tokens: int
    completion_tokens: int
    latency_s: float
    cost_raw: float
    finish_reason: str | None


_CODE_BLOCK_RE = re.compile(
    r"```(?:python)?\s*\n(.*?)```",
    re.DOTALL | re.IGNORECASE,
)
_ANY_BLOCK_RE = re.compile(r"```\w*\s*\n(.*?)```", re.DOTALL)
_OPEN_FENCE_RE = re.compile(r"^```(?:python)?\s*\n?", re.IGNORECASE | re.MULTILINE)

CODE_SYSTEM_PROMPT = (
    "You are an expert Python programmer. "
    "Return ONLY valid Python code for the requested function(s). "
    "No markdown outside a single code block, no docstrings, no comments, "
    "no example usage, no print statements, no tests, no explanation."
)

CHEAP_MAX_TOKENS = 1024
# 9B (Qwen3.5): thinking on by default + weak stop → hits cap; use 256 + enable_thinking=False.
MID_MAX_TOKENS = 256
MID_EXTRA_BODY = {"chat_template_kwargs": {"enable_thinking": False}}
EXPENSIVE_MAX_TOKENS = 2048

# Stop after the model closes its code block (reduces trailing prose).
CODE_STOP_SEQUENCES = ["\n```", "\n\n\n"]


def extract_code(raw_text: str) -> str:
    """
    Extract Python from model output.

    1. Closed ```python ... ``` or ``` ... ```
    2. Unclosed fence: strip opening fence line, take rest of text
    3. Otherwise return stripped raw text
    """
    text = raw_text.strip()
    m = _CODE_BLOCK_RE.search(text)
    if m:
        return m.group(1).strip()
    m = _ANY_BLOCK_RE.search(text)
    if m:
        return m.group(1).strip()
    if "```" in text:
        # Unclosed fence (common when generation truncates)
        text = _OPEN_FENCE_RE.sub("", text, count=1)
        if "```" in text:
            text = text.split("```", 1)[0]
        return text.strip()
    return text


class OpenAICompatibleModelClient:
    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        cost_per_1k_input: float = 0.0,
        cost_per_1k_output: float = 0.0,
    ) -> None:
        self.model = model
        self.cost_per_1k_input = cost_per_1k_input
        self.cost_per_1k_output = cost_per_1k_output
        key = api_key if api_key and api_key != "EMPTY" else "sk-no-key-required"
        # Avoid hung threads when a vLLM port is down (parallel local collection).
        self._client = OpenAI(
            base_url=base_url.rstrip("/"),
            api_key=key,
            timeout=300.0,
        )

    def check_connectivity(self) -> list[str]:
        """List model IDs from /v1/models; raises on connection failure."""
        models = self._client.models.list()
        return [m.id for m in models.data]

    def generate(
        self,
        prompt: str,
        *,
        temperature: float = 0.0,
        top_p: float = 1.0,
        max_tokens: int = CHEAP_MAX_TOKENS,
        seed: int | None = None,
        system: str | None = None,
        stop: list[str] | None = CODE_STOP_SEQUENCES,
        extra_body: dict | None = None,
    ) -> GenerationResult:
        sys_msg = system or CODE_SYSTEM_PROMPT
        t0 = time.perf_counter()
        kwargs: dict = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": prompt},
            ],
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
        }
        if seed is not None:
            kwargs["seed"] = seed
        if stop:
            kwargs["stop"] = stop
        if extra_body:
            kwargs["extra_body"] = extra_body
        resp = self._client.chat.completions.create(**kwargs)
        latency = time.perf_counter() - t0
        choice = resp.choices[0]
        raw = choice.message.content or ""
        usage = resp.usage
        pt = usage.prompt_tokens if usage else 0
        ct = usage.completion_tokens if usage else 0
        cost = (pt / 1000.0) * self.cost_per_1k_input + (ct / 1000.0) * self.cost_per_1k_output
        return GenerationResult(
            model_id=self.model,
            raw_text=raw,
            code=extract_code(raw),
            prompt_tokens=pt,
            completion_tokens=ct,
            latency_s=latency,
            cost_raw=cost,
            finish_reason=choice.finish_reason,
        )


def cheap_client_from_config(cfg: CheapModelConfig | None = None) -> OpenAICompatibleModelClient:
    if cfg is None:
        cfg = load_config(require_openrouter=False).cheap
    return OpenAICompatibleModelClient(
        base_url=cfg.base_url,
        api_key=cfg.api_key,
        model=cfg.model,
        cost_per_1k_input=0.0,
        cost_per_1k_output=0.0,
    )


def _patch_generate_defaults(
    client: OpenAICompatibleModelClient,
    *,
    max_tokens: int,
    extra_body: dict | None = None,
) -> None:
    """Bind default max_tokens (and optional extra_body) on client instances."""
    orig = client.generate

    def generate(*args, **kwargs):
        kwargs.setdefault("max_tokens", max_tokens)
        if extra_body:
            eb = kwargs.setdefault("extra_body", {})
            for key, val in extra_body.items():
                if key == "chat_template_kwargs" and isinstance(val, dict):
                    ctk = eb.setdefault("chat_template_kwargs", {})
                    ctk.update(val)
                else:
                    eb[key] = val
        return orig(*args, **kwargs)

    client.generate = generate  # type: ignore[method-assign]


def expensive_client_from_config(
    cfg: ExpensiveModelConfig | None = None,
    *,
    max_tokens: int = EXPENSIVE_MAX_TOKENS,
) -> OpenAICompatibleModelClient:
    if cfg is None:
        cfg = load_config(require_openrouter=True).expensive
    client = OpenAICompatibleModelClient(
        base_url=cfg.base_url or OPENROUTER_BASE_URL,
        api_key=cfg.api_key,
        model=cfg.model,
        cost_per_1k_input=0.0,
        cost_per_1k_output=0.0,
    )
    _patch_generate_defaults(client, max_tokens=max_tokens)
    return client


def mid_client_from_config(cfg: MidModelConfig | None = None) -> OpenAICompatibleModelClient:
    if cfg is None:
        cfg = load_config(require_openrouter=False).mid
    client = OpenAICompatibleModelClient(
        base_url=cfg.base_url,
        api_key=cfg.api_key,
        model=cfg.model,
    )
    _patch_generate_defaults(
        client, max_tokens=MID_MAX_TOKENS, extra_body=MID_EXTRA_BODY
    )
    return client


def client_with_url_fallback(
    *,
    urls: list[str],
    api_key: str,
    model: str,
    label: str,
) -> OpenAICompatibleModelClient:
    last_err: Exception | None = None
    for url in urls:
        client = OpenAICompatibleModelClient(
            base_url=url.rstrip("/"),
            api_key=api_key,
            model=model,
        )
        try:
            client.check_connectivity()
            return client
        except Exception as e:
            last_err = e
    raise RuntimeError(
        f"Cannot reach {label} at {urls}. Last error: {last_err}"
    ) from last_err


def cheap_client_with_fallback() -> OpenAICompatibleModelClient:
    """Try CHEAP_BASE_URL, gx10:8000, then 100.82.97.34:8000."""
    cfg = load_config(require_openrouter=False)
    return client_with_url_fallback(
        urls=cheap_base_url_candidates(),
        api_key=cfg.cheap.api_key,
        model=cfg.cheap.model,
        label="cheap model (Qwen2.5-Coder-7B @ :8000)",
    )


def mid_client_with_fallback() -> OpenAICompatibleModelClient:
    """Try CHEAP_BASE_URL_9B / MID_BASE_URL, gx10:8001, then Tailscale IP."""
    from routing.config import mid_base_url_candidates

    cfg = load_config(require_openrouter=False)
    client = client_with_url_fallback(
        urls=mid_base_url_candidates(),
        api_key=cfg.mid.api_key,
        model=cfg.mid.model,
        label="mid model (Qwen3.5-9B @ :8001)",
    )
    _patch_generate_defaults(
        client, max_tokens=MID_MAX_TOKENS, extra_body=MID_EXTRA_BODY
    )
    return client
