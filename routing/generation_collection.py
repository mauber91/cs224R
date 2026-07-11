"""Collection helpers that enforce the prospective v2 generation contract."""

from __future__ import annotations

from typing import Any, Protocol

from routing.generation_contract import GenerationContract, GenerationParameters
from routing.models import GenerationResult


class GenerationClient(Protocol):
    model: str

    def generate(self, prompt: str, **kwargs: Any) -> GenerationResult: ...


def collect_generation_record(
    client: GenerationClient,
    *,
    prompt: str,
    contract: GenerationContract,
    parameters: GenerationParameters,
) -> dict[str, Any]:
    """Generate once and return a self-describing, cache-safe JSONL record."""
    contract.validate()
    parameters.validate()
    if contract.prompt_hash != _sha256(prompt):
        raise ValueError("prompt does not match the contract prompt_hash")
    if contract.generation_config_hash != parameters.config_hash:
        raise ValueError("parameters do not match generation_config_hash")
    if client.model != contract.model_revision:
        raise ValueError(
            f"client model {client.model!r} does not match frozen model revision "
            f"{contract.model_revision!r}"
        )

    result = client.generate(
        prompt,
        temperature=parameters.temperature,
        top_p=parameters.top_p,
        max_tokens=parameters.max_output_tokens,
        seed=contract.seed,
        system=parameters.system_prompt,
        stop=list(parameters.stop),
    )
    if result.model_id != contract.model_revision:
        raise ValueError(
            f"provider returned model {result.model_id!r}; expected frozen revision "
            f"{contract.model_revision!r}"
        )
    return {
        **contract.as_record_fields(),
        "generation_parameters": {
            "temperature": parameters.temperature,
            "top_p": parameters.top_p,
            "max_output_tokens": parameters.max_output_tokens,
            "system_prompt": parameters.system_prompt,
            "stop": list(parameters.stop),
        },
        "prompt": prompt,
        "model_id": result.model_id,
        "code": result.code,
        "raw_text": result.raw_text,
        "prompt_tokens": result.prompt_tokens,
        "completion_tokens": result.completion_tokens,
        "latency_s": result.latency_s,
        "cost_raw": result.cost_raw,
        "finish_reason": result.finish_reason,
    }


def _sha256(value: str) -> str:
    import hashlib

    return hashlib.sha256(value.encode("utf-8")).hexdigest()
