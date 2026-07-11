"""Immutable identity contract for prospective v2 model generations."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class GenerationParameters:
    """Provider-facing sampling parameters that affect a generation."""

    temperature: float
    top_p: float
    max_output_tokens: int
    system_prompt: str
    stop: tuple[str, ...]

    def validate(self) -> None:
        if not 0.0 <= self.temperature <= 2.0:
            raise ValueError("temperature must be in [0, 2]")
        if not 0.0 < self.top_p <= 1.0:
            raise ValueError("top_p must be in (0, 1]")
        if self.max_output_tokens < 1:
            raise ValueError("max_output_tokens must be positive")
        if not self.system_prompt.strip():
            raise ValueError("system_prompt must not be empty")

    @property
    def config_hash(self) -> str:
        self.validate()
        return _sha256(_canonical_json(asdict(self)))


@dataclass(frozen=True)
class GenerationContract:
    """Complete immutable identity for one task/model/replicate request."""

    benchmark_id: str
    benchmark_revision: str
    task_id: str
    model_revision: str
    prompt_hash: str
    generation_config_hash: str
    replicate: int
    seed: int

    def validate(self) -> None:
        for name in (
            "benchmark_id",
            "benchmark_revision",
            "task_id",
            "model_revision",
            "prompt_hash",
            "generation_config_hash",
        ):
            if not str(getattr(self, name)).strip():
                raise ValueError(f"{name} must not be empty")
        if self.replicate < 0:
            raise ValueError("replicate must be non-negative")
        if self.seed < 0:
            raise ValueError("seed must be non-negative")

    @property
    def cache_key(self) -> str:
        self.validate()
        return "v2:" + _sha256(_canonical_json(asdict(self)))

    def as_record_fields(self) -> dict[str, Any]:
        return {
            "contract_version": "generation-v2",
            **asdict(self),
            "cache_key": self.cache_key,
        }


def build_generation_contract(
    *,
    benchmark_id: str,
    benchmark_revision: str,
    task_id: object,
    model_revision: str,
    prompt: str,
    parameters: GenerationParameters,
    replicate: int,
    seed: int,
) -> GenerationContract:
    parameters.validate()
    return GenerationContract(
        benchmark_id=benchmark_id,
        benchmark_revision=benchmark_revision,
        task_id=str(task_id),
        model_revision=model_revision,
        prompt_hash=_sha256(prompt),
        generation_config_hash=parameters.config_hash,
        replicate=replicate,
        seed=seed,
    )


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()
