"""Tests for immutable v2 generation identities and provider controls."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from routing.generation_collection import collect_generation_record
from routing.generation_contract import (
    GenerationParameters,
    build_generation_contract,
)
from routing.models import GenerationResult, OpenAICompatibleModelClient


def parameters(*, top_p: float = 0.95) -> GenerationParameters:
    return GenerationParameters(
        temperature=0.2,
        top_p=top_p,
        max_output_tokens=2048,
        system_prompt="Return Python only.",
        stop=("\n```",),
    )


def contract(params: GenerationParameters | None = None):
    params = params or parameters()
    return build_generation_contract(
        benchmark_id="benchmark",
        benchmark_revision="revision-abc",
        task_id="task-1",
        model_revision="provider/model@revision",
        prompt="Implement candidate.",
        parameters=params,
        replicate=1,
        seed=7,
    )


def test_contract_key_is_stable_and_all_required_fields_are_recorded() -> None:
    first = contract()
    second = contract()

    assert first.cache_key == second.cache_key
    assert first.cache_key.startswith("v2:")
    assert len(first.cache_key) == 67
    fields = first.as_record_fields()
    assert fields["benchmark_revision"] == "revision-abc"
    assert fields["model_revision"] == "provider/model@revision"
    assert fields["replicate"] == 1
    assert fields["seed"] == 7
    assert len(fields["prompt_hash"]) == 64
    assert len(fields["generation_config_hash"]) == 64


def test_sampling_change_invalidates_config_hash_and_cache_key() -> None:
    first = contract(parameters(top_p=0.95))
    second = contract(parameters(top_p=0.9))

    assert first.generation_config_hash != second.generation_config_hash
    assert first.cache_key != second.cache_key


def test_collection_passes_frozen_sampling_controls() -> None:
    params = parameters()
    frozen = contract(params)
    client = MagicMock()
    client.model = frozen.model_revision
    client.generate.return_value = GenerationResult(
        model_id=frozen.model_revision,
        raw_text="def candidate(): return 1",
        code="def candidate(): return 1",
        prompt_tokens=4,
        completion_tokens=6,
        latency_s=0.1,
        cost_raw=0.01,
        finish_reason="stop",
    )

    record = collect_generation_record(
        client,
        prompt="Implement candidate.",
        contract=frozen,
        parameters=params,
    )

    client.generate.assert_called_once_with(
        "Implement candidate.",
        temperature=0.2,
        top_p=0.95,
        max_tokens=2048,
        seed=7,
        system="Return Python only.",
        stop=["\n```"],
    )
    assert record["cache_key"] == frozen.cache_key
    assert record["generation_parameters"]["top_p"] == 0.95


def test_collection_rejects_wrong_prompt_before_inference() -> None:
    client = MagicMock()
    client.model = "provider/model@revision"

    with pytest.raises(ValueError, match="prompt_hash"):
        collect_generation_record(
            client,
            prompt="Different prompt.",
            contract=contract(),
            parameters=parameters(),
        )

    client.generate.assert_not_called()


def test_openai_compatible_client_forwards_seed_and_top_p() -> None:
    client = OpenAICompatibleModelClient.__new__(OpenAICompatibleModelClient)
    client.model = "provider/model@revision"
    client.cost_per_1k_input = 0.0
    client.cost_per_1k_output = 0.0
    response = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content="def candidate(): return 1"),
                finish_reason="stop",
            )
        ],
        usage=SimpleNamespace(prompt_tokens=4, completion_tokens=6),
    )
    create = MagicMock(return_value=response)
    client._client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )

    client.generate(
        "Implement candidate.",
        temperature=0.2,
        top_p=0.95,
        max_tokens=2048,
        seed=7,
    )

    kwargs = create.call_args.kwargs
    assert kwargs["temperature"] == 0.2
    assert kwargs["top_p"] == 0.95
    assert kwargs["max_tokens"] == 2048
    assert kwargs["seed"] == 7
