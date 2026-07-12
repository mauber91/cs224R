"""Tests for benchmark-neutral Stage 1 model-outcome datasets."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from routing.model_outcomes import (
    ModelOutcome,
    aggregate_task_model_targets,
    model_outcome_from_v2_record,
    sha256_text,
    stable_router_split,
    write_model_outcome_dataset,
)


def outcome(
    *,
    task_id: str = "task-1",
    model: str = "local/model@rev",
    replicate: int = 0,
    passed: int = 1,
    total: int = 1,
    split: str = "train",
    cost: float = 0.1,
    latency: float = 0.2,
) -> ModelOutcome:
    prompt = f"Solve {task_id}"
    return ModelOutcome(
        benchmark_id="benchmark",
        benchmark_revision="revision",
        task_id=task_id,
        source_split="source",
        router_split=split,  # type: ignore[arg-type]
        prompt=prompt,
        prompt_hash=sha256_text(prompt),
        model_revision=model,
        replicate=replicate,
        seed=replicate,
        generation_config_hash="config-hash",
        generation_cache_key=f"cache:{task_id}:{model}:{replicate}",
        provenance_status="complete_v2",
        pass_all=passed == total,
        fractional_score=passed / total,
        tests_passed=passed,
        tests_total=total,
        error_type=None if passed == total else "wrong_answer",
        timeout=False,
        prompt_tokens=10,
        completion_tokens=20,
        cost_usd=cost,
        cost_normalized=cost,
        generation_latency_s=latency,
        evaluation_latency_s=0.05,
    )


def test_outcome_rejects_inconsistent_score_and_counts() -> None:
    record = outcome()
    invalid = ModelOutcome(**{**record.__dict__, "fractional_score": 0.5})

    with pytest.raises(ValueError, match="fractional_score disagrees"):
        invalid.validate()


def test_router_split_is_deterministic_and_model_independent() -> None:
    first = stable_router_split("benchmark", "task-1", seed=7)
    second = stable_router_split("benchmark", "task-1", seed=7)

    assert first == second
    assert first in {"train", "calibration", "test"}


def test_replicates_aggregate_to_soft_success_and_cost_targets() -> None:
    rows = [
        outcome(replicate=0, passed=1, cost=0.1, latency=0.2),
        outcome(replicate=1, passed=0, cost=0.3, latency=0.4),
    ]

    targets = aggregate_task_model_targets(rows)

    assert len(targets) == 1
    assert targets[0]["n_replicates"] == 2
    assert targets[0]["success_probability_target"] == 0.5
    assert targets[0]["fractional_score_target"] == 0.5
    assert targets[0]["mean_cost_usd"] == pytest.approx(0.2)
    assert targets[0]["mean_generation_latency_s"] == pytest.approx(0.3)


def test_writer_emits_partitioned_outcomes_targets_and_checksums(
    tmp_path: Path,
) -> None:
    rows = [
        outcome(task_id="train-task", split="train"),
        outcome(task_id="cal-task", split="calibration"),
        outcome(task_id="test-task", split="test"),
    ]

    manifest = write_model_outcome_dataset(
        rows,
        tmp_path,
        source_description="unit test",
    )

    assert manifest["n_outcomes"] == 3
    assert manifest["n_targets"] == 3
    for split in ("train", "calibration", "test"):
        assert manifest["splits"][split]["outcomes"] == 1
        assert (tmp_path / f"{split}_outcomes.jsonl").exists()
        target = json.loads(
            (tmp_path / f"{split}_targets.jsonl").read_text().strip()
        )
        assert target["router_split"] == split


def test_writer_rejects_task_split_leakage(tmp_path: Path) -> None:
    rows = [
        outcome(task_id="same", model="local", split="train"),
        outcome(task_id="same", model="flagship", split="test"),
    ]

    with pytest.raises(ValueError, match="multiple router splits"):
        write_model_outcome_dataset(rows, tmp_path, source_description="bad")


def test_v2_conversion_preserves_complete_provenance() -> None:
    prompt = "Solve the task"
    generation = {
        "contract_version": "generation-v2",
        "benchmark_id": "livecodebench_primary",
        "benchmark_revision": "dataset-revision",
        "task_id": "atcoder/task",
        "model_revision": "model@revision",
        "prompt": prompt,
        "prompt_hash": sha256_text(prompt),
        "generation_config_hash": "config-hash",
        "cache_key": "v2:cache-key",
        "replicate": 2,
        "seed": 2,
        "prompt_tokens": 100,
        "completion_tokens": 50,
        "cost_raw": 0.02,
        "latency_s": 1.5,
    }
    evaluation = {
        "tests_passed": 9,
        "tests_total": 10,
        "fractional_score": 0.9,
        "error_type": "wrong_answer",
        "timeout": False,
        "latency_s": 0.4,
    }

    converted = model_outcome_from_v2_record(
        generation,
        evaluation,
        source_split="2025-03",
        router_split="test",
        cost_normalized=1.0,
    )

    assert converted.provenance_status == "complete_v2"
    assert converted.fractional_score == 0.9
    assert not converted.pass_all
    assert converted.evaluation_latency_s == 0.4
