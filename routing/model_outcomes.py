"""Benchmark-neutral outcome records for prompt-router training."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import pandas as pd

RouterSplit = Literal["train", "calibration", "test"]
ProvenanceStatus = Literal["complete_v2", "legacy_incomplete"]

SCHEMA_VERSION = "model-outcome-v1"


@dataclass(frozen=True)
class ModelOutcome:
    """One observed generation outcome for one task, model, and replicate."""

    benchmark_id: str
    benchmark_revision: str
    task_id: str
    source_split: str
    router_split: RouterSplit
    prompt: str
    prompt_hash: str
    model_revision: str
    replicate: int
    seed: int
    generation_config_hash: str
    generation_cache_key: str
    provenance_status: ProvenanceStatus
    pass_all: bool
    fractional_score: float
    tests_passed: int
    tests_total: int
    error_type: str | None
    timeout: bool
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    cost_normalized: float | None
    generation_latency_s: float
    evaluation_latency_s: float | None

    def validate(self) -> None:
        if self.router_split not in {"train", "calibration", "test"}:
            raise ValueError(f"invalid router_split: {self.router_split!r}")
        if self.provenance_status not in {"complete_v2", "legacy_incomplete"}:
            raise ValueError(
                f"invalid provenance_status: {self.provenance_status!r}"
            )
        for field in (
            "benchmark_id",
            "benchmark_revision",
            "task_id",
            "prompt",
            "prompt_hash",
            "model_revision",
            "generation_config_hash",
            "generation_cache_key",
        ):
            if not str(getattr(self, field)).strip():
                raise ValueError(f"{field} must not be empty")
        if self.prompt_hash != sha256_text(self.prompt):
            raise ValueError("prompt_hash does not match prompt")
        if self.replicate < 0 or self.seed < 0:
            raise ValueError("replicate and seed must be non-negative")
        if not 0.0 <= self.fractional_score <= 1.0:
            raise ValueError("fractional_score must be in [0, 1]")
        if self.tests_total < 1:
            raise ValueError("tests_total must be positive")
        if not 0 <= self.tests_passed <= self.tests_total:
            raise ValueError("tests_passed must be between zero and tests_total")
        expected_score = self.tests_passed / self.tests_total
        if abs(self.fractional_score - expected_score) > 1e-9:
            raise ValueError("fractional_score disagrees with test counts")
        if self.pass_all != (self.tests_passed == self.tests_total):
            raise ValueError("pass_all disagrees with test counts")
        for field in (
            "prompt_tokens",
            "completion_tokens",
            "cost_usd",
            "generation_latency_s",
        ):
            if getattr(self, field) < 0:
                raise ValueError(f"{field} must be non-negative")
        for field in ("cost_normalized", "evaluation_latency_s"):
            value = getattr(self, field)
            if value is not None and value < 0:
                raise ValueError(f"{field} must be non-negative when present")

    @property
    def outcome_id(self) -> str:
        identity = {
            "schema_version": SCHEMA_VERSION,
            "benchmark_id": self.benchmark_id,
            "benchmark_revision": self.benchmark_revision,
            "task_id": self.task_id,
            "model_revision": self.model_revision,
            "replicate": self.replicate,
            "generation_config_hash": self.generation_config_hash,
            "generation_cache_key": self.generation_cache_key,
        }
        return "sha256:" + sha256_text(canonical_json(identity))

    def as_record(self) -> dict[str, Any]:
        self.validate()
        return {
            "schema_version": SCHEMA_VERSION,
            "outcome_id": self.outcome_id,
            **asdict(self),
        }


def stable_router_split(
    benchmark_id: str,
    task_id: object,
    *,
    seed: int = 224,
    train_fraction: float = 0.7,
    calibration_fraction: float = 0.15,
) -> RouterSplit:
    """Assign all outcomes for a task to one deterministic router partition."""
    if train_fraction <= 0 or calibration_fraction <= 0:
        raise ValueError("train and calibration fractions must be positive")
    if train_fraction + calibration_fraction >= 1.0:
        raise ValueError("train plus calibration fractions must be below one")
    digest = hashlib.sha256(
        f"router-split-v1:{seed}:{benchmark_id}:{task_id}".encode("utf-8")
    ).digest()
    value = int.from_bytes(digest[:8], "big") / 2**64
    if value < train_fraction:
        return "train"
    if value < train_fraction + calibration_fraction:
        return "calibration"
    return "test"


def aggregate_task_model_targets(
    outcomes: list[ModelOutcome],
) -> list[dict[str, Any]]:
    """Aggregate replicate outcomes into soft per-task/per-model targets."""
    if not outcomes:
        return []
    records = [outcome.as_record() for outcome in outcomes]
    frame = pd.DataFrame(records)
    group_fields = [
        "benchmark_id",
        "benchmark_revision",
        "task_id",
        "source_split",
        "router_split",
        "prompt",
        "prompt_hash",
        "model_revision",
    ]
    targets: list[dict[str, Any]] = []
    for keys, group in frame.groupby(group_fields, sort=True, dropna=False):
        identity = dict(zip(group_fields, keys, strict=True))
        targets.append(
            {
                "schema_version": "task-model-target-v1",
                **identity,
                "n_replicates": int(len(group)),
                "success_probability_target": float(group["pass_all"].mean()),
                "fractional_score_target": float(group["fractional_score"].mean()),
                "mean_cost_usd": float(group["cost_usd"].mean()),
                "mean_cost_normalized": _optional_mean(group["cost_normalized"]),
                "mean_generation_latency_s": float(
                    group["generation_latency_s"].mean()
                ),
                "mean_evaluation_latency_s": _optional_mean(
                    group["evaluation_latency_s"]
                ),
                "mean_prompt_tokens": float(group["prompt_tokens"].mean()),
                "mean_completion_tokens": float(
                    group["completion_tokens"].mean()
                ),
                "timeout_rate": float(group["timeout"].mean()),
                "provenance_complete": bool(
                    (group["provenance_status"] == "complete_v2").all()
                ),
                "outcome_ids": sorted(group["outcome_id"].tolist()),
            }
        )
    return targets


def model_outcome_from_v2_record(
    generation: dict[str, Any],
    evaluation: dict[str, Any],
    *,
    source_split: str,
    router_split: RouterSplit,
    cost_normalized: float | None = None,
) -> ModelOutcome:
    """Construct a complete outcome from one contracted v2 generation."""
    if generation.get("contract_version") != "generation-v2":
        raise ValueError("generation does not use the v2 contract")
    required_generation = {
        "benchmark_id",
        "benchmark_revision",
        "task_id",
        "model_revision",
        "prompt",
        "prompt_hash",
        "generation_config_hash",
        "cache_key",
        "replicate",
        "seed",
    }
    missing = sorted(required_generation - set(generation))
    if missing:
        raise ValueError(f"v2 generation is missing fields: {missing}")
    tests_passed = int(evaluation["tests_passed"])
    tests_total = int(evaluation["tests_total"])
    if tests_total < 1:
        raise ValueError("v2 evaluation tests_total must be positive")
    score = float(evaluation.get("fractional_score", tests_passed / tests_total))
    outcome = ModelOutcome(
        benchmark_id=str(generation["benchmark_id"]),
        benchmark_revision=str(generation["benchmark_revision"]),
        task_id=str(generation["task_id"]),
        source_split=source_split,
        router_split=router_split,
        prompt=str(generation["prompt"]),
        prompt_hash=str(generation["prompt_hash"]),
        model_revision=str(generation["model_revision"]),
        replicate=int(generation["replicate"]),
        seed=int(generation["seed"]),
        generation_config_hash=str(generation["generation_config_hash"]),
        generation_cache_key=str(generation["cache_key"]),
        provenance_status="complete_v2",
        pass_all=tests_passed == tests_total,
        fractional_score=score,
        tests_passed=tests_passed,
        tests_total=tests_total,
        error_type=_none_or_string(evaluation.get("error_type")),
        timeout=bool(evaluation.get("timeout", False)),
        prompt_tokens=int(generation.get("prompt_tokens", 0) or 0),
        completion_tokens=int(generation.get("completion_tokens", 0) or 0),
        cost_usd=float(generation.get("cost_raw", 0.0) or 0.0),
        cost_normalized=cost_normalized,
        generation_latency_s=float(generation.get("latency_s", 0.0) or 0.0),
        evaluation_latency_s=_none_or_float(evaluation.get("latency_s")),
    )
    outcome.validate()
    return outcome


def write_model_outcome_dataset(
    outcomes: list[ModelOutcome],
    output_dir: Path,
    *,
    source_description: str,
) -> dict[str, Any]:
    """Validate, partition, and write replicate outcomes plus soft targets."""
    if not outcomes:
        raise ValueError("cannot write an empty outcome dataset")
    records = [outcome.as_record() for outcome in outcomes]
    outcome_ids = [record["outcome_id"] for record in records]
    if len(outcome_ids) != len(set(outcome_ids)):
        raise ValueError("duplicate outcome identities detected")
    _validate_task_partition_invariant(outcomes)

    targets = aggregate_task_model_targets(outcomes)
    output_dir.mkdir(parents=True, exist_ok=True)
    split_summary: dict[str, Any] = {}
    for split in ("train", "calibration", "test"):
        split_outcomes = sorted(
            (record for record in records if record["router_split"] == split),
            key=_record_sort_key,
        )
        split_targets = sorted(
            (record for record in targets if record["router_split"] == split),
            key=_target_sort_key,
        )
        outcome_path = output_dir / f"{split}_outcomes.jsonl"
        target_path = output_dir / f"{split}_targets.jsonl"
        _write_jsonl(outcome_path, split_outcomes)
        _write_jsonl(target_path, split_targets)
        split_summary[split] = {
            "outcomes": len(split_outcomes),
            "targets": len(split_targets),
            "tasks": len({record["task_id"] for record in split_targets}),
            "outcomes_sha256": sha256_file(outcome_path),
            "targets_sha256": sha256_file(target_path),
        }

    manifest = {
        "schema_version": "model-outcome-dataset-v1",
        "source_description": source_description,
        "n_outcomes": len(records),
        "n_targets": len(targets),
        "n_tasks": len({(row.benchmark_id, row.task_id) for row in outcomes}),
        "models": sorted({row.model_revision for row in outcomes}),
        "benchmarks": sorted({row.benchmark_id for row in outcomes}),
        "complete_v2_outcomes": sum(
            row.provenance_status == "complete_v2" for row in outcomes
        ),
        "legacy_incomplete_outcomes": sum(
            row.provenance_status == "legacy_incomplete" for row in outcomes
        ),
        "splits": split_summary,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _optional_mean(series: pd.Series) -> float | None:
    numeric = pd.to_numeric(series, errors="coerce").dropna()
    return float(numeric.mean()) if not numeric.empty else None


def _none_or_float(value: Any) -> float | None:
    return None if value is None else float(value)


def _none_or_string(value: Any) -> str | None:
    return None if value is None or str(value) == "" else str(value)


def _validate_task_partition_invariant(outcomes: list[ModelOutcome]) -> None:
    assigned: dict[tuple[str, str], RouterSplit] = {}
    for outcome in outcomes:
        key = (outcome.benchmark_id, outcome.task_id)
        existing = assigned.setdefault(key, outcome.router_split)
        if existing != outcome.router_split:
            raise ValueError(f"task {key!r} appears in multiple router splits")


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, sort_keys=True) + "\n")


def _record_sort_key(record: dict[str, Any]) -> tuple:
    return (
        record["benchmark_id"],
        record["task_id"],
        record["model_revision"],
        record["replicate"],
    )


def _target_sort_key(record: dict[str, Any]) -> tuple:
    return record["benchmark_id"], record["task_id"], record["model_revision"]
