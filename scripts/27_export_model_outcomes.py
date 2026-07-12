#!/usr/bin/env python3
"""Export benchmark-neutral Stage 1 targets without model inference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from routing.config import load_env
from routing.mbpp import MBPPTask, load_mbpp_sanitized
from routing.model_outcomes import (
    ModelOutcome,
    canonical_json,
    sha256_text,
    stable_router_split,
    write_model_outcome_dataset,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_GENERATIONS = PROJECT_ROOT / "data" / "generations_all.jsonl"
DEFAULT_EVALUATIONS = PROJECT_ROOT / "results" / "research_v2_mbpp_smoke.csv"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "model_outcomes" / "mbpp_cached_smoke"
BENCHMARK_ID = "mbpp_sanitized_continuity"
LEGACY_BENCHMARK_REVISION = "legacy-unpinned:google-research-datasets/mbpp:sanitized"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--generations", type=Path, default=DEFAULT_GENERATIONS)
    parser.add_argument("--evaluations", type=Path, default=DEFAULT_EVALUATIONS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--condition", default="prompt_only")
    parser.add_argument("--split-seed", type=int, default=224)
    args = parser.parse_args()
    if not args.generations.exists() or not args.evaluations.exists():
        raise SystemExit("generation cache and evaluated smoke CSV are required")

    load_env()
    cache = load_generation_cache(args.generations)
    evaluations = pd.read_csv(args.evaluations)
    evaluations = evaluations[evaluations["condition"] == args.condition].copy()
    if evaluations.empty:
        raise SystemExit(f"no evaluation rows for condition={args.condition!r}")
    task_ids = {str(value) for value in evaluations["task_id"]}
    tasks = {
        str(task.task_id): task
        for task in load_mbpp_sanitized("all")
        if str(task.task_id) in task_ids
    }
    outcomes = outcomes_from_evaluated_cache(
        evaluations,
        cache,
        tasks,
        split_seed=args.split_seed,
    )
    manifest = write_model_outcome_dataset(
        outcomes,
        args.output_dir,
        source_description=(
            "Cached MBPP infrastructure smoke; fixed one-test evaluation reserve; "
            "legacy incomplete generation provenance; not paper training data."
        ),
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))


def load_generation_cache(path: Path) -> dict[str, dict[str, Any]]:
    cache: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            key = record.get("cache_key")
            if not isinstance(key, str):
                raise ValueError(f"generation line {line_number} has no cache_key")
            cache[key] = record
    return cache


def outcomes_from_evaluated_cache(
    evaluations: pd.DataFrame,
    cache: dict[str, dict[str, Any]],
    tasks: dict[str, MBPPTask],
    *,
    split_seed: int,
) -> list[ModelOutcome]:
    outcomes: list[ModelOutcome] = []
    for _, row in evaluations.iterrows():
        source_key = str(row["source_cache_key"])
        generation = cache.get(source_key)
        if generation is None:
            raise KeyError(f"evaluation references missing generation {source_key!r}")
        task_id = str(row["task_id"])
        task = tasks.get(task_id)
        if task is None:
            raise KeyError(f"evaluation references missing MBPP task {task_id!r}")
        prompt = task.full_prompt()
        replicate = int(row.get("replicate", generation.get("seed", 0)))
        config = {
            "legacy": True,
            "temperature": generation.get("temperature"),
            "top_p": None,
            "max_output_tokens": None,
            "seed": generation.get("seed", replicate),
        }
        tests_passed = int(row["evaluation_tests_passed"])
        tests_total = int(row["evaluation_tests_total"])
        score = float(row["evaluation_score"])
        cost_normalized = _optional_float(row.get("generation_cost_normalized"))
        outcomes.append(
            ModelOutcome(
                benchmark_id=BENCHMARK_ID,
                benchmark_revision=LEGACY_BENCHMARK_REVISION,
                task_id=task_id,
                source_split=str(row.get("split", task.split)),
                router_split=stable_router_split(
                    BENCHMARK_ID, task_id, seed=split_seed
                ),
                prompt=prompt,
                prompt_hash=sha256_text(prompt),
                model_revision=str(row["model_id"]),
                replicate=replicate,
                seed=int(generation.get("seed", replicate)),
                generation_config_hash=sha256_text(canonical_json(config)),
                generation_cache_key=source_key,
                provenance_status="legacy_incomplete",
                pass_all=tests_passed == tests_total,
                fractional_score=score,
                tests_passed=tests_passed,
                tests_total=tests_total,
                error_type=_optional_string(row.get("evaluation_error")),
                timeout=bool(row.get("evaluation_timeout", False)),
                prompt_tokens=int(generation.get("prompt_tokens", 0) or 0),
                completion_tokens=int(
                    generation.get("completion_tokens", 0) or 0
                ),
                cost_usd=float(generation.get("cost_raw", 0.0) or 0.0),
                cost_normalized=cost_normalized,
                generation_latency_s=float(
                    generation.get("latency_s", 0.0) or 0.0
                ),
                evaluation_latency_s=None,
            )
        )
    return outcomes


def _optional_float(value: Any) -> float | None:
    if value is None or pd.isna(value):
        return None
    return float(value)


def _optional_string(value: Any) -> str | None:
    if value is None or pd.isna(value) or str(value) == "":
        return None
    return str(value)


if __name__ == "__main__":
    main()
