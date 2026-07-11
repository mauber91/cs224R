#!/usr/bin/env python3
"""Run the v2 verifier matrix against cached MBPP generations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from routing.config import load_env
from routing.mbpp import load_mbpp_sanitized
from routing.research_manifest import (
    load_research_manifest,
    verifier_conditions_from_manifest,
)
from routing.research_v2_eval import rescore_cached_generations

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_cached_records(
    path: Path,
    *,
    models: set[str] | None = None,
    limit_tasks: int | None = None,
) -> list[dict[str, Any]]:
    """Load the latest record per cache key with optional model/task filters."""
    latest: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            key = str(record.get("cache_key", f"line:{line_number}"))
            latest[key] = record
    records = list(latest.values())
    if models:
        records = [r for r in records if str(r.get("model_id")) in models]
    records.sort(
        key=lambda r: (
            str(r.get("task_id")),
            str(r.get("model_id")),
            int(r.get("replicate", r.get("seed", 0))),
        )
    )
    if limit_tasks is not None:
        task_ids = list(dict.fromkeys(str(r.get("task_id")) for r in records))
        allowed = set(task_ids[:limit_tasks])
        records = [r for r in records if str(r.get("task_id")) in allowed]
    return records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        type=Path,
        default=PROJECT_ROOT / "data" / "generations_all.jsonl",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=PROJECT_ROOT / "experiments" / "research_v2" / "manifest.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "results" / "research_v2_mbpp_smoke.csv",
    )
    parser.add_argument("--model", action="append", dest="models")
    parser.add_argument("--limit-tasks", type=int, default=50)
    parser.add_argument("--timeout", type=float, default=10.0)
    args = parser.parse_args()

    if args.limit_tasks is not None and args.limit_tasks < 1:
        raise SystemExit("--limit-tasks must be positive")
    if not args.input.exists():
        raise SystemExit(
            f"Cached generations not found: {args.input}\n"
            "Collect a bounded local smoke first with scripts/01_collect.py."
        )

    load_env()
    manifest = load_research_manifest(args.manifest)
    records = load_cached_records(
        args.input,
        models=set(args.models) if args.models else None,
        limit_tasks=args.limit_tasks,
    )
    if not records:
        raise SystemExit("No cached generations matched the requested filters")
    task_ids = {str(record["task_id"]) for record in records}
    tasks = [
        task for task in load_mbpp_sanitized("all") if str(task.task_id) in task_ids
    ]
    output = rescore_cached_generations(
        records,
        tasks,
        verifier_conditions_from_manifest(manifest),
        timeout_s=args.timeout,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.output, index=False)
    print(
        f"Wrote {len(output)} condition rows for "
        f"{output['task_id'].nunique()} tasks and "
        f"{output['model_id'].nunique()} models to {args.output}"
    )
    invariants = output.groupby("task_id")["evaluation_indices"].nunique()
    if not invariants.eq(1).all():
        raise AssertionError("evaluation reserve changed across conditions")
    print("Fixed evaluation reserve invariant: PASS")


if __name__ == "__main__":
    main()
