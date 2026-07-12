#!/usr/bin/env python3
"""Prepare the pinned LiveCodeBench eligibility ledger before inference."""

from __future__ import annotations

import argparse
import hashlib
import json
from itertools import islice
from pathlib import Path

from routing.livecodebench import (
    LCB_DATASET_ID,
    LCB_DATASET_REVISION,
    LCB_EVALUATOR_REPOSITORY,
    LCB_EVALUATOR_REVISION,
    LCB_EXPECTED_ELIGIBLE_TASKS,
    LCB_EXPECTED_RAW_TASKS,
    LCB_RELEASE,
    load_livecodebench_rows,
    prepare_livecodebench_rows,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "experiments" / "research_v2" / "livecodebench"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--cache-dir", type=str, default=None)
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Schema smoke only; full preparation requires all 443 rows.",
    )
    parser.add_argument("--no-streaming", action="store_true")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        raise SystemExit("--limit must be positive")

    rows = load_livecodebench_rows(
        streaming=not args.no_streaming,
        cache_dir=args.cache_dir,
    )
    if args.limit is not None:
        rows = islice(rows, args.limit)
    prepared = prepare_livecodebench_rows(
        rows,
        expected_raw_tasks=None if args.limit is not None else LCB_EXPECTED_RAW_TASKS,
        expected_eligible_tasks=(
            None if args.limit is not None else LCB_EXPECTED_ELIGIBLE_TASKS
        ),
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    ledger_path = args.output_dir / "eligibility_ledger.csv"
    tasks_path = args.output_dir / "task_manifest.jsonl"
    summary_path = args.output_dir / "adapter_summary.json"
    prepared.ledger.to_csv(ledger_path, index=False, lineterminator="\n")
    with tasks_path.open("w", encoding="utf-8") as handle:
        for task in prepared.tasks:
            handle.write(json.dumps(task.manifest_record(), sort_keys=True) + "\n")
    summary = {
        "dataset_id": LCB_DATASET_ID,
        "dataset_revision": LCB_DATASET_REVISION,
        "release": LCB_RELEASE,
        "official_evaluator_repository": LCB_EVALUATOR_REPOSITORY,
        "official_evaluator_revision": LCB_EVALUATOR_REVISION,
        "schema_smoke_limit": args.limit,
        "raw_tasks": len(prepared.ledger),
        "eligible_tasks": int(prepared.ledger["eligible"].sum()),
        "excluded_tasks": int((~prepared.ledger["eligible"]).sum()),
        "ledger_sha256": prepared.ledger_checksum,
        "task_manifest_sha256": _file_sha256(tasks_path),
    }
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    if args.limit is not None:
        print("Schema-smoke artifacts are not the frozen eligibility ledger.")


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


if __name__ == "__main__":
    main()
