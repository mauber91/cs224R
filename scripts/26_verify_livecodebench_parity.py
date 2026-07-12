#!/usr/bin/env python3
"""Verify a trusted reference solution with the pinned official LCB runner."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from routing.livecodebench import (
    LCB_EVALUATOR_REVISION,
    livecodebench_task_from_row,
    load_livecodebench_rows,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REFERENCE = PROJECT_ROOT / "tests" / "fixtures" / "lcb_abc366_b_reference.py"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--official-repo", type=Path, required=True)
    parser.add_argument("--task-id", default="atcoder/abc366_b")
    parser.add_argument("--reference-solution", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--timeout", type=int, default=6)
    parser.add_argument(
        "--execute-trusted-reference",
        action="store_true",
        help="Required acknowledgement; this runner is not a security sandbox.",
    )
    args = parser.parse_args()
    if not args.execute_trusted_reference:
        raise SystemExit("Pass --execute-trusted-reference for the reviewed fixture")
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=args.official_repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if head != LCB_EVALUATOR_REVISION:
        raise SystemExit(
            f"official runner revision is {head}; expected {LCB_EVALUATOR_REVISION}"
        )
    task = None
    for row in load_livecodebench_rows(streaming=True):
        candidate = livecodebench_task_from_row(row)
        if candidate.task_id == args.task_id:
            task = candidate
            break
    if task is None:
        raise SystemExit(f"task not found in pinned release: {args.task_id}")
    code = args.reference_solution.read_text(encoding="utf-8")
    sys.path.insert(0, str(args.official_repo))
    from lcb_runner.evaluation.testing_util import run_test

    results, metadata = run_test(
        task.official_evaluation_sample(),
        test=code,
        debug=False,
        timeout=args.timeout,
    )
    passed = bool(results) and all(result == True for result in results)  # noqa: E712
    summary = {
        "task_id": task.task_id,
        "official_evaluator_revision": head,
        "private_tests": len(task.evaluation_tests),
        "passed": passed,
        "results": [bool(result == True) for result in results],  # noqa: E712
        "metadata": metadata,
    }
    print(json.dumps(summary, indent=2, sort_keys=True, default=str))
    if not passed:
        raise SystemExit("official evaluator parity check failed")


if __name__ == "__main__":
    main()
