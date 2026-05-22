#!/usr/bin/env python3
"""
Build routing CSV without live LLM APIs (pipeline validation).

- expensive: MBPP reference solution (oracle upper bound)
- cheap: minimal stub code (typically fails tests; demonstrates cost-quality gap)

Re-run scripts/01_collect.py when DGX + OpenRouter are available for real numbers.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from routing.executor import run_tests
from routing.mbpp import load_mbpp_sanitized

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = PROJECT_ROOT / "data" / "mbpp_routing_v0.csv"


def cheap_stub_code(prompt: str) -> str:
    """Minimal valid Python that usually fails MBPP tests."""
    return "# stub\npass\n"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="all")
    p.add_argument("--limit", type=int, default=None)
    args = p.parse_args()

    tasks = load_mbpp_sanitized(split=args.split)  # type: ignore[arg-type]
    if args.limit:
        tasks = tasks[: args.limit]

    rows = []
    for t in tqdm(tasks, desc="validation-dataset"):
        exp_tr = run_tests(t.code, t.test_list, t.test_setup_code())
        cheap_code = cheap_stub_code(t.prompt)
        cheap_tr = run_tests(cheap_code, t.test_list, t.test_setup_code())
        rows.append(
            {
                "task_id": t.task_id,
                "split": t.split,
                "prompt": t.prompt,
                "cheap_model": "validation_stub",
                "expensive_model": "reference_solution_proxy",
                "cheap_code": cheap_code,
                "expensive_code": t.code,
                "cheap_score": cheap_tr.test_score,
                "expensive_score": exp_tr.test_score,
                "cheap_cost_raw": 0.01,
                "expensive_cost_raw": 1.0,
                "cheap_error": cheap_tr.error_type,
                "expensive_error": exp_tr.error_type,
                "cheap_latency": 0.0,
                "expensive_latency": 0.0,
                "cheap_tests_passed": cheap_tr.tests_passed,
                "cheap_tests_total": cheap_tr.tests_total,
                "expensive_tests_passed": exp_tr.tests_passed,
                "expensive_tests_total": exp_tr.tests_total,
            }
        )

    CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(CSV_PATH, index=False)
    print(f"Wrote {len(rows)} rows to {CSV_PATH}")


if __name__ == "__main__":
    main()
