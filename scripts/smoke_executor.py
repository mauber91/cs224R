#!/usr/bin/env python3
"""Smoke test: MBPP reference solutions should pass all tests."""

import argparse

from routing.executor import run_tests
from routing.mbpp import load_mbpp_sanitized


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--limit", type=int, default=10)
    args = p.parse_args()

    tasks = load_mbpp_sanitized(split="all")[: args.limit]
    passed = 0
    for t in tasks:
        r = run_tests(t.code, t.test_list, t.test_setup_code())
        ok = r.passed
        passed += int(ok)
        status = "OK" if ok else "FAIL"
        print(f"task_id={t.task_id} {status} score={r.test_score} err={r.error_type}")

    print(f"\n{passed}/{len(tasks)} reference solutions passed")
    if passed < len(tasks):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
