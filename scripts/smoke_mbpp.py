#!/usr/bin/env python3
"""Smoke test: download and load MBPP sanitized."""

from routing.config import load_env
from routing.mbpp import load_mbpp_sanitized, mbpp_sanitized_counts

load_env()


def main() -> None:
    counts = mbpp_sanitized_counts()
    print("mbpp/sanitized split sizes:", counts)
    print("total:", sum(counts.values()))

    tasks = load_mbpp_sanitized(split="all")
    print(f"loaded {len(tasks)} tasks")
    t = tasks[0]
    print(f"task_id={t.task_id} split={t.split}")
    print(f"prompt: {t.prompt[:80]}...")
    print(f"tests: {len(t.test_list)} assertions")


if __name__ == "__main__":
    main()
