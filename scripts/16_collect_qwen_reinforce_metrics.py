#!/usr/bin/env python3
"""Collect compact Qwen REINFORCE metrics artifacts into one CSV."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--artifact-root", type=Path, required=True)
    p.add_argument("--output", type=Path, default=Path("results/qwen_reinforce_router.csv"))
    args = p.parse_args()

    by_key = {}
    for path in sorted(args.artifact_root.rglob("*_summary.json")):
        for row in json.loads(path.read_text(encoding="utf-8")):
            by_key[row_key(row)] = row
    for path in sorted(args.artifact_root.rglob("metrics.json")):
        row = json.loads(path.read_text(encoding="utf-8"))
        by_key[row_key(row)] = row
    rows = [by_key[key] for key in sorted(by_key)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output, index=False)
    print(f"Wrote {len(rows)} records to {args.output}")


def row_key(row: dict) -> tuple[str, float, int]:
    return (str(row.get("variant", "default")), float(row["lambda"]), int(row["seed"]))


if __name__ == "__main__":
    main()
