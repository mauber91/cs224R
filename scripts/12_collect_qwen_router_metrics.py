#!/usr/bin/env python3
"""Collect compact Qwen router metrics artifacts into one report-ready CSV."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--artifact-root", type=Path, required=True)
    p.add_argument("--output", type=Path, default=Path("results/qwen_router.csv"))
    args = p.parse_args()

    rows = collect_metrics(args.artifact_root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output, index=False)
    print(f"Wrote {len(rows)} records to {args.output}")


def collect_metrics(artifact_root: Path) -> list[dict]:
    by_key = {}
    for summary_path in artifact_root.rglob("*_summary.json"):
        mode = summary_path.parent.name
        for record in json.loads(summary_path.read_text(encoding="utf-8")):
            by_key[(mode, record["lambda"], record["seed"])] = {
                "policy": f"qwen_{mode.replace('-', '_')}",
                "mode": mode,
                **record,
            }
    for metrics_path in artifact_root.rglob("seed_*/metrics.json"):
        mode = metrics_path.parents[2].name
        record = json.loads(metrics_path.read_text(encoding="utf-8"))
        by_key[(mode, record["lambda"], record["seed"])] = {
            "policy": f"qwen_{mode.replace('-', '_')}",
            "mode": mode,
            **record,
        }
    rows = list(by_key.values())
    return sorted(rows, key=lambda row: (row["mode"], row["lambda"], row["seed"]))


if __name__ == "__main__":
    main()
