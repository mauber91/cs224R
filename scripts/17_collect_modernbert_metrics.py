#!/usr/bin/env python3
"""Collect ModernBERT router metrics artifacts into one CSV."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--artifact-root", type=Path, required=True)
    p.add_argument("--output", type=Path, default=Path("results/modernbert_router.csv"))
    args = p.parse_args()

    by_key = {}
    for path in sorted(args.artifact_root.rglob("*_summary.json")):
        for row in read_json(path):
            key = (row.get("mode", infer_mode(path)), float(row["lambda"]), int(row["seed"]))
            by_key[key] = normalize_row(row, path)
    for path in sorted(args.artifact_root.rglob("metrics.json")):
        row = read_json(path)
        if not row:
            continue
        row.setdefault("mode", infer_mode(path))
        row.setdefault("lambda_slug", infer_lambda_slug(path))
        row.setdefault("seed", infer_seed(path))
        row.setdefault("policy", f"modernbert_{row['mode'].replace('-', '_')}")
        key = (row["mode"], float(row["lambda"]), int(row["seed"]))
        by_key.setdefault(key, normalize_row(row, path))

    rows = [by_key[key] for key in sorted(by_key)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output, index=False)
    print(f"Wrote {len(rows)} records to {args.output}")


def read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        print(f"Skipping invalid JSON artifact: {path}")
        return [] if path.name.endswith("_summary.json") else {}


def normalize_row(row: dict, path: Path) -> dict:
    row = dict(row)
    if "avg_score" not in row and "pass_rate" in row:
        row["avg_score"] = row["pass_rate"]
    if "pass_rate" not in row and "pass_all_rate" in row:
        row["pass_rate"] = row["pass_all_rate"]
    if "escalation_rate" not in row and "expensive_call_rate" in row:
        row["escalation_rate"] = row["expensive_call_rate"]
    if "expensive_call_rate" not in row and "escalation_rate" in row:
        row["expensive_call_rate"] = row["escalation_rate"]
    row.setdefault("artifact", str(path))
    return row


def infer_mode(path: Path) -> str:
    parts = path.parts
    for mode in ("verifier-binary", "prompt-binary"):
        if mode in parts:
            return mode
    return "unknown"


def infer_lambda_slug(path: Path) -> str:
    for part in path.parts:
        if part.startswith("lambda_"):
            return part
    return ""


def infer_seed(path: Path) -> int:
    for part in path.parts:
        if part.startswith("seed_"):
            return int(part.removeprefix("seed_"))
    return int(path.parent.name.removeprefix("seed_"))


if __name__ == "__main__":
    main()
