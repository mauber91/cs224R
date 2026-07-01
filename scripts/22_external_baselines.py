#!/usr/bin/env python3
"""Evaluate adapted FrugalGPT- and RouteLLM-style baselines."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from routing.external_baselines import HEADLINE_LAMBDAS, evaluate_external_baselines_df
from routing.metrics import normalize_costs
from routing.routing_csv import prepare_binary_routing_df

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
FINAL_TABLES_DIR = PROJECT_ROOT / "final_report" / "tables"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--input",
        type=Path,
        default=DATA_DIR / "mbpp_visible_hidden_qwen.csv",
        help="Visible/hidden rescored routing CSV (from 04_rescore_visible_hidden.py)",
    )
    p.add_argument(
        "--fallback-input",
        type=Path,
        default=DATA_DIR / "mbpp_routing_qwen.csv",
        help="Fallback raw routing CSV if visible/hidden file is missing",
    )
    p.add_argument("--cheap-arm", choices=("7b", "9b"), default="7b")
    p.add_argument(
        "--lambdas",
        type=float,
        nargs="*",
        default=list(HEADLINE_LAMBDAS),
    )
    p.add_argument("--out-csv", type=Path, default=RESULTS_DIR / "external_baselines.csv")
    p.add_argument(
        "--out-table",
        type=Path,
        default=FINAL_TABLES_DIR / "external_baselines.csv",
    )
    args = p.parse_args()

    input_path = args.input if args.input.exists() else args.fallback_input
    if not input_path.exists():
        fixture = PROJECT_ROOT / "tests" / "fixtures" / "mbpp_visible_hidden_fixture.csv"
        if fixture.exists():
            input_path = fixture
            print(f"Using fixture data: {fixture}")
        else:
            raise FileNotFoundError(
                f"No routing CSV found at {args.input} or {args.fallback_input}"
            )

    raw = pd.read_csv(input_path)
    if "cheap_hidden_score" not in raw.columns:
        if "cheap_score" not in raw.columns:
            raw = prepare_binary_routing_df(raw, cheap_arm=args.cheap_arm)
        raw = raw.rename(
            columns={
                "cheap_score": "cheap_hidden_score",
                "expensive_score": "expensive_hidden_score",
            }
        )
        if "cheap_visible_score" not in raw.columns:
            raw["cheap_visible_score"] = raw["cheap_hidden_score"]

    df = normalize_costs(raw)
    results = evaluate_external_baselines_df(df, tuple(args.lambdas))
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    args.out_table.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.out_csv, index=False)
    results.to_csv(args.out_table, index=False)
    print(f"Wrote {len(results)} rows to {args.out_csv}")
    print(f"Wrote {args.out_table}")


if __name__ == "__main__":
    main()
