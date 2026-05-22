#!/usr/bin/env python3
"""Compute baselines + oracle and write results CSV + Pareto figure."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from routing.config import load_config, load_env
from routing.metrics import evaluate_policy, normalize_costs, oracle_metrics
from routing.plotting import plot_pareto, plot_score_gap
from routing.policies import (
    always_cheap,
    always_expensive,
    apply_policy,
    oracle_chooser,
    prompt_length_heuristic,
    random_matched_rate,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, default=PROJECT_ROOT / "data" / "mbpp_routing_v0.csv")
    p.add_argument("--out-csv", type=Path, default=RESULTS_DIR / "baselines.csv")
    p.add_argument("--out-fig", type=Path, default=RESULTS_DIR / "pareto.pdf")
    args = p.parse_args()

    load_env()
    cfg = load_config(require_openrouter=False)
    df = normalize_costs(pd.read_csv(args.input))

    median_len = float(df["prompt"].str.len().median())
    rng = np.random.default_rng(42)

    records: list[dict] = []

    for lam in cfg.lambda_values:
        oracle_df = apply_policy(df, oracle_chooser(lam))
        om = oracle_metrics(df, lam)
        records.append({"policy": "oracle", "lambda": lam, **om})

        for name, chooser in [
            ("always_cheap", always_cheap),
            ("always_expensive", always_expensive),
        ]:
            pol_df = apply_policy(df, chooser)
            records.append({"policy": name, "lambda": lam, **evaluate_policy(pol_df, lam)})

        oracle_rate = om["expensive_call_rate"]
        pol_df = apply_policy(
            df,
            lambda row: random_matched_rate(row, oracle_rate, rng),
        )
        records.append(
            {"policy": "random_matched", "lambda": lam, **evaluate_policy(pol_df, lam)}
        )

        pol_df = apply_policy(
            df,
            lambda row: prompt_length_heuristic(row, median_len),
        )
        records.append(
            {"policy": "prompt_length_heuristic", "lambda": lam, **evaluate_policy(pol_df, lam)}
        )

    baselines = pd.DataFrame(records)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    baselines.to_csv(args.out_csv, index=False)
    print(f"Wrote {args.out_csv}")

    plot_pareto(baselines, args.out_fig)
    print(f"Wrote {args.out_fig}")

    hist_path = RESULTS_DIR / "score_gap_hist.pdf"
    plot_score_gap(df, hist_path)
    print(f"Wrote {hist_path}")


if __name__ == "__main__":
    main()
