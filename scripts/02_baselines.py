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
from routing.routing_csv import pass_all_rate, prepare_binary_routing_df

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--input",
        type=Path,
        default=DATA_DIR / "mbpp_routing_qwen.csv",
        help="Routing CSV from 01_collect.py (multi-arm or legacy cheap_*)",
    )
    p.add_argument(
        "--cheap-arm",
        choices=("7b", "9b"),
        default="7b",
        help="Which local arm is 'cheap' for binary routing (default: 7b)",
    )
    p.add_argument("--out-csv", type=Path, default=RESULTS_DIR / "baselines.csv")
    p.add_argument("--out-fig", type=Path, default=RESULTS_DIR / "pareto.pdf")
    p.add_argument(
        "--all-presets",
        action="store_true",
        help="Run baselines for each mbpp_routing_{preset}.csv (except v0)",
    )
    args = p.parse_args()

    load_env()
    cfg = load_config(require_openrouter=False)

    if args.all_presets:
        inputs = sorted(DATA_DIR.glob("mbpp_routing_*.csv"))
        inputs = [p for p in inputs if "v0" not in p.name]
        for path in inputs:
            tag = path.stem.replace("mbpp_routing_", "")
            run_baselines(
                path,
                cheap_arm=args.cheap_arm,
                cfg=cfg,
                out_csv=RESULTS_DIR / f"baselines_{tag}.csv",
                out_fig=RESULTS_DIR / f"pareto_{tag}.pdf",
                gap_fig=RESULTS_DIR / f"score_gap_{tag}.pdf",
            )
        return

    run_baselines(
        args.input,
        cheap_arm=args.cheap_arm,
        cfg=cfg,
        out_csv=args.out_csv,
        out_fig=args.out_fig,
        gap_fig=RESULTS_DIR / "score_gap_hist.pdf",
    )


def run_baselines(
    input_path: Path,
    *,
    cheap_arm: str,
    cfg,
    out_csv: Path,
    out_fig: Path,
    gap_fig: Path,
) -> None:
    raw = pd.read_csv(input_path)
    if "cheap_score" not in raw.columns:
        raw = prepare_binary_routing_df(raw, cheap_arm=cheap_arm)
    df = normalize_costs(raw)

    print(f"\n=== {input_path.name} (cheap={cheap_arm}) ===")
    print(
        f"  pass@all  cheap={pass_all_rate(df['cheap_score']):.1%}  "
        f"expensive={pass_all_rate(df['expensive_score']):.1%}"
    )
    print(
        f"  mean cost (USD)  cheap={df['cheap_cost_raw'].mean():.6f}  "
        f"expensive={df['expensive_cost_raw'].mean():.6f}"
    )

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
    baselines.to_csv(out_csv, index=False)
    print(f"Wrote {out_csv}")

    plot_pareto(baselines, out_fig)
    print(f"Wrote {out_fig}")

    plot_score_gap(df, gap_fig)
    print(f"Wrote {gap_fig}")


if __name__ == "__main__":
    main()
