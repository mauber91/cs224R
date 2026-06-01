#!/usr/bin/env python3
"""Rescore cached MBPP generations with visible/hidden test separation."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from routing.bootstrap import paired_bootstrap_policy_metrics
from routing.config import load_env
from routing.mbpp import load_mbpp_sanitized
from routing.metrics import evaluate_policy, normalize_costs
from routing.policies import apply_cheap_then_escalate
from routing.routing_csv import prepare_binary_routing_df
from routing.visible_eval import rescore_binary_routing_df

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--input",
        type=Path,
        default=DATA_DIR / "mbpp_routing_qwen.csv",
    )
    p.add_argument("--cheap-arm", choices=("7b", "9b"), default="7b")
    p.add_argument("--n-visible", type=int, default=1)
    p.add_argument("--timeout", type=float, default=10.0)
    p.add_argument("--bootstrap-resamples", type=int, default=2000)
    p.add_argument("--bootstrap-seed", type=int, default=0)
    p.add_argument(
        "--output",
        type=Path,
        default=DATA_DIR / "mbpp_visible_hidden_qwen.csv",
    )
    p.add_argument(
        "--metrics-output",
        type=Path,
        default=RESULTS_DIR / "cheap_then_escalate.csv",
    )
    args = p.parse_args()

    load_env()
    raw = pd.read_csv(args.input)
    if "cheap_score" not in raw.columns:
        raw = prepare_binary_routing_df(raw, cheap_arm=args.cheap_arm)
    df = normalize_costs(raw)

    tasks = load_mbpp_sanitized("all")
    rescored = rescore_binary_routing_df(
        df,
        tasks,
        n_visible=args.n_visible,
        timeout_s=args.timeout,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rescored.to_csv(args.output, index=False)
    print(f"Wrote {len(rescored)} rows to {args.output}")

    hidden_df = rescored.copy()
    hidden_df["cheap_score"] = hidden_df["cheap_hidden_score"]
    hidden_df["expensive_score"] = hidden_df["expensive_hidden_score"]
    cascade = apply_cheap_then_escalate(hidden_df)
    records = []
    for lam in (0.0, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0):
        metrics = evaluate_policy(cascade, lam)
        ci = paired_bootstrap_policy_metrics(
            cascade,
            lam,
            n_resamples=args.bootstrap_resamples,
            seed=args.bootstrap_seed,
        )
        records.append(
            {"policy": "cheap_then_escalate", "lambda": lam, **metrics, **ci}
        )
    args.metrics_output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(args.metrics_output, index=False)
    print(f"Wrote {args.metrics_output}")

    print(
        "cheap_then_escalate: "
        f"hidden_score={cascade['score'].mean():.4f} "
        f"expensive_call_rate={cascade['action'].mean():.4f} "
        f"avg_cost_norm={cascade['cost_norm'].mean():.4f}"
    )


if __name__ == "__main__":
    main()
