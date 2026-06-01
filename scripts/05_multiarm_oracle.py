#!/usr/bin/env python3
"""Compare binary and three-arm hindsight oracles on cached MBPP outcomes."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from routing.config import load_config, load_env
from routing.metrics import normalize_costs
from routing.multiarm import evaluate_multiarm_oracle
from routing.routing_csv import prepare_binary_routing_df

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
    p.add_argument(
        "--output",
        type=Path,
        default=RESULTS_DIR / "multiarm_oracle.csv",
    )
    p.add_argument("--bootstrap-resamples", type=int, default=2000)
    p.add_argument("--bootstrap-seed", type=int, default=0)
    args = p.parse_args()

    load_env()
    cfg = load_config(require_openrouter=False)
    raw = pd.read_csv(args.input)
    df = normalize_costs(prepare_binary_routing_df(raw, cheap_arm="7b"))
    scale = float(df["expensive_cost_raw"].mean()) or 1.0
    df["cheap_7b_cost_norm"] = df["cheap_7b_cost_raw"].astype(float) / scale
    df["cheap_9b_cost_norm"] = df["cheap_9b_cost_raw"].astype(float) / scale

    arm_sets = {
        "binary_7b_api": {
            "7b": ("cheap_7b_score", "cheap_7b_cost_norm"),
            "api": ("expensive_score", "expensive_cost_norm"),
        },
        "three_arm_7b_9b_api": {
            "7b": ("cheap_7b_score", "cheap_7b_cost_norm"),
            "9b": ("cheap_9b_score", "cheap_9b_cost_norm"),
            "api": ("expensive_score", "expensive_cost_norm"),
        },
    }

    records = []
    for name, arms in arm_sets.items():
        for lam in cfg.lambda_values:
            record = evaluate_multiarm_oracle(
                df,
                arms,
                lam,
                n_resamples=args.bootstrap_resamples,
                seed=args.bootstrap_seed,
            )
            records.append({"policy": name, **record})

    args.output.parent.mkdir(parents=True, exist_ok=True)
    out = pd.DataFrame(records)
    out.to_csv(args.output, index=False)
    print(out.to_string(index=False))
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()

