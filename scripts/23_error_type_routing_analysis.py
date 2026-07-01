#!/usr/bin/env python3
"""Analyze routing opportunity by error type and borderline visible-pass/hidden-fail tasks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from routing.external_baselines import (
    apply_routellm_analog_logistic,
    borderline_task_mask,
    fit_routellm_analog_logistic,
)
from routing.metrics import evaluate_policy, normalize_costs
from routing.policies import apply_cheap_then_escalate, apply_hybrid_verifier_learned, oracle_action
from routing.router_features import build_prompt_feature_matrix
from routing.routing_csv import prepare_binary_routing_df
from routing.supervised import choose_reward_threshold

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
FINAL_TABLES_DIR = PROJECT_ROOT / "final_report" / "tables"


def _prepare_df(path: Path, cheap_arm: str) -> pd.DataFrame:
    raw = pd.read_csv(path)
    if "cheap_hidden_score" not in raw.columns:
        if "cheap_score" not in raw.columns:
            raw = prepare_binary_routing_df(raw, cheap_arm=cheap_arm)
        raw = raw.rename(
            columns={
                "cheap_score": "cheap_hidden_score",
                "expensive_score": "expensive_hidden_score",
            }
        )
        if "cheap_visible_score" not in raw.columns:
            raw["cheap_visible_score"] = raw["cheap_hidden_score"]
    df = normalize_costs(raw)
    df["cheap_score"] = df["cheap_hidden_score"]
    df["expensive_score"] = df["expensive_hidden_score"]
    return df


def summarize_routing_opportunity(df: pd.DataFrame) -> dict:
    """Break down tasks by cheap/expensive score relationship and error types."""
    cheap = df["cheap_hidden_score"].astype(float)
    expensive = df["expensive_hidden_score"].astype(float)
    ties = (cheap == expensive).sum()
    expensive_wins = ((expensive > cheap) & (cheap < 1.0)).sum()
    borderline = int(borderline_task_mask(df).sum())
    visible_fail = (df["cheap_visible_score"].astype(float) < 1.0).sum()

    error_breakdown: dict[str, int] = {}
    if "visible_error" in df.columns:
        mask = borderline_task_mask(df)
        for err, count in df.loc[mask, "visible_error"].fillna("none").value_counts().items():
            error_breakdown[str(err)] = int(count)

    return {
        "n_tasks": int(len(df)),
        "ties": int(ties),
        "expensive_strictly_wins": int(expensive_wins),
        "visible_fail": int(visible_fail),
        "borderline_visible_pass_hidden_fail": borderline,
        "borderline_error_types": error_breakdown,
    }


def evaluate_borderline_subset(
    df: pd.DataFrame,
    *,
    lam: float,
    train_split: str = "train",
    calibration_splits: tuple[str, ...] = ("validation", "prompt"),
) -> list[dict]:
    """Compare policies on the borderline subset only."""
    mask = borderline_task_mask(df)
    subset = df.loc[mask].copy()
    if subset.empty:
        return []

    train_df = df[df["split"] == train_split]
    calibration_df = df[df["split"].isin(calibration_splits)]
    records: list[dict] = []

    cascade = apply_cheap_then_escalate(subset)
    records.append(
        {
            "policy": "cheap_then_escalate",
            "subset": "borderline",
            "lambda": lam,
            **evaluate_policy(cascade, lam),
        }
    )

    if len(train_df) > 0 and len(calibration_df) > 0:
        clf, scaler, threshold = fit_routellm_analog_logistic(
            train_df,
            calibration_df,
            lam=lam,
        )
        routed = apply_routellm_analog_logistic(subset, clf, scaler, threshold)
        records.append(
            {
                "policy": "routellm_analog_logistic",
                "subset": "borderline",
                "lambda": lam,
                **evaluate_policy(routed, lam),
            }
        )

        subset_probs = clf.predict_proba(scaler.transform(build_prompt_feature_matrix(subset)))[:, 1]
        hybrid = apply_hybrid_verifier_learned(subset, subset_probs, threshold=threshold)
        records.append(
            {
                "policy": "hybrid_verifier_learned",
                "subset": "borderline",
                "lambda": lam,
                **evaluate_policy(hybrid, lam),
            }
        )

        oracle_actions = subset.apply(lambda r: oracle_action(r, lam), axis=1)
        oracle_pol = subset.copy()
        oracle_pol["action"] = oracle_actions
        oracle_pol["score"] = np.where(
            oracle_actions == 1,
            oracle_pol["expensive_hidden_score"],
            oracle_pol["cheap_hidden_score"],
        )
        oracle_pol["cost_norm"] = np.where(
            oracle_actions == 1,
            oracle_pol["cheap_cost_norm"] + oracle_pol["expensive_cost_norm"],
            oracle_pol["cheap_cost_norm"],
        )
        records.append(
            {
                "policy": "oracle_sequential",
                "subset": "borderline",
                "lambda": lam,
                **evaluate_policy(oracle_pol, lam),
            }
        )

    return records


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, default=DATA_DIR / "mbpp_visible_hidden_qwen.csv")
    p.add_argument("--fallback-input", type=Path, default=DATA_DIR / "mbpp_routing_qwen.csv")
    p.add_argument("--cheap-arm", choices=("7b", "9b"), default="7b")
    p.add_argument("--lambda", type=float, default=0.125, dest="lam")
    p.add_argument("--out-json", type=Path, default=RESULTS_DIR / "error_type_routing_analysis.json")
    p.add_argument(
        "--out-table",
        type=Path,
        default=FINAL_TABLES_DIR / "borderline_routing_analysis.csv",
    )
    args = p.parse_args()

    input_path = args.input if args.input.exists() else args.fallback_input
    if not input_path.exists():
        fixture = PROJECT_ROOT / "tests" / "fixtures" / "mbpp_visible_hidden_fixture.csv"
        if not fixture.exists():
            raise FileNotFoundError(f"No routing CSV found at {args.input}")
        input_path = fixture
        print(f"Using fixture data: {fixture}")

    df = _prepare_df(input_path, args.cheap_arm)
    summary = summarize_routing_opportunity(df)
    borderline_records = evaluate_borderline_subset(df, lam=args.lam)
    output = {"summary": summary, "borderline_policies": borderline_records}

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_table.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(output, indent=2) + "\n")
    if borderline_records:
        pd.DataFrame(borderline_records).to_csv(args.out_table, index=False)
    print(json.dumps(summary, indent=2))
    print(f"Wrote {args.out_json}")
    if borderline_records:
        print(f"Wrote {args.out_table}")


if __name__ == "__main__":
    main()
