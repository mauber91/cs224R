#!/usr/bin/env python3
"""Train logistic-regression oracle-imitation router across the lambda grid."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from routing.bootstrap import paired_bootstrap_policy_metrics
from routing.config import load_config, load_env
from routing.metrics import evaluate_policy, normalize_costs
from routing.policies import apply_policy
from routing.policies import oracle_action as _oracle_action
from routing.router_features import build_prompt_feature_matrix
from routing.routing_csv import prepare_binary_routing_df
from routing.supervised import apply_probability_policy, choose_reward_threshold

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--input",
        type=Path,
        default=PROJECT_ROOT / "data" / "mbpp_routing_qwen.csv",
    )
    p.add_argument("--lambda", type=float, default=None, dest="lam")
    p.add_argument("--cheap-arm", choices=("7b", "9b"), default="7b")
    p.add_argument("--bootstrap-resamples", type=int, default=2000)
    p.add_argument("--bootstrap-seed", type=int, default=0)
    p.add_argument(
        "--output",
        type=Path,
        default=RESULTS_DIR / "supervised_router.csv",
    )
    args = p.parse_args()

    load_env()
    cfg = load_config(require_openrouter=False)
    raw = pd.read_csv(args.input)
    if "cheap_score" not in raw.columns:
        raw = prepare_binary_routing_df(raw, cheap_arm=args.cheap_arm)
    df = normalize_costs(raw)

    train_df = df[df["split"] == "train"]
    calibration_df = df[df["split"].isin({"validation", "prompt"})]
    test_df = df[df["split"] == "test"]
    X_train = build_prompt_feature_matrix(train_df)
    X_test = build_prompt_feature_matrix(test_df)
    X_calibration = build_prompt_feature_matrix(calibration_df)

    lambda_values = (args.lam,) if args.lam is not None else cfg.lambda_values
    records: list[dict] = []
    for lam in lambda_values:
        row = train_and_evaluate(
            train_df=train_df,
            test_df=test_df,
            calibration_df=calibration_df,
            X_train=X_train,
            X_test=X_test,
            X_calibration=X_calibration,
            lam=lam,
            bootstrap_resamples=args.bootstrap_resamples,
            bootstrap_seed=args.bootstrap_seed,
        )
        records.append(row)
        print(f"supervised_router @ lambda={lam}: {row}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(args.output, index=False)
    print(f"Wrote {args.output}")


def train_and_evaluate(
    *,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    calibration_df: pd.DataFrame,
    X_train: np.ndarray,
    X_test: np.ndarray,
    X_calibration: np.ndarray,
    lam: float,
    bootstrap_resamples: int,
    bootstrap_seed: int,
) -> dict:
    """Fit one logistic oracle imitator and evaluate it on the held-out split."""
    y_train = train_df.apply(lambda r: _oracle_action(r, lam), axis=1).to_numpy()
    if len(np.unique(y_train)) < 2:
        action = int(y_train[0])
        pol_df = apply_policy(test_df, lambda _: action)
        return {
            "policy": "supervised_router",
            "lambda": lam,
            "train_expensive_rate": float(y_train.mean()),
            "constant_action": action,
            "threshold": None,
            "calibration_reward": None,
            **evaluate_policy(pol_df, lam),
            **paired_bootstrap_policy_metrics(
                pol_df,
                lam,
                n_resamples=bootstrap_resamples,
                seed=bootstrap_seed,
            ),
        }

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    clf = LogisticRegression(max_iter=1000, class_weight="balanced")
    clf.fit(X_train_s, y_train)

    calibration_prob = clf.predict_proba(scaler.transform(X_calibration))[:, 1]
    threshold, calibration_reward = choose_reward_threshold(
        calibration_df,
        calibration_prob,
        lam,
    )
    test_prob = clf.predict_proba(scaler.transform(X_test))[:, 1]
    pol_df = apply_probability_policy(test_df, test_prob, threshold)
    return {
        "policy": "supervised_router",
        "lambda": lam,
        "train_expensive_rate": float(y_train.mean()),
        "constant_action": None,
        "threshold": threshold,
        "calibration_reward": calibration_reward,
        **evaluate_policy(pol_df, lam),
        **paired_bootstrap_policy_metrics(
            pol_df,
            lam,
            n_resamples=bootstrap_resamples,
            seed=bootstrap_seed,
        ),
    }


if __name__ == "__main__":
    main()
