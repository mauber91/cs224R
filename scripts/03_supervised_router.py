#!/usr/bin/env python3
"""Train logistic-regression oracle-imitation router; append to baselines CSV."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from routing.config import load_config, load_env
from routing.metrics import evaluate_policy, normalize_costs
from routing.policies import ACTION_EXPENSIVE, apply_policy
from routing.policies import oracle_action as _oracle_action

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"


def extract_features(prompt: str, n_tests: int) -> np.ndarray:
    p = prompt.lower()
    sig_len = len(re.findall(r"def\s+\w+", prompt))
    return np.array(
        [
            len(prompt),
            n_tests,
            sig_len,
            int("sort" in p),
            int("list" in p),
            int("string" in p or "str" in p),
            int("recurs" in p),
            int("graph" in p or "tree" in p),
            int("math" in p or "prime" in p),
        ],
        dtype=float,
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, default=PROJECT_ROOT / "data" / "mbpp_routing_v0.csv")
    p.add_argument("--lambda", type=float, default=0.5, dest="lam")
    p.add_argument("--baselines", type=Path, default=RESULTS_DIR / "baselines.csv")
    args = p.parse_args()

    load_env()
    cfg = load_config(require_openrouter=False)
    df = normalize_costs(pd.read_csv(args.input))

    train_splits = {"train", "validation", "prompt"}
    train_df = df[df["split"].isin(train_splits)]
    test_df = df[~df["split"].isin(train_splits)]

    y_train = train_df.apply(lambda r: _oracle_action(r, args.lam), axis=1).to_numpy()
    X_train = np.vstack(
        [
            extract_features(str(r["prompt"]), int(r["cheap_tests_total"]))
            for _, r in train_df.iterrows()
        ]
    )
    X_test = np.vstack(
        [
            extract_features(str(r["prompt"]), int(r["cheap_tests_total"]))
            for _, r in test_df.iterrows()
        ]
    )

    if len(np.unique(y_train)) < 2:
        print(
            "Skip supervised router: training labels have only one class "
            f"({np.unique(y_train)}). Re-collect with real cheap/expensive models."
        )
        return

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    clf = LogisticRegression(max_iter=1000, class_weight="balanced")
    clf.fit(X_train_s, y_train)

    def chooser(row: pd.Series) -> int:
        feats = extract_features(
            str(row["prompt"]),
            int(row.get("cheap_tests_total", 3)),
        )
        feats_s = scaler.transform(feats.reshape(1, -1))
        return int(clf.predict(feats_s)[0])

    eval_df = test_df if len(test_df) > 0 else df
    pol_df = apply_policy(eval_df, chooser)
    metrics = evaluate_policy(pol_df, args.lam)
    row = {"policy": "supervised_router", "lambda": args.lam, **metrics}

    if args.baselines.exists():
        bl = pd.read_csv(args.baselines)
        bl = bl[~((bl["policy"] == "supervised_router") & (bl["lambda"] == args.lam))]
        bl = pd.concat([bl, pd.DataFrame([row])], ignore_index=True)
    else:
        bl = pd.DataFrame([row])
    bl.to_csv(args.baselines, index=False)
    print(f"Appended supervised_router @ lambda={args.lam}: {metrics}")
    print(f"Updated {args.baselines}")


if __name__ == "__main__":
    main()
