#!/usr/bin/env python3
"""Train a small neural oracle-imitation router over cached binary outcomes."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn

from routing.bootstrap import paired_bootstrap_policy_metrics
from routing.config import load_config, load_env
from routing.metrics import evaluate_policy, normalize_costs
from routing.policies import apply_policy, oracle_action
from routing.router_features import build_prompt_feature_matrix
from routing.routing_csv import prepare_binary_routing_df
from routing.supervised import apply_probability_policy, choose_reward_threshold

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"


class PromptMLPRouter(nn.Module):
    """Small baseline network; transformer routers can reuse its data contract."""

    def __init__(self, n_features: int, hidden_dim: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(n_features, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x).squeeze(-1)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, default=DATA_DIR / "mbpp_routing_qwen.csv")
    p.add_argument("--output", type=Path, default=RESULTS_DIR / "supervised_mlp_router.csv")
    p.add_argument("--cheap-arm", choices=("7b", "9b"), default="7b")
    p.add_argument("--hidden-dim", type=int, default=32)
    p.add_argument("--epochs", type=int, default=400)
    p.add_argument("--learning-rate", type=float, default=1e-2)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--bootstrap-resamples", type=int, default=2000)
    args = p.parse_args()

    load_env()
    cfg = load_config(require_openrouter=False)
    raw = pd.read_csv(args.input)
    if "cheap_score" not in raw.columns:
        raw = prepare_binary_routing_df(raw, cheap_arm=args.cheap_arm)
    df = normalize_costs(raw)

    train = df[df["split"] == "train"]
    calibration = df[df["split"].isin({"validation", "prompt"})]
    test = df[df["split"] == "test"]

    scaler = StandardScaler()
    x_train = scaler.fit_transform(build_prompt_feature_matrix(train))
    x_calibration = scaler.transform(build_prompt_feature_matrix(calibration))
    x_test = scaler.transform(build_prompt_feature_matrix(test))

    records = []
    for lam in cfg.lambda_values:
        y_train = train.apply(lambda row: oracle_action(row, lam), axis=1).to_numpy()
        for seed in args.seeds:
            record = fit_one(
                train=train,
                calibration=calibration,
                test=test,
                x_train=x_train,
                x_calibration=x_calibration,
                x_test=x_test,
                y_train=y_train,
                lam=lam,
                seed=seed,
                hidden_dim=args.hidden_dim,
                epochs=args.epochs,
                learning_rate=args.learning_rate,
                bootstrap_resamples=args.bootstrap_resamples,
            )
            records.append(record)
            print(record)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(args.output, index=False)
    print(f"Wrote {args.output}")


def fit_one(
    *,
    train: pd.DataFrame,
    calibration: pd.DataFrame,
    test: pd.DataFrame,
    x_train: np.ndarray,
    x_calibration: np.ndarray,
    x_test: np.ndarray,
    y_train: np.ndarray,
    lam: float,
    seed: int,
    hidden_dim: int,
    epochs: int,
    learning_rate: float,
    bootstrap_resamples: int,
) -> dict:
    """Train and evaluate one supervised neural-router seed."""
    if len(np.unique(y_train)) < 2:
        action = int(y_train[0])
        applied = apply_policy(test, lambda _: action)
        return summarize(
            applied,
            lam=lam,
            seed=seed,
            threshold=None,
            calibration_reward=None,
            bootstrap_resamples=bootstrap_resamples,
        )

    torch.manual_seed(seed)
    model = PromptMLPRouter(x_train.shape[1], hidden_dim)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    x = torch.tensor(x_train, dtype=torch.float32)
    y = torch.tensor(y_train, dtype=torch.float32)
    n_positive = float(y.sum().item())
    pos_weight = torch.tensor((len(y_train) - n_positive) / n_positive)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        calibration_probability = torch.sigmoid(
            model(torch.tensor(x_calibration, dtype=torch.float32))
        ).numpy()
        test_probability = torch.sigmoid(
            model(torch.tensor(x_test, dtype=torch.float32))
        ).numpy()
    threshold, calibration_reward = choose_reward_threshold(
        calibration,
        calibration_probability,
        lam,
    )
    applied = apply_probability_policy(test, test_probability, threshold)
    return summarize(
        applied,
        lam=lam,
        seed=seed,
        threshold=threshold,
        calibration_reward=calibration_reward,
        bootstrap_resamples=bootstrap_resamples,
    )


def summarize(
    applied: pd.DataFrame,
    *,
    lam: float,
    seed: int,
    threshold: float | None,
    calibration_reward: float | None,
    bootstrap_resamples: int,
) -> dict:
    return {
        "policy": "supervised_mlp_router",
        "lambda": lam,
        "seed": seed,
        "threshold": threshold,
        "calibration_reward": calibration_reward,
        **evaluate_policy(applied, lam),
        **paired_bootstrap_policy_metrics(
            applied,
            lam,
            n_resamples=bootstrap_resamples,
            seed=seed,
        ),
    }


if __name__ == "__main__":
    main()

