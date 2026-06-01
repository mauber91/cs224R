#!/usr/bin/env python3
"""Train a prompt-only MLP router for cached local-7B, local-9B, and API arms."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn

from routing.config import load_config, load_env
from routing.metrics import normalize_costs
from routing.multiarm import evaluate_multiarm_actions, oracle_actions
from routing.router_features import build_prompt_feature_matrix
from routing.routing_csv import prepare_binary_routing_df

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"


class MultiarmPromptMLP(nn.Module):
    def __init__(self, n_features: int, hidden_dim: int, n_arms: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(n_features, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, n_arms),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, default=DATA_DIR / "mbpp_routing_qwen.csv")
    p.add_argument(
        "--output",
        type=Path,
        default=RESULTS_DIR / "supervised_multiarm_mlp_router.csv",
    )
    p.add_argument("--hidden-dim", type=int, default=32)
    p.add_argument("--epochs", type=int, default=400)
    p.add_argument("--learning-rate", type=float, default=1e-2)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--bootstrap-resamples", type=int, default=2000)
    args = p.parse_args()

    load_env()
    cfg = load_config(require_openrouter=False)
    df = prepare_multiarm_df(pd.read_csv(args.input))
    arms = {
        "7b": ("cheap_7b_score", "cheap_7b_cost_norm"),
        "9b": ("cheap_9b_score", "cheap_9b_cost_norm"),
        "api": ("expensive_score", "expensive_cost_norm"),
    }
    train = df[df["split"] == "train"]
    test = df[df["split"] == "test"]
    scaler = StandardScaler()
    x_train = scaler.fit_transform(build_prompt_feature_matrix(train))
    x_test = scaler.transform(build_prompt_feature_matrix(test))

    records = []
    for lam in cfg.lambda_values:
        y_train = oracle_actions(train, arms, lam)
        for seed in args.seeds:
            actions = fit_predict(
                x_train=x_train,
                y_train=y_train,
                x_test=x_test,
                hidden_dim=args.hidden_dim,
                epochs=args.epochs,
                learning_rate=args.learning_rate,
                seed=seed,
                n_arms=len(arms),
            )
            record = {
                "policy": "supervised_multiarm_mlp_router",
                "seed": seed,
                **evaluate_multiarm_actions(
                    test,
                    arms,
                    lam,
                    actions,
                    n_resamples=args.bootstrap_resamples,
                    seed=seed,
                ),
            }
            records.append(record)
            print(record)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(args.output, index=False)
    print(f"Wrote {args.output}")


def prepare_multiarm_df(raw: pd.DataFrame) -> pd.DataFrame:
    """Normalize all arms against the API-arm mean token cost."""
    df = normalize_costs(prepare_binary_routing_df(raw, cheap_arm="7b"))
    scale = float(df["expensive_cost_raw"].mean()) or 1.0
    df["cheap_7b_cost_norm"] = df["cheap_7b_cost_raw"].astype(float) / scale
    df["cheap_9b_cost_norm"] = df["cheap_9b_cost_raw"].astype(float) / scale
    return df


def fit_predict(
    *,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    hidden_dim: int,
    epochs: int,
    learning_rate: float,
    seed: int,
    n_arms: int,
) -> np.ndarray:
    """Fit one oracle-imitation classifier and return held-out actions."""
    if len(np.unique(y_train)) == 1:
        return np.full(len(x_test), int(y_train[0]), dtype=int)

    torch.manual_seed(seed)
    model = MultiarmPromptMLP(x_train.shape[1], hidden_dim, n_arms)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    x = torch.tensor(x_train, dtype=torch.float32)
    y = torch.tensor(y_train, dtype=torch.long)
    counts = np.bincount(y_train, minlength=n_arms)
    weights = np.zeros(n_arms, dtype=float)
    present = counts > 0
    weights[present] = len(y_train) / (n_arms * counts[present])
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32))

    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(x_test, dtype=torch.float32))
    return logits.argmax(dim=1).numpy()


if __name__ == "__main__":
    main()
