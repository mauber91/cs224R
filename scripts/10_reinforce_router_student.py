#!/usr/bin/env python3
"""
Student-owned REINFORCE router (prompt-only, binary, one-step).

Implements the minimal REINFORCE update described in:
docs/reinforce_student_implementation_guide.md
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn

from routing.bandit_data import build_binary_logged_bandit
from routing.bootstrap import paired_bootstrap_policy_metrics
from routing.config import load_config, load_env
from routing.metrics import evaluate_policy, normalize_costs
from routing.routing_csv import prepare_binary_routing_df
from routing.supervised import apply_probability_policy, choose_reward_threshold

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"


class PromptMLPRouter(nn.Module):
    """Small baseline network; produces one Bernoulli logit per task."""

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


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, default=DATA_DIR / "mbpp_routing_qwen.csv")
    p.add_argument("--output", type=Path, default=RESULTS_DIR / "reinforce_router.csv")
    p.add_argument("--cheap-arm", choices=("7b", "9b"), default="7b")

    p.add_argument("--hidden-dim", type=int, default=32)
    p.add_argument("--epochs", type=int, default=1000)
    p.add_argument("--learning-rate", type=float, default=1e-3)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--bootstrap-resamples", type=int, default=2000)
    p.add_argument("--gradient-clip", type=float, default=1.0)
    p.add_argument(
        "--diagnostics-output",
        type=Path,
        default=RESULTS_DIR / "reinforce_router_diagnostics.csv",
    )
    p.add_argument("--diagnostics-every", type=int, default=50)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    load_env()
    cfg = load_config(require_openrouter=False)

    raw = pd.read_csv(args.input)
    if "cheap_score" not in raw.columns:
        raw = prepare_binary_routing_df(raw, cheap_arm=args.cheap_arm)
    df = normalize_costs(raw)

    train = df[df["split"] == "train"].reset_index(drop=True)
    calibration = df[df["split"].isin({"validation", "prompt"})].reset_index(drop=True)
    test = df[df["split"] == "test"].reset_index(drop=True)
    if train.empty or calibration.empty or test.empty:
        raise RuntimeError(
            f"Expected train/calibration/test splits; got "
            f"train={len(train)} calib={len(calibration)} test={len(test)}"
        )

    records: list[dict] = []
    diagnostics: list[dict] = []
    for lam in cfg.lambda_values:
        train_bandit = build_binary_logged_bandit(train, lam)
        calib_bandit = build_binary_logged_bandit(calibration, lam)
        test_bandit = build_binary_logged_bandit(test, lam)

        scaler = StandardScaler()
        x_train_np = scaler.fit_transform(train_bandit.contexts)
        x_calib_np = scaler.transform(calib_bandit.contexts)
        x_test_np = scaler.transform(test_bandit.contexts)

        reward_matrix_np = train_bandit.rewards.astype(np.float32)

        assert x_train_np.ndim == 2 and x_train_np.shape[1] == 9, x_train_np.shape
        assert reward_matrix_np.ndim == 2 and reward_matrix_np.shape[1] == 2, reward_matrix_np.shape

        for seed in args.seeds:
            record = fit_one(
                train=train,
                calibration=calibration,
                test=test,
                x_train=x_train_np,
                x_calibration=x_calib_np,
                x_test=x_test_np,
                reward_matrix=reward_matrix_np,
                lam=float(lam),
                seed=int(seed),
                hidden_dim=int(args.hidden_dim),
                epochs=int(args.epochs),
                learning_rate=float(args.learning_rate),
                gradient_clip=float(args.gradient_clip) if args.gradient_clip else None,
                bootstrap_resamples=int(args.bootstrap_resamples),
                diagnostics=diagnostics,
                diagnostics_every=int(args.diagnostics_every),
            )
            records.append(record)
            print(record)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(args.output, index=False)
    print(f"Wrote {args.output}")
    args.diagnostics_output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(diagnostics).to_csv(args.diagnostics_output, index=False)
    print(f"Wrote {args.diagnostics_output}")


def select_action_rewards(
    reward_matrix: torch.Tensor,
    actions: torch.Tensor,
) -> torch.Tensor:
    """Select one logged reward per sampled binary action."""
    rows = torch.arange(reward_matrix.shape[0], device=reward_matrix.device)
    return reward_matrix[rows, actions.to(dtype=torch.long)]


def detached_batch_mean_baseline(selected_rewards: torch.Tensor) -> torch.Tensor:
    """Return a variance-reduction baseline with no gradient path."""
    return selected_rewards.mean().detach()


def fit_one(
    *,
    train: pd.DataFrame,
    calibration: pd.DataFrame,
    test: pd.DataFrame,
    x_train: np.ndarray,
    x_calibration: np.ndarray,
    x_test: np.ndarray,
    reward_matrix: np.ndarray,
    lam: float,
    seed: int,
    hidden_dim: int,
    epochs: int,
    learning_rate: float,
    gradient_clip: float | None,
    bootstrap_resamples: int,
    diagnostics: list[dict] | None = None,
    diagnostics_every: int = 50,
) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x = torch.tensor(x_train, dtype=torch.float32, device=device)
    rewards = torch.tensor(reward_matrix, dtype=torch.float32, device=device)

    model = PromptMLPRouter(x.shape[1], hidden_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    # --- Student-owned REINFORCE update block (minimal, per guide) ---
    model.train()
    for epoch in range(epochs):
        logits = model(x)
        dist = torch.distributions.Bernoulli(logits=logits)
        actions = dist.sample()  # {0,1} float
        selected_rewards = select_action_rewards(rewards, actions)

        baseline = detached_batch_mean_baseline(selected_rewards)
        advantages = selected_rewards - baseline
        logp = dist.log_prob(actions)

        loss = -(advantages * logp).mean()
        optimizer.zero_grad()
        loss.backward()
        gradient_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=gradient_clip if gradient_clip is not None and gradient_clip > 0 else float("inf"),
        )
        optimizer.step()
        if diagnostics is not None and (
            epoch % diagnostics_every == 0 or epoch == epochs - 1
        ):
            diagnostics.append(
                {
                    "lambda": lam,
                    "seed": seed,
                    "epoch": epoch,
                    "mean_selected_reward": float(selected_rewards.mean().item()),
                    "baseline": float(baseline.item()),
                    "mean_advantage": float(advantages.mean().item()),
                    "mean_expensive_probability": float(dist.probs.mean().item()),
                    "sampled_expensive_rate": float(actions.mean().item()),
                    "gradient_norm": float(gradient_norm.item()),
                    "loss": float(loss.item()),
                }
            )
    # --- End REINFORCE block ---

    model.eval()
    with torch.no_grad():
        calibration_probability = torch.sigmoid(
            model(torch.tensor(x_calibration, dtype=torch.float32, device=device))
        ).cpu().numpy()
        test_probability = torch.sigmoid(
            model(torch.tensor(x_test, dtype=torch.float32, device=device))
        ).cpu().numpy()

    threshold, calibration_reward = choose_reward_threshold(
        calibration,
        calibration_probability,
        lam,
    )
    applied = apply_probability_policy(test, test_probability, threshold)
    record = summarize(
        applied,
        lam=lam,
        seed=seed,
        threshold=threshold,
        calibration_reward=calibration_reward,
        bootstrap_resamples=bootstrap_resamples,
    )
    record.update(
        {
            "train_mean_expensive_probability": probability_mean(model, x, device),
            "calibration_mean_expensive_probability": float(calibration_probability.mean()),
            "calibration_max_expensive_probability": float(calibration_probability.max()),
            "test_mean_expensive_probability": float(test_probability.mean()),
            "test_max_expensive_probability": float(test_probability.max()),
        }
    )
    return record


def probability_mean(
    model: nn.Module,
    x: torch.Tensor,
    device: torch.device,
) -> float:
    """Return mean escalation probability for one tensor of contexts."""
    with torch.no_grad():
        return float(torch.sigmoid(model(x.to(device))).mean().item())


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
        "policy": "reinforce_router",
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
