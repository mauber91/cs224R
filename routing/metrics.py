"""Metrics and cost normalization for routing experiments."""

from __future__ import annotations

import numpy as np
import pandas as pd

from routing.policies import ACTION_EXPENSIVE, oracle_action, reward


def normalize_costs(df: pd.DataFrame) -> pd.DataFrame:
    """Set expensive_cost_norm relative to mean expensive raw cost (mean ≈ 1)."""
    out = df.copy()
    exp_raw = out["expensive_cost_raw"].astype(float)
    cheap_raw = out["cheap_cost_raw"].astype(float)
    scale = float(exp_raw.mean()) if exp_raw.mean() > 0 else 1.0
    out["expensive_cost_norm"] = exp_raw / scale
    out["cheap_cost_norm"] = cheap_raw / scale
    return out


def oracle_reward_row(row: pd.Series, lam: float) -> float:
    rc = reward(row["cheap_score"], row["cheap_cost_norm"], lam)
    re = reward(row["expensive_score"], row["expensive_cost_norm"], lam)
    return max(rc, re)


def evaluate_policy(df: pd.DataFrame, lam: float) -> dict[str, float]:
    """df must have columns: score, cost_norm, action, cheap_*, expensive_*."""
    policy_rewards = df.apply(
        lambda r: reward(r["score"], r["cost_norm"], lam),
        axis=1,
    )
    oracle_rewards = df.apply(lambda r: oracle_reward_row(r, lam), axis=1)
    return {
        "pass_rate": float(df["score"].mean()),
        "avg_cost_norm": float(df["cost_norm"].mean()),
        "avg_reward": float(policy_rewards.mean()),
        "expensive_call_rate": float((df["action"] == ACTION_EXPENSIVE).mean()),
        "regret_to_oracle": float((oracle_rewards - policy_rewards).mean()),
    }


def oracle_metrics(df: pd.DataFrame, lam: float) -> dict[str, float]:
    actions = df.apply(lambda r: oracle_action(r, lam), axis=1)
    scores = np.where(
        actions == ACTION_EXPENSIVE,
        df["expensive_score"],
        df["cheap_score"],
    )
    costs = np.where(
        actions == ACTION_EXPENSIVE,
        df["expensive_cost_norm"],
        df["cheap_cost_norm"],
    )
    rewards = [
        reward(s, c, lam) for s, c in zip(scores, costs, strict=True)
    ]
    return {
        "pass_rate": float(np.mean(scores)),
        "avg_cost_norm": float(np.mean(costs)),
        "avg_reward": float(np.mean(rewards)),
        "expensive_call_rate": float(np.mean(actions == ACTION_EXPENSIVE)),
        "regret_to_oracle": 0.0,
    }
