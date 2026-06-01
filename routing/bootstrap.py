"""Paired-bootstrap confidence intervals for routing-policy metrics."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd


DEFAULT_METRICS: tuple[str, ...] = (
    "pass_rate",
    "avg_cost_norm",
    "avg_reward",
    "expensive_call_rate",
    "regret_to_oracle",
)


def paired_bootstrap_policy_metrics(
    df: pd.DataFrame,
    lam: float,
    *,
    n_resamples: int = 2000,
    seed: int = 0,
    confidence: float = 0.95,
    metrics: Iterable[str] = DEFAULT_METRICS,
) -> dict[str, float]:
    """
    Compute paired-bootstrap CIs over tasks for one already-applied policy.

    ``df`` must contain the selected ``score``, ``cost_norm``, and ``action``
    columns plus both arms' scores and costs for regret-to-oracle.
    """
    if n_resamples <= 0:
        raise ValueError(f"n_resamples must be positive, got {n_resamples}")
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")
    if df.empty:
        raise ValueError("cannot bootstrap an empty dataframe")

    score = df["score"].to_numpy(dtype=float)
    cost = df["cost_norm"].to_numpy(dtype=float)
    action = df["action"].to_numpy(dtype=int)
    policy_reward = score - lam * cost
    cheap_reward = (
        df["cheap_score"].to_numpy(dtype=float)
        - lam * df["cheap_cost_norm"].to_numpy(dtype=float)
    )
    expensive_reward = (
        df["expensive_score"].to_numpy(dtype=float)
        - lam * df["expensive_cost_norm"].to_numpy(dtype=float)
    )
    regret = np.maximum(cheap_reward, expensive_reward) - policy_reward

    per_task = {
        "pass_rate": score,
        "avg_cost_norm": cost,
        "avg_reward": policy_reward,
        "expensive_call_rate": (action == 1).astype(float),
        "regret_to_oracle": regret,
    }

    requested = tuple(metrics)
    unknown = sorted(set(requested) - set(per_task))
    if unknown:
        raise ValueError(f"unknown metrics: {unknown}")

    rng = np.random.default_rng(seed)
    samples = rng.integers(0, len(df), size=(n_resamples, len(df)))
    alpha = (1.0 - confidence) / 2.0
    result: dict[str, float] = {}
    for metric in requested:
        means = per_task[metric][samples].mean(axis=1)
        result[f"{metric}_ci_low"] = float(np.quantile(means, alpha))
        result[f"{metric}_ci_high"] = float(np.quantile(means, 1.0 - alpha))
    return result

