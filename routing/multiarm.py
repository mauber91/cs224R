"""Multi-arm policy analysis over logged routing outcomes."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd


def arm_matrices(
    df: pd.DataFrame,
    arms: Mapping[str, tuple[str, str]],
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Return stable arm names plus task-by-arm score and cost matrices."""
    if not arms:
        raise ValueError("at least one arm is required")
    if df.empty:
        raise ValueError("cannot evaluate an empty dataframe")
    names = list(arms)
    scores = np.column_stack(
        [df[score_col].to_numpy(dtype=float) for score_col, _ in arms.values()]
    )
    costs = np.column_stack(
        [df[cost_col].to_numpy(dtype=float) for _, cost_col in arms.values()]
    )
    return names, scores, costs


def oracle_actions(
    df: pd.DataFrame,
    arms: Mapping[str, tuple[str, str]],
    lam: float,
) -> np.ndarray:
    """Select the highest hindsight reward arm for each logged task."""
    _, scores, costs = arm_matrices(df, arms)
    return (scores - lam * costs).argmax(axis=1)


def evaluate_multiarm_actions(
    df: pd.DataFrame,
    arms: Mapping[str, tuple[str, str]],
    lam: float,
    actions: np.ndarray,
    *,
    n_resamples: int = 2000,
    seed: int = 0,
    confidence: float = 0.95,
) -> dict[str, float]:
    """Evaluate one action per logged task and bootstrap task-level metrics."""
    names, scores, costs = arm_matrices(df, arms)
    actions = np.asarray(actions, dtype=int)
    if actions.shape != (len(df),):
        raise ValueError(f"actions must have shape {(len(df),)}, got {actions.shape}")
    if (actions < 0).any() or (actions >= len(names)).any():
        raise ValueError("actions contain an invalid arm index")
    if n_resamples <= 0:
        raise ValueError(f"n_resamples must be positive, got {n_resamples}")
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")

    rewards = scores - lam * costs
    rows = np.arange(len(df))
    chosen_score = scores[rows, actions]
    chosen_cost = costs[rows, actions]
    chosen_reward = rewards[rows, actions]
    regret = rewards.max(axis=1) - chosen_reward

    result = {
        "lambda": float(lam),
        "pass_rate": float(chosen_score.mean()),
        "avg_cost_norm": float(chosen_cost.mean()),
        "avg_reward": float(chosen_reward.mean()),
        "regret_to_oracle": float(regret.mean()),
    }
    for index, name in enumerate(names):
        result[f"select_rate_{name}"] = float((actions == index).mean())

    rng = np.random.default_rng(seed)
    samples = rng.integers(0, len(df), size=(n_resamples, len(df)))
    alpha = (1.0 - confidence) / 2.0
    for metric, values in {
        "pass_rate": chosen_score,
        "avg_cost_norm": chosen_cost,
        "avg_reward": chosen_reward,
        "regret_to_oracle": regret,
    }.items():
        means = values[samples].mean(axis=1)
        result[f"{metric}_ci_low"] = float(np.quantile(means, alpha))
        result[f"{metric}_ci_high"] = float(np.quantile(means, 1.0 - alpha))
    return result


def evaluate_multiarm_oracle(
    df: pd.DataFrame,
    arms: Mapping[str, tuple[str, str]],
    lam: float,
    *,
    n_resamples: int = 2000,
    seed: int = 0,
    confidence: float = 0.95,
) -> dict[str, float]:
    """
    Evaluate a hindsight oracle over arbitrary logged arms.

    ``arms`` maps display name to ``(score_column, normalized_cost_column)``.
    """
    return evaluate_multiarm_actions(
        df,
        arms,
        lam,
        oracle_actions(df, arms, lam),
        n_resamples=n_resamples,
        seed=seed,
        confidence=confidence,
    )
