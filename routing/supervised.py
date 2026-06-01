"""Shared helpers for supervised oracle-imitation routing."""

from __future__ import annotations

import numpy as np
import pandas as pd

from routing.metrics import evaluate_policy
from routing.policies import apply_policy


def apply_probability_policy(
    df: pd.DataFrame,
    expensive_probability: np.ndarray,
    threshold: float,
) -> pd.DataFrame:
    """Apply binary escalation probabilities to logged outcomes."""
    predictions = iter((expensive_probability >= threshold).astype(int).tolist())
    return apply_policy(df, lambda _: int(next(predictions)))


def choose_reward_threshold(
    calibration_df: pd.DataFrame,
    expensive_probability: np.ndarray,
    lam: float,
) -> tuple[float, float]:
    """Choose the escalation threshold that maximizes validation reward."""
    candidates = np.unique(np.concatenate(([0.0], expensive_probability, [1.0])))
    best_threshold = 1.0
    best_reward = float("-inf")
    for threshold in candidates:
        applied = apply_probability_policy(
            calibration_df,
            expensive_probability,
            float(threshold),
        )
        reward_value = evaluate_policy(applied, lam)["avg_reward"]
        if reward_value > best_reward:
            best_threshold = float(threshold)
            best_reward = float(reward_value)
    return best_threshold, best_reward

