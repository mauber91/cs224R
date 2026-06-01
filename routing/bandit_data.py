"""Logged contextual-bandit tensors for student-authored RL training."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from routing.router_features import build_prompt_feature_matrix


@dataclass(frozen=True)
class BinaryLoggedBandit:
    """
    One-step logged outcomes for binary routing.

    ``rewards[i, a]`` is observable offline because collection executed both
    frozen generation arms for every task. REINFORCE training should sample an
    action from the policy and index this reward matrix.
    """

    task_ids: np.ndarray
    contexts: np.ndarray
    scores: np.ndarray
    costs: np.ndarray
    rewards: np.ndarray


def build_binary_logged_bandit(df: pd.DataFrame, lam: float) -> BinaryLoggedBandit:
    """Convert normalized binary routing rows into contextual-bandit arrays."""
    scores = np.column_stack(
        [
            df["cheap_score"].to_numpy(dtype=float),
            df["expensive_score"].to_numpy(dtype=float),
        ]
    )
    costs = np.column_stack(
        [
            df["cheap_cost_norm"].to_numpy(dtype=float),
            df["expensive_cost_norm"].to_numpy(dtype=float),
        ]
    )
    return BinaryLoggedBandit(
        task_ids=df["task_id"].to_numpy(dtype=int),
        contexts=build_prompt_feature_matrix(df),
        scores=scores,
        costs=costs,
        rewards=scores - lam * costs,
    )

