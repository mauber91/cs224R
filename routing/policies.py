"""Routing baselines and oracle policy over logged outcomes."""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

ACTION_CHEAP = 0
ACTION_EXPENSIVE = 1


def reward(score: float, cost_norm: float, lam: float) -> float:
    return float(score) - lam * float(cost_norm)


def oracle_action(row: pd.Series, lam: float) -> int:
    r_cheap = reward(row["cheap_score"], row["cheap_cost_norm"], lam)
    r_exp = reward(row["expensive_score"], row["expensive_cost_norm"], lam)
    return ACTION_EXPENSIVE if r_exp > r_cheap else ACTION_CHEAP


def apply_policy(
    df: pd.DataFrame,
    choose_action: Callable[[pd.Series], int],
) -> pd.DataFrame:
    out = df.copy()
    actions = out.apply(choose_action, axis=1)
    out["action"] = actions
    out["score"] = np.where(
        actions == ACTION_EXPENSIVE,
        out["expensive_score"],
        out["cheap_score"],
    )
    out["cost_norm"] = np.where(
        actions == ACTION_EXPENSIVE,
        out["expensive_cost_norm"],
        out["cheap_cost_norm"],
    )
    return out


def apply_cheap_then_escalate(
    df: pd.DataFrame,
    *,
    visible_score_col: str = "cheap_visible_score",
    min_visible_score: float = 1.0,
    score_suffix: str = "hidden_score",
) -> pd.DataFrame:
    """
    Run cheap first, then add the expensive arm iff the cheap verifier fails.

    Unlike ``apply_policy``, escalation pays for both generations because this
    is a sequential cascade rather than a prompt-only model choice.
    """
    out = df.copy()
    actions = (out[visible_score_col].astype(float) < min_visible_score).astype(int)
    cheap_score_col = f"cheap_{score_suffix}"
    expensive_score_col = f"expensive_{score_suffix}"
    out["action"] = actions
    out["score"] = np.where(
        actions == ACTION_EXPENSIVE,
        out[expensive_score_col],
        out[cheap_score_col],
    )
    out["cost_norm"] = out["cheap_cost_norm"] + np.where(
        actions == ACTION_EXPENSIVE,
        out["expensive_cost_norm"],
        0.0,
    )
    return out


def always_cheap(_: pd.Series) -> int:
    return ACTION_CHEAP


def always_expensive(_: pd.Series) -> int:
    return ACTION_EXPENSIVE


def prompt_length_heuristic(row: pd.Series, median_len: float) -> int:
    return ACTION_EXPENSIVE if len(str(row["prompt"])) > median_len else ACTION_CHEAP


def random_matched_rate(row: pd.Series, p_expensive: float, rng: np.random.Generator) -> int:
    return ACTION_EXPENSIVE if rng.random() < p_expensive else ACTION_CHEAP


def oracle_chooser(lam: float) -> Callable[[pd.Series], int]:
    return lambda row: oracle_action(row, lam)
