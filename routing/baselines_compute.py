"""Compute baseline / oracle metrics at a given λ grid (no model calls)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from routing.metrics import evaluate_policy, normalize_costs, oracle_metrics
from routing.policies import (
    always_cheap,
    always_expensive,
    apply_policy,
    oracle_chooser,
    prompt_length_heuristic,
    random_matched_rate,
)

# Readable λ sweep for explainer figures (0–2 only; λ≥2 collapses to always-cheap).
EXPLAINER_LAMBDA_VALUES: tuple[float, ...] = (
    0.0,
    0.05,
    0.1,
    0.2,
    0.35,
    0.5,
    0.75,
    1.0,
    1.5,
    2.0,
)

EXPLAINER_SPOTLIGHT_LAMBDAS: tuple[float, ...] = (0.0, 0.2, 0.5, 1.0, 1.5, 2.0)


def compute_baselines_df(
    df: pd.DataFrame,
    lambda_values: tuple[float, ...],
    *,
    seed: int = 42,
) -> pd.DataFrame:
    """Build baselines table for policies × λ from a normalized routing dataframe."""
    median_len = float(df["prompt"].str.len().median())
    rng = np.random.default_rng(seed)
    records: list[dict] = []

    for lam in lambda_values:
        om = oracle_metrics(df, lam)
        records.append({"policy": "oracle", "lambda": lam, **om})

        for name, chooser in [
            ("always_cheap", always_cheap),
            ("always_expensive", always_expensive),
        ]:
            pol_df = apply_policy(df, chooser)
            records.append({"policy": name, "lambda": lam, **evaluate_policy(pol_df, lam)})

        oracle_rate = om["expensive_call_rate"]
        pol_df = apply_policy(
            df,
            lambda row, rate=oracle_rate: random_matched_rate(row, rate, rng),
        )
        records.append(
            {"policy": "random_matched", "lambda": lam, **evaluate_policy(pol_df, lam)}
        )

        pol_df = apply_policy(
            df,
            lambda row, med=median_len: prompt_length_heuristic(row, med),
        )
        records.append(
            {
                "policy": "prompt_length_heuristic",
                "lambda": lam,
                **evaluate_policy(pol_df, lam),
            }
        )

    return pd.DataFrame(records)


def filter_baselines_lambdas(
    baselines: pd.DataFrame,
    lambda_values: tuple[float, ...],
) -> pd.DataFrame:
    """Keep rows whose λ is in ``lambda_values`` (float-safe)."""
    wanted = set(lambda_values)
    mask = baselines["lambda"].apply(lambda x: any(np.isclose(x, w) for w in wanted))
    return baselines.loc[mask].copy()
