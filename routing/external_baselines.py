"""Adapted FrugalGPT- and RouteLLM-style baselines for routing comparisons."""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from routing.metrics import evaluate_policy, oracle_metrics
from routing.policies import (
    FRUGALGPT_POSTGEN_SOFT_POLICY,
    FRUGALGPT_PREGEN_POLICY,
    ROUTE_LLM_ANALOG_POLICY,
    apply_cheap_then_escalate,
    apply_frugalgpt_postgen_soft_cascade,
    apply_frugalgpt_pregen_cascade,
    apply_policy,
    oracle_action,
)
from routing.router_features import build_prompt_feature_matrix
from routing.supervised import apply_probability_policy, choose_reward_threshold

HEADLINE_LAMBDAS: tuple[float, ...] = (0.0, 0.125, 0.5)
SOFT_VISIBLE_THRESHOLDS: tuple[float, ...] = (0.5, 0.75, 1.0)


def _prepare_hidden_scores(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure oracle columns use hidden scores when visible/hidden split exists."""
    out = df.copy()
    if "cheap_hidden_score" in out.columns:
        out["cheap_score"] = out["cheap_hidden_score"]
        out["expensive_score"] = out["expensive_hidden_score"]
    return out


def fit_routellm_analog_logistic(
    train_df: pd.DataFrame,
    calibration_df: pd.DataFrame,
    *,
    lam: float,
) -> tuple[LogisticRegression, StandardScaler, float]:
    """Train a RouteLLM-analog prompt-only supervised router."""
    X_train = build_prompt_feature_matrix(train_df)
    y_train = train_df.apply(lambda r: oracle_action(r, lam), axis=1).to_numpy()
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    clf = LogisticRegression(max_iter=1000, class_weight="balanced")
    clf.fit(X_train_s, y_train)
    calibration_prob = clf.predict_proba(scaler.transform(build_prompt_feature_matrix(calibration_df)))[
        :, 1
    ]
    threshold, _ = choose_reward_threshold(calibration_df, calibration_prob, lam)
    return clf, scaler, threshold


def apply_routellm_analog_logistic(
    df: pd.DataFrame,
    clf: LogisticRegression,
    scaler: StandardScaler,
    threshold: float,
) -> pd.DataFrame:
    """Apply a fitted RouteLLM-analog prompt-only router."""
    prob = clf.predict_proba(scaler.transform(build_prompt_feature_matrix(df)))[:, 1]
    return apply_probability_policy(df, prob, threshold)


def evaluate_external_baselines_df(
    df: pd.DataFrame,
    lambda_values: Iterable[float] = HEADLINE_LAMBDAS,
    *,
    train_split: str = "train",
    calibration_splits: tuple[str, ...] = ("validation", "prompt"),
    eval_split: str = "test",
) -> pd.DataFrame:
    """Evaluate adapted external baselines on a visible/hidden routing dataframe."""
    prepared = _prepare_hidden_scores(df)
    eval_df = prepared[prepared["split"] == eval_split].copy()
    train_df = prepared[prepared["split"] == train_split].copy()
    calibration_df = prepared[prepared["split"].isin(calibration_splits)].copy()
    median_len = float(prepared["prompt"].str.len().median())
    records: list[dict] = []

    for lam in lambda_values:
        om = oracle_metrics(eval_df, lam)
        records.append({"policy": "oracle", "lambda": lam, **om})

        cascade = apply_cheap_then_escalate(eval_df)
        records.append(
            {
                "policy": "cheap_then_escalate",
                "lambda": lam,
                **evaluate_policy(cascade, lam),
            }
        )

        pregen = apply_frugalgpt_pregen_cascade(eval_df, median_len=median_len)
        records.append(
            {
                "policy": FRUGALGPT_PREGEN_POLICY,
                "lambda": lam,
                **evaluate_policy(pregen, lam),
            }
        )

        for threshold in SOFT_VISIBLE_THRESHOLDS:
            soft = apply_frugalgpt_postgen_soft_cascade(
                eval_df,
                min_visible_score=threshold,
            )
            records.append(
                {
                    "policy": f"{FRUGALGPT_POSTGEN_SOFT_POLICY}_tau{threshold:g}",
                    "lambda": lam,
                    **evaluate_policy(soft, lam),
                }
            )

        if len(train_df) > 0 and len(calibration_df) > 0 and len(np.unique(
            train_df.apply(lambda r: oracle_action(r, lam), axis=1)
        )) > 1:
            clf, scaler, threshold = fit_routellm_analog_logistic(
                train_df,
                calibration_df,
                lam=lam,
            )
            routed = apply_routellm_analog_logistic(eval_df, clf, scaler, threshold)
            records.append(
                {
                    "policy": ROUTE_LLM_ANALOG_POLICY,
                    "lambda": lam,
                    **evaluate_policy(routed, lam),
                }
            )

    return pd.DataFrame(records)


def borderline_task_mask(df: pd.DataFrame, *, min_visible_score: float = 1.0) -> pd.Series:
    """Tasks where visible tests pass but hidden tests fail (cheap-then-escalate is suboptimal)."""
    visible_pass = df["cheap_visible_score"].astype(float) >= min_visible_score
    hidden_fail = df["cheap_hidden_score"].astype(float) < 1.0
    return visible_pass & hidden_fail
