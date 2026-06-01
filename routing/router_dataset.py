"""Build leakage-safe supervised examples for compact semantic routers."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pandas as pd


def prompt_binary_example(row: pd.Series, lam: float) -> dict[str, Any]:
    """Label a pre-generation local-7B vs API routing decision."""
    cheap_reward = float(row["cheap_score"]) - lam * float(row["cheap_cost_norm"])
    escalate_reward = float(row["expensive_score"]) - lam * float(
        row["expensive_cost_norm"]
    )
    return _example(
        row,
        lam,
        text=f"[task]\n{row['prompt']}",
        accept_score=float(row["cheap_score"]),
        escalate_score=float(row["expensive_score"]),
        accept_cost_norm=float(row["cheap_cost_norm"]),
        escalate_cost_norm=float(row["expensive_cost_norm"]),
        accept_reward=cheap_reward,
        escalate_reward=escalate_reward,
    )


def verifier_binary_example(row: pd.Series, lam: float) -> dict[str, Any]:
    """Label accept-vs-escalate after local generation and visible verification."""
    cheap_cost = float(row["cheap_cost_norm"])
    accept_reward = float(row["cheap_hidden_score"]) - lam * cheap_cost
    escalate_reward = float(row["expensive_hidden_score"]) - lam * (
        cheap_cost + float(row["expensive_cost_norm"])
    )
    text = "\n".join(
        [
            "[task]",
            str(row["prompt"]),
            "[cheap candidate]",
            _clean(row.get("cheap_code")),
            "[visible verifier]",
            f"score: {float(row['cheap_visible_score']):.6f}",
            f"error: {_clean(row.get('cheap_visible_error'))}",
            f"latency_s: {float(row.get('cheap_latency', 0.0) or 0.0):.6f}",
        ]
    )
    return _example(
        row,
        lam,
        text=text,
        accept_score=float(row["cheap_hidden_score"]),
        escalate_score=float(row["expensive_hidden_score"]),
        accept_cost_norm=cheap_cost,
        escalate_cost_norm=cheap_cost + float(row["expensive_cost_norm"]),
        accept_reward=accept_reward,
        escalate_reward=escalate_reward,
    )


def build_router_examples(
    df: pd.DataFrame,
    lam: float,
    *,
    mode: str,
) -> list[dict[str, Any]]:
    """Convert logged rows to supervised examples for one decision setting."""
    builders: dict[str, Callable[[pd.Series, float], dict[str, Any]]] = {
        "prompt-binary": prompt_binary_example,
        "verifier-binary": verifier_binary_example,
    }
    try:
        builder = builders[mode]
    except KeyError as exc:
        raise ValueError(f"unknown router dataset mode: {mode!r}") from exc
    return [builder(row, lam) for _, row in df.iterrows()]


def _example(
    row: pd.Series,
    lam: float,
    *,
    text: str,
    accept_score: float,
    escalate_score: float,
    accept_cost_norm: float,
    escalate_cost_norm: float,
    accept_reward: float,
    escalate_reward: float,
) -> dict[str, Any]:
    return {
        "task_id": int(row["task_id"]),
        "split": str(row["split"]),
        "lambda": float(lam),
        "text": text,
        "label": int(escalate_reward > accept_reward),
        "accept_score": accept_score,
        "escalate_score": escalate_score,
        "accept_cost_norm": accept_cost_norm,
        "escalate_cost_norm": escalate_cost_norm,
        "accept_reward": accept_reward,
        "escalate_reward": escalate_reward,
    }


def _clean(value: Any) -> str:
    if value is None or pd.isna(value):
        return ""
    return str(value)
