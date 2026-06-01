"""Reward-aware calibration and evaluation for binary semantic routers."""

from __future__ import annotations

import numpy as np


def calibrate_threshold(rows: list[dict], probability: np.ndarray) -> tuple[float, float]:
    """Choose the escalation threshold with maximum validation reward."""
    candidates = np.unique(np.concatenate(([0.0, 1.0], probability)))
    choices = np.column_stack(
        [
            np.array([row["accept_reward"] for row in rows], dtype=float),
            np.array([row["escalate_reward"] for row in rows], dtype=float),
        ]
    )
    best = max(
        (
            float(
                choices[
                    np.arange(len(rows)),
                    (probability >= threshold).astype(int),
                ].mean()
            ),
            float(threshold),
        )
        for threshold in candidates
    )
    return best[1], best[0]


def evaluate_rows(
    rows: list[dict],
    probability: np.ndarray,
    threshold: float,
) -> tuple[dict[str, float], list[dict]]:
    """Apply a calibrated escalation threshold and report held-out rewards."""
    actions = (probability >= threshold).astype(int)
    rewards = np.array(
        [
            row["escalate_reward"] if action else row["accept_reward"]
            for row, action in zip(rows, actions, strict=True)
        ],
        dtype=float,
    )
    scores = np.array(
        [
            row["escalate_score"] if action else row["accept_score"]
            for row, action in zip(rows, actions, strict=True)
        ],
        dtype=float,
    )
    costs = np.array(
        [
            row["escalate_cost_norm"] if action else row["accept_cost_norm"]
            for row, action in zip(rows, actions, strict=True)
        ],
        dtype=float,
    )
    oracle = np.array(
        [max(row["accept_reward"], row["escalate_reward"]) for row in rows],
        dtype=float,
    )
    predictions = [
        {
            "task_id": row["task_id"],
            "action": int(action),
            "escalate_probability": float(prob),
            "score": float(score),
            "cost_norm": float(cost),
            "reward": float(reward),
            "regret_to_oracle": float(best - reward),
        }
        for row, action, prob, score, cost, reward, best in zip(
            rows, actions, probability, scores, costs, rewards, oracle, strict=True
        )
    ]
    return {
        "avg_score": float(scores.mean()),
        "pass_all_rate": float((scores >= 1.0 - 1e-9).mean()),
        "avg_cost_norm": float(costs.mean()),
        "avg_reward": float(rewards.mean()),
        "regret_to_oracle": float((oracle - rewards).mean()),
        "escalation_rate": float(actions.mean()),
    }, predictions
