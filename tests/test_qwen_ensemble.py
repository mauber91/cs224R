"""Unit tests for Qwen router probability ensembling."""

from __future__ import annotations

import unittest

import numpy as np

from routing.qwen_ensemble import average_escalate_probabilities
from routing.router_calibration import calibrate_threshold, evaluate_rows


class QwenEnsembleTests(unittest.TestCase):
    def test_average_escalate_probabilities(self) -> None:
        first = np.array([0.2, 0.8, 0.5], dtype=float)
        second = np.array([0.4, 0.6, 0.7], dtype=float)
        averaged = average_escalate_probabilities([first, second])
        np.testing.assert_allclose(averaged, np.array([0.3, 0.7, 0.6]))

    def test_ensemble_calibration_beats_fixed_threshold_on_validation(self) -> None:
        rows = [
            {
                "accept_reward": 0.9,
                "escalate_reward": 0.5,
                "accept_score": 0.9,
                "escalate_score": 0.5,
                "accept_cost_norm": 0.0,
                "escalate_cost_norm": 1.0,
                "task_id": 1,
            },
            {
                "accept_reward": 0.4,
                "escalate_reward": 0.95,
                "accept_score": 0.4,
                "escalate_score": 0.95,
                "accept_cost_norm": 0.0,
                "escalate_cost_norm": 1.0,
                "task_id": 2,
            },
        ]
        validation_prob = np.array([0.1, 0.9], dtype=float)
        test_prob = np.array([0.2, 0.85], dtype=float)
        threshold, _ = calibrate_threshold(rows, validation_prob)
        metrics, _ = evaluate_rows(rows, test_prob, threshold)
        self.assertGreater(metrics["avg_reward"], 0.6)
        self.assertGreaterEqual(threshold, 0.85)


if __name__ == "__main__":
    unittest.main()
