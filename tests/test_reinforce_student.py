"""Behavioral regression tests for the student-authored REINFORCE router."""

from __future__ import annotations

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import unittest

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SPEC = spec_from_file_location(
    "reinforce_router_student",
    PROJECT_ROOT / "scripts" / "10_reinforce_router_student.py",
)
assert SPEC is not None and SPEC.loader is not None
reinforce = module_from_spec(SPEC)
SPEC.loader.exec_module(reinforce)


class ReinforceStudentTests(unittest.TestCase):
    def test_preferred_expensive_action_is_selected_after_training(self) -> None:
        record = self._fit_synthetic(cheap_reward=0.0, expensive_reward=1.0)

        self.assertEqual(record["expensive_call_rate"], 1.0)
        self.assertEqual(record["avg_reward"], 1.0)

    def test_preferred_cheap_action_is_selected_after_training(self) -> None:
        record = self._fit_synthetic(cheap_reward=1.0, expensive_reward=0.0)

        self.assertEqual(record["expensive_call_rate"], 0.0)
        self.assertEqual(record["avg_reward"], 1.0)

    def test_selected_reward_lookup_uses_sampled_action(self) -> None:
        rewards = torch.tensor([[0.1, 0.9], [0.7, 0.2]])
        actions = torch.tensor([1.0, 0.0])

        selected = reinforce.select_action_rewards(rewards, actions)

        torch.testing.assert_close(selected, torch.tensor([0.9, 0.7]))

    def test_baseline_is_detached(self) -> None:
        rewards = torch.tensor([0.1, 0.9], requires_grad=True)

        baseline = reinforce.detached_batch_mean_baseline(rewards)

        self.assertFalse(baseline.requires_grad)

    def test_summary_contains_report_metrics(self) -> None:
        applied = self._frame(cheap_reward=1.0, expensive_reward=0.0, n=2)
        applied["score"] = applied["cheap_score"]
        applied["cost_norm"] = applied["cheap_cost_norm"]
        applied["action"] = 0

        record = reinforce.summarize(
            applied,
            lam=0.0,
            seed=0,
            threshold=1.0,
            calibration_reward=1.0,
            bootstrap_resamples=20,
        )

        expected = {
            "policy",
            "lambda",
            "seed",
            "threshold",
            "calibration_reward",
            "pass_rate",
            "avg_cost_norm",
            "avg_reward",
            "expensive_call_rate",
            "regret_to_oracle",
        }
        self.assertTrue(expected.issubset(record))

    def _fit_synthetic(self, *, cheap_reward: float, expensive_reward: float) -> dict:
        n = 32
        df = self._frame(cheap_reward, expensive_reward, n=n)
        contexts = np.zeros((n, 9), dtype=np.float32)
        rewards = np.array([[cheap_reward, expensive_reward]] * n, dtype=np.float32)
        return reinforce.fit_one(
            train=df,
            calibration=df,
            test=df,
            x_train=contexts,
            x_calibration=contexts,
            x_test=contexts,
            reward_matrix=rewards,
            lam=0.0,
            seed=0,
            hidden_dim=8,
            epochs=300,
            learning_rate=1e-2,
            gradient_clip=1.0,
            bootstrap_resamples=20,
        )

    @staticmethod
    def _frame(cheap_reward: float, expensive_reward: float, *, n: int) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "task_id": range(n),
                "prompt": ["x"] * n,
                "cheap_tests_total": [1] * n,
                "cheap_score": [cheap_reward] * n,
                "cheap_cost_norm": [0.0] * n,
                "expensive_score": [expensive_reward] * n,
                "expensive_cost_norm": [0.0] * n,
            }
        )


if __name__ == "__main__":
    unittest.main()
