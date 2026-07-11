"""Regression tests for routing metrics and verifier-aware policies."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from routing.bandit_data import build_binary_logged_bandit
from routing.bootstrap import (
    paired_bootstrap_policy_deltas,
    paired_bootstrap_policy_metrics,
)
from routing.evaluation_protocol import stable_task_split
from routing.mbpp import MBPPTask
from routing.multiarm import evaluate_multiarm_actions, evaluate_multiarm_oracle
from routing.policies import apply_cheap_then_escalate
from routing.router_features import extract_prompt_features
from routing.router_dataset import verifier_binary_example
from routing.router_calibration import calibrate_threshold, evaluate_rows
from routing.semantic_router import predictions_to_eval_df
from routing.supervised import choose_reward_threshold
from routing.visible_eval import split_visible_hidden_tests


class VisibleHiddenSplitTests(unittest.TestCase):
    def test_reserves_at_least_one_hidden_test(self) -> None:
        task = MBPPTask(
            task_id=1,
            prompt="demo",
            code="pass",
            test_list=["assert a()", "assert b()", "assert c()"],
            test_imports=[],
            source_file="",
            split="test",
        )

        visible, hidden = split_visible_hidden_tests(task, n_visible=1)

        self.assertEqual(visible, ["assert a()"])
        self.assertEqual(hidden, ["assert b()", "assert c()"])

    def test_rejects_split_without_hidden_tests(self) -> None:
        task = MBPPTask(
            task_id=1,
            prompt="demo",
            code="pass",
            test_list=["assert a()"],
            test_imports=[],
            source_file="",
            split="test",
        )

        with self.assertRaises(ValueError):
            split_visible_hidden_tests(task, n_visible=1)


class CheapThenEscalateTests(unittest.TestCase):
    def test_escalation_pays_for_both_generations(self) -> None:
        df = pd.DataFrame(
            [
                {
                    "cheap_visible_score": 1.0,
                    "cheap_hidden_score": 0.8,
                    "expensive_hidden_score": 1.0,
                    "cheap_cost_norm": 0.1,
                    "expensive_cost_norm": 1.0,
                },
                {
                    "cheap_visible_score": 0.0,
                    "cheap_hidden_score": 0.0,
                    "expensive_hidden_score": 1.0,
                    "cheap_cost_norm": 0.1,
                    "expensive_cost_norm": 1.0,
                },
            ]
        )

        applied = apply_cheap_then_escalate(df)

        self.assertEqual(applied["action"].tolist(), [0, 1])
        self.assertEqual(applied["score"].tolist(), [0.8, 1.0])
        self.assertEqual(applied["cost_norm"].tolist(), [0.1, 1.1])


class BootstrapTests(unittest.TestCase):
    def test_constant_policy_has_zero_width_score_interval(self) -> None:
        df = pd.DataFrame(
            [
                {
                    "score": 1.0,
                    "cost_norm": 0.0,
                    "action": 0,
                    "cheap_score": 1.0,
                    "cheap_cost_norm": 0.0,
                    "expensive_score": 1.0,
                    "expensive_cost_norm": 1.0,
                }
                for _ in range(4)
            ]
        )

        result = paired_bootstrap_policy_metrics(df, 0.5, n_resamples=50)

        self.assertEqual(result["pass_rate_ci_low"], 1.0)
        self.assertEqual(result["pass_rate_ci_high"], 1.0)
        self.assertEqual(result["regret_to_oracle_ci_low"], 0.0)
        self.assertEqual(result["regret_to_oracle_ci_high"], 0.0)

    def test_paired_deltas_align_tasks_and_recover_exact_difference(self) -> None:
        left = pd.DataFrame(
            {
                "task_id": [1, 2],
                "score": [1.0, 0.5],
                "cost_norm": [0.2, 0.4],
                "action": [0.0, 1.0],
            }
        )
        right = pd.DataFrame(
            {
                "task_id": [2, 1],
                "score": [0.25, 0.75],
                "cost_norm": [0.5, 0.1],
                "action": [1.0, 1.0],
            }
        )

        result = paired_bootstrap_policy_deltas(
            left,
            right,
            lam=0.5,
            n_resamples=50,
            seed=0,
        )

        self.assertEqual(result["n_tasks"], 2)
        self.assertAlmostEqual(result["pass_rate_delta"], 0.25)
        self.assertAlmostEqual(result["avg_cost_norm_delta"], 0.0)
        self.assertAlmostEqual(result["avg_reward_delta"], 0.25)
        self.assertAlmostEqual(result["expensive_call_rate_delta"], -0.5)

    def test_paired_deltas_reject_mismatched_tasks(self) -> None:
        left = pd.DataFrame(
            {"task_id": [1], "score": [1.0], "cost_norm": [0.0], "action": [0]}
        )
        right = pd.DataFrame(
            {"task_id": [2], "score": [1.0], "cost_norm": [0.0], "action": [0]}
        )

        with self.assertRaises(ValueError):
            paired_bootstrap_policy_deltas(left, right, lam=0.0)


class EvaluationProtocolTests(unittest.TestCase):
    def test_stable_task_split_has_locked_assignments(self) -> None:
        expected = {
            "HumanEval/0": "test",
            "HumanEval/1": "validation",
            "Mbpp/0": "test",
            "Mbpp/1": "validation",
        }

        actual = {task_id: stable_task_split(task_id) for task_id in expected}

        self.assertEqual(actual, expected)

    def test_stable_task_split_validates_fraction(self) -> None:
        with self.assertRaises(ValueError):
            stable_task_split("task", validation_fraction=1.0)


class MultiArmTests(unittest.TestCase):
    def test_oracle_selects_best_reward_per_row(self) -> None:
        df = pd.DataFrame(
            [
                {"small_score": 0.5, "small_cost": 0.0, "api_score": 1.0, "api_cost": 1.0},
                {"small_score": 1.0, "small_cost": 0.0, "api_score": 1.0, "api_cost": 1.0},
            ]
        )

        result = evaluate_multiarm_oracle(
            df,
            {
                "small": ("small_score", "small_cost"),
                "api": ("api_score", "api_cost"),
            },
            0.2,
            n_resamples=20,
        )

        self.assertEqual(result["select_rate_small"], 0.5)
        self.assertEqual(result["select_rate_api"], 0.5)
        self.assertAlmostEqual(result["pass_rate"], 1.0)

    def test_fixed_actions_report_regret(self) -> None:
        df = pd.DataFrame(
            [
                {"small_score": 1.0, "small_cost": 0.0, "api_score": 1.0, "api_cost": 1.0},
                {"small_score": 0.0, "small_cost": 0.0, "api_score": 1.0, "api_cost": 1.0},
            ]
        )

        result = evaluate_multiarm_actions(
            df,
            {
                "small": ("small_score", "small_cost"),
                "api": ("api_score", "api_cost"),
            },
            0.5,
            np.array([0, 0]),
            n_resamples=20,
        )

        self.assertEqual(result["pass_rate"], 0.5)
        self.assertEqual(result["regret_to_oracle"], 0.25)


class SupervisedHelperTests(unittest.TestCase):
    def test_features_have_stable_shape(self) -> None:
        features = extract_prompt_features("Sort a list of strings", 3)

        self.assertEqual(features.shape, (9,))
        self.assertEqual(features[1], 3)
        self.assertEqual(features[3], 1)
        self.assertEqual(features[4], 1)

    def test_threshold_optimizes_reward_not_accuracy(self) -> None:
        df = pd.DataFrame(
            [
                {
                    "cheap_score": 1.0,
                    "cheap_cost_norm": 0.0,
                    "expensive_score": 1.0,
                    "expensive_cost_norm": 1.0,
                },
                {
                    "cheap_score": 0.0,
                    "cheap_cost_norm": 0.0,
                    "expensive_score": 1.0,
                    "expensive_cost_norm": 1.0,
                },
            ]
        )

        threshold, reward = choose_reward_threshold(df, np.array([0.4, 0.8]), 0.5)

        self.assertEqual(threshold, 0.8)
        self.assertEqual(reward, 0.75)

    def test_verifier_router_text_excludes_hidden_scores(self) -> None:
        row = pd.Series(
            {
                "task_id": 1,
                "split": "train",
                "prompt": "Sort values",
                "cheap_code": "def sort_values(xs): return xs",
                "cheap_visible_score": 0.0,
                "cheap_visible_error": "assertion",
                "cheap_latency": 0.1,
                "cheap_hidden_score": 0.123456789,
                "expensive_hidden_score": 1.0,
                "cheap_cost_norm": 0.0,
                "expensive_cost_norm": 1.0,
            }
        )

        example = verifier_binary_example(row, lam=0.5)

        self.assertEqual(example["label"], 1)
        self.assertNotIn("0.123456789", example["text"])

    def test_semantic_router_calibration_selects_reward_threshold(self) -> None:
        rows = [
            {"accept_reward": 1.0, "escalate_reward": 0.5},
            {"accept_reward": 0.0, "escalate_reward": 0.5},
        ]

        threshold, reward = calibrate_threshold(rows, np.array([0.4, 0.8]))

        self.assertEqual(threshold, 0.8)
        self.assertEqual(reward, 0.75)

    def test_semantic_router_evaluation_reports_score_and_cost(self) -> None:
        rows = [
            {
                "task_id": 1,
                "accept_score": 0.5,
                "escalate_score": 1.0,
                "accept_cost_norm": 0.1,
                "escalate_cost_norm": 1.1,
                "accept_reward": 0.45,
                "escalate_reward": 0.45,
            }
        ]

        metrics, predictions = evaluate_rows(rows, np.array([0.8]), threshold=0.5)

        self.assertEqual(metrics["avg_score"], 1.0)
        self.assertEqual(metrics["avg_cost_norm"], 1.1)
        self.assertEqual(predictions[0]["action"], 1)

    def test_semantic_router_predictions_support_bootstrap(self) -> None:
        rows = [
            {
                "task_id": 1,
                "accept_score": 0.5,
                "escalate_score": 1.0,
                "accept_cost_norm": 0.1,
                "escalate_cost_norm": 1.1,
                "accept_reward": 0.45,
                "escalate_reward": 0.45,
            }
        ]
        _, predictions = evaluate_rows(rows, np.array([0.8]), threshold=0.5)
        eval_df = predictions_to_eval_df(rows, predictions)

        result = paired_bootstrap_policy_metrics(eval_df, 0.5, n_resamples=20, seed=0)

        self.assertIn("pass_rate_ci_low", result)
        self.assertEqual(eval_df.iloc[0]["action"], 1)


class BanditDataTests(unittest.TestCase):
    def test_binary_rewards_match_score_minus_lambda_cost(self) -> None:
        df = pd.DataFrame(
            [
                {
                    "task_id": 1,
                    "prompt": "Sort a list",
                    "cheap_tests_total": 3,
                    "cheap_score": 0.5,
                    "cheap_cost_norm": 0.0,
                    "expensive_score": 1.0,
                    "expensive_cost_norm": 1.0,
                }
            ]
        )

        batch = build_binary_logged_bandit(df, lam=0.2)

        np.testing.assert_allclose(batch.rewards, [[0.5, 0.8]])
        self.assertEqual(batch.contexts.shape, (1, 9))


if __name__ == "__main__":
    unittest.main()
