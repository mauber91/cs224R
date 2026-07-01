"""Tests for adapted external baselines and hybrid routing policies."""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from routing.external_baselines import (
    borderline_task_mask,
    evaluate_external_baselines_df,
)
from routing.policies import (
    apply_frugalgpt_pregen_cascade,
    apply_frugalgpt_postgen_soft_cascade,
    apply_hybrid_verifier_learned,
)

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "mbpp_visible_hidden_fixture.csv"


class ExternalPolicyTests(unittest.TestCase):
    def _fixture_df(self) -> pd.DataFrame:
        df = pd.read_csv(FIXTURE)
        df["cheap_cost_norm"] = 0.0
        df["expensive_cost_norm"] = 1.0
        df["cheap_score"] = df["cheap_hidden_score"]
        df["expensive_score"] = df["expensive_hidden_score"]
        return df

    def test_frugalgpt_pregen_escalates_long_prompts_only(self) -> None:
        df = pd.DataFrame(
            [
                {
                    "prompt": "short",
                    "cheap_hidden_score": 0.5,
                    "expensive_hidden_score": 1.0,
                    "cheap_cost_norm": 0.0,
                    "expensive_cost_norm": 1.0,
                },
                {
                    "prompt": "x" * 20,
                    "cheap_hidden_score": 1.0,
                    "expensive_hidden_score": 1.0,
                    "cheap_cost_norm": 0.0,
                    "expensive_cost_norm": 1.0,
                },
            ]
        )
        applied = apply_frugalgpt_pregen_cascade(df, median_len=10.0)
        self.assertEqual(applied["action"].tolist(), [0, 1])
        self.assertEqual(applied["cost_norm"].tolist(), [0.0, 1.0])

    def test_frugalgpt_soft_threshold_escalates_partial_passes(self) -> None:
        df = pd.DataFrame(
            [
                {
                    "cheap_visible_score": 0.75,
                    "cheap_hidden_score": 0.5,
                    "expensive_hidden_score": 1.0,
                    "cheap_cost_norm": 0.1,
                    "expensive_cost_norm": 1.0,
                }
            ]
        )
        hard = apply_frugalgpt_postgen_soft_cascade(df, min_visible_score=1.0)
        soft = apply_frugalgpt_postgen_soft_cascade(df, min_visible_score=0.8)
        lenient = apply_frugalgpt_postgen_soft_cascade(df, min_visible_score=0.5)
        self.assertEqual(int(hard["action"].iloc[0]), 1)
        self.assertEqual(int(soft["action"].iloc[0]), 1)
        self.assertEqual(int(lenient["action"].iloc[0]), 0)

    def test_hybrid_escalates_on_visible_fail_or_learned_signal(self) -> None:
        df = pd.DataFrame(
            [
                {
                    "cheap_visible_score": 0.0,
                    "cheap_hidden_score": 0.0,
                    "expensive_hidden_score": 1.0,
                    "cheap_cost_norm": 0.1,
                    "expensive_cost_norm": 1.0,
                },
                {
                    "cheap_visible_score": 1.0,
                    "cheap_hidden_score": 0.5,
                    "expensive_hidden_score": 1.0,
                    "cheap_cost_norm": 0.1,
                    "expensive_cost_norm": 1.0,
                },
            ]
        )
        probs = np.array([0.1, 0.9])
        applied = apply_hybrid_verifier_learned(df, probs, threshold=0.5)
        self.assertEqual(applied["action"].tolist(), [1, 1])

    def test_borderline_mask_selects_visible_pass_hidden_fail(self) -> None:
        df = self._fixture_df()
        mask = borderline_task_mask(df)
        self.assertTrue(mask.any())
        selected = df.loc[mask]
        self.assertTrue((selected["cheap_visible_score"] >= 1.0).all())
        self.assertTrue((selected["cheap_hidden_score"] < 1.0).all())

    def test_external_baselines_runs_on_fixture(self) -> None:
        results = evaluate_external_baselines_df(self._fixture_df(), (0.0, 0.5))
        self.assertFalse(results.empty)
        policies = set(results["policy"])
        self.assertIn("cheap_then_escalate", policies)
        self.assertIn("frugalgpt_analog_pregen", policies)
        self.assertIn("routellm_analog_logistic", policies)


if __name__ == "__main__":
    unittest.main()
