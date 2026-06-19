"""Unit tests for warm-started Qwen REINFORCE helpers."""

from __future__ import annotations

import unittest

import torch

from routing.qwen_reinforce_router import (
    detached_batch_mean_baseline,
    reinforce_loss,
    select_action_rewards,
)


class QwenReinforceRouterTests(unittest.TestCase):
    def test_selected_reward_lookup_uses_sampled_action(self) -> None:
        rewards = torch.tensor([[0.1, 0.9], [0.7, 0.2]])
        actions = torch.tensor([1, 0])

        selected = select_action_rewards(rewards, actions)

        torch.testing.assert_close(selected, torch.tensor([0.9, 0.7]))

    def test_baseline_is_detached(self) -> None:
        rewards = torch.tensor([0.1, 0.9], requires_grad=True)

        baseline = detached_batch_mean_baseline(rewards)

        self.assertFalse(baseline.requires_grad)

    def test_reinforce_loss_backpropagates_to_policy_logits(self) -> None:
        torch.manual_seed(0)
        logits = torch.zeros((32, 2), requires_grad=True)
        rewards = torch.tensor([[0.0, 1.0]] * 32)

        loss, diagnostics = reinforce_loss(logits, rewards)
        loss.backward()

        self.assertIsNotNone(logits.grad)
        self.assertGreater(float(logits.grad.abs().sum()), 0.0)
        self.assertAlmostEqual(diagnostics["mean_advantage"], 0.0, places=6)

    def test_entropy_bonus_is_included_in_loss(self) -> None:
        torch.manual_seed(0)
        logits = torch.zeros((16, 2), requires_grad=True)
        rewards = torch.ones((16, 2))

        loss, diagnostics = reinforce_loss(logits, rewards, entropy_coef=0.1)

        self.assertLess(float(loss.item()), 0.0)
        self.assertGreater(diagnostics["mean_entropy"], 0.0)
        self.assertEqual(diagnostics["entropy_coef"], 0.1)


if __name__ == "__main__":
    unittest.main()
