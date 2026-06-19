"""Warm-started one-step REINFORCE updates for a Qwen LoRA router."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from routing.bootstrap import paired_bootstrap_policy_metrics
from routing.qwen_router import (
    DEFAULT_QWEN_ROUTER,
    decision_pair_logits,
    escalate_probability,
)
from routing.router_calibration import calibrate_threshold, evaluate_rows
from routing.semantic_router import DECISION_PREFIX, load_jsonl_rows, predictions_to_eval_df


def select_action_rewards(
    reward_matrix: torch.Tensor,
    actions: torch.Tensor,
) -> torch.Tensor:
    """Select one logged reward per sampled binary action."""
    rows = torch.arange(reward_matrix.shape[0], device=reward_matrix.device)
    return reward_matrix[rows, actions.to(dtype=torch.long)]


def detached_batch_mean_baseline(selected_rewards: torch.Tensor) -> torch.Tensor:
    """Return a variance-reduction baseline with no gradient path."""
    return selected_rewards.mean().detach()


def reinforce_loss(
    pair_logits: torch.Tensor,
    reward_matrix: torch.Tensor,
    entropy_coef: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Sample LOCAL/API actions and return the one-step REINFORCE loss."""
    dist = torch.distributions.Categorical(logits=pair_logits)
    actions = dist.sample()
    selected_rewards = select_action_rewards(reward_matrix, actions)
    baseline = detached_batch_mean_baseline(selected_rewards)
    advantages = selected_rewards - baseline
    entropy = dist.entropy().mean()
    loss = -(advantages * dist.log_prob(actions)).mean() - entropy_coef * entropy
    return loss, {
        "mean_selected_reward": float(selected_rewards.mean().item()),
        "baseline": float(baseline.item()),
        "mean_advantage": float(advantages.mean().item()),
        "mean_api_probability": float(dist.probs[:, 1].mean().item()),
        "sampled_api_rate": float((actions == 1).float().mean().item()),
        "mean_entropy": float(entropy.item()),
        "entropy_coef": float(entropy_coef),
        "loss": float(loss.item()),
    }


def train_qwen_reinforce_router(
    *,
    dataset_dir: Path,
    warm_start_adapter: Path,
    output_dir: Path,
    model_name: str = DEFAULT_QWEN_ROUTER,
    max_length: int = 1024,
    epochs: int = 5,
    learning_rate: float = 1e-5,
    batch_size: int = 8,
    gradient_clip: float = 1.0,
    entropy_coef: float = 0.0,
    variant: str = "default",
    seed: int = 0,
    bootstrap_resamples: int = 2000,
) -> dict:
    """Load a supervised LoRA adapter, optimize logged reward, and evaluate."""
    if batch_size < 2:
        raise ValueError("batch_size must be at least 2 for a batch-mean baseline")

    torch.manual_seed(seed)
    np.random.seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(warm_start_adapter, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    base = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        trust_remote_code=True,
    )
    model = PeftModel.from_pretrained(base, warm_start_adapter, is_trainable=True)
    if torch.cuda.is_available():
        model = model.cuda()

    train_rows = load_jsonl_rows(dataset_dir / "train.jsonl")
    validation_rows = load_jsonl_rows(dataset_dir / "validation.jsonl")
    test_rows = load_jsonl_rows(dataset_dir / "test.jsonl")
    lam = float(test_rows[0]["lambda"]) if test_rows else 0.0

    before = evaluate_model(
        model=model,
        tokenizer=tokenizer,
        validation_rows=validation_rows,
        test_rows=test_rows,
        max_length=max_length,
        batch_size=batch_size,
        lam=lam,
        bootstrap_resamples=bootstrap_resamples,
        seed=seed,
    )

    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=learning_rate,
    )
    diagnostics: list[dict] = []
    generator = torch.Generator().manual_seed(seed)
    for epoch in range(epochs):
        order = torch.randperm(len(train_rows), generator=generator).tolist()
        epoch_records: list[dict[str, float]] = []
        model.train()
        for start in range(0, len(order), batch_size):
            indexes = order[start : start + batch_size]
            rows = [train_rows[index] for index in indexes]
            prefixes = [row["text"] + DECISION_PREFIX for row in rows]
            rewards = torch.tensor(
                [[row["accept_reward"], row["escalate_reward"]] for row in rows],
                dtype=torch.float32,
                device=next(model.parameters()).device,
            )
            pair_logits = decision_pair_logits(
                model,
                tokenizer,
                prefixes,
                max_length=max_length,
            )
            loss, diagnostic = reinforce_loss(
                pair_logits,
                rewards,
                entropy_coef=entropy_coef,
            )
            optimizer.zero_grad()
            loss.backward()
            gradient_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=gradient_clip,
            )
            optimizer.step()
            diagnostic["gradient_norm"] = float(gradient_norm.item())
            epoch_records.append(diagnostic)
        diagnostics.append(
            {
                "epoch": epoch,
                **{
                    key: float(np.mean([record[key] for record in epoch_records]))
                    for key in epoch_records[0]
                },
            }
        )

    after = evaluate_model(
        model=model,
        tokenizer=tokenizer,
        validation_rows=validation_rows,
        test_rows=test_rows,
        max_length=max_length,
        batch_size=batch_size,
        lam=lam,
        bootstrap_resamples=bootstrap_resamples,
        seed=seed,
    )
    record = {
        "policy": "qwen_reinforce_router",
        "model": model_name,
        "lambda": lam,
        "seed": seed,
        "warm_start_adapter": str(warm_start_adapter),
        "reinforce_epochs": epochs,
        "learning_rate": learning_rate,
        "batch_size": batch_size,
        "entropy_coef": entropy_coef,
        "variant": variant,
        **{f"before_{key}": value for key, value in before["metrics"].items()},
        **after["metrics"],
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metrics.json").write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    write_jsonl(output_dir / "before_test_predictions.jsonl", before["predictions"])
    write_jsonl(output_dir / "test_predictions.jsonl", after["predictions"])
    write_jsonl(output_dir / "diagnostics.jsonl", diagnostics)
    model.save_pretrained(output_dir / "model")
    tokenizer.save_pretrained(output_dir / "model")
    return record


def evaluate_model(
    *,
    model,
    tokenizer,
    validation_rows: list[dict],
    test_rows: list[dict],
    max_length: int,
    batch_size: int,
    lam: float,
    bootstrap_resamples: int,
    seed: int,
) -> dict:
    """Calibrate on validation rows and evaluate on held-out test rows."""
    validation_probability = escalate_probability(
        model,
        tokenizer,
        validation_rows,
        max_length=max_length,
        batch_size=batch_size,
    )
    threshold, calibration_reward = calibrate_threshold(
        validation_rows,
        validation_probability,
    )
    test_probability = escalate_probability(
        model,
        tokenizer,
        test_rows,
        max_length=max_length,
        batch_size=batch_size,
    )
    metrics, predictions = evaluate_rows(test_rows, test_probability, threshold)
    eval_df = predictions_to_eval_df(test_rows, predictions)
    return {
        "metrics": {
            "threshold": threshold,
            "calibration_reward": calibration_reward,
            **metrics,
            **paired_bootstrap_policy_metrics(
                eval_df,
                lam,
                n_resamples=bootstrap_resamples,
                seed=seed,
            ),
        },
        "predictions": predictions,
    }


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, sort_keys=True) + "\n")
