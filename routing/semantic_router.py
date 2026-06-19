"""Train and evaluate compact semantic routers (ModernBERT, Qwen LoRA)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

from routing.bootstrap import paired_bootstrap_policy_metrics
from routing.router_calibration import calibrate_threshold, evaluate_rows

DECISION_PREFIX = "\n\nRouter decision (LOCAL or API):"


def lambda_dir_name(lam: float) -> str:
    return f"lambda_{lam:g}".replace(".", "p")


def load_jsonl_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


class RouterJsonlDataset(Dataset):
    def __init__(self, path: Path, tokenizer, max_length: int) -> None:
        self.rows = load_jsonl_rows(path)
        self.encodings = tokenizer(
            [row["text"] for row in self.rows],
            truncation=True,
            max_length=max_length,
        )

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict:
        item = {key: value[index] for key, value in self.encodings.items()}
        item["labels"] = self.rows[index]["label"]
        return item


def positive_probability(logits: np.ndarray) -> np.ndarray:
    return torch.softmax(torch.tensor(logits), dim=1)[:, 1].numpy()


def predictions_to_eval_df(rows: list[dict], predictions: list[dict]) -> pd.DataFrame:
    """Build a bootstrap-compatible frame from semantic-router predictions."""
    by_task = {row["task_id"]: row for row in rows}
    records = []
    for pred in predictions:
        row = by_task[pred["task_id"]]
        records.append(
            {
                "task_id": pred["task_id"],
                "score": pred["score"],
                "cost_norm": pred["cost_norm"],
                "action": pred["action"],
                "cheap_score": row["accept_score"],
                "cheap_cost_norm": row["accept_cost_norm"],
                "expensive_score": row["escalate_score"],
                "expensive_cost_norm": row["escalate_cost_norm"],
            }
        )
    return pd.DataFrame(records)


def train_modernbert_router(
    *,
    dataset_dir: Path,
    output_dir: Path | None,
    model_name: str = "answerdotai/ModernBERT-base",
    max_length: int = 512,
    epochs: float = 8.0,
    learning_rate: float = 2e-5,
    batch_size: int = 16,
    seed: int = 0,
    bootstrap_resamples: int = 2000,
    save_artifacts: bool = True,
) -> dict:
    """Fine-tune ModernBERT, calibrate on validation, evaluate on test."""
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)
    train = RouterJsonlDataset(dataset_dir / "train.jsonl", tokenizer, max_length)
    validation = RouterJsonlDataset(dataset_dir / "validation.jsonl", tokenizer, max_length)
    test = RouterJsonlDataset(dataset_dir / "test.jsonl", tokenizer, max_length)

    train_args = TrainingArguments(
        output_dir=str(output_dir or "/tmp/modernbert_router"),
        learning_rate=learning_rate,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        seed=seed,
        report_to=[],
    )
    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=train,
        eval_dataset=validation,
        data_collator=DataCollatorWithPadding(tokenizer),
    )
    trainer.train()

    validation_probability = positive_probability(trainer.predict(validation).predictions)
    threshold, calibration_reward = calibrate_threshold(validation.rows, validation_probability)
    test_probability = positive_probability(trainer.predict(test).predictions)
    metrics, predictions = evaluate_rows(test.rows, test_probability, threshold)
    lam = float(test.rows[0]["lambda"]) if test.rows else 0.0
    eval_df = predictions_to_eval_df(test.rows, predictions)
    record = {
        "threshold": threshold,
        "calibration_reward": calibration_reward,
        "pass_rate": metrics["pass_all_rate"],
        "avg_cost_norm": metrics["avg_cost_norm"],
        "avg_reward": metrics["avg_reward"],
        "expensive_call_rate": metrics["escalation_rate"],
        "regret_to_oracle": metrics["regret_to_oracle"],
        **paired_bootstrap_policy_metrics(
            eval_df,
            lam,
            n_resamples=bootstrap_resamples,
            seed=seed,
        ),
    }

    if save_artifacts and output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        artifact = {
            "model": model_name,
            "seed": seed,
            "lambda": lam,
            **record,
        }
        (output_dir / "metrics.json").write_text(
            json.dumps(artifact, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        with (output_dir / "test_predictions.jsonl").open("w", encoding="utf-8") as f:
            for row in predictions:
                f.write(json.dumps(row, sort_keys=True) + "\n")
        trainer.save_model(output_dir / "model")
        tokenizer.save_pretrained(output_dir / "model")

    return record
