#!/usr/bin/env python3
"""Fine-tune and reward-calibrate a compact ModernBERT binary router."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

from routing.router_calibration import calibrate_threshold, evaluate_rows

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"


class RouterDataset(Dataset):
    def __init__(self, path: Path, tokenizer, max_length: int) -> None:
        self.rows = [
            json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
        ]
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


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, default=RESULTS_DIR / "modernbert_router")
    p.add_argument("--model", default="answerdotai/ModernBERT-base")
    p.add_argument("--max-length", type=int, default=512)
    p.add_argument("--epochs", type=float, default=8.0)
    p.add_argument("--learning-rate", type=float, default=2e-5)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=2)
    train = RouterDataset(args.dataset_dir / "train.jsonl", tokenizer, args.max_length)
    validation = RouterDataset(
        args.dataset_dir / "validation.jsonl", tokenizer, args.max_length
    )
    test = RouterDataset(args.dataset_dir / "test.jsonl", tokenizer, args.max_length)
    training_args = TrainingArguments(
        output_dir=str(args.output_dir),
        learning_rate=args.learning_rate,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        seed=args.seed,
        report_to=[],
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train,
        eval_dataset=validation,
        data_collator=DataCollatorWithPadding(tokenizer),
    )
    trainer.train()

    validation_probability = positive_probability(trainer.predict(validation).predictions)
    threshold, validation_reward = calibrate_threshold(
        validation.rows, validation_probability
    )
    test_probability = positive_probability(trainer.predict(test).predictions)
    metrics, predictions = evaluate_rows(test.rows, test_probability, threshold)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "metrics.json").write_text(
        json.dumps(
            {
                "model": args.model,
                "threshold": threshold,
                "validation_reward": validation_reward,
                **metrics,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    with (args.output_dir / "test_predictions.jsonl").open("w", encoding="utf-8") as f:
        for row in predictions:
            f.write(json.dumps(row, sort_keys=True) + "\n")
    trainer.save_model(args.output_dir / "model")
    tokenizer.save_pretrained(args.output_dir / "model")
    print(json.dumps(metrics, indent=2, sort_keys=True))


def positive_probability(logits: np.ndarray) -> np.ndarray:
    return torch.softmax(torch.tensor(logits), dim=1)[:, 1].numpy()


if __name__ == "__main__":
    main()
