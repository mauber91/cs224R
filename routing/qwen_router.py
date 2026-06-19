"""LoRA SFT helpers for Qwen3.5 binary routing decisions."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from peft import LoraConfig, TaskType, get_peft_model
from torch.utils.data import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
)

from routing.bootstrap import paired_bootstrap_policy_metrics
from routing.router_calibration import calibrate_threshold, evaluate_rows
from routing.semantic_router import (
    DECISION_PREFIX,
    load_jsonl_rows,
    predictions_to_eval_df,
)

DEFAULT_QWEN_ROUTER = "Qwen/Qwen3.5-0.8B"
LOCAL_DECISION = " LOCAL"
API_DECISION = " API"


class QwenRouterDataset(Dataset):
    """Causal-LM SFT examples; loss applies only to the LOCAL/API token."""

    def __init__(self, path: Path, tokenizer, max_length: int) -> None:
        self.rows = load_jsonl_rows(path)
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.examples = [self._encode(row) for row in self.rows]

    def _encode(self, row: dict) -> dict:
        decision_ids = _decision_token_ids(self.tokenizer)
        decision_id = decision_ids[int(row["label"])]
        prefix = row["text"] + DECISION_PREFIX
        encoded = self.tokenizer(
            prefix,
            truncation=True,
            max_length=self.max_length - 1,
            add_special_tokens=True,
        )
        encoded["input_ids"].append(decision_id)
        encoded["attention_mask"].append(1)
        encoded["labels"] = [-100] * (len(encoded["input_ids"]) - 1) + [decision_id]
        return encoded

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict:
        return self.examples[index]


def _decision_token_ids(tokenizer) -> tuple[int, int]:
    local_ids = tokenizer.encode(LOCAL_DECISION, add_special_tokens=False)
    api_ids = tokenizer.encode(API_DECISION, add_special_tokens=False)
    if len(local_ids) != 1 or len(api_ids) != 1:
        raise ValueError("LOCAL and API decisions must each tokenize to one token")
    return local_ids[0], api_ids[0]


def last_non_padding_logits(
    logits: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    """Gather next-token logits after each row's final non-padding token."""
    positions = torch.arange(attention_mask.shape[1], device=attention_mask.device)
    positions = positions.unsqueeze(0).expand_as(attention_mask)
    last = positions.masked_fill(attention_mask == 0, -1).max(dim=1).values
    if (last < 0).any():
        raise ValueError("attention mask contains an empty sequence")
    rows = torch.arange(logits.shape[0], device=logits.device)
    return logits[rows, last]


def decision_pair_logits(
    model,
    tokenizer,
    prefixes: list[str],
    *,
    max_length: int,
) -> torch.Tensor:
    """Return differentiable LOCAL/API next-token logits for text prefixes."""
    local_id, api_id = _decision_token_ids(tokenizer)
    device = next(model.parameters()).device
    encoded = tokenizer(
        prefixes,
        truncation=True,
        max_length=max_length,
        padding=True,
        return_tensors="pt",
    ).to(device)
    final_logits = last_non_padding_logits(
        model(**encoded).logits,
        encoded["attention_mask"],
    )
    return torch.stack([final_logits[:, local_id], final_logits[:, api_id]], dim=1)


def escalate_probability(
    model,
    tokenizer,
    rows: list[dict],
    *,
    max_length: int,
    batch_size: int = 4,
) -> np.ndarray:
    """Score P(API) from next-token logits after the decision prefix."""
    prefixes = [row["text"] + DECISION_PREFIX for row in rows]
    model.eval()
    probabilities: list[float] = []
    with torch.no_grad():
        for start in range(0, len(prefixes), batch_size):
            batch = prefixes[start : start + batch_size]
            pair = decision_pair_logits(
                model,
                tokenizer,
                batch,
                max_length=max_length,
            )
            batch_prob = torch.softmax(pair, dim=1)[:, 1].float().cpu().numpy()
            probabilities.extend(float(value) for value in batch_prob)
    return np.array(probabilities, dtype=float)


def train_qwen_router(
    *,
    dataset_dir: Path,
    output_dir: Path | None,
    model_name: str = DEFAULT_QWEN_ROUTER,
    max_length: int = 1024,
    epochs: float = 3.0,
    learning_rate: float = 2e-4,
    batch_size: int = 4,
    seed: int = 0,
    lora_r: int = 16,
    lora_alpha: int = 32,
    bootstrap_resamples: int = 2000,
    save_artifacts: bool = True,
) -> dict:
    """LoRA SFT a Qwen router, calibrate on validation, evaluate on test."""
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        trust_remote_code=True,
    )
    lora = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    model = get_peft_model(base, lora)

    train = QwenRouterDataset(dataset_dir / "train.jsonl", tokenizer, max_length)
    validation = QwenRouterDataset(dataset_dir / "validation.jsonl", tokenizer, max_length)
    test_rows = load_jsonl_rows(dataset_dir / "test.jsonl")

    train_args = TrainingArguments(
        output_dir=str(output_dir or "/tmp/qwen_router"),
        learning_rate=learning_rate,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        seed=seed,
        bf16=torch.cuda.is_available(),
        report_to=[],
    )
    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=train,
        eval_dataset=validation,
        data_collator=DataCollatorForSeq2Seq(
            tokenizer,
            padding=True,
            label_pad_token_id=-100,
        ),
    )
    trainer.train()

    validation_probability = escalate_probability(
        model,
        tokenizer,
        validation.rows,
        max_length=max_length,
        batch_size=batch_size,
    )
    threshold, calibration_reward = calibrate_threshold(
        validation.rows,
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
    lam = float(test_rows[0]["lambda"]) if test_rows else 0.0
    eval_df = predictions_to_eval_df(test_rows, predictions)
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
            "threshold": threshold,
            "validation_reward": calibration_reward,
            **metrics,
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
