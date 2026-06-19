"""Unit tests for leakage-safe Qwen-router SFT examples."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch
from transformers import DataCollatorForSeq2Seq

from routing.qwen_router import (
    API_DECISION,
    LOCAL_DECISION,
    QwenRouterDataset,
    last_non_padding_logits,
)
from routing.semantic_router import DECISION_PREFIX


class CharacterTokenizer:
    """Minimal tokenizer stub for testing decision-only label masking."""

    pad_token_id = 0
    padding_side = "right"

    def __call__(self, text: str, **_: object) -> dict[str, list[int]]:
        ids = self.encode(text)
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}

    def encode(self, text: str, **_: object) -> list[int]:
        if text == LOCAL_DECISION:
            return [1001]
        if text == API_DECISION:
            return [1002]
        return [ord(char) for char in text]

    def pad(
        self,
        features: list[dict],
        *,
        padding: bool,
        max_length: int | None = None,
        pad_to_multiple_of: int | None = None,
        return_tensors: str | None = None,
    ) -> dict[str, torch.Tensor]:
        del padding, max_length, pad_to_multiple_of, return_tensors
        width = max(len(feature["input_ids"]) for feature in features)
        records: dict[str, list[list[int]]] = {}
        for key in features[0]:
            records[key] = []
            pad_value = -100 if key == "labels" else self.pad_token_id
            for feature in features:
                values = list(feature[key])
                records[key].append(values + [pad_value] * (width - len(values)))
        return {key: torch.tensor(values) for key, values in records.items()}


class QwenRouterDatasetTests(unittest.TestCase):
    def test_next_token_scoring_uses_last_non_padding_token(self) -> None:
        logits = torch.tensor(
            [
                [[1.0, 10.0], [2.0, 20.0], [3.0, 30.0], [4.0, 40.0]],
                [[5.0, 50.0], [6.0, 60.0], [7.0, 70.0], [8.0, 80.0]],
            ]
        )
        attention_mask = torch.tensor([[1, 1, 0, 0], [1, 1, 1, 0]])

        selected = last_non_padding_logits(logits, attention_mask)

        torch.testing.assert_close(
            selected,
            torch.tensor([[2.0, 20.0], [7.0, 70.0]]),
        )

    def test_sft_masks_prompt_and_trains_only_on_decision(self) -> None:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "train.jsonl"
            path.write_text(
                json.dumps({"text": "task", "label": 1}) + "\n",
                encoding="utf-8",
            )

            dataset = QwenRouterDataset(path, CharacterTokenizer(), max_length=1024)

        example = dataset[0]
        prefix_length = len("task" + DECISION_PREFIX)
        self.assertEqual(example["labels"][:prefix_length], [-100] * prefix_length)
        self.assertEqual(example["labels"][prefix_length:], [1002])

    def test_seq2seq_collator_preserves_decision_only_labels(self) -> None:
        tokenizer = CharacterTokenizer()
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "train.jsonl"
            path.write_text(
                "\n".join(
                    [
                        json.dumps({"text": "short", "label": 0}),
                        json.dumps({"text": "a longer task", "label": 1}),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            dataset = QwenRouterDataset(path, tokenizer, max_length=1024)

        collator = DataCollatorForSeq2Seq(
            tokenizer,
            padding=True,
            label_pad_token_id=-100,
        )
        batch = collator([dataset[0], dataset[1]])

        self.assertEqual(batch["labels"].shape, batch["input_ids"].shape)
        self.assertEqual(
            batch["labels"][0, : len("short" + DECISION_PREFIX)].tolist(),
            [-100] * len("short" + DECISION_PREFIX),
        )
        decision_index = len("short" + DECISION_PREFIX)
        self.assertEqual(batch["labels"][0, decision_index].item(), 1001)
        self.assertTrue((batch["labels"][0, decision_index + 1 :] == -100).all())


if __name__ == "__main__":
    unittest.main()
