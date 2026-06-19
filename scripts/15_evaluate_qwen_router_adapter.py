#!/usr/bin/env python3
"""Reevaluate a persisted supervised Qwen LoRA adapter with corrected scoring."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from routing.qwen_reinforce_router import evaluate_model, write_jsonl
from routing.qwen_router import DEFAULT_QWEN_ROUTER
from routing.semantic_router import load_jsonl_rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset-dir", type=Path, required=True)
    p.add_argument("--adapter-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--model", default=DEFAULT_QWEN_ROUTER)
    p.add_argument("--max-length", type=int, default=1024)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--bootstrap-resamples", type=int, default=2000)
    args = p.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.adapter_dir, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    base = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        trust_remote_code=True,
    )
    model = PeftModel.from_pretrained(base, args.adapter_dir)
    if torch.cuda.is_available():
        model = model.cuda()

    validation_rows = load_jsonl_rows(args.dataset_dir / "validation.jsonl")
    test_rows = load_jsonl_rows(args.dataset_dir / "test.jsonl")
    lam = float(test_rows[0]["lambda"]) if test_rows else 0.0
    evaluated = evaluate_model(
        model=model,
        tokenizer=tokenizer,
        validation_rows=validation_rows,
        test_rows=test_rows,
        max_length=args.max_length,
        batch_size=args.batch_size,
        lam=lam,
        bootstrap_resamples=args.bootstrap_resamples,
        seed=args.seed,
    )
    artifact = {
        "model": args.model,
        "seed": args.seed,
        "lambda": lam,
        "scoring": "last_non_padding_token",
        **evaluated["metrics"],
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = args.output_dir / "metrics.json"
    backup_path = args.output_dir / "pre_padding_fix_metrics.json"
    if metrics_path.exists() and not backup_path.exists():
        metrics_path.replace(backup_path)
    metrics_path.write_text(
        json.dumps(artifact, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    write_jsonl(args.output_dir / "test_predictions.jsonl", evaluated["predictions"])
    print(json.dumps(artifact, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
