#!/usr/bin/env python3
"""Evaluate persisted Qwen LoRA routers on EvalPlus routing rows."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from evalplus.data import get_human_eval_plus, get_mbpp_plus
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from routing.qwen_router import DEFAULT_QWEN_ROUTER, escalate_probability
from routing.router_calibration import evaluate_rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--evalplus-dir", type=Path, required=True)
    p.add_argument("--adapter-root", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--model", default=DEFAULT_QWEN_ROUTER)
    p.add_argument("--lambda", dest="lam", type=float, default=0.125)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--max-length", type=int, default=1024)
    p.add_argument("--batch-size", type=int, default=8)
    args = p.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    examples_by_dataset = {
        "humaneval": build_examples(args.evalplus_dir, "humaneval", args.lam),
        "mbpp": build_examples(args.evalplus_dir, "mbpp", args.lam),
    }
    combined_examples = examples_by_dataset["humaneval"] + examples_by_dataset["mbpp"]

    records: list[dict] = []
    for seed in args.seeds:
        adapter_dir = args.adapter_root / f"seed_{seed}" / "model"
        metrics_path = args.adapter_root / f"seed_{seed}" / "metrics.json"
        adapter_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        threshold = float(adapter_metrics["threshold"])

        tokenizer = AutoTokenizer.from_pretrained(adapter_dir, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        base = AutoModelForCausalLM.from_pretrained(
            args.model,
            torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            trust_remote_code=True,
        )
        model = PeftModel.from_pretrained(base, adapter_dir)
        if torch.cuda.is_available():
            model = model.cuda()

        for dataset, rows in [*examples_by_dataset.items(), ("combined", combined_examples)]:
            prob = escalate_probability(
                model,
                tokenizer,
                rows,
                max_length=args.max_length,
                batch_size=args.batch_size,
            )
            metrics, predictions = evaluate_rows(rows, prob, threshold)
            record = {
                "policy": "qwen_evalplus_sonnet46",
                "dataset": dataset,
                "seed": seed,
                "lambda": args.lam,
                "threshold": threshold,
                "threshold_source": "mbpp_sanitized_validation",
                "model": args.model,
                "n_tasks": len(rows),
                **metrics,
            }
            records.append(record)
            pred_path = args.output_dir / f"{dataset}_seed_{seed}_predictions.jsonl"
            write_jsonl(pred_path, predictions)

        del model
        del base
        del tokenizer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    write_summary(args.output_dir, records)
    print(json.dumps(records, indent=2, sort_keys=True))


def build_examples(evalplus_dir: Path, dataset: str, lam: float) -> list[dict]:
    problems = get_human_eval_plus() if dataset == "humaneval" else get_mbpp_plus()
    routing_rows = read_csv(evalplus_dir / dataset / "routing_rows.csv")
    cheap_rows = read_jsonl_by_task(evalplus_dir / dataset / "cheap_scored.jsonl")

    examples: list[dict] = []
    for row in routing_rows:
        task_id = row["task_id"]
        problem = problems[task_id]
        cheap = cheap_rows[task_id]
        accept_score = float(row["cheap_plus_score"])
        escalate_score = float(row["strong_plus_score"])
        accept_cost = float(row["cheap_cost_norm"])
        escalate_cost = accept_cost + float(row["strong_cost_norm"])
        accept_reward = accept_score - lam * accept_cost
        escalate_reward = escalate_score - lam * escalate_cost
        base_status = str(row["cheap_base_status"])
        visible_error = "" if base_status == "pass" else base_status
        examples.append(
            {
                "task_id": task_id,
                "split": "evalplus",
                "lambda": lam,
                "text": "\n".join(
                    [
                        "[task]",
                        str(problem["prompt"]),
                        "[cheap candidate]",
                        str(cheap.get("code") or cheap.get("solution") or ""),
                        "[visible verifier]",
                        f"score: {float(row['cheap_base_score']):.6f}",
                        f"error: {visible_error}",
                        f"latency_s: {float(row.get('cheap_latency_s') or 0.0):.6f}",
                    ]
                ),
                "label": int(escalate_reward > accept_reward),
                "accept_score": accept_score,
                "escalate_score": escalate_score,
                "accept_cost_norm": accept_cost,
                "escalate_cost_norm": escalate_cost,
                "accept_reward": accept_reward,
                "escalate_reward": escalate_reward,
            }
        )
    return examples


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_jsonl_by_task(path: Path) -> dict[str, dict]:
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            out[row["task_id"]] = row
    return out


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, sort_keys=True) + "\n")


def write_summary(output_dir: Path, records: list[dict]) -> None:
    json_path = output_dir / "summary.json"
    csv_path = output_dir / "summary.csv"
    json_path.write_text(json.dumps(records, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if not records:
        return
    fieldnames = list(records[0].keys())
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    main()
