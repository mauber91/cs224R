#!/usr/bin/env python3
"""Evaluate five-seed Qwen router ensembling with validation recalibration."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from evalplus.data import get_human_eval_plus, get_mbpp_plus

from routing.qwen_ensemble import (
    evaluate_mbpp_router,
    evaluate_seed_ensemble,
    evaluate_single_seed,
    ensemble_escalate_probabilities,
)
from routing.router_calibration import evaluate_rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset-dir", type=Path, help="MBPP router dataset directory")
    p.add_argument("--evalplus-dir", type=Path, help="EvalPlus artifact directory")
    p.add_argument("--adapter-root", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    p.add_argument("--lambda", dest="lam", type=float, default=0.125)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--max-length", type=int, default=1024)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--bootstrap-resamples", type=int, default=2000)
    args = p.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary: dict = {"seeds": args.seeds, "lambda": args.lam}

    if args.dataset_dir is not None:
        mbpp = evaluate_mbpp_router(
            dataset_dir=args.dataset_dir,
            adapter_root=args.adapter_root,
            seeds=args.seeds,
            model_name=args.model,
            max_length=args.max_length,
            batch_size=args.batch_size,
            bootstrap_resamples=args.bootstrap_resamples,
        )
        summary["mbpp"] = {
            "single_seed_mean": mbpp["single_seed_mean"],
            "single_seed_records": mbpp["single_seed_records"],
            "ensemble": mbpp["ensemble"],
        }
        write_jsonl(args.output_dir / "mbpp_ensemble_predictions.jsonl", mbpp["ensemble_predictions"])

    if args.evalplus_dir is not None:
        summary["evalplus"] = evaluate_evalplus(
            evalplus_dir=args.evalplus_dir,
            adapter_root=args.adapter_root,
            seeds=args.seeds,
            lam=args.lam,
            model_name=args.model,
            max_length=args.max_length,
            batch_size=args.batch_size,
            bootstrap_resamples=args.bootstrap_resamples,
            output_dir=args.output_dir,
        )

    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


def evaluate_evalplus(
    *,
    evalplus_dir: Path,
    adapter_root: Path,
    seeds: list[int],
    lam: float,
    model_name: str,
    max_length: int,
    batch_size: int,
    bootstrap_resamples: int,
    output_dir: Path,
) -> dict:
    adapter_dirs = [adapter_root / f"seed_{seed}" / "model" for seed in seeds]
    records: dict[str, dict] = {}

    for dataset in ("humaneval", "mbpp", "combined"):
        examples = build_evalplus_examples(evalplus_dir, dataset, lam)
        val_rows = [row for row in examples if row["split"] == "validation"]
        test_rows = [row for row in examples if row["split"] == "test"]

        single_seed_records = []
        mbpp_threshold_records = []
        for seed, adapter_dir in zip(seeds, adapter_dirs, strict=True):
            metrics_path = adapter_root / f"seed_{seed}" / "metrics.json"
            mbpp_threshold = float(json.loads(metrics_path.read_text(encoding="utf-8"))["threshold"])
            single = evaluate_single_seed(
                adapter_dir=adapter_dir,
                validation_rows=val_rows,
                test_rows=test_rows,
                model_name=model_name,
                max_length=max_length,
                batch_size=batch_size,
                lam=lam,
                bootstrap_resamples=bootstrap_resamples,
                seed=seed,
            )
            single_seed_records.append(
                {key: value for key, value in single.items() if key != "predictions"}
            )
            full_prob = ensemble_escalate_probabilities(
                adapter_dirs=[adapter_dir],
                rows_by_split={"all": examples},
                model_name=model_name,
                max_length=max_length,
                batch_size=batch_size,
            )["all"]
            mbpp_metrics, _ = evaluate_rows(examples, full_prob, mbpp_threshold)
            mbpp_threshold_records.append(
                {
                    "seed": seed,
                    "threshold": mbpp_threshold,
                    "threshold_source": "mbpp_sanitized_validation",
                    **mbpp_metrics,
                }
            )

        ensemble = evaluate_seed_ensemble(
            adapter_dirs=adapter_dirs,
            validation_rows=val_rows,
            test_rows=test_rows,
            model_name=model_name,
            max_length=max_length,
            batch_size=batch_size,
            lam=lam,
            bootstrap_resamples=bootstrap_resamples,
            seed=0,
        )
        ensemble_full_prob = ensemble_escalate_probabilities(
            adapter_dirs=adapter_dirs,
            rows_by_split={"all": examples},
            model_name=model_name,
            max_length=max_length,
            batch_size=batch_size,
        )["all"]
        mbpp_threshold = float(np.mean([record["threshold"] for record in mbpp_threshold_records]))
        mbpp_threshold_metrics, _ = evaluate_rows(examples, ensemble_full_prob, mbpp_threshold)

        records[dataset] = {
            "single_seed_mean": mean_metrics(single_seed_records),
            "single_seed_records": single_seed_records,
            "mbpp_threshold_mean": mean_metrics(mbpp_threshold_records),
            "mbpp_threshold_records": mbpp_threshold_records,
            "ensemble_recalibrated": {
                key: value for key, value in ensemble.items() if key != "predictions"
            },
            "ensemble_mbpp_threshold": mbpp_threshold_metrics,
        }
        write_jsonl(
            output_dir / f"evalplus_{dataset}_ensemble_predictions.jsonl",
            ensemble["predictions"],
        )

    return records


def build_evalplus_examples(evalplus_dir: Path, dataset: str, lam: float) -> list[dict]:
    if dataset == "combined":
        return build_evalplus_examples(evalplus_dir, "humaneval", lam) + build_evalplus_examples(
            evalplus_dir, "mbpp", lam
        )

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
                "split": stable_split(task_id),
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


def stable_split(task_id: str, seed: int = 0) -> str:
    return "validation" if (hash((task_id, seed)) % 2) == 0 else "test"


def mean_metrics(records: list[dict]) -> dict[str, float]:
    keys = (
        "avg_score",
        "pass_all_rate",
        "avg_cost_norm",
        "avg_reward",
        "escalation_rate",
        "regret_to_oracle",
    )
    return {key: float(np.mean([record[key] for record in records])) for key in keys}


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_jsonl_by_task(path: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            out[row["task_id"]] = row
    return out


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
