#!/usr/bin/env python3
"""Collect cheap/expensive generations and scores for MBPP sanitized."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from routing.config import load_config, load_env
from routing.executor import run_tests
from routing.mbpp import MBPPTask, load_mbpp_sanitized
from routing.models import (
    GenerationResult,
    cheap_client_with_fallback,
    expensive_client_from_config,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
JSONL_PATH = DATA_DIR / "generations_v0.jsonl"
CSV_PATH = DATA_DIR / "mbpp_routing_v0.csv"


def cache_key(task_id: int, model_id: str, temperature: float, seed: int) -> str:
    return f"{task_id}|{model_id}|{temperature}|{seed}"


def load_jsonl_cache(path: Path) -> dict[str, dict]:
    cache: dict[str, dict] = {}
    if not path.exists():
        return cache
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            cache[rec["cache_key"]] = rec
    return cache


def append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(record) + "\n")


def score_generation(
    gen: GenerationResult,
    task: MBPPTask,
    *,
    timeout_s: float,
) -> dict:
    tr = run_tests(gen.code, task.test_list, task.test_setup_code(), timeout_s=timeout_s)
    return {
        "code": gen.code,
        "raw_text": gen.raw_text,
        "prompt_tokens": gen.prompt_tokens,
        "completion_tokens": gen.completion_tokens,
        "latency_s": gen.latency_s,
        "cost_raw": gen.cost_raw,
        "tests_passed": tr.tests_passed,
        "tests_total": tr.tests_total,
        "test_score": tr.test_score,
        "error_type": tr.error_type,
        "timeout": tr.timeout,
    }


def run_model(
    client,
    task: MBPPTask,
    *,
    temperature: float,
    cache: dict[str, dict],
    model_label: str,
    seed: int,
    timeout_s: float,
    resume: bool,
) -> dict:
    key = cache_key(task.task_id, model_label, temperature, seed)
    if resume and key in cache:
        return cache[key]

    prompt = task.full_prompt()
    gen = client.generate(prompt, temperature=temperature)
    payload = score_generation(gen, task, timeout_s=timeout_s)
    record = {
        "cache_key": key,
        "task_id": task.task_id,
        "split": task.split,
        "model_id": model_label,
        "temperature": temperature,
        "seed": seed,
        **payload,
    }
    cache[key] = record
    append_jsonl(JSONL_PATH, record)
    return record


def reference_expensive_record(task: MBPPTask, seed: int, temperature: float) -> dict:
    tr = run_tests(task.code, task.test_list, task.test_setup_code())
    return {
        "cache_key": cache_key(task.task_id, "reference_solution_proxy", temperature, seed),
        "task_id": task.task_id,
        "split": task.split,
        "model_id": "reference_solution_proxy",
        "temperature": temperature,
        "seed": seed,
        "code": task.code,
        "raw_text": task.code,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "latency_s": 0.0,
        "cost_raw": 0.0,
        "tests_passed": tr.tests_passed,
        "tests_total": tr.tests_total,
        "test_score": tr.test_score,
        "error_type": tr.error_type,
        "timeout": tr.timeout,
    }


def build_csv_row(task: MBPPTask, cheap: dict, expensive: dict) -> dict:
    return {
        "task_id": task.task_id,
        "split": task.split,
        "prompt": task.prompt,
        "cheap_model": cheap["model_id"],
        "expensive_model": expensive["model_id"],
        "cheap_code": cheap["code"],
        "expensive_code": expensive["code"],
        "cheap_score": cheap["test_score"],
        "expensive_score": expensive["test_score"],
        "cheap_cost_raw": cheap["cost_raw"],
        "expensive_cost_raw": expensive["cost_raw"],
        "cheap_error": cheap.get("error_type"),
        "expensive_error": expensive.get("error_type"),
        "cheap_latency": cheap["latency_s"],
        "expensive_latency": expensive["latency_s"],
        "cheap_tests_passed": cheap["tests_passed"],
        "cheap_tests_total": cheap["tests_total"],
        "expensive_tests_passed": expensive["tests_passed"],
        "expensive_tests_total": expensive["tests_total"],
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="all")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cheap-only", action="store_true")
    p.add_argument("--expensive-only", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument(
        "--expensive-proxy",
        action="store_true",
        help="Use MBPP reference solution as expensive (fallback C)",
    )
    args = p.parse_args()

    load_env()
    cfg = load_config(require_openrouter=not args.expensive_proxy)
    timeout_s = cfg.timeout_s

    tasks = load_mbpp_sanitized(split=args.split)  # type: ignore[arg-type]
    if args.limit:
        tasks = tasks[: args.limit]

    cache = load_jsonl_cache(JSONL_PATH) if args.resume else {}

    cheap_client = None
    expensive_client = None
    if not args.expensive_only:
        try:
            cheap_client = cheap_client_with_fallback()
        except Exception as e:
            if args.cheap_only:
                raise
            print(f"Warning: cheap client unavailable ({e}); skip cheap generations.")
    if not args.cheap_only and not args.expensive_proxy:
        expensive_client = expensive_client_from_config(cfg.expensive)

    rows: list[dict] = []
    for task in tqdm(tasks, desc="collect"):
        cheap_rec: dict | None = None
        exp_rec: dict | None = None

        if not args.expensive_only:
            if cheap_client is None and not args.expensive_proxy:
                cheap_client = cheap_client_with_fallback()
            if cheap_client:
                cheap_rec = run_model(
                    cheap_client,
                    task,
                    temperature=args.temperature,
                    cache=cache,
                    model_label=cfg.cheap.model,
                    seed=args.seed,
                    timeout_s=timeout_s,
                    resume=args.resume,
                )

        if not args.cheap_only:
            if args.expensive_proxy:
                key = cache_key(task.task_id, "reference_solution_proxy", args.temperature, args.seed)
                if args.resume and key in cache:
                    exp_rec = cache[key]
                else:
                    exp_rec = reference_expensive_record(task, args.seed, args.temperature)
                    cache[key] = exp_rec
                    append_jsonl(JSONL_PATH, exp_rec)
            elif expensive_client:
                exp_rec = run_model(
                    expensive_client,
                    task,
                    temperature=args.temperature,
                    cache=cache,
                    model_label=cfg.expensive.model,
                    seed=args.seed,
                    timeout_s=timeout_s,
                    resume=args.resume,
                )

        if cheap_rec and exp_rec:
            rows.append(build_csv_row(task, cheap_rec, exp_rec))

    if rows:
        df = pd.DataFrame(rows)
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        df.to_csv(CSV_PATH, index=False)
        print(f"Wrote {len(df)} rows to {CSV_PATH}")
    else:
        print("No complete rows (need both cheap and expensive per task).")


if __name__ == "__main__":
    main()
