#!/usr/bin/env python3
"""
Collect MBPP routing data: local models (7B @ :8000, 9B @ :8001) + OpenRouter expensive.

Default: both locals in parallel (:8000 + :8001) + one expensive preset.
Use --all-expensive for four OpenRouter CSVs. Use --local-sequential to disable parallel locals.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from routing.config import load_config, load_env
from routing.executor import run_tests
from routing.local_models import (
    add_local_model_arguments,
    csv_prefix,
    print_local_presets,
    resolve_local_set,
)
from routing.mbpp import MBPPTask, load_mbpp_sanitized
from routing.models import (
    GenerationResult,
    cheap_client_with_fallback,
    expensive_client_from_config,
    mid_client_with_fallback,
)
from routing.openrouter_presets import (
    add_expensive_model_arguments,
    all_expensive_preset_names,
    preset_output_tag,
    print_expensive_presets,
)
from routing.token_usage import (
    RunTokenSummary,
    append_token_ledger,
    format_summary_table,
    make_run_id,
    summarize_jsonl,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
SHARED_JSONL = DATA_DIR / "generations_all.jsonl"


def default_paths(
    *,
    preset: str | None,
    model_id: str | None,
) -> tuple[Path, Path]:
    tag = preset_output_tag(preset=preset, model_id=model_id)
    return (
        DATA_DIR / f"generations_{tag}.jsonl",
        DATA_DIR / f"mbpp_routing_{tag}.csv",
    )


def prompt_hash(prompt: str) -> str:
    """Stable short hash for auditing prompt-sensitive generation caches."""
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16]


def cache_key(
    task_id: int,
    model_id: str,
    temperature: float,
    seed: int,
    *,
    prompt: str | None = None,
) -> str:
    """Cache key with a backwards-compatible legacy shape when prompt is absent."""
    legacy = f"{task_id}|{model_id}|{temperature}|{seed}"
    if prompt is None:
        return legacy
    return f"{legacy}|prompt={prompt_hash(prompt)}"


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


def append_jsonl(path: Path, record: dict, *, io_lock: threading.Lock | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ctx = io_lock if io_lock is not None else nullcontext()
    with ctx:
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
        "finish_reason": gen.finish_reason,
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
    jsonl_path: Path,
    io_lock: threading.Lock | None = None,
) -> dict:
    prompt = task.full_prompt()
    key = cache_key(task.task_id, model_label, temperature, seed, prompt=prompt)
    legacy_key = cache_key(task.task_id, model_label, temperature, seed)
    if resume and key in cache:
        return cache[key]
    if resume and legacy_key in cache:
        return cache[legacy_key]

    gen = client.generate(prompt, temperature=temperature)
    payload = score_generation(gen, task, timeout_s=timeout_s)
    record = {
        "cache_key": key,
        "task_id": task.task_id,
        "split": task.split,
        "model_id": model_label,
        "temperature": temperature,
        "seed": seed,
        "prompt_hash": prompt_hash(prompt),
        **payload,
    }
    ctx = io_lock if io_lock is not None else nullcontext()
    with ctx:
        cache[key] = record
        append_jsonl(jsonl_path, record, io_lock=None)
    return record


def reference_expensive_record(
    task: MBPPTask, seed: int, temperature: float, jsonl_path: Path
) -> dict:
    tr = run_tests(task.code, task.test_list, task.test_setup_code())
    record = {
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
        "finish_reason": None,
        "tests_passed": tr.tests_passed,
        "tests_total": tr.tests_total,
        "test_score": tr.test_score,
        "error_type": tr.error_type,
        "timeout": tr.timeout,
    }
    append_jsonl(jsonl_path, record)
    return record


def _prefix_columns(rec: dict, prefix: str) -> dict:
    return {
        f"{prefix}_model": rec["model_id"],
        f"{prefix}_code": rec["code"],
        f"{prefix}_score": rec["test_score"],
        f"{prefix}_cost_raw": rec["cost_raw"],
        f"{prefix}_prompt_tokens": rec["prompt_tokens"],
        f"{prefix}_completion_tokens": rec["completion_tokens"],
        f"{prefix}_error": rec.get("error_type"),
        f"{prefix}_latency": rec["latency_s"],
        f"{prefix}_tests_passed": rec["tests_passed"],
        f"{prefix}_tests_total": rec["tests_total"],
    }


def build_csv_row(
    task: MBPPTask,
    local_recs: dict[str, dict],
    expensive: dict,
) -> dict:
    row = {
        "task_id": task.task_id,
        "split": task.split,
        "prompt": task.prompt,
        "expensive_model": expensive["model_id"],
        **_prefix_columns(expensive, "expensive"),
    }
    for local_name, rec in local_recs.items():
        row.update(_prefix_columns(rec, csv_prefix(local_name)))
    return row


def get_local_rec(
    cache: dict[str, dict],
    task: MBPPTask,
    model_label: str,
    temperature: float,
    seed: int,
) -> dict | None:
    key = cache_key(task.task_id, model_label, temperature, seed)
    return cache.get(key)


def _local_client_and_label(local_name: str, cfg) -> tuple[object, str]:
    if local_name == "7b":
        return cheap_client_with_fallback(), cfg.cheap.model
    if local_name == "9b":
        return mid_client_with_fallback(), cfg.mid.model
    raise ValueError(f"unknown local arm: {local_name}")


def _collect_one_local_arm(
    local_name: str,
    tasks: list[MBPPTask],
    *,
    cfg,
    cache: dict[str, dict],
    args,
    jsonl_path: Path,
    io_lock: threading.Lock | None,
    tqdm_position: int,
) -> int:
    print(f"local-{local_name}: connecting to vLLM...", flush=True)
    client, model_label = _local_client_and_label(local_name, cfg)
    print(f"local-{local_name}: ready ({model_label}), {len(tasks)} tasks", flush=True)
    done = 0
    for task in tqdm(
        tasks,
        desc=f"local-{local_name}",
        position=tqdm_position,
        leave=True,
        miniters=1,
    ):
        run_model(
            client,
            task,
            temperature=args.temperature,
            cache=cache,
            model_label=model_label,
            seed=args.seed,
            timeout_s=cfg.timeout_s,
            resume=args.resume,
            jsonl_path=jsonl_path,
            io_lock=io_lock,
        )
        done += 1
    return done


def collect_locals(
    tasks: list[MBPPTask],
    *,
    local_set: set[str],
    cfg,
    cache: dict[str, dict],
    args,
    jsonl_path: Path,
) -> None:
    arm_names = [n for n in ("7b", "9b") if n in local_set]
    if not arm_names:
        return

    parallel = len(arm_names) > 1 and not getattr(args, "local_sequential", False)
    if parallel:
        print(
            f"Local collection: {len(arm_names)} threads in parallel "
            "(7B :8000 + 9B :8001); each connects inside its thread"
        )
        io_lock = threading.Lock()
        with ThreadPoolExecutor(max_workers=len(arm_names)) as pool:
            futures = {
                pool.submit(
                    _collect_one_local_arm,
                    local_name,
                    tasks,
                    cfg=cfg,
                    cache=cache,
                    args=args,
                    jsonl_path=jsonl_path,
                    io_lock=io_lock,
                    tqdm_position=i,
                ): local_name
                for i, local_name in enumerate(arm_names)
            }
            for fut in as_completed(futures):
                name = futures[fut]
                n = fut.result()
                print(f"Finished local-{name}: {n} tasks", flush=True)
        return

    for local_name in arm_names:
        _collect_one_local_arm(
            local_name,
            tasks,
            cfg=cfg,
            cache=cache,
            args=args,
            jsonl_path=jsonl_path,
            io_lock=None,
            tqdm_position=0,
        )


def collect_one_expensive_pass(
    tasks: list[MBPPTask],
    *,
    preset: str | None,
    local_set: set[str],
    cfg,
    cache: dict[str, dict],
    args,
    jsonl_path: Path,
    csv_path: Path,
) -> int:
    cfg_exp = load_config(
        require_openrouter=not args.expensive_proxy,
        expensive_preset=preset,
        expensive_model=args.expensive_model,
    )

    expensive_client = None
    if not args.expensive_proxy:
        expensive_client = expensive_client_from_config(cfg_exp.expensive)

    rows: list[dict] = []
    for task in tqdm(tasks, desc=f"expensive-{preset or 'default'}"):
        local_recs: dict[str, dict] = {}
        for name in sorted(local_set):
            model_label = cfg.cheap.model if name == "7b" else cfg.mid.model
            rec = get_local_rec(cache, task, model_label, args.temperature, args.seed)
            if rec:
                local_recs[name] = rec

        exp_rec: dict | None = None
        if args.expensive_proxy:
            key = cache_key(
                task.task_id, "reference_solution_proxy", args.temperature, args.seed
            )
            if args.resume and key in cache:
                exp_rec = cache[key]
            else:
                exp_rec = reference_expensive_record(
                    task, args.seed, args.temperature, jsonl_path
                )
                cache[key] = exp_rec
        elif expensive_client:
            exp_rec = run_model(
                expensive_client,
                task,
                temperature=args.temperature,
                cache=cache,
                model_label=cfg_exp.expensive.model,
                seed=args.seed,
                timeout_s=cfg.timeout_s,
                resume=args.resume,
                jsonl_path=jsonl_path,
            )

        if local_recs and exp_rec:
            rows.append(build_csv_row(task, local_recs, exp_rec))

    if rows:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(csv_path, index=False)
        print(f"Wrote {len(rows)} rows to {csv_path}")
    return len(rows)


def finalize_ledger(
    jsonl_path: Path,
    csv_path: Path | None,
    *,
    run_tag: str,
    cfg,
    args,
    n_rows: int,
) -> None:
    if not jsonl_path.exists():
        return
    model_stats = summarize_jsonl(jsonl_path, cheap_model=cfg.cheap.model)
    summary = RunTokenSummary(
        run_id=make_run_id(preset=run_tag),
        jsonl_path=str(jsonl_path),
        csv_path=str(csv_path) if csv_path and n_rows else None,
        n_records=sum(s.n_calls for s in model_stats),
        models=model_stats,
        created_at=datetime.now(timezone.utc).isoformat(),
    )
    notes = f"split={args.split} temp={args.temperature} seed={args.seed} local={args.local}"
    append_token_ledger(summary, extra_notes=notes)
    print("\n--- Token usage ---")
    print(format_summary_table(summary))


def main() -> None:
    p = argparse.ArgumentParser(
        description="Collect MBPP: local 7B+9B (DGX) + OpenRouter expensive."
    )
    p.add_argument("--split", default="all")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--local-only",
        action="store_true",
        help="Only run local models (7B/9B), no OpenRouter",
    )
    p.add_argument(
        "--local-sequential",
        action="store_true",
        help="Run 7B then 9B serially (default: parallel when both are selected)",
    )
    p.add_argument("--expensive-only", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--expensive-proxy", action="store_true")
    p.add_argument("--output-csv", type=Path, default=None)
    p.add_argument(
        "--output-jsonl",
        type=Path,
        default=None,
        help="Shared JSONL for all models (default: data/generations_all.jsonl)",
    )
    add_local_model_arguments(p)
    add_expensive_model_arguments(p)
    args = p.parse_args()

    load_env()

    if args.list_expensive_presets:
        print_expensive_presets()
        sys.exit(0)
    if args.list_local_presets:
        print_local_presets()
        sys.exit(0)

    cfg = load_config(require_openrouter=False)
    local_set = resolve_local_set(args.local)
    tasks = load_mbpp_sanitized(split=args.split)  # type: ignore[arg-type]
    if args.limit:
        tasks = tasks[: args.limit]

    jsonl_path = args.output_jsonl or SHARED_JSONL
    if args.all_expensive:
        jsonl_path = args.output_jsonl or SHARED_JSONL

    cache = load_jsonl_cache(jsonl_path) if args.resume else {}

    print(f"Local models: {sorted(local_set)}")
    print(f"JSONL (shared): {jsonl_path}")

    # Phase 1: local models (once)
    if not args.expensive_only:
        collect_locals(
            tasks,
            local_set=local_set,
            cfg=cfg,
            cache=cache,
            args=args,
            jsonl_path=jsonl_path,
        )

    if args.local_only:
        finalize_ledger(jsonl_path, None, run_tag="local_only", cfg=cfg, args=args, n_rows=0)
        return

    # Phase 2: expensive preset(s)
    presets: list[str | None]
    if args.all_expensive:
        presets = all_expensive_preset_names()
        print(f"Expensive presets: {presets}")
    else:
        presets = [args.expensive_preset]

    last_csv: Path | None = None
    last_n = 0
    for preset in presets:
        cfg_exp = load_config(
            require_openrouter=not args.expensive_proxy,
            expensive_preset=preset,
            expensive_model=args.expensive_model,
        )
        _, csv_default = default_paths(preset=preset, model_id=cfg_exp.expensive.model)
        csv_path = args.output_csv or csv_default
        if args.all_expensive:
            csv_path = DATA_DIR / f"mbpp_routing_{preset_output_tag(preset=preset)}.csv"

        print(f"\n=== Expensive: {cfg_exp.expensive.model} → {csv_path} ===")
        last_n = collect_one_expensive_pass(
            tasks,
            preset=preset,
            local_set=local_set,
            cfg=cfg,
            cache=cache,
            args=args,
            jsonl_path=jsonl_path,
            csv_path=csv_path,
        )
        last_csv = csv_path
        if args.all_expensive:
            finalize_ledger(
                jsonl_path,
                csv_path,
                run_tag=preset or "default",
                cfg=cfg,
                args=args,
                n_rows=last_n,
            )

    if not args.all_expensive:
        finalize_ledger(
            jsonl_path,
            last_csv,
            run_tag=args.expensive_preset or "default",
            cfg=cfg,
            args=args,
            n_rows=last_n,
        )


if __name__ == "__main__":
    main()
