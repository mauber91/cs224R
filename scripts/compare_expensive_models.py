#!/usr/bin/env python3
"""Quick pass-rate comparison of all OpenRouter expensive presets on MBPP."""

from __future__ import annotations

import argparse
import sys

from tqdm import tqdm

from routing.config import load_config, load_env
from routing.executor import run_tests
from routing.mbpp import load_mbpp_sanitized
from routing.models import expensive_client_from_config, extract_code
from routing.openrouter_presets import (
    EXPENSIVE_PRESET_ENV_KEYS,
    add_expensive_model_arguments,
    list_expensive_presets,
    print_expensive_presets,
    resolve_expensive_model_id,
)


def main() -> None:
    p = argparse.ArgumentParser(
        description="Smoke each expensive preset on N MBPP tasks and print pass rates."
    )
    p.add_argument("--limit", type=int, default=20)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument(
        "--presets",
        nargs="*",
        choices=sorted(EXPENSIVE_PRESET_ENV_KEYS.keys()),
        default=None,
        help="Subset of presets (default: all configured in .env)",
    )
    add_expensive_model_arguments(p)
    args = p.parse_args()

    load_env()
    if args.list_expensive_presets:
        print_expensive_presets()
        sys.exit(0)

    if args.expensive_preset or args.expensive_model:
        presets = [args.expensive_preset] if args.expensive_preset else [None]
        if args.expensive_model and not args.expensive_preset:
            run_one(
                preset_label="custom",
                model_id=args.expensive_model,
                tasks=load_mbpp_sanitized("all")[: args.limit],  # type: ignore
                temperature=args.temperature,
            )
            return
    else:
        configured = list_expensive_presets()
        presets = args.presets or sorted(EXPENSIVE_PRESET_ENV_KEYS.keys())
        presets = [p for p in presets if configured.get(p)]

    tasks = load_mbpp_sanitized("all")[: args.limit]  # type: ignore[arg-type]
    print(f"Tasks: {len(tasks)}, temperature={args.temperature}\n")

    for preset in presets:
        if preset is None:
            continue
        model_id = resolve_expensive_model_id(preset=preset)
        run_one(
            preset_label=preset,
            model_id=model_id,
            tasks=tasks,
            temperature=args.temperature,
        )


def run_one(
    *,
    preset_label: str,
    model_id: str,
    tasks,
    temperature: float,
) -> None:
    use_preset = preset_label if preset_label in EXPENSIVE_PRESET_ENV_KEYS else None
    cfg = load_config(
        require_openrouter=True,
        expensive_preset=use_preset,
        expensive_model=model_id if not use_preset else None,
    )
    client = expensive_client_from_config(cfg.expensive)
    passed = 0
    syntax = 0
    empty = 0
    fence = 0
    for task in tqdm(tasks, desc=preset_label, leave=False):
        gen = client.generate(task.full_prompt(), temperature=temperature)
        code = gen.code
        if not code or len(code.strip()) < 5:
            empty += 1
        if code.lstrip().startswith("```"):
            fence += 1
        tr = run_tests(code, task.test_list, task.test_setup_code())
        if tr.error_type == "syntax_error":
            syntax += 1
        if tr.test_score == 1.0:
            passed += 1
    n = len(tasks)
    print(
        f"{preset_label:10} {model_id[:40]:40}  "
        f"pass={passed/n:.1%}  syntax={syntax}  empty={empty}  fence_leak={fence}"
    )


if __name__ == "__main__":
    main()
