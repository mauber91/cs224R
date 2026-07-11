#!/usr/bin/env python3
"""Freeze-gated, bounded, multi-replicate v2 MBPP infrastructure smoke."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from tqdm import tqdm

from routing.config import load_config, load_env
from routing.generation_collection import collect_generation_record
from routing.generation_contract import GenerationParameters, build_generation_contract
from routing.mbpp import load_mbpp_sanitized
from routing.models import (
    CODE_STOP_SEQUENCES,
    CODE_SYSTEM_PROMPT,
    cheap_client_with_fallback,
    expensive_client_from_config,
    mid_client_with_fallback,
)
from routing.research_manifest import (
    load_research_manifest,
    validate_research_manifest,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = PROJECT_ROOT / "experiments" / "research_v2" / "manifest.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "research_v2" / "discarded_smoke.jsonl"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--pair-id", default="primary_pair")
    parser.add_argument("--cheap-local", choices=("7b", "9b"), default="7b")
    parser.add_argument(
        "--arm", action="append", choices=("cheap", "strong"), dest="arms"
    )
    parser.add_argument("--limit-tasks", type=int, default=30)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--allow-cloud-spend",
        action="store_true",
        help="Required when --arm strong would contact the cloud provider.",
    )
    args = parser.parse_args()

    if not 1 <= args.limit_tasks <= 50:
        raise SystemExit("--limit-tasks must be between 1 and 50 for this smoke")
    arms = set(args.arms or ["cheap"])
    if "strong" in arms and not args.allow_cloud_spend:
        raise SystemExit("--arm strong requires --allow-cloud-spend")

    manifest = load_research_manifest(args.manifest)
    errors = validate_research_manifest(manifest, require_frozen=True)
    if errors:
        raise SystemExit("Collection gate failed:\n- " + "\n- ".join(errors))
    pair = _row_by_id(manifest["model_pairs"], args.pair_id, "model pair")
    benchmark = _row_by_id(
        manifest["benchmarks"], "mbpp_infrastructure_smoke", "benchmark"
    )
    if benchmark.get("role") != "infrastructure_smoke_discarded":
        raise SystemExit("MBPP smoke benchmark must remain marked discarded")

    generation = manifest["generation"]
    seeds = [int(seed) for seed in generation["seeds"]]
    if len(seeds) != int(generation["replicates_per_task"]):
        raise SystemExit("generation seeds must match replicates_per_task")
    parameters = GenerationParameters(
        temperature=float(generation["temperature"]),
        top_p=float(generation["top_p"]),
        max_output_tokens=int(generation["max_output_tokens"]),
        system_prompt=CODE_SYSTEM_PROMPT,
        stop=tuple(CODE_STOP_SEQUENCES),
    )
    cached = _load_cache(args.output) if args.resume else {}

    load_env()
    cfg = load_config(
        require_openrouter="strong" in arms,
        expensive_model=pair["strong_model"] if "strong" in arms else None,
    )
    clients: dict[str, Any] = {}
    if "cheap" in arms:
        client = (
            cheap_client_with_fallback()
            if args.cheap_local == "7b"
            else mid_client_with_fallback()
        )
        if client.model != pair["cheap_model"]:
            raise SystemExit(
                f"configured cheap client is {client.model!r}, but frozen pair "
                f"requires {pair['cheap_model']!r}"
            )
        clients["cheap"] = client
    if "strong" in arms:
        clients["strong"] = expensive_client_from_config(
            cfg.expensive,
            max_tokens=parameters.max_output_tokens,
        )
        if clients["strong"].model != pair["strong_model"]:
            raise SystemExit(
                f"configured strong client is {clients['strong'].model!r}, but "
                f"frozen pair requires {pair['strong_model']!r}"
            )

    tasks = load_mbpp_sanitized("all")[: args.limit_tasks]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    total = len(tasks) * len(clients) * len(seeds)
    for task in tqdm(tasks, desc="v2-discarded-smoke"):
        prompt = task.full_prompt(include_visible_test=False)
        for arm, client in clients.items():
            for replicate, seed in enumerate(seeds):
                contract = build_generation_contract(
                    benchmark_id=benchmark["id"],
                    benchmark_revision=benchmark["snapshot"],
                    task_id=task.task_id,
                    model_revision=pair[f"{arm}_model"],
                    prompt=prompt,
                    parameters=parameters,
                    replicate=replicate,
                    seed=seed,
                )
                if contract.cache_key in cached:
                    continue
                record = collect_generation_record(
                    client,
                    prompt=prompt,
                    contract=contract,
                    parameters=parameters,
                )
                with args.output.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(record, sort_keys=True) + "\n")
                cached[contract.cache_key] = record
                written += 1
    print(f"Planned {total} requests; wrote {written}; cache contains {len(cached)}")
    print("These smoke outputs are protocol-marked discarded and are not paper data.")


def _row_by_id(rows: list[dict[str, Any]], row_id: str, label: str) -> dict[str, Any]:
    matches = [row for row in rows if row.get("id") == row_id]
    if len(matches) != 1:
        raise SystemExit(f"expected exactly one {label} with id={row_id!r}")
    return matches[0]


def _load_cache(path: Path) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return records
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            key = record.get("cache_key")
            if not isinstance(key, str) or not key.startswith("v2:"):
                raise ValueError(f"invalid v2 cache record at line {line_number}")
            if key in records and records[key] != record:
                raise ValueError(f"conflicting duplicate cache key at line {line_number}")
            records[key] = record
    return records


if __name__ == "__main__":
    main()
