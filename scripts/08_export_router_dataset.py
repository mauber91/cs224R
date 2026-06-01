#!/usr/bin/env python3
"""Export leakage-safe JSONL datasets for compact semantic router fine-tuning."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from routing.config import load_config, load_env
from routing.metrics import normalize_costs
from routing.router_dataset import build_router_examples
from routing.routing_csv import prepare_binary_routing_df

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--mode",
        choices=("prompt-binary", "verifier-binary"),
        default="verifier-binary",
    )
    p.add_argument("--input", type=Path)
    p.add_argument("--output-dir", type=Path, default=DATA_DIR / "router_datasets")
    p.add_argument("--lambda", dest="lambdas", type=float, nargs="+")
    args = p.parse_args()

    load_env()
    cfg = load_config(require_openrouter=False)
    lambdas = args.lambdas or cfg.lambda_values
    source = args.input or default_input(args.mode)
    raw = pd.read_csv(source)
    df = prepare_df(raw, args.mode)
    for lam in lambdas:
        target = args.output_dir / args.mode / lambda_slug(lam)
        examples = build_router_examples(df, lam, mode=args.mode)
        write_splits(examples, target)
        print(f"Wrote {len(examples)} examples to {target}")


def default_input(mode: str) -> Path:
    if mode == "verifier-binary":
        return DATA_DIR / "mbpp_visible_hidden_qwen.csv"
    return DATA_DIR / "mbpp_routing_qwen.csv"


def prepare_df(raw: pd.DataFrame, mode: str) -> pd.DataFrame:
    if mode == "prompt-binary":
        return normalize_costs(prepare_binary_routing_df(raw, cheap_arm="7b"))
    return raw


def lambda_slug(lam: float) -> str:
    return f"lambda_{lam:g}".replace(".", "p")


def write_splits(examples: list[dict], target: Path) -> None:
    target.mkdir(parents=True, exist_ok=True)
    split_names = {"train": "train", "validation": "validation", "prompt": "validation", "test": "test"}
    grouped: dict[str, list[dict]] = {"train": [], "validation": [], "test": []}
    for example in examples:
        grouped[split_names[example["split"]]].append(example)
    for split, rows in grouped.items():
        with (target / f"{split}.jsonl").open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
