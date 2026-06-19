#!/usr/bin/env python3
"""Fine-tune and reward-calibrate a compact ModernBERT binary router."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from routing.semantic_router import train_modernbert_router

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, default=RESULTS_DIR / "modernbert_router")
    p.add_argument("--model", default="answerdotai/ModernBERT-base")
    p.add_argument("--max-length", type=int, default=512)
    p.add_argument("--epochs", type=float, default=8.0)
    p.add_argument("--learning-rate", type=float, default=2e-5)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--bootstrap-resamples", type=int, default=2000)
    args = p.parse_args()

    record = train_modernbert_router(
        dataset_dir=args.dataset_dir,
        output_dir=args.output_dir,
        model_name=args.model,
        max_length=args.max_length,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        seed=args.seed,
        bootstrap_resamples=args.bootstrap_resamples,
    )
    print(json.dumps(record, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
