#!/usr/bin/env python3
"""Warm-start a Qwen LoRA router and optimize one-step logged routing reward."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from routing.qwen_reinforce_router import train_qwen_reinforce_router
from routing.qwen_router import DEFAULT_QWEN_ROUTER


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset-dir", type=Path, required=True)
    p.add_argument("--warm-start-adapter", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--model", default=DEFAULT_QWEN_ROUTER)
    p.add_argument("--max-length", type=int, default=1024)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--learning-rate", type=float, default=1e-5)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--gradient-clip", type=float, default=1.0)
    p.add_argument("--entropy-coef", type=float, default=0.0)
    p.add_argument("--variant", default="default")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--bootstrap-resamples", type=int, default=2000)
    args = p.parse_args()

    record = train_qwen_reinforce_router(
        dataset_dir=args.dataset_dir,
        warm_start_adapter=args.warm_start_adapter,
        output_dir=args.output_dir,
        model_name=args.model,
        max_length=args.max_length,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        gradient_clip=args.gradient_clip,
        entropy_coef=args.entropy_coef,
        variant=args.variant,
        seed=args.seed,
        bootstrap_resamples=args.bootstrap_resamples,
    )
    print(json.dumps(record, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
