#!/usr/bin/env python3
"""Sweep Qwen3.5 LoRA routers across lambda, seeds, and prompt/verifier modes."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd

from routing.config import load_config, load_env
from routing.qwen_router import DEFAULT_QWEN_ROUTER, train_qwen_router
from routing.semantic_router import lambda_dir_name

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--modes",
        choices=("prompt-binary", "verifier-binary", "both"),
        default="verifier-binary",
    )
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--lambda", dest="lambdas", type=float, nargs="+")
    p.add_argument("--export-datasets", action="store_true")
    p.add_argument("--model", default=DEFAULT_QWEN_ROUTER)
    p.add_argument("--output", type=Path, default=RESULTS_DIR / "qwen_router.csv")
    p.add_argument("--artifact-root", type=Path, default=RESULTS_DIR / "qwen_router")
    p.add_argument("--epochs", type=float, default=3.0)
    p.add_argument("--bootstrap-resamples", type=int, default=2000)
    args = p.parse_args()

    load_env()
    cfg = load_config(require_openrouter=False)
    lambdas = args.lambdas or cfg.lambda_values
    modes = ["prompt-binary", "verifier-binary"] if args.modes == "both" else [args.modes]

    if args.export_datasets:
        export_cmd = [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "08_export_router_dataset.py"),
            "--lambda",
            *[str(lam) for lam in lambdas],
        ]
        for mode in modes:
            subprocess.run(
                export_cmd + ["--mode", mode],
                cwd=PROJECT_ROOT,
                check=True,
            )

    records: list[dict] = []
    for mode in modes:
        for lam in lambdas:
            dataset_dir = DATA_DIR / "router_datasets" / mode / lambda_dir_name(lam)
            for seed in args.seeds:
                output_dir = args.artifact_root / mode / lambda_dir_name(lam) / f"seed_{seed}"
                record = train_qwen_router(
                    dataset_dir=dataset_dir,
                    output_dir=output_dir,
                    model_name=args.model,
                    seed=seed,
                    epochs=args.epochs,
                    bootstrap_resamples=args.bootstrap_resamples,
                )
                records.append(
                    {
                        "policy": f"qwen_{mode.replace('-', '_')}",
                        "mode": mode,
                        "lambda": lam,
                        "seed": seed,
                        **record,
                    }
                )
                print(records[-1])

    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(args.output, index=False)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
