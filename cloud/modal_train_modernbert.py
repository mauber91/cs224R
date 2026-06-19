"""Run compact-router fine-tuning on a pinned Modal L40S image."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import modal

PROJECT_ROOT = Path(__file__).resolve().parents[1]

app = modal.App("cs224r-modernbert-router")
volume = modal.Volume.from_name("cs224r-routing-artifacts", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .uv_pip_install(
        "accelerate==1.7.0",
        "numpy==2.2.6",
        "pandas==2.2.3",
        "python-dotenv==1.1.0",
        "scikit-learn==1.6.1",
        "torch==2.7.1",
        "transformers==4.52.4",
    )
    .add_local_dir(PROJECT_ROOT / "scripts", remote_path="/root/project/scripts")
    .add_local_dir(PROJECT_ROOT / "routing", remote_path="/root/project/routing")
    .add_local_dir(
        PROJECT_ROOT / "data" / "router_datasets",
        remote_path="/root/project/data/router_datasets",
    )
)


@app.function(
    gpu="L40S",
    image=image,
    timeout=3 * 60 * 60,
    volumes={"/root/artifacts": volume},
)
def train(
    mode: str = "verifier-binary",
    lambda_slug: str = "lambda_0p5",
    seed: int = 0,
) -> dict:
    result = _train_once(mode, lambda_slug, seed)
    volume.commit()
    return result


@app.function(
    gpu="L40S",
    image=image,
    timeout=12 * 60 * 60,
    volumes={"/root/artifacts": volume},
)
def sweep(
    mode: str = "verifier-binary",
    lambda_slugs: list[str] | None = None,
    seeds: list[int] | None = None,
) -> list[dict]:
    lambda_slugs = lambda_slugs or [
        "lambda_0",
        "lambda_0p05",
        "lambda_0p1",
        "lambda_0p125",
        "lambda_0p15",
        "lambda_0p175",
        "lambda_0p2",
        "lambda_0p5",
        "lambda_1",
        "lambda_2",
        "lambda_5",
    ]
    seeds = seeds or [0, 1, 2, 3, 4]
    results: list[dict] = []
    for slug in lambda_slugs:
        for seed in seeds:
            results.append(_train_once(mode, slug, seed))
    summary_dir = Path("/root/artifacts") / "modernbert_router" / mode
    summary_dir.mkdir(parents=True, exist_ok=True)
    (summary_dir / "sweep_summary.json").write_text(
        json.dumps(results, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    volume.commit()
    return results


def _train_once(mode: str, lambda_slug: str, seed: int) -> dict:
    output_dir = Path("/root/artifacts") / "modernbert_router" / mode / lambda_slug / f"seed_{seed}"
    metrics_path = output_dir / "metrics.json"
    if metrics_path.exists():
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        return {
            "policy": f"modernbert_{mode.replace('-', '_')}",
            "mode": mode,
            "lambda_slug": lambda_slug,
            "seed": seed,
            **metrics,
        }
    subprocess.run(
        [
            "python",
            "scripts/09_train_modernbert_router.py",
            "--dataset-dir",
            f"data/router_datasets/{mode}/{lambda_slug}",
            "--output-dir",
            str(output_dir),
            "--seed",
            str(seed),
        ],
        cwd="/root/project",
        env={**os.environ, "PYTHONPATH": "/root/project"},
        check=True,
    )
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    return {
        "policy": f"modernbert_{mode.replace('-', '_')}",
        "mode": mode,
        "lambda_slug": lambda_slug,
        "seed": seed,
        **metrics,
    }


@app.local_entrypoint()
def main(
    mode: str = "verifier-binary",
    lambda_slug: str = "lambda_0p5",
    seed: int = 0,
    sweep_all: bool = False,
    spawn_sweep_all: bool = False,
) -> None:
    if sweep_all:
        print(json.dumps(sweep.remote(mode), indent=2, sort_keys=True))
    elif spawn_sweep_all:
        call = sweep.spawn(mode)
        print(json.dumps({"function_call_id": getattr(call, "object_id", str(call))}, indent=2))
    else:
        print(json.dumps(train.remote(mode, lambda_slug, seed), indent=2, sort_keys=True))
