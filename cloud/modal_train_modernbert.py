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
        "python-dotenv==1.1.0",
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
    timeout=60 * 60,
    volumes={"/root/artifacts": volume},
)
def train(
    mode: str = "verifier-binary",
    lambda_slug: str = "lambda_0p5",
    seed: int = 0,
) -> dict:
    output_dir = Path("/root/artifacts") / "modernbert_router" / mode / lambda_slug / f"seed_{seed}"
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
    volume.commit()
    return json.loads((output_dir / "metrics.json").read_text(encoding="utf-8"))


@app.local_entrypoint()
def main(
    mode: str = "verifier-binary",
    lambda_slug: str = "lambda_0p5",
    seed: int = 0,
) -> None:
    print(json.dumps(train.remote(mode, lambda_slug, seed), indent=2, sort_keys=True))
