"""Run the prompt-only REINFORCE router on a pinned Modal L40S image."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import modal

PROJECT_ROOT = Path(__file__).resolve().parents[1]

app = modal.App("cs224r-reinforce-router")
volume = modal.Volume.from_name("cs224r-routing-artifacts", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .uv_pip_install(
        "numpy==2.2.6",
        "pandas==2.2.3",
        "python-dotenv==1.1.0",
        "scikit-learn==1.6.1",
        "torch==2.7.1",
    )
    .add_local_dir(PROJECT_ROOT / "scripts", remote_path="/root/project/scripts")
    .add_local_dir(PROJECT_ROOT / "routing", remote_path="/root/project/routing")
    .add_local_dir(PROJECT_ROOT / "data", remote_path="/root/project/data")
)


@app.function(
    gpu="L40S",
    image=image,
    timeout=60 * 60,
    volumes={"/root/artifacts": volume},
)
def train(
    *,
    epochs: int = 1000,
    learning_rate: float = 1e-3,
    bootstrap_resamples: int = 2000,
    seeds: str = "0 1 2 3 4",
) -> dict:
    out_dir = Path("/root/artifacts") / "reinforce_router"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / "reinforce_router.csv"
    diagnostics_csv = out_dir / "reinforce_router_diagnostics.csv"

    cmd = [
        "python",
        "scripts/10_reinforce_router_student.py",
        "--epochs",
        str(epochs),
        "--learning-rate",
        str(learning_rate),
        "--bootstrap-resamples",
        str(bootstrap_resamples),
        "--seeds",
        *seeds.split(),
        "--output",
        str(out_csv),
        "--diagnostics-output",
        str(diagnostics_csv),
    ]
    subprocess.run(
        cmd,
        cwd="/root/project",
        env={**os.environ, "PYTHONPATH": "/root/project"},
        check=True,
    )
    volume.commit()
    return {
        "out_csv": str(out_csv),
        "diagnostics_csv": str(diagnostics_csv),
        "head": out_csv.read_text(encoding="utf-8").splitlines()[:5],
    }


@app.local_entrypoint()
def main(
    epochs: int = 1000,
    learning_rate: float = 1e-3,
    bootstrap_resamples: int = 2000,
    seeds: str = "0 1 2 3 4",
) -> None:
    print(
        json.dumps(
            train.remote(
                epochs=epochs,
                learning_rate=learning_rate,
                bootstrap_resamples=bootstrap_resamples,
                seeds=seeds,
            ),
            indent=2,
            sort_keys=True,
        )
    )
