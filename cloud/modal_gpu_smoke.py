"""Pinned Modal GPU smoke test for later reproducible inference jobs."""

from __future__ import annotations

import modal

app = modal.App("cs224r-routing-gpu-smoke")

image = modal.Image.debian_slim(python_version="3.11").uv_pip_install(
    "numpy==2.2.6",
    "torch==2.7.1",
    "transformers==4.52.4",
    "evalplus==0.3.1",
)


@app.function(gpu="L40S", image=image, timeout=10 * 60)
def check_gpu() -> dict[str, str | bool]:
    import torch

    return {
        "cuda_available": bool(torch.cuda.is_available()),
        "gpu_name": str(torch.cuda.get_device_name(0)),
        "torch_version": str(torch.__version__),
    }


@app.local_entrypoint()
def main() -> None:
    print(check_gpu.remote())
