"""Run EvalPlus/HumanEval+ generalization on Modal."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import modal

PROJECT_ROOT = Path(__file__).resolve().parents[1]

app = modal.App("cs224r-evalplus-generalization")
volume = modal.Volume.from_name("cs224r-routing-artifacts", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .uv_pip_install(
        "accelerate==1.7.0",
        "evalplus==0.3.1",
        "numpy==2.2.6",
        "openai==2.38.0",
        "pandas==2.2.3",
        "python-dotenv==1.1.0",
        "torch==2.7.1",
        "transformers==4.52.4",
        "tqdm==4.67.1",
    )
    .add_local_dir(PROJECT_ROOT / "scripts", remote_path="/root/project/scripts")
    .add_local_dir(PROJECT_ROOT / "routing", remote_path="/root/project/routing")
)


def _evalplus_cmd(
    *,
    output_slug: str,
    limit: int | None,
    strong_backend: str,
    strong_openrouter_preset: str | None,
    strong_openrouter_model: str | None,
    cheap_records_slug: str | None,
    max_new_tokens: int,
    strong_max_tokens: int | None,
) -> tuple[Path, list[str]]:
    output_dir = Path("/root/artifacts") / "evalplus_generalization" / output_slug
    cmd = [
        "python",
        "scripts/18_evalplus_generalization.py",
        "--output-dir",
        str(output_dir),
        "--strong-backend",
        strong_backend,
        "--max-new-tokens",
        str(max_new_tokens),
    ]
    if strong_max_tokens is not None:
        cmd.extend(["--strong-max-tokens", str(strong_max_tokens)])
    if strong_openrouter_preset:
        cmd.extend(["--strong-openrouter-preset", strong_openrouter_preset])
    if strong_openrouter_model:
        cmd.extend(["--strong-openrouter-model", strong_openrouter_model])
    if cheap_records_slug:
        cmd.extend(
            [
                "--cheap-records-dir",
                str(Path("/root/artifacts") / "evalplus_generalization" / cheap_records_slug),
            ]
        )
    if limit is not None:
        cmd.extend(["--limit", str(limit)])
    return output_dir, cmd


@app.function(
    gpu="L40S",
    image=image,
    timeout=12 * 60 * 60,
    volumes={"/root/artifacts": volume},
    secrets=[modal.Secret.from_name("openrouter")],
)
def run_evalplus_generalization(
    output_slug: str = "qwen25coder_7b_vs_14b",
    limit: int | None = None,
    strong_backend: str = "transformers",
    strong_openrouter_preset: str | None = None,
    strong_openrouter_model: str | None = None,
    cheap_records_slug: str | None = None,
    max_new_tokens: int = 512,
    strong_max_tokens: int | None = None,
) -> dict:
    output_dir, cmd = _evalplus_cmd(
        output_slug=output_slug,
        limit=limit,
        strong_backend=strong_backend,
        strong_openrouter_preset=strong_openrouter_preset,
        strong_openrouter_model=strong_openrouter_model,
        cheap_records_slug=cheap_records_slug,
        max_new_tokens=max_new_tokens,
        strong_max_tokens=strong_max_tokens,
    )
    subprocess.run(
        cmd,
        cwd="/root/project",
        env={**os.environ, "PYTHONPATH": "/root/project"},
        check=True,
    )
    volume.commit()
    summary = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
    return {
        "output_dir": str(output_dir),
        "summary_rows": len(summary),
    }


@app.function(
    image=image,
    timeout=12 * 60 * 60,
    volumes={"/root/artifacts": volume},
    secrets=[modal.Secret.from_name("openrouter")],
)
def run_evalplus_generalization_cpu(
    output_slug: str = "qwen25coder_7b_vs_sonnet46",
    limit: int | None = None,
    strong_backend: str = "openrouter",
    strong_openrouter_preset: str | None = "claude",
    strong_openrouter_model: str | None = None,
    cheap_records_slug: str | None = "qwen25coder_7b_vs_14b",
    max_new_tokens: int = 512,
    strong_max_tokens: int | None = 1024,
) -> dict:
    output_dir, cmd = _evalplus_cmd(
        output_slug=output_slug,
        limit=limit,
        strong_backend=strong_backend,
        strong_openrouter_preset=strong_openrouter_preset,
        strong_openrouter_model=strong_openrouter_model,
        cheap_records_slug=cheap_records_slug,
        max_new_tokens=max_new_tokens,
        strong_max_tokens=strong_max_tokens,
    )
    subprocess.run(
        cmd,
        cwd="/root/project",
        env={**os.environ, "PYTHONPATH": "/root/project"},
        check=True,
    )
    volume.commit()
    summary = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
    return {
        "output_dir": str(output_dir),
        "summary_rows": len(summary),
    }


@app.local_entrypoint()
def main(
    output_slug: str = "qwen25coder_7b_vs_14b",
    limit: int | None = None,
    strong_backend: str = "transformers",
    strong_openrouter_preset: str | None = None,
    strong_openrouter_model: str | None = None,
    cheap_records_slug: str | None = None,
    max_new_tokens: int = 512,
    strong_max_tokens: int | None = None,
    cpu: bool = False,
    spawn: bool = False,
) -> None:
    fn = run_evalplus_generalization_cpu if cpu else run_evalplus_generalization
    kwargs = {
        "output_slug": output_slug,
        "limit": limit,
        "strong_backend": strong_backend,
        "strong_openrouter_preset": strong_openrouter_preset,
        "strong_openrouter_model": strong_openrouter_model,
        "cheap_records_slug": cheap_records_slug,
        "max_new_tokens": max_new_tokens,
        "strong_max_tokens": strong_max_tokens,
    }
    if spawn:
        call = fn.spawn(**kwargs)
        print(json.dumps({"function_call_id": getattr(call, "object_id", str(call))}, indent=2))
    else:
        print(
            json.dumps(
                fn.remote(**kwargs),
                indent=2,
                sort_keys=True,
            )
        )
