"""Run Qwen3.5 LoRA router fine-tuning on a pinned Modal L40S image."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import modal

PROJECT_ROOT = Path(__file__).resolve().parents[1]

app = modal.App("cs224r-qwen-router")
volume = modal.Volume.from_name("cs224r-routing-artifacts", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .uv_pip_install(
        "accelerate==1.13.0",
        "evalplus==0.3.1",
        "numpy==2.2.6",
        "pandas==2.2.3",
        "peft==0.19.1",
        "python-dotenv==1.1.0",
        "scikit-learn==1.6.1",
        "torch==2.7.1",
        "transformers==5.9.0",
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
    timeout=4 * 60 * 60,
    volumes={"/root/artifacts": volume},
)
def train(
    mode: str = "verifier-binary",
    lambda_slug: str = "lambda_0p5",
    seed: int = 0,
    model: str = "Qwen/Qwen3.5-0.8B",
) -> dict:
    result = _train_once(mode, lambda_slug, seed, model)
    volume.commit()
    return result


@app.function(
    gpu="L40S",
    image=image,
    timeout=4 * 60 * 60,
    volumes={"/root/artifacts": volume},
)
def sweep_smoke(
    mode: str = "verifier-binary",
    lambda_slugs: list[str] | None = None,
    seed: int = 0,
    model: str = "Qwen/Qwen3.5-0.8B",
) -> list[dict]:
    """Run the small pre-grid lambda sweep sequentially on one GPU."""
    lambda_slugs = lambda_slugs or [
        "lambda_0p05",
        "lambda_0p1",
        "lambda_0p2",
        "lambda_0p5",
    ]
    results = [_train_once(mode, slug, seed, model) for slug in lambda_slugs]
    _write_summary(mode, "smoke_summary.json", results)
    volume.commit()
    return results


@app.function(
    gpu="L40S",
    image=image,
    timeout=4 * 60 * 60,
    volumes={"/root/artifacts": volume},
)
def sweep_multiseed(
    mode: str = "verifier-binary",
    lambda_slugs: list[str] | None = None,
    seeds: list[int] | None = None,
    model: str = "Qwen/Qwen3.5-0.8B",
) -> list[dict]:
    """Expand the useful smoke-sweep operating points without rerunning seed 0."""
    lambda_slugs = lambda_slugs or ["lambda_0p05", "lambda_0p1", "lambda_0p2"]
    seeds = seeds or [1, 2, 3, 4]
    results = [
        _train_once(mode, slug, seed, model)
        for slug in lambda_slugs
        for seed in seeds
    ]
    _write_summary(mode, "multiseed_summary.json", results)
    volume.commit()
    return results


@app.function(
    gpu="L40S",
    image=image,
    timeout=4 * 60 * 60,
    volumes={"/root/artifacts": volume},
)
def sweep_frontier(
    mode: str = "verifier-binary",
    lambda_slugs: list[str] | None = None,
    seed: int = 0,
    model: str = "Qwen/Qwen3.5-0.8B",
) -> list[dict]:
    """Refine the transition region between the useful and almost-local policies."""
    lambda_slugs = lambda_slugs or ["lambda_0p125", "lambda_0p15", "lambda_0p175"]
    results = [_train_once(mode, slug, seed, model) for slug in lambda_slugs]
    _write_summary(mode, "frontier_summary.json", results)
    volume.commit()
    return results


@app.function(
    gpu="L40S",
    image=image,
    timeout=4 * 60 * 60,
    volumes={"/root/artifacts": volume},
)
def sweep_lambda_0p125_multiseed(
    mode: str = "verifier-binary",
    seeds: list[int] | None = None,
    model: str = "Qwen/Qwen3.5-0.8B",
) -> list[dict]:
    """Fill seeds 1-4 for the useful intermediate lambda-0.125 operating point."""
    seeds = seeds or [1, 2, 3, 4]
    results = [_train_once(mode, "lambda_0p125", seed, model) for seed in seeds]
    _write_summary(mode, "lambda_0p125_multiseed_summary.json", results)
    volume.commit()
    return results


@app.function(
    gpu="L40S",
    image=image,
    timeout=4 * 60 * 60,
    volumes={"/root/artifacts": volume},
)
def train_reinforce_smoke(
    mode: str = "verifier-binary",
    lambda_slug: str = "lambda_0p125",
    sft_seed: int = 0,
    reinforce_seed: int = 0,
    model: str = "Qwen/Qwen3.5-0.8B",
) -> dict:
    """Warm-start from one supervised adapter and apply a small REINFORCE update."""
    result = _train_reinforce_once(mode, lambda_slug, sft_seed, reinforce_seed, model)
    volume.commit()
    return result


@app.function(
    gpu="L40S",
    image=image,
    timeout=4 * 60 * 60,
    volumes={"/root/artifacts": volume},
)
def sweep_reinforce_multiseed(
    mode: str = "verifier-binary",
    lambda_slug: str = "lambda_0p125",
    seeds: list[int] | None = None,
    model: str = "Qwen/Qwen3.5-0.8B",
) -> list[dict]:
    """Apply REINFORCE to matching supervised adapters without rerunning seed 0."""
    seeds = seeds or [1, 2, 3, 4]
    results = [
        _train_reinforce_once(mode, lambda_slug, seed, seed, model)
        for seed in seeds
    ]
    summary_dir = Path("/root/artifacts") / "qwen_reinforce_router" / mode / lambda_slug
    summary_dir.mkdir(parents=True, exist_ok=True)
    (summary_dir / "multiseed_summary.json").write_text(
        json.dumps(results, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    volume.commit()
    return results


@app.function(
    gpu="L40S",
    image=image,
    timeout=8 * 60 * 60,
    volumes={"/root/artifacts": volume},
)
def sweep_reinforce_ablations(
    mode: str = "verifier-binary",
    lambda_slug: str = "lambda_0p125",
    seeds: list[int] | None = None,
    model: str = "Qwen/Qwen3.5-0.8B",
) -> list[dict]:
    """Run variance-control ablations for the warm-started REINFORCE update."""
    seeds = seeds or [0, 1, 2, 3, 4]
    variants = [
        {
            "name": "ep3_lr1e-5_entropy0",
            "epochs": 3,
            "learning_rate": 1e-5,
            "entropy_coef": 0.0,
        },
        {
            "name": "ep5_lr5e-6_entropy0",
            "epochs": 5,
            "learning_rate": 5e-6,
            "entropy_coef": 0.0,
        },
        {
            "name": "ep5_lr1e-5_entropy0p01",
            "epochs": 5,
            "learning_rate": 1e-5,
            "entropy_coef": 0.01,
        },
        {
            "name": "ep5_lr5e-6_entropy0p01",
            "epochs": 5,
            "learning_rate": 5e-6,
            "entropy_coef": 0.01,
        },
    ]
    results = []
    for variant in variants:
        for seed in seeds:
            results.append(
                _train_reinforce_once(
                    mode,
                    lambda_slug,
                    seed,
                    seed,
                    model,
                    epochs=variant["epochs"],
                    learning_rate=variant["learning_rate"],
                    entropy_coef=variant["entropy_coef"],
                    variant=variant["name"],
                    output_family="qwen_reinforce_ablations",
                )
            )
    summary_dir = Path("/root/artifacts") / "qwen_reinforce_ablations" / mode / lambda_slug
    summary_dir.mkdir(parents=True, exist_ok=True)
    (summary_dir / "ablation_summary.json").write_text(
        json.dumps(results, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    volume.commit()
    return results


def _train_reinforce_once(
    mode: str,
    lambda_slug: str,
    sft_seed: int,
    reinforce_seed: int,
    model: str,
    *,
    epochs: int = 5,
    learning_rate: float = 1e-5,
    entropy_coef: float = 0.0,
    variant: str = "default",
    output_family: str = "qwen_reinforce_router",
) -> dict:
    warm_start = (
        Path("/root/artifacts")
        / "qwen_router"
        / mode
        / lambda_slug
        / f"seed_{sft_seed}"
        / "model"
    )
    output_dir = (
        Path("/root/artifacts")
        / output_family
        / mode
        / lambda_slug
        / variant
        / f"sft_seed_{sft_seed}"
        / f"reinforce_seed_{reinforce_seed}"
    )
    metrics_path = output_dir / "metrics.json"
    if metrics_path.exists():
        return json.loads(metrics_path.read_text(encoding="utf-8"))
    subprocess.run(
        [
            "python",
            "scripts/14_train_qwen_reinforce_router.py",
            "--dataset-dir",
            f"data/router_datasets/{mode}/{lambda_slug}",
            "--warm-start-adapter",
            str(warm_start),
            "--output-dir",
            str(output_dir),
            "--model",
            model,
            "--seed",
            str(reinforce_seed),
            "--epochs",
            str(epochs),
            "--learning-rate",
            str(learning_rate),
            "--entropy-coef",
            str(entropy_coef),
            "--variant",
            variant,
        ],
        cwd="/root/project",
        env={**os.environ, "PYTHONPATH": "/root/project"},
        check=True,
    )
    return json.loads((output_dir / "metrics.json").read_text(encoding="utf-8"))


@app.function(
    gpu="L40S",
    image=image,
    timeout=4 * 60 * 60,
    volumes={"/root/artifacts": volume},
)
def reevaluate_sft_adapters(
    mode: str = "verifier-binary",
    model: str = "Qwen/Qwen3.5-0.8B",
) -> list[dict]:
    """Reevaluate persisted SFT adapters after the right-padding scoring fix."""
    targets = [
        ("lambda_0p05", range(5)),
        ("lambda_0p1", range(5)),
        ("lambda_0p125", range(5)),
        ("lambda_0p15", range(1)),
        ("lambda_0p175", range(1)),
        ("lambda_0p2", range(5)),
        ("lambda_0p5", range(1)),
    ]
    results = []
    for lambda_slug, seeds in targets:
        for seed in seeds:
            output_dir = (
                Path("/root/artifacts")
                / "qwen_router"
                / mode
                / lambda_slug
                / f"seed_{seed}"
            )
            subprocess.run(
                [
                    "python",
                    "scripts/15_evaluate_qwen_router_adapter.py",
                    "--dataset-dir",
                    f"data/router_datasets/{mode}/{lambda_slug}",
                    "--adapter-dir",
                    str(output_dir / "model"),
                    "--output-dir",
                    str(output_dir),
                    "--model",
                    model,
                    "--seed",
                    str(seed),
                ],
                cwd="/root/project",
                env={**os.environ, "PYTHONPATH": "/root/project"},
                check=True,
            )
            results.append(
                json.loads((output_dir / "metrics.json").read_text(encoding="utf-8"))
            )
    _write_summary(mode, "corrected_sft_summary.json", results)
    volume.commit()
    return results


@app.function(
    gpu="L40S",
    image=image,
    timeout=4 * 60 * 60,
    volumes={"/root/artifacts": volume},
)
def evaluate_qwen_ensemble_adapters(
    mode: str = "verifier-binary",
    lambda_slug: str = "lambda_0p125",
    evalplus_slug: str = "qwen25coder_7b_vs_sonnet46",
    seeds: list[int] | None = None,
    model: str = "Qwen/Qwen3.5-0.8B",
) -> dict:
    """Run five-seed probability ensembling with validation recalibration."""
    seeds = seeds or [0, 1, 2, 3, 4]
    output_dir = (
        Path("/root/artifacts")
        / "qwen_router_ensemble"
        / mode
        / lambda_slug
    )
    subprocess.run(
        [
            "python",
            "scripts/21_evaluate_qwen_ensemble.py",
            "--dataset-dir",
            f"data/router_datasets/{mode}/{lambda_slug}",
            "--evalplus-dir",
            str(Path("/root/artifacts") / "evalplus_generalization" / evalplus_slug),
            "--adapter-root",
            str(Path("/root/artifacts") / "qwen_router" / mode / lambda_slug),
            "--output-dir",
            str(output_dir),
            "--model",
            model,
            "--lambda",
            "0.125",
            "--seeds",
            *[str(seed) for seed in seeds],
        ],
        cwd="/root/project",
        env={**os.environ, "PYTHONPATH": "/root/project"},
        check=True,
    )
    summary_path = output_dir / "summary.json"
    _write_summary(mode, f"{lambda_slug}_ensemble_summary.json", [json.loads(summary_path.read_text(encoding="utf-8"))])
    volume.commit()
    return {
        "output_dir": str(output_dir),
        "summary": json.loads(summary_path.read_text(encoding="utf-8")),
    }


@app.function(
    gpu="L40S",
    image=image,
    timeout=4 * 60 * 60,
    volumes={"/root/artifacts": volume},
)
def evaluate_evalplus_sonnet_adapters(
    mode: str = "verifier-binary",
    lambda_slug: str = "lambda_0p125",
    evalplus_slug: str = "qwen25coder_7b_vs_sonnet46",
    output_slug: str = "lambda_0p125_mbpp_threshold",
    model: str = "Qwen/Qwen3.5-0.8B",
) -> dict:
    output_dir = (
        Path("/root/artifacts")
        / "qwen_router_evalplus"
        / "sonnet46"
        / output_slug
    )
    subprocess.run(
        [
            "python",
            "scripts/19_evaluate_qwen_router_evalplus.py",
            "--evalplus-dir",
            str(Path("/root/artifacts") / "evalplus_generalization" / evalplus_slug),
            "--adapter-root",
            str(Path("/root/artifacts") / "qwen_router" / mode / lambda_slug),
            "--output-dir",
            str(output_dir),
            "--model",
            model,
            "--lambda",
            "0.125",
        ],
        cwd="/root/project",
        env={**os.environ, "PYTHONPATH": "/root/project"},
        check=True,
    )
    volume.commit()
    return {
        "output_dir": str(output_dir),
        "summary": json.loads((output_dir / "summary.json").read_text(encoding="utf-8")),
    }


def _write_summary(mode: str, filename: str, results: list[dict]) -> None:
    summary_dir = Path("/root/artifacts") / "qwen_router" / mode
    summary_dir.mkdir(parents=True, exist_ok=True)
    (summary_dir / filename).write_text(
        json.dumps(results, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _train_once(mode: str, lambda_slug: str, seed: int, model: str) -> dict:
    output_dir = Path("/root/artifacts") / "qwen_router" / mode / lambda_slug / f"seed_{seed}"
    subprocess.run(
        [
            "python",
            "scripts/11_train_qwen_router.py",
            "--dataset-dir",
            f"data/router_datasets/{mode}/{lambda_slug}",
            "--output-dir",
            str(output_dir),
            "--model",
            model,
            "--seed",
            str(seed),
        ],
        cwd="/root/project",
        env={**os.environ, "PYTHONPATH": "/root/project"},
        check=True,
    )
    return json.loads((output_dir / "metrics.json").read_text(encoding="utf-8"))


@app.local_entrypoint()
def main(
    mode: str = "verifier-binary",
    lambda_slug: str = "lambda_0p5",
    seed: int = 0,
    model: str = "Qwen/Qwen3.5-0.8B",
    run_smoke_sweep: bool = False,
    run_multiseed_sweep: bool = False,
    run_frontier_sweep: bool = False,
    run_lambda_0p125_multiseed_sweep: bool = False,
    run_reinforce_smoke: bool = False,
    run_corrected_sft_reevaluation: bool = False,
    run_reinforce_multiseed_sweep: bool = False,
    run_reinforce_ablation_sweep: bool = False,
    spawn_reinforce_ablation_sweep: bool = False,
    run_evalplus_sonnet_eval: bool = False,
    spawn_evalplus_sonnet_eval: bool = False,
    run_qwen_ensemble_eval: bool = False,
    spawn_qwen_ensemble_eval: bool = False,
) -> None:
    if run_smoke_sweep:
        print(json.dumps(sweep_smoke.remote(mode, seed=seed, model=model), indent=2, sort_keys=True))
    elif run_multiseed_sweep:
        print(json.dumps(sweep_multiseed.remote(mode, model=model), indent=2, sort_keys=True))
    elif run_frontier_sweep:
        print(json.dumps(sweep_frontier.remote(mode, seed=seed, model=model), indent=2, sort_keys=True))
    elif run_lambda_0p125_multiseed_sweep:
        print(json.dumps(sweep_lambda_0p125_multiseed.remote(mode, model=model), indent=2, sort_keys=True))
    elif run_reinforce_smoke:
        print(json.dumps(train_reinforce_smoke.remote(mode, model=model), indent=2, sort_keys=True))
    elif run_corrected_sft_reevaluation:
        print(json.dumps(reevaluate_sft_adapters.remote(mode, model=model), indent=2, sort_keys=True))
    elif run_reinforce_multiseed_sweep:
        print(json.dumps(sweep_reinforce_multiseed.remote(mode, model=model), indent=2, sort_keys=True))
    elif run_reinforce_ablation_sweep:
        print(json.dumps(sweep_reinforce_ablations.remote(mode, model=model), indent=2, sort_keys=True))
    elif spawn_reinforce_ablation_sweep:
        call = sweep_reinforce_ablations.spawn(mode, model=model)
        print(json.dumps({"function_call_id": getattr(call, "object_id", str(call))}, indent=2))
    elif run_evalplus_sonnet_eval:
        print(json.dumps(evaluate_evalplus_sonnet_adapters.remote(mode=mode, model=model), indent=2, sort_keys=True))
    elif spawn_evalplus_sonnet_eval:
        call = evaluate_evalplus_sonnet_adapters.spawn(mode=mode, model=model)
        print(json.dumps({"function_call_id": getattr(call, "object_id", str(call))}, indent=2))
    elif run_qwen_ensemble_eval:
        print(json.dumps(evaluate_qwen_ensemble_adapters.remote(mode=mode, model=model), indent=2, sort_keys=True))
    elif spawn_qwen_ensemble_eval:
        call = evaluate_qwen_ensemble_adapters.spawn(mode=mode, model=model)
        print(json.dumps({"function_call_id": getattr(call, "object_id", str(call))}, indent=2))
    else:
        print(json.dumps(train.remote(mode, lambda_slug, seed, model), indent=2, sort_keys=True))
