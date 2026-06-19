"""Five-seed probability ensembling and validation recalibration for Qwen routers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from routing.bootstrap import paired_bootstrap_policy_metrics
from routing.qwen_router import DEFAULT_QWEN_ROUTER, escalate_probability
from routing.router_calibration import calibrate_threshold, evaluate_rows
from routing.semantic_router import load_jsonl_rows, predictions_to_eval_df


def average_escalate_probabilities(prob_arrays: list[np.ndarray]) -> np.ndarray:
    """Average P(API) across seed adapters row-wise."""
    if not prob_arrays:
        raise ValueError("prob_arrays must be non-empty")
    stacked = np.stack(prob_arrays, axis=0)
    return stacked.mean(axis=0)


def load_qwen_adapter(
    adapter_dir: Path,
    *,
    model_name: str = DEFAULT_QWEN_ROUTER,
) -> tuple[PeftModel, AutoTokenizer]:
    tokenizer = AutoTokenizer.from_pretrained(adapter_dir, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    base = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        trust_remote_code=True,
    )
    model = PeftModel.from_pretrained(base, adapter_dir)
    if torch.cuda.is_available():
        model = model.cuda()
    model.eval()
    return model, tokenizer


def unload_qwen_adapter(model, tokenizer) -> None:
    del model
    del tokenizer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def ensemble_escalate_probabilities(
    *,
    adapter_dirs: list[Path],
    rows_by_split: dict[str, list[dict]],
    model_name: str = DEFAULT_QWEN_ROUTER,
    max_length: int = 1024,
    batch_size: int = 8,
) -> dict[str, np.ndarray]:
    """Score each adapter once per split and return mean P(API) per split."""
    per_split: dict[str, list[np.ndarray]] = {split: [] for split in rows_by_split}
    for adapter_dir in adapter_dirs:
        model, tokenizer = load_qwen_adapter(adapter_dir, model_name=model_name)
        for split, rows in rows_by_split.items():
            per_split[split].append(
                escalate_probability(
                    model,
                    tokenizer,
                    rows,
                    max_length=max_length,
                    batch_size=batch_size,
                )
            )
        unload_qwen_adapter(model, tokenizer)
    return {
        split: average_escalate_probabilities(arrays)
        for split, arrays in per_split.items()
    }


def evaluate_single_seed(
    *,
    adapter_dir: Path,
    validation_rows: list[dict],
    test_rows: list[dict],
    model_name: str = DEFAULT_QWEN_ROUTER,
    max_length: int = 1024,
    batch_size: int = 8,
    lam: float = 0.0,
    bootstrap_resamples: int = 2000,
    seed: int = 0,
) -> dict:
    """Calibrate one adapter on validation and evaluate on test."""
    model, tokenizer = load_qwen_adapter(adapter_dir, model_name=model_name)
    validation_probability = escalate_probability(
        model,
        tokenizer,
        validation_rows,
        max_length=max_length,
        batch_size=batch_size,
    )
    threshold, calibration_reward = calibrate_threshold(
        validation_rows,
        validation_probability,
    )
    test_probability = escalate_probability(
        model,
        tokenizer,
        test_rows,
        max_length=max_length,
        batch_size=batch_size,
    )
    unload_qwen_adapter(model, tokenizer)
    metrics, predictions = evaluate_rows(test_rows, test_probability, threshold)
    eval_df = predictions_to_eval_df(test_rows, predictions)
    return {
        "policy": "qwen_single_seed",
        "seed": seed,
        "threshold": threshold,
        "calibration_reward": calibration_reward,
        **metrics,
        **paired_bootstrap_policy_metrics(
            eval_df,
            lam,
            n_resamples=bootstrap_resamples,
            seed=seed,
        ),
        "predictions": predictions,
    }


def evaluate_seed_ensemble(
    *,
    adapter_dirs: list[Path],
    validation_rows: list[dict],
    test_rows: list[dict],
    model_name: str = DEFAULT_QWEN_ROUTER,
    max_length: int = 1024,
    batch_size: int = 8,
    lam: float = 0.0,
    bootstrap_resamples: int = 2000,
    seed: int = 0,
) -> dict:
    """Average P(API) across seeds, recalibrate on validation, evaluate on test."""
    probabilities = ensemble_escalate_probabilities(
        adapter_dirs=adapter_dirs,
        rows_by_split={"validation": validation_rows, "test": test_rows},
        model_name=model_name,
        max_length=max_length,
        batch_size=batch_size,
    )
    threshold, calibration_reward = calibrate_threshold(
        validation_rows,
        probabilities["validation"],
    )
    metrics, predictions = evaluate_rows(
        test_rows,
        probabilities["test"],
        threshold,
    )
    eval_df = predictions_to_eval_df(test_rows, predictions)
    return {
        "policy": "qwen_seed_ensemble",
        "n_seeds": len(adapter_dirs),
        "threshold": threshold,
        "calibration_reward": calibration_reward,
        **metrics,
        **paired_bootstrap_policy_metrics(
            eval_df,
            lam,
            n_resamples=bootstrap_resamples,
            seed=seed,
        ),
        "predictions": predictions,
    }


def evaluate_mbpp_router(
    *,
    dataset_dir: Path,
    adapter_root: Path,
    seeds: list[int],
    model_name: str = DEFAULT_QWEN_ROUTER,
    max_length: int = 1024,
    batch_size: int = 8,
    bootstrap_resamples: int = 2000,
) -> dict:
    """Compare per-seed calibrated routers vs a five-seed probability ensemble."""
    validation_rows = load_jsonl_rows(dataset_dir / "validation.jsonl")
    test_rows = load_jsonl_rows(dataset_dir / "test.jsonl")
    lam = float(test_rows[0]["lambda"]) if test_rows else 0.0
    adapter_dirs = [adapter_root / f"seed_{seed}" / "model" for seed in seeds]

    single_seed_records = []
    for seed, adapter_dir in zip(seeds, adapter_dirs, strict=True):
        result = evaluate_single_seed(
            adapter_dir=adapter_dir,
            validation_rows=validation_rows,
            test_rows=test_rows,
            model_name=model_name,
            max_length=max_length,
            batch_size=batch_size,
            lam=lam,
            bootstrap_resamples=bootstrap_resamples,
            seed=seed,
        )
        single_seed_records.append({key: value for key, value in result.items() if key != "predictions"})

    ensemble = evaluate_seed_ensemble(
        adapter_dirs=adapter_dirs,
        validation_rows=validation_rows,
        test_rows=test_rows,
        model_name=model_name,
        max_length=max_length,
        batch_size=batch_size,
        lam=lam,
        bootstrap_resamples=bootstrap_resamples,
        seed=0,
    )
    ensemble_record = {key: value for key, value in ensemble.items() if key != "predictions"}

    single_mean = {
        key: float(np.mean([record[key] for record in single_seed_records]))
        for key in (
            "avg_score",
            "pass_all_rate",
            "avg_cost_norm",
            "avg_reward",
            "escalation_rate",
            "regret_to_oracle",
        )
    }

    return {
        "lambda": lam,
        "dataset": "mbpp_sanitized",
        "single_seed_records": single_seed_records,
        "single_seed_mean": single_mean,
        "ensemble": ensemble_record,
        "ensemble_predictions": ensemble["predictions"],
    }
