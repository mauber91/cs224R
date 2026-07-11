#!/usr/bin/env python3
"""Final-report analyses: local-cost sensitivity, EvalPlus CIs, Qwen recalibration."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np
import pandas as pd

from routing.bootstrap import (
    paired_bootstrap_policy_deltas,
    paired_bootstrap_policy_metrics,
)
from routing.evaluation_protocol import stable_task_split
from routing.metrics import evaluate_policy
from routing.policies import apply_cheap_then_escalate
from routing.router_calibration import calibrate_threshold, evaluate_rows

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
FINAL_REPORT_DIR = PROJECT_ROOT / "final_report"
FIGURES_DIR = FINAL_REPORT_DIR / "figures"
TABLES_DIR = FINAL_REPORT_DIR / "tables"

LOCAL_COST_FRACTIONS = (0.0, 0.05, 0.10, 0.20)
LAMBDAS = (0.0, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0)
HEADLINE_LAMBDAS = (0.0, 0.5)
PRIMARY_DATASET = "mbpp"
PRIMARY_LAMBDA = 0.125
PRIMARY_QUALITY_NONINFERIORITY_MARGIN = 0.03
EVALPLUS_POLICIES = (
    "always_cheap",
    "always_strong",
    "cheap_then_escalate",
    "oracle_sequential",
)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", type=Path, default=FINAL_REPORT_DIR)
    args = p.parse_args()

    figures = args.output_dir / "figures"
    tables = args.output_dir / "tables"
    figures.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)

    sensitivity_df = run_local_cost_sensitivity(tables, figures)
    bootstrap_df = run_evalplus_bootstrap_cis(tables)
    recalibration_df = run_qwen_recalibration(tables)
    paired_df = run_headline_paired_comparisons(tables, recalibration_df)
    primary_df = run_primary_analysis(tables)

    summary = {
        "local_cost_sensitivity": sensitivity_df.to_dict(orient="records"),
        "evalplus_bootstrap": bootstrap_df.to_dict(orient="records"),
        "qwen_recalibration": recalibration_df.to_dict(orient="records"),
        "headline_paired_comparisons": paired_df.to_dict(orient="records"),
        "primary_analysis": primary_df.to_dict(orient="records"),
    }
    out_json = args.output_dir / "analysis_summary.json"
    out_json.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {out_json}")


def run_local_cost_sensitivity(tables: Path, figures: Path) -> pd.DataFrame:
    raw = pd.read_csv(DATA_DIR / "mbpp_visible_hidden_qwen.csv")
    mean_expensive = float(raw["expensive_cost_norm"].mean())
    mean_latency_ratio = float(
        (raw["cheap_latency"] / raw["expensive_latency"].clip(lower=1e-9)).mean()
    )

    records: list[dict] = []
    for basis in ("fraction_of_api", "latency_ratio"):
        for value in LOCAL_COST_FRACTIONS if basis == "fraction_of_api" else (0.0, mean_latency_ratio):
            df = raw.copy()
            if basis == "fraction_of_api":
                local_unit = value * mean_expensive
                df["cheap_cost_norm"] = local_unit
            else:
                df["cheap_cost_norm"] = (
                    df["cheap_latency"] / df["expensive_latency"].clip(lower=1e-9)
                ) * value
            hidden_df = df.copy()
            hidden_df["cheap_score"] = hidden_df["cheap_hidden_score"]
            hidden_df["expensive_score"] = hidden_df["expensive_hidden_score"]
            cascade = apply_cheap_then_escalate(hidden_df)
            for lam in LAMBDAS:
                metrics = evaluate_policy(cascade, lam)
                records.append(
                    {
                        "policy": "cheap_then_escalate",
                        "cost_basis": basis,
                        "local_cost_setting": float(value),
                        "lambda": lam,
                        **metrics,
                    }
                )

    out = pd.DataFrame(records)
    out.to_csv(tables / "local_cost_sensitivity.csv", index=False)

    headline = out[
        (out["cost_basis"] == "fraction_of_api")
        & (out["lambda"].isin(HEADLINE_LAMBDAS))
    ].copy()
    headline.to_csv(tables / "local_cost_sensitivity_headline.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    # Left: pass rate and absolute cost as local cost grows (lambda-invariant routing).
    left = out[(out["cost_basis"] == "fraction_of_api") & (out["lambda"] == 0.0)]
    ax = axes[0]
    ax.plot(
        left["local_cost_setting"],
        left["pass_rate"],
        marker="o",
        color="tab:blue",
        label="pass rate",
    )
    ax2 = ax.twinx()
    ax2.plot(
        left["local_cost_setting"],
        left["avg_cost_norm"],
        marker="s",
        color="tab:orange",
        label="avg cost",
    )
    ax.set_xlabel("Local cost as fraction of mean API cost")
    ax.set_ylabel("Hidden pass rate")
    ax2.set_ylabel("Avg normalized cost")
    ax.set_title("Pass rate and cost (λ-invariant)")
    ax.set_xticks(list(LOCAL_COST_FRACTIONS))
    ax.grid(alpha=0.3)

    # Right: reward and regret-to-oracle at lambda=0.5 (what actually shifts with cost).
    right = out[(out["cost_basis"] == "fraction_of_api") & (out["lambda"] == 0.5)]
    ax = axes[1]
    ax.plot(
        right["local_cost_setting"],
        right["avg_reward"],
        marker="o",
        color="tab:green",
        label="reward",
    )
    ax3 = ax.twinx()
    ax3.plot(
        right["local_cost_setting"],
        right["regret_to_oracle"],
        marker="s",
        color="tab:red",
        label="regret",
    )
    ax.set_xlabel("Local cost as fraction of mean API cost")
    ax.set_ylabel("Avg reward")
    ax3.set_ylabel("Regret to oracle")
    ax.set_title("Reward and regret (λ = 0.5)")
    ax.set_xticks(list(LOCAL_COST_FRACTIONS))
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(figures / "local_cost_sensitivity.pdf")
    fig.savefig(figures / "local_cost_sensitivity.png", dpi=160)
    plt.close(fig)
    print(f"Wrote {tables / 'local_cost_sensitivity.csv'}")
    return out


def load_evalplus_rows() -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for dataset in ("humaneval", "mbpp"):
        path = RESULTS_DIR / f"evalplus_sonnet46_{dataset}_routing_rows.csv"
        out[dataset] = pd.read_csv(path).to_dict(orient="records")
    out["combined"] = out["humaneval"] + out["mbpp"]
    return out


def policy_frame(rows: list[dict], policy: str, lam: float) -> pd.DataFrame:
    records = []
    for row in rows:
        cheap_score = float(row["cheap_plus_score"])
        strong_score = float(row["strong_plus_score"])
        cheap_cost = float(row["cheap_cost_norm"])
        strong_cost = float(row["strong_cost_norm"])
        if policy == "always_cheap":
            action, score, cost = 0, cheap_score, cheap_cost
        elif policy == "always_strong":
            action, score, cost = 1, strong_score, strong_cost
        elif policy == "cheap_then_escalate":
            action = int(float(row["cheap_base_score"]) < 1.0)
            score = strong_score if action else cheap_score
            cost = cheap_cost + (strong_cost if action else 0.0)
        elif policy == "oracle_sequential":
            accept_reward = cheap_score - lam * cheap_cost
            escalate_reward = strong_score - lam * (cheap_cost + strong_cost)
            action = int(escalate_reward > accept_reward)
            score = strong_score if action else cheap_score
            cost = cheap_cost + (strong_cost if action else 0.0)
        else:
            raise ValueError(policy)
        records.append(
            {
                "task_id": row["task_id"],
                "action": action,
                "score": score,
                "cost_norm": cost,
                "cheap_score": cheap_score,
                "expensive_score": strong_score,
                "cheap_cost_norm": cheap_cost,
                "expensive_cost_norm": strong_cost,
            }
        )
    return pd.DataFrame(records)


def run_evalplus_bootstrap_cis(tables: Path) -> pd.DataFrame:
    rows_by_dataset = load_evalplus_rows()
    records: list[dict] = []
    for dataset, rows in rows_by_dataset.items():
        for lam in LAMBDAS:
            for policy in EVALPLUS_POLICIES:
                frame = policy_frame(rows, policy, lam)
                metrics = {
                    "pass_rate": float(frame["score"].mean()),
                    "avg_cost_norm": float(frame["cost_norm"].mean()),
                    "avg_reward": float(
                        (frame["score"] - lam * frame["cost_norm"]).mean()
                    ),
                    "expensive_call_rate": float(frame["action"].mean()),
                }
                ci = paired_bootstrap_policy_metrics(frame, lam, n_resamples=2000, seed=0)
                records.append(
                    {
                        "dataset": dataset,
                        "policy": policy,
                        "lambda": lam,
                        "n_tasks": len(frame),
                        **metrics,
                        **ci,
                    }
                )
    out = pd.DataFrame(records)
    out.to_csv(tables / "evalplus_bootstrap_cis.csv", index=False)
    headline = out[(out["lambda"].isin(HEADLINE_LAMBDAS)) & (out["dataset"] != "combined")]
    headline.to_csv(tables / "evalplus_bootstrap_headline.csv", index=False)
    print(f"Wrote {tables / 'evalplus_bootstrap_cis.csv'}")
    return out


def build_router_examples(rows: list[dict], lam: float) -> list[dict]:
    examples: list[dict] = []
    for row in rows:
        accept_score = float(row["cheap_plus_score"])
        escalate_score = float(row["strong_plus_score"])
        accept_cost = float(row["cheap_cost_norm"])
        escalate_cost = accept_cost + float(row["strong_cost_norm"])
        accept_reward = accept_score - lam * accept_cost
        escalate_reward = escalate_score - lam * escalate_cost
        base_status = str(row["cheap_base_status"])
        visible_error = "" if base_status == "pass" else base_status
        examples.append(
            {
                "task_id": row["task_id"],
                "accept_score": accept_score,
                "escalate_score": escalate_score,
                "accept_cost_norm": accept_cost,
                "escalate_cost_norm": escalate_cost,
                "accept_reward": accept_reward,
                "escalate_reward": escalate_reward,
                "label": int(escalate_reward > accept_reward),
                "text": (
                    f"[visible verifier]\nscore: {float(row['cheap_base_score']):.6f}\n"
                    f"error: {visible_error}"
                ),
            }
        )
    return examples


def run_qwen_recalibration(tables: Path) -> pd.DataFrame:
    lam = 0.125
    rows_by_dataset = load_evalplus_rows()
    pred_root = RESULTS_DIR / "qwen_evalplus_sonnet46_predictions"
    records: list[dict] = []

    for seed in range(5):
        for dataset in ("humaneval", "mbpp", "combined"):
            rows = rows_by_dataset[dataset if dataset != "combined" else "humaneval"]
            if dataset == "combined":
                rows = rows_by_dataset["humaneval"] + rows_by_dataset["mbpp"]
            examples = build_router_examples(rows, lam)
            pred_path = pred_root / f"{dataset}_seed_{seed}_predictions.jsonl"
            predictions = [
                json.loads(line)
                for line in pred_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            prob_by_task = {row["task_id"]: float(row["escalate_probability"]) for row in predictions}
            for example in examples:
                example["escalate_probability"] = prob_by_task[example["task_id"]]
                example["split"] = stable_task_split(example["task_id"])

            val_rows = [row for row in examples if row["split"] == "validation"]
            test_rows = [row for row in examples if row["split"] == "test"]
            val_prob = np.array([row["escalate_probability"] for row in val_rows], dtype=float)
            test_prob = np.array([row["escalate_probability"] for row in test_rows], dtype=float)

            mbpp_threshold = load_mbpp_threshold(seed)
            mbpp_metrics, _ = evaluate_rows(test_rows, test_prob, mbpp_threshold)
            recal_threshold, _ = calibrate_threshold(val_rows, val_prob)
            recal_metrics, _ = evaluate_rows(test_rows, test_prob, recal_threshold)

            records.append(
                {
                    "dataset": dataset,
                    "seed": seed,
                    "lambda": lam,
                    "mbpp_threshold": mbpp_threshold,
                    "recalibrated_threshold": recal_threshold,
                    "mbpp_calibrated_avg_score": mbpp_metrics["avg_score"],
                    "mbpp_calibrated_avg_cost_norm": mbpp_metrics["avg_cost_norm"],
                    "mbpp_calibrated_avg_reward": mbpp_metrics["avg_reward"],
                    "mbpp_calibrated_escalation_rate": mbpp_metrics["escalation_rate"],
                    "recalibrated_avg_score": recal_metrics["avg_score"],
                    "recalibrated_avg_cost_norm": recal_metrics["avg_cost_norm"],
                    "recalibrated_avg_reward": recal_metrics["avg_reward"],
                    "recalibrated_escalation_rate": recal_metrics["escalation_rate"],
                    "n_validation": len(val_rows),
                    "n_test": len(test_rows),
                }
            )

    out = pd.DataFrame(records)
    out.to_csv(tables / "qwen_evalplus_recalibration.csv", index=False)
    summary = (
        out.groupby("dataset", as_index=False)[
            [
                "mbpp_calibrated_avg_score",
                "mbpp_calibrated_avg_reward",
                "recalibrated_avg_score",
                "recalibrated_avg_reward",
            ]
        ]
        .mean()
        .round(4)
    )
    summary.to_csv(tables / "qwen_evalplus_recalibration_summary.csv", index=False)
    print(f"Wrote {tables / 'qwen_evalplus_recalibration.csv'}")
    return out


def run_headline_paired_comparisons(
    tables: Path,
    recalibration: pd.DataFrame,
) -> pd.DataFrame:
    """Compare headline policies using paired task-level bootstrap deltas."""
    rows_by_dataset = load_evalplus_rows()
    records: list[dict] = []

    for dataset in ("humaneval", "mbpp"):
        rows = rows_by_dataset[dataset]
        left = policy_frame(rows, "cheap_then_escalate", lam=0.0)
        right = policy_frame(rows, "always_strong", lam=0.0)
        records.append(
            {
                "comparison": "cheap_then_escalate_minus_always_strong",
                "dataset": dataset,
                "lambda": 0.0,
                "uncertainty": "paired_task_bootstrap",
                **paired_bootstrap_policy_deltas(
                    left,
                    right,
                    lam=0.0,
                    n_resamples=2000,
                    seed=0,
                ),
            }
        )

    lam = 0.125
    for dataset in ("humaneval", "mbpp", "combined"):
        rows = rows_by_dataset[dataset]
        examples = build_router_examples(rows, lam)
        for example in examples:
            example["split"] = stable_task_split(example["task_id"])
        test_rows = [row for row in examples if row["split"] == "test"]
        test_ids = {row["task_id"] for row in test_rows}

        seed_frames: list[pd.DataFrame] = []
        for router_seed in range(5):
            threshold_row = recalibration[
                (recalibration["dataset"] == dataset)
                & (recalibration["seed"] == router_seed)
            ]
            if len(threshold_row) != 1:
                raise ValueError(
                    f"expected one recalibration row for {dataset=} {router_seed=}"
                )
            threshold = float(threshold_row.iloc[0]["recalibrated_threshold"])
            pred_path = (
                RESULTS_DIR
                / "qwen_evalplus_sonnet46_predictions"
                / f"{dataset}_seed_{router_seed}_predictions.jsonl"
            )
            probability_by_task = {
                row["task_id"]: float(row["escalate_probability"])
                for row in (
                    json.loads(line)
                    for line in pred_path.read_text(encoding="utf-8").splitlines()
                    if line.strip()
                )
            }
            if not test_ids <= probability_by_task.keys():
                missing = sorted(test_ids - probability_by_task.keys())
                raise ValueError(f"missing Qwen probabilities: {missing[:5]}")
            probabilities = np.array(
                [probability_by_task[row["task_id"]] for row in test_rows],
                dtype=float,
            )
            _, predictions = evaluate_rows(test_rows, probabilities, threshold)
            seed_frames.append(pd.DataFrame(predictions))

        qwen_mean = (
            pd.concat(seed_frames, ignore_index=True)
            .groupby("task_id", as_index=False)[["score", "cost_norm", "action"]]
            .mean()
        )
        cascade = policy_frame(rows, "cheap_then_escalate", lam=lam)
        cascade = cascade[cascade["task_id"].isin(test_ids)].copy()
        records.append(
            {
                "comparison": "qwen_recalibrated_5seed_mean_minus_cheap_then_escalate",
                "dataset": dataset,
                "lambda": lam,
                "uncertainty": "paired_task_bootstrap_conditional_on_5_router_seeds",
                **paired_bootstrap_policy_deltas(
                    qwen_mean,
                    cascade,
                    lam=lam,
                    n_resamples=2000,
                    seed=0,
                ),
            }
        )

    out = pd.DataFrame(records)
    out.to_csv(tables / "headline_paired_comparisons.csv", index=False)
    print(f"Wrote {tables / 'headline_paired_comparisons.csv'}")
    return out


def run_primary_analysis(tables: Path) -> pd.DataFrame:
    """Evaluate the post-hoc publication-designated primary comparison."""
    rows = load_evalplus_rows()[PRIMARY_DATASET]
    cascade = policy_frame(rows, "cheap_then_escalate", lam=PRIMARY_LAMBDA)
    strong = policy_frame(rows, "always_strong", lam=PRIMARY_LAMBDA)
    deltas = paired_bootstrap_policy_deltas(
        cascade,
        strong,
        lam=PRIMARY_LAMBDA,
        n_resamples=2000,
        seed=0,
    )
    quality_ci_low = float(deltas["pass_rate_delta_ci_low"])
    reward_ci_low = float(deltas["avg_reward_delta_ci_low"])
    record = {
        "designation": "post_hoc_publication_revision",
        "dataset": PRIMARY_DATASET,
        "comparison": "cheap_then_escalate_minus_always_strong",
        "primary_endpoint": "avg_reward_delta",
        "quality_guardrail": "pass_rate_delta",
        "lambda": PRIMARY_LAMBDA,
        "quality_noninferiority_margin": PRIMARY_QUALITY_NONINFERIORITY_MARGIN,
        "quality_noninferior": bool(
            quality_ci_low > -PRIMARY_QUALITY_NONINFERIORITY_MARGIN
        ),
        "reward_improvement_detected": bool(reward_ci_low > 0.0),
        "uncertainty": "paired_task_bootstrap_two_sided_95pct_ci",
        **deltas,
    }
    out = pd.DataFrame([record])
    out.to_csv(tables / "primary_analysis.csv", index=False)
    print(f"Wrote {tables / 'primary_analysis.csv'}")
    return out


def load_mbpp_threshold(seed: int) -> float:
    qwen = json.loads(
        (RESULTS_DIR / "qwen_evalplus_sonnet46.json").read_text(encoding="utf-8")
    )
    for row in qwen:
        if row["seed"] == seed and row["dataset"] == "combined":
            return float(row["threshold"])
    raise KeyError(seed)


if __name__ == "__main__":
    main()
