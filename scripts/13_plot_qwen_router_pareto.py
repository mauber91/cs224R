#!/usr/bin/env python3
"""Plot the held-out verifier-aware Qwen router cost-quality frontier."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = PROJECT_ROOT / "data" / "router_datasets" / "verifier-binary"
RAW_DATA = PROJECT_ROOT / "data" / "mbpp_visible_hidden_qwen.csv"
QWEN_RESULTS = PROJECT_ROOT / "results" / "qwen_router.csv"
QWEN_REINFORCE_RESULTS = PROJECT_ROOT / "results" / "qwen_reinforce_router.csv"
DEFAULT_OUTPUT = PROJECT_ROOT / "results" / "qwen_router_pareto.png"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--qwen-results", type=Path, default=QWEN_RESULTS)
    p.add_argument("--qwen-reinforce-results", type=Path, default=QWEN_REINFORCE_RESULTS)
    p.add_argument("--dataset-root", type=Path, default=DATASET_ROOT)
    p.add_argument("--raw-data", type=Path, default=RAW_DATA)
    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = p.parse_args()

    rows = load_jsonl(args.dataset_root / "lambda_0" / "test.jsonl")
    qwen = pd.read_csv(args.qwen_results)
    qwen_reinforce = (
        pd.read_csv(args.qwen_reinforce_results)
        if args.qwen_reinforce_results.exists()
        else pd.DataFrame()
    )
    refs = reference_points(rows, args.raw_data)
    oracle = oracle_frontier(args.dataset_root)
    output = plot_pareto(qwen, qwen_reinforce, refs, oracle, args.output)
    print(f"Wrote {output}")
    print(f"Wrote {output.with_suffix('.pdf')}")


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def reference_points(rows: list[dict], raw_data: Path) -> dict[str, tuple[float, float]]:
    accept_cost = np.array([row["accept_cost_norm"] for row in rows], dtype=float)
    accept_score = np.array([row["accept_score"] for row in rows], dtype=float)
    api_cost = np.array([row["escalate_cost_norm"] for row in rows], dtype=float)
    api_score = np.array([row["escalate_score"] for row in rows], dtype=float)

    task_ids = {row["task_id"] for row in rows}
    raw = pd.read_csv(raw_data)
    test = raw[raw["task_id"].isin(task_ids)].copy()
    actions = test["cheap_visible_score"].astype(float) < 1.0
    cascade_cost = test["cheap_cost_norm"].astype(float) + np.where(
        actions,
        test["expensive_cost_norm"].astype(float),
        0.0,
    )
    cascade_score = np.where(
        actions,
        test["expensive_hidden_score"].astype(float),
        test["cheap_hidden_score"].astype(float),
    )
    return {
        "always local": (float(accept_cost.mean()), float(accept_score.mean())),
        "always API": (float(api_cost.mean()), float(api_score.mean())),
        "cheap-then-escalate": (float(cascade_cost.mean()), float(cascade_score.mean())),
    }


def oracle_frontier(dataset_root: Path) -> pd.DataFrame:
    records = []
    for path in sorted(dataset_root.glob("lambda_*/test.jsonl")):
        rows = load_jsonl(path)
        use_api = np.array(
            [row["escalate_reward"] > row["accept_reward"] for row in rows],
            dtype=bool,
        )
        costs = np.array(
            [
                row["escalate_cost_norm"] if escalate else row["accept_cost_norm"]
                for row, escalate in zip(rows, use_api, strict=True)
            ],
            dtype=float,
        )
        scores = np.array(
            [
                row["escalate_score"] if escalate else row["accept_score"]
                for row, escalate in zip(rows, use_api, strict=True)
            ],
            dtype=float,
        )
        records.append(
            {
                "lambda": float(rows[0]["lambda"]),
                "avg_cost_norm": float(costs.mean()),
                "avg_score": float(scores.mean()),
            }
        )
    return pd.DataFrame(records).sort_values("avg_cost_norm")


def plot_pareto(
    qwen: pd.DataFrame,
    qwen_reinforce: pd.DataFrame,
    refs: dict[str, tuple[float, float]],
    oracle: pd.DataFrame,
    output: Path,
) -> Path:
    grouped = (
        qwen.groupby("lambda", as_index=False)
        .agg(
            avg_cost_norm=("avg_cost_norm", "mean"),
            avg_score=("avg_score", "mean"),
            cost_std=("avg_cost_norm", "std"),
            score_std=("avg_score", "std"),
            seeds=("seed", "count"),
        )
        .fillna({"cost_std": 0.0, "score_std": 0.0})
        .sort_values("avg_cost_norm")
    )

    fig, ax = plt.subplots(figsize=(7.4, 5.2))

    ax.plot(
        oracle["avg_cost_norm"],
        oracle["avg_score"],
        color="#2ca02c",
        marker="o",
        markersize=5,
        linewidth=2.2,
        label="verifier oracle",
        zorder=5,
    )
    ax.scatter(
        qwen["avg_cost_norm"],
        qwen["avg_score"],
        color="#9467bd",
        marker="x",
        s=28,
        alpha=0.38,
        linewidths=1.0,
        label="Qwen LoRA seeds",
        zorder=4,
    )
    ax.plot(
        grouped["avg_cost_norm"],
        grouped["avg_score"],
        color="#6f42c1",
        marker="D",
        markersize=5.5,
        linewidth=1.8,
        linestyle="--",
        label="Qwen3.5-0.8B LoRA mean",
        zorder=6,
    )
    ax.errorbar(
        grouped["avg_cost_norm"],
        grouped["avg_score"],
        xerr=grouped["cost_std"],
        yerr=grouped["score_std"],
        fmt="none",
        ecolor="#9467bd",
        elinewidth=1.0,
        capsize=3,
        alpha=0.7,
        zorder=3,
    )
    if not qwen_reinforce.empty:
        ax.scatter(
            qwen_reinforce["avg_cost_norm"],
            qwen_reinforce["avg_score"],
            color="#e377c2",
            edgecolors="#9c2f83",
            marker="*",
            s=145,
            linewidths=0.8,
            label="Qwen LoRA + REINFORCE",
            zorder=8,
        )

    styles = {
        "always local": dict(marker="s", color="#1f77b4", facecolors="none", s=78),
        "always API": dict(marker="^", color="#ff7f0e", facecolors="#ff7f0e", s=78),
        "cheap-then-escalate": dict(marker="P", color="#d62728", facecolors="#d62728", s=82),
    }
    for label, (cost, score) in refs.items():
        style = styles[label]
        ax.scatter(
            [cost],
            [score],
            marker=style["marker"],
            s=style["s"],
            facecolors=style["facecolors"],
            edgecolors=style["color"],
            linewidths=1.4,
            label=label,
            zorder=7,
        )

    label_offsets = {
        0.05: (-8, -20),
        0.1: (10, -16),
        0.125: (8, -21),
        0.15: (14, -18),
        0.175: (-10, 10),
        0.2: (14, 8),
        0.5: (12, -14),
    }
    for _, row in grouped.iterrows():
        ax.annotate(
            f"{row['lambda']:g}",
            (row["avg_cost_norm"], row["avg_score"]),
            xytext=label_offsets.get(float(row["lambda"]), (5, -12)),
            textcoords="offset points",
            fontsize=7.5,
            color="#5b329b",
        )

    ax.set_xlabel("Average normalized sequential cost")
    ax.set_ylabel("Hidden-test mean score")
    ax.set_title("Verifier-aware cost-quality tradeoff (held-out MBPP sanitized)")
    ax.grid(True, alpha=0.28)
    ax.legend(fontsize=8, loc="lower right")
    ax.set_xlim(left=-0.045)
    ax.set_ylim(bottom=min(0.82, float(grouped["avg_score"].min()) - 0.01), top=0.99)
    ax.text(
        0.01,
        0.985,
        "Qwen labels show cost penalty lambda; error bars are sample SD where n=5.",
        transform=ax.transAxes,
        fontsize=7.5,
        va="top",
        color="#444444",
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output, dpi=220)
    fig.savefig(output.with_suffix(".pdf"))
    plt.close(fig)
    return output


if __name__ == "__main__":
    main()
