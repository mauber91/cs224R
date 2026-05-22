"""Figures for milestone report."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def plot_pareto(baselines: pd.DataFrame, out_path: Path) -> None:
    """Cost vs pass rate scatter from baselines.csv."""
    fig, ax = plt.subplots(figsize=(5, 3.5))
    for policy, grp in baselines.groupby("policy"):
        grp = grp.sort_values("lambda")
        if len(grp) > 1 and policy in ("oracle", "supervised_router"):
            ax.plot(
                grp["avg_cost_norm"],
                grp["pass_rate"],
                marker="o",
                label=policy,
                linewidth=1.5,
            )
        else:
            ax.scatter(
                grp["avg_cost_norm"],
                grp["pass_rate"],
                label=policy,
                s=40,
            )
    ax.set_xlabel("Average normalized cost")
    ax.set_ylabel("Pass rate")
    ax.set_title("Cost–quality tradeoff (MBPP sanitized)")
    ax.legend(fontsize=7, loc="best")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_score_gap(df: pd.DataFrame, out_path: Path) -> None:
    gap = df["expensive_score"].astype(float) - df["cheap_score"].astype(float)
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.hist(gap, bins=30, edgecolor="black", alpha=0.7)
    ax.set_xlabel("expensive_score − cheap_score")
    ax.set_ylabel("Count")
    ax.set_title("Per-task score gap")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
