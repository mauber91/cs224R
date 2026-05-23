"""Figures for milestone report."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

# Fixed styles so oracle / always_cheap overlap stays readable in the PDF.
POLICY_STYLES: dict[str, dict] = {
    "oracle": {
        "color": "#2ca02c",
        "marker": "o",
        "markersize": 5,
        "linewidth": 1.8,
        "linestyle": "-",
        "zorder": 5,
        "curve": True,
    },
    "supervised_router": {
        "color": "#17becf",
        "marker": "D",
        "markersize": 4,
        "linewidth": 1.5,
        "linestyle": "--",
        "zorder": 4,
        "curve": True,
    },
    "always_cheap": {
        "color": "#1f77b4",
        "marker": "s",
        "markersize": 7,
        "facecolors": "none",
        "edgecolors": "#1f77b4",
        "linewidths": 1.5,
        "zorder": 6,
        "curve": False,
    },
    "always_expensive": {
        "color": "#ff7f0e",
        "marker": "^",
        "markersize": 7,
        "facecolors": "#ff7f0e",
        "edgecolors": "#cc6600",
        "linewidths": 0.8,
        "zorder": 3,
        "curve": False,
    },
    "prompt_length_heuristic": {
        "color": "#9467bd",
        "marker": "D",
        "markersize": 6,
        "facecolors": "#9467bd",
        "edgecolors": "#6b4c8a",
        "linewidths": 0.8,
        "zorder": 3,
        "curve": False,
    },
    "random_matched": {
        "color": "#d62728",
        "marker": "x",
        "markersize": 5,
        "linewidth": 1.2,
        "linestyle": ":",
        "zorder": 2,
        "curve": True,
    },
}

PLOT_ORDER = (
    "always_cheap",
    "always_expensive",
    "random_matched",
    "prompt_length_heuristic",
    "oracle",
    "supervised_router",
)


def _dedupe_points(grp: pd.DataFrame) -> pd.DataFrame:
    """One marker per unique (cost, pass) for fixed policies repeated across λ."""
    return grp.drop_duplicates(subset=["avg_cost_norm", "pass_rate"])


def plot_pareto(baselines: pd.DataFrame, out_path: Path) -> None:
    """Cost vs pass rate scatter from baselines.csv."""
    fig, ax = plt.subplots(figsize=(5, 3.5))
    policies = [p for p in PLOT_ORDER if p in baselines["policy"].unique()]
    policies += sorted(set(baselines["policy"].unique()) - set(policies))

    for policy in policies:
        grp = baselines[baselines["policy"] == policy].sort_values("lambda")
        style = POLICY_STYLES.get(
            policy,
            {
                "color": "gray",
                "marker": "o",
                "markersize": 5,
                "linewidth": 1.0,
                "linestyle": "-",
                "zorder": 1,
                "curve": False,
            },
        )
        color = style["color"]
        marker = style["marker"]
        zorder = style.get("zorder", 1)

        if style.get("curve") and len(grp) > 1:
            ax.plot(
                grp["avg_cost_norm"],
                grp["pass_rate"],
                color=color,
                marker=marker,
                markersize=style.get("markersize", 5),
                linestyle=style.get("linestyle", "-"),
                linewidth=style.get("linewidth", 1.5),
                markerfacecolor=color if marker not in ("x", "+") else color,
                markeredgecolor=color,
                label=policy,
                zorder=zorder,
            )
        else:
            pts = _dedupe_points(grp)
            scatter_kw: dict = {
                "label": policy,
                "s": (style.get("markersize", 6) ** 2) * 1.1,
                "c": style.get("facecolors", color),
                "marker": marker,
                "edgecolors": style.get("edgecolors", color),
                "linewidths": style.get("linewidths", 0.8),
                "zorder": zorder,
            }
            ax.scatter(pts["avg_cost_norm"], pts["pass_rate"], **scatter_kw)

    ax.set_xlabel("Average normalized cost")
    ax.set_ylabel("Pass rate")
    ax.set_title("Cost–quality tradeoff (MBPP sanitized)")
    ax.legend(fontsize=7, loc="lower right")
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
