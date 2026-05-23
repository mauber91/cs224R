"""Figures for milestone report."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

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


def _lambda_tick_labels(values: list[float]) -> list[str]:
    out: list[str] = []
    for x in values:
        if x == 0.0:
            out.append("0")
        elif x == int(x):
            out.append(str(int(x)))
        else:
            out.append(f"{x:g}")
    return out


def plot_regret_vs_lambda(baselines: pd.DataFrame, out_path: Path) -> None:
    """Regret-to-oracle vs λ for each baseline (oracle omitted; regret is always 0)."""
    lam_ticks = sorted(baselines["lambda"].unique())
    lam_to_x = {lam: i for i, lam in enumerate(lam_ticks)}

    fig, ax = plt.subplots(figsize=(5.2, 3.5))
    policies = [p for p in PLOT_ORDER if p in baselines["policy"].unique() and p != "oracle"]
    policies += sorted(
        set(baselines["policy"].unique()) - set(policies) - {"oracle"}
    )

    for policy in policies:
        grp = baselines[baselines["policy"] == policy].sort_values("lambda")
        if grp.empty:
            continue
        style = POLICY_STYLES.get(
            policy,
            {
                "color": "gray",
                "marker": "o",
                "markersize": 5,
                "linewidth": 1.0,
                "linestyle": "-",
                "zorder": 1,
            },
        )
        xs = [lam_to_x[lam] for lam in grp["lambda"]]
        ax.plot(
            xs,
            grp["regret_to_oracle"],
            color=style["color"],
            marker=style["marker"],
            markersize=style.get("markersize", 5),
            linestyle=style.get("linestyle", "-"),
            linewidth=style.get("linewidth", 1.5),
            markerfacecolor=style.get("facecolors", style["color"]),
            markeredgecolor=style.get("edgecolors", style["color"]),
            label=policy,
            zorder=style.get("zorder", 1),
        )

    ax.axhline(0, color="#2ca02c", linestyle="--", linewidth=1, alpha=0.6, label="oracle")
    ax.set_xlabel(r"Cost penalty $\lambda$ (pre-registered grid)")
    ax.set_ylabel("Regret to oracle")
    ax.set_title("Regret vs. $\\lambda$ (reward = score $-$ $\\lambda \\cdot$ cost)")
    ax.set_xticks(range(len(lam_ticks)))
    ax.set_xticklabels(_lambda_tick_labels(lam_ticks), rotation=35, ha="right")
    ax.set_xlim(-0.15, len(lam_ticks) - 0.85)
    ax.legend(fontsize=7, loc="upper left")
    ax.grid(True, axis="y", alpha=0.3)
    fig.subplots_adjust(bottom=0.22)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_score_gap(df: pd.DataFrame, out_path: Path) -> None:
    """Histogram of per-task expensive_score − cheap_score."""
    gap = df["expensive_score"].astype(float) - df["cheap_score"].astype(float)
    pos = gap[gap > 0]
    neg = gap[gap < 0]
    n_exp_wins = len(pos)
    n_cheap_wins = len(neg)
    n_ties = int((gap == 0).sum())

    fig, ax = plt.subplots(figsize=(5, 3.2))
    if len(neg):
        ax.hist(
            neg,
            bins=12,
            range=(-1.05, -0.001),
            color="#1f77b4",
            edgecolor="#1f4a7a",
            alpha=0.85,
        )
    if len(pos):
        ax.hist(
            pos,
            bins=12,
            range=(0.001, 1.05),
            color="#ff7f0e",
            edgecolor="#cc6600",
            alpha=0.85,
        )
    if n_ties:
        ax.bar(
            0,
            n_ties,
            width=0.04,
            color="#888888",
            edgecolor="black",
            linewidth=0.5,
            align="center",
            zorder=3,
        )

    ax.axvline(0, color="black", linestyle="--", linewidth=0.8)
    ax.set_xlabel("expensive_score − cheap_score (per task)")
    ax.set_ylabel("Count")
    ax.set_title("Per-task score gap (routing opportunity)")
    legend_handles = [
        Line2D([0], [0], color="#ff7f0e", lw=6, label=f"expensive better ({n_exp_wins})"),
        Line2D([0], [0], color="#1f77b4", lw=6, label=f"cheap better ({n_cheap_wins})"),
        Line2D([0], [0], color="#888888", lw=6, label=f"tie ({n_ties})"),
    ]
    ax.legend(handles=legend_handles, fontsize=7, loc="upper right")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_pareto_oracle_labeled(
    baselines: pd.DataFrame,
    out_path: Path,
    *,
    lambdas: tuple[float, ...] | None = None,
) -> None:
    """Oracle frontier only, each point labeled with its λ (shows how λ moves along the curve)."""
    oracle = baselines[baselines["policy"] == "oracle"].sort_values("lambda")
    if lambdas is not None:
        oracle = oracle[oracle["lambda"].isin(lambdas)]
    fixed = baselines[baselines["policy"].isin(("always_cheap", "always_expensive"))]
    fixed = fixed.drop_duplicates(subset=["policy", "avg_cost_norm", "pass_rate"])

    fig, ax = plt.subplots(figsize=(6, 4))
    for _, row in fixed.iterrows():
        policy = row["policy"]
        style = POLICY_STYLES[policy]
        ax.scatter(
            row["avg_cost_norm"],
            row["pass_rate"],
            s=(style.get("markersize", 7) ** 2) * 1.4,
            c=style.get("facecolors", style["color"]),
            marker=style["marker"],
            edgecolors=style.get("edgecolors", style["color"]),
            linewidths=style.get("linewidths", 0.8),
            label=policy,
            zorder=3,
        )

    ax.plot(
        oracle["avg_cost_norm"],
        oracle["pass_rate"],
        color=POLICY_STYLES["oracle"]["color"],
        linewidth=2,
        linestyle="-",
        zorder=4,
    )
    for _, row in oracle.iterrows():
        lam = row["lambda"]
        ax.scatter(
            row["avg_cost_norm"],
            row["pass_rate"],
            s=55,
            c=POLICY_STYLES["oracle"]["color"],
            edgecolors="white",
            linewidths=0.8,
            zorder=5,
        )
        label = "0" if lam == 0 else (f"{lam:g}" if lam >= 0.1 else f"{lam}")
        ax.annotate(
            rf"$\lambda={label}$",
            (row["avg_cost_norm"], row["pass_rate"]),
            textcoords="offset points",
            xytext=(6, 4),
            fontsize=7,
            color="#1a5c1a",
        )

    ax.set_xlabel("Average normalized cost")
    ax.set_ylabel("Pass rate")
    ax.set_title("Oracle frontier: how $\\lambda$ trades cost vs. quality")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(True, alpha=0.3)
    ax.set_xlim(left=-0.02)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_pareto_grid_by_lambda(
    baselines: pd.DataFrame,
    out_path: Path,
    *,
    lambdas: tuple[float, ...] | None = None,
) -> None:
    """One small panel per λ: all policies at that λ (fixed policies + oracle point)."""
    if lambdas is None:
        lambdas = tuple(sorted(baselines["lambda"].unique()))

    n = len(lambdas)
    ncols = 5 if n > 8 else 4
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.0 * ncols, 2.6 * nrows), squeeze=False)
    fixed_policies = ("always_cheap", "always_expensive", "prompt_length_heuristic", "random_matched")

    for idx, lam in enumerate(lambdas):
        ax = axes[idx // ncols][idx % ncols]
        slice_df = baselines[baselines["lambda"] == lam]
        for policy in fixed_policies:
            row = slice_df[slice_df["policy"] == policy]
            if row.empty:
                continue
            row = row.iloc[0]
            style = POLICY_STYLES.get(policy, {"color": "gray", "marker": "o", "markersize": 5})
            ax.scatter(
                row["avg_cost_norm"],
                row["pass_rate"],
                s=(style.get("markersize", 5) ** 2) * 1.0,
                c=style.get("facecolors", style["color"]),
                marker=style["marker"],
                edgecolors=style.get("edgecolors", style["color"]),
                linewidths=0.6,
                label=policy.replace("_", " "),
                zorder=2,
            )
        ora = slice_df[slice_df["policy"] == "oracle"]
        if not ora.empty:
            ora = ora.iloc[0]
            ax.scatter(
                ora["avg_cost_norm"],
                ora["pass_rate"],
                s=90,
                c=POLICY_STYLES["oracle"]["color"],
                marker="*",
                edgecolors="black",
                linewidths=0.5,
                label="oracle",
                zorder=5,
            )
        ax.set_title(rf"$\lambda = {lam:g}$" if lam >= 0.1 or lam == 0 else rf"$\lambda = {lam}$")
        ax.set_xlim(-0.02, 1.05)
        ax.set_ylim(0.78, 1.0)
        ax.grid(True, alpha=0.25)
        ax.tick_params(labelsize=7)
        if idx // ncols == nrows - 1:
            ax.set_xlabel("norm. cost", fontsize=8)
        if idx % ncols == 0:
            ax.set_ylabel("pass rate", fontsize=8)

    for j in range(n, nrows * ncols):
        axes[j // ncols][j % ncols].axis("off")

    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, fontsize=7, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle(
        "Policies at each $\\lambda$  (★ = oracle; reward $= \\mathrm{pass} - \\lambda \\cdot \\mathrm{cost}$)",
        fontsize=10,
        y=1.06,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_pareto_spotlight_lambdas(
    baselines: pd.DataFrame,
    out_dir: Path,
    *,
    spotlight: tuple[float, ...] = (0.0, 0.2, 0.5, 1.0, 2.0, 5.0),
) -> list[Path]:
    """Larger single-λ Pareto plots for selected λ values."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    policies = [p for p in PLOT_ORDER if p in baselines["policy"].unique()]

    for lam in spotlight:
        slice_df = baselines[baselines["lambda"] == lam]
        if slice_df.empty:
            continue
        fig, ax = plt.subplots(figsize=(5.5, 4))
        for policy in policies:
            row = slice_df[slice_df["policy"] == policy]
            if row.empty:
                continue
            row = row.iloc[0]
            style = POLICY_STYLES.get(
                policy,
                {"color": "gray", "marker": "o", "markersize": 6, "zorder": 1},
            )
            size = 120 if policy == "oracle" else (style.get("markersize", 6) ** 2) * 1.3
            marker = "*" if policy == "oracle" else style["marker"]
            ax.scatter(
                row["avg_cost_norm"],
                row["pass_rate"],
                s=size,
                c=style.get("facecolors", style["color"]),
                marker=marker,
                edgecolors=style.get("edgecolors", "black"),
                linewidths=0.8,
                label=policy,
                zorder=style.get("zorder", 1) + (2 if policy == "oracle" else 0),
            )
            ax.annotate(
                policy.replace("_", "\n"),
                (row["avg_cost_norm"], row["pass_rate"]),
                textcoords="offset points",
                xytext=(5, 5),
                fontsize=6,
                alpha=0.85,
            )

        ora = slice_df[slice_df["policy"] == "oracle"].iloc[0]
        ax.set_xlabel("Average normalized cost")
        ax.set_ylabel("Pass rate")
        ax.set_title(
            rf"Cost vs. pass @ $\lambda={lam:g}$  "
            rf"(oracle: {ora['pass_rate']:.1%} pass, "
            rf"{ora['expensive_call_rate']:.1%} expensive)"
        )
        ax.set_xlim(-0.02, 1.05)
        ax.set_ylim(0.78, 1.0)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7, loc="lower right")
        fig.tight_layout()
        tag = str(lam).replace(".", "p")
        path = out_dir / f"pareto_lambda_{tag}.pdf"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        written.append(path)
    return written


def plot_oracle_vs_lambda(
    baselines: pd.DataFrame,
    out_path: Path,
    *,
    lambdas: tuple[float, ...] | None = None,
    x_max: float | None = None,
) -> None:
    """Three stacked curves: oracle pass rate, cost, and expensive-call rate vs λ."""
    oracle = baselines[baselines["policy"] == "oracle"].sort_values("lambda")
    if lambdas is not None:
        oracle = oracle[oracle["lambda"].isin(lambdas)]
    fig, axes = plt.subplots(3, 1, figsize=(5.5, 6), sharex=True)

    axes[0].plot(oracle["lambda"], oracle["pass_rate"], "o-", color="#2ca02c", linewidth=1.8)
    axes[0].axhline(
        baselines[baselines["policy"] == "always_cheap"]["pass_rate"].iloc[0],
        color="#1f77b4",
        linestyle="--",
        linewidth=1,
        label="always_cheap",
    )
    axes[0].axhline(
        baselines[baselines["policy"] == "always_expensive"]["pass_rate"].iloc[0],
        color="#ff7f0e",
        linestyle="--",
        linewidth=1,
        label="always_expensive",
    )
    axes[0].set_ylabel("Pass rate")
    axes[0].legend(fontsize=7)
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(oracle["lambda"], oracle["avg_cost_norm"], "o-", color="#2ca02c", linewidth=1.8)
    axes[1].set_ylabel("Avg norm. cost")
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(
        oracle["lambda"],
        oracle["expensive_call_rate"] * 100,
        "o-",
        color="#2ca02c",
        linewidth=1.8,
    )
    axes[2].set_ylabel("% expensive calls")
    axes[2].set_xlabel(r"Cost penalty $\lambda$")
    axes[2].grid(True, alpha=0.3)
    if x_max is not None:
        for ax in axes:
            ax.set_xlim(0, x_max)

    fig.suptitle("Oracle behavior as $\\lambda$ increases (higher $\\lambda$ → prefer cheap)", fontsize=10)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
