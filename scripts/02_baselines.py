#!/usr/bin/env python3
"""Compute baselines + oracle and write results CSV + Pareto figure."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from routing.config import load_config, load_env
from routing.baselines_compute import (
    EXPLAINER_LAMBDA_VALUES,
    EXPLAINER_SPOTLIGHT_LAMBDAS,
    compute_baselines_df,
)
from routing.metrics import normalize_costs
from routing.plotting import (
    plot_oracle_vs_lambda,
    plot_pareto,
    plot_pareto_grid_by_lambda,
    plot_pareto_oracle_labeled,
    plot_pareto_spotlight_lambdas,
    plot_regret_vs_lambda,
    plot_score_gap,
)
from routing.routing_csv import pass_all_rate, prepare_binary_routing_df

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--input",
        type=Path,
        default=DATA_DIR / "mbpp_routing_qwen.csv",
        help="Routing CSV from 01_collect.py (multi-arm or legacy cheap_*)",
    )
    p.add_argument(
        "--cheap-arm",
        choices=("7b", "9b"),
        default="7b",
        help="Which local arm is 'cheap' for binary routing (default: 7b)",
    )
    p.add_argument("--out-csv", type=Path, default=RESULTS_DIR / "baselines.csv")
    p.add_argument("--out-fig", type=Path, default=RESULTS_DIR / "pareto.pdf")
    p.add_argument(
        "--all-presets",
        action="store_true",
        help="Run baselines for each mbpp_routing_{preset}.csv (except v0)",
    )
    args = p.parse_args()

    load_env()
    cfg = load_config(require_openrouter=False)

    if args.all_presets:
        inputs = sorted(DATA_DIR.glob("mbpp_routing_*.csv"))
        inputs = [p for p in inputs if "v0" not in p.name]
        for path in inputs:
            tag = path.stem.replace("mbpp_routing_", "")
            run_baselines(
                path,
                cheap_arm=args.cheap_arm,
                cfg=cfg,
                out_csv=RESULTS_DIR / f"baselines_{tag}.csv",
                out_fig=RESULTS_DIR / f"pareto_{tag}.pdf",
                gap_fig=RESULTS_DIR / f"score_gap_{tag}.pdf",
                regret_fig=RESULTS_DIR / f"regret_{tag}.pdf",
            )
        return

    run_baselines(
        args.input,
        cheap_arm=args.cheap_arm,
        cfg=cfg,
        out_csv=args.out_csv,
        out_fig=args.out_fig,
        gap_fig=RESULTS_DIR / "score_gap.pdf",
        regret_fig=RESULTS_DIR / "regret_vs_lambda.pdf",
    )


def run_baselines(
    input_path: Path,
    *,
    cheap_arm: str,
    cfg,
    out_csv: Path,
    out_fig: Path,
    gap_fig: Path,
    regret_fig: Path,
) -> None:
    raw = pd.read_csv(input_path)
    if "cheap_score" not in raw.columns:
        raw = prepare_binary_routing_df(raw, cheap_arm=cheap_arm)
    df = normalize_costs(raw)

    print(f"\n=== {input_path.name} (cheap={cheap_arm}) ===")
    print(
        f"  pass@all  cheap={pass_all_rate(df['cheap_score']):.1%}  "
        f"expensive={pass_all_rate(df['expensive_score']):.1%}"
    )
    print(
        f"  mean cost (USD)  cheap={df['cheap_cost_raw'].mean():.6f}  "
        f"expensive={df['expensive_cost_raw'].mean():.6f}"
    )

    baselines = compute_baselines_df(df, cfg.lambda_values)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    baselines.to_csv(out_csv, index=False)
    print(f"Wrote {out_csv}")

    plot_pareto(baselines, out_fig)
    print(f"Wrote {out_fig}")

    plot_regret_vs_lambda(baselines, regret_fig)
    print(f"Wrote {regret_fig}")

    plot_score_gap(df, gap_fig)
    print(f"Wrote {gap_fig}")

    import shutil

    tag = out_csv.stem.replace("baselines_", "")
    lambda_dir = RESULTS_DIR / f"lambda_explainer_{tag}"
    explainer_bl = compute_baselines_df(df, EXPLAINER_LAMBDA_VALUES)
    spotlight_dir = lambda_dir / "spotlight"
    if spotlight_dir.exists():
        shutil.rmtree(spotlight_dir)
    plot_pareto_oracle_labeled(
        explainer_bl,
        lambda_dir / "pareto_oracle_labeled_lambda.pdf",
        lambdas=EXPLAINER_LAMBDA_VALUES,
    )
    plot_pareto_grid_by_lambda(
        explainer_bl,
        lambda_dir / "pareto_grid_by_lambda.pdf",
        lambdas=EXPLAINER_LAMBDA_VALUES,
    )
    plot_oracle_vs_lambda(
        explainer_bl,
        lambda_dir / "oracle_metrics_vs_lambda.pdf",
        lambdas=EXPLAINER_LAMBDA_VALUES,
        x_max=2.05,
    )
    plot_pareto_spotlight_lambdas(
        explainer_bl, spotlight_dir, spotlight=EXPLAINER_SPOTLIGHT_LAMBDAS
    )
    print(f"Wrote λ explainer figures (λ∈[0,2]) under {lambda_dir}/")


if __name__ == "__main__":
    main()
