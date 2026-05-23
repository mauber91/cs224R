#!/usr/bin/env python3
"""Generate λ-focused Pareto explainer figures (λ ∈ [0, 2] only)."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import pandas as pd

from routing.baselines_compute import (
    EXPLAINER_LAMBDA_VALUES,
    EXPLAINER_SPOTLIGHT_LAMBDAS,
    compute_baselines_df,
)
from routing.metrics import normalize_costs
from routing.plotting import (
    plot_oracle_vs_lambda,
    plot_pareto_grid_by_lambda,
    plot_pareto_oracle_labeled,
    plot_pareto_spotlight_lambdas,
)
from routing.routing_csv import prepare_binary_routing_df

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"


def _routing_csv_for_tag(tag: str) -> Path:
    if tag == "default":
        return DATA_DIR / "mbpp_routing.csv"
    return DATA_DIR / f"mbpp_routing_{tag}.csv"


def generate_lambda_figures(
    baselines: pd.DataFrame,
    out_dir: Path,
    *,
    lambdas: tuple[float, ...] = EXPLAINER_LAMBDA_VALUES,
    spotlight: tuple[float, ...] = EXPLAINER_SPOTLIGHT_LAMBDAS,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    spotlight_dir = out_dir / "spotlight"
    if spotlight_dir.exists():
        shutil.rmtree(spotlight_dir)

    plot_pareto_oracle_labeled(
        baselines,
        out_dir / "pareto_oracle_labeled_lambda.pdf",
        lambdas=lambdas,
    )
    print(f"Wrote {out_dir / 'pareto_oracle_labeled_lambda.pdf'}")

    plot_pareto_grid_by_lambda(
        baselines,
        out_dir / "pareto_grid_by_lambda.pdf",
        lambdas=lambdas,
    )
    print(f"Wrote {out_dir / 'pareto_grid_by_lambda.pdf'}")

    plot_oracle_vs_lambda(
        baselines,
        out_dir / "oracle_metrics_vs_lambda.pdf",
        lambdas=lambdas,
        x_max=2.05,
    )
    print(f"Wrote {out_dir / 'oracle_metrics_vs_lambda.pdf'}")

    paths = plot_pareto_spotlight_lambdas(
        baselines, spotlight_dir, spotlight=spotlight
    )
    for p in paths:
        print(f"Wrote {p}")


def baselines_for_explainer(
    *,
    tag: str,
    routing_csv: Path | None,
    cheap_arm: str,
) -> pd.DataFrame:
    path = routing_csv or _routing_csv_for_tag(tag)
    if not path.exists():
        raise FileNotFoundError(f"Routing CSV not found: {path}")
    raw = pd.read_csv(path)
    if "cheap_score" not in raw.columns:
        raw = prepare_binary_routing_df(raw, cheap_arm=cheap_arm)
    df = normalize_costs(raw)
    return compute_baselines_df(df, EXPLAINER_LAMBDA_VALUES)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--preset",
        default="qwen",
        help="Tag for data/mbpp_routing_{preset}.csv (default: qwen)",
    )
    p.add_argument(
        "--routing-csv",
        type=Path,
        default=None,
        help="Override routing CSV path",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory (default: results/lambda_explainer_{preset})",
    )
    p.add_argument(
        "--all-presets",
        action="store_true",
        help="Generate for each data/mbpp_routing_{preset}.csv with baselines_*",
    )
    p.add_argument("--cheap-arm", choices=("7b", "9b"), default="7b")
    args = p.parse_args()

    if args.all_presets:
        csvs = sorted(DATA_DIR.glob("mbpp_routing_*.csv"))
        csvs = [p for p in csvs if "v0" not in p.name]
        for path in csvs:
            tag = path.stem.replace("mbpp_routing_", "")
            out = RESULTS_DIR / f"lambda_explainer_{tag}"
            bl = baselines_for_explainer(
                tag=tag, routing_csv=path, cheap_arm=args.cheap_arm
            )
            generate_lambda_figures(bl, out)
        return

    tag = args.preset
    out_dir = args.out_dir or (RESULTS_DIR / f"lambda_explainer_{tag}")
    baselines = baselines_for_explainer(
        tag=tag,
        routing_csv=args.routing_csv,
        cheap_arm=args.cheap_arm,
    )
    generate_lambda_figures(baselines, out_dir)


if __name__ == "__main__":
    main()
