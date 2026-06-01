"""Load multi-arm routing CSVs for binary baseline evaluation."""

from __future__ import annotations

import pandas as pd

from routing.local_models import csv_prefix
from routing.token_usage import estimate_cost_usd


def _row_token_cost(row: pd.Series, prefix: str) -> float:
    """USD from token columns; falls back to cost_raw if set."""
    raw_col = f"{prefix}_cost_raw"
    raw = float(row.get(raw_col, 0) or 0)
    if raw > 0:
        return raw
    if prefix == "expensive":
        model = str(row.get("expensive_model", ""))
        pt = int(row.get("expensive_prompt_tokens", 0) or 0)
        ct = int(row.get("expensive_completion_tokens", 0) or 0)
    else:
        model = str(row.get(f"{prefix}_model", ""))
        pt = int(row.get(f"{prefix}_prompt_tokens", 0) or 0)
        ct = int(row.get(f"{prefix}_completion_tokens", 0) or 0)
    usd = estimate_cost_usd(model, pt, ct)
    return float(usd) if usd is not None else 0.0


def prepare_binary_routing_df(
    df: pd.DataFrame,
    *,
    cheap_arm: str = "7b",
) -> pd.DataFrame:
    """
    Map ``cheap_{7b|9b}_*`` + ``expensive_*`` → legacy ``cheap_*`` / ``expensive_*``.

    Fills zero ``cost_raw`` from token pricing in ``.env`` (OpenRouter presets).
    """
    cheap_arm = cheap_arm.lower().strip()
    if cheap_arm not in ("7b", "9b"):
        raise ValueError(f"cheap_arm must be '7b' or '9b', got {cheap_arm!r}")

    prefix = csv_prefix(cheap_arm)
    required = [f"{prefix}_score", "expensive_score"]
    for col in required:
        if col not in df.columns:
            raise ValueError(
                f"Missing {col!r}. Expected multi-arm CSV from 01_collect.py "
                f"(cheap_7b_* / cheap_9b_* columns)."
            )

    out = df.copy()
    mapping = {
        f"{prefix}_score": "cheap_score",
        f"{prefix}_code": "cheap_code",
        f"{prefix}_cost_raw": "cheap_cost_raw",
        f"{prefix}_prompt_tokens": "cheap_prompt_tokens",
        f"{prefix}_completion_tokens": "cheap_completion_tokens",
        f"{prefix}_error": "cheap_error",
        f"{prefix}_latency": "cheap_latency",
        f"{prefix}_model": "cheap_model",
        f"{prefix}_tests_passed": "cheap_tests_passed",
        f"{prefix}_tests_total": "cheap_tests_total",
    }
    for src, dst in mapping.items():
        if src in out.columns:
            out[dst] = out[src]

    out["cheap_cost_raw"] = out.apply(lambda r: _row_token_cost(r, prefix), axis=1)
    out["expensive_cost_raw"] = out.apply(
        lambda r: _row_token_cost(r, "expensive"), axis=1
    )
    return out


def pass_all_rate(series: pd.Series) -> float:
    return float((series.astype(float) >= 1.0 - 1e-9).mean())
