"""Aggregate token usage from generation JSONL and estimate API cost."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from routing.config import get_env, load_env, local_7b_model_id, local_9b_model_id
from routing.openrouter_presets import EXPENSIVE_PRESET_ENV_KEYS

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TOKEN_LEDGER_PATH = PROJECT_ROOT / "data" / "token_ledger.csv"

# .env keys for $/1M tokens (optional; missing → cost_usd is None)
PRICE_ENV_SUFFIX = ("_PRICE_INPUT_PER_1M", "_PRICE_OUTPUT_PER_1M")


@dataclass(frozen=True)
class ModelTokenStats:
    model_id: str
    role: str  # cheap | expensive | mid | other
    n_calls: int
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    cost_usd: float | None


@dataclass(frozen=True)
class RunTokenSummary:
    run_id: str
    jsonl_path: str
    csv_path: str | None
    n_records: int
    models: list[ModelTokenStats]
    created_at: str


def infer_role(model_id: str, cheap_model: str | None = None) -> str:
    load_env()
    cheap_model = cheap_model or local_7b_model_id()
    mid_model = local_9b_model_id()
    if model_id == cheap_model:
        return "local_7b"
    if model_id == mid_model:
        return "local_9b"
    if model_id == "reference_solution_proxy":
        return "proxy"
    if any(
        model_id == (get_env(env_key) or "")
        for env_key in EXPENSIVE_PRESET_ENV_KEYS.values()
    ):
        return "expensive"
    # Heuristic: local Qwen paths vs openrouter slugs
    if "Qwen" in model_id or "qwen" in model_id.lower():
        if "Coder" in model_id or "coder" in model_id:
            return "cheap"
    if "/" in model_id:
        return "expensive"
    return "other"


def price_per_1m_for_model(model_id: str) -> tuple[float | None, float | None]:
    """
    Read OPENROUTER_<PRESET>_PRICE_INPUT_PER_1M from .env by matching model_id.

    Local models: CHEAP_PRICE_*_7B / _9B (or legacy CHEAP_PRICE_* / MID_PRICE_*).
    """
    load_env()
    cheap_model = local_7b_model_id()
    mid_model = local_9b_model_id()

    if model_id == cheap_model:
        pin = _float_env(
            "CHEAP_PRICE_7B_INPUT_PER_1M", "CHEAP_PRICE_INPUT_PER_1M"
        )
        pout = _float_env(
            "CHEAP_PRICE_7B_OUTPUT_PER_1M", "CHEAP_PRICE_OUTPUT_PER_1M"
        )
        return pin, pout
    if model_id == mid_model:
        pin = _float_env(
            "CHEAP_PRICE_9B_INPUT_PER_1M", "MID_PRICE_INPUT_PER_1M"
        )
        pout = _float_env(
            "CHEAP_PRICE_9B_OUTPUT_PER_1M", "MID_PRICE_OUTPUT_PER_1M"
        )
        return pin, pout

    for preset, env_key in EXPENSIVE_PRESET_ENV_KEYS.items():
        if (get_env(env_key) or "").strip() == model_id:
            pin = _float_env(f"OPENROUTER_{preset.upper()}_PRICE_INPUT_PER_1M")
            pout = _float_env(f"OPENROUTER_{preset.upper()}_PRICE_OUTPUT_PER_1M")
            return pin, pout

    # Generic OpenRouter fallback
    pin = _float_env("OPENROUTER_DEFAULT_PRICE_INPUT_PER_1M")
    pout = _float_env("OPENROUTER_DEFAULT_PRICE_OUTPUT_PER_1M")
    return pin, pout


def _float_env(*keys: str) -> float | None:
    for key in keys:
        v = get_env(key)
        if v is None or not str(v).strip():
            continue
        try:
            return float(v)
        except ValueError:
            continue
    return None


def estimate_cost_usd(
    model_id: str,
    prompt_tokens: int,
    completion_tokens: int,
) -> float | None:
    pin, pout = price_per_1m_for_model(model_id)
    if pin is None and pout is None:
        return None
    pin = pin or 0.0
    pout = pout or 0.0
    return (prompt_tokens / 1e6) * pin + (completion_tokens / 1e6) * pout


def load_generations_jsonl(path: Path) -> pd.DataFrame:
    rows: list[dict] = []
    if not path.exists():
        return pd.DataFrame()
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows)


def summarize_jsonl(
    jsonl_path: Path,
    *,
    cheap_model: str | None = None,
) -> list[ModelTokenStats]:
    df = load_generations_jsonl(jsonl_path)
    if df.empty:
        return []

    if cheap_model is None:
        cheap_model = local_7b_model_id()

    stats: list[ModelTokenStats] = []
    for model_id, grp in df.groupby("model_id"):
        pt = int(grp["prompt_tokens"].sum())
        ct = int(grp["completion_tokens"].sum())
        stats.append(
            ModelTokenStats(
                model_id=str(model_id),
                role=infer_role(str(model_id), cheap_model),
                n_calls=len(grp),
                prompt_tokens=pt,
                completion_tokens=ct,
                total_tokens=pt + ct,
                cost_usd=estimate_cost_usd(str(model_id), pt, ct),
            )
        )
    return sorted(stats, key=lambda s: s.role)


def make_run_id(*, preset: str | None = None) -> str:
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    tag = preset or "run"
    return f"{ts}_{tag}"


def append_token_ledger(
    summary: RunTokenSummary,
    *,
    ledger_path: Path = TOKEN_LEDGER_PATH,
    extra_notes: str = "",
) -> None:
    """Append one row per model in this run to data/token_ledger.csv."""
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for m in summary.models:
        rows.append(
            {
                "run_id": summary.run_id,
                "created_at": summary.created_at,
                "jsonl_path": summary.jsonl_path,
                "csv_path": summary.csv_path or "",
                "model_id": m.model_id,
                "role": m.role,
                "n_calls": m.n_calls,
                "prompt_tokens": m.prompt_tokens,
                "completion_tokens": m.completion_tokens,
                "total_tokens": m.total_tokens,
                "cost_usd": m.cost_usd if m.cost_usd is not None else "",
                "notes": extra_notes,
            }
        )
    new_df = pd.DataFrame(rows)
    if ledger_path.exists():
        old = pd.read_csv(ledger_path)
        out = pd.concat([old, new_df], ignore_index=True)
    else:
        out = new_df
    out.to_csv(ledger_path, index=False)


def format_summary_table(summary: RunTokenSummary) -> str:
    lines = [
        f"Run {summary.run_id}  |  records={summary.n_records}  |  {summary.jsonl_path}",
        f"{'role':<10} {'model_id':<42} {'calls':>6} {'in':>10} {'out':>10} {'total':>10} {'usd':>10}",
    ]
    for m in summary.models:
        usd = f"{m.cost_usd:.4f}" if m.cost_usd is not None else "n/a"
        lines.append(
            f"{m.role:<10} {m.model_id[:42]:<42} {m.n_calls:>6} "
            f"{m.prompt_tokens:>10} {m.completion_tokens:>10} {m.total_tokens:>10} {usd:>10}"
        )
    return "\n".join(lines)
