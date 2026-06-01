#!/usr/bin/env python3
"""Copy milestone CSV/JSONL into webapp/public/data and emit summary JSON."""

from __future__ import annotations

import json
import shutil
import statistics
from datetime import UTC, datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
OUT_DIR = PROJECT_ROOT / "webapp" / "public" / "data"

LAMBDA_VALUES = [0.0, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0]

MODEL_META = {
    "Qwen/Qwen2.5-Coder-7B-Instruct": {
        "display": "Qwen2.5-Coder-7B",
        "role": "local_7b",
        "price_in": 0.0,
        "price_out": 0.0,
    },
    "Qwen/Qwen3.5-9B": {
        "display": "Qwen3.5-9B",
        "role": "local_9b",
        "price_in": 0.0,
        "price_out": 0.0,
    },
    "anthropic/claude-sonnet-4.6": {
        "display": "Claude Sonnet 4.6",
        "role": "expensive",
        "preset": "claude",
        "price_in": 3.0,
        "price_out": 15.0,
    },
    "openai/gpt-5.3-codex": {
        "display": "GPT-5.3 Codex",
        "role": "expensive",
        "preset": "gpt",
        "price_in": 1.75,
        "price_out": 14.0,
    },
    "deepseek/deepseek-v4-pro": {
        "display": "DeepSeek V4 Pro",
        "role": "expensive",
        "preset": "deepseek",
        "price_in": 0.435,
        "price_out": 0.87,
    },
    "qwen/qwen3.7-max": {
        "display": "Qwen 3.7 Max",
        "role": "expensive",
        "preset": "qwen",
        "price_in": 2.5,
        "price_out": 7.5,
    },
}


def _median(vals: list[float]) -> float:
    return float(statistics.median(vals)) if vals else 0.0


def summarize_jsonl(path: Path) -> dict:
    by_model: dict[str, dict] = {}
    rows: list[dict] = []
    for line in path.open():
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        mid = r.get("model_id", "")
        if not mid or "reference" in mid:
            continue
        rows.append(r)
        agg = by_model.setdefault(
            mid,
            {
                "model_id": mid,
                "n": 0,
                "pass_all": 0,
                "empty_code": 0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "completion_token_list": [],
                "latency_s": [],
                "at_cap_2048": 0,
            },
        )
        agg["n"] += 1
        score = float(r.get("test_score", 0) or 0)
        if score >= 1.0 - 1e-9:
            agg["pass_all"] += 1
        code = (r.get("code") or "").strip()
        if not code:
            agg["empty_code"] += 1
        pt = int(r.get("prompt_tokens", 0) or 0)
        ct = int(r.get("completion_tokens", 0) or 0)
        agg["prompt_tokens"] += pt
        agg["completion_tokens"] += ct
        agg["completion_token_list"].append(ct)
        if ct >= 2040:
            agg["at_cap_2048"] += 1
        lat = r.get("latency_s")
        if lat is not None:
            agg["latency_s"].append(float(lat))

    models = []
    for mid, agg in sorted(by_model.items()):
        meta = MODEL_META.get(
            mid,
            {"display": mid, "role": "unknown", "price_in": 0.0, "price_out": 0.0},
        )
        ctoks = agg["completion_token_list"]
        n = agg["n"] or 1
        total_pt = agg["prompt_tokens"]
        total_ct = agg["completion_tokens"]
        cost_usd = 0.0
        if meta.get("price_in") is not None:
            cost_usd = (
                total_pt * float(meta.get("price_in", 0))
                + total_ct * float(meta.get("price_out", 0))
            ) / 1_000_000
        models.append(
            {
                **meta,
                "model_id": mid,
                "n_calls": n,
                "pass_all_rate": agg["pass_all"] / n,
                "empty_code_rate": agg["empty_code"] / n,
                "empty_code_count": agg["empty_code"],
                "total_prompt_tokens": total_pt,
                "total_completion_tokens": total_ct,
                "total_cost_usd": round(cost_usd, 4),
                "median_completion_tokens": _median([float(x) for x in ctoks]),
                "max_completion_tokens": max(ctoks) if ctoks else 0,
                "mean_latency_s": float(statistics.mean(agg["latency_s"]))
                if agg["latency_s"]
                else 0.0,
                "at_cap_2048_count": agg["at_cap_2048"],
            }
        )

    slim_rows = [
        {
            "task_id": r["task_id"],
            "model_id": r["model_id"],
            "test_score": r.get("test_score"),
            "tests_passed": r.get("tests_passed"),
            "tests_total": r.get("tests_total"),
            "completion_tokens": r.get("completion_tokens"),
            "prompt_tokens": r.get("prompt_tokens"),
            "latency_s": r.get("latency_s"),
            "error_type": r.get("error_type"),
            "code_empty": not (r.get("code") or "").strip(),
        }
        for r in rows
    ]

    return {"models": models, "rows": slim_rows, "total_rows": len(rows)}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    copied: list[str] = []
    for pattern in ("mbpp_routing_*.csv",):
        for src in sorted(DATA_DIR.glob(pattern)):
            if "v0" in src.name:
                continue
            dst = OUT_DIR / src.name
            shutil.copy2(src, dst)
            copied.append(src.name)

    v0_src = DATA_DIR / "mbpp_routing_v0.csv"
    if v0_src.exists():
        shutil.copy2(v0_src, OUT_DIR / v0_src.name)
        copied.append(v0_src.name)

    for src in sorted(RESULTS_DIR.glob("baselines*.csv")):
        dst = OUT_DIR / src.name
        shutil.copy2(src, dst)
        copied.append(src.name)

    ledger_src = DATA_DIR / "token_ledger.csv"
    if ledger_src.exists():
        shutil.copy2(ledger_src, OUT_DIR / ledger_src.name)
        copied.append(ledger_src.name)

    jsonl_src = DATA_DIR / "generations_all.jsonl"
    gen_summary: dict = {"models": [], "rows": [], "total_rows": 0}
    if jsonl_src.exists():
        gen_summary = summarize_jsonl(jsonl_src)
        (OUT_DIR / "generations_summary.json").write_text(
            json.dumps(gen_summary, indent=2)
        )
        copied.append("generations_summary.json")

    manifest = {
        "built_at": datetime.now(UTC).isoformat(),
        "task_count": 427,
        "lambda_values": LAMBDA_VALUES,
        "default_preset": "qwen",
        "default_cheap_arm": "7b",
        "models": MODEL_META,
        "files": sorted(set(copied)),
        "deepseek_footnote": (
            "21% of tasks (90/427) returned empty code despite billed tokens. "
            "OpenRouter reported completion usage well above max_tokens=2048 "
            "(median 327, max 11,000), consistent with hidden reasoning tokens."
        ),
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Wrote {OUT_DIR} ({len(manifest['files'])} files)")


if __name__ == "__main__":
    main()
