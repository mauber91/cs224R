#!/usr/bin/env python3
"""
Summarize prompt/completion tokens from generation JSONL files.

Writes/updates data/token_ledger.csv and prints a cost table when prices are in .env.
"""

from __future__ import annotations

import argparse
import glob
from pathlib import Path

from routing.config import load_config, load_env
from routing.token_usage import (
    TOKEN_LEDGER_PATH,
    RunTokenSummary,
    append_token_ledger,
    format_summary_table,
    make_run_id,
    summarize_jsonl,
)
from datetime import datetime, timezone

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"


def main() -> None:
    p = argparse.ArgumentParser(description="Summarize token usage from JSONL logs.")
    p.add_argument(
        "--jsonl",
        type=Path,
        default=None,
        help="Single generations JSONL (default: all data/generations_*.jsonl)",
    )
    p.add_argument(
        "--append-ledger",
        action="store_true",
        help="Append summary rows to data/token_ledger.csv",
    )
    p.add_argument("--run-id", type=str, default=None, help="Optional run_id for ledger")
    args = p.parse_args()

    load_env()
    cfg = load_config(require_openrouter=False)

    paths: list[Path]
    if args.jsonl:
        paths = [args.jsonl]
    else:
        paths = sorted(DATA_DIR.glob("generations_*.jsonl"))
        legacy = DATA_DIR / "generations_v0.jsonl"
        if legacy.exists() and legacy not in paths:
            paths.append(legacy)

    if not paths:
        print("No JSONL files found under data/")
        return

    for path in paths:
        stats = summarize_jsonl(path, cheap_model=cfg.cheap.model)
        if not stats:
            print(f"\n{path}: empty")
            continue
        run_id = args.run_id or make_run_id(preset=path.stem.replace("generations_", ""))
        summary = RunTokenSummary(
            run_id=run_id,
            jsonl_path=str(path),
            csv_path=None,
            n_records=sum(s.n_calls for s in stats),
            models=stats,
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        print()
        print(format_summary_table(summary))
        if args.append_ledger:
            append_token_ledger(summary, extra_notes=f"summarize_tokens {path.name}")

    if TOKEN_LEDGER_PATH.exists():
        print(f"\nFull ledger: {TOKEN_LEDGER_PATH}")


if __name__ == "__main__":
    main()
