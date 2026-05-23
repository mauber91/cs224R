"""Local DGX vLLM models (two tiers on :8000 and :8001)."""

from __future__ import annotations

import argparse

from routing.config import get_env, load_env

# CLI names → role prefix in CSV columns
LOCAL_PRESET_NAMES = ("7b", "9b")

LOCAL_PRESET_ENV: dict[str, tuple[str, str, str, str]] = {
    "7b": ("CHEAP_BASE_URL_7B", "CHEAP_BASE_URL", "CHEAP_MODEL_7B", "CHEAP_MODEL"),
    "9b": ("CHEAP_BASE_URL_9B", "MID_BASE_URL", "CHEAP_MODEL_9B", "MID_MODEL"),
}


def list_local_presets() -> dict[str, dict[str, str]]:
    from routing.config import (
        local_7b_model_id,
        local_9b_model_id,
        resolve_cheap_base_url,
        resolve_mid_base_url,
        first_env,
    )

    load_env()
    resolved = {
        "7b": (resolve_cheap_base_url(), local_7b_model_id()),
        "9b": (resolve_mid_base_url(), local_9b_model_id()),
    }
    out: dict[str, dict[str, str]] = {}
    for name, keys in LOCAL_PRESET_ENV.items():
        url_keys = keys[:2]
        model_keys = keys[2:]
        url = first_env(*url_keys) or resolved[name][0]
        model = first_env(*model_keys) or resolved[name][1]
        out[name] = {"base_url": url, "model": model}
    return out


def add_local_model_arguments(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("local models (DGX vLLM)")
    group.add_argument(
        "--local",
        nargs="+",
        choices=[*LOCAL_PRESET_NAMES, "both"],
        default=["both"],
        help="Which local models to run: 7b (:8000), 9b (:8001), or both (default; parallel)",
    )
    group.add_argument(
        "--list-local-presets",
        action="store_true",
        help="Print local model URLs from .env and exit",
    )


def print_local_presets() -> None:
    print("Local models (DGX):")
    for name, info in list_local_presets().items():
        print(f"  {name:4}  {info['model'] or '(unset)'}  @  {info['base_url'] or '(unset)'}")


def resolve_local_set(local_args: list[str]) -> set[str]:
    """Normalize --local both → {7b, 9b}."""
    if "both" in local_args:
        return {"7b", "9b"}
    return set(local_args)


def csv_prefix(local_name: str) -> str:
    """Column prefix: cheap_7b_, cheap_9b_."""
    return f"cheap_{local_name}"
