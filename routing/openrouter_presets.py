"""OpenRouter expensive-model presets from .env."""

from __future__ import annotations

import argparse
import re
from typing import Literal

from routing.config import get_env, load_env, require_env

# Short CLI names → .env variable names
EXPENSIVE_PRESET_ENV_KEYS: dict[str, str] = {
    "deepseek": "OPENROUTER_DEEPSEEK",
    "qwen": "OPENROUTER_QWEN",
    "claude": "OPENROUTER_CLAUDE",
    "gpt": "OPENROUTER_GPT",
}

ExpensivePresetName = Literal["deepseek", "qwen", "claude", "gpt"]


def list_expensive_presets() -> dict[str, str | None]:
    """Return {preset_name: model_id or None if unset}."""
    load_env()
    out: dict[str, str | None] = {}
    for name, env_key in EXPENSIVE_PRESET_ENV_KEYS.items():
        val = get_env(env_key)
        out[name] = val.strip() if val and val.strip() else None
    explicit = get_env("OPENROUTER_MODEL")
    out["(OPENROUTER_MODEL)"] = explicit.strip() if explicit and explicit.strip() else None
    return out


def resolve_expensive_model_id(
    *,
    preset: str | None = None,
    model: str | None = None,
) -> str:
    """
    Resolve OpenRouter model id.

    Priority: ``model`` CLI override > ``preset`` > ``OPENROUTER_MODEL`` env.
    """
    load_env()
    if model and model.strip():
        return model.strip()

    if preset and preset.strip():
        key = preset.strip().lower()
        if key not in EXPENSIVE_PRESET_ENV_KEYS:
            choices = ", ".join(sorted(EXPENSIVE_PRESET_ENV_KEYS))
            raise ValueError(f"Unknown preset {preset!r}. Choose one of: {choices}")
        env_key = EXPENSIVE_PRESET_ENV_KEYS[key]
        val = get_env(env_key)
        if not val or not val.strip():
            raise RuntimeError(
                f"Preset {preset!r} requires {env_key} in .env (see .env.example)."
            )
        return val.strip()

    return require_env("OPENROUTER_MODEL")


def preset_output_tag(*, preset: str | None = None, model_id: str | None = None) -> str:
    """Filesystem-safe tag for outputs (e.g. ``mbpp_routing_gpt.csv``)."""
    if preset and preset.strip():
        return preset.strip().lower()
    if model_id:
        return re.sub(r"[^a-zA-Z0-9._-]+", "_", model_id).strip("_")[:80]
    return "default"


def all_expensive_preset_names() -> list[str]:
    return sorted(EXPENSIVE_PRESET_ENV_KEYS.keys())


def add_expensive_model_arguments(parser: argparse.ArgumentParser) -> None:
    """Add --expensive-preset, --expensive-model, --list-expensive-presets."""
    group = parser.add_argument_group("expensive model (OpenRouter)")
    group.add_argument(
        "--expensive-preset",
        "-e",
        choices=sorted(EXPENSIVE_PRESET_ENV_KEYS.keys()),
        default=None,
        help="Named preset from .env: deepseek | qwen | claude | gpt",
    )
    group.add_argument(
        "--expensive-model",
        "-E",
        default=None,
        help="Override OpenRouter model slug (e.g. openai/gpt-5.3-codex)",
    )
    group.add_argument(
        "--list-expensive-presets",
        action="store_true",
        help="Print configured presets and exit",
    )
    group.add_argument(
        "--all-expensive",
        action="store_true",
        help="Run all four OpenRouter presets (deepseek, qwen, claude, gpt); "
        "locals once, then one CSV per preset",
    )


def print_expensive_presets() -> None:
    print("OpenRouter expensive model presets (.env):")
    for name, model in list_expensive_presets().items():
        status = model if model else "(not set)"
        print(f"  {name:22} {status}")
