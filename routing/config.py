"""Load project config and API keys from .env (never commit .env)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_ENV_PATH = _PROJECT_ROOT / ".env"

# DGX Spark via Tailscale (gx10 or 100.82.97.34)
DGX_HOST = "100.82.97.34"
DGX_HOST_ALIAS = "gx10"
CHEAP_PORT = 8000
MID_PORT = 8001
CHEAP_MODEL_DEFAULT = "Qwen/Qwen2.5-Coder-7B-Instruct"
MID_MODEL_DEFAULT = "Qwen/Qwen3.5-9B"

CHEAP_BASE_URL_DEFAULT = f"http://{DGX_HOST_ALIAS}:{CHEAP_PORT}/v1"
CHEAP_BASE_URL_IP = f"http://{DGX_HOST}:{CHEAP_PORT}/v1"
MID_BASE_URL_DEFAULT = f"http://{DGX_HOST}:{MID_PORT}/v1"
MID_BASE_URL_ALIAS = f"http://{DGX_HOST_ALIAS}:{MID_PORT}/v1"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

# Legacy alias
CHEAP_BASE_URL_FALLBACK = CHEAP_BASE_URL_IP


def load_env() -> bool:
    """Load .env from project root. Returns True if file existed."""
    return load_dotenv(_ENV_PATH, override=False)


def get_env(key: str, default: str | None = None) -> str | None:
    """Get environment variable after optional load_env()."""
    return os.environ.get(key, default)


def first_env(*keys: str) -> str | None:
    """First non-empty env var among ``keys``."""
    for key in keys:
        val = get_env(key)
        if val and val.strip():
            return val.strip()
    return None


def require_env(key: str) -> str:
    value = os.environ.get(key)
    if not value or value.strip() == "":
        raise RuntimeError(
            f"Missing required environment variable: {key}. "
            f"Set it in {_ENV_PATH} (see .env.example)."
        )
    return value.strip()


def _api_key_or_empty(key: str, default: str = "EMPTY") -> str:
    raw = get_env(key, default)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip()


def _local_api_key(*keys: str, default: str = "EMPTY") -> str:
    for key in keys:
        raw = get_env(key)
        if raw is not None and raw.strip():
            return raw.strip()
    return default


@dataclass(frozen=True)
class CheapModelConfig:
    base_url: str
    model: str
    api_key: str


@dataclass(frozen=True)
class ExpensiveModelConfig:
    base_url: str
    model: str
    api_key: str


@dataclass(frozen=True)
class MidModelConfig:
    """Optional mid-tier local model on DGX port 8001 (post-milestone multi-action)."""

    base_url: str
    model: str
    api_key: str


@dataclass(frozen=True)
class ProjectConfig:
    cheap: CheapModelConfig
    mid: MidModelConfig
    expensive: ExpensiveModelConfig
    hf_token: str | None
    timeout_s: float = 10.0
    lambda_values: tuple[float, ...] = (0.0, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0)


def resolve_cheap_base_url() -> str:
    """7B endpoint: CHEAP_BASE_URL_7B, legacy CHEAP_BASE_URL, else gx10:8000."""
    explicit = first_env("CHEAP_BASE_URL_7B", "CHEAP_BASE_URL")
    if explicit:
        return explicit.rstrip("/")
    return CHEAP_BASE_URL_DEFAULT


def resolve_mid_base_url() -> str:
    """9B endpoint: CHEAP_BASE_URL_9B, legacy MID_BASE_URL, else 100.82.97.34:8001."""
    explicit = first_env("CHEAP_BASE_URL_9B", "MID_BASE_URL")
    if explicit:
        return explicit.rstrip("/")
    return MID_BASE_URL_DEFAULT


def local_7b_model_id() -> str:
    return first_env("CHEAP_MODEL_7B", "CHEAP_MODEL") or CHEAP_MODEL_DEFAULT


def local_9b_model_id() -> str:
    return first_env("CHEAP_MODEL_9B", "MID_MODEL") or MID_MODEL_DEFAULT


def cheap_base_url_candidates() -> list[str]:
    """URLs to try for 7B (configured URL, gx10, Tailscale IP)."""
    cfg_url = first_env("CHEAP_BASE_URL_7B", "CHEAP_BASE_URL")
    urls: list[str] = []
    if cfg_url:
        urls.append(cfg_url.rstrip("/"))
    for u in (CHEAP_BASE_URL_DEFAULT, CHEAP_BASE_URL_IP):
        if u not in urls:
            urls.append(u)
    return urls


def mid_base_url_candidates() -> list[str]:
    """URLs to try for 9B (configured URL, gx10, Tailscale IP)."""
    cfg_url = first_env("CHEAP_BASE_URL_9B", "MID_BASE_URL")
    urls: list[str] = []
    if cfg_url:
        urls.append(cfg_url.rstrip("/"))
    for u in (MID_BASE_URL_ALIAS, MID_BASE_URL_DEFAULT):
        if u not in urls:
            urls.append(u)
    return urls


def load_config(
    *,
    require_openrouter: bool = True,
    expensive_preset: str | None = None,
    expensive_model: str | None = None,
) -> ProjectConfig:
    """Load full project config from environment (call load_env() first)."""
    from routing.openrouter_presets import resolve_expensive_model_id

    load_env()

    cheap = CheapModelConfig(
        base_url=resolve_cheap_base_url(),
        model=local_7b_model_id(),
        api_key=_local_api_key("CHEAP_API_KEY_7B", "CHEAP_API_KEY"),
    )

    mid = MidModelConfig(
        base_url=resolve_mid_base_url(),
        model=local_9b_model_id(),
        api_key=_local_api_key("CHEAP_API_KEY_9B", "MID_API_KEY"),
    )

    or_base = get_env("OPENROUTER_BASE_URL", OPENROUTER_BASE_URL) or OPENROUTER_BASE_URL
    or_key = require_env("OPENROUTER_API_KEY") if require_openrouter else _api_key_or_empty(
        "OPENROUTER_API_KEY", "EMPTY"
    )
    try:
        or_model = resolve_expensive_model_id(
            preset=expensive_preset,
            model=expensive_model,
        )
    except RuntimeError:
        if require_openrouter:
            raise
        or_model = get_env("OPENROUTER_MODEL", "openrouter/auto") or "openrouter/auto"

    expensive = ExpensiveModelConfig(
        base_url=or_base,
        model=or_model,
        api_key=or_key,
    )

    hf = get_env("HF_TOKEN") or get_env("HUGGINGFACE_HUB_TOKEN")

    return ProjectConfig(cheap=cheap, mid=mid, expensive=expensive, hf_token=hf)
