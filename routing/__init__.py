"""Cost-aware contextual bandit routing for code generation."""

from importlib import import_module
from typing import Any

__all__ = [
    "MBPPTask",
    "GenerationResult",
    "TestResult",
    "extract_code",
    "load_config",
    "load_env",
    "load_mbpp_sanitized",
    "mbpp_sanitized_counts",
    "run_tests",
]

_EXPORTS = {
    "load_config": ("routing.config", "load_config"),
    "load_env": ("routing.config", "load_env"),
    "TestResult": ("routing.executor", "TestResult"),
    "run_tests": ("routing.executor", "run_tests"),
    "MBPPTask": ("routing.mbpp", "MBPPTask"),
    "load_mbpp_sanitized": ("routing.mbpp", "load_mbpp_sanitized"),
    "mbpp_sanitized_counts": ("routing.mbpp", "mbpp_sanitized_counts"),
    "GenerationResult": ("routing.models", "GenerationResult"),
    "extract_code": ("routing.models", "extract_code"),
}


def __getattr__(name: str) -> Any:
    """Load optional dataset and client dependencies only when requested."""
    try:
        module_name, attribute = _EXPORTS[name]
    except KeyError as exc:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from exc
    value = getattr(import_module(module_name), attribute)
    globals()[name] = value
    return value
