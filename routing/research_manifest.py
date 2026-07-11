"""Loading and validation for the prospective v2 research manifest."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from routing.verifier_conditions import VerifierCondition

REQUIRED_TOP_LEVEL = {
    "protocol_version",
    "status",
    "research_question",
    "primary_analysis",
    "benchmarks",
    "model_pairs",
    "generation",
    "verifier_conditions",
    "policies",
    "statistics",
    "exclusions",
    "decision_gates",
}


def load_research_manifest(path: str | Path) -> dict[str, Any]:
    manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    errors = validate_research_manifest(manifest)
    if errors:
        raise ValueError("invalid research manifest:\n- " + "\n- ".join(errors))
    return manifest


def verifier_conditions_from_manifest(
    manifest: dict[str, Any],
) -> list[VerifierCondition]:
    conditions = []
    for row in manifest["verifier_conditions"]:
        condition = VerifierCondition(**row)
        condition.validate()
        conditions.append(condition)
    return conditions


def validate_research_manifest(
    manifest: dict[str, Any],
    *,
    require_frozen: bool = False,
) -> list[str]:
    errors: list[str] = []
    missing = sorted(REQUIRED_TOP_LEVEL - set(manifest))
    if missing:
        errors.append(f"missing top-level fields: {missing}")
        return errors
    if manifest["status"] not in {"draft", "frozen"}:
        errors.append("status must be 'draft' or 'frozen'")
    if require_frozen and manifest["status"] != "frozen":
        errors.append("manifest must be frozen before collection")
    if require_frozen:
        unresolved = _find_unresolved(manifest)
        if unresolved:
            errors.append(f"unresolved values remain: {unresolved}")

    primary = manifest["primary_analysis"]
    for field in (
        "benchmark",
        "model_pair",
        "policy_comparison",
        "primary_endpoint",
        "lambda",
        "quality_noninferiority_margin",
    ):
        if field not in primary:
            errors.append(f"primary_analysis is missing {field!r}")
    if primary.get("quality_noninferiority_margin", 0) <= 0:
        errors.append("quality_noninferiority_margin must be positive")

    if manifest["generation"].get("replicates_per_task", 0) < 3:
        errors.append("generation requires at least 3 replicates per task")
    names: list[str] = []
    for index, row in enumerate(manifest["verifier_conditions"]):
        try:
            condition = VerifierCondition(**row)
            condition.validate()
            names.append(condition.name)
        except (TypeError, ValueError) as exc:
            errors.append(f"verifier_conditions[{index}]: {exc}")
    if len(names) != len(set(names)):
        errors.append("verifier condition names must be unique")
    return errors


def _find_unresolved(value: Any, path: str = "") -> list[str]:
    unresolved: list[str] = []
    if isinstance(value, dict):
        for key, child in value.items():
            child_path = f"{path}.{key}" if path else key
            unresolved.extend(_find_unresolved(child, child_path))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            unresolved.extend(_find_unresolved(child, f"{path}[{index}]"))
    elif isinstance(value, str) and value.startswith("TBD_BEFORE_FREEZE"):
        unresolved.append(path)
    return unresolved
