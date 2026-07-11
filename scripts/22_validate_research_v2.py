#!/usr/bin/env python3
"""Validate the v2 protocol manifest and dry-run verifier allocations."""

from __future__ import annotations

import argparse
from pathlib import Path

from routing.research_manifest import (
    load_research_manifest,
    validate_research_manifest,
    verifier_conditions_from_manifest,
)
from routing.verifier_conditions import allocate_verifier_tests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = PROJECT_ROOT / "experiments" / "research_v2" / "manifest.json"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--require-frozen", action="store_true")
    args = parser.parse_args()

    manifest = load_research_manifest(args.manifest)
    errors = validate_research_manifest(
        manifest,
        require_frozen=args.require_frozen,
    )
    if errors:
        raise SystemExit("Manifest is not collection-ready:\n- " + "\n- ".join(errors))

    synthetic_tests = [f"assert candidate({i}) == expected_{i}" for i in range(8)]
    print(f"manifest={args.manifest}")
    print(f"status={manifest['status']}")
    for condition in verifier_conditions_from_manifest(manifest):
        allocation = allocate_verifier_tests(
            synthetic_tests,
            task_id="synthetic/task-0",
            condition=condition,
        )
        print(
            f"{condition.name}: visible={len(allocation.visible_tests)} "
            f"hidden={len(allocation.hidden_tests)} "
            f"indices={list(allocation.visible_indices)}"
        )


if __name__ == "__main__":
    main()
