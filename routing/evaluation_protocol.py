"""Shared, deterministic evaluation protocol helpers."""

from __future__ import annotations

import hashlib


def stable_task_split(
    task_id: object,
    *,
    seed: int = 0,
    validation_fraction: float = 0.5,
) -> str:
    """Assign a task to validation or test reproducibly across processes."""
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be strictly between 0 and 1")

    key = f"{seed}:{task_id}".encode("utf-8")
    digest = hashlib.sha256(key).digest()
    value = int.from_bytes(digest[:8], byteorder="big") / 2**64
    return "validation" if value < validation_fraction else "test"
