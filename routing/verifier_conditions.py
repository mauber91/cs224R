"""Deterministic verifier allocations and controlled observation noise for v2."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Literal

AllocationMode = Literal["none", "fixed", "fraction", "maximum"]


@dataclass(frozen=True)
class VerifierCondition:
    """One prospectively specified verifier-information condition."""

    name: str
    allocation: AllocationMode
    visible_count: int | None = None
    visible_fraction: float | None = None
    min_hidden_tests: int = 1
    selection_seed: int = 0
    syntax_check: bool = False
    false_positive_rate: float = 0.0
    false_negative_rate: float = 0.0
    missing_rate: float = 0.0

    def validate(self) -> None:
        if not self.name.strip():
            raise ValueError("verifier condition name must not be empty")
        if self.allocation not in {"none", "fixed", "fraction", "maximum"}:
            raise ValueError(f"unknown allocation mode: {self.allocation!r}")
        if self.min_hidden_tests < 1:
            raise ValueError("min_hidden_tests must be at least 1")
        if self.allocation == "fixed":
            if self.visible_count is None or self.visible_count < 1:
                raise ValueError("fixed allocation requires visible_count >= 1")
        elif self.visible_count is not None:
            raise ValueError("visible_count is only valid for fixed allocation")
        if self.allocation == "fraction":
            if self.visible_fraction is None or not 0.0 < self.visible_fraction < 1.0:
                raise ValueError(
                    "fraction allocation requires 0 < visible_fraction < 1"
                )
        elif self.visible_fraction is not None:
            raise ValueError("visible_fraction is only valid for fraction allocation")
        for field, value in (
            ("false_positive_rate", self.false_positive_rate),
            ("false_negative_rate", self.false_negative_rate),
            ("missing_rate", self.missing_rate),
        ):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{field} must be in [0, 1], got {value}")


@dataclass(frozen=True)
class VerifierTestAllocation:
    """Visible and hidden test partitions for one task and condition."""

    condition: str
    visible_tests: tuple[str, ...]
    hidden_tests: tuple[str, ...]
    visible_indices: tuple[int, ...]
    hidden_indices: tuple[int, ...]


@dataclass(frozen=True)
class VerifierCandidateAllocation:
    """Visible and unused candidates when evaluation tests are externally held out."""

    condition: str
    visible_candidates: tuple[str, ...]
    unused_candidates: tuple[str, ...]
    visible_indices: tuple[int, ...]
    unused_indices: tuple[int, ...]


@dataclass(frozen=True)
class BinaryVerifierObservation:
    """A possibly missing or corrupted binary verifier result."""

    true_passed: bool
    observed_passed: bool | None
    corruption: Literal[
        "none",
        "missing",
        "false_positive",
        "false_negative",
    ]


def reserve_evaluation_tests(
    tests: list[str] | tuple[str, ...],
    *,
    task_id: object,
    selection_seed: int,
    reserve_count: int = 1,
) -> VerifierTestAllocation:
    """Create one fixed evaluation reserve shared by all verifier conditions.

    The returned ``visible_tests`` are verifier candidates and
    ``hidden_tests`` are the fixed evaluation tests. Using the same seed as the
    verifier conditions guarantees that no condition can expose a reserved
    test, including the maximum-visibility condition.
    """
    tests = tuple(str(test) for test in tests)
    if reserve_count < 1:
        raise ValueError("reserve_count must be at least 1")
    if len(tests) <= reserve_count:
        raise ValueError(
            f"task {task_id!r} has {len(tests)} tests; reserving "
            f"{reserve_count} leaves no verifier candidates"
        )
    ranked = _rank_test_indices(tests, task_id=task_id, selection_seed=selection_seed)
    hidden_set = set(ranked[-reserve_count:])
    visible_indices = tuple(i for i in range(len(tests)) if i not in hidden_set)
    hidden_indices = tuple(i for i in range(len(tests)) if i in hidden_set)
    return VerifierTestAllocation(
        condition="fixed_evaluation_reserve",
        visible_tests=tuple(tests[i] for i in visible_indices),
        hidden_tests=tuple(tests[i] for i in hidden_indices),
        visible_indices=visible_indices,
        hidden_indices=hidden_indices,
    )


def allocate_verifier_tests(
    tests: list[str] | tuple[str, ...],
    *,
    task_id: object,
    condition: VerifierCondition,
) -> VerifierTestAllocation:
    """Partition tests deterministically while reserving held-out evaluation tests."""
    condition.validate()
    tests = tuple(str(test) for test in tests)
    if len(tests) < condition.min_hidden_tests:
        raise ValueError(
            f"task {task_id!r} has {len(tests)} tests; "
            f"cannot reserve {condition.min_hidden_tests} hidden tests"
        )

    max_visible = len(tests) - condition.min_hidden_tests
    requested = _requested_visible_count(len(tests), condition)
    if requested > max_visible:
        raise ValueError(
            f"condition {condition.name!r} requests {requested} visible tests for "
            f"task {task_id!r}, but at most {max_visible} can be exposed while "
            f"reserving {condition.min_hidden_tests} hidden"
        )

    ranked = _rank_test_indices(
        tests,
        task_id=task_id,
        selection_seed=condition.selection_seed,
    )
    visible_set = set(ranked[:requested])
    visible_indices = tuple(i for i in range(len(tests)) if i in visible_set)
    hidden_indices = tuple(i for i in range(len(tests)) if i not in visible_set)
    return VerifierTestAllocation(
        condition=condition.name,
        visible_tests=tuple(tests[i] for i in visible_indices),
        hidden_tests=tuple(tests[i] for i in hidden_indices),
        visible_indices=visible_indices,
        hidden_indices=hidden_indices,
    )


def allocate_verifier_candidates(
    candidates: list[str] | tuple[str, ...],
    *,
    task_id: object,
    condition: VerifierCondition,
) -> VerifierCandidateAllocation:
    """Allocate public verifier candidates when evaluation tests are separate.

    Unlike ``allocate_verifier_tests``, maximum visibility may expose every
    candidate because the benchmark adapter already provides a disjoint private
    evaluation set.
    """
    condition.validate()
    candidates = tuple(str(candidate) for candidate in candidates)
    if not candidates and condition.allocation != "none":
        raise ValueError(f"task {task_id!r} has no verifier candidates")
    if condition.allocation == "none":
        requested = 0
    elif condition.allocation == "fixed":
        assert condition.visible_count is not None
        requested = condition.visible_count
    elif condition.allocation == "fraction":
        assert condition.visible_fraction is not None
        requested = max(1, math.ceil(len(candidates) * condition.visible_fraction))
    else:
        requested = len(candidates)
    if requested > len(candidates):
        raise ValueError(
            f"condition {condition.name!r} requests {requested} candidates for "
            f"task {task_id!r}, which has {len(candidates)}"
        )
    ranked = _rank_test_indices(
        candidates,
        task_id=task_id,
        selection_seed=condition.selection_seed,
    )
    visible_set = set(ranked[:requested])
    visible_indices = tuple(i for i in range(len(candidates)) if i in visible_set)
    unused_indices = tuple(i for i in range(len(candidates)) if i not in visible_set)
    return VerifierCandidateAllocation(
        condition=condition.name,
        visible_candidates=tuple(candidates[i] for i in visible_indices),
        unused_candidates=tuple(candidates[i] for i in unused_indices),
        visible_indices=visible_indices,
        unused_indices=unused_indices,
    )


def observe_binary_verifier(
    true_passed: bool,
    *,
    task_id: object,
    replicate: int,
    condition: VerifierCondition,
) -> BinaryVerifierObservation:
    """Apply prospectively configured missingness and asymmetric label noise."""
    condition.validate()
    if _uniform("missing", condition, task_id, replicate) < condition.missing_rate:
        return BinaryVerifierObservation(true_passed, None, "missing")
    if true_passed:
        if (
            _uniform("false-negative", condition, task_id, replicate)
            < condition.false_negative_rate
        ):
            return BinaryVerifierObservation(true_passed, False, "false_negative")
    elif (
        _uniform("false-positive", condition, task_id, replicate)
        < condition.false_positive_rate
    ):
        return BinaryVerifierObservation(true_passed, True, "false_positive")
    return BinaryVerifierObservation(true_passed, true_passed, "none")


def _requested_visible_count(total: int, condition: VerifierCondition) -> int:
    if condition.allocation == "none":
        return 0
    if condition.allocation == "fixed":
        assert condition.visible_count is not None
        return condition.visible_count
    if condition.allocation == "fraction":
        assert condition.visible_fraction is not None
        return max(1, math.ceil(total * condition.visible_fraction))
    return total - condition.min_hidden_tests


def _rank_test_indices(
    tests: tuple[str, ...],
    *,
    task_id: object,
    selection_seed: int,
) -> list[int]:
    return sorted(
        range(len(tests)),
        key=lambda index: (
            _digest("test-allocation", selection_seed, task_id, tests[index]),
            index,
        ),
    )


def _uniform(
    channel: str,
    condition: VerifierCondition,
    task_id: object,
    replicate: int,
) -> float:
    value = int.from_bytes(
        _digest(channel, condition.selection_seed, task_id, replicate)[:8],
        byteorder="big",
    )
    return value / 2**64


def _digest(*parts: object) -> bytes:
    payload = "\x1f".join(str(part) for part in parts).encode("utf-8")
    return hashlib.sha256(payload).digest()
