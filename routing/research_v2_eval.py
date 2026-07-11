"""Cached-generation rescoring for the prospective v2 verifier study."""

from __future__ import annotations

import ast
from collections.abc import Callable, Iterable
from typing import Any

import pandas as pd

from routing.executor import TestResult, run_tests
from routing.mbpp import MBPPTask
from routing.verifier_conditions import (
    VerifierCondition,
    allocate_verifier_tests,
    observe_binary_verifier,
    reserve_evaluation_tests,
)

TestRunner = Callable[[str, list[str], str], TestResult]


def syntax_is_valid(code: str) -> bool:
    """Return whether code parses as Python without executing it."""
    try:
        ast.parse(code)
    except (SyntaxError, ValueError, TypeError):
        return False
    return True


def rescore_cached_generations(
    records: Iterable[dict[str, Any]],
    tasks: Iterable[MBPPTask],
    conditions: Iterable[VerifierCondition],
    *,
    timeout_s: float = 10.0,
) -> pd.DataFrame:
    """Produce one long-form row per generation and verifier condition.

    The evaluation reserve is fixed for a task across every condition. This
    avoids changing the outcome measure when verifier coverage changes.
    """
    tasks_by_id = {str(task.task_id): task for task in tasks}
    conditions = list(conditions)
    if not conditions:
        raise ValueError("at least one verifier condition is required")
    seeds = {condition.selection_seed for condition in conditions}
    reserves = {condition.min_hidden_tests for condition in conditions}
    if len(seeds) != 1 or len(reserves) != 1:
        raise ValueError(
            "all conditions must share selection_seed and min_hidden_tests so "
            "the evaluation reserve is invariant"
        )
    selection_seed = next(iter(seeds))
    reserve_count = next(iter(reserves))

    output: list[dict[str, Any]] = []
    for record in records:
        task_id = str(record.get("task_id"))
        task = tasks_by_id.get(task_id)
        if task is None:
            raise KeyError(f"cached generation references unknown task_id={task_id!r}")
        code = record.get("code")
        if not isinstance(code, str):
            raise ValueError(f"generation for task_id={task_id!r} has no string code")

        reserve = reserve_evaluation_tests(
            task.test_list,
            task_id=task.task_id,
            selection_seed=selection_seed,
            reserve_count=reserve_count,
        )
        evaluation = run_tests(
            code,
            list(reserve.hidden_tests),
            task.test_setup_code(),
            timeout_s=timeout_s,
        )
        syntax_valid = syntax_is_valid(code)
        visible_cache: dict[tuple[int, ...], TestResult] = {}
        replicate = int(record.get("replicate", record.get("seed", 0)))

        for condition in conditions:
            allocation = allocate_verifier_tests(
                task.test_list,
                task_id=task.task_id,
                condition=condition,
            )
            if set(allocation.visible_indices) & set(reserve.hidden_indices):
                raise AssertionError(
                    f"condition {condition.name!r} exposed a reserved evaluation test"
                )

            visible_result: TestResult | None = None
            if allocation.visible_indices:
                visible_result = visible_cache.get(allocation.visible_indices)
                if visible_result is None:
                    visible_result = run_tests(
                        code,
                        list(allocation.visible_tests),
                        task.test_setup_code(),
                        timeout_s=timeout_s,
                    )
                    visible_cache[allocation.visible_indices] = visible_result

            true_verifier: bool | None
            if visible_result is not None:
                true_verifier = visible_result.passed
            elif condition.syntax_check:
                true_verifier = syntax_valid
            else:
                true_verifier = None

            if true_verifier is None:
                observed_verifier = None
                corruption = "not_observed"
            else:
                observation = observe_binary_verifier(
                    true_verifier,
                    task_id=task.task_id,
                    replicate=replicate,
                    condition=condition,
                )
                observed_verifier = observation.observed_passed
                corruption = observation.corruption

            output.append(
                {
                    "benchmark": "mbpp_sanitized_continuity",
                    "task_id": task.task_id,
                    "split": task.split,
                    "model_id": record.get("model_id"),
                    "replicate": replicate,
                    "source_cache_key": record.get("cache_key"),
                    "condition": condition.name,
                    "syntax_valid": syntax_valid,
                    "visible_indices": _indices_text(allocation.visible_indices),
                    "visible_tests_passed": (
                        visible_result.tests_passed if visible_result else None
                    ),
                    "visible_tests_total": (
                        visible_result.tests_total if visible_result else 0
                    ),
                    "visible_score": (
                        visible_result.test_score if visible_result else None
                    ),
                    "verifier_true_passed": true_verifier,
                    "verifier_observed_passed": observed_verifier,
                    "verifier_corruption": corruption,
                    "evaluation_indices": _indices_text(reserve.hidden_indices),
                    "evaluation_tests_passed": evaluation.tests_passed,
                    "evaluation_tests_total": evaluation.tests_total,
                    "evaluation_score": evaluation.test_score,
                    "evaluation_passed": evaluation.passed,
                    "evaluation_error": evaluation.error_type,
                    "evaluation_timeout": evaluation.timeout,
                    "prompt_tokens": record.get("prompt_tokens"),
                    "completion_tokens": record.get("completion_tokens"),
                    "generation_cost_raw": record.get("cost_raw"),
                    "generation_latency_s": record.get("latency_s"),
                }
            )
    return pd.DataFrame(output)


def _indices_text(indices: tuple[int, ...]) -> str:
    return ",".join(str(index) for index in indices)
