"""Leakage-safe visible/hidden rescoring for verifier-aware routing."""

from __future__ import annotations

from collections.abc import Iterable

import pandas as pd

from routing.executor import run_tests
from routing.mbpp import MBPPTask


def split_visible_hidden_tests(
    task: MBPPTask,
    *,
    n_visible: int = 1,
) -> tuple[list[str], list[str]]:
    """Split task tests into verifier-visible and held-out assertions."""
    if n_visible < 0:
        raise ValueError(f"n_visible must be non-negative, got {n_visible}")
    if n_visible >= len(task.test_list):
        raise ValueError(
            f"task {task.task_id} has {len(task.test_list)} tests; "
            f"n_visible={n_visible} leaves no held-out tests"
        )
    return task.test_list[:n_visible], task.test_list[n_visible:]


def rescore_code_visible_hidden(
    code: str,
    task: MBPPTask,
    *,
    n_visible: int = 1,
    timeout_s: float = 10.0,
) -> dict[str, float | str | bool | None]:
    """Execute one completion separately against visible and held-out tests."""
    visible, hidden = split_visible_hidden_tests(task, n_visible=n_visible)
    setup = task.test_setup_code()
    vis = run_tests(code, visible, setup, timeout_s=timeout_s)
    hid = run_tests(code, hidden, setup, timeout_s=timeout_s)
    return {
        "visible_tests_passed": vis.tests_passed,
        "visible_tests_total": vis.tests_total,
        "visible_score": vis.test_score,
        "visible_error": vis.error_type,
        "visible_timeout": vis.timeout,
        "hidden_tests_passed": hid.tests_passed,
        "hidden_tests_total": hid.tests_total,
        "hidden_score": hid.test_score,
        "hidden_error": hid.error_type,
        "hidden_timeout": hid.timeout,
    }


def rescore_binary_routing_df(
    df: pd.DataFrame,
    tasks: Iterable[MBPPTask],
    *,
    n_visible: int = 1,
    timeout_s: float = 10.0,
) -> pd.DataFrame:
    """Add visible/hidden score columns for binary cheap and expensive arms."""
    tasks_by_id = {task.task_id: task for task in tasks}
    rows: list[dict] = []
    for _, row in df.iterrows():
        task_id = int(row["task_id"])
        task = tasks_by_id.get(task_id)
        if task is None:
            raise KeyError(f"missing MBPP task_id={task_id}")
        cheap = rescore_code_visible_hidden(
            str(row["cheap_code"]),
            task,
            n_visible=n_visible,
            timeout_s=timeout_s,
        )
        expensive = rescore_code_visible_hidden(
            str(row["expensive_code"]),
            task,
            n_visible=n_visible,
            timeout_s=timeout_s,
        )
        payload = row.to_dict()
        payload.update({f"cheap_{key}": value for key, value in cheap.items()})
        payload.update({f"expensive_{key}": value for key, value in expensive.items()})
        rows.append(payload)
    return pd.DataFrame(rows)

