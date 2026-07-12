"""Tests for the pinned LiveCodeBench adapter and eligibility protocol."""

from __future__ import annotations

import base64
import json
import pickle
import zlib

import pytest

from routing.benchmark_adapter import stable_test_cases
from routing.livecodebench import (
    LCB_DATASET_REVISION,
    livecodebench_task_from_row,
    prepare_livecodebench_rows,
)
from routing.verifier_conditions import (
    VerifierCondition,
    allocate_verifier_candidates,
)


def encoded_tests(tests: list[dict[str, str]]) -> str:
    payload = pickle.dumps(json.dumps(tests), protocol=4)
    return base64.b64encode(zlib.compress(payload)).decode("ascii")


def row(
    *,
    public: list[dict[str, str]] | None = None,
    private: list[dict[str, str]] | None = None,
    metadata: dict | None = None,
) -> dict:
    public = public if public is not None else [
        {"input": "1\n", "output": "2\n", "testtype": "stdin"},
        {"input": "2\n", "output": "4\n", "testtype": "stdin"},
    ]
    private = private if private is not None else [
        {"input": "3\n", "output": "6\n", "testtype": "stdin"}
    ]
    return {
        "question_title": "Double",
        "question_content": "Read an integer and print twice its value.",
        "platform": "codeforces",
        "question_id": "fixture_A",
        "contest_id": "fixture",
        "contest_date": "2025-01-01T00:00:00",
        "starter_code": "",
        "difficulty": "easy",
        "public_test_cases": json.dumps(public),
        "private_test_cases": encoded_tests(private),
        "metadata": json.dumps(metadata or {}),
    }


def test_adapter_preserves_public_private_boundary_and_pinned_revision() -> None:
    task = livecodebench_task_from_row(row())

    assert task.task_id == "codeforces/fixture_A"
    assert task.benchmark_revision == LCB_DATASET_REVISION
    assert len(task.verifier_tests) == 2
    assert len(task.evaluation_tests) == 1
    assert not (
        {test.test_id for test in task.verifier_tests}
        & {test.test_id for test in task.evaluation_tests}
    )
    assert "Read the inputs from stdin" in task.prompt


def test_official_evaluation_sample_matches_livecodebench_shape() -> None:
    task = livecodebench_task_from_row(row())

    sample = json.loads(task.official_evaluation_sample()["input_output"])

    assert sample == {"inputs": ["3\n"], "outputs": ["6\n"], "fn_name": None}


def test_maximum_condition_exposes_all_public_but_no_private_tests() -> None:
    task = livecodebench_task_from_row(row())
    condition = VerifierCondition(
        name="maximum",
        allocation="maximum",
        min_hidden_tests=1,
        selection_seed=224,
    )

    allocation = allocate_verifier_candidates(
        [test.test_id for test in task.verifier_tests],
        task_id=task.task_id,
        condition=condition,
    )

    assert len(allocation.visible_candidates) == 2
    assert allocation.unused_candidates == ()
    assert not (
        set(allocation.visible_candidates)
        & {test.test_id for test in task.evaluation_tests}
    )


def test_eligibility_ledger_excludes_missing_public_tests() -> None:
    prepared = prepare_livecodebench_rows([row(public=[])])

    assert prepared.tasks == ()
    assert not bool(prepared.ledger.iloc[0]["eligible"])
    assert (
        prepared.ledger.iloc[0]["exclusion_reasons"]
        == "no_public_verifier_tests"
    )


def test_eligibility_ledger_excludes_pre_window_task() -> None:
    old = row()
    old["contest_date"] = "2023-08-26T19:30:00"

    prepared = prepare_livecodebench_rows([old])

    assert prepared.tasks == ()
    assert prepared.ledger.iloc[0]["exclusion_reasons"] == (
        "contest_before_2024_08_01"
    )


def test_functional_tests_require_function_name() -> None:
    functional = [{"input": "[1]", "output": "2", "testtype": "functional"}]
    prepared = prepare_livecodebench_rows(
        [row(public=functional, private=functional, metadata={})]
    )

    assert (
        prepared.ledger.iloc[0]["exclusion_reasons"]
        == "functional_test_missing_function_name"
    )


def test_stable_test_ids_disambiguate_duplicate_cases() -> None:
    duplicate = {"input": "1", "output": "2", "testtype": "stdin"}

    tests = stable_test_cases([duplicate, duplicate])

    assert tests[0].test_id.endswith(":0")
    assert tests[1].test_id.endswith(":1")
    assert tests[0].test_id != tests[1].test_id


def test_private_test_decoder_rejects_executable_pickle() -> None:
    malicious_shape = base64.b64encode(zlib.compress(pickle.dumps(eval))).decode(
        "ascii"
    )
    malformed = row()
    malformed["private_test_cases"] = malicious_shape

    with pytest.raises(ValueError, match="unsafe pickle opcode"):
        livecodebench_task_from_row(malformed)


def test_full_preparation_checks_raw_task_count() -> None:
    with pytest.raises(ValueError, match="expected 443"):
        prepare_livecodebench_rows([row()], expected_raw_tasks=443)
