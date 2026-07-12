"""Pinned LiveCodeBench adapter and pre-inference eligibility ledger."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import pickletools
import zlib
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any

import pandas as pd
from datasets import load_dataset

from routing.benchmark_adapter import (
    CodeBenchmarkTask,
    CodeTestCase,
    stable_test_cases,
)

LCB_DATASET_ID = "livecodebench/code_generation_lite"
LCB_DATASET_REVISION = "0fe84c3912ea0c4d4a78037083943e8f0c4dd505"
LCB_RELEASE = "v4_v6"
LCB_RELEASE_FILES = ("test4.jsonl", "test5.jsonl", "test6.jsonl")
LCB_EXPECTED_RAW_TASKS = 443
LCB_EXPECTED_ELIGIBLE_TASKS = 442
LCB_MIN_CONTEST_DATE = "2024-08-01T00:00:00"
LCB_EVALUATOR_REPOSITORY = "https://github.com/LiveCodeBench/LiveCodeBench"
LCB_EVALUATOR_REVISION = "28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24"
LCB_BENCHMARK_ID = "livecodebench_primary"


@dataclass(frozen=True)
class LiveCodeBenchPreparation:
    tasks: tuple[CodeBenchmarkTask, ...]
    ledger: pd.DataFrame

    @property
    def ledger_checksum(self) -> str:
        csv = self.ledger.to_csv(index=False, lineterminator="\n")
        return hashlib.sha256(csv.encode("utf-8")).hexdigest()


def load_livecodebench_rows(
    *,
    streaming: bool = True,
    cache_dir: str | None = None,
) -> Iterable[dict[str, Any]]:
    """Load pinned official release files without executing dataset code.

    The official repository currently uses a Python loading script. Loading the
    JSONL files directly avoids trusting remote code and pins the exact files by
    repository commit.
    """
    urls = [
        "https://huggingface.co/datasets/"
        f"{LCB_DATASET_ID}/resolve/{LCB_DATASET_REVISION}/{filename}"
        for filename in LCB_RELEASE_FILES
    ]
    return load_dataset(
        "json",
        data_files={"test": urls},
        split="test",
        streaming=streaming,
        cache_dir=cache_dir,
    )


def prepare_livecodebench_rows(
    rows: Iterable[dict[str, Any]],
    *,
    expected_raw_tasks: int | None = None,
    expected_eligible_tasks: int | None = None,
) -> LiveCodeBenchPreparation:
    """Adapt rows and determine eligibility before any model inference."""
    tasks: list[CodeBenchmarkTask] = []
    ledger_rows: list[dict[str, Any]] = []
    seen_task_ids: set[str] = set()
    raw_count = 0
    for raw_index, row in enumerate(rows):
        raw_count += 1
        fallback_id = f"malformed-row-{raw_index}"
        try:
            task = livecodebench_task_from_row(row)
            task_id = task.task_id
            reasons = eligibility_reasons(task)
            if task_id in seen_task_ids:
                reasons.append("duplicate_task_id")
            seen_task_ids.add(task_id)
            eligible = not reasons
            if eligible:
                tasks.append(task)
            ledger_rows.append(_ledger_row(raw_index, task, eligible, reasons))
        except Exception as exc:
            ledger_rows.append(
                {
                    "raw_index": raw_index,
                    "task_id": str(row.get("question_id", fallback_id)),
                    "eligible": False,
                    "exclusion_reasons": "malformed_row",
                    "adapter_error": f"{type(exc).__name__}: {exc}",
                    "platform": row.get("platform"),
                    "contest_date": row.get("contest_date"),
                    "difficulty": row.get("difficulty"),
                    "test_type": None,
                    "verifier_test_count": None,
                    "evaluation_test_count": None,
                    "task_checksum": None,
                }
            )
    if expected_raw_tasks is not None and raw_count != expected_raw_tasks:
        raise ValueError(
            f"expected {expected_raw_tasks} raw LiveCodeBench tasks, got {raw_count}"
        )
    ledger = pd.DataFrame(ledger_rows).sort_values("raw_index").reset_index(drop=True)
    if expected_eligible_tasks is not None and len(tasks) != expected_eligible_tasks:
        raise ValueError(
            f"expected {expected_eligible_tasks} eligible LiveCodeBench tasks, "
            f"got {len(tasks)}"
        )
    return LiveCodeBenchPreparation(tasks=tuple(tasks), ledger=ledger)


def livecodebench_task_from_row(row: dict[str, Any]) -> CodeBenchmarkTask:
    required = {
        "question_content",
        "platform",
        "question_id",
        "contest_id",
        "contest_date",
        "starter_code",
        "difficulty",
        "public_test_cases",
        "private_test_cases",
        "metadata",
    }
    missing = sorted(required - set(row))
    if missing:
        raise ValueError(f"missing required fields: {missing}")
    platform = str(row["platform"]).strip().lower()
    question_id = str(row["question_id"]).strip()
    if not platform or not question_id:
        raise ValueError("platform and question_id must not be empty")
    metadata = _json_object(row["metadata"], field="metadata")
    public = stable_test_cases(_decode_tests(row["public_test_cases"]))
    private = stable_test_cases(_decode_tests(row["private_test_cases"]))
    return CodeBenchmarkTask(
        benchmark_id=LCB_BENCHMARK_ID,
        benchmark_revision=LCB_DATASET_REVISION,
        task_id=f"{platform}/{question_id}",
        prompt=_format_prompt(
            str(row["question_content"]), str(row.get("starter_code", ""))
        ),
        starter_code=str(row.get("starter_code", "")),
        platform=platform,
        contest_id=str(row["contest_id"]),
        contest_date=_normalize_date(row["contest_date"]),
        difficulty=str(row["difficulty"]).strip().lower(),
        function_name=(
            str(metadata["func_name"]) if metadata.get("func_name") else None
        ),
        verifier_tests=public,
        evaluation_tests=private,
        metadata=metadata,
    )


def eligibility_reasons(task: CodeBenchmarkTask) -> list[str]:
    reasons: list[str] = []
    if not task.verifier_tests:
        reasons.append("no_public_verifier_tests")
    if not task.evaluation_tests:
        reasons.append("no_private_evaluation_tests")
    test_types = {
        test.test_type for test in task.verifier_tests + task.evaluation_tests
    }
    if len(test_types) > 1:
        reasons.append("mixed_test_types")
    if test_types == {"functional"} and not task.function_name:
        reasons.append("functional_test_missing_function_name")
    if task.platform not in {"leetcode", "codeforces", "atcoder"}:
        reasons.append("unsupported_platform")
    if task.difficulty not in {"easy", "medium", "hard"}:
        reasons.append("unsupported_difficulty")
    if datetime.fromisoformat(task.contest_date) < datetime.fromisoformat(
        LCB_MIN_CONTEST_DATE
    ):
        reasons.append("contest_before_2024_08_01")
    return reasons


def _decode_tests(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, str):
        raise ValueError("test cases must be encoded as a string")
    try:
        decoded = json.loads(value)
    except json.JSONDecodeError:
        decoded = json.loads(_safe_decode_compressed_json(value))
    if not isinstance(decoded, list) or not all(isinstance(item, dict) for item in decoded):
        raise ValueError("decoded test cases must be a list of objects")
    return decoded


def _safe_decode_compressed_json(value: str) -> str:
    """Decode LCB's base64/zlib/pickle string without executing pickle opcodes."""
    try:
        payload = zlib.decompress(base64.b64decode(value, validate=True))
    except Exception as exc:
        raise ValueError("invalid compressed private tests") from exc
    allowed = {"PROTO", "FRAME", "BINUNICODE", "SHORT_BINUNICODE", "BINUNICODE8", "MEMOIZE", "STOP"}
    strings: list[str] = []
    try:
        for opcode, argument, _ in pickletools.genops(io.BytesIO(payload)):
            if opcode.name not in allowed:
                raise ValueError(f"unsafe pickle opcode: {opcode.name}")
            if opcode.name in {"BINUNICODE", "SHORT_BINUNICODE", "BINUNICODE8"}:
                strings.append(argument)
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError("invalid private-test pickle") from exc
    if len(strings) != 1 or not isinstance(strings[0], str):
        raise ValueError("private-test pickle must contain exactly one JSON string")
    return strings[0]


def _json_object(value: Any, *, field: str) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if not isinstance(value, str):
        raise ValueError(f"{field} must be a JSON object string")
    decoded = json.loads(value)
    if not isinstance(decoded, dict):
        raise ValueError(f"{field} must decode to an object")
    return decoded


def _normalize_date(value: Any) -> str:
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, date):
        return datetime.combine(value, datetime.min.time()).isoformat()
    text = str(value).strip()
    if not text:
        raise ValueError("contest_date must not be empty")
    return datetime.fromisoformat(text).isoformat()


def _format_prompt(question: str, starter_code: str) -> str:
    prompt = f"### Question:\n{question.strip()}\n\n"
    if starter_code.strip():
        prompt += (
            "### Format: You will use the following starter code to write the "
            "solution to the problem and enclose your code within delimiters.\n"
            f"```python\n{starter_code.strip()}\n```\n\n"
        )
    else:
        prompt += (
            "### Format: Read the inputs from stdin solve the problem and write "
            "the answer to stdout (do not directly test on the sample inputs). "
            "Enclose your code within delimiters as follows. Ensure that when "
            "the python program runs, it reads the inputs, runs the algorithm "
            "and writes output to STDOUT.\n"
            "```python\n# YOUR CODE HERE\n```\n\n"
        )
    return prompt + "### Answer: (use the provided format with backticks)\n\n"


def _ledger_row(
    raw_index: int,
    task: CodeBenchmarkTask,
    eligible: bool,
    reasons: list[str],
) -> dict[str, Any]:
    types = sorted(
        {test.test_type for test in task.verifier_tests + task.evaluation_tests}
    )
    return {
        "raw_index": raw_index,
        "task_id": task.task_id,
        "eligible": eligible,
        "exclusion_reasons": ";".join(reasons),
        "adapter_error": None,
        "platform": task.platform,
        "contest_date": task.contest_date,
        "difficulty": task.difficulty,
        "test_type": ";".join(types),
        "verifier_test_count": len(task.verifier_tests),
        "evaluation_test_count": len(task.evaluation_tests),
        "task_checksum": task.task_checksum,
    }
