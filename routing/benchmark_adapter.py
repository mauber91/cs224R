"""Benchmark-neutral task and test records for prospective experiments."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Literal

TestType = Literal["stdin", "functional"]


@dataclass(frozen=True)
class CodeTestCase:
    """One stable, normalized code-evaluation test case."""

    test_id: str
    input: str
    output: str
    test_type: TestType

    def official_payload(self) -> dict[str, str]:
        return {
            "input": self.input,
            "output": self.output,
            "testtype": self.test_type,
        }


@dataclass(frozen=True)
class CodeBenchmarkTask:
    """A task with verifier candidates separated from evaluation tests."""

    benchmark_id: str
    benchmark_revision: str
    task_id: str
    prompt: str
    starter_code: str
    platform: str
    contest_id: str
    contest_date: str
    difficulty: str
    function_name: str | None
    verifier_tests: tuple[CodeTestCase, ...]
    evaluation_tests: tuple[CodeTestCase, ...]
    metadata: dict[str, Any]

    @property
    def task_checksum(self) -> str:
        identity = {
            "benchmark_id": self.benchmark_id,
            "benchmark_revision": self.benchmark_revision,
            "task_id": self.task_id,
            "prompt": self.prompt,
            "starter_code": self.starter_code,
            "verifier_test_ids": [test.test_id for test in self.verifier_tests],
            "evaluation_test_ids": [test.test_id for test in self.evaluation_tests],
        }
        return hashlib.sha256(_canonical_json(identity).encode("utf-8")).hexdigest()

    def official_evaluation_sample(
        self,
        tests: tuple[CodeTestCase, ...] | None = None,
    ) -> dict[str, str]:
        """Serialize tests in the exact input/output shape used by LCB's runner."""
        selected = tests if tests is not None else self.evaluation_tests
        return {
            "input_output": json.dumps(
                {
                    "inputs": [test.input for test in selected],
                    "outputs": [test.output for test in selected],
                    "fn_name": self.function_name,
                },
                sort_keys=True,
            )
        }

    def manifest_record(self) -> dict[str, Any]:
        """Return a release-safe record without private test contents."""
        return {
            "benchmark_id": self.benchmark_id,
            "benchmark_revision": self.benchmark_revision,
            "task_id": self.task_id,
            "platform": self.platform,
            "contest_id": self.contest_id,
            "contest_date": self.contest_date,
            "difficulty": self.difficulty,
            "function_name": self.function_name,
            "verifier_test_ids": [test.test_id for test in self.verifier_tests],
            "evaluation_test_ids": [test.test_id for test in self.evaluation_tests],
            "verifier_test_count": len(self.verifier_tests),
            "evaluation_test_count": len(self.evaluation_tests),
            "task_checksum": self.task_checksum,
        }


def stable_test_cases(raw_tests: list[dict[str, Any]]) -> tuple[CodeTestCase, ...]:
    """Normalize tests and assign order-independent content identities."""
    occurrences: dict[str, int] = {}
    tests: list[CodeTestCase] = []
    for raw in raw_tests:
        test_type = str(raw.get("testtype", ""))
        if test_type not in {"stdin", "functional"}:
            raise ValueError(f"unsupported test type: {test_type!r}")
        payload = {
            "input": str(raw.get("input", "")),
            "output": str(raw.get("output", "")),
            "testtype": test_type,
        }
        digest = hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()
        occurrence = occurrences.get(digest, 0)
        occurrences[digest] = occurrence + 1
        tests.append(
            CodeTestCase(
                test_id=f"sha256:{digest}:{occurrence}",
                input=payload["input"],
                output=payload["output"],
                test_type=test_type,  # type: ignore[arg-type]
            )
        )
    return tuple(tests)


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
