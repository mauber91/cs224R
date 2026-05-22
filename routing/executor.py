"""Sandboxed execution of MBPP unit tests on generated code."""

from __future__ import annotations

import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class TestResult:
    tests_passed: int
    tests_total: int
    test_score: float
    error_type: str | None
    stderr_tail: str
    timeout: bool

    @property
    def passed(self) -> bool:
        return self.tests_total > 0 and self.tests_passed == self.tests_total


def _build_test_script(
    generated_code: str,
    test_setup_code: str,
    test_list: list[str],
) -> str:
    parts = [
        "import sys",
        generated_code.strip(),
    ]
    if test_setup_code.strip():
        parts.append(test_setup_code.strip())
    parts.append("_passed = 0")
    parts.append("_total = 0")
    for i, assertion in enumerate(test_list):
        parts.append(f"_total += 1")
        parts.append("try:")
        parts.append(f"    {assertion}")
        parts.append("    _passed += 1")
        parts.append("except Exception as e:")
        parts.append(f'    print(f"ASSERT_FAIL:{i}:{{type(e).__name__}}:{{e}}", file=sys.stderr)')
    parts.append('print(f"SCORE:{_passed}/{_total}")')
    return "\n".join(parts) + "\n"


def run_tests(
    generated_code: str,
    test_list: list[str],
    test_setup_code: str = "",
    *,
    timeout_s: float = 10.0,
) -> TestResult:
    """
    Run MBPP assertions in an isolated subprocess.

    Returns per-assertion pass count and test_score = tests_passed / tests_total.
    """
    tests_total = len(test_list)
    if tests_total == 0:
        return TestResult(
            tests_passed=0,
            tests_total=0,
            test_score=0.0,
            error_type="no_tests",
            stderr_tail="",
            timeout=False,
        )

    script = _build_test_script(generated_code, test_setup_code, test_list)

    with tempfile.NamedTemporaryFile(
        mode="w",
        suffix=".py",
        delete=False,
        encoding="utf-8",
    ) as f:
        f.write(script)
        script_path = Path(f.name)

    try:
        proc = subprocess.run(
            [sys.executable, "-I", str(script_path)],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired as e:
        stderr = (e.stderr or "") if isinstance(e.stderr, str) else ""
        return TestResult(
            tests_passed=0,
            tests_total=tests_total,
            test_score=0.0,
            error_type="timeout",
            stderr_tail=stderr[-500:],
            timeout=True,
        )
    finally:
        script_path.unlink(missing_ok=True)

    stderr = proc.stderr or ""
    stdout = proc.stdout or ""

    if proc.returncode != 0 and "SCORE:" not in stdout:
        err = "syntax_error" if "SyntaxError" in stderr else "runtime_error"
        if "ASSERT_FAIL" in stderr:
            err = "assertion_failure"
        return TestResult(
            tests_passed=_parse_score(stdout)[0],
            tests_total=tests_total,
            test_score=_parse_score(stdout)[0] / tests_total,
            error_type=err,
            stderr_tail=stderr[-500:],
            timeout=False,
        )

    passed, total = _parse_score(stdout)
    if total == 0:
        total = tests_total
    score = passed / total if total > 0 else 0.0
    err = None if passed == total else "assertion_failure"

    return TestResult(
        tests_passed=passed,
        tests_total=total,
        test_score=score,
        error_type=err,
        stderr_tail=stderr[-500:],
        timeout=False,
    )


def _parse_score(stdout: str) -> tuple[int, int]:
    for line in stdout.strip().splitlines():
        if line.startswith("SCORE:"):
            body = line.removeprefix("SCORE:").strip()
            if "/" in body:
                a, b = body.split("/", 1)
                return int(a), int(b)
    return 0, 0
