"""Run generated Python functions against deterministic unit tests in a subprocess."""

from __future__ import annotations

import ast
import json
import os
import re
import signal
import subprocess
import sys
from pathlib import Path
from typing import Any

from rlvr_gym.types import VerificationResult, combine_rewards

_FENCE = re.compile(r"```(?:python|py)?\s*\n?(.*?)```", re.IGNORECASE | re.DOTALL)
_WORKER = Path(__file__).with_name("sandbox_worker.py")


def extract_code(response: str) -> str | None:
    """Pull the last fenced Python block, or the longest parseable ``def`` prefix."""
    if not isinstance(response, str):
        response = str(response)
    fences = _FENCE.findall(response)
    for block in reversed(fences):
        if "def " in block:
            return block.strip() + "\n"
    lines = response.splitlines()
    start = None
    for index, line in enumerate(lines):
        stripped = line.lstrip()
        if stripped.startswith("def "):
            start = index
            break
    if start is None:
        return None
    snippet = "\n".join(lines[start:])
    best: str | None = None
    collected: list[str] = []
    for line in snippet.splitlines():
        collected.append(line)
        chunk = "\n".join(collected) + "\n"
        try:
            tree = ast.parse(chunk)
        except SyntaxError:
            continue
        if any(isinstance(node, ast.FunctionDef) for node in tree.body):
            best = chunk
    return best


def _clean_env() -> dict[str, str]:
    env = {
        "PATH": os.environ.get("PATH", ""),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
        "PYTHONHASHSEED": "0",
        "LC_ALL": os.environ.get("LC_ALL", "C.UTF-8"),
        "LANG": os.environ.get("LANG", "C.UTF-8"),
    }
    return env


def _kill(proc: subprocess.Popen[bytes]) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=1)
    except subprocess.TimeoutExpired:
        proc.kill()


def run_sandboxed_many(
    cases: list[dict[str, Any]],
    *,
    timeout_s: float,
    memory_mb: int = 512,
    cpu_seconds: int = 8,
) -> list[dict[str, Any]]:
    """Score many functions in one sandboxed interpreter.

    A wall-clock timeout fails the whole batch. Training uses this to avoid
    paying interpreter startup once per completion; ``run_sandboxed`` remains
    the one-case API with its own timeout.
    """
    if timeout_s <= 0:
        raise ValueError("timeout_s must be positive")
    if not cases:
        return []
    payload = {
        "cases": cases,
        "memory_mb": memory_mb,
        "cpu_seconds": cpu_seconds,
    }
    proc = subprocess.Popen(
        [sys.executable, "-I", "-S", str(_WORKER)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=_clean_env(),
        start_new_session=True,
        cwd=os.environ.get("TMPDIR", "/tmp"),
    )
    try:
        stdout, stderr = proc.communicate(json.dumps(payload).encode(), timeout=timeout_s)
    except subprocess.TimeoutExpired:
        _kill(proc)
        return [
            {
                "status": "timeout",
                "function_found": True,
                "results": [],
                "error": "timeout",
            }
            for _ in cases
        ]
    text = stdout.decode("utf-8", errors="replace").strip()
    err = stderr.decode("utf-8", errors="replace")[:400]
    if not text:
        failure = {
            "status": "error",
            "function_found": False,
            "results": [],
            "error": err or f"worker exited {proc.returncode}",
        }
        return [dict(failure) for _ in cases]
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        failure = {
            "status": "error",
            "function_found": False,
            "results": [],
            "error": f"bad worker output: {text[:200]}",
        }
        return [dict(failure) for _ in cases]
    rows = parsed.get("cases") if isinstance(parsed, dict) else None
    if not isinstance(rows, list) or len(rows) != len(cases):
        failure = {
            "status": "error",
            "function_found": False,
            "results": [],
            "error": "worker batch size mismatch",
        }
        return [dict(failure) for _ in cases]
    return [
        row
        if isinstance(row, dict)
        else {"status": "error", "function_found": False, "results": [], "error": "bad case"}
        for row in rows
    ]


def run_sandboxed(
    source: str,
    function_name: str,
    tests: list[dict[str, Any]],
    *,
    timeout_s: float = 1.0,
    memory_mb: int = 256,
    cpu_seconds: int = 2,
) -> dict[str, Any]:
    """Execute ``source`` in a fresh interpreter and return the worker payload.

    On wall-clock timeout the process group is killed and the status is
    ``timeout``. The worker itself rejects imports, attribute access, and
    other syntax that could escape the builtins allow-list.
    """
    if timeout_s <= 0:
        raise ValueError("timeout_s must be positive")
    payload = {
        "source": source,
        "function_name": function_name,
        "tests": tests,
        "memory_mb": memory_mb,
        "cpu_seconds": cpu_seconds,
    }
    proc = subprocess.Popen(
        [sys.executable, "-I", "-S", str(_WORKER)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=_clean_env(),
        start_new_session=True,
        cwd=os.environ.get("TMPDIR", "/tmp"),
    )
    data = json.dumps(payload).encode()
    try:
        stdout, stderr = proc.communicate(data, timeout=timeout_s)
    except subprocess.TimeoutExpired:
        _kill(proc)
        return {
            "status": "timeout",
            "function_found": True,
            "results": [],
            "error": "timeout",
        }
    text = stdout.decode("utf-8", errors="replace").strip()
    err = stderr.decode("utf-8", errors="replace")[:400]
    if not text:
        return {
            "status": "error",
            "function_found": False,
            "results": [],
            "error": err or f"worker exited {proc.returncode}",
        }
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return {
            "status": "error",
            "function_found": False,
            "results": [],
            "error": f"bad worker output: {text[:200]}",
        }
    if not isinstance(parsed, dict):
        return {
            "status": "error",
            "function_found": False,
            "results": [],
            "error": "worker output was not an object",
        }
    return parsed


class CodeUnitTestVerifier:
    """Grade a generated function by the fraction of unit tests it passes.

    Format reward is 1 when the requested function is extracted and accepted by
    the sandbox (or the run times out after acceptance). Correctness reward is
    the pass fraction. ``passed`` is true only when every test passes.
    """

    def __init__(
        self,
        *,
        timeout_s: float = 1.0,
        format_weight: float = 0.2,
        correctness_weight: float = 0.8,
    ) -> None:
        if timeout_s <= 0:
            raise ValueError("timeout_s must be positive")
        self.timeout_s = float(timeout_s)
        self.format_weight = float(format_weight)
        self.correctness_weight = float(correctness_weight)

    def verify(
        self,
        response: str,
        *,
        function_name: str,
        tests: list[dict[str, Any]],
        timeout_s: float | None = None,
    ) -> VerificationResult:
        if not function_name:
            raise ValueError("function_name is required")
        if not tests:
            raise ValueError("at least one unit test is required")
        for test in tests:
            if "expected" not in test:
                raise ValueError("each test needs an expected value")
        limit = self.timeout_s if timeout_s is None else float(timeout_s)
        source = extract_code(response)
        if source is None:
            return VerificationResult(
                reward=0.0,
                format_reward=0.0,
                correctness_reward=0.0,
                passed=False,
                details={
                    "status": "no_code",
                    "function_name": function_name,
                    "passed_tests": 0,
                    "total_tests": len(tests),
                    "pass_fraction": 0.0,
                    "binary_pass": 0.0,
                    "error": "no function found",
                    "results": [],
                },
            )
        worker = run_sandboxed(source, function_name, list(tests), timeout_s=limit)
        status = str(worker.get("status", "error"))
        results = list(worker.get("results", []))
        if status == "rejected" or not worker.get("function_found", False):
            return self._finish(
                format_reward=0.0,
                passed_tests=0,
                total=len(tests),
                status=status,
                error=worker.get("error"),
                results=results,
                function_name=function_name,
                source=source,
            )
        if status != "ok":
            return self._finish(
                format_reward=1.0,
                passed_tests=0,
                total=len(tests),
                status=status,
                error=worker.get("error"),
                results=results,
                function_name=function_name,
                source=source,
            )
        passed_tests = sum(1 for item in results if item.get("passed"))
        return self._finish(
            format_reward=1.0,
            passed_tests=passed_tests,
            total=len(tests),
            status="ok",
            error=None,
            results=results,
            function_name=function_name,
            source=source,
        )

    def verify_many(self, jobs: list[dict[str, Any]]) -> list[VerificationResult]:
        """Score many responses in one sandboxed process when the code parses.

        ``jobs`` items use ``response``, ``function_name``, and ``tests``.
        Responses with no function never reach the worker.
        """
        if not jobs:
            return []
        prepared: list[tuple[str | None, str, list[dict[str, Any]]]] = []
        for job in jobs:
            function_name = str(job["function_name"])
            tests = list(job["tests"])
            if not function_name or not tests:
                raise ValueError("each code job needs a function name and tests")
            prepared.append((extract_code(str(job["response"])), function_name, tests))

        runnable: list[dict[str, Any]] = []
        runnable_at: list[int] = []
        for index, (source, function_name, tests) in enumerate(prepared):
            if source is None:
                continue
            runnable.append({"source": source, "function_name": function_name, "tests": tests})
            runnable_at.append(index)

        worker_rows: list[dict[str, Any]] = []
        if runnable:
            timeout_s = max(self.timeout_s, min(8.0, 0.05 * len(runnable) + self.timeout_s))
            worker_rows = run_sandboxed_many(runnable, timeout_s=timeout_s)

        by_index: dict[int, dict[str, Any]] = {}
        for index, row in zip(runnable_at, worker_rows, strict=True):
            by_index[index] = row

        scored: list[VerificationResult] = []
        for index, (source, function_name, tests) in enumerate(prepared):
            if source is None:
                scored.append(
                    self._finish(
                        format_reward=0.0,
                        passed_tests=0,
                        total=len(tests),
                        status="no_code",
                        error="no function found",
                        results=[],
                        function_name=function_name,
                        source="",
                    )
                )
                continue
            worker = by_index[index]
            status = str(worker.get("status", "error"))
            results = list(worker.get("results", []))
            if status == "rejected" or not worker.get("function_found", False):
                scored.append(
                    self._finish(
                        format_reward=0.0,
                        passed_tests=0,
                        total=len(tests),
                        status=status,
                        error=worker.get("error"),
                        results=results,
                        function_name=function_name,
                        source=source,
                    )
                )
                continue
            if status != "ok":
                scored.append(
                    self._finish(
                        format_reward=1.0,
                        passed_tests=0,
                        total=len(tests),
                        status=status,
                        error=worker.get("error"),
                        results=results,
                        function_name=function_name,
                        source=source,
                    )
                )
                continue
            passed_tests = sum(1 for item in results if item.get("passed"))
            scored.append(
                self._finish(
                    format_reward=1.0,
                    passed_tests=passed_tests,
                    total=len(tests),
                    status="ok",
                    error=None,
                    results=results,
                    function_name=function_name,
                    source=source,
                )
            )
        return scored

    def _finish(
        self,
        *,
        format_reward: float,
        passed_tests: int,
        total: int,
        status: str,
        error: Any,
        results: list[dict[str, Any]],
        function_name: str,
        source: str,
    ) -> VerificationResult:
        fraction = 0.0 if total == 0 else passed_tests / total
        binary = (
            1.0
            if total > 0 and passed_tests == total and format_reward == 1.0 and status == "ok"
            else 0.0
        )
        correctness = fraction if status == "ok" else 0.0
        reward = combine_rewards(
            format_reward,
            correctness,
            format_weight=self.format_weight,
            correctness_weight=self.correctness_weight,
        )
        preview = source.strip()
        if len(preview) > 500:
            preview = preview[:497] + "..."
        return VerificationResult(
            reward=reward,
            format_reward=format_reward,
            correctness_reward=correctness,
            passed=binary == 1.0,
            details={
                "status": status,
                "function_name": function_name,
                "passed_tests": passed_tests,
                "total_tests": total,
                "pass_fraction": fraction if status == "ok" else 0.0,
                "binary_pass": binary,
                "error": error,
                "results": results,
                "source": preview,
            },
        )
