"""Route a task and a completion to the right verifier."""

from __future__ import annotations

from rlvr_gym.grpo.tasks import CodeTask, JsonTask, MathTask, Task
from rlvr_gym.types import VerificationResult
from rlvr_gym.verifiers import CodeUnitTestVerifier, JsonSchemaVerifier, MathVerifier


def score_many(
    tasks: list[Task],
    responses: list[str],
    verifier: Verifier | None = None,
) -> list[VerificationResult]:
    """Score a batch. Code completions share one sandboxed interpreter."""
    if len(tasks) != len(responses):
        raise ValueError("tasks and responses must have the same length")
    if not tasks:
        return []
    if isinstance(tasks[0], CodeTask):
        checker = verifier if isinstance(verifier, CodeUnitTestVerifier) else CodeUnitTestVerifier()
        jobs = []
        for task, response in zip(tasks, responses, strict=True):
            if not isinstance(task, CodeTask):
                raise TypeError("code batches cannot mix task types")
            jobs.append(
                {
                    "response": response,
                    "function_name": task.function_name,
                    "tests": task.tests,
                    "timeout_s": task.timeout_s,
                }
            )
        return checker.verify_many(jobs)
    return [
        score_task(task, response, verifier)
        for task, response in zip(tasks, responses, strict=True)
    ]


Verifier = MathVerifier | JsonSchemaVerifier | CodeUnitTestVerifier


def make_verifier(domain: str) -> Verifier:
    if domain == "math":
        return MathVerifier()
    if domain == "json":
        return JsonSchemaVerifier()
    if domain == "code":
        return CodeUnitTestVerifier()
    raise ValueError(f"unknown domain: {domain}")


def score_task(task: Task, response: str, verifier: Verifier | None = None) -> VerificationResult:
    """Score ``response`` for ``task`` with a real verifier."""
    if isinstance(task, MathTask):
        checker = verifier if isinstance(verifier, MathVerifier) else MathVerifier()
        return checker.verify(response, gold=task.gold, atol=task.atol, rtol=task.rtol)
    if isinstance(task, JsonTask):
        checker = verifier if isinstance(verifier, JsonSchemaVerifier) else JsonSchemaVerifier()
        return checker.verify(response, schema=task.schema)
    if isinstance(task, CodeTask):
        checker = verifier if isinstance(verifier, CodeUnitTestVerifier) else CodeUnitTestVerifier()
        return checker.verify(
            response,
            function_name=task.function_name,
            tests=task.tests,
            timeout_s=task.timeout_s,
        )
    raise TypeError(f"unsupported task type: {type(task).__name__}")
