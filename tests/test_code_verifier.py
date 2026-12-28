"""Behavioral tests for the sandboxed code verifier."""

import time

import pytest

from rlvr_gym.verifiers.code import CodeUnitTestVerifier, extract_code


def _verify(response: str, tests: list[dict], name: str = "apply", timeout: float = 1.0):
    return CodeUnitTestVerifier(timeout_s=timeout).verify(
        response,
        function_name=name,
        tests=tests,
    )


def test_passing_function_scores_full_reward():
    source = "def add(a, b):\n    return a + b\n"
    result = _verify(
        source,
        [{"args": [1, 2], "expected": 3}, {"args": [-1, 1], "expected": 0}],
        name="add",
    )
    assert result.passed is True
    assert result.format_reward == 1.0
    assert result.correctness_reward == 1.0
    assert result.reward == pytest.approx(1.0)
    assert result.details["binary_pass"] == 1.0
    assert result.details["status"] == "ok"


def test_partial_pass_fraction():
    source = "def add(a, b):\n    return 3\n"
    result = _verify(
        source,
        [{"args": [1, 2], "expected": 3}, {"args": [2, 2], "expected": 4}],
        name="add",
    )
    assert result.passed is False
    assert result.details["pass_fraction"] == pytest.approx(0.5)
    assert result.correctness_reward == pytest.approx(0.5)
    assert result.reward == pytest.approx(0.6)
    assert result.details["binary_pass"] == 0.0


def test_fenced_python_is_extracted():
    response = "```python\ndef apply(x):\n    return x + 1\n```\nthanks"
    result = _verify(response, [{"args": [2], "expected": 3}])
    assert result.passed is True
    assert extract_code(response) is not None


def test_syntax_error_and_missing_function():
    broken = _verify("def apply(x):\n    return (\n", [{"args": [1], "expected": 1}])
    missing = _verify("def other(x):\n    return x\n", [{"args": [1], "expected": 1}])
    prose = _verify("no code here", [{"args": [1], "expected": 1}])
    assert broken.details["status"] == "no_code"
    assert broken.reward == 0.0
    assert missing.details["status"] == "rejected"
    assert missing.format_reward == 0.0
    assert prose.format_reward == 0.0


def test_import_and_open_and_attribute_escape_are_rejected(tmp_path):
    secret = tmp_path / "secret.txt"
    opened = f"def apply(x):\n    return open({str(secret)!r}, 'w')\n"
    cases = {
        "import": "def apply(x):\n    import os\n    return x\n",
        "open": opened,
        "attr": "def apply(x):\n    return ().__class__.__bases__\n",
        "globals": "def apply(x):\n    g = globals\n    return g\n",
    }
    for name, source in cases.items():
        result = _verify(source, [{"args": [1], "expected": 1}])
        assert result.passed is False, name
        assert result.format_reward == 0.0, name
        assert result.details["status"] == "rejected", name
    assert not secret.exists()


def test_exception_in_function_fails_that_test_only():
    source = "def apply(x):\n    return 1 / x\n"
    result = _verify(
        source,
        [{"args": [1], "expected": 1}, {"args": [0], "expected": 0}],
    )
    assert result.details["status"] == "ok"
    assert result.details["passed_tests"] == 1
    assert result.details["results"][1]["passed"] is False
    assert "ZeroDivision" in result.details["results"][1]["error"]


def test_kwargs_and_list_return():
    source = "def apply(x, y=1):\n    return [x, x + y]\n"
    result = _verify(
        source,
        [{"args": [2], "kwargs": {"y": 3}, "expected": [2, 5]}],
    )
    assert result.passed is True


def test_timeout_kills_infinite_loop():
    source = "def apply(x):\n    while True:\n        pass\n"
    started = time.perf_counter()
    result = _verify(source, [{"args": [1], "expected": 1}], timeout=0.8)
    elapsed = time.perf_counter() - started
    assert elapsed < 5.0
    assert result.passed is False
    assert result.details["status"] == "timeout"
    assert result.format_reward == 1.0
    assert result.correctness_reward == 0.0


def test_huge_exponent_and_dunder_rejected():
    huge = _verify("def apply(x):\n    return x ** 99\n", [{"args": [2], "expected": 0}])
    private = _verify(
        "def _apply(x):\n    return x\n", [{"args": [1], "expected": 1}], name="_apply"
    )
    assert huge.details["status"] == "rejected"
    assert private.reward == 0.0


def test_batch_matches_single_verify():
    verifier = CodeUnitTestVerifier()
    jobs = [
        {
            "response": "def apply(x):\n    return x + 1\n",
            "function_name": "apply",
            "tests": [{"args": [2], "expected": 3}],
        },
        {
            "response": "def apply(x):\n    return x\n",
            "function_name": "apply",
            "tests": [{"args": [2], "expected": 3}],
        },
        {
            "response": "nope",
            "function_name": "apply",
            "tests": [{"args": [1], "expected": 1}],
        },
    ]
    batched = verifier.verify_many(jobs)
    singles = [
        verifier.verify(job["response"], function_name=job["function_name"], tests=job["tests"])
        for job in jobs
    ]
    assert [item.passed for item in batched] == [True, False, False]
    assert [item.reward for item in batched] == pytest.approx([item.reward for item in singles])
    assert batched[1].details["pass_fraction"] == 0.0
    assert batched[2].details["status"] == "no_code"


def test_empty_tests_rejected():
    with pytest.raises(ValueError):
        CodeUnitTestVerifier().verify(
            "def apply(x):\n    return x\n", function_name="apply", tests=[]
        )
