"""CLI smoke tests for verify, train, and benchmark."""

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _run(*args: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    src = str(ROOT / "src")
    env["PYTHONPATH"] = src if not env.get("PYTHONPATH") else src + os.pathsep + env["PYTHONPATH"]
    return subprocess.run(
        [sys.executable, "-m", "rlvr_gym", *args],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_verify_math_task_and_json_output():
    result = _run(
        "verify",
        "--domain",
        "math",
        "--task-id",
        "add-2-3",
        "--response",
        r"work \boxed{5}",
        "--json",
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["passed"] is True
    assert payload["reward"] == 1.0
    assert payload["domain"] == "math"
    assert payload["task_id"] == "add-2-3"


def test_verify_math_wrong_answer_prints_breakdown():
    result = _run("verify", "--domain", "math", "--gold", "5", "--response", "FINAL: 4")
    assert result.returncode == 0, result.stderr
    text = result.stdout
    assert "passed=false" in text
    assert "format_reward=1.000000" in text
    assert "correctness_reward=0.000000" in text
    assert "reward=0.200000" in text


def test_verify_json_and_code():
    schema = json.dumps({"type": "integer", "minimum": 0, "maximum": 9, "enum": [4]})
    parsed = _run("verify", "--domain", "json", "--schema", schema, "--response", "4")
    assert parsed.returncode == 0, parsed.stderr
    assert "passed=true" in parsed.stdout

    code = _run(
        "verify",
        "--domain",
        "code",
        "--function-name",
        "add",
        "--tests",
        json.dumps([{"args": [1, 2], "expected": 3}]),
        "--response",
        "def add(a, b):\n    return a + b\n",
    )
    assert code.returncode == 0, code.stderr
    assert "passed=true" in code.stdout
    assert "tests=1/1" in code.stdout


def test_verify_missing_gold_is_an_error():
    result = _run("verify", "--domain", "math", "--response", "1")
    assert result.returncode == 1
    assert "gold" in result.stderr


def test_train_writes_a_report(tmp_path):
    report_path = tmp_path / "report.json"
    result = _run(
        "train",
        "--domain",
        "math",
        "--steps",
        "2",
        "--group-size",
        "4",
        "--batch-size",
        "2",
        "--d-model",
        "32",
        "--n-layers",
        "1",
        "--seed",
        "0",
        "--report",
        str(report_path),
    )
    assert result.returncode == 0, result.stderr
    assert "reward_mean=" in result.stdout
    assert "pass_rate=" in result.stdout
    assert "adv_std=" in result.stdout
    assert "kl=" in result.stdout
    assert "greedy_pass_rate_before=" in result.stdout
    assert "summary " in result.stdout
    payload = json.loads(report_path.read_text())
    assert payload["domain"] == "math"
    assert len(payload["steps"]) == 2
    assert "advantage_std" in payload["steps"][0]
    assert "kl" in payload["steps"][0]


def test_benchmark_prints_real_pass_rates():
    result = _run("benchmark", "--domain", "math")
    assert result.returncode == 0, result.stderr
    assert "gold_pass_rate=1.0000" in result.stdout
    assert "negative_pass_rate=0.0000" in result.stdout
    assert "time_s=" in result.stdout


def test_help_lists_commands():
    result = _run("--help")
    assert result.returncode == 0
    assert "verify" in result.stdout
    assert "train" in result.stdout
    assert "benchmark" in result.stdout
