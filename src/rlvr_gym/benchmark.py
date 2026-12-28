"""Time the built-in verifier suites on reference and adversarial responses."""

from __future__ import annotations

import time
from typing import Any

from rlvr_gym.grpo.tasks import negative_cases, tasks_for
from rlvr_gym.scoring import make_verifier, score_task

DOMAINS = ("math", "json", "code")


def run_benchmark(domain: str = "all") -> dict[str, Any]:
    if domain == "all":
        names = list(DOMAINS)
    elif domain in DOMAINS:
        names = [domain]
    else:
        raise ValueError(f"unknown domain: {domain}")
    started = time.perf_counter()
    domains = [_benchmark_domain(name) for name in names]
    return {
        "domain": domain,
        "domains": domains,
        "time_s": time.perf_counter() - started,
    }


def _benchmark_domain(domain: str) -> dict[str, Any]:
    verifier = make_verifier(domain)
    started = time.perf_counter()
    gold_passed = 0
    gold_total = 0
    for task in tasks_for(domain, "all"):
        result = score_task(task, task.reference, verifier)
        gold_total += 1
        gold_passed += int(result.passed)
    negative_passed = 0
    negative_total = 0
    negative_reward = 0.0
    for task, response in negative_cases(domain):
        result = score_task(task, response, verifier)
        negative_total += 1
        negative_passed += int(result.passed)
        negative_reward += result.reward
    elapsed = time.perf_counter() - started
    return {
        "domain": domain,
        "gold_passed": gold_passed,
        "gold_total": gold_total,
        "gold_pass_rate": gold_passed / gold_total if gold_total else 0.0,
        "negative_passed": negative_passed,
        "negative_total": negative_total,
        "negative_pass_rate": negative_passed / negative_total if negative_total else 0.0,
        "negative_reward_mean": negative_reward / negative_total if negative_total else 0.0,
        "time_s": elapsed,
    }


def format_benchmark(report: dict[str, Any]) -> str:
    lines = []
    for row in report["domains"]:
        lines.append(
            f"domain={row['domain']} "
            f"gold_passed={row['gold_passed']}/{row['gold_total']} "
            f"gold_pass_rate={row['gold_pass_rate']:.4f} "
            f"negative_passed={row['negative_passed']}/{row['negative_total']} "
            f"negative_pass_rate={row['negative_pass_rate']:.4f} "
            f"negative_reward_mean={row['negative_reward_mean']:.4f} "
            f"time_s={row['time_s']:.4f}"
        )
    lines.append(f"total_time_s={report['time_s']:.4f}")
    return "\n".join(lines)
