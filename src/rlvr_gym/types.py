"""Shared result types for verifiable rewards."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class VerificationResult:
    """Graded outcome of a deterministic verifier.

    ``reward`` is the scalar used by GRPO:
    ``format_weight * format_reward + correctness_weight * correctness_reward``.
    ``passed`` is true only when the response is fully correct.
    """

    reward: float
    format_reward: float
    correctness_reward: float
    passed: bool
    details: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "reward": self.reward,
            "format_reward": self.format_reward,
            "correctness_reward": self.correctness_reward,
            "passed": self.passed,
            "details": self.details,
        }


def combine_rewards(
    format_reward: float,
    correctness_reward: float,
    *,
    format_weight: float = 0.2,
    correctness_weight: float = 0.8,
) -> float:
    """Weighted sum of format and correctness rewards."""
    if format_weight < 0 or correctness_weight < 0:
        raise ValueError("reward weights must be non-negative")
    return float(format_weight * format_reward + correctness_weight * correctness_reward)
