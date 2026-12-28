"""GRPO post-training gym with deterministic verifiable rewards."""

from rlvr_gym.grpo import (
    GRPOTrainer,
    TrainConfig,
    group_relative_advantages,
    grpo_loss,
)
from rlvr_gym.verifiers import (
    CodeUnitTestVerifier,
    JsonSchemaVerifier,
    MathVerifier,
)

__version__ = "0.1.0"

__all__ = [
    "CodeUnitTestVerifier",
    "GRPOTrainer",
    "JsonSchemaVerifier",
    "MathVerifier",
    "TrainConfig",
    "group_relative_advantages",
    "grpo_loss",
    "__version__",
]
