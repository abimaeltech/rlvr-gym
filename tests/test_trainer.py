"""CPU GRPO training loop tests."""

import math

import torch

from rlvr_gym.grpo.trainer import GRPOTrainer, TrainConfig
from rlvr_gym.types import VerificationResult


def _small(domain: str = "math", **overrides) -> GRPOTrainer:
    config = TrainConfig(
        steps=overrides.pop("steps", 3),
        group_size=overrides.pop("group_size", 4),
        batch_size=overrides.pop("batch_size", 4),
        lr=overrides.pop("lr", 5e-3),
        seed=overrides.pop("seed", 0),
        d_model=overrides.pop("d_model", 32),
        n_layers=overrides.pop("n_layers", 1),
        n_heads=overrides.pop("n_heads", 4),
        max_new_tokens=overrides.pop("max_new_tokens", 1),
        **overrides,
    )
    return GRPOTrainer(domain, config)


def test_step_metrics_are_finite_and_on_policy_ratio_is_one():
    trainer = _small()
    row = trainer.step(0)
    for key in (
        "loss",
        "policy_loss",
        "kl",
        "reward_mean",
        "reward_std",
        "pass_rate",
        "advantage_mean",
        "advantage_std",
        "clip_fraction",
        "ratio_mean",
        "format_reward_mean",
        "correctness_reward_mean",
    ):
        assert math.isfinite(row[key]), key
    assert abs(row["ratio_mean"] - 1.0) < 1e-4
    assert abs(row["advantage_mean"]) < 1e-5
    assert 0.0 <= row["pass_rate"] <= 1.0
    assert row["kl"] >= -1e-6


def test_reference_policy_stays_frozen_and_actor_moves():
    trainer = _small(steps=1, seed=1)
    before_ref = {name: value.clone() for name, value in trainer.ref.state_dict().items()}
    before_policy = {name: value.clone() for name, value in trainer.policy.state_dict().items()}
    moved = False
    for _ in range(4):
        trainer.step(0)
        if any(
            not torch.equal(before_policy[name], trainer.policy.state_dict()[name])
            for name in before_policy
        ):
            moved = True
            break
    assert moved
    for name, value in before_ref.items():
        assert torch.equal(value, trainer.ref.state_dict()[name])


def test_same_seed_replays_the_first_step():
    left = _small(seed=7)
    right = _small(seed=7)
    assert left.step(0)["reward_mean"] == right.step(0)["reward_mean"]
    assert left.step(0)["pass_rate"] == right.step(0)["pass_rate"]


def test_zero_variance_rewards_do_not_produce_nan(monkeypatch):
    def fake(tasks, responses, verifier=None):
        return [VerificationResult(0.25, 0.5, 0.1875, False, {}) for _ in tasks]

    monkeypatch.setattr("rlvr_gym.grpo.trainer.score_many", fake)
    trainer = _small(group_size=4, batch_size=2, seed=3)
    row = trainer.step(0)
    assert row["advantage_std"] == 0.0
    assert row["advantage_mean"] == 0.0
    assert math.isfinite(row["loss"])
    assert math.isfinite(row["kl"])


def test_group_size_below_two_is_rejected():
    try:
        _small(group_size=1)
    except ValueError as exc:
        assert "group_size" in str(exc)
        return
    raise AssertionError("group_size 1 should fail")


def test_math_training_improves_greedy_reward():
    trainer = GRPOTrainer(
        "math",
        TrainConfig(
            steps=80,
            group_size=8,
            batch_size=4,
            lr=3e-3,
            seed=0,
            kl_coef=0.001,
            d_model=64,
            n_layers=2,
            n_heads=4,
            max_new_tokens=1,
        ),
    )
    report = trainer.train()
    before = report["summary"]["greedy_pass_rate_before"]
    after = report["summary"]["greedy_pass_rate_after"]
    assert after > before
    assert after >= 0.75
    assert report["summary"]["greedy_reward_after"] > report["summary"]["greedy_reward_before"]
    assert all(math.isfinite(row["kl"]) for row in report["steps"])
    assert all(abs(row["advantage_mean"]) < 1e-5 for row in report["steps"])


def test_json_and_code_training_runs_on_cpu():
    for domain in ("json", "code"):
        trainer = _small(domain, steps=2, group_size=4, batch_size=2, seed=0)
        report = trainer.train()
        assert report["domain"] == domain
        assert len(report["steps"]) == 2
        assert 0.0 <= report["summary"]["greedy_pass_rate_after"] <= 1.0
