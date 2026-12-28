"""Exact tests for group-relative advantages and the GRPO objective."""

import math

import pytest
import torch

from rlvr_gym.grpo.advantages import group_relative_advantages
from rlvr_gym.grpo.loss import grpo_loss


def test_group_advantage_matches_population_formula():
    rewards = torch.tensor([[1.0, 0.0, 1.0, 0.0], [3.0, 3.0, 3.0, 3.0]])
    eps = 1e-8
    advantages = group_relative_advantages(rewards, eps=eps)
    expected = 0.5 / (0.5 + eps)
    assert torch.allclose(advantages[0, 0], torch.tensor(expected))
    assert torch.allclose(advantages[0, 1], torch.tensor(-expected))
    assert torch.allclose(advantages[0, 2], advantages[0, 0])
    assert torch.all(advantages[1] == 0)


def test_zero_variance_and_singleton_groups_are_zero():
    tied = group_relative_advantages(torch.tensor([2.0, 2.0, 2.0]), eps=1e-8)
    # 0.9 is not a float32 dyadic. A naive mean leaves a fake std that must not
    # be amplified into a nonzero advantage.
    nines = group_relative_advantages(torch.tensor([[0.9] * 8]), eps=1e-8)
    single = group_relative_advantages(torch.tensor([[5.0]]), eps=1e-8)
    tiny = group_relative_advantages(torch.tensor([[1.0, 1.0 + 1e-12]]), eps=1e-8)
    assert torch.all(tied == 0)
    assert torch.all(nines == 0)
    assert torch.all(single == 0)
    assert torch.all(tiny == 0)
    assert torch.all(torch.isfinite(tied))


def test_advantage_mean_is_zero_when_variance_is_positive():
    rewards = torch.tensor([[0.1, 0.4, 0.0, 0.9]])
    advantages = group_relative_advantages(rewards)
    assert advantages.mean().abs() < 1e-6


def test_advantage_eps_must_be_positive():
    with pytest.raises(ValueError):
        group_relative_advantages(torch.tensor([1.0, 2.0]), eps=0.0)


def test_on_policy_loss_equals_negative_advantage_without_kl():
    new = torch.tensor([[0.0, 0.0]], requires_grad=True)
    old = torch.zeros_like(new)
    ref = torch.zeros_like(new)
    advantages = torch.tensor([2.0])
    mask = torch.ones_like(new)
    loss, metrics = grpo_loss(new, old, ref, advantages, mask, clip_eps=0.2, kl_coef=0.5)
    assert torch.allclose(loss, torch.tensor(-2.0))
    assert metrics["kl"] == pytest.approx(0.0, abs=1e-6)
    assert metrics["ratio_mean"] == pytest.approx(1.0)
    assert metrics["clip_fraction"] == pytest.approx(0.0)
    loss.backward()
    assert torch.allclose(new.grad, torch.full_like(new, -1.0))


def test_positive_advantage_clips_high_ratio():
    new = torch.tensor([[math.log(2.0)]])
    old = torch.tensor([[0.0]])
    ref = new.detach().clone()
    loss, metrics = grpo_loss(
        new,
        old,
        ref,
        torch.tensor([1.0]),
        torch.ones(1, 1),
        clip_eps=0.2,
        kl_coef=0.0,
    )
    assert loss.item() == pytest.approx(-1.2)
    assert metrics["clip_fraction"] == pytest.approx(1.0)


def test_negative_advantage_clips_low_ratio():
    new = torch.tensor([[math.log(0.5)]])
    old = torch.tensor([[0.0]])
    ref = new.detach().clone()
    loss, metrics = grpo_loss(
        new,
        old,
        ref,
        torch.tensor([-1.0]),
        torch.ones(1, 1),
        clip_eps=0.2,
        kl_coef=0.0,
    )
    # unclipped = -0.5, clipped = -0.8, min selects the clip
    assert loss.item() == pytest.approx(0.8)
    assert metrics["clip_fraction"] == pytest.approx(1.0)


def test_k3_kl_matches_closed_form_and_is_nonnegative():
    new = torch.tensor([[-0.5]])
    ref = torch.tensor([[-1.0]])
    old = new.clone()
    expected = math.exp(-0.5) - (-0.5) - 1.0
    loss, metrics = grpo_loss(
        new,
        old,
        ref,
        torch.zeros(1),
        torch.ones(1, 1),
        kl_coef=1.0,
    )
    assert metrics["kl"] == pytest.approx(expected)
    assert loss.item() == pytest.approx(expected)
    assert expected > 0

    random_new = torch.randn(4, 5)
    random_ref = torch.randn(4, 5)
    _, random_metrics = grpo_loss(
        random_new,
        random_new.detach(),
        random_ref,
        torch.zeros(4),
        torch.ones(4, 5),
        kl_coef=1.0,
    )
    assert random_metrics["kl"] >= -1e-6


def test_completion_mask_drops_tokens():
    new = torch.tensor([[0.0, 10.0]])
    old = torch.tensor([[0.0, 0.0]])
    ref = torch.tensor([[0.0, 0.0]])
    loss, metrics = grpo_loss(
        new,
        old,
        ref,
        torch.tensor([1.0]),
        torch.tensor([[1.0, 0.0]]),
        clip_eps=0.2,
        kl_coef=1.0,
    )
    assert loss.item() == pytest.approx(-1.0)
    assert metrics["clip_fraction"] == pytest.approx(0.0)


def test_loss_rejects_bad_shapes():
    with pytest.raises(ValueError):
        grpo_loss(
            torch.zeros(2, 2),
            torch.zeros(2, 2),
            torch.zeros(2, 2),
            torch.zeros(3),
            torch.ones(2, 2),
        )
