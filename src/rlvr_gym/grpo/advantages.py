"""Group-relative advantage normalization used by GRPO."""

from __future__ import annotations

import torch


def group_relative_advantages(rewards: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Normalize rewards inside each group.

    For a group ``r``:

        A_i = (r_i - mean(r)) / (std(r) + eps)

    ``std`` is the population standard deviation (divide by ``G``, not ``G - 1``)
    so a group of size 1 is defined. Groups whose standard deviation is at most
    ``max(eps, 1e-6)`` (exact ties and float noise) receive all-zero advantages.
    """
    if eps <= 0:
        raise ValueError("eps must be positive")
    if rewards.ndim < 1:
        raise ValueError("rewards must include a group dimension")
    if rewards.shape[-1] == 0:
        return torch.zeros_like(rewards, dtype=torch.float32)
    # Statistics are computed in float64. Identical float32 rewards such as 0.9
    # are not exact, and a float32 mean can leave a fake std around 1e-7 that
    # the denominator then amplifies into a large spurious advantage.
    values = rewards.to(dtype=torch.float64)
    mean = values.mean(dim=-1, keepdim=True)
    variance = (values - mean).pow(2).mean(dim=-1, keepdim=True)
    std = torch.sqrt(variance)
    zero_cut = max(float(eps), 1e-6)
    zero_variance = std <= zero_cut
    advantages = (values - mean) / (std + eps)
    advantages = torch.where(zero_variance, torch.zeros_like(advantages), advantages)
    return advantages.to(dtype=torch.float32)
