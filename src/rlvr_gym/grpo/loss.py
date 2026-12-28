"""Clipped GRPO surrogate with the unbiased k3 KL penalty."""

from __future__ import annotations

import torch

_KL_CLAMP = 30.0


def _masked_mean(values: torch.Tensor, mask: torch.Tensor, dim: int = -1) -> torch.Tensor:
    denom = mask.sum(dim=dim).clamp(min=1.0)
    return (values * mask).sum(dim=dim) / denom


def grpo_loss(
    new_logprobs: torch.Tensor,
    old_logprobs: torch.Tensor,
    ref_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    completion_mask: torch.Tensor,
    *,
    clip_eps: float = 0.2,
    kl_coef: float = 0.04,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Token-level GRPO objective.

    The importance ratio is ``exp(log π_θ - log π_old)``. The clipped surrogate
    matches PPO: ``min(ratio * A, clip(ratio, 1-ε, 1+ε) * A)``. The KL term is
    Schulman's k3 estimator of ``KL(π_θ || π_ref)``, which is non-negative:

        exp(log π_ref - log π_θ) - (log π_ref - log π_θ) - 1

    Sequence-level advantages are broadcast across completion tokens. Each
    completion contributes equally: tokens are averaged inside the completion,
    then completions are averaged in the batch.
    """
    if clip_eps < 0:
        raise ValueError("clip_eps must be non-negative")
    if kl_coef < 0:
        raise ValueError("kl_coef must be non-negative")
    if new_logprobs.shape != old_logprobs.shape or new_logprobs.shape != ref_logprobs.shape:
        raise ValueError("log-probability tensors must share a shape")
    if completion_mask.shape != new_logprobs.shape:
        raise ValueError("completion_mask shape must match log-probabilities")
    if advantages.ndim != 1 or advantages.shape[0] != new_logprobs.shape[0]:
        raise ValueError("advantages must be a vector with one value per completion")

    mask = completion_mask.to(dtype=new_logprobs.dtype)
    ratio = torch.exp(new_logprobs - old_logprobs)
    adv = advantages.to(dtype=new_logprobs.dtype).unsqueeze(-1)
    unclipped = ratio * adv
    clipped_ratio = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
    clipped = clipped_ratio * adv
    surrogate = torch.minimum(unclipped, clipped)

    # k3 >= 0. Clamp the log-ratio only to keep exp finite; typical values are tiny.
    ref_delta = (ref_logprobs - new_logprobs).clamp(-_KL_CLAMP, _KL_CLAMP)
    kl = torch.exp(ref_delta) - ref_delta - 1.0

    policy_per_seq = -_masked_mean(surrogate, mask, dim=-1)
    kl_per_seq = _masked_mean(kl, mask, dim=-1)
    policy_loss = policy_per_seq.mean()
    kl_mean = kl_per_seq.mean()
    loss = policy_loss + kl_coef * kl_mean

    with torch.no_grad():
        picked_clip = (clipped < unclipped).to(dtype=mask.dtype)
        clip_fraction = _masked_mean(picked_clip, mask, dim=-1).mean()
        ratio_mean = _masked_mean(ratio, mask, dim=-1).mean()
        metrics = {
            "loss": float(loss.detach()),
            "policy_loss": float(policy_loss.detach()),
            "kl": float(kl_mean.detach()),
            "clip_fraction": float(clip_fraction.detach()),
            "ratio_mean": float(ratio_mean.detach()),
        }
    return loss, metrics
