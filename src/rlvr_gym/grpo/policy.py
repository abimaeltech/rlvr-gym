"""Compact causal transformer used as the GRPO policy."""

from __future__ import annotations

import torch
from torch import nn


def _ban_logits(logits: torch.Tensor, banned_ids: list[int] | None) -> torch.Tensor:
    if not banned_ids:
        return logits
    ban = torch.zeros(logits.shape[-1], dtype=torch.bool, device=logits.device)
    ban[banned_ids] = True
    return logits.masked_fill(ban, float("-inf"))


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        batch, length, channels = x.shape
        qkv = self.qkv(x).view(batch, length, 3, self.n_heads, self.head_dim)
        query, key, value = qkv.unbind(dim=2)
        query = query.transpose(1, 2)
        key = key.transpose(1, 2)
        value = value.transpose(1, 2)
        scale = self.head_dim**-0.5
        scores = (query @ key.transpose(-2, -1)) * scale
        causal = torch.tril(torch.ones(length, length, dtype=torch.bool, device=x.device))
        scores = scores.masked_fill(~causal.view(1, 1, length, length), float("-inf"))
        key_ok = attn_mask[:, None, None, :].to(dtype=torch.bool)
        scores = scores.masked_fill(~key_ok, float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        weights = torch.nan_to_num(weights, nan=0.0)
        context = weights @ value
        context = context.transpose(1, 2).contiguous().view(batch, length, channels)
        return self.out(context)


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x), attn_mask)
        x = x + self.mlp(self.ln2(x))
        return x


class AutoregressivePolicy(nn.Module):
    """Decoder-only policy with tied token embeddings.

    Completion log-probabilities are token-level. Generation can sample or take
    the greedy token. ``banned_ids`` removes tokens from the sampling support
    and from the log-probabilities, so the optimized policy matches the policy
    that drew the rollout.
    """

    def __init__(
        self,
        vocab_size: int,
        *,
        d_model: int = 64,
        n_layers: int = 2,
        n_heads: int = 4,
        d_ff: int | None = None,
        max_seq: int = 128,
    ) -> None:
        super().__init__()
        if vocab_size < 2:
            raise ValueError("vocab_size must be at least 2")
        if n_layers < 1:
            raise ValueError("n_layers must be positive")
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.max_seq = max_seq
        hidden = d_model * 4 if d_ff is None else d_ff
        self.embed = nn.Embedding(vocab_size, d_model)
        self.pos = nn.Embedding(max_seq, d_model)
        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, hidden) for _ in range(n_layers)]
        )
        self.ln = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, input_ids: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        _batch, length = input_ids.shape
        if length > self.max_seq:
            raise ValueError(f"sequence length {length} exceeds max_seq {self.max_seq}")
        positions = attn_mask.to(dtype=torch.long).cumsum(dim=1) - 1
        positions = positions.clamp(min=0, max=self.max_seq - 1)
        hidden = self.embed(input_ids) + self.pos(positions)
        hidden = hidden * attn_mask.unsqueeze(-1).to(dtype=hidden.dtype)
        for block in self.blocks:
            hidden = block(hidden, attn_mask)
        return self.lm_head(self.ln(hidden))

    def completion_logprobs(
        self,
        input_ids: torch.Tensor,
        attn_mask: torch.Tensor,
        prompt_width: int,
        *,
        temperature: float = 1.0,
        banned_ids: list[int] | None = None,
    ) -> torch.Tensor:
        """Log-probabilities of the completion tokens. Shape ``[batch, completion]``."""
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        if prompt_width < 1 or prompt_width >= input_ids.shape[1]:
            raise ValueError("prompt_width must leave at least one completion token")
        logits = self.forward(input_ids[:, :-1], attn_mask[:, :-1])
        logits = _ban_logits(logits / temperature, banned_ids)
        log_probs = torch.log_softmax(logits, dim=-1)
        targets = input_ids[:, 1:]
        token_logp = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        start = prompt_width - 1
        return token_logp[:, start:]

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        prompt_mask: torch.Tensor,
        max_new: int,
        *,
        temperature: float = 1.0,
        banned_ids: list[int] | None = None,
        generator: torch.Generator | None = None,
        greedy: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Append ``max_new`` tokens. Returns ``(input_ids, attn_mask)``."""
        if max_new < 1:
            raise ValueError("max_new must be positive")
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        training = self.training
        self.eval()
        try:
            ids = prompt_ids
            mask = prompt_mask
            for _ in range(max_new):
                logits = self.forward(ids, mask)[:, -1, :]
                logits = _ban_logits(logits / temperature, banned_ids)
                if greedy:
                    next_id = torch.argmax(logits, dim=-1, keepdim=True)
                else:
                    probs = torch.softmax(logits, dim=-1)
                    next_id = torch.multinomial(probs, num_samples=1, generator=generator)
                ones = torch.ones(mask.shape[0], 1, dtype=mask.dtype, device=mask.device)
                ids = torch.cat([ids, next_id], dim=1)
                mask = torch.cat([mask, ones], dim=1)
            return ids, mask
        finally:
            self.train(training)


def pad_prompts(encoded: list[list[int]], pad_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Left-pad prompts so the next-token position is the rightmost column."""
    if not encoded:
        raise ValueError("encoded prompts are empty")
    width = max(len(seq) for seq in encoded)
    if width < 1:
        raise ValueError("prompts must contain at least one token")
    ids = torch.full((len(encoded), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(encoded), width), dtype=torch.float32)
    for row, seq in enumerate(encoded):
        ids[row, width - len(seq) :] = torch.tensor(seq, dtype=torch.long)
        mask[row, width - len(seq) :] = 1.0
    return ids, mask
