"""On-policy GRPO trainer for the built-in CPU environments."""

from __future__ import annotations

import copy
import random
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any

import torch

from rlvr_gym.grpo.advantages import group_relative_advantages
from rlvr_gym.grpo.loss import grpo_loss
from rlvr_gym.grpo.policy import AutoregressivePolicy, pad_prompts
from rlvr_gym.grpo.tasks import Task, build_tokenizer, tasks_for
from rlvr_gym.grpo.tokenizer import banned_token_ids
from rlvr_gym.scoring import make_verifier, score_many

LogFn = Callable[[str], None]


@dataclass
class TrainConfig:
    """Hyperparameters for a CPU GRPO run."""

    steps: int = 80
    group_size: int = 8
    batch_size: int = 4
    lr: float = 3e-3
    seed: int = 0
    kl_coef: float = 0.001
    clip_eps: float = 0.2
    adv_eps: float = 1e-8
    temperature: float = 1.0
    max_new_tokens: int = 1
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    update_epochs: int = 1
    d_model: int = 64
    n_layers: int = 2
    n_heads: int = 4
    d_ff: int | None = None
    max_seq: int = 128

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _population_std(values: torch.Tensor) -> float:
    if values.numel() == 0:
        return 0.0
    mean = values.mean()
    variance = (values - mean).pow(2).mean()
    return float(torch.sqrt(variance))


def _seed_generator(seed: int) -> torch.Generator:
    random.seed(seed)
    torch.manual_seed(seed)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    return generator


class GRPOTrainer:
    """Sample groups of completions, score them with a verifier, and update.

    The reference policy is a frozen copy of the initial weights. Advantages are
    group-relative. The optimized log-probabilities use the same temperature and
    action mask as the sampler, so the first on-policy epoch starts at ratio 1.
    """

    def __init__(
        self,
        domain: str,
        config: TrainConfig | None = None,
        tasks: list[Task] | None = None,
    ) -> None:
        if domain not in {"math", "json", "code"}:
            raise ValueError(f"unknown domain: {domain}")
        self.domain = domain
        self.config = config or TrainConfig()
        self._validate_config(self.config)
        self.tasks = list(tasks) if tasks is not None else tasks_for(domain, "train")
        if not self.tasks:
            raise ValueError("task list is empty")
        self.tokenizer = build_tokenizer(domain, self.tasks)
        self.banned_ids = banned_token_ids(self.tokenizer, domain)
        self.generator = _seed_generator(self.config.seed)
        self.py_rng = random.Random(self.config.seed)
        self.policy = AutoregressivePolicy(
            self.tokenizer.vocab_size,
            d_model=self.config.d_model,
            n_layers=self.config.n_layers,
            n_heads=self.config.n_heads,
            d_ff=self.config.d_ff,
            max_seq=self.config.max_seq,
        )
        self.ref = copy.deepcopy(self.policy)
        self.ref.eval()
        for parameter in self.ref.parameters():
            parameter.requires_grad_(False)
        self.optimizer = torch.optim.AdamW(
            self.policy.parameters(),
            lr=self.config.lr,
            weight_decay=self.config.weight_decay,
        )
        self.verifier = make_verifier(domain)

    @staticmethod
    def _validate_config(config: TrainConfig) -> None:
        if config.steps < 1:
            raise ValueError("steps must be >= 1")
        if config.group_size < 2:
            raise ValueError("group_size must be >= 2 so a group has a relative scale")
        if config.batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        if config.max_new_tokens < 1:
            raise ValueError("max_new_tokens must be >= 1")
        if config.update_epochs < 1:
            raise ValueError("update_epochs must be >= 1")
        if config.temperature <= 0:
            raise ValueError("temperature must be positive")
        if config.lr <= 0:
            raise ValueError("lr must be positive")
        if config.d_model % config.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")

    def step(self, step_index: int) -> dict[str, float]:
        config = self.config
        batch = [
            self.tasks[self.py_rng.randrange(len(self.tasks))] for _ in range(config.batch_size)
        ]
        encoded = [self.tokenizer.encode(task.prompt) for task in batch]
        prompt_ids, prompt_mask = pad_prompts(encoded, self.tokenizer.pad_id)
        prompt_ids = prompt_ids.repeat_interleave(config.group_size, dim=0)
        prompt_mask = prompt_mask.repeat_interleave(config.group_size, dim=0)
        prompt_width = int(prompt_ids.shape[1])
        if prompt_width + config.max_new_tokens > self.policy.max_seq:
            raise ValueError("prompt plus completion exceeds max_seq")

        with torch.no_grad():
            ids, attn = self.policy.generate(
                prompt_ids,
                prompt_mask,
                config.max_new_tokens,
                temperature=config.temperature,
                banned_ids=self.banned_ids,
                generator=self.generator,
                greedy=False,
            )

        row_tasks = [batch[row // config.group_size] for row in range(ids.shape[0])]
        completions = [
            self.tokenizer.decode(ids[row, prompt_width:].tolist()) for row in range(ids.shape[0])
        ]
        graded = score_many(row_tasks, completions, self.verifier)
        rewards = [result.reward for result in graded]
        formats = [result.format_reward for result in graded]
        corrects = [result.correctness_reward for result in graded]
        passed = [1.0 if result.passed else 0.0 for result in graded]

        reward_tensor = torch.tensor(rewards, dtype=torch.float32).view(
            config.batch_size, config.group_size
        )
        advantages = group_relative_advantages(reward_tensor, eps=config.adv_eps).reshape(-1)
        completion_mask = torch.ones(ids.shape[0], config.max_new_tokens, dtype=torch.float32)

        self.policy.train()
        with torch.no_grad():
            old_logprobs = self.policy.completion_logprobs(
                ids,
                attn,
                prompt_width,
                temperature=config.temperature,
                banned_ids=self.banned_ids,
            ).detach()
            ref_logprobs = self.ref.completion_logprobs(
                ids,
                attn,
                prompt_width,
                temperature=config.temperature,
                banned_ids=self.banned_ids,
            ).detach()

        metrics: dict[str, float] | None = None
        for _epoch in range(config.update_epochs):
            new_logprobs = self.policy.completion_logprobs(
                ids,
                attn,
                prompt_width,
                temperature=config.temperature,
                banned_ids=self.banned_ids,
            )
            loss, metrics = grpo_loss(
                new_logprobs,
                old_logprobs,
                ref_logprobs,
                advantages.detach(),
                completion_mask,
                clip_eps=config.clip_eps,
                kl_coef=config.kl_coef,
            )
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), config.grad_clip)
            self.optimizer.step()
        if metrics is None:
            raise RuntimeError("GRPO update did not run")

        reward_values = torch.tensor(rewards, dtype=torch.float32)
        return {
            "step": float(step_index),
            "loss": metrics["loss"],
            "policy_loss": metrics["policy_loss"],
            "kl": metrics["kl"],
            "clip_fraction": metrics["clip_fraction"],
            "ratio_mean": metrics["ratio_mean"],
            "reward_mean": float(reward_values.mean()),
            "reward_std": _population_std(reward_values),
            "pass_rate": float(sum(passed) / len(passed)),
            "format_reward_mean": float(sum(formats) / len(formats)),
            "correctness_reward_mean": float(sum(corrects) / len(corrects)),
            "advantage_mean": float(advantages.mean()),
            "advantage_std": _population_std(advantages),
        }

    @torch.no_grad()
    def evaluate_greedy(self) -> dict[str, float]:
        """Greedy pass rate of the current policy on the trainer's tasks."""
        encoded = [self.tokenizer.encode(task.prompt) for task in self.tasks]
        prompt_ids, prompt_mask = pad_prompts(encoded, self.tokenizer.pad_id)
        prompt_width = int(prompt_ids.shape[1])
        ids, _attn = self.policy.generate(
            prompt_ids,
            prompt_mask,
            self.config.max_new_tokens,
            temperature=1.0,
            banned_ids=self.banned_ids,
            greedy=True,
        )
        completions = [
            self.tokenizer.decode(ids[row, prompt_width:].tolist())
            for row in range(len(self.tasks))
        ]
        graded = score_many(list(self.tasks), completions, self.verifier)
        passed = sum(int(result.passed) for result in graded)
        reward_sum = sum(result.reward for result in graded)
        total = len(self.tasks)
        return {
            "pass_rate": passed / total,
            "passed": float(passed),
            "total": float(total),
            "reward_mean": reward_sum / total,
        }

    def train(self, log: LogFn | None = None) -> dict[str, Any]:
        before = self.evaluate_greedy()
        if log is not None:
            log(
                "greedy_pass_rate_before="
                f"{before['pass_rate']:.4f} "
                f"({int(before['passed'])}/{int(before['total'])}) "
                f"reward_mean={before['reward_mean']:.4f}"
            )
        steps: list[dict[str, float]] = []
        for index in range(self.config.steps):
            row = self.step(index)
            steps.append(row)
            if log is not None:
                log(format_step(row))
        after = self.evaluate_greedy()
        if log is not None:
            log(
                "greedy_pass_rate_after="
                f"{after['pass_rate']:.4f} "
                f"({int(after['passed'])}/{int(after['total'])}) "
                f"reward_mean={after['reward_mean']:.4f}"
            )
        return build_report(self.domain, self.config, before, after, steps)


def format_step(row: dict[str, float]) -> str:
    return (
        f"step={int(row['step'])} loss={row['loss']:.6f} "
        f"reward_mean={row['reward_mean']:.4f} reward_std={row['reward_std']:.4f} "
        f"pass_rate={row['pass_rate']:.4f} "
        f"format_mean={row['format_reward_mean']:.4f} "
        f"correct_mean={row['correctness_reward_mean']:.4f} "
        f"adv_mean={row['advantage_mean']:.4f} adv_std={row['advantage_std']:.4f} "
        f"kl={row['kl']:.6f} clip_fraction={row['clip_fraction']:.4f}"
    )


def build_report(
    domain: str,
    config: TrainConfig,
    before: dict[str, float],
    after: dict[str, float],
    steps: list[dict[str, float]],
) -> dict[str, Any]:
    def _mean(key: str) -> float:
        if not steps:
            return 0.0
        return float(sum(row[key] for row in steps) / len(steps))

    summary = {
        "reward_mean_first": steps[0]["reward_mean"] if steps else None,
        "reward_mean_last": steps[-1]["reward_mean"] if steps else None,
        "pass_rate_first": steps[0]["pass_rate"] if steps else None,
        "pass_rate_last": steps[-1]["pass_rate"] if steps else None,
        "kl_last": steps[-1]["kl"] if steps else None,
        "advantage_std_mean": _mean("advantage_std"),
        "greedy_pass_rate_before": before["pass_rate"],
        "greedy_pass_rate_after": after["pass_rate"],
        "greedy_reward_before": before["reward_mean"],
        "greedy_reward_after": after["reward_mean"],
    }
    return {
        "domain": domain,
        "config": config.as_dict(),
        "greedy_before": before,
        "greedy_after": after,
        "steps": steps,
        "summary": summary,
    }
