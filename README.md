# rlvr-gym

GRPO post-training with deterministic, verifiable rewards. The gym scores math answers, JSON schema checks, and sandboxed Python unit tests, then updates a compact autoregressive policy with group-relative advantages, a clipped surrogate, and a token-level KL penalty against a frozen reference.

Everything in this repository runs on CPU. The bundled training split is short on purpose: a two-layer transformer can raise greedy pass rate on the built-in tasks in a few minutes, while the verifiers themselves accept full `\boxed{}` answers, fenced JSON, and multi-test functions.

## Why this exists

Reinforcement learning with verifiable rewards needs a reward that a program can check, not a learned judge. `rlvr-gym` packages that loop:

1. Sample a group of completions for each prompt.
2. Score every completion with a deterministic verifier.
3. Normalize rewards inside the group.
4. Take a GRPO step against a frozen copy of the initial policy.

The same verifiers are available without training, through the CLI and the Python API.

## Architecture

```mermaid
flowchart LR
  prompt[Task prompt] --> policy[Autoregressive policy]
  policy --> group[G completions]
  group --> verifier[Math / JSON / code verifier]
  verifier --> rewards[Format and correctness rewards]
  rewards --> adv["Group-relative advantages"]
  policy --> ratio[Clipped surrogate]
  ref[Frozen reference policy] --> kl[k3 KL penalty]
  adv --> ratio
  ratio --> loss[GRPO loss]
  kl --> loss
  loss --> policy
```

## Verifiers

Each verifier returns a format reward, a correctness reward, a pass flag, and

```text
reward = 0.2 * format_reward + 0.8 * correctness_reward
```

**Math.** The parser takes the last `\boxed{...}` span, otherwise the last `FINAL:` line, otherwise a bare number. Fractions, decimals, and arithmetic expressions are evaluated as rationals. A match is exact, or within `atol + rtol * |gold|`. Canonical boxed or `FINAL:` answers get format reward 1. A bare number gets 0.5.

**JSON.** Values are read from raw text, a fenced block, or an embedded object. The schema checks type, required keys, `minimum` / `maximum`, `enum`, string or array length, array items, and `additionalProperties`. Correctness is the fraction of checks that pass. Booleans are not integers.

**Code.** The requested function is extracted from a fence or a `def` block and executed in a fresh interpreter with a wall-clock timeout. The worker rejects imports, attribute access, private names, and calls outside a small builtins allow-list. Correctness is the fraction of unit tests that pass. A full pass is required for `passed=true`.

## GRPO

For a group of rewards `r`:

```text
A_i = (r_i - mean(r)) / (std(r) + eps)
```

`std` is the population standard deviation. Groups whose standard deviation is at most `max(eps, 1e-6)` receive zero advantages, including ties that float32 cannot represent exactly.

The token-level objective uses the importance ratio `exp(log π_θ - log π_old)` and the PPO clip. The KL term is the unbiased k3 estimator of `KL(π_θ || π_ref)`:

```text
exp(log π_ref - log π_θ) - (log π_ref - log π_θ) - 1
```

The reference policy is a frozen copy of the weights before the first update. Completions are sampled with a domain action mask, and the same mask is applied when log-probabilities are recomputed.

## Install

Python 3.11 or newer.

```bash
python -m pip install -e ".[dev]"
```

The console script is `rlvr-gym`. `python -m rlvr_gym` runs the same CLI.

## CLI

```bash
rlvr-gym verify --domain math --task-id add-2-3 --response '\boxed{5}'
rlvr-gym verify --domain json --task-id int-4 --response true
rlvr-gym verify --domain code --task-id inc --response $'def apply(x):\n    return x+1\n'

rlvr-gym train --domain math --seed 0
rlvr-gym train --domain json --seed 0 --report /tmp/json-report.json
rlvr-gym train --domain code --seed 0

rlvr-gym benchmark
```

`verify` also accepts `--gold`, `--schema`, `--tests`, and `--function-name` when the response is not tied to a built-in task. `train` prints reward, pass rate, advantage statistics, and KL divergence on every step. `--report` writes the same run as JSON.

## Python API

```python
from rlvr_gym import GRPOTrainer, MathVerifier, TrainConfig

result = MathVerifier().verify(r"\boxed{1/2 + 1/3}", gold="5/6")
print(result.passed, result.reward, result.details["parsed"])

trainer = GRPOTrainer("math", TrainConfig(steps=80, seed=0))
report = trainer.train()
print(report["summary"]["greedy_pass_rate_after"])
```

## CPU results

Captured on CPU from the commands above, seed 0, default training flags (`steps=80`, `group_size=8`, `batch_size=4`).

Math verify of the gold boxed answer:

```text
domain=math
task_id=add-2-3
passed=true
reward=1.000000
format_reward=1.000000
correctness_reward=1.000000
format=boxed
parsed=5
gold=5
```

JSON verify of a type error (`true` against an integer schema):

```text
domain=json
task_id=int-4
passed=false
reward=0.200000
format_reward=1.000000
correctness_reward=0.000000
checks=0/4
```

Code verify of the increment function:

```text
domain=code
task_id=inc
passed=true
reward=1.000000
format_reward=1.000000
correctness_reward=1.000000
status=ok
pass_fraction=1.0
binary_pass=1.0
tests=2/2
```

Benchmark of the built-in reference and adversarial suites:

```text
domain=math gold_passed=29/29 gold_pass_rate=1.0000 negative_passed=0/5 negative_pass_rate=0.0000 negative_reward_mean=0.1200 time_s=0.0016
domain=json gold_passed=8/8 gold_pass_rate=1.0000 negative_passed=0/6 negative_pass_rate=0.0000 negative_reward_mean=0.6366 time_s=0.0006
domain=code gold_passed=6/6 gold_pass_rate=1.0000 negative_passed=0/5 negative_pass_rate=0.0000 negative_reward_mean=0.1333 time_s=0.6374
total_time_s=0.6397
```

Gold pass rate is 1 on every domain. No adversarial response fully passes. The nonzero negative reward is partial credit: a wrong boxed number still has the right format, and a JSON object can satisfy some checks while failing others.

Training, same seed and defaults:

| Domain | Greedy pass before | Greedy pass after | Sampled pass, first step | Sampled pass, last step | KL, last step |
| --- | --- | --- | --- | --- | --- |
| math | 0.2500 (1/4) | 1.0000 (4/4) | 0.0625 | 1.0000 | 1.366639 |
| json | 0.6667 (2/3) | 1.0000 (3/3) | 0.1875 | 1.0000 | 1.456070 |
| code | 0.0000 (0/4) | 1.0000 (4/4) | 0.1250 | 0.9375 | 0.890431 |

Math step 0 and the last step of that run:

```text
greedy_pass_rate_before=0.2500 (1/4) reward_mean=0.3000
step=0 loss=0.000000 reward_mean=0.1500 reward_std=0.1936 pass_rate=0.0625 format_mean=0.5000 correct_mean=0.0625 adv_mean=-0.0000 adv_std=0.7071 kl=0.000000 clip_fraction=0.0000
step=79 loss=0.001367 reward_mean=0.9000 reward_std=0.0000 pass_rate=1.0000 format_mean=0.5000 correct_mean=1.0000 adv_mean=0.0000 adv_std=0.0000 kl=1.366639 clip_fraction=0.0000
greedy_pass_rate_after=1.0000 (4/4) reward_mean=0.9000
summary reward_first=0.1500 reward_last=0.9000 pass_first=0.0625 pass_last=1.0000 kl_last=1.366639 greedy_before=0.2500 greedy_after=1.0000
```

The math reward tops out at 0.9 because the training completion is a bare digit: format reward 0.5 and correctness reward 1. JSON and code completions are already valid JSON or a full function, so a correct completion scores 1.0.

## Tests

```bash
pytest -q
ruff check .
ruff format --check .
```

The suite covers malformed verifier inputs, code timeouts and rejected syntax, group-relative advantages, the clipped GRPO loss and k3 KL, a CPU training loop, and the three CLI commands.

## Project structure

```text
src/rlvr_gym/
  cli.py                 verify, train, and benchmark
  benchmark.py           built-in suite timing and pass rates
  scoring.py             task-to-verifier routing
  verifiers/
    math.py              boxed / FINAL parsing and rational comparison
    json_schema.py       graded schema checks
    code.py              subprocess sandbox client
    sandbox_worker.py    AST allow-list and unit-test runner
  grpo/
    advantages.py        group-relative normalization
    loss.py              clipped surrogate and k3 KL
    policy.py            causal transformer
    tokenizer.py         longest-match tokenizer and action masks
    tasks.py             math, JSON, and code suites
    trainer.py           rollout, reward, and update loop
tests/                   behavioral tests for verifiers, GRPO, and the CLI
```

## License

MIT. See [LICENSE](LICENSE).
