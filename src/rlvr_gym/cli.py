"""Command line for verify, train, and benchmark."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from rlvr_gym import __version__
from rlvr_gym.benchmark import format_benchmark, run_benchmark
from rlvr_gym.grpo.tasks import find_task
from rlvr_gym.grpo.trainer import GRPOTrainer, TrainConfig
from rlvr_gym.scoring import make_verifier
from rlvr_gym.verifiers import CodeUnitTestVerifier, JsonSchemaVerifier, MathVerifier


def build_parser() -> argparse.ArgumentParser:
    defaults = TrainConfig()
    parser = argparse.ArgumentParser(
        prog="rlvr-gym",
        description="GRPO post-training gym with deterministic verifiable rewards.",
    )
    parser.add_argument("--version", action="version", version=f"rlvr-gym {__version__}")
    sub = parser.add_subparsers(dest="cmd", required=True)

    verify = sub.add_parser("verify", help="Score one response with a deterministic verifier.")
    verify.add_argument("--domain", required=True, choices=["math", "json", "code"])
    verify.add_argument("--response", required=True, help="Candidate completion.")
    verify.add_argument(
        "--task-id", default=None, help="Built-in task id. Fills gold, schema, or tests."
    )
    verify.add_argument(
        "--prompt", default="", help="Optional prompt, recorded in the JSON output."
    )
    verify.add_argument("--gold", default=None, help="Math gold expression.")
    verify.add_argument("--schema", default=None, help="JSON schema as a JSON object string.")
    verify.add_argument("--tests", default=None, help="Code unit tests as a JSON list.")
    verify.add_argument("--function-name", default=None)
    verify.add_argument("--atol", type=float, default=None)
    verify.add_argument("--rtol", type=float, default=None)
    verify.add_argument(
        "--timeout", type=float, default=None, help="Code sandbox timeout in seconds."
    )
    verify.add_argument("--json", action="store_true", dest="as_json", help="Print a JSON object.")

    train = sub.add_parser("train", help="Run GRPO on a built-in CPU task split.")
    train.add_argument("--domain", required=True, choices=["math", "json", "code"])
    train.add_argument("--steps", type=int, default=defaults.steps)
    train.add_argument("--group-size", type=int, default=defaults.group_size)
    train.add_argument("--batch-size", type=int, default=defaults.batch_size)
    train.add_argument("--lr", type=float, default=defaults.lr)
    train.add_argument("--seed", type=int, default=defaults.seed)
    train.add_argument("--kl-coef", type=float, default=defaults.kl_coef)
    train.add_argument("--clip-eps", type=float, default=defaults.clip_eps)
    train.add_argument("--temperature", type=float, default=defaults.temperature)
    train.add_argument("--max-new-tokens", type=int, default=defaults.max_new_tokens)
    train.add_argument("--update-epochs", type=int, default=defaults.update_epochs)
    train.add_argument("--d-model", type=int, default=defaults.d_model)
    train.add_argument("--n-layers", type=int, default=defaults.n_layers)
    train.add_argument("--n-heads", type=int, default=defaults.n_heads)
    train.add_argument(
        "--report", default=None, help="Write the training report JSON to this path."
    )

    bench = sub.add_parser("benchmark", help="Score built-in reference and adversarial suites.")
    bench.add_argument("--domain", default="all", choices=["all", "math", "json", "code"])
    bench.add_argument("--json", action="store_true", dest="as_json")
    return parser


def _load_json(raw: str, *, expect: type | tuple[type, ...], label: str) -> Any:
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{label} is not valid JSON: {exc}") from exc
    if not isinstance(value, expect):
        raise ValueError(f"{label} has the wrong JSON type")
    return value


def cmd_verify(args: argparse.Namespace) -> int:
    task = find_task(args.domain, args.task_id) if args.task_id else None
    verifier = make_verifier(args.domain)
    if isinstance(verifier, MathVerifier):
        gold = args.gold
        if gold is None and task is not None:
            gold = task.gold
        if gold is None:
            raise ValueError("math verify needs --gold or --task-id")
        atol = args.atol if args.atol is not None else getattr(task, "atol", None)
        rtol = args.rtol if args.rtol is not None else getattr(task, "rtol", None)
        result = verifier.verify(args.response, gold=gold, atol=atol, rtol=rtol)
    elif isinstance(verifier, JsonSchemaVerifier):
        if args.schema is not None:
            schema = _load_json(args.schema, expect=dict, label="schema")
        elif task is not None:
            schema = task.schema
        else:
            raise ValueError("json verify needs --schema or --task-id")
        result = verifier.verify(args.response, schema=schema)
    elif isinstance(verifier, CodeUnitTestVerifier):
        if args.tests is not None:
            tests = _load_json(args.tests, expect=list, label="tests")
        elif task is not None:
            tests = task.tests
        else:
            raise ValueError("code verify needs --tests or --task-id")
        function_name = args.function_name
        if function_name is None and task is not None:
            function_name = task.function_name
        if not function_name:
            raise ValueError("code verify needs --function-name or --task-id")
        timeout = args.timeout if args.timeout is not None else getattr(task, "timeout_s", None)
        result = verifier.verify(
            args.response,
            function_name=function_name,
            tests=tests,
            timeout_s=timeout,
        )
    else:
        raise ValueError(f"unknown domain: {args.domain}")

    payload = result.as_dict()
    payload["domain"] = args.domain
    if args.prompt:
        payload["prompt"] = args.prompt
    if args.task_id:
        payload["task_id"] = args.task_id
    if args.as_json:
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0
    details = payload["details"]
    print(f"domain={args.domain}")
    if args.task_id:
        print(f"task_id={args.task_id}")
    print(f"passed={str(payload['passed']).lower()}")
    print(f"reward={payload['reward']:.6f}")
    print(f"format_reward={payload['format_reward']:.6f}")
    print(f"correctness_reward={payload['correctness_reward']:.6f}")
    for key in (
        "format",
        "parsed",
        "gold",
        "matched",
        "status",
        "pass_fraction",
        "binary_pass",
        "error",
    ):
        if key not in details or details[key] is None or isinstance(details[key], bool):
            continue
        print(f"{key}={details[key]}")
    if "checks_passed" in details:
        print(f"checks={details['checks_passed']}/{details['checks_total']}")
    if "passed_tests" in details:
        print(f"tests={details['passed_tests']}/{details['total_tests']}")
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    config = TrainConfig(
        steps=args.steps,
        group_size=args.group_size,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        kl_coef=args.kl_coef,
        clip_eps=args.clip_eps,
        temperature=args.temperature,
        max_new_tokens=args.max_new_tokens,
        update_epochs=args.update_epochs,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
    )
    trainer = GRPOTrainer(args.domain, config)
    print(
        f"domain={args.domain} steps={config.steps} group_size={config.group_size} "
        f"batch_size={config.batch_size} seed={config.seed} lr={config.lr}"
    )
    report = trainer.train(log=lambda line: print(line, flush=True))
    summary = report["summary"]
    print(
        "summary "
        f"reward_first={summary['reward_mean_first']:.4f} "
        f"reward_last={summary['reward_mean_last']:.4f} "
        f"pass_first={summary['pass_rate_first']:.4f} "
        f"pass_last={summary['pass_rate_last']:.4f} "
        f"kl_last={summary['kl_last']:.6f} "
        f"greedy_before={summary['greedy_pass_rate_before']:.4f} "
        f"greedy_after={summary['greedy_pass_rate_after']:.4f}"
    )
    if args.report:
        path = Path(args.report)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"report={path}")
    return 0


def cmd_benchmark(args: argparse.Namespace) -> int:
    report = run_benchmark(args.domain)
    if args.as_json:
        print(json.dumps(report, indent=2))
    else:
        print(format_benchmark(report))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.cmd == "verify":
            return cmd_verify(args)
        if args.cmd == "train":
            return cmd_train(args)
        if args.cmd == "benchmark":
            return cmd_benchmark(args)
    except (ValueError, KeyError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"error: unknown command {args.cmd}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
