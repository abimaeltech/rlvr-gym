"""Built-in math, JSON, and code tasks.

The train split is a short CPU curriculum: a few addition, JSON-integer, and
one-token program tasks whose completions are a single token. The verifiers
still score the decoded text. The bench split holds the rest of the addition
table plus richer reference solutions used by ``rlvr-gym benchmark`` and
``verify --task-id``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from rlvr_gym.grpo.tokenizer import Tokenizer, prompt_pieces


def _program(body: str) -> str:
    return f"def apply(x):\n    return {body}\n"


CODE_DISTRACTORS = [
    _program("x"),
    _program("x-1"),
    _program("x*2"),
    _program("0"),
    _program("x+1"),
    "def apply(x):\n    import os\n    return x\n",
]


@dataclass
class MathTask:
    id: str
    prompt: str
    gold: str
    reference: str
    split: str = "train"
    atol: float = 1e-6
    rtol: float = 1e-5


@dataclass
class JsonTask:
    id: str
    prompt: str
    schema: dict[str, Any]
    reference: str
    split: str = "train"


@dataclass
class CodeTask:
    id: str
    prompt: str
    function_name: str
    tests: list[dict[str, Any]]
    reference: str
    split: str = "train"
    timeout_s: float = 1.0


Task = MathTask | JsonTask | CodeTask


def _math_tasks() -> list[MathTask]:
    # Four sums are the CPU train split. The rest of the table stays in the
    # benchmark so the verifier suite is larger than the training curriculum.
    train_ids = {"add-0-0", "add-1-1", "add-2-3", "add-4-4"}
    tasks: list[MathTask] = []
    for left in range(5):
        for right in range(5):
            answer = left + right
            task_id = f"add-{left}-{right}"
            tasks.append(
                MathTask(
                    id=task_id,
                    prompt=f"{left}+{right}=",
                    gold=str(answer),
                    reference=str(answer),
                    split="train" if task_id in train_ids else "bench",
                )
            )
    tasks.extend(
        [
            MathTask(
                id="fraction-sum",
                prompt="Compute 1/2 + 1/3. Put the exact answer in \\boxed{}.",
                gold="5/6",
                reference=r"Adding sixths gives \boxed{5/6}.",
                split="bench",
            ),
            MathTask(
                id="final-decimal",
                prompt="Compute 0.1 + 0.2 and end with FINAL: <number>.",
                gold="0.3",
                reference="0.1+0.2 is not 0.4.\nFINAL: 0.3",
                split="bench",
            ),
            MathTask(
                id="boxed-power",
                prompt="Compute 2**3.",
                gold="8",
                reference=r"\boxed{2**3}",
                split="bench",
            ),
            MathTask(
                id="latex-frac",
                prompt="What is one half?",
                gold="1/2",
                reference=r"\boxed{\frac{1}{2}}",
                split="bench",
            ),
        ]
    )
    return tasks


def _json_int_schema(value: int) -> dict[str, Any]:
    return {"type": "integer", "minimum": 0, "maximum": 9, "enum": [value]}


def _json_tasks() -> list[JsonTask]:
    train_values = {0, 1, 4}
    tasks = [
        JsonTask(
            id=f"int-{value}",
            prompt=f"int {value}",
            schema=_json_int_schema(value),
            reference=str(value),
            split="train" if value in train_values else "bench",
        )
        for value in range(6)
    ]
    user_schema: dict[str, Any] = {
        "type": "object",
        "required": ["name", "age", "role"],
        "additionalProperties": False,
        "properties": {
            "name": {"type": "string", "minLength": 1, "maxLength": 32},
            "age": {"type": "integer", "minimum": 0, "maximum": 120},
            "role": {"type": "string", "enum": ["admin", "user", "guest"]},
        },
    }
    tasks.append(
        JsonTask(
            id="user-ada",
            prompt='Return a JSON user with name "ada", age 36, role "admin".',
            schema=user_schema,
            reference='```json\n{"name":"ada","age":36,"role":"admin"}\n```',
            split="bench",
        )
    )
    tasks.append(
        JsonTask(
            id="scores",
            prompt="Return JSON with a scores array of integers.",
            schema={
                "type": "object",
                "required": ["scores"],
                "properties": {
                    "scores": {
                        "type": "array",
                        "minLength": 2,
                        "maxLength": 4,
                        "items": {"type": "integer", "minimum": 0, "maximum": 10},
                    }
                },
            },
            reference='{"scores":[1, 2, 3]}',
            split="bench",
        )
    )
    return tasks


def _code_tasks() -> list[CodeTask]:
    inc = _program("x+1")
    same = _program("x")
    double = _program("x*2")
    zero = _program("0")
    tasks = [
        CodeTask(
            id="inc",
            prompt="inc",
            function_name="apply",
            tests=[{"args": [2], "expected": 3}, {"args": [10], "expected": 11}],
            reference=inc,
            split="train",
        ),
        CodeTask(
            id="double",
            prompt="double",
            function_name="apply",
            tests=[{"args": [2], "expected": 4}, {"args": [3], "expected": 6}],
            reference=double,
            split="train",
        ),
        CodeTask(
            id="same",
            prompt="same",
            function_name="apply",
            tests=[{"args": [2], "expected": 2}, {"args": [7], "expected": 7}],
            reference=same,
            split="train",
        ),
        CodeTask(
            id="zero",
            prompt="zero",
            function_name="apply",
            tests=[{"args": [2], "expected": 0}, {"args": [5], "expected": 0}],
            reference=zero,
            split="train",
        ),
        CodeTask(
            id="add",
            prompt="Write add(a, b) and return the sum.",
            function_name="add",
            tests=[
                {"args": [1, 2], "expected": 3},
                {"args": [2, 2], "expected": 4},
                {"args": [-1, 1], "expected": 0},
            ],
            reference="def add(a, b):\n    return a + b\n",
            split="bench",
        ),
        CodeTask(
            id="clamp",
            prompt="Write clamp(x, lo, hi).",
            function_name="clamp",
            tests=[
                {"args": [5, 0, 10], "expected": 5},
                {"args": [-1, 0, 10], "expected": 0},
                {"args": [12, 0, 10], "expected": 10},
            ],
            reference=(
                "```python\n"
                "def clamp(x, lo, hi):\n"
                "    if x < lo:\n"
                "        return lo\n"
                "    if x > hi:\n"
                "        return hi\n"
                "    return x\n"
                "```"
            ),
            split="bench",
        ),
    ]
    return tasks


_CACHE: dict[str, list[Task]] = {}


def load_tasks(domain: str) -> list[Task]:
    if domain not in _CACHE:
        if domain == "math":
            _CACHE[domain] = _math_tasks()
        elif domain == "json":
            _CACHE[domain] = _json_tasks()
        elif domain == "code":
            _CACHE[domain] = _code_tasks()
        else:
            raise ValueError(f"unknown domain: {domain}")
    return _CACHE[domain]


def tasks_for(domain: str, split: str = "train") -> list[Task]:
    tasks = load_tasks(domain)
    if split == "all":
        return list(tasks)
    if split not in {"train", "bench"}:
        raise ValueError(f"unknown split: {split}")
    return [task for task in tasks if task.split == split]


def find_task(domain: str, task_id: str) -> Task:
    for task in load_tasks(domain):
        if task.id == task_id:
            return task
    raise KeyError(f"no {domain} task with id {task_id!r}")


def negative_cases(domain: str) -> list[tuple[Task, str]]:
    """Responses that must not receive a full pass on the built-in suite."""
    by_id = {task.id: task for task in load_tasks(domain)}
    if domain == "math":
        return [
            (by_id["add-2-3"], r"\boxed{9}"),
            (by_id["add-2-3"], "no numeric answer"),
            (by_id["add-2-3"], r"\boxed{nope}"),
            (by_id["fraction-sum"], r"\boxed{1/2}"),
            (by_id["final-decimal"], "FINAL: 0.4"),
        ]
    if domain == "json":
        return [
            (by_id["int-4"], "true"),
            (by_id["int-4"], "{not json"),
            (by_id["user-ada"], '{"name":"ada","age":36}'),
            (by_id["user-ada"], '{"name":"ada","age":200,"role":"admin"}'),
            (by_id["user-ada"], '{"name":"ada","age":36,"role":"root"}'),
            (by_id["user-ada"], '{"name":"ada","age":true,"role":"admin"}'),
        ]
    if domain == "code":
        return [
            (by_id["inc"], _program("x")),
            (by_id["inc"], "def apply(x):\n    import os\n    return x\n"),
            (by_id["inc"], "def apply(x):\n    return (\n"),
            (by_id["add"], "def add(a, b):\n    return 3\n"),
            (by_id["clamp"], "this is not code"),
        ]
    raise ValueError(f"unknown domain: {domain}")


def build_tokenizer(domain: str, tasks: list[Task] | None = None) -> Tokenizer:
    """Vocabulary for ``tasks`` plus the atoms the curriculum needs to emit."""
    selected = list(tasks) if tasks is not None else tasks_for(domain, "train")
    tokens: list[str] = []
    if domain == "math":
        tokens.extend(str(i) for i in range(10))
        tokens.extend(["+", "-", "*", "=", " "])
    elif domain == "json":
        tokens.extend(str(i) for i in range(10))
        tokens.extend(["true", "false", "null", "int", " "])
    elif domain == "code":
        tokens.extend(CODE_DISTRACTORS)
    else:
        raise ValueError(f"unknown domain: {domain}")
    for task in selected:
        tokens.extend(prompt_pieces(task.prompt))
        if isinstance(task, CodeTask):
            tokens.append(task.reference)
    return Tokenizer(tokens)
