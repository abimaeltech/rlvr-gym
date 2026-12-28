"""Stdlib-only sandbox worker. Candidate code arrives as JSON on stdin.

The parent process is responsible for the wall-clock timeout. This worker
re-validates the AST, executes it with a stripped builtins dict, and prints
one JSON object on stdout.
"""

from __future__ import annotations

import ast
import builtins
import contextlib
import io
import json
import math
import resource
import sys

SAFE_CALLS = {
    "range",
    "len",
    "abs",
    "min",
    "max",
    "sum",
    "int",
    "float",
    "bool",
    "str",
    "list",
    "dict",
    "tuple",
    "set",
    "enumerate",
    "zip",
    "sorted",
    "reversed",
    "all",
    "any",
    "round",
    "divmod",
    "isinstance",
    "map",
    "filter",
    "pow",
    "chr",
    "ord",
    "repr",
}

_ALLOWED_NODES = (
    ast.Module,
    ast.FunctionDef,
    ast.arguments,
    ast.arg,
    ast.Return,
    ast.Expr,
    ast.Pass,
    ast.Assign,
    ast.AugAssign,
    ast.If,
    ast.For,
    ast.While,
    ast.Break,
    ast.Continue,
    ast.Compare,
    ast.BoolOp,
    ast.UnaryOp,
    ast.BinOp,
    ast.IfExp,
    ast.Name,
    ast.Load,
    ast.Store,
    ast.Constant,
    ast.List,
    ast.Tuple,
    ast.Dict,
    ast.Set,
    ast.Subscript,
    ast.Slice,
    ast.Call,
    ast.keyword,
    ast.ListComp,
    ast.DictComp,
    ast.SetComp,
    ast.GeneratorExp,
    ast.comprehension,
    ast.And,
    ast.Or,
    ast.Not,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.FloorDiv,
    ast.Mod,
    ast.Pow,
    ast.UAdd,
    ast.USub,
    ast.Eq,
    ast.NotEq,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
    ast.In,
    ast.NotIn,
    ast.Is,
    ast.IsNot,
    ast.BitAnd,
    ast.BitOr,
    ast.BitXor,
    ast.Invert,
)

_MAX_SOURCE_CHARS = 4000
_MAX_POW = 8


def _safe_pow(base, exp, mod=None):
    if isinstance(exp, bool) or not isinstance(exp, int) or abs(exp) > _MAX_POW:
        raise ValueError("pow exponent out of range")
    if mod is None:
        return pow(base, exp)
    return pow(base, exp, mod)


def _reject(message: str) -> None:
    raise ValueError(message)


def validate_source(source: str, function_name: str) -> ast.AST:
    """Return a validated AST or raise ValueError."""
    if not isinstance(source, str) or not source.strip():
        _reject("empty source")
    if len(source) > _MAX_SOURCE_CHARS:
        _reject("source too long")
    if not function_name.isidentifier() or function_name.startswith("_"):
        _reject("invalid function name")
    try:
        tree = ast.parse(source, filename="<candidate>", mode="exec")
    except SyntaxError as exc:
        _reject(f"syntax error: {exc.msg}")

    stored: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            stored.add(node.name)
            all_args = [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs]
            for arg in all_args:
                stored.add(arg.arg)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            stored.add(node.id)
        elif isinstance(node, ast.comprehension):
            target = node.target
            if isinstance(target, ast.Name):
                stored.add(target.id)

    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_NODES):
            _reject(f"forbidden syntax: {type(node).__name__}")
        if isinstance(node, ast.FunctionDef):
            if node.name.startswith("_"):
                _reject("dunder or private function name")
            if node.decorator_list:
                _reject("decorators are not allowed")
            if node.args.vararg or node.args.kwarg:
                _reject("varargs are not allowed")
            if node.returns is not None:
                _reject("annotations are not allowed")
            for arg in [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs]:
                if arg.arg.startswith("_") or arg.annotation is not None:
                    _reject("invalid argument")
            for default in [*node.args.defaults, *node.args.kw_defaults]:
                if default is not None and not isinstance(default, ast.Constant):
                    _reject("argument defaults must be constants")
        elif isinstance(node, ast.Name):
            if node.id.startswith("_"):
                _reject("private names are not allowed")
            if (
                isinstance(node.ctx, ast.Load)
                and node.id not in stored
                and node.id not in SAFE_CALLS
            ):
                _reject(f"forbidden name: {node.id}")
        elif isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name):
                _reject("only direct calls are allowed")
            if node.func.id.startswith("_"):
                _reject("private call")
        elif isinstance(node, ast.Constant):
            value = node.value
            if isinstance(value, bool) or value is None:
                continue
            if isinstance(value, str):
                if len(value) > 200:
                    _reject("string constant too long")
            elif isinstance(value, int):
                if value.bit_length() > 64:
                    _reject("integer constant too large")
            elif isinstance(value, float):
                if not math.isfinite(value):
                    _reject("non-finite float")
            else:
                _reject("unsupported constant")
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            exp = node.right
            if not (
                isinstance(exp, ast.Constant)
                and isinstance(exp.value, int)
                and not isinstance(exp.value, bool)
                and 0 <= exp.value <= _MAX_POW
            ):
                _reject("exponent out of range")

    defined = [node.name for node in tree.body if isinstance(node, ast.FunctionDef)]
    if function_name not in defined:
        _reject(f"missing function: {function_name}")
    return tree


def _deep_equal(got, expected) -> bool:
    if isinstance(got, bool) or isinstance(expected, bool):
        return isinstance(got, bool) and isinstance(expected, bool) and got == expected
    if isinstance(got, (int, float)) and isinstance(expected, (int, float)):
        return abs(float(got) - float(expected)) <= 1e-9
    if isinstance(expected, str):
        return got == expected
    if isinstance(expected, list):
        return (
            isinstance(got, (list, tuple))
            and len(got) == len(expected)
            and all(_deep_equal(left, right) for left, right in zip(got, expected, strict=True))
        )
    if isinstance(expected, dict):
        if not isinstance(got, dict) or set(got) != set(expected):
            return False
        return all(_deep_equal(got[key], expected[key]) for key in expected)
    if expected is None:
        return got is None
    return got == expected


def _safe_repr(value) -> str:
    try:
        text = repr(value)
    except Exception as exc:  # noqa: BLE001 - reporting only
        text = f"<unrepresentable {type(exc).__name__}>"
    if len(text) > 200:
        return text[:197] + "..."
    return text


def _apply_limits(memory_mb: int, cpu_seconds: int) -> None:
    try:
        bytes_limit = int(memory_mb) * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (bytes_limit, bytes_limit))
    except (ValueError, OSError):
        pass
    try:
        seconds = max(1, int(cpu_seconds))
        resource.setrlimit(resource.RLIMIT_CPU, (seconds, seconds))
    except (ValueError, OSError):
        pass
    try:
        resource.setrlimit(resource.RLIMIT_NOFILE, (32, 32))
    except (ValueError, OSError):
        pass
    try:
        resource.setrlimit(resource.RLIMIT_NPROC, (64, 64))
    except (ValueError, OSError):
        pass


def _safe_builtins() -> dict:
    allowed = {}
    for name in SAFE_CALLS:
        if name == "pow":
            allowed[name] = _safe_pow
            continue
        if hasattr(builtins, name):
            allowed[name] = getattr(builtins, name)
    return allowed


def _run(payload: dict) -> dict:
    _apply_limits(int(payload.get("memory_mb", 512)), int(payload.get("cpu_seconds", 2)))
    sys.setrecursionlimit(100)
    return _execute(payload)


def _execute(payload: dict) -> dict:
    source = payload.get("source", "")
    function_name = payload.get("function_name", "")
    tests = payload.get("tests", [])
    try:
        tree = validate_source(source, function_name)
    except ValueError as exc:
        return {
            "status": "rejected",
            "function_found": False,
            "results": [],
            "error": str(exc),
        }
    namespace = {"__builtins__": _safe_builtins()}
    stdout_sink = io.StringIO()
    stderr_sink = io.StringIO()
    try:
        compiled = compile(tree, "<candidate>", "exec")
        with contextlib.redirect_stdout(stdout_sink), contextlib.redirect_stderr(stderr_sink):
            exec(compiled, namespace, namespace)  # noqa: S102 - sandboxed candidate
    except Exception as exc:  # noqa: BLE001 - convert into a structured failure
        return {
            "status": "error",
            "function_found": True,
            "results": [],
            "error": f"{type(exc).__name__}: {exc}"[:300],
        }
    fn = namespace.get(function_name)
    if not callable(fn):
        return {
            "status": "rejected",
            "function_found": False,
            "results": [],
            "error": f"missing function: {function_name}",
        }
    results = []
    for index, test in enumerate(tests):
        args = list(test.get("args", []))
        kwargs = dict(test.get("kwargs", {}))
        expected = test.get("expected")
        try:
            with contextlib.redirect_stdout(stdout_sink), contextlib.redirect_stderr(stderr_sink):
                got = fn(*args, **kwargs)
            passed = _deep_equal(got, expected)
            results.append(
                {
                    "index": index,
                    "passed": bool(passed),
                    "got": _safe_repr(got),
                    "expected": expected,
                    "error": None,
                }
            )
        except Exception as exc:  # noqa: BLE001 - one test failure must not kill the rest
            results.append(
                {
                    "index": index,
                    "passed": False,
                    "got": None,
                    "expected": expected,
                    "error": f"{type(exc).__name__}: {exc}"[:200],
                }
            )
    return {"status": "ok", "function_found": True, "results": results, "error": None}


def main() -> int:
    raw = sys.stdin.read()
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        sys.stdout.write(
            json.dumps(
                {
                    "status": "error",
                    "function_found": False,
                    "results": [],
                    "error": f"bad payload: {exc}",
                }
            )
        )
        return 0
    if not isinstance(payload, dict):
        sys.stdout.write(
            json.dumps(
                {
                    "status": "error",
                    "function_found": False,
                    "results": [],
                    "error": "payload must be an object",
                }
            )
        )
        return 0
    if "cases" in payload:
        _apply_limits(int(payload.get("memory_mb", 512)), int(payload.get("cpu_seconds", 8)))
        sys.setrecursionlimit(100)
        cases = payload.get("cases", [])
        results = [_execute(case) for case in cases]
        sys.stdout.write(json.dumps({"status": "ok", "cases": results}, default=str))
        return 0
    result = _run(payload)
    sys.stdout.write(json.dumps(result, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
