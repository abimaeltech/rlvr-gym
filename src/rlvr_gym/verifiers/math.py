"""Math verifier: extract a final answer and compare it exactly or within tolerance."""

from __future__ import annotations

import ast
import re
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from typing import Any

from rlvr_gym.types import VerificationResult, combine_rewards

_BOXED = re.compile(r"\\boxed\s*\{")
_FINAL = re.compile(r"(?<![A-Za-z])FINAL\s*:\s*", re.IGNORECASE)
_BARE = re.compile(
    r"(?<![A-Za-z0-9_])([-+]?(?:\d+\s*/\s*\d+|\d+(?:\.\d+)?|\.\d+)(?:[eE][-+]?\d+)?)"
)
_FRAC = re.compile(r"\\frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}")
_MAX_EXPONENT = 12
_MAX_BITS = 4096


def _strip_latex(text: str) -> str:
    cleaned = text.strip()
    cleaned = cleaned.replace("$", "")
    cleaned = cleaned.replace("\\,", "")
    cleaned = cleaned.replace(",", "")
    cleaned = cleaned.replace("\\left", "").replace("\\right", "")
    cleaned = cleaned.replace("\\cdot", "*").replace("\\times", "*")
    cleaned = cleaned.replace("\\div", "/")
    while True:
        updated = _FRAC.sub(r"(\1)/(\2)", cleaned)
        if updated == cleaned:
            break
        cleaned = updated
    return cleaned.strip()


def _balanced_from(text: str, open_index: int) -> str | None:
    depth = 0
    for index in range(open_index, len(text)):
        char = text[index]
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[open_index + 1 : index]
    return None


def extract_answer(text: str) -> tuple[str | None, str]:
    """Return ``(candidate, kind)`` where kind is boxed, final, bare, or none.

    Boxed and FINAL markers win over any other number in the response. The last
    marker is used. A bare number is used only when neither marker is present.
    """
    boxed: list[str] = []
    for match in _BOXED.finditer(text):
        brace_at = text.find("{", match.start(), match.end() + 1)
        if brace_at < 0:
            continue
        inner = _balanced_from(text, brace_at)
        if inner is not None:
            boxed.append(inner.strip())
    if boxed:
        return boxed[-1], "boxed"
    finals = list(_FINAL.finditer(text))
    if finals:
        tail = text[finals[-1].end() :]
        line = tail.splitlines()[0] if tail else ""
        return line.strip(), "final"
    bares = list(_BARE.finditer(text))
    if bares:
        return bares[-1].group(1), "bare"
    return None, "none"


def _guard(value: Fraction) -> Fraction:
    if value.numerator.bit_length() > _MAX_BITS or value.denominator.bit_length() > _MAX_BITS:
        raise ValueError("rational overflow")
    return value


def _atom_from_segment(segment: str) -> Fraction:
    piece = segment.strip().replace(",", "")
    if not piece or piece.lower() in {"true", "false", "none"}:
        raise ValueError("not a number")
    try:
        return _guard(Fraction(Decimal(piece)))
    except (InvalidOperation, ValueError) as exc:
        raise ValueError("not a number") from exc


def _eval_node(node: ast.AST, source: str) -> Fraction:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float, str)):
            raise ValueError("unsupported constant")
        segment = ast.get_source_segment(source, node)
        if segment is None:
            raise ValueError("missing source segment")
        return _atom_from_segment(segment)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _eval_node(node.operand, source)
        return _guard(value if isinstance(node.op, ast.UAdd) else -value)
    if isinstance(node, ast.BinOp) and isinstance(
        node.op, ast.Add | ast.Sub | ast.Mult | ast.Div | ast.FloorDiv | ast.Mod | ast.Pow
    ):
        left = _eval_node(node.left, source)
        right = _eval_node(node.right, source)
        if isinstance(node.op, ast.Add):
            return _guard(left + right)
        if isinstance(node.op, ast.Sub):
            return _guard(left - right)
        if isinstance(node.op, ast.Mult):
            return _guard(left * right)
        if isinstance(node.op, ast.Div):
            if right == 0:
                raise ValueError("division by zero")
            return _guard(left / right)
        if isinstance(node.op, ast.FloorDiv):
            if right == 0 or left.denominator != 1 or right.denominator != 1:
                raise ValueError("floor division requires integers")
            return Fraction(left.numerator // right.numerator)
        if isinstance(node.op, ast.Mod):
            if right == 0 or left.denominator != 1 or right.denominator != 1:
                raise ValueError("modulo requires integers")
            return Fraction(left.numerator % right.numerator)
        exponent = right
        if exponent.denominator != 1 or not (0 <= abs(exponent.numerator) <= _MAX_EXPONENT):
            raise ValueError("exponent out of range")
        if exponent < 0:
            if left == 0:
                raise ValueError("zero to a negative power")
            return _guard(Fraction(1) / (left ** abs(exponent.numerator)))
        return _guard(left**exponent.numerator)
    raise ValueError("unsupported expression")


def _parse_exact(cleaned: str) -> Fraction | None:
    if not cleaned:
        return None
    try:
        tree = ast.parse(cleaned, mode="eval")
        return _eval_node(tree.body, cleaned)
    except (SyntaxError, ValueError, OverflowError, ZeroDivisionError):
        return None


def parse_expression(raw: str) -> Fraction | None:
    """Parse an integer, decimal, fraction, or arithmetic expression as a rational.

    Trailing prose is ignored when a prefix of the candidate is a valid
    expression (``FINAL: 5 meters``). A leading decimal such as ``.5`` is kept.
    """
    cleaned = _strip_latex(raw)
    if not cleaned:
        return None
    direct = _parse_exact(cleaned)
    if direct is not None:
        return direct
    if cleaned.endswith("."):
        direct = _parse_exact(cleaned[:-1].strip())
        if direct is not None:
            return direct
    parts = cleaned.split()
    for end in range(len(parts) - 1, 0, -1):
        parsed = parse_prefix(" ".join(parts[:end]))
        if parsed is not None:
            return parsed
    # A failed expression such as 2**100 must not collapse to the leading digit.
    if all(char in "0123456789.+-*/%() " for char in cleaned):
        return None
    match = _BARE.search(cleaned)
    if match is None:
        return None
    return _parse_exact(match.group(1).replace(" ", ""))


def parse_prefix(text: str) -> Fraction | None:
    parsed = _parse_exact(text)
    if parsed is not None:
        return parsed
    if text.endswith("."):
        return _parse_exact(text[:-1].strip())
    return None


def answers_match(
    predicted: Fraction,
    gold: Fraction,
    *,
    atol: float = 1e-6,
    rtol: float = 1e-5,
) -> bool:
    """Exact rational equality, with an absolute/relative float fallback."""
    if predicted == gold:
        return True
    try:
        diff = abs(float(predicted) - float(gold))
        tolerance = float(atol) + float(rtol) * abs(float(gold))
    except (OverflowError, ValueError):
        return False
    return diff <= tolerance


def _format_reward(kind: str, parsed: Fraction | None) -> float:
    if parsed is None:
        return 0.0
    if kind in {"boxed", "final"}:
        return 1.0
    if kind == "bare":
        return 0.5
    return 0.0


class MathVerifier:
    """Score a response against a numeric or rational gold answer.

    Format reward is 1 when a ``\\\\boxed{...}`` or ``FINAL:`` answer parses,
    0.5 when only a bare number parses, and 0 otherwise. Correctness reward is
    1 on an exact rational match or a tolerance match, else 0.
    """

    def __init__(
        self,
        *,
        atol: float = 1e-6,
        rtol: float = 1e-5,
        format_weight: float = 0.2,
        correctness_weight: float = 0.8,
    ) -> None:
        if atol < 0 or rtol < 0:
            raise ValueError("tolerances must be non-negative")
        self.atol = float(atol)
        self.rtol = float(rtol)
        self.format_weight = float(format_weight)
        self.correctness_weight = float(correctness_weight)

    def verify(
        self, response: str, *, gold: str, atol: float | None = None, rtol: float | None = None
    ) -> VerificationResult:
        use_atol = self.atol if atol is None else float(atol)
        use_rtol = self.rtol if rtol is None else float(rtol)
        gold_value = parse_expression(str(gold))
        if gold_value is None:
            raise ValueError(f"gold answer is not a numeric expression: {gold!r}")
        candidate, kind = extract_answer(response if isinstance(response, str) else str(response))
        predicted = parse_expression(candidate) if candidate is not None else None
        format_reward = _format_reward(kind, predicted)
        matched = predicted is not None and answers_match(
            predicted, gold_value, atol=use_atol, rtol=use_rtol
        )
        correctness = 1.0 if matched else 0.0
        details: dict[str, Any] = {
            "format": kind if predicted is not None else "none",
            "candidate": candidate,
            "parsed": None if predicted is None else str(predicted),
            "gold": str(gold_value),
            "matched": matched,
            "atol": use_atol,
            "rtol": use_rtol,
        }
        reward = combine_rewards(
            format_reward,
            correctness,
            format_weight=self.format_weight,
            correctness_weight=self.correctness_weight,
        )
        return VerificationResult(
            reward=reward,
            format_reward=format_reward,
            correctness_reward=correctness,
            passed=matched,
            details=details,
        )
