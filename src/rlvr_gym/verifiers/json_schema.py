"""Lightweight JSON schema verifier with graded constraint rewards."""

from __future__ import annotations

import json
import re
from typing import Any

from rlvr_gym.types import VerificationResult, combine_rewards

_FENCE = re.compile(r"```(?:json)?\s*\n?(.*?)```", re.IGNORECASE | re.DOTALL)
_MISSING = object()

_TYPE_NAMES = {"object", "array", "string", "integer", "number", "boolean", "null"}


def _try_load(text: str) -> Any:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return _MISSING


def extract_json(text: str) -> Any:
    """Parse JSON from a raw value, a fenced block, or the last embedded object/array.

    Returns ``None`` when no JSON value can be decoded. ``None`` is also a valid
    JSON null, so callers distinguish failure with :func:`extract_json_value`.
    """
    found, ok = extract_json_value(text)
    if not ok:
        return None
    return found


def extract_json_value(text: str) -> tuple[Any, bool]:
    """Return ``(value, ok)``. ``ok`` is false when nothing parses."""
    if not isinstance(text, str):
        text = str(text)
    fences = _FENCE.findall(text)
    for block in reversed(fences):
        loaded = _try_load(block.strip())
        if loaded is not _MISSING:
            return loaded, True
    stripped = text.strip()
    loaded = _try_load(stripped)
    if loaded is not _MISSING:
        return loaded, True
    decoder = json.JSONDecoder()
    found: Any = _MISSING
    for index, char in enumerate(text):
        if char not in "{[":
            continue
        try:
            value, _end = decoder.raw_decode(text[index:])
        except json.JSONDecodeError:
            continue
        found = value
    if found is not _MISSING:
        return found, True
    return None, False


def _is_integer(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _type_ok(value: Any, expected: str) -> bool:
    if expected == "object":
        return isinstance(value, dict)
    if expected == "array":
        return isinstance(value, list)
    if expected == "string":
        return isinstance(value, str)
    if expected == "integer":
        return _is_integer(value)
    if expected == "number":
        return _is_number(value)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "null":
        return value is None
    raise ValueError(f"unsupported JSON schema type: {expected}")


def _strict_equal(left: Any, right: Any) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    return left == right


def _preview(value: Any, limit: int = 300) -> str:
    try:
        rendered = json.dumps(value, sort_keys=True, default=str)
    except TypeError:
        rendered = repr(value)
    if len(rendered) > limit:
        return rendered[: limit - 3] + "..."
    return rendered


def _collect_checks(value: Any, schema: dict[str, Any], prefix: str) -> list[dict[str, Any]]:
    if not isinstance(schema, dict):
        raise ValueError("schema must be an object")
    unknown = set(schema) - {
        "type",
        "required",
        "properties",
        "additionalProperties",
        "minimum",
        "maximum",
        "minLength",
        "maxLength",
        "enum",
        "items",
    }
    if unknown:
        raise ValueError(f"unsupported schema keys: {sorted(unknown)}")
    checks: list[dict[str, Any]] = []
    expected = schema.get("type")
    has_object_shape = any(
        key in schema for key in ("properties", "required", "additionalProperties")
    )
    if expected is None and has_object_shape:
        expected = "object"
    if expected is not None:
        if expected not in _TYPE_NAMES:
            raise ValueError(f"unsupported JSON schema type: {expected}")
        checks.append({"name": f"{prefix}type", "passed": _type_ok(value, expected)})

    if "enum" in schema:
        allowed = schema["enum"]
        if not isinstance(allowed, list):
            raise ValueError("enum must be a list")
        ok = any(_strict_equal(value, item) for item in allowed)
        checks.append({"name": f"{prefix}enum", "passed": ok})

    if "minimum" in schema or "maximum" in schema:
        numeric = _is_number(value)
        if "minimum" in schema:
            ok = numeric and value >= schema["minimum"]
            checks.append({"name": f"{prefix}minimum", "passed": bool(ok)})
        if "maximum" in schema:
            ok = numeric and value <= schema["maximum"]
            checks.append({"name": f"{prefix}maximum", "passed": bool(ok)})

    if "minLength" in schema or "maxLength" in schema:
        if isinstance(value, str):
            length = len(value)
        elif isinstance(value, list):
            length = len(value)
        else:
            length = None
        if "minLength" in schema:
            checks.append(
                {
                    "name": f"{prefix}minLength",
                    "passed": length is not None and length >= schema["minLength"],
                }
            )
        if "maxLength" in schema:
            checks.append(
                {
                    "name": f"{prefix}maxLength",
                    "passed": length is not None and length <= schema["maxLength"],
                }
            )

    if expected == "array" and "items" in schema and isinstance(schema["items"], dict):
        if isinstance(value, list):
            if not value:
                checks.append({"name": f"{prefix}items", "passed": True})
            else:
                item_results = [
                    _collect_checks(item, schema["items"], f"{prefix}items[{i}].")
                    for i, item in enumerate(value)
                ]
                flat = [check for group in item_results for check in group]
                checks.extend(flat)
        else:
            checks.append({"name": f"{prefix}items", "passed": False})

    object_like = expected == "object" or has_object_shape
    if object_like:
        is_object = isinstance(value, dict)
        required = schema.get("required", [])
        if not isinstance(required, list):
            raise ValueError("required must be a list")
        properties = schema.get("properties", {})
        if not isinstance(properties, dict):
            raise ValueError("properties must be an object")
        required_set = set(required)
        for key in required:
            present = is_object and key in value
            checks.append({"name": f"{prefix}required:{key}", "passed": present})
        for key, prop_schema in properties.items():
            if not isinstance(prop_schema, dict):
                raise ValueError(f"property schema for {key} must be an object")
            present = is_object and key in value
            if not present:
                if key not in required_set:
                    continue
                # The required-key check already records the miss. Skip nested
                # constraints so the denominator stays stable and unduplicated.
                continue
            checks.extend(_collect_checks(value[key], prop_schema, f"{prefix}{key}."))
        if schema.get("additionalProperties", True) is False:
            if is_object:
                extras = set(value) - set(properties)
                checks.append({"name": f"{prefix}additionalProperties", "passed": len(extras) == 0})
            else:
                checks.append({"name": f"{prefix}additionalProperties", "passed": False})
    return checks


class JsonSchemaVerifier:
    """Parse JSON and grade it against a lightweight schema.

    Format reward is 1 when a JSON value is parsed and 0 otherwise.
    Correctness reward is the fraction of schema checks that pass.
    ``passed`` is true only when parsing succeeds and every check passes.
    """

    def __init__(self, *, format_weight: float = 0.2, correctness_weight: float = 0.8) -> None:
        self.format_weight = float(format_weight)
        self.correctness_weight = float(correctness_weight)

    def verify(self, response: str, *, schema: dict[str, Any]) -> VerificationResult:
        if not isinstance(schema, dict):
            raise ValueError("schema must be a dict")
        value, parsed = extract_json_value(response)
        format_reward = 1.0 if parsed else 0.0
        if not parsed:
            details = {
                "parsed": False,
                "checks": [],
                "checks_passed": 0,
                "checks_total": 0,
                "error": "json_parse_failed",
            }
            return VerificationResult(
                reward=combine_rewards(
                    0.0,
                    0.0,
                    format_weight=self.format_weight,
                    correctness_weight=self.correctness_weight,
                ),
                format_reward=0.0,
                correctness_reward=0.0,
                passed=False,
                details=details,
            )
        checks = _collect_checks(value, schema, "")
        total = len(checks)
        passed_n = sum(1 for check in checks if check["passed"])
        correctness = 1.0 if total == 0 else passed_n / total
        fully = total == 0 or passed_n == total
        details = {
            "parsed": True,
            "preview": _preview(value),
            "checks": checks,
            "checks_passed": passed_n,
            "checks_total": total,
            "error": None,
        }
        return VerificationResult(
            reward=combine_rewards(
                format_reward,
                correctness,
                format_weight=self.format_weight,
                correctness_weight=self.correctness_weight,
            ),
            format_reward=format_reward,
            correctness_reward=correctness,
            passed=fully,
            details=details,
        )
