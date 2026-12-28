"""Behavioral tests for JsonSchemaVerifier."""

import pytest

from rlvr_gym.verifiers.json_schema import JsonSchemaVerifier, extract_json_value

USER = {
    "type": "object",
    "required": ["name", "age", "role"],
    "additionalProperties": False,
    "properties": {
        "name": {"type": "string", "minLength": 1, "maxLength": 32},
        "age": {"type": "integer", "minimum": 0, "maximum": 120},
        "role": {"type": "string", "enum": ["admin", "user", "guest"]},
    },
}


def test_fenced_object_passes():
    response = '```json\n{"name":"ada","age":36,"role":"admin"}\n```'
    result = JsonSchemaVerifier().verify(response, schema=USER)
    assert result.passed is True
    assert result.format_reward == 1.0
    assert result.correctness_reward == 1.0
    assert result.reward == pytest.approx(1.0)


def test_json_embedded_in_prose():
    response = 'sure {"name":"ada","age":36,"role":"user"} thanks'
    result = JsonSchemaVerifier().verify(response, schema=USER)
    assert result.passed is True


def test_last_fenced_block_wins():
    response = (
        '```json\n{"name":"no","age":1,"role":"guest"}\n```\n'
        '```json\n{"name":"ada","age":36,"role":"admin"}\n```'
    )
    result = JsonSchemaVerifier().verify(response, schema=USER)
    assert result.passed is True
    assert "ada" in result.details["preview"]


def test_malformed_json_has_zero_reward():
    result = JsonSchemaVerifier().verify("{not json", schema=USER)
    assert result.passed is False
    assert result.format_reward == 0.0
    assert result.correctness_reward == 0.0
    assert result.reward == 0.0
    assert result.details["error"] == "json_parse_failed"


def test_missing_required_key_is_partial_credit():
    result = JsonSchemaVerifier().verify('{"name":"ada","age":36}', schema=USER)
    assert result.passed is False
    assert result.format_reward == 1.0
    assert result.details["checks_passed"] == 10
    assert result.details["checks_total"] == 11
    assert result.correctness_reward == pytest.approx(10 / 11)
    assert result.reward == pytest.approx(0.2 + 0.8 * (10 / 11))


def test_range_enum_and_bool_are_distinct_from_integers():
    over_age = JsonSchemaVerifier().verify(
        '{"name":"ada","age":200,"role":"admin"}',
        schema=USER,
    )
    bad_role = JsonSchemaVerifier().verify(
        '{"name":"ada","age":36,"role":"root"}',
        schema=USER,
    )
    bool_age = JsonSchemaVerifier().verify(
        '{"name":"ada","age":true,"role":"admin"}',
        schema=USER,
    )
    assert over_age.details["checks_passed"] == 12
    assert over_age.details["checks_total"] == 13
    assert bad_role.details["checks_passed"] == 12
    assert bool_age.details["checks_passed"] == 10
    assert bool_age.passed is False


def test_additional_properties_rejected():
    raw = '{"name":"ada","age":36,"role":"admin","extra":1}'
    result = JsonSchemaVerifier().verify(raw, schema=USER)
    assert result.passed is False
    names = {check["name"] for check in result.details["checks"] if not check["passed"]}
    assert "additionalProperties" in names


def test_scalar_enum_grades_wrong_digit_above_wrong_type():
    schema = {"type": "integer", "minimum": 0, "maximum": 9, "enum": [4]}
    correct = JsonSchemaVerifier().verify("4", schema=schema)
    wrong_digit = JsonSchemaVerifier().verify("3", schema=schema)
    wrong_type = JsonSchemaVerifier().verify("true", schema=schema)
    assert correct.passed is True
    assert correct.reward == pytest.approx(1.0)
    assert wrong_digit.correctness_reward == pytest.approx(0.75)
    assert wrong_digit.reward == pytest.approx(0.8)
    assert wrong_type.correctness_reward == 0.0
    assert wrong_type.format_reward == 1.0
    assert wrong_type.passed is False


def test_array_items_and_length():
    schema = {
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
    }
    good = JsonSchemaVerifier().verify('{"scores":[1, 2, 3]}', schema=schema)
    bad_item = JsonSchemaVerifier().verify('{"scores":[1, false]}', schema=schema)
    assert good.passed is True
    assert bad_item.passed is False


def test_null_and_extract_failure():
    result = JsonSchemaVerifier().verify("null", schema={"type": "null"})
    assert result.passed is True
    value, ok = extract_json_value("no braces here")
    assert ok is False
    assert value is None


def test_unsupported_schema_key_raises():
    with pytest.raises(ValueError):
        JsonSchemaVerifier().verify("1", schema={"type": "integer", "pattern": "x"})
