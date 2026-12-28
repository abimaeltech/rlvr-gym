"""Behavioral tests for MathVerifier."""

import pytest

from rlvr_gym.verifiers.math import (
    MathVerifier,
    answers_match,
    extract_answer,
    parse_expression,
)


def test_boxed_correct_is_full_reward():
    result = MathVerifier().verify(r"reasoning \boxed{42}", gold="42")
    assert result.passed is True
    assert result.format_reward == 1.0
    assert result.correctness_reward == 1.0
    assert result.reward == pytest.approx(1.0)
    assert result.details["format"] == "boxed"


def test_boxed_wrong_keeps_format_reward_only():
    result = MathVerifier().verify(r"\boxed{9}", gold="5")
    assert result.passed is False
    assert result.format_reward == 1.0
    assert result.correctness_reward == 0.0
    assert result.reward == pytest.approx(0.2)


def test_final_marker_is_case_insensitive_and_beats_earlier_numbers():
    result = MathVerifier().verify("I guessed 1.\nfinal: 5", gold="5")
    assert result.passed is True
    assert result.format_reward == 1.0
    assert result.details["parsed"] == "5"


def test_bare_number_is_partial_format():
    result = MathVerifier().verify("the answer is 7.", gold="7")
    assert result.passed is True
    assert result.format_reward == 0.5
    assert result.reward == pytest.approx(0.9)
    assert result.details["format"] == "bare"


def test_last_bare_number_wins():
    result = MathVerifier().verify("3 shows up before 5", gold="5")
    assert result.passed is True
    assert result.details["parsed"] == "5"


def test_last_boxed_wins():
    result = MathVerifier().verify(r"\boxed{1} then \boxed{4}", gold="4")
    assert result.passed is True
    assert result.details["parsed"] == "4"


def test_unparsable_boxed_does_not_fall_through_to_prose():
    result = MathVerifier().verify(r"the answer is 5 but \boxed{nope}", gold="5")
    assert result.passed is False
    assert result.format_reward == 0.0
    assert result.correctness_reward == 0.0
    assert result.reward == 0.0


def test_fraction_addition_is_exact():
    result = MathVerifier().verify(r"\boxed{1/2 + 1/3}", gold="5/6")
    assert result.passed is True
    assert result.details["parsed"] == "5/6"


def test_decimal_matches_fraction_and_latex_frac():
    half = MathVerifier().verify(r"\boxed{0.5}", gold="1/2")
    latex = MathVerifier().verify(r"\boxed{\frac{1}{2}}", gold="0.5")
    assert half.passed is True
    assert latex.passed is True
    assert parse_expression(r"\frac{1}{2}") == parse_expression("0.5")


def test_trailing_prose_after_final():
    result = MathVerifier().verify("FINAL: 5 meters", gold="5")
    assert result.passed is True
    assert result.format_reward == 1.0


def test_power_and_negative():
    assert MathVerifier().verify(r"\boxed{2**3}", gold="8").passed is True
    assert MathVerifier().verify("FINAL: -3", gold="-3").passed is True


def test_tolerance_boundary():
    verifier = MathVerifier(atol=1e-6, rtol=0.0)
    assert verifier.verify("FINAL: 1.000001", gold="1").passed is True
    assert verifier.verify("FINAL: 1.000002", gold="1").passed is False


def test_empty_and_garbage_score_zero():
    verifier = MathVerifier()
    for response in ("", "   ", "none", "FINAL:", r"\boxed{}"):
        result = verifier.verify(response, gold="1")
        assert result.passed is False
        assert result.reward == 0.0


def test_invalid_gold_raises():
    with pytest.raises(ValueError):
        MathVerifier().verify("FINAL: 1", gold="not-a-number")


def test_extract_and_huge_exponent_rejected():
    candidate, kind = extract_answer(r"\boxed{2**3}")
    assert kind == "boxed"
    assert candidate == "2**3"
    assert parse_expression("2**100") is None


def test_answers_match_prefers_exact_rationals():
    left = parse_expression("1/3")
    right = parse_expression("2/6")
    assert left is not None and right is not None
    assert answers_match(left, right) is True
    coarse = parse_expression("0.33")
    assert coarse is not None
    assert answers_match(coarse, left, atol=1e-6, rtol=1e-5) is False
