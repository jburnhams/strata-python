# ruff: noqa: RUF001
"""Listed lines (`stated`) and the version 2 additions to `times`."""

from __future__ import annotations

import random
from typing import Any, cast

import pytest
from pydantic import ValidationError

from strata_python.equations import parse_line
from strata_python.maths._stated_composer import (
    StatedParams,
    check_stated,
    example_stated,
    stated_feedback,
    stated_stimulus,
)
from strata_python.maths._times_composer import TimesParams, check_times, example_times, times_stimulus
from strata_python.maths.equation_from_picture import EquationFromPictureGenerator, EquationGeneratorParams
from strata_python.templates.model import EmptyModel, Step, VerificationContext, Wording


def tok(text: str) -> list[str]:
    return text.split()


def times(**data: Any) -> TimesParams:
    p = TimesParams.model_validate(data)
    assert check_times(p, example_times(p)).correct
    return p


def say(p: TimesParams, *lines: str) -> str | None:
    verdict = check_times(p, {"lines": [tok(line) for line in lines]})
    return None if verdict.correct else verdict.reason


def stated(**data: Any) -> StatedParams:
    p = StatedParams.model_validate(data)
    assert check_stated(p, example_stated(p)).correct
    return p


def put(p: StatedParams, *lines: str) -> str | None:
    verdict = check_stated(p, {"sentences": [tok(line) for line in lines]})
    return None if verdict.correct else verdict.reason


def test_card_sentences_keep_to_their_own_line() -> None:
    p = stated(slots=[{"prefix": tok("3 + 2 ="), "accept": [["5"]]}, {"accept": [tok("1 < 2")]}])
    assert put(p, "5", "1 < 2") is None
    assert put(p, "5", "2 > 1") is None
    assert put(p, "5", "1 < 3") == "not_in_picture"
    assert put(p, "5") == "incomplete"
    assert [s for s, _ in stated_feedback(p, {"sentences": [["4"], tok("1 < 2")]})] == ["wrong", "correct"]


def test_stated_comparisons_with_decimals_letters_and_repeats() -> None:
    p = stated(accept=[tok("13.57 < M < 14.08"), tok("13 < 15 < 20")], slots=[{}, {}], tiles=["M", "."])
    assert put(p, "1 3 . 5 7 < M < 1 4 . 0 8", "20 > 15 > 13") is None
    assert put(p, "13 < 15 < 20", "20 > 15 > 13") == "repeat"
    assert put(p, "13 < 15 < 48") == "not_in_picture"
    stimulus = stated_stimulus(p)
    assert "M" in stimulus["tiles"]
    assert "accept" not in stimulus


def test_one_true_one_false_and_a_correction() -> None:
    p = stated(slots=[{"truth": True}, {"truth": False}])
    assert put(p, "6 > 5", "8 < 4") is None
    assert put(p, "6 > 5", "4 < 8") == "true_equation"
    assert put(p, "5 > 6", "8 < 4") == "false_equation"
    c = stated(slots=[{"truth": True, "original": tok("90 + 45 = 945")}])
    assert put(c, "900 + 45 = 945") is None
    assert put(c, "1 = 1") == "not_in_picture"
    assert put(c, "90 + 45 = 945") == "false_equation"


def test_stated_refuses_bad_params_and_responses() -> None:
    with pytest.raises(ValidationError):
        StatedParams.model_validate({"slots": [{}]})
    with pytest.raises(ValidationError):
        StatedParams.model_validate({"slots": [{"original": ["1"], "accept": [["1"]]}]})
    p = stated(slots=[{"accept": [["1"]]}])
    for bad in ("x", {"sentences": 3}, {"sentences": [[1]]}, {"sentences": ["ab"]}):
        assert not check_stated(p, bad).correct
    assert stated_feedback(p, None) == [(None, "")]


def test_stated_through_the_generator() -> None:
    generator = EquationFromPictureGenerator()
    params = EquationGeneratorParams.model_validate(
        {"stated": {"slots": [{"accept": [["5"]]}], "text": "How many?", "scene": {"viewBox": [1, 1], "nodes": []}}}
    )
    step = cast("Step", None)
    built = generator.generate(VerificationContext(), params, EmptyModel(), Wording(), step, random.Random(1))  # noqa: S311
    sample = generator.sample_responses(built, built.key)
    assert generator.check(built.key, sample.valid[0]).correct
    assert generator.item_feedback(built.key, sample.valid[0]).statuses == ("correct",)
    assert generator.verify_round(built, built.key) == []


def test_x_is_a_letter_where_it_is_a_variable() -> None:
    assert parse_line(["x", "×", "x"], ("x",)) is not None
    assert parse_line(["2", "x", "3"]) is not None


def test_order_of_factors_counts_when_asked() -> None:
    p = times(structures=[{"kind": "array", "groups": 7, "each": 8}], ordered=True, forms=["mul"], require={"mul": 2})
    assert say(p, "7 × 8 = 56", "8 × 7 = 56") is None
    assert say(p, "7 × 8 = 56", "56 = 7 × 8") == "repeat"


def test_large_numbers() -> None:
    p = times(structures=[{"kind": "equal", "groups": 2, "each": 1000}], forms=["div"], require={"div": 1})
    assert say(p, "2000 ÷ 2 = 1000") is None
    assert say(p, "2000 ÷ 2 = 100") == "false_equation"


def test_chain_of_the_picture_facts() -> None:
    p = times(structures=[{"kind": "equal", "groups": 4, "each": 7}], require={"min": 1})
    assert say(p, "7 + 7 + 7 + 7 = 4 × 7 = 28") is None
    assert say(p, "7 + 7 + 7 + 7 = 2 × 14 = 28") == "not_in_picture"


def test_brackets_required_and_barred() -> None:
    p = times(task="story", accept=[{"expr": "150 − (180 ÷ 6)", "brackets": "required"}])
    assert say(p, "150 − ( 180 ÷ 6 ) = 120") is None
    assert say(p, "150 − 180 ÷ 6 = 120") == "needs_brackets"
    q = times(task="story", accept=[{"expr": "3×4+3×6", "brackets": "barred"}])
    assert say(q, "3 × 4 + 3 × 6 = 30") is None
    assert say(q, "( 3 × 4 ) + 3 × 6 = 30") == "wrong_form"


def test_methods_pass_only_whole() -> None:
    p = times(task="story", methods=[["20÷5", "20−4"], ["20−20÷5"]], slots=[{}, {}])
    assert say(p, "20 − 20 ÷ 5 = 16") is None
    assert say(p, "20 ÷ 5 = 4", "20 − 4 = 16") is None
    assert say(p, "20 ÷ 5 = 4") == "incomplete"
    with pytest.raises(ValidationError):
        TimesParams.model_validate({"task": "story", "methods": [["2+2"]], "accept": ["2+2"]})


def test_bare_expression_and_comparisons_in_a_story() -> None:
    p = times(task="story", bare=True, accept=["30÷6"])
    assert say(p, "30 ÷ 6") is None
    assert say(p, "6 ÷ 30") == "not_in_picture"
    q = times(task="story", accept=["101>92"])
    assert say(q, "92 < 101") is None
    assert say(q, "92 > 101") == "false_equation"
    assert say(q, "93 < 101") == "not_in_picture"
    assert say(q, "< 101") == "invalid_value"
    assert "<" in times_stimulus(q)["tiles"]
    assert "≤" in times_stimulus(times(task="story", accept=["5≤6"]))["tiles"]


def test_signs_with_a_relation_and_a_typed_result() -> None:
    p = times(task="signs", template=["6", "?", "7", "?", "8", "≤", "51"])
    assert say(p, "6 × 7 + 8 ≤ 51") is None
    assert say(p, "6 × 7 × 8 ≤ 51") == "false_equation"
    q = times(task="signs", template=["8", "?", "2", "=", "#"], slots=[{}, {}], differ=True)
    assert say(q, "8 + 2 = 10", "8 − 2 = 6") is None
    assert say(q, "8 + 2 = 11", "8 − 2 = 6") == "false_equation"


def test_open_optional_positional_and_compared() -> None:
    p = times(task="open", open={"value": 60, "ops": ["×"], "count": 2, "optional": ["1×60"]}, require={"min": 2})
    assert say(p, "2 × 30 = 60", "1 × 60 = 60", "3 × 20 = 60") is None
    assert say(p, "2 × 30 = 60", "1 × 60 = 60") == "incomplete"
    q = times(task="open", open={"pools": [[3, 4], [5, 6]], "ops": ["×"], "positional": True}, require={"min": 1})
    assert say(q, "4 × 6 = 24") is None
    assert say(q, "6 × 4 = 24") == "wrong_form"
    r = times(task="open", open={"value": 100, "relation": ">", "ops": ["+"]}, require={"min": 2})
    assert say(r, "60 + 50 > 100", "100 < 70 + 40") is None
    assert say(r, "60 + 30 > 100") == "false_equation"
    assert say(r, "60 + 50 < 130") == "wrong_form"


def test_rules_with_x_capitals_repeats_constants_and_stems() -> None:
    p = times(
        task="rule", rule={"vars": ["x", "y"], "equations": [["y", "x×x+1"]], "domain": {"x": [0, 9]}, "repeats": True}
    )
    assert say(p, "y = x × x + 1") is None
    assert say(p, "y = x + 1") == "not_a_rule"
    assert say(p, "x − x = 0") == "not_a_rule"
    constant = times(task="rule", rule={"vars": ["L"], "equations": [["L", "0"]], "domain": {}})
    assert say(constant, "L = 0") is None
    held = times(
        task="rule",
        rule={"vars": ["D", "P"], "equations": [["D", "P+24"]], "domain": {"P": [1, 90]}},
        slots=[{"stem": ["D", "="]}, {"stem": ["P", "="]}],
    )
    assert check_times(held, {"lines": [tok("P + 24"), tok("D − 24")]}).correct
    assert not check_times(held, {"lines": [tok("P − 24"), tok("D − 24")]}).correct
    assert times_stimulus(held)["slots"][0] == {"stem": ["D", "="]}
    shapes = times(task="rule", rule={"vars": ["□", "△"], "equations": [["□", "△×4"]], "domain": {"△": [1, 20]}})
    assert say(shapes, "△ = □ ÷ 4") is None


def test_stem_in_a_picture_sheet() -> None:
    p = times(structures=[{"kind": "equal", "groups": 3, "each": 5}], slots=[{"stem": ["15", "="]}], forms=["mul"])
    assert check_times(p, {"lines": [tok("3 × 5")]}).correct
