"""`strata.maths.pattern_continue@1`: scoring rules, worked examples, open rules and a seed sweep."""

# ruff: noqa: S311
from __future__ import annotations

import random
from typing import Any

import pytest
from pydantic import ValidationError

from strata_python.maths.pattern_continue import (
    PatternContinueGenerator,
    PatternContinueParams,
    check_pattern,
    expected_rows,
    first_wrong_slot,
    normalise_token,
)
from strata_python.templates.model import EmptyModel, Step, VerificationContext, Wording

GEN = PatternContinueGenerator()


def _build(params: PatternContinueParams, seed: int = 1) -> Any:
    return GEN.generate(
        VerificationContext(),
        params,
        EmptyModel(),
        Wording(),
        Step(label="s", scaffolding="independent"),
        random.Random(seed),
    )


def _item(token: str, **kw: Any) -> dict[str, Any]:
    return {"token": token, **kw}


NUTS = PatternContinueParams.model_validate(
    {"mode": "objects", "rows": [{"unit": [_item("nut"), _item("nut"), _item("pebble")], "shown": 6, "ask": 3}],
     "input": "choose"}
)  # fmt: skip


def test_worked_example_1() -> None:
    assert check_pattern(NUTS, {"rows": [["nut", "nut", "pebble"]]}).correct
    wrong = {"rows": [["nut", "pebble", "nut"]]}
    v = check_pattern(NUTS, wrong)
    assert not v.correct
    assert v.score == pytest.approx(1 / 3)
    assert first_wrong_slot(NUTS, wrong) == (0, 1)


def test_worked_example_2_open() -> None:
    bank = [_item("pyramid"), _item("cube"), _item("cylinder")]
    p = PatternContinueParams.model_validate(
        {"mode": "open", "rows": [{"unit": [], "shown": 0, "ask": 6}], "bank": bank, "open": {"min_repeats": 2}}
    )
    good = ["pyramid", "cube", "cylinder"] * 2
    assert check_pattern(p, {"rows": [good]}).correct
    odd = ["pyramid", "cube", "cylinder", "cube", "cylinder", "pyramid"]
    assert check_pattern(p, {"rows": [odd]}).reason == "review"
    assert _build(p).answer is None


@pytest.mark.parametrize(
    "row",
    [
        ["a", "b"] * 3,
        ["a", "a", "b"] * 2,
        ["a", "b", "c"] * 2,
        ["a", "b", "b", "a"],
        ["a"] * 6,
        ["a", "b", "a", "b", "a"],
    ],
)
def test_open_accepts(row: list[str]) -> None:
    p = PatternContinueParams.model_validate(
        {"mode": "open", "rows": [{"shown": 0, "ask": len(row)}], "bank": [_item(t) for t in "abc"], "open": {}}
    )
    assert check_pattern(p, {"rows": [row]}).correct


def test_open_constant_step_and_partial_row() -> None:
    p = PatternContinueParams.model_validate(
        {"mode": "open", "rows": [{"shown": 0, "ask": 4}], "bank": [_item(str(n)) for n in range(1, 10)], "open": {}}
    )
    assert check_pattern(p, {"rows": [["1", "2", "3", "4"]]}).correct
    assert check_pattern(p, {"rows": [["4", "3", "2", "1"]]}).reason == "review"
    assert check_pattern(p, {"rows": [["1", None, "3", "4"]]}).reason == "incomplete"
    assert check_pattern(p, {"rows": [["1", "2"]]}).reason == "wrong_length"
    assert check_pattern(p, {"rows": [["1", "2", "3", "77"]]}).reason == "invalid_value"


def test_open_random_rows_go_to_review() -> None:
    p = PatternContinueParams.model_validate(
        {"mode": "open", "rows": [{"shown": 0, "ask": 7}], "bank": [_item(t) for t in "abcd"], "open": {}}
    )
    rng = random.Random(3)
    reviews = 0
    for _ in range(300):
        v = check_pattern(p, {"rows": [[rng.choice("abcd") for _ in range(7)]]})
        assert v.correct or v.reason == "review"
        reviews += v.reason == "review"
    assert reviews > 270


def test_open_own_choices_and_distinct() -> None:
    p = PatternContinueParams.model_validate(
        {
            "mode": "open",
            "rows": [{"shown": 0, "ask": 4}, {"shown": 0, "ask": 4}],
            "bank": [_item(t) for t in "abc"],
            "open": {"own_choices": 2, "distinct": 2},
        }
    )
    assert check_pattern(p, {"rows": [list("abab"), list("acac")]}).correct
    assert check_pattern(p, {"rows": [list("abab"), list("abab")]}).reason == "review"
    assert check_pattern(p, {"rows": [list("abab"), list("aaaa")]}).reason == "review"
    sample = GEN.sample_responses(_build(p), _build(p).key)
    assert check_pattern(p, sample.valid[0]).correct


def test_growth_and_alternatives() -> None:
    p = PatternContinueParams.model_validate(
        {"mode": "tokens", "rows": [{"unit": [_item("10"), _item("4")], "shown": 4, "ask": 2}],
         "growth": [{"step": 1}], "input": "type"}
    )  # fmt: skip
    assert expected_rows(p) == [["12", "6"]]
    assert check_pattern(p, {"rows": [["012", 6]]}).correct
    assert check_pattern(p, {"rows": [["10", "4"]]}).reason == "restarted"

    alt = PatternContinueParams.model_validate(
        {"mode": "tokens", "input": "type", "rows": [{
            "unit": [_item("1"), _item("10")], "shown": 2, "ask": 2,
            "alternatives": [{"unit": [_item("1")], "growth": [{"times": 10}]}]}]}
    )  # fmt: skip
    assert check_pattern(alt, {"rows": [["1", "10"]]}).correct
    assert check_pattern(alt, {"rows": [["100", "1000"]]}).correct
    assert not check_pattern(alt, {"rows": [["100", "100"]]}).correct


def test_colour_gap_and_stroke_rules() -> None:
    colour = PatternContinueParams.model_validate(
        {"mode": "objects", "input": "colour", "rows": [
            {"unit": [_item("a", colour="red"), _item("b", colour="blue")], "shown": 4, "ask": 2}]}
    )  # fmt: skip
    assert check_pattern(colour, {"rows": [["RED", "blue"]]}).correct
    gap = PatternContinueParams.model_validate(
        {"mode": "strokes", "input": "pen", "rows": [{"unit": [_item("line"), None], "shown": 4, "ask": 4}]}
    )
    assert check_pattern(gap, {"rows": [["line", None, "?", None]]}).correct
    assert not check_pattern(gap, {"rows": [["line", "line", "line", None]]}).correct
    assert check_pattern(gap, {"rows": [[None, None, None, None]]}).reason == "incomplete"


HOSTILE: list[dict[str, Any]] = [
    {},
    {"rows": None},
    {"rows": "ab"},
    {"rows": [1]},
    {"rows": [[True]]},
    {"rows": [[float("nan")]]},
    {"rows": [["x" * 99]]},
    {"rows": [["a"] * 1000]},
    {"rows": [[]] * 9},
    {"rows": [[10**40]]},
    {"rows": [[{}]]},
]


@pytest.mark.parametrize("response", HOSTILE)
def test_hostile_responses(response: dict[str, Any]) -> None:
    assert not check_pattern(NUTS, response).correct


def test_hostile_unicode_digit_token() -> None:
    assert not check_pattern(NUTS, {"rows": [["²", "nut", "pebble"]]}).correct
    assert normalise_token(" Twenty-One ") == "twentyone"
    assert normalise_token("007") == "7"


BAD_PARAMS: list[dict[str, Any]] = [
    {"rows": [{"unit": [], "shown": 2, "ask": 1}]},
    {"rows": [{"unit": [_item("a"), _item("b")], "shown": 1, "ask": 1}]},
    {"rows": [{"unit": [None], "shown": 2, "ask": 1}]},
    {"rows": [{"unit": [_item("a")], "shown": 2, "ask": 13}]},
    {"rows": [{"unit": [_item("a")], "shown": 2, "ask": 1}], "growth": [{"step": 1}], "input": "type"},
    {"rows": [{"unit": [_item("a")], "shown": 2, "ask": 1}], "bank": [_item("b"), _item("c")]},
    {"mode": "open"},
    {"growth": [{"step": 1}]},
    {"growth": [{}], "input": "type"},
    {"bank": [_item("a"), _item("a")]},
]


@pytest.mark.parametrize("bad", BAD_PARAMS)
def test_bad_params(bad: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        PatternContinueParams.model_validate(bad)


@pytest.mark.parametrize("mode", ["objects", "strokes", "cells", "tokens"])
@pytest.mark.parametrize("level", [1, 2, 3])
def test_seed_sweep(mode: str, level: int) -> None:
    params = PatternContinueParams.model_validate({"mode": mode, "level": level})
    for seed in range(100):
        built = _build(params, seed)
        assert _build(params, seed) == built
        assert GEN.verify_round(built, built.key) == []
        assert "unit" not in str(built.stimulus)
        samples = GEN.sample_responses(built, built.key)
        for ok in samples.valid:
            assert GEN.check(built.key, ok).correct
        for bad in samples.invalid:
            assert not GEN.check(built.key, bad).correct
        for trap in samples.traps:
            v = GEN.check(built.key, trap.response)
            assert not v.correct
            assert v.reason == trap.misconception


@pytest.mark.parametrize(
    ("shown", "ask", "said"),
    [
        (6, 3, "Carry on the pattern for 3 more."),
        (6, 1, "Carry on the pattern."),
    ],
)
def test_how_many_to_carry_on_for_is_said(shown: int, ask: int, said: str) -> None:
    row = {"unit": [_item("nut"), _item("pebble")], "shown": shown, "ask": ask}
    params = PatternContinueParams.model_validate({"mode": "objects", "rows": [row], "input": "choose"})
    assert _build(params).prompt == said
