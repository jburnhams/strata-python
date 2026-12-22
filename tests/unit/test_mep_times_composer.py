# ruff: noqa: RUF001
from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from strata_python.equations import parse_line, value_of
from strata_python.maths._times_composer import TimesParams, check_times, example_times, times_feedback, times_stimulus
from strata_python.maths.equation_from_picture import EquationFromPictureGenerator


def q(**kw: Any) -> TimesParams:
    p = TimesParams.model_validate(kw)
    good = example_times(p)
    assert check_times(p, good).correct, good
    assert check_times(TimesParams.model_validate(p.model_dump(mode="json", by_alias=True)), good).correct
    assert times_stimulus(p)["kind"] == "equation_from_picture"
    for junk in (None, 1, [], {}, {"lines": None}, {"lines": [None]}, {"lines": [[None]]}, {"columns": [None]},
                 {"lines": [["("] * 41]}, {"lines": [["9"] * 100]}, {"lines": [], "events": 3}):  # fmt: skip
        assert not check_times(p, junk).correct
        times_feedback(p, junk)
    return p


def t(text: str) -> list[str]:
    return text.split()


def why(p: TimesParams, *lines: str, **extra: Any) -> str | None:
    return check_times(p, {"lines": [t(line) for line in lines], **extra}).reason


def alone(p: TimesParams, line: str) -> str | None:
    """The fault of one line, whether or not the sheet is complete."""
    reason = why(p, line)
    return None if reason == "incomplete" else reason


def test_parser() -> None:
    line = parse_line(t("18 + 26 − ( 11 + 17 ) = 16"))
    assert line is not None
    assert value_of(line.sides[0]) == 16
    assert parse_line(t("( ( 1 ) ) = 1"))
    assert not parse_line(t("1 = 2 r"))
    assert value_of(parse_line(t("3 − 5 + 4 = 2")).sides[0]) is None  # type: ignore[union-attr]


def test_equal_groups() -> None:
    p = q(structures=[{"kind": "equal", "groups": 4, "each": 2}], require={"add": 1, "mul": 1})
    assert why(p, "2 + 2 + 2 + 2 = 8", "4 × 2 = 8", "2 × 4 = 8") == "repeat"
    assert why(p, "2 + 2 + 2 + 2 = 8", "4 × 2 = 8") is None
    assert alone(p, "4 + 4 = 8") == "not_in_picture"
    assert alone(p, "4 × 2 = 6") == "false_equation"


def test_remainders() -> None:
    p = q(structures=[{"kind": "equal", "groups": 3, "each": 3, "rest": 2}])
    for line in ("3 × 3 + 2 = 11", "11 ÷ 3 = 3 r 2", "( 11 − 2 ) ÷ 3 = 3", "3 × 3 + 2 = 9 + 2 = 11"):
        assert alone(p, line) is None, line
    assert alone(p, "11 ÷ 3 = 3") == "false_equation"
    assert alone(p, "11 ÷ 2 = 5 r 1") == "not_in_picture"
    none = q(structures=[{"kind": "equal", "groups": 3, "each": 3}])
    assert alone(none, "9 ÷ 3 = 3 r 0") is None


def test_array_with_a_split() -> None:
    p = q(structures=[{"kind": "array", "groups": 5, "each": 7, "split": True}])
    for line in ("5 × 7 = 35", "35 ÷ 5 = 7", "2 × 7 + 3 × 7 = 35", "2 × 7 + 3 × 7 = 14 + 21 = 35"):
        assert alone(p, line) is None, line
    assert alone(p, "36 − 1 = 35") == "not_in_picture"


def test_mixed_repeat_parts_and_loose() -> None:
    coins = q(structures=[{"kind": "mixed", "parts": [{"groups": 9, "each": 2}, {"groups": 1, "each": 1}]}])
    assert alone(coins, "19 = 9 × 2 + 1") is None
    jumps = q(structures=[{"kind": "repeat", "groups": 3, "counts": [4, 6]}])
    assert alone(jumps, "3 × ( 4 + 6 ) = 30") is None
    loose = q(structures=[{"kind": "loose", "total": 15}], require={"min": 2})
    assert why(loose, "15 − 7 = 8", "15 − 7 − 7 = 1") is None
    assert alone(loose, "9 − 7 = 2") == "not_in_picture"


def test_story() -> None:
    p = q(task="story", accept=["18+26-11-17", "(18-11)+(26-17)"])
    assert alone(p, "18 + 26 − ( 11 + 17 ) = 16") is None
    assert alone(p, "18 + 26 − 11 + 17 = 50") == "needs_brackets"
    either = q(task="story", accept=["(21-9)÷3", {"sides": ["21-9", "4×3"]}])
    assert alone(either, "21 − 9 = 4 × 3") is None
    assert alone(either, "3 × 4 = 21 − 9") is None


def test_signs_and_brackets() -> None:
    for result, line in ((49, "40 + 4 + 5 = 49"), (2, "40 ÷ 4 ÷ 5 = 2"), (15, "40 ÷ 4 + 5 = 15")):
        p = q(task="signs", template=["40", "?", "4", "?", "5", "=", str(result)])
        assert why(p, line) is None
    brackets = q(task="signs", template=["_", "20", "−", "_", "8", "−", "3", "_", "=", "15"], gap_tiles=["(", ")"])
    assert why(brackets, "20 − ( 8 − 3 ) = 15") is None
    two = q(task="signs", template=["6", "?", "2", "=", "?"] if False else ["6", "?", "2", "?", "1", "=", "4"],
            slots=[{}], differ=True)  # fmt: skip
    assert why(two, "6 ÷ 2 + 1 = 4") is None
    with pytest.raises(ValidationError, match="requirement"):
        TimesParams.model_validate({"task": "signs", "template": ["1", "?", "1", "=", "9"]})


def test_open() -> None:
    p = q(task="open", open={"numbers": [2, 3, 4], "value": 20}, require={"min": 1})
    assert why(p, "( 2 + 3 ) × 4 = 20") is None
    assert why(p, "4 × 5 = 20") == "wrong_form"
    bags = q(task="open", open={"pools": [[2, 3], [4, 5]], "ops": ["×"], "given": ["2×4"]}, require={"min": 3})
    assert why(bags, "2 × 4 = 8") == "wrong_form"
    chosen = q(task="open", open={"choose": 2, "from": [2, 3, 4, 5, 6, 7], "ops": ["×"]}, require={"min": 2})
    assert why(chosen, "6 × 7 = 42", "2 × 3 = 6") is None
    pair = q(task="open", open={"pair_equal": True, "count": 4, "ops": ["+"]}, require={"min": 1})
    assert why(pair, "1 + 5 = 2 + 4") is None
    assert why(pair, "1 + 5 = 5 + 1") == "wrong_form"


def test_rules() -> None:
    total = q(task="rule", rule={"vars": ["a", "b", "c"], "equations": [["a", "50-b-c"]],
                                 "domain": {"b": [0, 25], "c": [0, 25]}, "printed": [["a+b+c", "50"]]})  # fmt: skip
    assert alone(total, "a = 50 − b − c") is None
    for wrong in ("a − a = 0", "a = 50 − b + c", "a + b + c = 50", "50 = c + b + a"):
        assert alone(total, wrong) == "not_a_rule", wrong
    division = q(task="rule", rule={"vars": ["a", "b", "q", "r"], "equations": [["a", "b×q+r"]],
                                    "domain": {"b": [1, 8], "q": [0, 8], "r": [0, 7]}, "bounds": [["r", "<", "b"]],
                                    "printed": [["a", "b×q+r"]]})  # fmt: skip
    assert alone(division, "a ÷ b = q rem r") is None
    assert alone(division, "a − r = b × q") is None


def test_table_of_own_columns() -> None:
    rule = {"vars": ["g", "n", "l"], "equations": [["l", "24-n×g"]], "domain": {"g": [1, 24], "n": [0, 24]},
            "bounds": [["l", "<", "g"]]}  # fmt: skip
    p = q(task="table", table={"rows": ["g", "n", "l"], "rule": rule, "own": 2,
                               "printed": [{"g": 5, "n": 4, "l": 4}]})  # fmt: skip
    good = {"g": 8, "n": 3, "l": 0}
    assert check_times(p, {"columns": [good, {"g": 7, "n": 3, "l": 3}]}).correct
    for bad, reason in (({"g": 8, "n": 2, "l": 8}, "own_column"), (good, "repeat")):
        assert check_times(p, {"columns": [good, bad]}).reason == reason


def test_colour_then_write() -> None:
    objects = [
        {"id": f"o{i}", "kind": "dot", "shape": [[x, 10], [x + 40, 10], [x + 40, 50], [x, 50]]}
        for i, x in enumerate(range(10, 490, 60))
    ]
    p = q(colour_first={"objects": objects, "inks": ["red", "blue"]})
    events = [{"seq": i + 1, "t": 0, "type": "fill", "object": f"o{i}", "ink": "red" if i < 3 else "blue"}
              for i in range(8)]  # fmt: skip
    assert why(p, "3 + 5 = 8", events=events) is None
    assert why(p, "4 + 4 = 8", events=events) == "not_in_picture"
    assert why(p, "3 + 5 = 8", events=[]) == "not_coloured"


def test_generator_plays_a_times_item() -> None:
    gen = EquationFromPictureGenerator()
    item = {"structures": [{"kind": "equal", "groups": 2, "each": 5}]}
    params = gen.ParamsModel.model_validate({"times": item})
    built = gen._times(params.times, type("W", (), {"prompt": "", "say": ""})())  # type: ignore[attr-defined,arg-type]
    samples = gen.sample_responses(built, built.key)
    assert gen.check(built.key, samples.valid[0]).correct
    assert gen.check(built.key, samples.traps[0].response).reason == "incomplete"
    assert gen.verify_round(built, built.key) == []
    assert gen.item_feedback(built.key, samples.valid[0]).statuses
