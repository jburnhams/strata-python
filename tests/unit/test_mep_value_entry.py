"""The value-entry spec: its worked examples, reject strings, leakage rules and acceptance checks."""

from __future__ import annotations

import json
import random
from typing import Any, get_args

import pytest
from pydantic import ValidationError
from test_maths_families import _ctx, _registry, _template

from strata_python.maths import maths_feedback
from strata_python.maths._value_parse import parse_quantity
from strata_python.maths.value_entry import (
    Kind,
    ValueEntryGenerator,
    ValueEntryGeneratorParams,
    ValueEntryParams,
    check_value_entry,
    example_value_entry,
)
from strata_python.templates.model import (
    EmptyModel,
    Step,
    VerificationContext,
    Wording,
)
from strata_python.templates.verify import verify_template

SCENE = {"nodes": [{"id": "r", "type": "shape", "at": [100, 100], "props": {"form": "circle"}}]}


def screen(*items: dict[str, Any], **kw: Any) -> ValueEntryParams:
    rows = [{"id": chr(97 + n), **item} for n, item in enumerate(items)]
    return ValueEntryParams.model_validate({"prompt": "Answer.", "items": rows, **kw})


def mark(q: ValueEntryParams, *entries: dict[str, Any] | str, **kw: Any):
    rows = [{"id": chr(97 + n), **({"text": e} if isinstance(e, str) else e)} for n, e in enumerate(entries)]
    return check_value_entry(q, {"items": rows, **kw})


def table(item: dict[str, Any], right: list[Any], wrong: list[Any]) -> None:
    q = screen(item)
    assert check_value_entry(q, example_value_entry(q)).correct
    for text in right:
        assert mark(q, text).correct, text
    for text in wrong:
        assert not mark(q, text).correct, text


HALF = {"kind": "fraction", "answer": "1/2", "words": True}


def test_half_in_figures_and_words() -> None:
    table(
        HALF,
        [
            "4/8",
            "1/2",
            "0.5",
            "0.50",
            "a half",
            "half",
            "1 half",
            "one half",
            "2 quarters",
            "1 out of 2",
            "half of a unit",
            {"num": "4", "den": "8", "whole": None},
        ],
        [
            "4 8",
            "2/4 and a bit",
            "1 and a half",
            "2 half",
            "half a quarter",
            "quarter to half",
            "half past",
            "1 2 3",
            "1-2",
            "1+2",
            "1/0",
            "",
            "0,5",
            {"num": "1", "den": "0"},
            {"num": "1"},
            {"text": 0.5},
        ],
    )


@pytest.mark.parametrize(
    ("item", "right", "wrong"),
    [
        ({"kind": "fraction", "answer": "1/4", "words": True}, ["1 quarter", "a quarter", "1/4"], ["1 quarters"]),
        ({"kind": "fraction", "answer": "1/3", "words": True}, ["2 sixths", "1 third"], ["1 1/3", "1.3"]),
        ({"kind": "fraction", "answer": "1/8"}, ["1/8"], ["1 1/8"]),
        ({"kind": "fraction", "answer": "4/5"}, ["4/5", "0.8"], ["4.5", "1 4/5"]),
        (
            {"kind": "fraction", "answer": "3/2", "words": True, "of": "of a right angle"},
            ["1 and a half", "1 and a half of a right angle", "3 halves"],
            ["half a turn", "1 1 1 half"],
        ),
        ({"kind": "fraction", "answer": "1/2", "form": "fraction"}, ["2/4"], ["0.5"]),
        ({"kind": "fraction", "answer": "1/2", "form": "lowest"}, ["1/2"], ["2/4", "0.5"]),
        (
            {"kind": "fraction", "answer": "9/4", "form": "mixed"},
            ["2 1/4", {"whole": "2", "num": "1", "den": "4"}],
            ["9/4", "2.25", "1 5/4"],
        ),
        (
            {"kind": "fraction", "answer": "-25/4"},
            ["-6 1/4", "−6.25", {"whole": "-6", "num": "1", "den": "4"}],  # noqa: RUF001
            ["6 1/4", "-625", "- -6.25"],
        ),
        ({"answer": "1/4", "form": "as_percent_of_unit"}, ["25%", "25 %"], ["25", "0.25", "%"]),
        ({"answer": "1.3"}, ["1.30", "1.3"], ["1/3", "13", "1,3", "1.3 m"]),
        ({"answer": "10900"}, ["10 900", "10900"], ["10 90 0", "1 0900"]),
        ({"answer": "15.8"}, ["15.8"], ["15 8"]),
        ({"answer": "12.9"}, ["12.9"], ["12 9"]),
        ({"answer": "17.5"}, ["17.5"], ["17/5"]),
        ({"answer": "687.29"}, ["687.29"], ["68729"]),
        ({"answer": "1", "form": "decimal"}, ["1", "1.0"], ["10/10"]),
        ({"answer": "2/3", "approx": ["0.66", "0.67"]}, ["0.666"], ["0.6", "0.67", "2.3"]),
        ({"between": {"above": "-2", "below": "-1"}}, ["-1 1/2"], ["-2", "-1", "1.5"]),
        ({"between": [None, "-4"]}, ["-4.99"], ["-4"]),
        ({"between": ["-5", None]}, ["-4.99"], ["-5"]),
        ({"any_of": ["1800", "1810"]}, ["1800", "1810"], ["1803"]),
        ({"answer": "12", "tolerance": "0.5"}, ["12.5", "11.5"], ["12.6"]),
        (
            {
                "kind": "quantity",
                "dimension": "length",
                "unit": "cm",
                "answer": "2.5",
                "given": "2.5 cm",
                "form": "not_given",
                "unit_entry": "type",
            },
            ["2 1/2 cm", "25 mm", "2 cm 5 mm"],
            ["2.5 cm", "2.50cm", "2.5", "25 g", "25 mm 3", "5 mm 2 cm"],
        ),
        (
            {"kind": "quantity", "dimension": "length", "unit": "m", "answer": "2", "words": True},
            ["200 cm 0 mm", "2 metres", {"value": "200", "unit": "cm"}],
            ["2", "2 m 2 m"],
        ),
        (
            {"kind": "quantity", "dimension": "length", "unit": "cm", "answer": "50", "words": True},
            ["half a metre"],
            ["half a", "metre"],
        ),
        (
            {
                "kind": "quantity",
                "dimension": "money",
                "unit": "p",
                "answer": "452",
                "given": "452 p",
                "unit_entry": "type",
            },
            ["£4 52p", "£4.52", "4 pounds 52 pence"],
            ["452 p", "452p", "4.52"],
        ),
        (
            {"kind": "quantity", "dimension": "money", "unit": "£", "answer": "12", "unit_entry": "fixed"},
            ["12", "12.00", "£12", "1200 p", {"value": "12"}],
            ["12 m", "£12 00"],
        ),
        ({"kind": "quantity", "dimension": "length", "unit": "m", "answer": "15"}, ["15 m"], ["15.15 m"]),
        ({"kind": "quantity", "dimension": "area", "unit": "cm²", "answer": "4"}, ["4 sq cm", "400 mm2"], ["4 cm"]),
        ({"kind": "unit", "answer": "cm"}, ["cm", "centimetres"], ["m", "148", ""]),
        ({"kind": "unit", "answer": "ml"}, ["millilitre"], ["cl"]),
        ({"kind": "text", "answer": "D"}, ["d", " D "], ["P", "D P"]),
        (
            {"kind": "number_words", "answer": "951"},
            ["nine hundred and fifty one", "nine hundred and fifty-one"],
            ["nine hundred and fifty one thousand", "951"],
        ),
        (
            {"kind": "number_words", "answer": "1000"},
            ["one thousand", "a thousand"],
            ["one thousand and one", "not one thousand", "one thousand and"],
        ),
        ({"kind": "roman", "answer": "1638"}, ["MDCXXXVIII"], ["MDCXXXVII", "1638"]),
        ({"kind": "step", "answer": "+0.2"}, ["+0.2", "+1/5", "+ 2/10"], ["0.2", "-0.2", "×0.2"]),  # noqa: RUF001
        ({"kind": "step", "answer": "-0.3"}, ["−0.3"], ["+0.3"]),  # noqa: RUF001
        (
            {"kind": "expression", "answer": "269", "not_literal": True},
            ["2×100+6×10+9×1", "269 U", "2 H + 6 T + 9 U", "26 T 9 U", "270 - 1"],  # noqa: RUF001
            ["269", "2 6 9", "269 +", "+ 269"],
        ),
        (
            {"kind": "expression", "answer": "920", "expression_forms": ["place_value"]},
            ["92 T", "9 H 2 T"],
            ["900 + 20"],
        ),
    ],
)
def test_accept_and_reject(item: dict[str, Any], right: list[Any], wrong: list[Any]) -> None:
    table(item, right, wrong)


def test_sets_are_exact_in_any_order() -> None:
    q = screen({"kind": "set", "answer": ["1400", "10900"]})
    assert mark(q, {"members": ["10 900", "1400", ""]}).correct
    short = mark(q, {"members": ["1400"]})
    assert (short.reason, short.score) == ("incomplete", 0.5)
    more = mark(q, {"members": ["1400", "10900", "6150"]})
    assert (more.reason, more.score) == ("extra", 0.5)
    assert mark(q, {"members": ["1400", "1400"]}).reason == "extra"
    assert mark(q, {"members": ["1400 10900"]}).reason == "not_a_value"
    assert mark(q, {"members": [], "none": True}).reason == "incomplete"
    assert mark(q, {"members": []}).reason == "incomplete"
    empty = screen({"kind": "set", "answer": []})
    assert mark(empty, {"members": [], "none": True}).correct
    assert not mark(empty, {"members": ["3"]}).correct
    assert not mark(empty, {"members": ["3"], "none": True}).correct
    assert not mark(empty, {"members": []}).correct


def test_orderings_digits_and_groups() -> None:
    orders = screen({"kind": "set", "element": "sequence", "answer": ["1 3 2", "2 1 3", "2 3 1", "3 1 2", "3 2 1"]})
    assert mark(orders, {"members": ["132", "2 1 3", "2,3,1", "312", "321", ""]}).correct
    assert mark(orders, {"members": ["123", "132", "213", "231", "312", "321"]}).reason == "extra"
    assert mark(screen({"kind": "set", "element": "digits", "answer": ["012"]}), {"members": ["012"]}).correct
    groups = screen(
        {"kind": "set", "element": "group", "answer": [["A", "E"], ["B", "D"], ["C", "G"]]}, {"answer": "4.5"}
    )
    assert mark(groups, {"members": [["g", "c"], "D B", ["E", "A"]]}, "4 1/2").correct
    for members in ([["A", "E", "B", "D"], ["C", "G"]], [["A"], ["E"], ["B", "D"], ["C", "G"]], [["A", "E"]]):
        assert not mark(groups, {"members": members}, "4.5").correct
    assert not mark(groups, {"members": [["A", "E"], ["B", "D"], ["C", "G"]]}, "4").correct


def test_chains() -> None:
    q = screen(
        {
            "kind": "chain",
            "chain": [["1/5", "0.2"], ["3/5", "0.6"]],
            "forms": ["fraction", "decimal"],
            "printed": [["2/10"], ["6/10"]],
        }
    )
    assert check_value_entry(q, example_value_entry(q)).correct
    assert mark(q, {"rows": [["3/5", "0.6"], ["1/5", "0.20"]]}).correct
    assert mark(q, {"rows": [["3/5", "0.6"], ["3/5", "0.6"]]}).score == 0.5
    assert mark(q, {"rows": [["2/10", "0.2"], ["3/5", "0.6"]]}).reason == "extra"
    assert mark(q, {"rows": [["0.2", "0.2"], ["3/5", "0.6"]]}).reason == "extra"
    assert mark(q, {"rows": [["1/5", "4/20"], ["3/5", "0.6"]]}).reason == "wrong_form"
    assert mark(q, {"rows": [["1/5", "0.3"], ["3/5", "0.6"]]}).reason == "wrong_value"
    assert mark(q, {"rows": [["1/5", "0.2"]]}).reason == "incomplete"
    mixed = screen({"kind": "chain", "chain": [["1 24/100", "1.24"]]})
    assert not mark(mixed, {"rows": [["1 2/100", "1.24"]]}).correct


def test_relations_judge_together() -> None:
    free = {"free": True}
    split = screen(
        {**free, "answer": "3"},
        {**free, "answer": "3", "between": [None, "5"]},
        relations=[{"type": "sum", "items": ["a", "b"], "weights": ["5", "1"], "total": "18"}],
    )
    assert mark(split, "3", "3").correct
    assert not mark(split, "2", "8").correct  # sums, but the remainder is too big
    assert not mark(split, "3", "2").correct
    assert not mark(split, "3").correct
    pair = screen(
        {**free, "answer": "1"},
        {**free, "answer": "8/5"},
        relations=[{"type": "rule", "items": ["a", "b"], "plus": "3/5"}],
    )
    assert mark(pair, "2/5", "1").correct
    assert not mark(pair, "1", "2/5").correct
    same = screen({**free, "answer": "2"}, {**free, "answer": "2"}, relations=[{"type": "equal", "items": ["a", "b"]}])
    assert mark(same, "7", "7").correct
    assert not mark(same, "7", "8").correct
    threes = screen({**free, "answer": "6"}, relations=[{"type": "table_of", "items": ["a"], "of": 3}])
    assert mark(threes, "27").correct
    assert not mark(threes, "28").correct
    total = screen(
        {**free, "answer": "1"},
        {**free, "answer": "2"},
        {"answer": "3"},
        relations=[{"type": "sum", "items": ["a", "b"], "total_item": "c"}],
    )
    assert mark(total, "2", "1", "3").correct
    assert not mark(total, "2", "2", "3").correct


def test_no_number() -> None:
    q = screen({"kind": "none"}, {"answer": "0"})
    for entry in ({"none": True}, "-", "–", ""):  # noqa: RUF001
        assert mark(q, entry, "0").correct
    assert not mark(q, "0", "0").correct
    assert not mark(q, "", "").correct  # empty counts only once the rest is filled
    assert not mark(q, {"none": True}, {"none": True}).correct
    assert not mark(screen({"kind": "none"}), "").correct


def test_open_lists() -> None:
    back = screen(open_list={"rule": "steps", "start": "100", "steps": ["3", "-6"], "min": 2})
    assert check_value_entry(back, example_value_entry(back)).correct
    assert check_value_entry(back, {"items": [], "extra": ["103", "97", "100", "94", ""]}).correct
    assert check_value_entry(back, {"items": [], "extra": ["103", "98"]}).reason == "wrong_value"
    assert check_value_entry(back, {"items": [], "extra": ["103"]}).reason == "incomplete"
    assert check_value_entry(back, {"items": [], "extra": 4}).reason == "not_a_value"
    pairs = screen(
        open_list={
            "rule": "pairs",
            "total": "1",
            "dimension": "length",
            "unit": "m",
            "min": 2,
            "printed": [["50 cm", "50 cm"]],
        }
    )
    assert check_value_entry(pairs, example_value_entry(pairs)).correct

    def extra(*found: list[str]) -> str | None:
        return check_value_entry(pairs, {"items": [], "extra": list(found)}).reason

    assert extra(["30 cm", "70 cm"], ["half a metre", "500 mm"]) == "extra"
    assert extra(["30 cm", "70 cm"], ["70 cm", "300 mm"]) == "extra"
    assert extra(["30 cm", "60 cm"]) == "wrong_value"
    assert extra(["30 g", "70 cm"]) == "wrong_unit"
    assert extra(["30 cm"]) == "not_a_value"


def test_wrong_shape_of_response() -> None:
    q = screen(HALF)
    for response in (
        {},
        {"items": "x"},
        {"items": [1]},
        {"items": [{"id": "z"}]},
        {"items": [{"id": "a"}, {"id": "a"}]},
    ):
        assert check_value_entry(q, response).reason == "invalid_value", response
    assert mark(q, {"text": "1" * 500}).reason == "not_a_value"
    assert check_value_entry(q, {"items": []}).reason == "incomplete"


@pytest.mark.parametrize(
    "bad",
    [
        {"answer": "x"},
        {},
        {"answer": "1/3", "form": "decimal"},
        {"kind": "fraction", "answer": "1/2", "form": "not_given"},
        {"kind": "quantity", "answer": "1", "dimension": "length", "unit": "g"},
        {"kind": "set", "answer": "1"},
        {"kind": "set", "answer": ["1", "1.0"]},
        {"kind": "set", "answer": ["x"]},
        {"kind": "chain", "chain": [["1", "2"]]},
        {"kind": "none", "answer": "0"},
        {"answer": "1", "free": True},
        {"kind": "unit", "answer": "furlong"},
        {"answer": "1", "between": ["2", "1"]},
        {"answer": "1", "art": {"alt": "x"}},
    ],
)
def test_authoring_faults_are_refused(bad: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        screen(bad)


def build(q: ValueEntryParams | None = None, kind: str | None = None, seed: int = 1):
    gen = ValueEntryGenerator()
    params = ValueEntryGeneratorParams.model_validate({"spec": q, "kind": kind})
    step = Step(label="s", scaffolding="supported")
    return gen.generate(VerificationContext(), params, EmptyModel(), Wording(), step, random.Random(seed))  # noqa: S311


@pytest.mark.parametrize("kind", get_args(Kind))
def test_example_passes_for_every_kind(kind: str) -> None:
    gen = ValueEntryGenerator()
    for seed in range(20):
        built = build(kind=kind, seed=seed)
        q = ValueEntryParams.model_validate(built.key["question"])
        assert gen.check(built.key, gen.example(q)).correct
        assert gen.verify_round(built, built.key) == []
        samples = gen.sample_responses(built, built.key)
        assert not any(gen.check(built.key, r).correct for r in samples.invalid)
        assert all(gen.check(built.key, t.response).reason == t.misconception for t in samples.traps)
        json.dumps(built.stimulus)


def test_stimulus_gives_nothing_away() -> None:
    q = screen(
        {"kind": "fraction", "answer": "37/91", "label": "shaded", "art": {"picture": "p1", "alt": "a bar"}},
        {"kind": "set", "answer": ["4111", "4222", "4333"]},
        {"kind": "quantity", "dimension": "mass", "unit": "kg", "answer": "7919"},
        {"kind": "quantity", "dimension": "mass", "unit": "kg", "answer": "7919", "unit_entry": "type"},
        {"kind": "none"},
        {"kind": "chain", "chain": [["613/617", "1226/1234"]]},
        art={"scene": SCENE, "alt": "a circle"},
    )
    built = build(q)
    said = json.dumps(built.stimulus)
    for secret in ("37", "91", "4111", "4222", "7919", "613", '"kind": "none"', '"fraction"'):
        assert secret not in said.replace('"none_key"', ""), secret
    items = built.stimulus["items"]
    assert [i["kind"] for i in items] == ["number", "set", "quantity", "quantity", "number", "chain"]
    assert items[0]["none_key"]
    assert items[4]["none_key"]
    assert set(items[2]["units"]) == {"g", "kg"}
    assert "unit" not in items[2]
    assert "units" not in items[3]
    assert "members" not in items[1]
    assert ValueEntryGenerator().check(built.key, example_value_entry(q)).correct
    fixed = build(screen({"kind": "quantity", "dimension": "money", "unit": "£", "answer": "1", "unit_entry": "fixed"}))
    assert fixed.stimulus["items"][0]["unit"] == "£"
    listed = build(screen(open_list={"rule": "steps", "start": "1", "steps": ["1"], "label": "before"}))
    assert listed.stimulus["open_list"] == {"input": "numbers", "label": "before"}


def test_feedback_names_the_fault_not_the_answer() -> None:
    built = build(screen({"kind": "set", "answer": ["5", "7"]}, {"answer": "1.5"}))

    def say(*entries: dict[str, Any]) -> dict[str, Any]:
        rows = [{"id": chr(97 + n), **e} for n, e in enumerate(entries)]
        out = maths_feedback("value_entry", built.key, {"items": rows})
        assert out is not None
        return out

    assert say({"members": ["5"]}, {"text": "1.5"})["message"] == "Some are missing."
    assert say({"members": ["5", "9"]}, {"text": "1.5"})["message"] == "One does not fit."
    comma = say({"members": ["5", "7"]}, {"text": "1,5"})
    assert comma["message"].startswith("Use a point")
    assert comma["item_statuses"] == ["correct", "wrong"]
    assert comma["highlight"] == ["b"]
    assert say({"members": ["5", "7"]}, {"text": "1.5"})["message"] == "Well done."
    broken = maths_feedback("value_entry", built.key, {})
    assert broken is not None
    assert broken["message"] == "Try again."


@pytest.mark.parametrize(
    ("item", "right", "wrong"),
    [
        ({"answer": "2", "form": "lowest"}, ["2", {"whole": "2"}], ["4/2", "200%"]),
        ({"answer": "3", "form": "mixed"}, ["3"], ["6/2"]),
        ({"answer": "1/2", "form": "mixed"}, ["1/2"], ["0.5", "0 1/2 1"]),
        ({"answer": "-2"}, [{"whole": "-2", "num": "", "den": ""}], [{"whole": "x"}, {"num": "a", "den": "2"}]),
        ({"answer": "-1/2"}, [{"num": "-1", "den": "2"}], [{"whole": "a", "num": "1", "den": "2"}]),
        (
            {"answer": "3/4", "words": True},
            ["three out of four", "3 out of 4"],
            ["3 out of 0", "x out of 4", "many quarters", "and quarter", "1 and quarter and", "quarters"],
        ),
        ({"answer": "0.25", "form": "decimal"}, ["0.25"], ["1/4"]),
        (
            {"kind": "quantity", "dimension": "length", "unit": "cm", "answer": "1/2", "form": "fraction"},
            [{"num": "1", "den": "2", "unit": "cm"}],
            [{"num": "1", "den": "2"}, {"num": "1", "den": "2", "unit": "g"}],
        ),
        (
            {"kind": "quantity", "dimension": "length", "unit": "cm", "answer": "150", "form": "decimal"},
            ["1.5 m"],
            ["1 1/2 m"],
        ),
        (
            {"kind": "quantity", "dimension": "length", "unit": "cm", "answer": "3/2", "unit_entry": "fixed"},
            [{"num": "3", "den": "2"}],
            [{"value": "x"}, {"value": "1.5", "unit": "g"}],
        ),
        (
            {
                "kind": "quantity",
                "dimension": "length",
                "unit": "m",
                "answer": "1.5",
                "words": True,
                "unit_entry": "type",
            },
            ["1 and a half metres", "1 m and 50 cm"],
            ["a metre", "m"],
        ),
        ({"kind": "quantity", "dimension": "money", "unit": "£", "answer": "-1.5"}, ["-£1.50", "-1 £ 50 p"], ["£1.50"]),
        ({"kind": "number_words", "answer": "0"}, ["zero"], ["zero hundred", "hundred"]),
        ({"kind": "number_words", "answer": "212015"}, ["two hundred and twelve thousand and fifteen"], ["thousand"]),
        ({"kind": "expression", "answer": "6"}, ["2 x 3", "7 - 1", "6"], ["2 ×", "2 ? 4", "", "× 6", "2 + + 4"]),  # noqa: RUF001
        ({"kind": "step", "answer": "×3"}, ["x 3", "* 3"], ["x -3", "three"]),  # noqa: RUF001
    ],
)
def test_less_common_spellings(item: dict[str, Any], right: list[Any], wrong: list[Any]) -> None:
    table(item, right, wrong)


def test_every_kind_of_fault_in_lists_and_fields() -> None:
    assert check_value_entry(screen({"answer": "1"}), {"items": [{"id": "a", "none": True}]}).reason == "wrong_value"
    assert mark(screen({"kind": "none"}, {"answer": "0"}), {"none": True, "num": "1"}, "0").reason == "not_a_value"
    words = screen({"kind": "text", "answer": "x"})
    assert mark(words, "*").correct
    assert mark(words, "").reason == "incomplete"
    some = screen({"kind": "set", "answer": ["1"]})
    assert mark(some, {"members": "1"}).reason == "not_a_value"
    assert mark(some, {"members": ["1"], "none": True}).reason == "not_a_value"
    groups = screen({"kind": "set", "element": "group", "answer": [["A", "B"]]})
    for members in ([[]], [["A", "A"]], [7]):
        assert mark(groups, {"members": members}).reason == "not_a_value"
    orders = screen({"kind": "set", "element": "sequence", "answer": ["10 20"]})
    assert mark(orders, {"members": [" , "]}).reason == "not_a_value"
    digits = screen({"kind": "set", "element": "digits", "answer": ["12"]})
    assert mark(digits, {"members": ["1.2"]}).reason == "not_a_value"
    chain = screen({"kind": "chain", "chain": [["1", "2/2"]]})
    assert mark(chain, {}).reason == "incomplete"
    assert mark(chain, {"rows": [["1"]]}).reason == "incomplete"
    assert mark(chain, {"rows": [[{"num": "2", "den": "2"}, "1"]]}).correct
    percent = screen({"answer": "0.5", "form": "as_percent_of_unit"}, {"between": ["1", None]})
    assert check_value_entry(percent, example_value_entry(percent)).correct


@pytest.mark.parametrize(
    "bad",
    [
        {"between": ["1"]},
        {"between": {}},
        {"kind": "chain", "chain": [["1"]], "forms": ["any", "any"]},
        {"kind": "chain", "chain": [["1"]], "printed": [[], []]},
        {"between": ["0", "1"], "tolerance": "1"},
    ],
)
def test_more_authoring_faults(bad: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        screen(bad)


@pytest.mark.parametrize(
    "kw",
    [
        {"relations": [{"type": "sum", "items": ["a"]}]},
        {"relations": [{"type": "rule", "items": ["a"]}]},
        {"relations": [{"type": "table_of", "items": ["a"]}]},
        {"relations": [{"type": "equal", "items": ["a"], "weights": ["1", "1"]}]},
        {"relations": [{"type": "equal", "items": ["z"]}]},
        {"open_list": {"rule": "steps"}},
        {"open_list": {"rule": "pairs"}},
        {"open_list": {"rule": "pairs", "total": "0", "dimension": "length", "unit": "m"}},
    ],
)
def test_screen_authoring_faults(kw: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        screen({"answer": "1"}, **kw)


def test_screen_needs_something_and_only_numbers_relate() -> None:
    with pytest.raises(ValidationError):
        screen()
    with pytest.raises(ValidationError):
        screen({"kind": "text", "answer": "a"}, relations=[{"type": "equal", "items": ["a"]}])
    money = screen(open_list={"rule": "pairs", "total": "1", "dimension": "money", "unit": "£", "min": 1})
    assert check_value_entry(money, example_value_entry(money)).correct
    assert build(money).stimulus["open_list"] == {"input": "pairs"}
    assert ValueEntryGenerator().traps(money) == [({"items": [], "extra": []}, "incomplete")]


def test_a_later_piece_keeps_its_own_sign() -> None:
    assert parse_quantity("-1 m -50 cm").value == parse_quantity("-1 m 50 cm").value == -1500
    assert parse_quantity("1 m -50 cm").value == 500


def test_one_hundred_group_only() -> None:
    q = screen({"kind": "number_words", "answer": "200"})
    assert mark(q, "one hundred one hundred").reason == "not_a_value"
    assert mark(q, "two hundred").correct
    assert mark(screen({"kind": "number_words", "answer": "200200"}), "two hundred thousand two hundred").correct


def test_comma_hint_only_where_it_helps() -> None:
    built = build(screen({"answer": "1000"}, {"kind": "number_words", "answer": "105"}))

    def say(a: str, b: str) -> str:
        rows = [{"id": "a", "text": a}, {"id": "b", "text": b}]
        out = maths_feedback("value_entry", built.key, {"items": rows})
        assert out is not None
        return str(out["message"])

    words = "one hundred and five"
    assert say("1,000", words) == "Leave out the commas."
    assert say("1000,0", words).startswith("Use a point")
    assert "comma" not in say("1000", "one hundred, five")


def test_pound_chip_keeps_the_minus_first() -> None:
    q = screen({"kind": "quantity", "dimension": "money", "unit": "£", "answer": "-1.5"})
    assert mark(q, {"value": "-1.5", "unit": "£"}).correct
    assert mark(q, {"value": "-£1.5", "unit": "£"}).correct


@pytest.mark.parametrize(
    ("form", "answer", "right", "wrong"),
    [
        ("lowest", "1/2", "1/2 cm", "2/4 cm"),
        ("fraction", "1/2", "1/2 cm", "0.5 cm"),
        ("mixed", "3/2", "1 1/2 cm", "3/2 cm"),
        ("as_percent_of_unit", "1/2", "50% cm", "0.5 cm"),
    ],
)
def test_typed_quantities_are_held_to_the_form(form: str, answer: str, right: str, wrong: str) -> None:
    q = screen(
        {"kind": "quantity", "dimension": "length", "unit": "cm", "answer": answer, "form": form, "unit_entry": "type"}
    )
    assert mark(q, right).correct
    assert mark(q, wrong).reason == "wrong_form"


ANSWERABLE: list[dict[str, Any]] = [
    {"answer": "1/3", "form": "decimal", "tolerance": "0.01"},
    {"answer": "-2/3", "form": "decimal", "tolerance": "0.000000001"},
    {"kind": "quantity", "dimension": "length", "unit": "cm", "answer": "1/3", "form": "decimal", "tolerance": "0.01"},
    {"form": "decimal", "between": ["0.3333333333", "0.3333333334"]},
    {"form": "decimal", "answer": "1/3", "approx": ["0.333333333", "0.333333334"]},
    {"answer": "1/3", "form": "decimal", "approx": ["0.33", "0.34"]},
    {"between": ["0", "10"], "approx": ["5", "20"]},
    {"between": ["5", None], "approx": [None, "5.001"]},
    {"form": "decimal", "between": [None, "-2"]},
    {"answer": "1", "tolerance": "0.5", "between": ["1.2", None]},
    {"kind": "expression", "answer": "0.5", "expression_forms": ["place_value"]},
    {"kind": "expression", "answer": "1204.07", "expression_forms": ["place_value"]},
    {"kind": "expression", "answer": "0", "expression_forms": ["place_value"]},
    {"kind": "expression", "answer": "-1"},
    {"kind": "expression", "answer": "-12", "expression_forms": ["place_value"]},
    {"kind": "expression", "answer": "-3", "expression_forms": ["product"]},
]


@pytest.mark.parametrize("item", ANSWERABLE)
def test_answerable_items_have_an_example(item: dict[str, Any]) -> None:
    q = screen(item)
    assert check_value_entry(q, example_value_entry(q)).correct


def test_places_after_a_minus_are_all_taken_away() -> None:
    assert mark(screen({"kind": "expression", "answer": "88"}), "1 H - 1 T 2 U").correct


def test_example_pairs_do_not_repeat() -> None:
    q = screen(open_list={"rule": "pairs", "total": "1", "dimension": "length", "unit": "m", "min": 20})
    assert check_value_entry(q, example_value_entry(q)).correct


@pytest.mark.parametrize("answer", ["-21", "1.5", "1000000"])
def test_number_words_range_is_checked_at_load(answer: str) -> None:
    with pytest.raises(ValidationError, match="number_words"):
        screen({"kind": "number_words", "answer": answer})


def test_bad_printed_pair_is_an_authoring_error() -> None:
    with pytest.raises(ValidationError, match="not a quantity"):
        screen(open_list={"rule": "pairs", "total": "1", "dimension": "length", "unit": "m", "printed": [["x", "1 m"]]})


def test_generated_decimal_task_wants_a_decimal() -> None:
    built = build(kind="number")
    assert built.key["question"]["items"][0]["form"] == "decimal"


def test_stray_keys_do_not_complete_a_no_number_field() -> None:
    q = screen({"kind": "none"}, {"kind": "none"})
    rows = [{"id": "a", "members": ["1"], "rows": [["1"]]}, {"id": "b", "members": ["1"]}]
    assert check_value_entry(q, {"items": rows}).score == 0.0
    beside = screen({"kind": "none"}, {"kind": "set", "answer": ["1"]})
    assert mark(beside, "", {"members": ["1"]}).correct
    assert not mark(beside, "", {"members": [" "]}).correct
    assert not mark(beside, "", {"text": "1"}).correct


def test_authored_screen_passes_the_publish_sweep() -> None:
    spec = {"prompt": "Half of 8?", "items": [{"id": "a", "answer": "4"}]}
    template = _template(
        "authored",
        "strata.maths.value_entry",
        (Step(label="one", scaffolding="supported"),),
        base_params={"spec": spec},
    )
    report = verify_template(template, _registry(), _ctx(), mode="publish", seeds=100)
    assert report.ok, report.issues
