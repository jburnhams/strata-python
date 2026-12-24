"""Rubric marker rules for number properties, grown rows, whole-table rules and exact phrases."""

from __future__ import annotations

import random
from typing import Any

import pytest
from pydantic import ValidationError

from strata_python.maths.rubric_marker import RubricMarkerGenerator, RubricMarkerParams
from strata_python.rubric import RubricParams, example_rows, mark, stimulus
from strata_python.templates.model import EmptyModel, Step, VerificationContext, Wording

TIMES, DIVIDE = "\u00d7", "\u00f7"


def _slot(name: str, kind: str = "int", **extra: Any) -> dict[str, Any]:
    return {"id": name, "type": kind, **extra}


def _q(slots: list[dict[str, Any]], *constraints: dict[str, Any], **extra: Any) -> RubricParams:
    data = {"prompt": "Q", "mode": "constraint", "input": "slots", "slots": slots, "constraints": list(constraints)}
    return RubricParams.model_validate({**data, **extra})


def _status(p: RubricParams, *rows: dict[str, Any]) -> str:
    return mark(p, {"rows": list(rows)}).status


@pytest.mark.parametrize(
    ("rule", "good", "bad"),
    [
        ({"remainder": ["a"], "by": 3, "is": 1}, 301, 300),
        ({"multiple": ["a"], "of": 8}, 112, 101),
        ({"not": {"multiple": ["a"], "of": 5}}, 70_001, 40),
        ({"divides": ["a"], "into": 60}, 15, 0),
        ({"square": ["a"]}, 1_000_000, 50),
        ({"rounded": ["a"], "of": 832, "to": [10]}, 830, 832),
        ({"rounded": ["a"], "of": 832}, 800, 0),
    ],
)
def test_number_properties(rule: dict[str, Any], good: int, bad: int) -> None:
    p = _q([_slot("a")], rule)
    assert _status(p, {"a": good}) == "correct"
    assert _status(p, {"a": bad}) == "incorrect"
    assert _status(p, {"a": "x"}) == "incorrect"
    assert mark(p, {"rows": [{"a": bad}]}).feedback


def test_properties_between_slots() -> None:
    p = _q([_slot("a"), _slot("b")], {"multiple": ["b"], "of": "a"}, {"divides": ["a"], "into": "b"})
    assert _status(p, {"a": 12, "b": 36}) == "correct"
    assert _status(p, {"a": 12, "b": 35}) == "incorrect"
    assert _status(p, {"a": 0, "b": 0}) == "incorrect"
    rounding = _q([_slot("a"), _slot("r")], {"rounded": ["r"], "of": "a", "to": [100]})
    assert _status(rounding, {"a": 543, "r": 500}) == "correct"
    assert _status(rounding, {"r": 500}) == "incorrect"


def test_times_divide_and_excluded_rows() -> None:
    p = _q(
        [_slot("a"), _slot("b"), _slot("c")],
        {"relation": ["a", "+", 3, "=", "b", TIMES, 3, "=", "c", "-", 3]},
        {"exclude": ["a"], "rows": [[0], [15]]},
    )
    assert _status(p, {"a": 33, "b": 12, "c": 39}) == "correct"
    assert mark(p, {"rows": [{"a": 15, "b": 6, "c": 21}]}).feedback.startswith("That one is already there")
    share = _q([_slot("a"), _slot("b")], {"relation": ["a", DIVIDE, 2, "=", "b"]})
    assert _status(share, {"a": 12, "b": 6}) == "correct"
    assert _status(share, {"a": 13, "b": 6}) == "incorrect"
    pair = _q([_slot("a"), _slot("b")], {"exclude": ["a", "b"], "rows": [[10, 5]], "unordered": True})
    assert _status(pair, {"a": 5, "b": 10}) == "incorrect"


def test_true_and_false_statements() -> None:
    slots = [_slot("a"), _slot("s", "sign"), _slot("b")]
    true = _q(slots, {"relation": ["a", "s", "b"]})
    false = _q(slots, {"not": {"relation": ["a", "s", "b"]}})
    assert _status(true, {"a": 9, "s": ">", "b": 8}) == "correct"
    assert _status(true, {"a": 8, "s": ">", "b": 9}) == "incorrect"
    assert _status(false, {"a": 8, "s": ">", "b": 9}) == "correct"
    assert _status(false, {"a": 8, "b": 9}) == "incorrect"
    assert example_rows(false) is not None


def test_members_hide_their_number() -> None:
    p = _q(
        [_slot("a"), _slot("b"), _slot("c", "word")],
        {"members": ["a", "b", "c"], "rows": [[3, 4, "none"], [2, 6, 7]], "unordered": True},
        open_rows=True,
    )
    one, two = {"a": 4, "b": 3, "c": "none"}, {"a": 2, "b": 6, "c": "7"}
    assert _status(p, two, one) == "correct"
    assert mark(p, {"rows": [one]}).feedback.startswith("1 are right")
    assert _status(p, one, two, two) == "partial"
    assert _status(p, {"a": 1, "b": 1, "c": "1"}) == "incorrect"
    sent = stimulus(p)
    assert sent["add_rows"] is True
    assert "rows" not in sent
    assert example_rows(p) is not None
    with pytest.raises(ValidationError, match="open_rows"):
        _q([_slot("a")], {"members": ["a"], "rows": [[1]]})


def test_open_predicate_set() -> None:
    p = _q(
        [_slot("a")],
        {"remainder": ["a"], "by": 4, "is": 1},
        {"distinct": ["a"]},
        {"filled": {"min": 3}},
        open_rows=True,
    )
    assert _status(p, {"a": 1}, {"a": 5}, {"a": 401}) == "correct"
    assert _status(p, {"a": 1}, {"a": 5}) == "partial"
    assert _status(p, {"a": 1}, {"a": 5}, {"a": 5}) == "partial"


def test_varied_results() -> None:
    p = _q(
        [_slot("s", "op"), _slot("t", "op"), _slot("r", min=-100, max=100)],
        {"relation": [40, "s", 30, "t", 20, "=", "r"]},
        {"varied": ["r"], "min": 3},
        open_rows=True,
    )
    rows = [{"s": "+", "t": "+", "r": 90}, {"s": "+", "t": "-", "r": 50}, {"s": "-", "t": "+", "r": 30}]
    assert _status(p, *rows) == "correct"
    assert _status(p, rows[0], rows[1], rows[1]) != "correct"
    # A wrong sum is not a third result.
    assert _status(p, rows[0], rows[1], {"s": "-", "t": "-", "r": 7}) == "partial"
    assert example_rows(p) is not None


def test_one_rule_for_every_row() -> None:
    double = [{"relation": ["a", TIMES, 2, "=", "b"]}]
    more = [{"relation": ["a", "+", 3, "=", "b"]}]
    p = _q([_slot("a", rows=2), _slot("b", rows=2)], {"one_rule": [double, more]})
    assert _status(p, {"a": 4, "b": 8}, {"a": 5, "b": 10}) == "correct"
    assert _status(p, {"a": 4, "b": 8}, {"a": 5, "b": 8}) == "partial"
    assert example_rows(p) is not None


def test_code_and_roman_words() -> None:
    code = _q(
        [_slot("m", "word"), _slot("d", "word")],
        {"encodes": ["m", "d"], "key": {"a": "0", "t": "9", "e": "2"}},
        solution=[{"m": "tea", "d": "920"}],
    )
    assert _status(code, {"m": "a tea", "d": "0 920"}) == "correct"
    assert _status(code, {"m": "tea", "d": "921"}) == "incorrect"
    assert _status(code, {"m": "zoo", "d": "1"}) == "incorrect"
    roman = _q([_slot("n", "word"), _slot("v")], {"roman": ["n", "v"]}, open_rows=True)
    assert _status(roman, {"n": "xiv", "v": 14}) == "correct"
    assert _status(roman, {"n": "XIV", "v": 16}) == "incorrect"
    assert _status(roman, {"n": "IIII", "v": 4}) == "incorrect"


def test_ages_either_way_with_who_is_older() -> None:
    ids = ["y1", "m1", "y2", "m2", "dy", "dm"]
    p = _q(
        [*(_slot(i, max=99) for i in ids), _slot("who", "word", choices=["me", "friend", "same"])],
        {
            "difference": {"a": ["y1", "m1"], "b": ["y2", "m2"], "is": ["dy", "dm"]},
            "either": True,
            "older": "who",
            "names": ["me", "friend", "same"],
        },
        private=True,
        solution=[{"y1": 6, "m1": 2, "y2": 5, "m2": 11, "dy": 0, "dm": 3, "who": "me"}],
    )
    row = {"y1": 5, "m1": 11, "y2": 6, "m2": 2, "dy": 0, "dm": 3, "who": "friend"}
    assert _status(p, row) == "correct"
    assert _status(p, {**row, "who": "me"}) == "incorrect"
    assert _status(p, {**row, "who": "you"}) == "incorrect"
    assert stimulus(p)["slots"][-1]["choices"] == ["me", "friend", "same"]


def test_exact_whole_answer() -> None:
    p = RubricParams.model_validate({"prompt": "Q" * 300, "mode": "exact", "forms": ["+2.3", "add 2.3"]})
    for text in ("+2.3", "Add  2.3.", "+2.3 "):
        assert mark(p, {"text": text}).status == "correct"
    for text in ("2.3", "-2.3", "+2,3", "not +2.3", "+2.3 or -2.3"):
        assert mark(p, {"text": text}).status == "incorrect"
    assert mark(p, {"text": "1", "attempt": 2}).feedback.endswith("+2.3")
    assert "+" in stimulus(p)["keys"]
    assert "forms" not in stimulus(p)


@pytest.mark.parametrize(
    "data",
    [
        {"mode": "exact"},
        {"mode": "open", "forms": ["a"]},
        {"mode": "open", "input": "slots", "slots": [_slot("a", choices=["x", "y"])]},
        {"mode": "open", "open_rows": True},
        {"mode": "open", "solution": [{"a": 1}]},
    ],
)
def test_bad_params(data: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        RubricParams.model_validate({"prompt": "Q", **data})


@pytest.mark.parametrize(
    "rule",
    [
        {"remainder": ["a"], "by": 3, "is": 3},
        {"multiple": ["a"], "of": 0},
        {"rounded": ["a"], "of": 5, "to": [7]},
        {"not": {"filled": {"min": 1}}},
        {"exclude": ["a"], "rows": [[1, 2]]},
        {"varied": ["a"], "min": 1},
        {"one_rule": [[{"square": ["a"]}]]},
        {"roman": ["a", "a"]},
        {"encodes": ["a", "a"], "key": {}},
        {"square": ["a"], "of": 1},
    ],
)
def test_bad_rules(rule: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        _q([_slot("a")], rule)


def test_wrong_solution_is_refused() -> None:
    with pytest.raises(ValidationError, match="solution"):
        _q([_slot("a")], {"square": ["a"]}, solution=[{"a": 50}])


@pytest.mark.parametrize(
    "rubric",
    [
        {"mode": "exact", "forms": ["all sides are equal"]},
        {
            "mode": "constraint",
            "input": "slots",
            "open_rows": True,
            "slots": [_slot("a", "word")],
            "constraints": [{"members": ["a"], "rows": [["g"], ["kg"]]}],
        },
        {
            "mode": "constraint",
            "input": "slots",
            "slots": [_slot("a")],
            "constraints": [{"square": ["a"]}, {"relation": ["a", ">", 1000]}],
            "solution": [{"a": 1024}],
        },
    ],
)
def test_family_round(rubric: dict[str, Any]) -> None:
    generator = RubricMarkerGenerator()
    params = RubricMarkerParams.model_validate({"rubric": {"prompt": "Q", **rubric}})
    built = generator.generate(
        VerificationContext(), params, EmptyModel(), Wording(),
        Step(label="s", scaffolding="independent"), random.Random(1),  # noqa: S311
    )  # fmt: skip
    samples = generator.sample_responses(built, built.key)
    assert samples.valid
    assert all(generator.check(built.key, s).correct for s in samples.valid)
    assert generator.verify_round(built, built.key) == []


@pytest.mark.parametrize(
    "extra",
    [
        {"older": "who"},
        {"older": "who", "names": ["me", "friend"]},
        {"older": "nobody", "names": ["me", "friend", "same"]},
        {"older": ["who"], "names": ["me", "friend", "same"]},
        {"older": "y", "names": ["me", "friend", "same"]},
        {"names": ["me", "friend", "same"]},
        {"either": "yes"},
    ],
)
def test_bad_difference_modifiers(extra: dict[str, Any]) -> None:
    difference = {"a": ["y", "m"], "b": ["y", "m"], "is": ["y", "m"]}
    with pytest.raises(ValidationError):
        _q([_slot("y"), _slot("m"), _slot("who", "word")], {"difference": difference, **extra})


def test_code_key_case() -> None:
    p = _q([_slot("m", "word"), _slot("d", "word")], {"encodes": ["m", "d"], "key": {"A": "X"}}, open_rows=True)
    assert _status(p, {"m": "a", "d": "x"}) == "correct"
    with pytest.raises(ValidationError):
        _q([_slot("m", "word"), _slot("d", "word")], {"encodes": ["m", "d"], "key": {"a": "1", "A": "2"}})


@pytest.mark.parametrize(
    ("rule", "row"),
    [
        ({"multiple": ["b"], "of": "a"}, {"b": 10}),
        ({"divides": ["b"], "into": "a"}, {"b": 10}),
        ({"rounded": ["b"], "of": "a"}, {"b": 10}),
        ({"difference": {"a": ["a", "b"], "b": ["c", "d"], "is": ["e", "f"]}}, {"a": 5, "b": 1}),
    ],
)
def test_a_blank_does_not_break_a_rule(rule: dict[str, Any], row: dict[str, Any]) -> None:
    p = _q([_slot(i) for i in "abcdef"], {"not": rule})
    assert _status(p, row) == "incorrect"


def test_example_keeps_one_rule_with_extremes() -> None:
    p = _q(
        [_slot("a", rows=2), _slot("b", rows=2)],
        {"one_rule": [[{"relation": ["a", "\u00d7", 2, "=", "b"]}], [{"relation": ["a", "+", 3, "=", "b"]}]]},
        {"extremes": ["a", "b"]},
    )
    rows = example_rows(p)
    assert rows is not None
    assert _status(p, *rows) == "correct"


@pytest.mark.parametrize("distinct", [False, True])
def test_varied_example_looks_past_the_first_rows(distinct: bool) -> None:
    rules: list[dict[str, Any]] = [{"relation": ["a", "+", "b", "=", "r"]}, {"varied": ["r"], "min": 4}]
    if distinct:
        rules.append({"distinct": ["a"]})
    p = _q([_slot("a"), _slot("b"), _slot("r", max=40), _slot("c", max=10)], *rules, open_rows=True)
    rows = example_rows(p)
    assert rows is not None
    assert len(rows) == 4
    assert _status(p, *rows) == "correct"


@pytest.mark.parametrize("rule", [{"roman": 3}, {"roman": "nv"}, {"roman": None}, {"not": 3}])
def test_wrongly_typed_rules(rule: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        _q([_slot("n", "word"), _slot("v")], rule)


def test_rounding_to_a_stated_place_may_give_nought() -> None:
    p = _q([_slot("a")], {"rounded": ["a"], "of": 3, "to": [10]})
    assert _status(p, {"a": 0}) == "correct"
