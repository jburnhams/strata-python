"""What the audit added: feedback walks, per-item marks and the questions that had no way to be asked."""

# ruff: noqa: S311, RUF001
# Seeded randomness for tests.

from __future__ import annotations

import datetime as dt
import itertools
import random

import pytest
from pydantic import ValidationError

from strata_python.maths import calendar_days as cal
from strata_python.maths import comparison_count as cc
from strata_python.maths import equation_from_picture as eq
from strata_python.maths import inequality_set as ineq
from strata_python.maths import position_ordinal as po


def _walk(p: cal.CalendarDaysParams) -> object:
    return cal._stimulus(p, "q").get("walk")  # pyright: ignore[reportPrivateUsage]


def test_weekend_days_are_a_set_in_any_order() -> None:
    p = cal.CalendarDaysParams(op="weekday_nth", ask="weekend")
    assert cal.expected_answer(p) == ["Saturday", "Sunday"]
    assert cal.check_calendar(p, {"answer": ["sunday", "Saturday"]}).correct
    assert cal.check_calendar(p, {"answer": ["Sunday"]}).reason == "missing"
    assert cal.check_calendar(p, {"answer": ["Friday", "Saturday", "Sunday"]}).reason == "extra"
    assert cal.check_calendar(p, {"answer": ["Sunday", "Sunday"]}).reason == "invalid_value"


def test_february_is_the_year_on_screen() -> None:
    p = cal.CalendarDaysParams(op="month_facts", ask="days_in_february", show="year")
    assert not cal.check_calendar(p, {"answer": 29}).correct  # 2018 is drawn
    hidden = cal.CalendarDaysParams(op="month_facts", ask="days_in_february")
    assert cal.check_calendar(hidden, {"answer": 29}).correct


def test_walks_start_where_the_question_does() -> None:
    thursday = cal.CalendarDaysParams(op="relative", today=dt.date(2018, 5, 17), offset=-2, show="wheel")
    assert _walk(thursday) == {"unit": "day", "from": 3, "by": -2}
    assert _walk(cal.CalendarDaysParams(op="month_ordinal", n=4)) == {"unit": "month", "from": 0, "by": 3}
    months = cal.CalendarDaysParams(op="span", ask="months", date=dt.date(2018, 1, 1), end=dt.date(2018, 6, 1))
    assert _walk(months) == {"unit": "month", "from": 0, "by": 5}


def test_lengths_too_close_to_see_are_refused() -> None:
    items = [
        {"id": "a", "label": "a", "magnitude": {"length": 50}},
        {"id": "b", "label": "b", "magnitude": {"length": 55}},
    ]
    with pytest.raises(ValidationError, match="20%"):
        cc.ComparisonCountParams.model_validate(
            {"items": items, "ask": {"op": "extreme", "dimension": "length", "direction": "most"}}
        )


def test_same_length_usually_has_somebody() -> None:
    found = 0
    for seed in range(200):
        q = cc.generate_comparison_count(random.Random(seed), "relative")
        if q.ask.direction == "same" and cc.example_comparison_count(q)["ids"]:
            found += 1
    assert found > 20


def test_names_are_drawn_only_when_the_question_uses_them() -> None:
    gen = po.PositionOrdinalGenerator()
    items = [{"id": "a", "name": "Item A", "col": 0}, {"id": "b", "name": "Item B", "col": 1}]
    nth = po.PositionOrdinalParams.model_validate(
        {"layout": "line", "items": items, "ask": {"op": "nth", "from": "left", "n": 1}}
    )
    who = po.PositionOrdinalParams.model_validate(
        {"layout": "line", "items": items, "ask": {"op": "beside", "ref": "a"}}
    )
    assert [i["name"] for i in gen.stimulus(nth, random.Random(0))["items"]] == ["", ""]
    assert [i["name"] for i in gen.stimulus(who, random.Random(0))["items"]] == ["Item A", "Item B"]
    assert gen.stimulus(nth, random.Random(0))["ask"]["from"] == "left"


def test_one_line_take_away_of_several_groups() -> None:
    p = eq.EquationPictureParams.model_validate(
        {
            "mode": "open",
            "scene": [{"id": i, "kind": "apple", "count": n} for i, n in zip("abcd", (5, 4, 3, 6), strict=True)],
            "partitions": [[["a", "b"], ["c", "d"]]],
            "slots": [{"template": ["_"]}],
        }
    )
    assert eq.accepts(p, {"sentences": [["18", "−", "5", "−", "4", "−", "3", "=", "6"]]})
    assert not eq.accepts(p, {"sentences": [["18", "−", "5", "−", "4", "−", "2", "=", "7"]]})


def test_item_feedback_marks_each_statement_and_slot() -> None:
    p = ineq.InequalitySetParams(
        mode="any",
        vars={"a": ineq.VarSpec(max=10)},
        constraints=(ineq.Constraint(left="a", op="<", right=5), ineq.Constraint(left="a", op=">", right=2)),
    )
    marks = ineq.InequalitySetGenerator().item_feedback({"params": p.model_dump(mode="json")}, {"values": {"a": 1}})
    assert marks.statuses == ("correct", "wrong")
    pic = eq.EquationPictureParams.model_validate(
        {
            "mode": "fixed",
            "scene": [{"id": "r", "kind": "ball", "count": 2}, {"id": "b", "kind": "ball", "count": 3}],
            "partitions": [[["r"], ["b"]]],
            "slots": [{"template": ["_", "+", "_", "=", "_"]}],
        }
    )
    marks = eq.EquationFromPictureGenerator().item_feedback(
        {"item": pic.model_dump(mode="json")}, {"sentences": [["4", "+", "1", "=", "5"]]}
    )
    assert marks.statuses == ("wrong",)
    assert marks.messages == ("Which things in the picture is that?",)


def test_exhaustive_search_agrees_with_the_checker() -> None:
    """Spec acceptance check: up to three unknowns over 0..10."""
    for seed in range(40):
        p = ineq._random_any(random.Random(seed))  # pyright: ignore[reportPrivateUsage]
        names = list(p.vars)
        if len(names) > 3:
            continue
        solutions = [
            env
            for values in itertools.product(range(11), repeat=len(names))
            if (env := dict(zip(names, values, strict=True)))
            and all(
                ineq._holds(c, ineq._value(c.left, env), ineq._value(c.right, env))  # pyright: ignore[reportPrivateUsage]
                for c in p.constraints
            )
        ]
        assert solutions
        assert ineq.solve(p) == solutions[0]
        for values in itertools.product(range(11), repeat=len(names)):
            env = dict(zip(names, values, strict=True))
            assert ineq.grade_inequality(p, {"values": env}).verdict.correct == (env in solutions)


def test_every_equation_example_is_accepted_over_100_seeds() -> None:
    modes: set[str] = set()
    for seed in range(100):
        rng = random.Random(seed)
        item = eq._make(rng.choice(("fixed", "family", "open", "change")), 20, rng)  # pyright: ignore[reportPrivateUsage]
        modes.add(item.mode)
        assert eq.accepts(item, eq.example(item)), seed
    assert len(modes) == 4


@pytest.mark.parametrize("op", ["span", "days_left"])
def test_day_counts_are_walked_between_the_stated_dates(op: str) -> None:
    for seed in range(30):
        p = cal._random_params(random.Random(seed), op)  # pyright: ignore[reportPrivateUsage, reportArgumentType]
        walk = _walk(p)
        assert isinstance(walk, dict)
        assert set(walk) >= {"unit", "after", "upto", "inclusive"}
