"""`strata.maths.calendar_days@1`: worked examples, calendar wraps, open questions and a seed sweep."""

# ruff: noqa: S311
from __future__ import annotations

import calendar
import datetime as dt
import random
from typing import Any, get_args

import pytest
from pydantic import ValidationError

from strata_python.maths.calendar_days import (
    MONTHS,
    WEEKDAYS,
    CalendarDaysGenerator,
    CalendarDaysGeneratorParams,
    CalendarDaysParams,
    Op,
    check_calendar,
    expected_answer,
    month_span,
    redact,
    resolve_today,
)
from strata_python.templates.model import EmptyModel, Step, VerificationContext, Wording

GEN = CalendarDaysGenerator()


def P(**kw: Any) -> CalendarDaysParams:
    return CalendarDaysParams.model_validate(kw)


def _build(params: CalendarDaysGeneratorParams, seed: int) -> Any:
    return GEN.generate(
        VerificationContext(), params, EmptyModel(), Wording(), Step(label="s", scaffolding="independent"),
        random.Random(seed),
    )  # fmt: skip


def _ok(p: CalendarDaysParams, answer: object) -> bool:
    return check_calendar(p, {"answer": answer}).correct


def test_worked_example_relative() -> None:
    p = P(op="relative", today="2018-05-17", offset=-2, show="wheel")
    assert _ok(p, "Tuesday")
    assert _ok(p, "tuesday")
    assert check_calendar(p, {"answer": "Saturday"}).reason == "wrong_direction"
    assert check_calendar(p, {"answer": "Tusday"}).reason == "invalid_value"


def test_worked_example_span() -> None:
    p = P(op="span", date="2018-06-03", end="2018-06-08", show="month")
    assert _ok(p, 4)
    assert check_calendar(p, {"answer": 6}).reason == "counted_ends"
    assert check_calendar(p, {"answer": 5}).reason == "counted_one_end"
    assert not _ok(p, True)


def test_month_spans() -> None:
    assert month_span(dt.date(2018, 1, 1), dt.date(2018, 6, 1)) == 5
    assert month_span(dt.date(2018, 9, 1), dt.date(2018, 12, 31)) == 4
    assert month_span(dt.date(2018, 11, 1), dt.date(2019, 2, 28)) == 4
    assert _ok(P(op="span", ask="months", date="2018-01-01", end="2018-06-01"), 5)


def test_2018_calendar_and_wraps() -> None:
    assert dt.date(2018, 5, 17).weekday() == WEEKDAYS.index("Thursday")
    assert _ok(P(op="relative", today="2024-12-31", offset=1), "Wednesday")
    assert _ok(P(op="relative", today="2025-01-01", offset=-2), "Monday")
    assert _ok(P(op="relative", today="2018-05-20", offset=1), "Monday")
    leap = P(op="month_facts", ask="days_in_february", year=2024)
    assert _ok(leap, 29)
    assert not _ok(leap, 28)
    unknown = P(op="month_facts", ask="days_in_february")
    assert _ok(unknown, 28)
    assert _ok(unknown, 29)


def test_params_give_same_answer_on_any_day() -> None:
    p = P(op="relative", today="2030-02-28", offset=1)
    assert expected_answer(p) == "Friday"


def test_read_date_and_numeric() -> None:
    p = P(op="read_date", date="2018-05-17", show="month")
    good = {"date": {"day": 17, "month": 5, "year": 2018}, "weekday": "Thursday"}
    assert _ok(p, good)
    assert check_calendar(p, {"answer": {**good, "weekday": "Friday"}}).reason == "wrong_weekday"
    assert check_calendar(p, {"answer": {**good, "date": {"day": 18, "month": 5, "year": 2018}}}).score == 0.5
    n = P(op="numeric_date", date="2018-05-07")
    assert check_calendar(n, {"answer": {"day": 5, "month": 7, "year": 2018}}).reason == "day_month_swapped"


def test_sets_seasons_lengths_order_and_convert() -> None:
    j = P(op="month_facts", ask="starting_with", letter="J")
    assert _ok(j, [7, 1, 6])
    assert check_calendar(j, {"answer": [1, 6]}).reason == "missing"
    assert not _ok(j, [1, 1, 6, 7])
    s = P(op="season_of")
    seasons = {"winter": [2, 1, 12], "spring": [3, 4, 5], "summer": [6, 7, 8], "autumn": [9, 10, 11]}
    assert _ok(s, seasons)
    assert check_calendar(s, {"answer": {**seasons, "winter": [1, 2], "autumn": [9, 10, 11, 12]}}).reason == (
        "season_boundary"
    )
    assert check_calendar(P(op="season_of", n=12), {"answer": "autumn"}).reason == "season_boundary"
    g = P(op="group_by_length", year=2018)
    lengths = {"31": [1, 3, 5, 7, 8, 10, 12], "30": [4, 6, 9, 11], "shortest": {"days": 28, "months": [2]}}
    assert _ok(g, lengths)
    assert check_calendar(g, {"answer": {**lengths, "30": [4]}}).score == pytest.approx(2 / 3)
    o = P(op="order", items=["Wednesday", "Monday", "Tuesday"])
    assert _ok(o, ["Monday", "tuesday", "Wednesday"])
    assert check_calendar(o, {"answer": ["Wednesday", "Tuesday", "Monday"]}).reason == "reversed"
    assert _ok(P(op="convert", unit="years", n=2), 24)
    assert check_calendar(P(op="convert", unit="months", n=24), {"answer": 24}).reason == "not_converted"
    assert _ok(P(op="month_ordinal", n=3), "March")
    assert check_calendar(P(op="month_ordinal", n=3, ask="number"), {"answer": 4}).reason == "off_by_one"
    assert check_calendar(P(op="weekday_nth", n=1), {"answer": "Sunday"}).reason == "sunday_first"
    assert _ok(P(op="days_left", today="2018-06-10", end="2018-06-24"), 14)


@pytest.mark.parametrize("own", ["birth_month", "favourite", "school_term"])
def test_open_never_wrong_and_not_stored(own: str) -> None:
    p = P(op="own_month", own=own)
    for answer in [*MONTHS, 1, 12]:
        v = check_calendar(p, {"answer": answer})
        assert v.reason == "answered"
    stored = redact(p, {"answer": "March", "events": [{"value": "March"}]})
    assert "March" not in str(stored)
    assert check_calendar(p, {"answer": 13}).reason == "invalid_value"


def test_christmas_is_keyed() -> None:
    assert _ok(P(op="own_month", own="christmas"), "December")


@pytest.mark.parametrize(
    "bad",
    [
        {"op": "relative", "today": "2018-01-01"},
        {"op": "relative", "today": "2018-01-01", "offset": 0},
        {"op": "relative", "today": "1999-01-01", "offset": 1},
        {"op": "span", "date": "2018-02-02", "end": "2018-01-01"},
        {"op": "weekday_nth", "n": 8},
        {"op": "month_facts", "ask": "starting_with", "letter": "Z"},
        {"op": "order", "items": ["Monday", "March"]},
        {"op": "convert", "unit": "months", "n": 7},
    ],
)
def test_bad_params(bad: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        P(**bad)


HOSTILE: list[object] = [None, True, -1, 10**30, float("nan"), "x" * 10_000, [], {}, [None], {"date": 1}, [1] * 99]


@pytest.mark.parametrize("op", get_args(Op))
def test_seed_sweep(op: Op) -> None:
    params = CalendarDaysGeneratorParams(op=op)
    for seed in range(150):
        built = _build(params, seed)
        assert _build(params, seed) == built
        assert GEN.verify_round(built, built.key) == []
        samples = GEN.sample_responses(built, built.key)
        for ok in samples.valid:
            assert GEN.check(built.key, ok).correct, (op, seed, ok)
        for bad in samples.invalid:
            assert not GEN.check(built.key, bad).correct
        for trap in samples.traps:
            assert GEN.check(built.key, trap.response).reason == trap.misconception
    built = _build(params, 0)
    for value in HOSTILE:
        assert not GEN.check(built.key, {"answer": value}).correct


def test_random_op_and_stimulus() -> None:
    for seed in range(100):
        built = _build(CalendarDaysGeneratorParams(), seed)
        assert built.stimulus["kind"] == "calendar_days"
        cal = built.stimulus["calendar"]
        if cal:
            for mark in cal["marks"]:
                dt.date.fromisoformat(mark)
    assert calendar.monthrange(2018, 2)[1] == 28


# ------------------------------------------------- clock-and-calendar


def test_weekday_of_a_named_date_is_not_marked() -> None:
    p = P(op="weekday_of", date="2018-06-03", show="year")
    assert _ok(p, "Sunday")
    assert check_calendar(p, {"answer": "Monday"}).reason == "off_by_one"
    built = _build(CalendarDaysGeneratorParams(question=p), 0)
    assert built.stimulus["calendar"] == {"view": "year", "year": 2018, "marks": []}
    assert built.stimulus["prompt"] == "What day of the week is 3 June?"


def test_weekday_count() -> None:
    p = P(op="weekday_count", year=2018, n=1, weekday="Monday")
    assert _ok(p, 5)
    assert check_calendar(p, {"answer": 4}).reason == "off_by_one"
    assert _ok(P(op="weekday_count", year=2018, n=6, weekday="Sunday"), 4)
    built = _build(CalendarDaysGeneratorParams(question=p), 0)
    assert built.stimulus["calendar"] == {"view": "year", "year": 2018, "marks": []}


def test_device_today_is_frozen_when_resolved() -> None:
    p = P(op="relative", today="device", offset=-1, show="wheel")
    assert check_calendar(p, {"answer": "Tuesday"}).reason == "unscored"
    waiting = _build(CalendarDaysGeneratorParams(question=p), 0)
    assert waiting.stimulus["needs_today"] is True
    assert GEN.verify_round(waiting, waiting.key) == []
    assert GEN.sample_responses(waiting, waiting.key).neutral

    frozen = resolve_today(p, dt.date(2026, 6, 3))
    assert _ok(frozen, "Tuesday")
    assert resolve_today(frozen, dt.date(2026, 6, 4)) is frozen
    assert CalendarDaysParams.model_validate(frozen.model_dump(mode="json")) == frozen
    built = _build(CalendarDaysGeneratorParams(question=frozen), 0)
    assert built.stimulus["prompt"] == "What day was yesterday?"
    assert built.stimulus["wheel"] == {"highlight": None}
    assert "walk" not in built.stimulus
    assert "needs_today" not in built.stimulus


@pytest.mark.parametrize(
    ("day", "offset", "weekday"),
    [("2025-12-31", 1, "Thursday"), ("2026-01-01", -2, "Tuesday"), ("2028-02-29", 1, "Wednesday")],
)
def test_device_today_wraps(day: str, offset: int, weekday: str) -> None:
    p = P(op="relative", today="device", offset=offset)
    assert _ok(resolve_today(p, dt.date.fromisoformat(day)), weekday)


def test_op_today() -> None:
    p = resolve_today(P(op="today", today="device"), dt.date(2028, 2, 29))
    good = {"date": {"day": 29, "month": 2, "year": 2028}, "weekday": "Tuesday"}
    assert _ok(p, good)
    assert check_calendar(p, {"answer": {**good, "weekday": "Monday"}}).reason == "wrong_weekday"
    built = _build(CalendarDaysGeneratorParams(question=p), 0)
    assert "2028" not in str(built.stimulus)


@pytest.mark.parametrize(
    "bad",
    [
        {"op": "weekday_of", "date": "2018-06-03"},
        {"op": "weekday_count", "year": 2018, "n": 13, "weekday": "Monday"},
        {"op": "weekday_count", "year": 2018, "n": 1},
        {"op": "weekday_count", "year": 2018, "n": 1, "weekday": "Monday", "show": "month"},
        {"op": "relative", "today": "device", "offset": 3},
        {"op": "days_left", "today": "device", "end": "2018-06-01"},
        {"op": "relative", "today": "2018-01-01", "offset": 1, "device_date": "2018-01-01"},
    ],
)
def test_bad_new_params(bad: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        P(**bad)


def test_device_date_outside_the_range_is_refused() -> None:
    with pytest.raises(ValidationError):
        resolve_today(P(op="today", today="device"), dt.date(2100, 1, 1))


def test_a_random_relative_question_has_no_wheel_to_read_off() -> None:
    built = _build(CalendarDaysGeneratorParams(op="relative"), 1)
    assert "wheel" not in built.stimulus
