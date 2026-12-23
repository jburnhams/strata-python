from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from strata_python.maths.number_line_marking import (
    NumberLineMarkingParams,
    example_response,
    grade_number_line,
)


def params(**kw: Any) -> NumberLineMarkingParams:
    return NumberLineMarkingParams.model_validate(kw)


def verdict(p: NumberLineMarkingParams, response: object) -> str | None:
    return grade_number_line(p, response).verdict.reason


@pytest.mark.parametrize(("size", "left"), [(50, 3), (40, 4), (30, 7)])
def test_carry_on_jumps(size: int, left: int) -> None:
    p = params(
        task="jumps",
        lines=[{"start": 0, "end": 300, "step": 10, "labels": [0, 100, 200, 300], "ask": "landings"}],
        jumps=[{"from": 0, "size": size, "count": "to-end", "given": 3}],
    )
    good = example_response(p)
    assert len(good["jumps"][0]) == left
    assert grade_number_line(p, good).verdict.correct
    assert verdict(p, {**good, "jumps": [good["jumps"][0][:-1]]}) == "short"
    assert verdict(p, {**good, "jumps": [good["jumps"][0][1:]]}) == "wrong_jumps"
    landing = next(iter(good["labels"][0]))
    assert verdict(p, {**good, "labels": [{**good["labels"][0], landing: 1}]}) == "wrong_label"
    assert verdict(p, {**good, "labels": [{}]}) == "blank"
    assert verdict(p, {**good, "labels": [{"x": []}]}) == "invalid_value"


def test_joining_to_positions_between_ticks() -> None:
    p = params(
        task="join-point",
        lines=[{"start": 0, "end": 110, "step": 5, "snap": 1, "labels": [0, 100]}],
        cards=[{"id": "a", "label": "1 ten + 9 units", "value": 19}],
    )
    assert grade_number_line(p, {"joins": [{"card": "a", "value": 19}]}).verdict.correct
    for near in (18, 20, 1000):
        assert verdict(p, {"joins": [{"card": "a", "value": near}]}) == "wrong_point"


def test_long_lines_say_which_ticks_are_printed() -> None:
    with pytest.raises(ValidationError, match="labelled"):
        params(task="mark", lines=[{"start": 100, "end": 800, "step": 10, "targets": [150]}])
    with pytest.raises(ValidationError, match="at most 81"):
        params(task="mark", lines=[{"start": 0, "end": 1000, "labels": [0], "targets": [150]}])
