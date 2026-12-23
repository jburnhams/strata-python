# ruff: noqa: RUF001
"""Gaps closed after the composer specs: a 60-thing group, and any sentence about a loose set of things."""

from __future__ import annotations

from typing import cast

import pytest

from strata_python.maths._equation_composer import ComposerGroup
from strata_python.maths._times_composer import TimesParams, check_times, example_times


def test_one_group_may_hold_sixty_things() -> None:
    assert ComposerGroup(id="a", kind="ball", count=60).count == 60


@pytest.mark.parametrize("line", ["15 ÷ 3 = 5", "15 ÷ 2 = 7 r 1", "15 − 7 − 7 = 1", "3 × 5 = 15"])
def test_a_loose_set_takes_division_and_remainders(line: str) -> None:
    p = TimesParams.model_validate({"structures": [{"kind": "loose", "total": 15}]})
    assert check_times(p, {"lines": [line.split()]}).score > 0
    assert not check_times(p, {"lines": [["14", "÷", "2", "=", "7"]]}).correct


def test_a_loose_set_can_require_each_form() -> None:
    p = TimesParams.model_validate(
        {"structures": [{"kind": "loose", "total": 15}], "require": {"div": 1, "mul": 1, "rem": 1}}
    )
    assert check_times(p, example_times(p)).correct


def loose(*totals: int, **extra: object) -> TimesParams:
    structures = [{"kind": "loose", "total": t} for t in totals]
    return TimesParams.model_validate({"structures": structures} | extra)


@pytest.mark.parametrize(
    "p",
    [
        {"totals": (2, 3), "slots": [{"structure": i} for i in (0, 0, 1, 1)], "require": {"div": 2}},
        {"totals": (15,), "forms": ["div"]},
        {"totals": (15,), "forms": ["mul"]},
        {"totals": (6,), "require": {"mul": 3}},
        {"totals": (5,), "require": {"mul": 3, "add": 2}},
        {"totals": (1,), "require": {"rem": 1}},
        {"totals": (2,), "require": {"rem": 2}},
        {"totals": (15,), "gap_tiles": ["÷"]},
    ],
)
def test_the_loose_example_meets_what_is_asked(p: dict[str, object]) -> None:
    extra = dict(p)
    totals = cast("tuple[int, ...]", extra.pop("totals"))
    if "gap_tiles" in extra:
        extra["slots"] = [{"template": ["15", "?", "3", "=", "5"]}]
    q = loose(*totals, **extra)
    assert check_times(q, example_times(q)).correct
