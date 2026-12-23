# ruff: noqa: RUF001
"""Gaps closed after the composer specs: a 60-thing group, and any sentence about a loose set of things."""

from __future__ import annotations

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
