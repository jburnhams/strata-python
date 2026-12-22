"""Mirror and fold (MEP mirror-and-fold spec): the other half, matching dots, and a ribbon finished or cut."""

# ruff: noqa: S311
# Seeded on purpose: a round is repeatable.

from __future__ import annotations

import json
import random
from typing import Any

import pytest
from pydantic import ValidationError

from strata_python import pen_canvas
from strata_python.maths.mirror_fold import (
    MirrorFoldGenerator,
    MirrorFoldParams,
    check_mirror_fold,
    example_mirror_fold,
)

AXIS = [[500, 100], [500, 500]]
L_SHAPE = [[[400, 200], [400, 400], [480, 400]]]  # not the same turned over


def draw(*lines: list[tuple[float, float]]) -> dict[str, Any]:
    events = [
        {
            "seq": i + 1,
            "t": i * 3000,
            "type": "stroke",
            "pointer": "pen",
            "ink": "black",
            "points": [[x, y, k * 10] for k, (x, y) in enumerate(pen_canvas.resample(line, 6))],
        }
        for i, line in enumerate(lines)
    ]
    return {"kind": "canvas", "version": 1, "events": events}


def params(**fields: Any) -> MirrorFoldParams:
    return MirrorFoldParams.model_validate(fields)


HALF = params(task="half", items=[{"id": "a", "axis": AXIS, "given": L_SHAPE}])


def test_the_half_is_turned_over_not_slid() -> None:
    assert check_mirror_fold(HALF, draw([(600, 200), (600, 400), (520, 400)])).correct
    assert check_mirror_fold(HALF, draw([(520, 200), (520, 400), (600, 400)])).reason == "copied"
    assert check_mirror_fold(HALF, draw([(600, 200), (600, 300)])).reason == "incomplete"
    assert check_mirror_fold(HALF, draw([(560, 200), (540, 260), (650, 300)])).reason == "off_line"
    # Drawing over the given half, or nothing at all, is blank.
    assert check_mirror_fold(HALF, draw([(400, 200), (400, 400)])).reason == "empty"
    assert check_mirror_fold(HALF, draw()).reason == "empty"
    assert check_mirror_fold(HALF, {"kind": "canvas"}).reason == "invalid_value"


def test_dots_mirror_in_number_and_place() -> None:
    q = params(task="dots", items=[{"id": "d", "axis": AXIS, "dots": [[560, 300]]}])
    assert check_mirror_fold(q, draw([(440, 300), (444, 300)])).correct
    assert check_mirror_fold(q, draw([(440, 300), (444, 300)], [(440, 340), (444, 340)])).reason == "wrong_count"
    assert check_mirror_fold(q, draw([(400, 330), (404, 330)])).reason == "wrong_place"


def ribbon(mode: str, open_cm: int) -> MirrorFoldParams:
    # 8 cm drawn at the top; the lower piece runs from the fold.
    strip = {"fixed": [[100, 250], [420, 250]], "open": [[100, 350], [100 + open_cm * 40, 350]]}
    return params(task="strip", strip=strip, mode=mode)


def test_a_ribbon_is_finished_to_its_length() -> None:
    q = ribbon("extend", 6)  # 8 + 6 cm drawn, so 6 cm more
    start, end = 340.0, 580.0
    assert check_mirror_fold(q, draw([(start, 350), (end, 350)])).correct
    assert check_mirror_fold(q, draw([(start, 350), (end - 40, 350)])).reason == "too_short"
    assert check_mirror_fold(q, draw([(start, 350), (end + 40, 350)])).reason == "too_long"
    assert check_mirror_fold(q, draw([(start, 350), (start, 600)])).reason == "off_line"


def test_a_ribbon_is_cut_and_the_spare_crossed_out() -> None:
    q = ribbon("cut", 16)  # cut 12 cm along the lower piece
    cut = [(580.0, 320.0), (580.0, 380.0)]
    spare = [(620.0, 330.0), (660.0, 370.0)]
    assert check_mirror_fold(q, draw(cut, spare)).correct
    assert check_mirror_fold(q, draw(cut)).reason == "incomplete"
    assert check_mirror_fold(q, draw(cut, [(200.0, 330.0), (240.0, 370.0)])).reason == "wrong_piece"
    assert check_mirror_fold(q, draw([(500.0, 320.0), (500.0, 380.0)], spare)).reason == "wrong_cut"


def test_the_stimulus_holds_no_answer() -> None:
    q = params(task="half", items=[{"id": "a", "axis": AXIS, "given": L_SHAPE, "answer": [[[600, 200], [600, 400]]]}])
    assert "600" not in json.dumps(MirrorFoldGenerator().stimulus(q, random.Random(0)))


@pytest.mark.parametrize("task", ["half", "dots", "strip"])
def test_made_questions_are_answerable(task: str) -> None:
    gen = MirrorFoldGenerator()
    for seed in range(20):
        q = gen.question(gen.params_model.model_validate({"task": task}), random.Random(seed))
        assert check_mirror_fold(q, example_mirror_fold(q)).correct, (seed, q)
        assert all(check_mirror_fold(q, r).reason == why for r, why in gen.traps(q))


def test_an_item_on_both_sides_of_its_axis_is_refused() -> None:
    with pytest.raises(ValidationError, match="one side"):
        params(task="dots", items=[{"id": "d", "axis": AXIS, "dots": [[400, 300], [600, 300]]}])
