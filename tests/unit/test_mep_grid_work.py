"""Grid work (MEP grid-and-shapes spec), and the triangle figure and outside originals of `shape_attributes`."""

# ruff: noqa: S311
# Seeded on purpose: a round is repeatable.

from __future__ import annotations

import json
import random
from typing import Any

import pytest
from pydantic import ValidationError

from strata_python.maths.grid_work import GridWorkGenerator, GridWorkParams, check_grid_work, example_grid_work
from strata_python.maths.shape_attributes import (
    ShapeAttributesParams,
    _figure_triangles,  # pyright: ignore[reportPrivateUsage]
    check_shape_attributes,
    example_shape_attributes,
)

SQUARE = [[0, 0], [1, 0], [0, 1], [1, 1]]
ROW = [[0, 0], [1, 0], [2, 0], [3, 0]]
GRID = ["3315", "3425", "3431", "2243"]


def find(**extra: Any) -> GridWorkParams:
    base: dict[str, Any] = {
        "task": "find",
        "grid": GRID,
        "templates": [{"id": "row", "cells": ROW}],
        "total": 12,
        "need": 1,
    }
    return GridWorkParams.model_validate(base | extra)


def place(at: list[int], template: str = "row", **extra: Any) -> dict[str, Any]:
    return {"placements": [{"template": template, "at": at, **extra}]}


def test_a_shape_passes_where_its_numbers_make_the_total() -> None:
    q = find()
    assert check_grid_work(q, place([0, 0])).correct
    assert check_grid_work(q, place([0, 1])).reason == "wrong_total"
    assert check_grid_work(q, place([1, 0])).reason == "outside_grid"
    assert check_grid_work(q, {"placements": []}).reason == "empty"
    assert check_grid_work(q, example_grid_work(q)).correct
    for bad in ({}, {"placements": [{"template": "row", "at": [0.5, 0]}]}, {"placements": [{"template": "x"}]}):
        assert check_grid_work(q, bad).reason == "invalid_value"


def test_written_numbers_and_repeats_are_checked() -> None:
    q = find(grid=["3315", "3315"], write=True, need=2)
    one = {"template": "row", "at": [0, 0], "written": [5, 1, 3, 3]}
    two = check_grid_work(q, {"placements": [one, one]})
    assert (two.reason, two.score) == ("repeated", 0.5)
    assert check_grid_work(find(write=True), place([0, 0], written=[3, 3, 1, 4])).reason == "wrong_numbers"
    assert check_grid_work(q, example_grid_work(q)).correct


def test_an_outline_is_covered_exactly() -> None:
    q = GridWorkParams.model_validate(
        {"task": "find", "grid": ["1111", "1111"], "templates": [{"id": "s", "cells": SQUARE}]}
    )
    assert check_grid_work(q, example_grid_work(q)).correct
    assert check_grid_work(q, place([0, 0], "s")).reason == "too_few"
    two = {"placements": [{"template": "s", "at": [0, 0]}, {"template": "s", "at": [1, 0]}]}
    assert check_grid_work(q, two).reason == "overlap"
    with pytest.raises(ValidationError):
        GridWorkParams.model_validate({"task": "find", "grid": ["111"], "templates": [{"id": "s", "cells": SQUARE}]})


def test_every_arrow_is_followed_in_order() -> None:
    q = GridWorkParams.model_validate({"task": "path", "start": [2, 2], "steps": ["E", "NE", "S"]})
    right = example_grid_work(q)["points"]
    assert right == [[2, 2], [3, 2], [4, 1], [4, 2]]
    assert check_grid_work(q, {"points": right}).correct
    wrong = check_grid_work(q, {"points": [[2, 2], [3, 2], [2, 1]]})
    assert (wrong.reason, round(wrong.score, 2)) == ("wrong_step", 0.33)
    assert check_grid_work(q, {"points": right[:2]}).reason == "too_few"
    with pytest.raises(ValidationError):
        GridWorkParams.model_validate({"task": "path", "start": [0, 0], "steps": ["W"]})


def test_pieces_go_to_their_squares_and_the_stimulus_keeps_the_answer() -> None:
    q = GridWorkParams.model_validate(
        {
            "task": "pieces",
            "cols": 2,
            "rows": 1,
            "pieces": [{"id": "p1", "art": "a", "answer": "A1"}, {"id": "p2", "art": "b", "answer": "B1"}],
        }
    )
    assert check_grid_work(q, {"pieces": {"p1": "A1", "p2": "B1"}}).correct
    half = check_grid_work(q, {"pieces": {"p1": "A1", "p2": "A1"}})
    assert (half.reason, half.score) == ("wrong_place", 0.5)
    assert "answer" not in json.dumps(GridWorkGenerator().stimulus(q, random.Random(1)))


@pytest.mark.parametrize("task", ["find", "path", "pieces"])
def test_made_questions_are_answerable(task: str) -> None:
    gen = GridWorkGenerator()
    for seed in range(30):
        q = gen.question(gen.params_model.model_validate({"task": task}), random.Random(seed))
        assert gen.judge(q, gen.example(q)).correct
        assert all(not gen.judge(q, r).correct for r, _ in gen.traps(q))


def triangle(**extra: Any) -> ShapeAttributesParams:
    return ShapeAttributesParams.model_validate(
        {"task": "construct", "constraint": "triangle", "figure": "triangle"} | extra
    )


def test_the_triangle_figure_holds_four_triangles() -> None:
    assert sorted(len(t) for t in _figure_triangles(3)) == [4, 4, 4, 9]
    # Side 4 also holds one that points down.
    assert sorted(len(t) for t in _figure_triangles(4)) == [4] * 7 + [9] * 3 + [16]
    q = triangle()
    assert check_shape_attributes(q, example_shape_attributes(q)).correct
    four = example_shape_attributes(q)["triangles"]
    assert check_shape_attributes(q, {"triangles": [four[0]] * 4}).reason == "too_few_positions"
    four_cells = [[0, 0], [1, 0], [1, 1], [2, 0]]
    assert check_shape_attributes(q, {"triangles": [four_cells, *four[1:]]}).reason == "not_a_triangle"


def test_originals_shown_outside_leave_the_whole_grid_free() -> None:
    cells = [[c, r] for c in range(3) for r in range(3)]
    q = ShapeAttributesParams.model_validate(
        {"task": "construct", "constraint": "copies", "grid": [3, 3], "reference": "outside", "copies": {"red": cells}}
    )
    assert check_shape_attributes(q, {"cells": [[c, r, "red"] for c, r in cells]}).correct
    with pytest.raises(ValidationError):
        ShapeAttributesParams.model_validate(q.model_dump() | {"reference": "in_grid"})
