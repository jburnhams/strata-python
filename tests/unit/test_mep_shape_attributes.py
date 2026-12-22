"""`strata.maths.shape_attributes@1`: worked examples, geometry, the spec's acceptance checks and a seed sweep."""

# ruff: noqa: S311
from __future__ import annotations

import json
import math
import random
from typing import Any

import pytest
from pydantic import ValidationError

from strata_python.maths.shape_attributes import (
    TASKS,
    ShapeAttributesGenerator,
    ShapeAttributesGeneratorParams,
    ShapeAttributesParams,
    ShapeSpec,
    Task,
    check_shape_attributes,
    classify,
    example_shape_attributes,
    generate_shape_attributes,
    side_count,
    transform,
)
from strata_python.templates.model import EmptyModel, Step, VerificationContext, Wording

GEN = ShapeAttributesGenerator()
SQUARE = [(0, 0), (100, 0), (100, 100), (0, 100)]
TRIANGLE = [(0, 0), (120, 0), (60, 100)]
NAMES = ["square", "triangle", "circle", "rectangle"]


def P(**kw: Any) -> ShapeAttributesParams:
    return ShapeAttributesParams.model_validate(kw)


def build(seed: int, **params: Any) -> Any:
    return GEN.generate(
        VerificationContext(),
        ShapeAttributesGeneratorParams.model_validate(params),
        EmptyModel(),
        Wording(),
        Step(label="s", scaffolding="independent"),
        random.Random(seed),
    )


def test_worked_example_colour_by_class() -> None:
    q = P(
        task="colour_by_class",
        key={"red": 3, "blue": 4},
        shapes=[
            {"id": "a", "points": TRIANGLE},
            {"id": "b", "points": [(50, 0), (100, 60), (50, 120), (0, 60)]},
            {"id": "c", "form": "circle"},
        ],
    )
    assert check_shape_attributes(q, {"colours": {"a": "red", "b": "blue"}}).correct
    wrong = check_shape_attributes(q, {"colours": {"a": "red", "b": "blue", "c": "red"}})
    assert (wrong.correct, wrong.reason) == (False, "curve_coloured")


def test_worked_example_count_sticks() -> None:
    square = [[SQUARE[i], SQUARE[(i + 1) % 4]] for i in range(4)]
    plus = [[(50, 0), (50, 100)], [(0, 50), (100, 50)]]
    diag = [*square, [(0, 0), (100, 100)]]
    q = P(
        task="count_sticks",
        op="ge",
        shapes=[
            {"id": "first", "segments": square},
            {"id": "plus", "segments": plus},
            {"id": "pentagon", "points": [(50, 0), (100, 40), (80, 100), (20, 100), (0, 40)]},
            {"id": "diag", "segments": diag},
        ],
    )
    assert check_shape_attributes(q, {"selected": ["pentagon", "diag"]}).correct
    wrong = check_shape_attributes(q, {"selected": ["pentagon", "diag", "plus"]})
    assert (wrong.correct, wrong.reason) == (False, "extra")


@pytest.mark.parametrize("sides", range(3, 9))
def test_side_counts_are_stable_under_rotation_scale_and_flip(sides: int) -> None:
    pts = [(100 * math.cos(math.tau * i / sides), 100 * math.sin(math.tau * i / sides)) for i in range(sides)]
    for rotate in (0, 17, 45, 90, 233):
        for flip in (False, True):
            moved = transform(pts, rotate=rotate, scale=2.5, flip=flip)
            assert side_count(ShapeSpec(id="s", points=tuple(moved))) == sides


def test_collinear_points_are_not_corners_and_rotated_squares_are_squares() -> None:
    extra = [(0, 0), (50, 0), (100, 0), (100, 100), (0, 100)]
    assert side_count(ShapeSpec(id="s", points=tuple(extra))) == 4
    turned = ShapeSpec(id="s", points=tuple(transform(SQUARE, rotate=45)))
    assert classify(turned, NAMES) == "square"
    assert classify(turned, ["rectangle"]) == "rectangle"
    oblong = ShapeSpec(id="r", points=((0, 0), (150, 0), (150, 80), (0, 80)))
    assert classify(oblong, NAMES) == "rectangle"
    rhombus = ShapeSpec(id="h", points=((50, 0), (100, 60), (50, 120), (0, 60)))
    assert classify(rhombus, NAMES) is None
    assert classify(ShapeSpec(id="e", form="ellipse"), NAMES) is None
    assert side_count(ShapeSpec(id="c", form="circle")) is None


@pytest.mark.parametrize(
    "points",
    [
        [(0, 0), (100, 100), (100, 0), (0, 100)],
        [(0, 0), (200, 0), (100, 4)],
        [(0, 0), (1000, 0), (1000, 10), (500, 600)],
        [(0, 0), (1, 0), (2, 0)],
        [(0, 0), (math.nan, 0), (0, 100)],
    ],
)
def test_unclear_shapes_are_refused(points: list[tuple[float, float]]) -> None:
    with pytest.raises(ValidationError):
        ShapeSpec(id="s", points=tuple(points))


def test_count_sides_total_and_signs() -> None:
    q = P(
        task="count_sides",
        ask=["sides", "vertices", "total", "signs"],
        shapes=[{"id": "a", "points": TRIANGLE}, {"id": "b", "points": SQUARE}],
    )
    right = {"sides": {"a": 3, "b": 4}, "vertices": {"a": 3, "b": 4}, "total": 7, "signs": ["<"]}
    assert check_shape_attributes(q, right).correct
    swapped = check_shape_attributes(q, {**right, "sides": {"a": 4, "b": 3}})
    assert not swapped.correct
    assert 0 < swapped.score < 1
    assert not check_shape_attributes(q, {**right, "total": True}).correct


def test_match_name_leaves_unnamed_shapes_unjoined() -> None:
    q = P(task="match_name", shapes=[{"id": "a", "points": SQUARE}, {"id": "b", "form": "ellipse"}])
    assert check_shape_attributes(q, {"joins": [["square", "a"]]}).correct
    assert check_shape_attributes(q, {"joins": [["square", "a"], ["circle", "b"]]}).reason == "wrong_join"
    assert check_shape_attributes(q, {"joins": []}).reason == "missing"


def test_differs_ignores_turns_that_look_the_same() -> None:
    def pair(n: int, **change: Any) -> list[dict[str, Any]]:
        return [{"id": f"a{n}", "points": SQUARE}, {"id": f"b{n}", "points": SQUARE, **change}]

    q = P(
        task="differs",
        shapes=[*pair(1, rotate=90), *pair(2, rotate=45), *pair(3, size=80)],
        pairs=[["a1", "b1"], ["a2", "b2"], ["a3", "b3"]],
    )
    assert check_shape_attributes(q, {"selected": ["b3", "b2"]}).correct
    assert not check_shape_attributes(q, {"selected": ["b1", "b2", "b3"]}).correct


def test_exactly_one_mirror_option_is_the_reflection() -> None:
    q = generate_shape_attributes(random.Random(0), "mirror")
    for seed in range(100):
        q = generate_shape_attributes(random.Random(seed), "mirror")
        assert sum(o.correct for o in q.options) == 1
        original = next(o for o in q.options if not o.correct and o.points == q.shapes[0].points)
        assert check_shape_attributes(q, {"choice": original.id}).reason == "not_flipped"
    two = q.model_dump(mode="json")
    for option in two["options"]:
        option["correct"] = True
    with pytest.raises(ValidationError):
        P(**two)


def test_symmetry_fold_tolerance_and_several_axes() -> None:
    q = P(
        task="symmetry",
        shapes=[{"id": "sq", "points": SQUARE}, {"id": "t", "points": [(0, 0), (110, 0), (40, 130)]}],
        axes={"sq": [[[50, 0], [50, 100]], [[0, 50], [100, 50]], [[0, 0], [100, 100]]]},
    )

    def fold(line: Any) -> Any:
        return check_shape_attributes(q, {"circled": ["sq"], "fold": {"sq": line}})

    for line in ([[50, 0], [50, 100]], [[0, 50], [100, 50]], [[100, 100], [0, 0]], [[54, 0], [54, 100]]):
        assert fold(line).correct, line
    for line in ([[62, 0], [62, 100]], [[30, 0], [70, 100]], [[50, 50], [51, 50]]):
        assert fold(line).reason == "wrong_fold", line
    both = check_shape_attributes(q, {"circled": ["sq", "t"], "fold": {"sq": [[50, 0], [50, 100]]}})
    assert both.reason == "wrong_shapes"
    with pytest.raises(ValidationError):
        P(task="symmetry", shapes=q.model_dump()["shapes"], axes={"t": [[[50, 0], [50, 100]]]})


def test_squares_need_three_sizes_and_their_areas() -> None:
    q = P(task="construct", constraint="squares", grid=[5, 5])
    squares = [[[0, 0], [1, 0], [1, 1], [0, 1]], [[1, 1], [3, 1], [3, 3], [1, 3]], [[0, 0], [3, 0], [3, 3], [0, 3]]]
    assert check_shape_attributes(q, {"squares": squares, "areas": [1, 4, 9]}).correct
    assert check_shape_attributes(q, {"squares": squares, "areas": [1, 2, 9]}).reason == "wrong_unit_count"
    assert check_shape_attributes(q, {"squares": squares[:2], "areas": [1, 4]}).reason == "too_few_sizes"
    diamond = [[1, 0], [2, 1], [1, 2], [0, 1]]
    assert check_shape_attributes(q, {"squares": [diamond], "areas": [2]}).reason == "not_a_square"


def test_triangle_of_small_triangles() -> None:
    q = P(task="construct", constraint="triangle", grid=[4, 4], positions=1)
    up = [[0, 0, "up"], [1, 0, "up"], [0, 1, "up"], [0, 0, "down"]]
    assert check_shape_attributes(q, {"cells": up}).correct
    assert check_shape_attributes(q, {"cells": up[:3]}).reason == "not_a_triangle"
    four = P(task="construct", constraint="triangle", grid=[4, 4])
    assert check_shape_attributes(four, {"triangles": [up] * 4}).reason == "too_few_positions"
    assert check_shape_attributes(four, example_shape_attributes(four)).correct


def test_copies_translate_only_without_overlap() -> None:
    q = P(task="construct", constraint="copies", grid=[6, 6], copies={"red": [[0, 0], [1, 0], [0, 1]]})
    assert check_shape_attributes(q, {"cells": [[3, 3, "red"], [4, 3, "red"], [3, 4, "red"]]}).correct
    turned = check_shape_attributes(q, {"cells": [[3, 3, "red"], [4, 3, "red"], [4, 4, "red"]]})
    assert turned.reason == "not_a_copy"
    on_top = check_shape_attributes(q, {"cells": [[0, 0, "red"], [1, 0, "red"], [0, 1, "red"]]})
    assert on_top.reason == "overlap"


def test_house() -> None:
    q = P(task="construct", constraint="house")
    house = example_shape_attributes(q)
    assert check_shape_attributes(q, house).correct
    assert check_shape_attributes(q, {**house, "windows": []}).reason == "no_window"
    assert check_shape_attributes(q, {**house, "door": [[35, 55], [45, 55], [45, 65], [35, 65]]}).reason == "no_door"
    floating = [[30, 30], [70, 30], [50, 5]]
    assert check_shape_attributes(q, {**house, "triangle": floating}).reason == "roof_not_on_square"


def test_layer_count() -> None:
    q = P(task="layer_count", heights=[[2, 1, 0], [1, 1, 3]])
    assert check_shape_attributes(q, {"count": 5}).correct
    assert check_shape_attributes(q, {"count": 8}).reason == "counted_every_cube"


@pytest.mark.parametrize("junk", [True, "3", None, math.nan, 10**30, [[math.nan, 0]], {"a": True}, [True]])
def test_hostile_values_never_raise(junk: object) -> None:
    keys = ("sides", "vertices", "total", "signs", "colours", "joins", "selected", "count", "choice", "circled",
            "fold", "squares", "areas", "cells", "triangles", "square", "triangle", "windows", "door")  # fmt: skip
    for task in TASKS:
        for seed in range(8):
            q = generate_shape_attributes(random.Random(seed), task)
            assert not check_shape_attributes(q, dict.fromkeys(keys, junk)).correct
            assert not check_shape_attributes(q, {}).correct


@pytest.mark.parametrize("task", TASKS)
def test_seed_sweep(task: Task) -> None:
    for seed in range(80):
        built = build(seed, task=task)
        assert GEN.verify_round(built, built.key) == []
        assert build(seed, task=task) == built
        samples = GEN.sample_responses(built, built.key)
        assert GEN.check(built.key, samples.valid[0]).correct
        for trap in samples.traps:
            verdict = GEN.check(built.key, trap.response)
            assert (verdict.correct, verdict.reason) == (False, trap.misconception)
        text = json.dumps(built.stimulus)
        assert "correct" not in text
        if task == "count_sides":
            assert not any(c.isdigit() for c in built.prompt)


SCALENE = [(0, 0), (120, 0), (30, 90)]


def _spec(**data: Any) -> ShapeAttributesParams:
    return ShapeAttributesParams.model_validate(data)


def test_mirror_compares_the_shapes_as_drawn() -> None:
    mirrored = [(-x, y) for x, y in SCALENE]
    options = [
        {"id": "o1", "points": mirrored, "correct": True},
        {"id": "o2", "points": [(2 * x, 2 * y) for x, y in mirrored], "correct": False},
    ]
    with pytest.raises(ValidationError, match="look different"):
        _spec(task="mirror", shapes=[{"id": "s1", "points": SCALENE}], options=options)
    # A source turned upside down is mirrored from how it is shown.
    shown = [(x, -y) for x, y in SCALENE]
    options = [{"id": "o1", "points": shown, "correct": True}, {"id": "o2", "points": mirrored, "correct": False}]
    q = _spec(task="mirror", shapes=[{"id": "s1", "points": SCALENE, "rotate": 180}], options=options)
    assert check_shape_attributes(q, {"choice": "o1"}).correct


def test_repeated_triangle_sizes_add_no_positions() -> None:
    with pytest.raises(ValidationError, match="that many triangles"):
        _spec(task="construct", constraint="triangle", grid=[2, 2], triangle_sides=[2, 2], positions=4)


def test_copies_that_cannot_fit_are_refused() -> None:
    with pytest.raises(ValidationError, match="no room"):
        _spec(task="construct", constraint="copies", grid=[2, 2], copies={"red": [[0, 0], [1, 0], [0, 1]]})


def test_differs_refuses_stick_figures() -> None:
    sticks = [[(0, 0), (10, 0)]]
    with pytest.raises(ValidationError, match="not stick figures"):
        _spec(task="differs", shapes=[{"id": i, "segments": sticks} for i in "ab"], pairs=[["a", "b"]])


@pytest.mark.parametrize("junk", [[], {}, 3])
def test_a_colour_that_is_not_text_is_refused(junk: object) -> None:
    q = generate_shape_attributes(random.Random(1), "colour_by_class")
    assert check_shape_attributes(q, {"colours": {"s1": junk}}).reason == "invalid_value"


def test_differs_draws_the_sizes_it_grades() -> None:
    shapes = [{"id": "a", "points": SCALENE, "size": 250}, {"id": "b", "points": SCALENE, "size": 300}]
    q = _spec(task="differs", shapes=shapes, pairs=[["a", "b"]])
    drawn = ShapeAttributesGenerator().stimulus(q, random.Random(1))["shapes"]
    first, second = (s["scene"]["nodes"][0]["size"] for s in drawn)
    assert first < second <= 180
