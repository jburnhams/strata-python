"""Pen tolerances with varied strokes, the drawn-taller part, traced routes, and the feedback payloads."""

from __future__ import annotations

import itertools
import math
import random

import pytest

from strata_python import pen_canvas as surface
from strata_python.maths import maths_feedback
from strata_python.maths import measure_compare as measure
from strata_python.maths import number_line_marking as numbers
from strata_python.maths import path_count as paths
from strata_python.maths import shape_attributes as shapes

Point = tuple[float, float]


def _stroke(points: list[Point], seq: int = 1) -> dict[str, object]:
    return {
        "seq": seq,
        "t": seq * 3000,
        "type": "stroke",
        "pointer": "pen",
        "ink": "black",
        "points": [[round(x, 1), round(y, 1), i * 10, 0.5] for i, (x, y) in enumerate(points)],
    }


def _canvas(*strokes: list[Point]) -> dict[str, object]:
    events = [_stroke(s, i + 1) for i, s in enumerate(strokes)]
    return {"kind": "canvas", "version": 1, "events": events, "submittedAt": 60000}


def _shaky(a: Point, b: Point, wobble: float, seed: int, n: int = 30) -> list[Point]:
    rng = random.Random(seed)  # noqa: S311
    return [
        (
            a[0] + (b[0] - a[0]) * i / n + rng.uniform(-wobble, wobble),
            a[1] + (b[1] - a[1]) * i / n + rng.uniform(-wobble, wobble),
        )
        for i in range(n + 1)
    ]


def _loop(c: Point, r: float, gap: float, wobble: float, seed: int) -> list[Point]:
    rng = random.Random(seed)  # noqa: S311
    out: list[Point] = []
    for i in range(41):
        a = i / 40 * (math.tau - gap)
        k = r + rng.uniform(-wobble, wobble)
        out.append((c[0] + k * math.cos(a), c[1] + k * math.sin(a)))
    return out


def _square(ident: str, x: float, y: float, r: float = 50) -> surface.SceneObject:
    return surface.SceneObject(
        id=ident, kind="card", shape=[(x - r, y - r), (x + r, y - r), (x + r, y + r), (x - r, y + r)]
    )


def _params(task: surface.Task, *objects: surface.SceneObject) -> surface.CanvasParams:
    return surface.CanvasParams(scene=surface.Scene(objects=list(objects)), tools=["pen"], inks=["black"], tasks=[task])


@pytest.mark.parametrize("seed", range(20))
def test_a_shaky_unclosed_ring_selects_one_thing(seed: int) -> None:
    params = _params(
        surface.SelectTask(id="t", targets=["a", "b"], correct=["a"], mark="ring"),
        _square("a", 200, 300),
        _square("b", 600, 300),
    )
    assert surface.accepts(params, _canvas(_loop((200, 300), 90, 0.6, 8, seed)))
    assert not surface.accepts(params, _canvas(_loop((600, 300), 90, 0.6, 8, seed)))
    # Half a circle is not a ring.
    assert not surface.accepts(params, _canvas(_loop((200, 300), 90, math.pi, 2, seed)))


@pytest.mark.parametrize("seed", range(20))
def test_a_join_allows_ends_near_each_box_and_not_far_off(seed: int) -> None:
    params = _params(
        surface.JoinTask(id="t", left=["a"], right=["b"], pairs=[("a", "b")]),
        _square("a", 200, 300),
        _square("b", 600, 300),
    )
    near = _shaky((268, 300), (532, 300), 4, seed)  # 18 units off each edge
    assert surface.accepts(params, _canvas(near))
    assert not surface.accepts(params, _canvas(_shaky((300, 300), (500, 300), 4, seed)))


@pytest.mark.parametrize("seed", range(20))
def test_trace_wobble_within_tolerance_passes_and_a_line_beside_it_does_not(seed: int) -> None:
    path = [(200.0, 200.0), (600.0, 200.0)]
    params = _params(surface.TraceTask(id="t", paths=[path]), _square("a", 900, 600, 20))
    assert surface.accepts(params, _canvas(_shaky(path[0], path[1], 18, seed)))
    assert not surface.accepts(params, _canvas(_shaky((200, 260), (600, 260), 5, seed)))


def _order(**extra: object) -> measure.MeasureCompareParams:
    return measure.MeasureCompareParams.model_validate(
        {
            "task": "order",
            "attribute": "height",
            "items": [{"id": "small", "magnitude": 30}, {"id": "big", "magnitude": 60}, {"id": "new", "magnitude": 90}],
            "draw_item": "new",
            "taller_than": "big",
            **extra,
        }
    )


def test_the_tree_must_be_drawn_taller_than_the_large_one() -> None:
    q = _order()
    good = measure.example_measure_compare(q)
    assert measure.check_measure_compare(q, good).correct
    short = {**good, "drawing": [[[50, 100], [52, 45]]]}
    assert measure.check_measure_compare(q, short).reason == "not_taller"
    assert measure.check_measure_compare(q, {**good, "drawing": []}).reason == "not_drawn"
    # Several strokes count as one drawing.
    parts = {**good, "drawing": [[[50, 100], [50, 70]], [[30, 70], [50, 30], [70, 70]]]}
    assert measure.check_measure_compare(q, parts).correct
    for bad in ("x", [[[50]]], [[[50, True]]], [[[50, 1000]]]):
        assert measure.check_measure_compare(q, {**good, "drawing": bad}).reason == "invalid_value"
    with pytest.raises(ValueError, match="taller"):
        _order(draw_item="small", taller_than="big")


def test_on_an_authored_question_the_traced_route_gives_its_own_count() -> None:
    nodes = [
        paths.Node(id="s", x=0.1, y=0.5),
        paths.Node(id="a", x=0.5, y=0.5),
        paths.Node(id="b", x=0.5, y=0.1, crossing=True),
        paths.Node(id="g", x=0.9, y=0.5),
    ]
    edges = [paths.Edge(a="s", b="a"), paths.Edge(a="a", b="g"), paths.Edge(a="s", b="b"), paths.Edge(a="b", b="g")]
    p = paths.PathCountParams(task="crossings", nodes=tuple(nodes), edges=tuple(edges), starts=("s",), goals=("g",))
    traced = {"count": 1, "paths": [["s", "b", "g"]]}
    assert not paths.check_path_count(p, traced).correct  # the made-up question asks for the shortest way
    story = p.model_copy(update={"question": "How many roads does the fox cross?"})
    assert paths.check_path_count(story, traced).correct
    assert not paths.check_path_count(story, {"count": 1}).correct


@pytest.mark.parametrize("seed", range(50))
def test_made_up_routes_differ_by_at_least_a_quarter(seed: int) -> None:
    p = paths._random_params(random.Random(seed), "extreme")  # noqa: S311  # pyright: ignore[reportPrivateUsage]
    lengths = sorted(paths.route_length(p, r.path) or 0 for r in p.routes)
    assert all(b >= a * 1.25 - 1e-9 for a, b in itertools.pairwise(lengths))


def test_number_line_feedback_holds_back_the_answer_until_the_second_miss() -> None:
    p = numbers.NumberLineMarkingParams(
        task="jumps",
        lines=(numbers.LineSpec(start=0, end=10),),
        jumps=(numbers.JumpSpec.model_validate({"from": 0, "size": 3, "count": "to-end"}),),
    )
    key = {"params": p.model_dump(mode="json", by_alias=True)}
    wrong = {"jumps": [[[0, 3]]]}
    first = maths_feedback("number_line_marking", key, wrong, 1)
    assert first == {"message": "Each jump must be the same size.", "highlight": [], "item_statuses": ["wrong"]}
    second = maths_feedback("number_line_marking", key, wrong, 2)
    assert second is not None
    assert second["demo"] == {"line": 0, "jumps": [[0, 3], [3, 6], [6, 9]]}
    right = maths_feedback("number_line_marking", key, {"jumps": [[[0, 3], [3, 6], [6, 9]]]}, 2)
    assert right is not None
    assert "demo" not in right


@pytest.mark.parametrize("seed", range(60))
def test_every_generated_question_has_feedback_with_no_values(seed: int) -> None:
    rng = random.Random(seed)  # noqa: S311
    q = measure.generate_measure_compare(rng)
    found = maths_feedback("measure_compare", {"question": q.model_dump(mode="json")}, {}, 2)
    assert found is not None
    assert found["message"]
    assert "demo" not in found
    s = shapes.generate_shape_attributes(rng)
    said = maths_feedback("shape_attributes", {"question": s.model_dump(mode="json")}, {}, 1)
    assert said is not None
    assert said["message"]


def test_other_kinds_have_none_of_their_own_and_pen_canvas_points_things_out() -> None:
    assert maths_feedback("bar_model", {}, {}) is None
    params = surface.generate(3, "colour")
    found = maths_feedback("pen_canvas", {"canvas": params.model_dump(mode="json", by_alias=True)}, _canvas())
    assert found is not None
    assert found["message"] == "Have a go first."
    assert found["highlight"]


@pytest.mark.parametrize("seed", range(10))
def test_tolerances_are_per_task(seed: int) -> None:
    objects = (_square("a", 200, 300), _square("b", 600, 300))
    off = _canvas(_shaky((285, 300), (515, 300), 3, seed))  # 35 units off each edge
    loose = surface.JoinTask(
        id="t", left=["a"], right=["b"], pairs=[("a", "b")], tolerances=surface.Tolerances(join_pad=45)
    )
    assert surface.accepts(_params(loose, *objects), off)
    assert not surface.accepts(_params(loose.model_copy(update={"tolerances": None}), *objects), off)
    tick = _canvas(_shaky((262, 300), (282, 280), 2, seed))  # 22 units off the box
    select = surface.SelectTask(
        id="t", targets=["a", "b"], correct=["a"], mark="tick", tolerances=surface.Tolerances(select_pad=40)
    )
    assert surface.accepts(_params(select, *objects), tick)
    assert not surface.accepts(
        _params(select.model_copy(update={"tolerances": surface.Tolerances(select_pad=5)}), *objects), tick
    )
