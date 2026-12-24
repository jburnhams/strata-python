"""The pen-canvas needs of the MEP records: points, containers, tick or cross, copying and the rest."""

from __future__ import annotations

import math
from typing import Any

import pytest
from pydantic import ValidationError

from strata_python import pen_canvas as pc

Pts = list[tuple[float, float]]


def square(ident: str, x: float, y: float, r: float = 30, **extra: Any) -> dict[str, Any]:
    shape = [[x - r, y - r], [x + r, y - r], [x + r, y + r], [x - r, y + r]]
    return {"id": ident, "kind": "box", "shape": shape, **extra}


def line_obj(ident: str, *points: tuple[float, float], **extra: Any) -> dict[str, Any]:
    return {"id": ident, "kind": "line", "shape": [list(p) for p in points], "line": True, **extra}


def region(ident: str, x0: float, y0: float, x1: float, y1: float, **extra: Any) -> dict[str, Any]:
    return {"id": ident, "polygon": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]], **extra}


def sheet(
    tasks: list[dict[str, Any]],
    objects: list[dict[str, Any]] | None = None,
    regions: list[dict[str, Any]] | None = None,
    inks: list[str] | None = None,
    **extra: Any,
) -> pc.CanvasParams:
    return pc.CanvasParams.model_validate(
        {
            "scene": {"objects": objects or [square("frame", 960, 660, 20)], "regions": regions or []},
            "tools": ["pen", "eraser", "fill"],
            "inks": inks or ["black", "red", "green"],
            "tasks": tasks,
            **extra,
        }
    )


def stroke(points: Pts, ink: str = "black") -> dict[str, Any]:
    return {"type": "stroke", "pointer": "pen", "ink": ink, "points": [[x, y] for x, y in points]}


def fill(ident: str, ink: str = "red") -> dict[str, Any]:
    return {"type": "fill", "object": ident, "ink": ink}


def canvas(*events: dict[str, Any]) -> dict[str, Any]:
    numbered = [{"seq": i, "t": i * 5000, **e} for i, e in enumerate(events, 1)]
    return {"kind": "canvas", "version": 1, "events": numbered}


def why(p: pc.CanvasParams, *events: dict[str, Any], task: int = 0) -> str | None:
    return pc.interpret(p, canvas(*events)).tasks[task].reason


def solved(p: pc.CanvasParams) -> bool:
    return pc.accepts(p, pc.solve(p))


def dot(x: float, y: float, ink: str = "black") -> dict[str, Any]:
    return stroke([(x - 2, y), (x + 2, y)], ink)


def tick(x: float, y: float, ink: str = "black") -> dict[str, Any]:
    return stroke(pc.resample([(x - 14, y - 4), (x - 4, y + 10), (x + 18, y - 18)], 3), ink)


def cross(x: float, y: float) -> tuple[dict[str, Any], dict[str, Any]]:
    return stroke([(x - 12, y - 12), (x + 12, y + 12)]), stroke([(x + 12, y - 12), (x - 12, y + 12)])


def ring(x: float, y: float, rx: float, ry: float, ink: str = "black") -> dict[str, Any]:
    return stroke([(x + rx * math.cos(a / 18 * math.pi), y + ry * math.sin(a / 18 * math.pi)) for a in range(37)], ink)


def polygon(x: float, y: float, r: float, sides: int, ink: str = "black") -> dict[str, Any]:
    at = [(x + r * math.sin(k * 2 * math.pi / sides), y - r * math.cos(k * 2 * math.pi / sides)) for k in range(sides)]
    return stroke(pc.resample([*at, at[0]], 4), ink)


def box(x: float, y: float, w: float, h: float, ink: str = "black") -> dict[str, Any]:
    return stroke(pc.resample([(x, y), (x + w, y), (x + w, y + h), (x, y + h), (x, y)], 4), ink)


def test_points_wants_all_and_nothing_else() -> None:
    p = sheet([{"id": "t", "type": "points", "points": [[100, 100], [200, 200]]}])
    assert why(p, dot(104, 98), dot(200, 205)) is None
    assert why(p, dot(104, 98)) == "missing"
    assert why(p, dot(104, 98), dot(200, 200), dot(400, 400)) == "extra"
    assert why(p, dot(104, 98), stroke([(150, 200), (300, 200)])) == "extra"
    assert why(p) == "empty"
    corner = sheet([{"id": "t", "type": "points", "points": [[300, 300]], "mark": "corner"}])
    assert why(corner, stroke([(300, 280), (320, 280), (320, 300)])) is None
    assert why(corner, stroke([(400, 280), (420, 280), (420, 300)])) == "extra"
    assert solved(p)
    assert solved(corner)


def test_points_joined_from_cards() -> None:
    task = {"id": "t", "type": "points", "points": [[500, 100], [500, 300]], "cards": ["a", "b"]}
    p = sheet([task], [square("a", 100, 100), square("b", 100, 300)])
    assert why(p, stroke([(100, 100), (500, 104)]), stroke([(500, 300), (100, 300)])) is None
    assert why(p, stroke([(100, 100), (500, 300)]), stroke([(100, 300), (500, 100)])) == "extra"
    assert why(p, stroke([(100, 100), (500, 100)])) == "missing"
    assert solved(p)


def test_containers_accept_any_layout_that_meets_the_rule() -> None:
    regions = [region(f"s{i}", i * 200, 100, i * 200 + 180, 300) for i in range(3)]

    def marks(*counts: int) -> list[dict[str, Any]]:
        return [dot(i * 200 + 20 + 30 * k, 200) for i, n in enumerate(counts) for k in range(n)]

    base = {"id": "t", "type": "containers", "regions": ["s0", "s1", "s2"]}
    p = sheet([{**base, "sum": 6, "parity": "even"}], regions=regions)
    assert why(p, *marks(2, 4, 0)) is None
    assert why(p, *marks(3, 3, 0)) == "wrong_count"
    assert why(p, *marks(2, 2, 0)) == "too_few"
    assert why(p) == "empty"
    d = sheet([{**base, "different": True, "sum": 6}], regions=regions)
    assert why(d, *marks(1, 2, 3)) is None
    assert why(d, *marks(2, 2, 2)) == "not_distinct"
    k = sheet([{**base, "filled": 2, "allowed": [0, 5]}], regions=regions)
    assert why(k, *marks(5, 0, 5)) is None
    assert why(k, *marks(5, 5, 5)) == "too_many"
    assert why(k, *marks(4, 5, 0)) == "wrong_count"
    assert solved(p)
    assert solved(d)
    assert solved(k)
    with pytest.raises(ValidationError):
        sheet([base], regions=regions)


def test_ticks_and_crosses_are_told_apart_by_shape() -> None:
    task = {"id": "t", "type": "select", "targets": ["a", "b", "c"], "marks": {"a": "tick", "b": "cross"}}
    p = sheet([task], [square("a", 100, 100), square("b", 250, 100), square("c", 400, 100)])
    assert why(p, tick(100, 100), *cross(250, 100)) is None
    one_line_cross = stroke(pc.resample([(238, 88), (262, 112), (262, 88), (238, 112)], 3))
    assert why(p, tick(100, 100), one_line_cross) is None
    assert why(p, *cross(100, 100), tick(250, 100)) == "wrong_choice"
    assert why(p, tick(100, 100)) == "missing"
    assert why(p, tick(100, 100), *cross(250, 100), tick(400, 100)) == "wrong_choice"
    unsure = pc.interpret(p, canvas(stroke([(90, 100), (110, 100)]))).tasks[0]
    assert (unsure.reason, unsure.ok) == ("unclear", None)
    assert why(p) == "empty"
    inked = sheet([{**task, "inks": {"a": "red"}}], [square("a", 100, 100), square("b", 250, 100), square("c", 1, 1)])
    assert why(inked, tick(100, 100), *cross(250, 100)) == "wrong_ink"
    assert solved(p)
    assert solved(inked)


def test_alternative_correct_sets() -> None:
    objects = [square(i, 100 + 120 * n, 100) for n, i in enumerate("abcd")]
    base = {"id": "t", "type": "select", "targets": list("abcd")}
    p = sheet([{**base, "anyOf": [["a", "b"], ["c", "d"]], "optional": []}], objects)
    assert why(p, fill("a"), fill("b")) is None
    assert why(p, fill("c"), fill("d")) is None
    assert why(p, fill("a"), fill("c")) == "wrong_choice"
    assert why(p, fill("a")) == "missing"
    o = sheet([{**base, "anyOf": [["a"]], "optional": ["d"]}], objects)
    assert why(o, fill("a"), fill("d")) is None
    s = sheet([{**base, "subsetOf": ["a", "b"]}], objects)
    assert why(s, fill("b")) is None
    assert why(s, fill("b"), fill("c")) == "extra"
    for each in (p, o, s):
        assert solved(each)
    with pytest.raises(ValidationError):
        sheet([{**base, "anyOf": [["z"]]}], objects)


def test_hidden_hit_areas_with_priority() -> None:
    objects = [
        square("face", 300, 300, 100, hidden=True),
        line_obj("edge", (200, 200), (400, 200), hidden=True, priority=1),
        square("vertex", 200, 200, 4, hidden=True, priority=2),
    ]
    task = {"id": "t", "type": "select", "targets": ["face", "edge", "vertex"], "correct": ["edge"]}
    p = sheet([task], objects)
    assert why(p, dot(300, 204)) is None
    assert why(p, dot(204, 204)) == "wrong_choice"
    assert pc.stimulus(p)["scene"]["objects"][1]["hidden"] is True


def test_join_rules() -> None:
    objects = [square(f"a{i}", 100, 100 + 100 * i) for i in range(3)] + [
        square(f"p{i}", 500, 100 + 150 * i) for i in range(2)
    ]

    def join(a: str, b: str) -> dict[str, Any]:
        at = {o["id"]: pc.resample([tuple(o["shape"][0]), tuple(o["shape"][2])], 1) for o in objects}
        return stroke([at[a][len(at[a]) // 2], at[b][len(at[b]) // 2]])

    base = {"id": "t", "type": "join", "left": ["a0", "a1", "a2"], "right": ["p0", "p1"]}
    every = [["a0", "p0"], ["a0", "p1"], ["a1", "p0"], ["a1", "p1"], ["a2", "p0"], ["a2", "p1"]]
    one_each = sheet([{**base, "pairs": every, "perTarget": {"p0": 1, "p1": 1}}], objects)
    assert why(one_each, join("a0", "p0"), join("a1", "p1")) is None
    assert why(one_each, join("a0", "p0")) == "missing"
    assert why(one_each, join("a0", "p0"), join("a1", "p0"), join("a2", "p1")) == "too_many"
    equal = sheet([{**base, "pairs": every, "perTarget": "equal", "printed": {"p0": 1}}], objects)
    assert why(equal, join("a0", "p1"), join("a1", "p1"), join("a2", "p0")) is None
    assert why(equal, join("a0", "p0"), join("a1", "p0"), join("a2", "p1")) == "unequal"
    needed = sheet([{**base, "required": [["a0", "p0"]], "optional": [["a1", "p1"]]}], objects)
    assert why(needed, join("a0", "p0"), join("a1", "p1")) is None
    assert why(needed, join("a1", "p1")) == "missing"
    both = sheet([{**base, "pairs": every, "cover": "both"}], objects)
    assert why(both, join("a0", "p0"), join("a1", "p0"), join("a2", "p0")) == "missing"
    values = {"a0": 6, "a1": 8, "a2": 5, "p0": 8, "p1": 6}
    total = sheet([{**base, "total": 14, "values": values}], objects)
    assert why(total, join("a0", "p0"), join("a1", "p1"), join("a2", "p0")) == "mismatch"
    for each in (one_each, equal, needed, both):
        assert solved(each)
    with pytest.raises(ValidationError):
        sheet([{**base, "total": 14}], objects)


def test_none_is_a_deliberate_answer() -> None:
    p = sheet(
        [{"id": "t", "type": "place", "region": "r", "count": 0, "offerNone": True}],
        regions=[region("r", 0, 0, 400, 400)],
    )
    assert pc.stimulus(p)["tasks"][0]["none"] is True
    assert why(p) == "empty"
    assert why(p, {"type": "none", "task": "t"}) is None
    assert why(p, {"type": "none", "task": "t"}, dot(100, 100)) == "too_many"
    assert solved(p)


def test_sticks_lie_the_right_way_in_undrawn_places() -> None:
    task = {"id": "t", "type": "place", "region": "r", "count": 2, "axis": "flat"}
    p = sheet([task], regions=[region("r", 0, 0, 400, 400, hidden=True)])
    flat = [stroke([(100, y), (200, y)]) for y in (100, 200)]
    assert why(p, *flat) is None
    assert why(p, flat[0], stroke([(300, 100), (300, 200)])) == "wrong_way"
    assert pc.stimulus(p)["scene"]["regions"][0]["hidden"] is True
    assert solved(p)


def test_a_sign_is_read_against_the_drawn_count() -> None:
    task = {"id": "t", "type": "place", "region": "r", "sign": {"total": 6, "weight": 5}}
    p = sheet([task], regions=[region("r", 0, 0, 400, 400)])

    def sign(v: str) -> dict[str, Any]:
        return {"type": "sign", "task": "t", "value": v}

    assert why(p, dot(100, 100), sign(">")) is None
    assert why(p, dot(100, 100), dot(200, 100), sign("<")) is None
    assert why(p, dot(100, 100), sign("<")) == "wrong_sign"
    assert why(p, dot(100, 100)) == "no_sign"
    assert why(p, sign(">")) == "empty"
    assert solved(p)


def test_shapes_by_ink_fill_size_order_and_place() -> None:
    r = [region("r", 0, 0, 1000, 500)]

    def shapes(need: list[dict[str, Any]], **extra: Any) -> pc.CanvasParams:
        task = {"id": "t", "type": "shapes", "region": "r", "need": need, **extra}
        return sheet([task], regions=r, inks=["black", "red", "blue"])

    two = {"min": 2, "max": 2}
    alt = shapes(
        [{"shape": "circle", "ink": "red", "count": two}, {"shape": "circle", "ink": "blue", "count": two}],
        order=["red", "blue"],
    )
    row = [ring(100 + 150 * i, 200, 40, 40, "red" if i % 2 == 0 else "blue") for i in range(4)]
    assert why(alt, *row) is None
    bad = [ring(100 + 150 * i, 200, 40, 40, "red" if i < 2 else "blue") for i in range(4)]
    assert why(alt, *bad) == "wrong_order"

    one = {"min": 1, "max": 1}
    sized = shapes([{"shape": "square", "width": [50, 90], "height": [50, 90], "count": one}])
    assert why(sized, box(100, 100, 70, 70)) is None
    assert why(sized, box(100, 100, 200, 200)) == "shape_missing"

    filled = shapes([{"shape": "square", "fill": "filled", "fillInk": "red", "count": one}])
    scribble = [stroke([(110, y), (190, y)], "red") for y in range(110, 200, 14)]
    assert why(filled, box(100, 100, 100, 100), *scribble) is None
    assert why(filled, box(100, 100, 100, 100)) == "shape_missing"

    house = shapes(
        [
            {"shape": "square", "count": one, "width": [150, 300]},
            {"shape": "rectangle", "count": one, "width": [20, 60]},
            {"shape": "triangle", "count": one},
        ],
        relations=[{"a": 1, "is": "inside", "b": 0}, {"a": 2, "is": "above", "b": 0}],
    )
    walls = box(100, 200, 200, 200)
    door = box(180, 300, 40, 90)
    roof = stroke(pc.resample([(100, 195), (200, 100), (300, 195), (100, 195)], 4))
    assert why(house, walls, door, roof) is None
    assert why(house, walls, box(400, 300, 40, 90), roof) == "wrong_place"

    for sides, name in ((5, "pentagon"), (6, "hexagon")):
        p = shapes([{"shape": name, "count": one}])
        assert why(p, polygon(200, 200, 80, sides)) is None
        assert why(p, ring(200, 200, 80, 80)) == "shape_missing"
        assert solved(p)
    for n, p in enumerate((alt, sized, filled, house)):
        assert solved(p), (n, pc.interpret(p, pc.solve(p)).tasks[0])


def test_net_of_drawn_counters() -> None:
    task = {"id": "t", "type": "shapes", "region": "r", "net": {"value": 2}}
    p = sheet([task], regions=[region("r", 0, 0, 1000, 500)])
    circles = [ring(100 + 120 * i, 100, 30, 30) for i in range(3)]
    assert why(p, *circles, box(600, 70, 60, 60)) is None
    assert why(p, *circles) == "wrong_count"
    assert solved(p)


def test_clusters_of_own_pictures() -> None:
    p = sheet([{"id": "t", "type": "clusters", "region": "r", "sizes": [3, 2]}], regions=[region("r", 0, 0, 900, 300)])

    def at(*xs: int) -> list[dict[str, Any]]:
        return [stroke([(x, 100), (x, 130)]) for x in xs]

    assert why(p, *at(50, 80, 110, 400, 430)) is None
    assert why(p, *at(50, 80, 400, 430, 460)) is None
    assert why(p, *at(50, 400, 430, 460, 490)) == "wrong_group"
    assert why(p, *at(50, 80, 110)) == "too_few"
    even = pc.interpret(p, canvas(*at(50, 90, 130, 170, 210))).tasks[0]
    assert even.status == "done"
    assert solved(p)


def test_copying_a_shape_beside_its_model() -> None:
    model = [line_obj("n", (100, 300), (100, 100), (200, 300), (200, 100), fill="red")]
    task: dict[str, Any] = {"id": "t", "type": "copy", "model": ["n"], "area": "a"}
    areas = [region("a", 400, 0, 1000, 700)]
    p = sheet([task], model, areas)

    def n(x: float, y: float, k: float, ink: str = "black") -> dict[str, Any]:
        pts = [(x, y + 200 * k), (x, y), (x + 100 * k, y + 200 * k), (x + 100 * k, y)]
        return stroke(pc.resample(pts, 4), ink)

    assert why(p, n(600, 200, 1)) is None
    assert why(p, n(600, 200, 0.5)) is None
    assert why(p, stroke([(600, 200), (700, 400)])) == "copy_shape"
    assert why(p, n(600, 200, 1), n(100, 100, 1)) == "extra"
    twice = sheet([{**task, "scale": 2, "ink": "match"}], model, areas)
    assert why(twice, n(600, 100, 2, "red")) is None
    assert why(twice, n(600, 100, 1, "red")) == "copy_shape"
    assert why(twice, n(600, 100, 2, "green")) == "wrong_ink"
    assert solved(p)
    assert solved(twice)


def test_copying_columns_of_dots() -> None:
    model = [square(f"d{c}{r}", 100 + 60 * c, 100 + 40 * r, 6) for c, n in enumerate((3, 1)) for r in range(n)]
    task = {"id": "t", "type": "copy", "model": [m["id"] for m in model], "area": "a", "dots": True}
    p = sheet([task], model, [region("a", 400, 0, 1000, 700)])
    good = [dot(600, 100), dot(600, 140), dot(600, 180), dot(660, 100)]
    assert why(p, *good) is None
    assert why(p, *good[:3]) == "wrong_count"
    assert solved(p)


def test_a_portion_of_an_unmarked_line() -> None:
    p = sheet([{"id": "t", "type": "portion", "target": "l", "fraction": 0.5}], [line_obj("l", (100, 100), (500, 100))])
    assert why(p, stroke([(100, 100), (300, 100)])) is None
    assert why(p, stroke([(300, 102), (500, 102)])) is None
    assert why(p, stroke([(100, 100), (500, 100)])) == "too_many"
    assert why(p, stroke([(100, 100), (150, 100)])) == "too_few"
    assert why(p, stroke([(100, 300), (300, 300)])) == "empty"
    assert why(p, stroke([(100, 100), (300, 100)]), stroke([(100, 300), (500, 300)])) == "outside"
    assert solved(p)


def test_a_bridge_anywhere_between_two_lines() -> None:
    objects = [line_obj("u", (100, 100), (600, 100)), line_obj("v", (100, 300), (600, 300))]
    p = sheet([{"id": "t", "type": "bridge", "lines": ["u", "v"]}], objects)
    assert why(p, stroke([(200, 100), (205, 300)])) is None
    assert why(p, stroke([(500, 300), (500, 100)])) is None
    assert why(p, stroke([(200, 100), (400, 300)])) == "not_square"
    assert why(p, stroke([(200, 100), (200, 200)])) == "not_connected"
    assert solved(p)


def test_colour_parity_unit_counts_any_ink_and_patterns() -> None:
    objects = [square(i, 100 + 80 * n, 100) for n, i in enumerate("abcdefgh")]

    def colour(rule: dict[str, Any], inks: list[str], targets: str = "abcdefgh") -> pc.CanvasParams:
        return sheet([{"id": "t", "type": "colour", "targets": list(targets), "rule": rule}], objects, inks=inks)

    even = colour({"parity": {"red": "even"}}, ["red"])
    assert why(even, fill("a"), fill("b")) is None
    assert why(even, fill("a")) == "wrong_count"
    units = colour({"unitCounts": {"units": [list("abcd"), list("efgh")], "counts": [1, 3]}}, ["red"])
    assert why(units, fill("a"), fill("b"), fill("c"), fill("e")) is None
    assert why(units, fill("a"), fill("e")) == "wrong_count"
    any_ink = colour({"anyInk": {"count": 1, "not": ["red"]}}, ["red", "green", "orange"])
    assert why(any_ink, fill("a", "orange")) is None
    assert why(any_ink, fill("a", "red")) == "wrong_ink"
    assert why(any_ink, fill("a", "green"), fill("b", "green")) == "wrong_count"
    flags = colour(
        {"distinct": {"units": [list("abcd"), list("efgh")], "inks": ["white", "stripes"], "rotations": True}},
        ["white", "stripes"],
    )
    turned = [fill(i, "stripes" if i in "ah" else "white") for i in "abcdefgh"]
    assert why(flags, *turned) == "not_distinct"
    sets = colour(
        {"distinct": {"units": [list("ab"), list("cd")], "inks": ["red"], "sets": [["red", None], [None, "red"]]}},
        ["red"],
        "abcd",
    )
    assert why(sets, fill("a"), fill("d")) is None
    assert why(sets, fill("a"), fill("c")) == "not_distinct"
    assert why(sets, fill("a"), fill("b"), fill("d")) == "not_distinct"
    for p in (even, units, any_ink, sets):
        assert solved(p)


def test_pen_over_printed_lines_colours_them() -> None:
    objects = [line_obj("a", (100, 100), (400, 100)), line_obj("b", (100, 300), (400, 300))]
    task = {"id": "t", "type": "colour", "targets": ["a", "b"], "rule": {"ids": {"a": "red"}}, "penLines": True}
    p = sheet([task], objects)
    assert why(p, stroke([(100, 103), (400, 101)], "red")) is None
    assert why(p, stroke([(100, 100), (400, 100)], "green")) == "wrong_ink"
    assert why(p, stroke([(100, 100), (150, 100)], "red")) == "empty"


def test_line_sums_with_large_numbers_and_limited_supply() -> None:
    nodes = [{"id": i} for i in "abc"]
    objects = [square(i, 100 + 100 * n, 100) for n, i in enumerate("abc")]
    task = {
        "id": "t",
        "type": "linesum",
        "nodes": nodes,
        "lines": [["a", "b", "c"]],
        "total": 3000,
        "repeat": {1000: 2, 500: 1, 1500: 1},
    }
    p = sheet([task], objects)

    def values(*v: int) -> list[dict[str, Any]]:
        return [{"type": "value", "node": i, "value": n} for i, n in zip("abc", v, strict=True)]

    assert why(p, *values(1000, 500, 1500)) is None
    assert why(p, *values(1000, 1000, 1000)) == "too_often"
    assert solved(p)


def test_trace_each_path_inks_optional_lines_and_alternatives() -> None:
    top = [[100, 100], [400, 100]]
    low = [[100, 300], [400, 300]]
    base = {"id": "t", "type": "trace"}
    each = sheet([{**base, "paths": [top, low], "coverage": 0.6, "eachPath": True}])
    over = stroke([(100, 100), (400, 100)])
    assert why(each, over, stroke([(100, 300), (400, 300)])) is None
    assert why(each, over, stroke([(100, 300), (200, 300)])) == "incomplete"
    doubt = sheet([{**base, "paths": [top], "optional": [low]}])
    assert why(doubt, over) is None
    assert why(doubt, over, stroke([(100, 300), (400, 300)])) is None
    inked = sheet([{**base, "paths": [top, low], "pathInks": ["red", None]}])
    assert why(inked, stroke([(100, 100), (400, 100)], "red"), stroke([(100, 300), (400, 300)])) is None
    assert why(inked, over, stroke([(100, 300), (400, 300)])) == "wrong_ink"
    either = sheet([{**base, "anyOf": [[top], [low]]}])
    assert why(either, over) is None
    assert why(either, stroke([(100, 300), (400, 300)])) is None
    assert why(either, stroke([(100, 500), (400, 500)])) is not None
    for p in (each, doubt, inked, either):
        assert solved(p)
    assert "anyOf" not in str(pc.stimulus(either))


def test_a_percent_sign_and_long_labels() -> None:
    task = {"id": "t", "type": "copyrow", "cells": [{"id": "c", "region": "r", "token": "percent"}]}
    p = sheet([task], [square("a", 800, 600, label="x" * 60)], [region("r", 100, 100, 300, 300)])
    assert solved(p)
    assert why(p, stroke([(150, 200), (250, 200)])) == "copy_shape"
    feedback = pc.feedback(p, canvas())
    assert feedback["task"] == "t"


BOXES = [square("a", 100, 100), square("b", 250, 100), line_obj("u", (0, 500), (400, 500))]
ROOM = [region("r", 0, 0, 400, 400), region("s", 500, 0, 900, 400)]
JOIN = {"id": "t", "type": "join", "left": ["a"], "right": ["b"]}
PICK = {"id": "t", "type": "select", "targets": ["a", "b"]}
COLOUR = {"id": "t", "type": "colour", "targets": ["a", "b"]}


@pytest.mark.parametrize(
    "task",
    [
        {**JOIN, "required": [["b", "a"]]},
        {**JOIN, "total": 3},
        {**JOIN, "pairs": [["a", "b"]], "perTarget": {"u": 1}},
        {"id": "t", "type": "join", "sets": [["a", "b"]], "pairs": [["a", "b"]], "cover": "both"},
        {**PICK, "correct": ["a"], "marks": {"a": "tick"}},
        {**PICK, "marks": {}},
        {**PICK, "marks": {"a": "tick"}, "inks": {"a": "blue"}},
        {**PICK, "subsetOf": ["a"], "min": 2},
        {"id": "t", "type": "place", "region": "r", "count": 0},
        {"id": "t", "type": "trace", "anyOf": [[[[0, 0], [1, 1]]]], "paths": [[[0, 0], [1, 1]]]},
        {"id": "t", "type": "trace", "anyOf": [[[[0, 0]]]]},
        {"id": "t", "type": "trace", "paths": [[[0, 0], [1, 1]]], "pathInks": [None, None]},
        {"id": "t", "type": "shapes", "region": "r"},
        {
            "id": "t",
            "type": "shapes",
            "region": "r",
            "need": [{"shape": "circle", "count": {"min": 1, "max": 1}}],
            "relations": [{"a": 0, "is": "above", "b": 0}],
        },
        {"id": "t", "type": "shapes", "region": "r", "net": {"value": 1}, "order": ["red", "circle"]},
        {"id": "t", "type": "points", "points": [[1, 1]], "cards": ["a", "b"]},
        {"id": "t", "type": "containers", "regions": ["r", "r"], "sum": 1},
        {"id": "t", "type": "containers", "regions": ["r", "s"], "filled": 3},
        {"id": "t", "type": "containers", "regions": ["r", "z"], "sum": 1},
        {"id": "t", "type": "copy", "model": ["a"], "area": "z"},
        {"id": "t", "type": "portion", "target": "u"},
        {"id": "t", "type": "bridge", "lines": ["a", "u"]},
        {"id": "t", "type": "clusters", "region": "z", "sizes": [1, 2]},
        {
            "id": "t",
            "type": "linesum",
            "nodes": [{"id": "a"}, {"id": "b"}],
            "lines": [["a", "b"]],
            "total": 2,
            "values": [1, 1],
            "repeat": {1: 2},
        },
        {**COLOUR, "rule": {"unitCounts": {"units": [["a"]], "counts": [1, 1]}}},
        {**COLOUR, "rule": {"unitCounts": {"units": [["a"]], "counts": [2]}}},
        {**COLOUR, "rule": {"distinct": {"units": [["a"], ["b"]], "inks": ["red"], "sets": [["red", "red"]]}}},
    ],
)
def test_rules_that_cannot_be_met_are_refused(task: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        sheet([task], BOXES, ROOM)


def test_bad_none_and_sign_events() -> None:
    p = sheet([{"id": "t", "type": "place", "region": "r", "sign": {"total": 1}}], BOXES, ROOM)
    for event in ({"type": "none", "task": "t"}, {"type": "sign", "task": "x", "value": "<"},
                  {"type": "sign", "task": "t", "value": "x"}):  # fmt: skip
        with pytest.raises(pc.InkError):
            pc.replay(p, canvas(event))
    assert pc.stimulus(p)["tasks"][0]["sign"] is True


def test_the_quieter_branches() -> None:
    mixed = sheet([{**PICK, "mark": "ring", "correct": ["a"], "inks": {"a": "red"}}], BOXES, ROOM, ["black", "red"])
    assert why(mixed, ring(100, 100, 45, 45)) == "wrong_ink"
    sets = sheet([{**PICK, "anyOf": [["a"]]}], BOXES, ROOM)
    assert why(sets) == "empty"
    assert why(sets, stroke([(600, 600), (650, 600)])) == "empty"
    four = sheet(
        [{"id": "t", "type": "shapes", "region": "r", "need": [{"shape": "quadrilateral", "count": {"min": 1, "max": 1}}]}],
        BOXES, ROOM,
    )  # fmt: skip
    trapezium = stroke(pc.resample([(100, 100), (200, 100), (300, 300), (50, 300), (100, 100)], 4))
    assert why(four, trapezium) is None
    assert why(four, box(50, 50, 100, 100)) is None
    assert why(four, box(50, 50, 100, 100), box(200, 200, 100, 100)) == "too_many"
    assert why(four) == "empty"
    assert solved(four)
    outline = sheet(
        [{"id": "t", "type": "shapes", "region": "r",
          "need": [{"shape": "square", "fill": "outline", "count": {"min": 1, "max": 1}}]}],
        BOXES, ROOM,
    )  # fmt: skip
    assert why(outline, box(100, 100, 100, 100)) is None
    for kind in ("clusters", "copy"):
        task = {"id": "t", "type": kind, "region": "r", "sizes": [1, 1]}
        if kind == "copy":
            task = {"id": "t", "type": kind, "area": "r", "model": ["a"]}
        assert why(sheet([task], BOXES, ROOM), stroke([(600, 600), (650, 600)])) == "empty"
    dots = sheet([{"id": "t", "type": "copy", "model": ["a"], "area": "s", "dots": True, "ink": "match"}],
                 [square("a", 100, 100, 5, fill="red")], ROOM, ["black", "red"])  # fmt: skip
    assert why(dots, dot(600, 100)) == "wrong_ink"
    assert solved(dots)
    near = sheet([{"id": "t", "type": "copy", "model": ["a"], "area": "s"}], BOXES, ROOM)
    three_sides = stroke(pc.resample([(670, 170), (730, 170), (730, 230), (670, 230)], 4))
    assert pc.interpret(near, canvas(three_sides)).tasks[0].status == "done"
    portion = sheet([{"id": "t", "type": "portion", "target": "a", "length": 30, "ink": "red"}], BOXES, ROOM,
                    ["black", "red"])  # fmt: skip
    assert why(portion, stroke([(70, 100), (100, 100)])) == "wrong_ink"
    assert solved(portion)
    tall = sheet([{"id": "t", "type": "portion", "target": "v", "fraction": 0.5}],
                 [line_obj("v", (100, 100), (100, 500))])  # fmt: skip
    assert solved(tall)
    hexagons = sheet([{"id": "t", "type": "colour", "targets": ["a", "b"], "rule": {"parity": {"red": "odd"}},
                       "others": "blank"}], BOXES, ROOM, ["black", "red"])  # fmt: skip
    assert solved(hexagons)
    more = sheet([{"id": "t", "type": "place", "region": "r", "axis": "upright"}], BOXES, ROOM)
    assert why(more) == "empty"
    assert why(more, stroke([(100, 100), (100, 200)])) is None


def test_dot_columns_are_matched_colour_by_column() -> None:
    model = [square("a", 100, 100, 5, fill="red"), square("b", 160, 100, 5, fill="green")]
    task = {"id": "t", "type": "copy", "model": ["a", "b"], "area": "s", "dots": True, "ink": "match"}
    p = sheet([task], model, ROOM, ["black", "red", "green"])
    assert why(p, dot(600, 100, "red"), dot(660, 100, "green")) is None
    assert why(p, dot(600, 100, "green"), dot(660, 100, "red")) == "wrong_ink"
    assert why(p, dot(600, 100, "red"), dot(660, 100, "red")) == "wrong_ink"
    assert solved(p)


@pytest.mark.parametrize(
    "extra", [{"axis": "flat"}, {"relative": {"than": 2, "is": "fewer"}}, {"relate": [{"a": "r", "op": "=", "b": 0}]}]
)
def test_none_counts_as_an_answer_on_every_ruled_place(extra: dict[str, Any]) -> None:
    p = sheet([{"id": "t", "type": "place", "region": "r", "offerNone": True, **extra}], BOXES, ROOM)
    assert why(p, {"type": "none", "task": "t"}) is None
    assert why(p) == "empty"


@pytest.mark.parametrize("length", [120, 121])
def test_the_label_limit(length: int) -> None:
    objects = [square("a", 100, 100, label="x" * length), square("b", 250, 100)]
    if length == 120:
        assert sheet([PICK], objects).scene.objects[0].label == "x" * 120
        return
    with pytest.raises(ValidationError):
        sheet([PICK], objects)
