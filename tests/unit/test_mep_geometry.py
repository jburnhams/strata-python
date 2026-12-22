"""The ruler, draw-and-cut, arrange-pieces and symmetry-design specs: their worked examples and acceptance checks."""

from __future__ import annotations

import json
import math
import random
from typing import Any

import pytest
from pydantic import ValidationError

from strata_python.manipulatives import grade
from strata_python.maths._marks import log_response, stroke_event
from strata_python.maths.arrange_pieces import ArrangePiecesGenerator, ArrangePiecesParams, check_arrange_pieces
from strata_python.maths.draw_cut import DrawCutGenerator, DrawCutParams, check_draw_cut, example_draw_cut
from strata_python.maths.feedback import maths_feedback
from strata_python.maths.manipulatives import matchstick_board
from strata_python.maths.mirror_fold import MirrorFoldGenerator, MirrorFoldParams, check_mirror_fold
from strata_python.maths.ruler import RulerGenerator, RulerParams, check_ruler, example_ruler

FAMILIES: tuple[tuple[Any, tuple[str, ...]], ...] = (
    (RulerGenerator(), ("estimate_measure", "perimeter", "draw", "ink_part", "place")),
    (DrawCutGenerator(), ("shape", "cut", "edges")),
    (ArrangePiecesGenerator(), ("join", "outline", "match", "tile")),
    (MirrorFoldGenerator(), ("axes", "design", "piece")),
)
HOSTILE: tuple[dict[str, Any], ...] = (
    {},
    {"events": "x"},
    {"events": [{"type": "segment"}]},
    {"events": [{"type": "segment", "item": [1], "a": [1e400, 0], "b": [0, 0]}]},
    {"events": [{"type": "stroke", "points": []}], "inputs": 3},
    {"events": [{"type": "fill", "item": {}, "cell": "x", "ink": 1}, {"type": "erase", "targets": [{}]}]},
    {"events": [{"type": "piece", "at": [0, 0], "turn": 10**400}], "inputs": {"a": 10**400}},
    {"attempts": [{"poses": [{"piece": [], "at": [0, 0]}]}], "tiles": [{"cell": [0, 0], "w": 10**9, "h": 1}]},
    {"attempts": "x", "tiles": "x"},
)


@pytest.mark.parametrize(("gen", "task"), [(g, t) for g, tasks in FAMILIES for t in tasks])
def test_examples_pass_and_nothing_hostile_does(gen: Any, task: str) -> None:
    for seed in range(40):
        made = gen.question(gen.params_model.model_validate({"task": task}), random.Random(seed))  # noqa: S311
        assert gen.judge(made, gen.example(made)).correct, (seed, made)
        for response, reason in gen.traps(made):
            assert gen.judge(made, response).reason == reason, (seed, made)
        for response in HOSTILE:
            assert not gen.judge(made, response).correct
        stimulus = gen.stimulus(made, random.Random(seed))  # noqa: S311
        assert "witness" not in json.dumps(stimulus)
        key = {"question": made.model_dump(mode="json", by_alias=True)}
        assert gen.check(key, gen.example(made)).correct
        said = maths_feedback(stimulus["kind"], key, {})
        assert said is not None
        assert said["message"]


# --------------------------------------------------------------------------------------------------------------- ruler


def ruler(**kw: Any) -> RulerParams:
    return RulerParams.model_validate(kw)


def line(name: str, cm: float, y: int = 100) -> dict[str, Any]:
    return {"id": name, "a": [100, y], "b": [100 + 50 * cm, y]}


def seg(a: tuple[float, float], b: tuple[float, float], **extra: Any) -> dict[str, Any]:
    return {"type": "segment", "a": list(a), "b": list(b), **extra}


def test_estimate_then_measure() -> None:
    q = ruler(task="estimate_measure", lines=[line("b", 4)])
    estimate = {"type": "estimate", "line": "b", "value": 6}
    assert check_ruler(q, log_response([estimate], {"len.b": 4, "diff.b": 2})).correct
    assert check_ruler(q, log_response([estimate], {"len.b": 4, "diff.b": 10})).reason == "wrong_difference"
    assert check_ruler(q, log_response([], {"len.b": 4, "diff.b": 2})).reason == "empty"
    later = [estimate, {"type": "estimate", "line": "b", "value": 4}, {"type": "clear"}]
    assert check_ruler(q, log_response(later, {"len.b": 4, "diff.b": 2})).correct


def test_draw_ten_centimetres_and_tick_it() -> None:
    q = ruler(task="draw", length_cm=10, segment_cm=2)

    def drawn(cm: float, ticks: tuple[float, ...] = (2, 4, 6, 8), back: bool = False) -> dict[str, Any]:
        a, b = (100.0, 300.0), (100 + 50 * cm, 300.0)
        events = [seg(b, a) if back else seg(a, b)]
        return log_response([*events, *({"type": "tick", "at": [100 + 50 * t, 302]} for t in ticks)])

    assert check_ruler(q, drawn(9.5)).correct
    assert check_ruler(q, drawn(10.5, back=True)).correct
    assert check_ruler(q, drawn(9)).reason == "wrong_length"
    assert check_ruler(q, drawn(11)).reason == "wrong_length"
    assert check_ruler(q, drawn(10, (2, 4, 6))).reason == "wrong_parts"
    assert check_ruler(q, drawn(10, (1, 4, 6, 8))).reason == "unequal"
    two = log_response([seg((100, 300), (600, 300)), seg((100, 400), (600, 400))])
    assert check_ruler(q, two).reason == "wrong_length"
    bent = log_response([stroke_event([(100, 300), (350, 340), (600, 300)])])
    assert check_ruler(q, bent).reason == "not_straight"
    assert check_ruler(q, log_response([{"type": "tick", "at": [100, 300]}])).reason == "empty"
    thirds = ruler(task="draw", length_cm=12, parts=3)
    assert check_ruler(thirds, example_ruler(thirds)).correct
    assert example_ruler(thirds)["inputs"] == {"part": 4}


def test_ink_three_quarters_from_either_end_in_pieces() -> None:
    q = ruler(task="ink_part", lines=[line("a", 8)], fraction={"n": 3, "d": 4}, ink="red")
    assert check_ruler(q, log_response([stroke_event([(200, 100), (500, 100)], "red")])).correct
    pieces = [stroke_event([(100, 100), (300, 100)], "red"), stroke_event([(400, 100), (500, 100)], "red")]
    assert check_ruler(q, log_response(pieces)).correct
    assert check_ruler(q, log_response([stroke_event([(100, 100), (300, 100)], "red")])).reason == "wrong_fraction"
    assert check_ruler(q, log_response([stroke_event([(100, 100), (400, 100)], "blue")])).reason == "wrong_ink"


def test_perimeter_sentences() -> None:
    q = ruler(task="perimeter", shapes=[{"id": "a", "w": 4, "h": 4, "at": [100, 100]}])
    sides = {f"len.a.{n}": 4 for n in range(1, 5)}
    for said in ("4\u00d74=16", "4+4+4+4=16", "4 x 4 = 16 cm", "2\u00d74+2\u00d74=16"):
        assert check_ruler(q, log_response([], sides | {"sum.a": said})).correct, said
    for said in ("4+4+4=16", "8+8=16", "4+4+4+4=15", "1" * 5000, "4=4"):
        assert check_ruler(q, log_response([], sides | {"sum.a": said})).reason == "wrong_sentence", said


def test_the_two_places_must_differ() -> None:
    chain = [{"object": "flower", "from": "ant", "cm": 4}, {"object": "grass", "from": "flower", "cm": 2}]
    q = ruler(task="place", place={"origin": [500, 200], "chain": chain, "ask": ["nearest", "furthest"]})
    good = example_ruler(q)
    assert good["inputs"] == {"nearest": 2, "furthest": 6}
    same = [{**e, "at": [next(f for f in good["events"] if f["line"] == "l1" and f["object"] == e["object"])["at"][0], e["at"][1]]} for e in good["events"]]  # fmt: skip
    assert check_ruler(q, good | {"events": same}).reason == "same_as_other"


# -------------------------------------------------------------------------------------------------------- draw and cut

GRID = {"cols": 24, "rows": 16}
STEP = 37.5


def draw_cut(**kw: Any) -> DrawCutParams:
    return DrawCutParams.model_validate(kw)


def figure(item: str, *dots: tuple[int, int]) -> list[dict[str, Any]]:
    at = [(50 + x * STEP, 50 + y * STEP) for x, y in dots]
    return [seg(a, b, item=item) for a, b in zip(at, [*at[1:], at[0]], strict=True)]


def box(item: str, w: int, h: int, x: int = 0, y: int = 0) -> list[dict[str, Any]]:
    return figure(item, (x, y), (x + w, y), (x + w, y + h), (x, y + h))


def test_octagon() -> None:
    q = draw_cut(task="shape", grid=GRID, items=[{"id": "a"}], shape={"sides": 8})
    assert check_draw_cut(q, example_draw_cut(q)).correct
    seven = figure("a", (0, 0), (2, 0), (4, 1), (4, 3), (3, 4), (1, 4), (0, 2))
    assert check_draw_cut(q, log_response(seven)).reason == "wrong_sides"
    assert check_draw_cut(q, log_response(seven[:-1])).reason == "open"
    bow = figure("a", (0, 0), (4, 4), (4, 0), (0, 4))
    assert check_draw_cut(q, log_response(bow)).reason == "crossing"


def test_gardens_of_24_and_a_given_size() -> None:
    q = draw_cut(task="shape", grid=GRID, items=[{"id": "a"}, {"id": "b"}], shape={"class": "rectangle", "area": 24, "distinct": 2})  # fmt: skip
    assert check_draw_cut(q, log_response(box("a", 4, 6) + box("b", 3, 8, x=6))).correct
    assert check_draw_cut(q, log_response(box("a", 4, 6) + box("b", 6, 4, x=6))).reason == "repeated"
    assert check_draw_cut(q, log_response(box("a", 5, 5) + box("b", 3, 8, x=6))).reason == "wrong_area"
    assert check_draw_cut(q, log_response(box("a", 4, 6) + box("b", 3, 8, x=2))).reason == "crossing"
    size = draw_cut(task="shape", grid=GRID, items=[{"id": "a"}], shape={"congruent": [3, 4]})
    assert check_draw_cut(size, log_response(box("a", 4, 3, x=5, y=5))).correct
    assert check_draw_cut(size, log_response(box("a", 2, 6))).reason == "wrong_size"
    tilted = draw_cut(task="shape", grid=GRID, items=[{"id": "a"}], shape={"congruent": [5, 10]})
    assert check_draw_cut(tilted, log_response(figure("a", (6, 0), (9, 4), (1, 10), (0, 2)))).correct is False
    assert check_draw_cut(tilted, log_response(figure("a", (6, 0), (9, 4), (1, 10), (-2, 6)))).correct is False
    assert check_draw_cut(tilted, log_response(figure("a", (8, 0), (11, 4), (3, 10), (0, 6)))).correct


def test_given_sides_need_a_witness_only_when_none_can_be_built() -> None:
    given = [{"id": "a", "given": [[[0, 0], [3, 0]], [[0, 0], [0, 3]]]}]
    with pytest.raises(ValidationError, match="witness"):
        draw_cut(task="shape", grid=GRID, items=given, shape={"sides": 3})
    witness = log_response(figure("a", (0, 0), (3, 0), (0, 3))[1:2])
    q = draw_cut(task="shape", grid=GRID, items=given, shape={"sides": 3}, witness=witness)
    assert check_draw_cut(q, witness).correct
    assert check_draw_cut(q, log_response([])).reason == "empty"


def rect(w: int, h: int) -> list[list[int]]:
    return [[100, 100], [100 + w, 100], [100 + w, 100 + h], [100, 100 + h]]


def test_quarter_a_round_cheese() -> None:
    q = draw_cut(task="cut", items=[{"id": "a", "outline": {"center": [500, 350], "r": 200}}], cut={"lines": 3, "want": {"parts": 4, "equal": True}})  # fmt: skip

    def cut(turn: float, off: float = 0) -> dict[str, Any]:
        events: list[dict[str, Any]] = []
        for angle, shift in ((turn, 0.0), (turn + 90, off)):
            dx, dy = math.cos(math.radians(angle)) * 210, math.sin(math.radians(angle)) * 210
            events.append(seg((500 - dx + shift, 350 - dy), (500 + dx + shift, 350 + dy)))
        return log_response(events)

    for turn in (0, 17, 45, 80):
        assert check_draw_cut(q, cut(turn)).correct, turn
    assert check_draw_cut(q, cut(0, 60)).reason == "unequal"
    assert check_draw_cut(q, log_response([seg((500, 150), (500, 350))])).reason == "incomplete"


def test_six_pieces_halves_and_a_ribbon() -> None:
    bar = draw_cut(task="cut", items=[{"id": "a", "outline": rect(600, 400)}], cut={"lines": 3, "want": {"parts": 6, "equal": True}})  # fmt: skip
    assert check_draw_cut(bar, example_draw_cut(bar)).correct
    half = draw_cut(task="cut", items=[{"id": "a", "outline": rect(600, 200)}], cut={"want": {"parts": 2, "equal": True}})  # fmt: skip
    assert check_draw_cut(half, log_response([seg((100, 100), (700, 300))])).correct
    assert check_draw_cut(half, log_response([seg((370, 90), (370, 310))])).reason == "unequal"
    ribbon = draw_cut(task="cut", items=[{"id": "a", "outline": rect(500, 50)}], cut={"want": {"lengths_diff": 2, "boxes": True}})  # fmt: skip
    for at, ok in ((4, True), (6, True), (5, False)):
        response = log_response([seg((100 + 50 * at, 80), (100 + 50 * at, 170))], {"a.1": at, "a.2": 10 - at})
        assert check_draw_cut(ribbon, response).correct is ok, at


def test_a_square_from_a_rectangle_and_a_shaded_triangle() -> None:
    square = draw_cut(task="cut", items=[{"id": "a", "outline": rect(500, 300)}], cut={"want": {"square": True}, "shade": "square"})  # fmt: skip
    for x in (400, 300):
        fill = {"type": "fill", "item": "a", "at": [250 if x == 400 else 450, 250]}
        assert check_draw_cut(square, log_response([seg((x, 100), (x, 400)), fill])).correct, x
    assert check_draw_cut(square, log_response([seg((400, 100), (400, 400))])).reason == "wrong_shade"
    assert check_draw_cut(square, log_response([seg((350, 100), (350, 400))])).reason == "wrong_shape"
    for other in (3, 4, 5):
        q = draw_cut(task="cut", items=[{"id": "a", "outline": rect(400, 300)}], cut={"want": {"sides": [3, other]}, "shade": "triangle"})  # fmt: skip
        assert check_draw_cut(q, example_draw_cut(q)).correct, other


def test_equal_sides_share_an_ink() -> None:
    ring = [(200, 200), (500, 200), (500, 300), (200, 300)]
    edges = [{"id": f"e{n}", "shape": "a", "path": [ring[n], ring[(n + 1) % 4]]} for n in range(4)]
    q = draw_cut(task="edges", edges=edges, rule="equal_length", inks=["red", "blue"])

    def inked(*inks: str) -> dict[str, Any]:
        return log_response([stroke_event(edges[n]["path"], ink) for n, ink in enumerate(inks)])  # type: ignore[arg-type]

    assert check_draw_cut(q, inked("red", "blue", "red", "blue")).correct
    assert check_draw_cut(q, inked("blue", "red", "blue", "red")).correct
    assert check_draw_cut(q, inked("red", "red", "red", "red")).reason == "same_ink_unequal"
    assert check_draw_cut(q, inked("red", "blue", "blue", "red")).reason == "split_equal"
    assert check_draw_cut(q, inked("red", "blue", "red")).reason == "missing_edge"


# ------------------------------------------------------------------------------------------------------------- arrange


def pose(name: str, x: float, y: float, turn: float = 0, flip: bool = False) -> dict[str, Any]:
    return {"piece": name, "at": [x, y], "turn": turn, "flip": flip}


def attempts(*rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {"attempts": [{"poses": r} for r in rows]}


def test_joining_two_triangles() -> None:
    gen = ArrangePiecesGenerator()
    q = gen.question(gen.params_model.model_validate({"task": "join"}), random.Random(1))  # noqa: S311
    assert q.witness is not None
    first = q.witness["attempts"][0]
    twice = check_arrange_pieces(q, {"attempts": [first, first, first]})
    assert (twice.correct, twice.reason) == (False, "repeated")
    apart = attempts([pose("t-1", 0, 0), pose("t-2", 600, 600)])
    assert check_arrange_pieces(q, apart).reason == "not_joined"
    assert check_arrange_pieces(q, attempts([pose("t-1", 0, 0), pose("t-2", 0, 0)])).reason == "overlap"


def test_four_squares_make_a_square_not_a_row() -> None:
    gen = ArrangePiecesGenerator()
    q = gen.question(gen.params_model.model_validate({"task": "outline"}), random.Random(0))  # noqa: S311
    u = q.pieces[0].polygon[1][0]
    square = [pose("s-1", 0, 0), pose("s-2", u + 2, 0), pose("s-3", 0, u - 2), pose("s-4", u, u)]
    assert check_arrange_pieces(q, attempts(square)).correct
    row = [pose(f"s-{n + 1}", n * u, 0) for n in range(4)]
    assert check_arrange_pieces(q, attempts(row)).reason == "wrong_shape"
    apart = [pose(f"s-{n + 1}", n * u * 2, 0) for n in range(4)]
    assert check_arrange_pieces(q, attempts(apart)).reason == "gap"


def test_rabbits_in_a_row_are_short_of_an_ear() -> None:
    gen = ArrangePiecesGenerator()
    q = gen.question(gen.params_model.model_validate({"task": "match"}), random.Random(0))  # noqa: S311
    row = [pose(f"r-{n + 1}", 100 + 125 * n, 100) for n in range(3)]
    assert check_arrange_pieces(q, attempts(row)).reason == "ear_missing"


def test_the_printed_floor() -> None:
    q = ArrangePiecesParams.model_validate({"task": "tile", "floor": {"cols": 12, "rows": 5}})

    def tile(ink: str, x: int, y: int, w: int, h: int) -> dict[str, Any]:
        return {"ink": ink, "cell": [x, y], "w": w, "h": h}

    tiles = [tile("red", x, 0, 1, 1) for x in range(12)]
    tiles += [tile("yellow", x, y, 2, 1) for x in range(0, 12, 2) for y in (1, 2)]
    tiles += [tile("blue", x, 3, 2, 2) for x in range(0, 12, 2)]
    counts = {"R": 12, "Y": 12, "B": 6}
    assert check_arrange_pieces(q, {"tiles": tiles, "inputs": counts}).correct
    assert check_arrange_pieces(q, {"tiles": tiles[1:], "inputs": counts}).reason == "gap"
    assert check_arrange_pieces(q, {"tiles": [*tiles, tiles[0]], "inputs": counts}).reason == "overlap"
    one_ink = [{**t, "ink": "red" if t["ink"] == "yellow" else t["ink"]} for t in tiles]
    assert check_arrange_pieces(q, {"tiles": one_ink, "inputs": counts}).reason == "wrong_ink"
    assert check_arrange_pieces(q, {"tiles": tiles, "inputs": {**counts, "B": 7}}).reason == "wrong_count"
    with pytest.raises(ValidationError, match="tiled"):
        ArrangePiecesParams.model_validate({"task": "tile", "floor": {"cols": 2, "rows": 2}})


def test_two_sticks_moved() -> None:
    spec = matchstick_board("XX=I+I.", moves=2)
    solved = matchstick_board("X.=I+IX").sticks
    one = matchstick_board("XX=I+II").sticks
    assert spec.sticks
    assert solved
    assert one
    assert grade(spec, {"sticks": list(solved.preset)}).verdict.correct
    assert grade(spec, {"sticks": list(one.preset)}).verdict.reason == "moves"


# ------------------------------------------------------------------------------------------------------------ symmetry


def mirror(**kw: Any) -> MirrorFoldParams:
    return MirrorFoldParams.model_validate(kw)


def square_of(x: int, y: int, s: int) -> list[list[int]]:
    return [[x, y], [x + s, y], [x + s, y + s], [x, y + s]]


def axis_line(a: tuple[int, int], b: tuple[int, int], item: str = "a") -> dict[str, Any]:
    return {"type": "axis", "item": item, "a": list(a), "b": list(b)}


def test_mirror_lines_of_a_shaded_square() -> None:
    corners = [{"polygon": square_of(300, 200, 100), "fill": "red"}, {"polygon": square_of(400, 300, 100), "fill": "red"}]  # fmt: skip
    q = mirror(task="axes", items=[{"id": "a", "outline": square_of(300, 200, 200), "regions": corners}], count_box=True)  # fmt: skip
    down, up = axis_line((300, 200), (500, 400)), axis_line((300, 400), (500, 200))
    assert check_mirror_fold(q, log_response([down, up], {"a": 2})).correct
    upright = axis_line((400, 200), (400, 400))
    assert check_mirror_fold(q, log_response([down, up, upright], {"a": 2})).reason == "false_axis"
    assert check_mirror_fold(q, log_response([down], {"a": 2})).reason == "missing_axis"
    assert check_mirror_fold(q, log_response([down, down, up], {"a": 3})).reason == "wrong_count"


@pytest.mark.parametrize(
    ("outline", "count"),
    [
        ([[300, 200], [500, 200], [550, 350], [250, 350]], 1),  # trapezium
        ([[300, 200], [600, 200], [600, 350], [300, 350]], 2),  # rectangle
        ([[300, 200], [500, 200], [600, 350], [300, 350]], 0),  # right trapezium
        (square_of(300, 200, 150), 4),
        ([[400, 100], [500, 300], [400, 500], [300, 300]], 2),  # rhombus
        ([[300, 200], [500, 200], [580, 350], [380, 350]], 0),  # parallelogram
    ],
)
def test_axes_of_quadrilaterals(outline: list[list[int]], count: int) -> None:
    q = mirror(task="axes", items=[{"id": "a", "outline": outline}], count_box=True)
    assert MirrorFoldGenerator().example(q)["inputs"] == {"a": count}
    if not count:
        assert check_mirror_fold(q, {}).correct
        assert check_mirror_fold(q, log_response([axis_line((300, 200), (580, 350))])).reason == "false_axis"


def test_designs_are_symmetrical_and_not_copies() -> None:
    q = mirror(task="design", grid={"cols": 4, "rows": 4}, cells=4, designs={"need": 2, "max": 4}, draw_axis=True)

    def design(box_: str, cells: list[tuple[int, int]], axis: tuple[tuple[int, int], tuple[int, int]]) -> list[dict[str, Any]]:  # fmt: skip
        fills = [{"type": "fill", "item": box_, "cell": list(c), "ink": "red"} for c in cells]
        return [*fills, axis_line(*axis, item=box_)]

    u = 150
    row = [(0, 0), (1, 0), (2, 0), (3, 0)]
    upright = ((50 + 2 * u, 50), (50 + 2 * u, 50 + u))
    block = [(0, 0), (1, 0), (0, 1), (1, 1)]
    level = ((50, 50 + u), (50 + 2 * u, 50 + u))
    assert check_mirror_fold(q, log_response(design("g1", row, upright) + design("g2", block, level))).correct
    column = [(1, 0), (1, 1), (1, 2), (1, 3)]
    turned = ((50 + u, 50 + 2 * u), (50 + 2 * u, 50 + 2 * u))
    assert check_mirror_fold(q, log_response(design("g1", row, upright) + design("g2", column, turned))).reason == "repeated"  # fmt: skip
    assert check_mirror_fold(q, log_response(design("g1", row[:3], upright))).reason == "wrong_count"
    assert check_mirror_fold(q, log_response(design("g1", [(0, 0), (1, 0), (2, 0), (0, 1)], upright))).reason == "not_symmetric"  # fmt: skip


def test_butterfly_wings() -> None:
    wings = [
        {"id": "l", "polygon": [[200, 200], [350, 250], [250, 350]]},
        {"id": "r", "polygon": [[600, 200], [450, 250], [550, 350]]},
    ]
    q = mirror(task="design", grid={"cols": 2, "rows": 2, "boxes": 1}, regions=wings)
    fill = [{"type": "fill", "item": "g1", "region": i, "ink": "red"} for i in "lr"]
    assert check_mirror_fold(q, log_response(fill)).correct
    assert check_mirror_fold(q, log_response(fill[:1])).reason == "not_symmetric"


def test_a_translated_piece_is_not_a_mirror_image() -> None:
    gen = MirrorFoldGenerator()
    q = gen.question(gen.params_model.model_validate({"task": "piece"}), random.Random(0))  # noqa: S311
    assert q.placed
    slid = {"type": "piece", "id": "t", "at": [700 - q.placed.at[0] + 300, q.placed.at[1]], "turn": q.placed.turn}
    assert check_mirror_fold(q, log_response([slid])).reason == "not_mirrored"
    assert check_mirror_fold(q, log_response([{**slid, "id": "z"}])).reason == "invalid_value"


def test_colours_across_two_axes() -> None:
    item = {"id": "a", "axis": [[500, 100], [500, 600]], "second_axis": [[200, 350], [800, 350]], "fills": [{"polygon": square_of(350, 200, 100), "ink": "red"}]}  # fmt: skip
    q = mirror(task="half", items=[item])
    good = MirrorFoldGenerator().example(q)
    assert check_mirror_fold(q, good).correct
    blue = {**good, "events": [{**e, "ink": "blue"} for e in good["events"]]}
    assert check_mirror_fold(q, blue).reason == "wrong_colour"
    assert check_mirror_fold(q, {**good, "events": good["events"][:12]}).reason == "incomplete"
    assert check_mirror_fold(q, {}).reason == "invalid_value" or check_mirror_fold(q, {}).reason == "empty"
