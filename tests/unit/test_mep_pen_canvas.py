"""Pen-canvas engine and `strata.maths.pen_canvas@1`: the spec's examples, acceptance checks and hostile input."""

import json
import math
import random
from typing import Any, cast

import pytest
from pydantic import ValidationError

from strata_python import pen_canvas as surface
from strata_python.maths.pen_canvas import PenCanvasGenerator, PenCanvasParams, check_canvas
from strata_python.templates.model import EmptyModel, Step, VerificationContext, Wording

Events = list[dict[str, Any]]
XY = tuple[float, float]


def square(cx: float, cy: float, r: float = 50) -> list[XY]:
    return [(cx - r, cy - r), (cx + r, cy - r), (cx + r, cy + r), (cx - r, cy + r)]


def obj(ident: str, x: float, y: float = 200, **extra: Any) -> dict[str, Any]:
    return {"id": ident, "kind": extra.pop("kind", "thing"), "shape": square(x, y), **extra}


def make(objects: list[dict[str, Any]], tasks: list[dict[str, Any]], **extra: Any) -> surface.CanvasParams:
    regions = extra.pop("regions", [])
    body = {"tools": ["pen", "fill", "eraser"], "inks": ["red", "yellow", "black"], **extra}
    return surface.CanvasParams.model_validate(
        {"scene": {"objects": objects, "regions": regions}, "tasks": tasks, **body}
    )


class Sheet:
    """Records events the way the component does."""

    def __init__(self) -> None:
        self.events: Events = []

    def add(self, type_: str, t: float | None = None, **data: Any) -> int:
        seq = len(self.events) + 1
        self.events.append({"seq": seq, "t": seq * 3000 if t is None else t, "type": type_, **data})
        return seq

    def line(
        self, *points: XY, inkname: str = "black", pointer: str = "pen", t: float | None = None, ms: int = 200
    ) -> int:
        timed = [[x, y, ms * i / max(1, len(points) - 1), 0.5] for i, (x, y) in enumerate(points)]
        return self.add("stroke", t=t, pointer=pointer, ink=inkname, points=timed)

    def fill(self, target: str, inkname: str) -> int:
        return self.add("fill", object=target, ink=inkname)

    @property
    def response(self) -> dict[str, Any]:
        return {"kind": "canvas", "version": 1, "events": self.events, "submittedAt": 9000}


def one(params: surface.CanvasParams, sheet: Sheet) -> surface.TaskResult:
    return surface.interpret(params, sheet.response).tasks[0]


# -------------------------------------------------------------------------------- worked examples

COLOUR = make(
    [obj(f"a{i}", 100 + 150 * i) for i in range(1, 6)],
    [
        {
            "id": "t",
            "type": "colour",
            "targets": [f"a{i}" for i in range(1, 6)],
            "rule": {"counts": {"red": 2, "yellow": 3}},
        }
    ],
)


def test_example_1_colour_counts() -> None:
    good = Sheet()
    for i in range(1, 6):
        good.fill(f"a{i}", "red" if i <= 2 else "yellow")
    assert surface.accepts(COLOUR, good.response)
    bad = Sheet()
    for i in range(1, 6):
        bad.fill(f"a{i}", "red" if i <= 3 else "yellow")
    result = one(COLOUR, bad)
    assert (result.ok, result.reason, result.facts["counts"]) == (False, "wrong_count", {"red": 3, "yellow": 2})
    assert surface.feedback(COLOUR, bad.response)["message"] == "Count the red ones again."


JOIN = make(
    [obj("p1", 100, 100), obj("p2", 100, 400), obj("s1", 800, 100), obj("s2", 800, 400)],
    [
        {
            "id": "t",
            "type": "join",
            "left": ["p1", "p2"],
            "right": ["s1", "s2"],
            "pairs": [["p1", "s1"], ["p1", "s2"], ["p2", "s1"], ["p2", "s2"]],
            "oneToOne": True,
        }
    ],
)


def test_example_2_one_to_one_join() -> None:
    good = Sheet()
    good.line((100, 100), (800, 400))
    good.line((800, 100), (100, 400))  # either direction
    assert surface.accepts(JOIN, good.response)
    bad = Sheet()
    bad.line((100, 100), (800, 100))
    bad.line((100, 400), (800, 100))
    result = one(JOIN, bad)
    assert (result.reason, result.highlight) == ("reused", ["s1"])


def test_join_edges() -> None:
    sheet = Sheet()
    sheet.line((100, 100), (800, 100))
    assert one(JOIN, sheet).reason == "missing"
    sheet.line((100, 100), (800, 100))  # the same pair twice counts once
    assert one(JOIN, sheet).facts["pairs"] == [["p1", "s1"]]
    sheet.line((100, 100), (100, 400))  # two on the same side
    assert one(JOIN, sheet).reason == "mismatch"
    lost = Sheet()
    lost.line((100, 100), (500, 600))  # an end on nothing is ignored
    assert one(JOIN, lost).status == "empty"


def test_join_by_attribute() -> None:
    params = make(
        [obj("l1", 100, group="a"), obj("r1", 500, group="a"), obj("r2", 800, group="b")],
        [{"id": "t", "type": "join", "left": ["l1"], "right": ["r1", "r2"], "by": "group"}],
    )
    good, bad = Sheet(), Sheet()
    good.line((100, 200), (500, 200))
    bad.line((100, 200), (800, 200))
    assert surface.accepts(params, good.response)
    assert one(params, bad).reason == "mismatch"
    assert "group" not in json.dumps(surface.stimulus(params))


# -------------------------------------------------------------------------------- replay


def test_undo_clear_and_eraser_change_the_facts() -> None:
    sheet = Sheet()
    red = sheet.fill("a1", "red")
    sheet.fill("a2", "red")
    undo = sheet.add("undo", target=red)
    assert surface.replay(COLOUR, sheet.response).fills == {"a2": "red"}
    sheet.events.pop()
    assert undo == 3
    erase = sheet.add("erase", targets=[red])
    assert surface.replay(COLOUR, sheet.response).fills == {"a2": "red"}
    sheet.add("undo", target=erase)
    assert surface.replay(COLOUR, sheet.response).fills == {"a1": "red", "a2": "red"}
    clear = sheet.add("clear")
    assert surface.replay(COLOUR, sheet.response).fills == {}
    sheet.add("undo", target=clear)
    assert len(surface.replay(COLOUR, sheet.response).fills) == 2


def test_fill_twice_clears_and_other_ink_replaces() -> None:
    sheet = Sheet()
    sheet.fill("a1", "red")
    sheet.fill("a1", "red")
    assert surface.replay(COLOUR, sheet.response).fills == {}
    sheet.fill("a1", "red")
    sheet.fill("a1", "yellow")
    assert surface.replay(COLOUR, sheet.response).fills == {"a1": "yellow"}


def test_unstamp() -> None:
    sheet = Sheet()
    sheet.add("stamp", id="s1", kind="dot", at=[10, 10])
    sheet.add("unstamp", id="s1")
    stamped = COLOUR.model_copy(update={"tools": ["stamp"], "stamp": surface.Stamp(kind="dot")})
    assert surface.replay(stamped, sheet.response).stamps == []


def test_palm_touch_during_pen_writing_leaves_no_mark() -> None:
    sheet = Sheet()
    sheet.line((100, 100), (200, 100), t=1000, ms=1000)
    sheet.line((300, 300), (360, 360), pointer="touch", t=1500)  # during
    sheet.line((300, 300), (360, 360), pointer="touch", t=3900)  # under 2 s after
    sheet.line((300, 500), (360, 560), pointer="touch", t=4100)  # over 2 s after
    state = surface.replay(COLOUR, sheet.response)
    assert [s.seq for s in state.strokes] == [1, 4]


def test_noise_and_deliberate_dot() -> None:
    sheet = Sheet()
    sheet.line((10, 10), (11, 10), ms=100)
    sheet.line((50, 50), (51, 50), ms=900)
    assert [s.seq for s in surface.replay(COLOUR, sheet.response).strokes] == [1]


def test_replays_identically_and_order_is_by_seq() -> None:
    sheet = Sheet()
    for i in range(1, 6):
        sheet.fill(f"a{i}", "red" if i <= 2 else "yellow")
    again = json.loads(json.dumps(sheet.response))
    again["events"].reverse()
    assert surface.interpret(COLOUR, sheet.response) == surface.interpret(COLOUR, again)


# -------------------------------------------------------------------------------- colour


def scribble(sheet: Sheet, x: float, y: float, inkname: str, rows: int) -> None:
    for i in range(rows):
        sheet.line((x - 45, y - 40 + 22 * i), (x + 45, y - 40 + 22 * i), inkname=inkname)


def test_pen_colouring_needs_a_quarter_and_the_most_ink_wins() -> None:
    params = make([obj("a", 200)], [{"id": "t", "type": "colour", "targets": ["a"], "rule": {"ids": {"a": "red"}}}])
    little = Sheet()
    scribble(little, 200, 200, "red", 1)  # 90x20 of 100x100 = under 25%
    assert one(params, little).status == "empty"
    enough = Sheet()
    scribble(enough, 200, 200, "red", 2)
    assert surface.accepts(params, enough.response)
    mixed = Sheet()
    scribble(mixed, 200, 200, "red", 2)
    scribble(mixed, 200, 200, "yellow", 4)
    assert one(params, mixed).facts["colours"] == {"a": "yellow"}


def test_colour_others_blank_compare_any() -> None:
    objects = [obj("a", 100), obj("b", 300), obj("c", 500), obj("z", 800)]
    rule = {"compare": ["red", ">", "yellow"], "total": 3}
    params = make(objects, [{"id": "t", "type": "colour", "targets": ["a", "b", "c"], "rule": rule}])
    sheet = Sheet()
    sheet.fill("a", "red")
    sheet.fill("b", "red")
    sheet.fill("c", "yellow")
    assert surface.accepts(params, sheet.response)
    sheet.fill("z", "black")
    assert one(params, sheet).reason == "coloured_extra"
    ignoring = make(
        objects, [{"id": "t", "type": "colour", "targets": ["a", "b", "c"], "rule": rule, "others": "ignore"}]
    )
    assert surface.accepts(ignoring, sheet.response)
    sheet.fill("a", "yellow")
    assert one(params, sheet).reason == "wrong_comparison"
    free = make(objects, [{"id": "t", "type": "colour", "targets": ["a"]}])
    assert (one(free, Sheet()).ok, one(free, Sheet()).status) == (None, "empty")
    assert one(free, sheet).status == "done"


# -------------------------------------------------------------------------------- place

BOX = [{"id": "box", "polygon": square(500, 350, 200)}]


def place(count: Any, **extra: Any) -> surface.CanvasParams:
    return make(
        [obj("plate", 900, 600, kind="decor")],
        [{"id": "t", "type": "place", "region": "box", "count": count, **extra}],
        regions=BOX,
        tools=["pen", "stamp"],
        stamp={"kind": "dot"},
    )


def test_place_counts_marks_merges_close_strokes_and_ignores_outside() -> None:
    params = place(2)
    sheet = Sheet()
    sheet.line((400, 300), (440, 300), t=0)
    sheet.line((442, 300), (480, 300), t=500)  # one mark
    sheet.add("stamp", id="s1", kind="dot", at=[600, 400])
    sheet.line((900, 100), (950, 100))  # outside
    assert surface.accepts(params, sheet.response)
    sheet.add("stamp", id="s2", kind="dot", at=[550, 400])
    assert one(params, sheet).reason == "too_many"


def test_sticks_are_not_merged() -> None:
    sheet = Sheet()
    for i in range(3):
        sheet.line((400 + 10 * i, 300), (400 + 10 * i, 380), t=i * 100, ms=50)
    assert one(place(3, mark="stroke"), sheet).facts["count"] == 3
    assert one(place(3), sheet).facts["count"] == 1


def test_place_range_ink_and_free() -> None:
    sheet = Sheet()
    sheet.line((400, 300), (440, 300), inkname="red")
    assert surface.accepts(place({"min": 1, "max": 3}), sheet.response)
    assert one(place(1, ink="yellow"), sheet).reason == "wrong_ink"
    assert one(place(2), sheet).reason == "too_few"
    assert one(place(None), sheet).status == "done"
    blank = one(place(None), Sheet())
    assert (blank.ok, blank.status) == (None, "empty")


# -------------------------------------------------------------------------------- select


def select(mark: str, correct: list[str] | None = None) -> surface.CanvasParams:
    return make(
        [obj("a", 200), obj("b", 500), obj("c", 800)],
        [{"id": "t", "type": "select", "targets": ["a", "b", "c"], "correct": correct or ["a"], "mark": mark}],
    )


def ring(sheet: Sheet, cx: float, cy: float = 200, r: float = 70) -> None:
    sheet.line(*[(cx + r * math.cos(i / 5), cy + r * math.sin(i / 5)) for i in range(32)])


def test_ring() -> None:
    sheet = Sheet()
    ring(sheet, 200)
    assert surface.accepts(select("ring"), sheet.response)
    ring(sheet, 800)
    assert one(select("ring"), sheet).reason == "extra"
    big = Sheet()
    ring(big, 350, r=250)
    assert one(select("ring"), big).reason == "ambiguous"
    tick = Sheet()
    tick.line((180, 200), (200, 220), (230, 180))
    assert one(select("ring"), tick).status == "empty"


def test_tick_cross_underline_and_any() -> None:
    tick = Sheet()
    tick.line((180, 200), (200, 220), (230, 180))
    assert surface.accepts(select("tick"), tick.response)
    cross = Sheet()
    cross.line((170, 170), (230, 230), t=0)
    cross.line((230, 170), (170, 230), t=400)
    assert surface.accepts(select("cross"), cross.response)
    under = Sheet()
    under.line((160, 275), (240, 275))
    assert surface.accepts(select("underline"), under.response)
    assert surface.accepts(select("any"), under.response)
    tap = Sheet()
    tap.line((200, 200), ms=80)
    assert surface.accepts(select("any"), tap.response)
    assert one(select("tick"), tap).status == "empty"
    filled = Sheet()
    filled.fill("a", "red")
    assert surface.accepts(select("any"), filled.response)


def test_select_missing_wrong_and_free() -> None:
    sheet = Sheet()
    sheet.line((200, 200), ms=50)
    assert one(select("any", ["a", "b"]), sheet).reason == "missing"
    assert one(select("any", ["b"]), sheet).reason == "wrong_choice"
    free = make([obj("a", 200)], [{"id": "t", "type": "select", "targets": ["a"]}])
    assert one(free, sheet).status == "done"
    assert one(free, Sheet()).ok is None


# -------------------------------------------------------------------------------- trace


def trace(name: str = "1", **extra: Any) -> surface.CanvasParams:
    paths = surface.digit_paths(name, 300, 100, 400)
    regions = extra.pop("regions", [])
    return make(
        [{"id": "g", "kind": "guide", "shape": paths[0], "line": True}],
        [{"id": "t", "type": "trace", "paths": paths, **extra}],
        regions=regions,
    )


def follow(sheet: Sheet, path: list[XY], dx: float = 0) -> None:
    sheet.line(*[(x + dx, y) for x, y in path])


@pytest.mark.parametrize("name", [*"0123456789", "square", "triangle", "circle"])
def test_tracing_each_template_passes_and_reversing_is_caught(name: str) -> None:
    params = trace(name, ordered=True)
    paths = surface.digit_paths(name, 300, 100, 400)
    good, back = Sheet(), Sheet()
    for path in paths:
        follow(good, surface.resample(path, 20))
        follow(back, list(reversed(surface.resample(path, 20))))
    assert surface.accepts(params, good.response), one(params, good)
    assert one(params, back).reason in ("wrong_start", "wrong_direction")


def test_trace_coverage_tolerance_and_scribble() -> None:
    paths = surface.digit_paths("1", 300, 100, 400)
    params = trace("1")
    near, half, scrawl = Sheet(), Sheet(), Sheet()
    follow(near, surface.resample(paths[0], 20), dx=20)
    assert surface.accepts(params, near.response)
    follow(half, paths[0][:2])
    assert one(params, half).reason == "incomplete"
    follow(scrawl, surface.resample(paths[0], 20))
    for i in range(20):
        scrawl.line((300, 100 + 20 * i), (600, 100 + 20 * i))
    assert one(params, scrawl).reason == "off_line"
    assert one(params, Sheet()).status == "empty"


def test_freehand_copies() -> None:
    cells = [{"id": f"t-copy{k}", "polygon": square(150 + 300 * (k - 1), 600, 90)} for k in (1, 2)]
    params = trace("1", copies=2, regions=cells)
    paths = surface.digit_paths("1", 300, 100, 400)

    def copy(sheet: Sheet, cell: int, name: str) -> None:
        for path in surface.digit_paths(name, 110 + 300 * (cell - 1), 540, 120):
            follow(sheet, surface.resample(path, 10))

    sheet = Sheet()
    follow(sheet, surface.resample(paths[0], 20))
    copy(sheet, 1, "1")
    assert one(params, sheet).reason == "copy_missing"
    copy(sheet, 2, "1")
    assert surface.accepts(params, sheet.response), one(params, sheet)
    wrong = Sheet()
    follow(wrong, surface.resample(paths[0], 20))
    wrong.line((60, 600), (240, 600))  # a flat line is not a one
    copy(wrong, 2, "1")
    assert one(params, wrong).reason == "copy_shape"
    lax = trace("1", copies=2, regions=cells, check_copies=False)
    assert surface.accepts(lax, wrong.response)


def test_trace_without_a_reference_is_never_wrong() -> None:
    params = make([obj("g", 200)], [{"id": "t", "type": "trace"}])
    assert (one(params, Sheet()).ok, one(params, Sheet()).status) == (None, "empty")
    sheet = Sheet()
    sheet.line((0, 0), (900, 600))
    assert one(params, sheet).status == "done"


# -------------------------------------------------------------------------------- route

ROUTE = make(
    [obj("start", 100, 350), obj("end", 900, 350)],
    [
        {
            "id": "t",
            "type": "route",
            "corridor": [(100, 300), (900, 300), (900, 400), (100, 400)],
            "start": "start",
            "end": "end",
        }
    ],
)


def test_route() -> None:
    good, back, out, short, parts = Sheet(), Sheet(), Sheet(), Sheet(), Sheet()
    good.line((100, 350), (900, 350))
    back.line((900, 360), (100, 340))
    out.line((100, 350), (500, 500), (900, 350))
    short.line((100, 350), (500, 350))
    parts.line((100, 350), (500, 350))
    parts.line((505, 350), (900, 350))
    assert surface.accepts(ROUTE, good.response)
    assert surface.accepts(ROUTE, back.response)
    assert surface.accepts(ROUTE, parts.response)
    assert one(ROUTE, out).reason == "left_path"
    assert one(ROUTE, short).reason == "not_connected"
    assert one(ROUTE, Sheet()).status == "empty"


# -------------------------------------------------------------------------------- hostile input


def stroke(**extra: Any) -> dict[str, Any]:
    return {"seq": 1, "t": 0, "type": "stroke", "pointer": "pen", "ink": "black", "points": [[1, 1, 0, 0.5]], **extra}


def body(*events: Any) -> dict[str, Any]:
    return {"kind": "canvas", "version": 1, "events": list(events)}


@pytest.mark.parametrize(
    "response",
    [
        None,
        [],
        "canvas",
        {},
        {"kind": "canvas", "version": True, "events": []},
        {"kind": "canvas", "version": 1, "events": {}},
        body(5),
        body({"seq": True, "type": "clear"}),
        body({"seq": 1, "type": "clear"}, {"seq": 1, "type": "clear"}),
        body({"seq": 1, "t": float("nan"), "type": "clear"}),
        body(stroke(points=[[float("inf"), 0]])),
        body(stroke(points=[[10**400, 0]])),
        body(stroke(points=[[True, 0]])),
        body(stroke(points=[[1]])),
        body(stroke(points=[])),
        body(stroke(pointer="elbow")),
        body(stroke(ink="green")),
        body(stroke(points=[[1, 1, -1, 0.5]])),
        body(stroke(points=[[1, 1, 0, 2]])),
        body({"seq": 1, "type": "fill", "object": "nope", "ink": "red"}),
        body({"seq": 1, "type": "fill", "object": ["a1"], "ink": "red"}),
        body({"seq": 1, "type": "erase", "targets": "all"}),
        body({"seq": 1, "type": "stamp", "id": "s", "kind": "dot", "at": 3}),
        body({"seq": 1, "type": "undo", "target": 2}, {"seq": 2, "type": "undo", "target": 1}),
    ],
)
def test_malformed_responses_are_invalid_not_errors(response: object) -> None:
    verdict = check_canvas(COLOUR, response)
    assert (verdict.correct, verdict.reason) == (False, "invalid_value")
    assert not surface.accepts(COLOUR, response)
    assert surface.feedback(COLOUR, response)["task"] is None


def test_unknown_event_and_size_limits() -> None:
    assert check_canvas(COLOUR, body({"seq": 1, "type": "dance"})).reason == "unknown_event"
    many = [{"seq": i, "type": "clear"} for i in range(2001)]
    assert check_canvas(COLOUR, body(*many)).reason == "too_large"
    assert check_canvas(COLOUR, body(stroke(points=[[1, 1]] * 40_001))).reason == "too_large"
    zigzag = [[0, 0], [1000, 700]] * 200
    assert check_canvas(COLOUR, body(stroke(points=zigzag))).reason == "too_large"


@pytest.mark.parametrize(
    "change",
    [
        {"inks": ["beige"]},
        {"tools": []},
        {"tools": ["stamp"]},
        {"tasks": [{"id": "t", "type": "select", "targets": ["a"], "correct": ["b"]}]},
        {"tasks": [{"id": "t", "type": "place", "region": "no", "count": 1}]},
        {"tasks": [{"id": "t", "type": "place", "region": "no", "count": 31}]},
        {"tasks": [{"id": "t", "type": "trace", "copies": 1}]},
        {"tasks": [{"id": "t", "type": "join", "left": ["a"], "right": ["a"], "by": "kind"}]},
        {"tasks": [{"id": "t", "type": "colour", "targets": ["a"], "rule": {"counts": {"red": 2}}}]},
        {"tasks": []},
    ],
)
def test_bad_params_are_refused(change: dict[str, Any]) -> None:
    good: dict[str, Any] = {
        "scene": {"objects": [obj("a", 100)]},
        "tools": ["pen"],
        "inks": ["red"],
        "tasks": [{"id": "t", "type": "colour", "targets": ["a"]}],
    }
    with pytest.raises(ValidationError):
        surface.CanvasParams.model_validate(good | change)


# -------------------------------------------------------------------------------- generator


def build(seed: int, task: str) -> Any:
    return PenCanvasGenerator().generate(
        VerificationContext(),
        PenCanvasParams.model_validate({"task": task}),
        EmptyModel(),
        Wording(),
        Step(label="s", scaffolding="independent"),
        random.Random(seed),  # noqa: S311
    )


@pytest.mark.parametrize("task", ["any", "colour", "place", "join", "select", "trace"])
def test_seed_sweep(task: str) -> None:
    generator = PenCanvasGenerator()
    for seed in range(40):
        built = build(seed, task)
        assert built == build(seed, task)
        assert generator.verify_round(built, built.key) == []
        samples = generator.sample_responses(built, built.key)
        for response in samples.valid:
            assert generator.check(built.key, response).correct, (seed, built.prompt)
        for response in samples.invalid:
            assert not generator.check(built.key, response).correct
        for trap in samples.traps:
            verdict = generator.check(built.key, trap.response)
            assert (verdict.correct, verdict.reason) == (False, trap.misconception), (seed, built.prompt)
        text = json.dumps(built.stimulus)
        for word in ('"correct"', '"pairs"', '"rule"', '"count"', '"group":', '"paths"'):
            assert word not in text
        assert not any(c.isdigit() for c in built.prompt)
        assert all(set(t) == {"id", "type"} for t in built.stimulus["tasks"])
        objects = built.stimulus["scene"]["objects"]
        assert all(0 <= x <= 1000 and 0 <= y <= 700 for o in objects for x, y in o["shape"])


def test_authored_route_and_unknown_generated_type() -> None:
    params = PenCanvasParams(authored=ROUTE)
    generator = PenCanvasGenerator()
    built = generator.generate(
        VerificationContext(),
        params,
        EmptyModel(),
        Wording(),
        Step(label="s", scaffolding="independent"),
        random.Random(1),  # noqa: S311
    )
    assert built.stimulus["tasks"] == [{"id": "t", "type": "route"}]
    assert generator.verify_round(built, built.key) == []
    with pytest.raises(ValueError, match="author"):
        surface.generate(1, "route")


def _round_trips(params: surface.CanvasParams) -> None:
    generator = PenCanvasGenerator()
    key = {"canvas": params.model_dump(mode="json", by_alias=True)}
    sample = generator.sample_responses(cast(Any, None), key)
    for response in sample.valid:
        assert check_canvas(params, response).correct
    for trap in sample.traps:
        assert check_canvas(params, trap.response).reason == trap.misconception


@pytest.mark.parametrize("mark", ["ring", "underline", "tick", "any"])
def test_select_trap_uses_the_required_mark(mark: str) -> None:
    params = make(
        [obj("a", 200), obj("b", 600)],
        [{"id": "t", "type": "select", "targets": ["a", "b"], "correct": ["a"], "mark": mark}],
    )
    _round_trips(params)
    key = {"canvas": params.model_dump(mode="json", by_alias=True)}
    traps = PenCanvasGenerator().sample_responses(cast(Any, None), key).traps
    assert "extra" in [t.misconception for t in traps]


def test_a_path_too_short_to_cut_offers_no_false_trap() -> None:
    _round_trips(make([obj("a", 200)], [{"id": "t", "type": "trace", "paths": [[[100, 100], [120, 100]]]}]))


def _place(region: str, ident: str) -> dict[str, Any]:
    return {"id": ident, "type": "place", "region": region, "count": 2}


def test_stamps_must_be_the_configured_kind_and_ids_differ_across_tasks() -> None:
    regions = [{"id": "l", "polygon": square(200, 200, 90)}, {"id": "r", "polygon": square(700, 200, 90)}]
    params = make(
        [obj("a", 450)],
        [_place("l", "t1"), _place("r", "t2")],
        regions=regions,
        tools=["stamp"],
        stamp={"kind": "star"},
    )
    solved = surface.solve(params)
    assert check_canvas(params, solved).correct
    other = [{**e, "kind": "duck"} for e in solved["events"]]
    assert check_canvas(params, {**solved, "events": other}).reason == "invalid_value"


def test_several_left_things_may_join_one_right_thing() -> None:
    params = make(
        [obj("l1", 100, 100, group="g"), obj("l2", 100, 500, group="g"), obj("r1", 800, 300, group="g")],
        [{"id": "t", "type": "join", "left": ["l1", "l2"], "right": ["r1"], "by": "group"}],
    )
    assert check_canvas(params, surface.solve(params)).correct


def test_route_solution_follows_a_corridor_that_turns() -> None:
    corridor = [(50, 50), (950, 50), (950, 650), (850, 650), (850, 150), (50, 150)]
    params = make(
        [obj("a", 100, 100, kind="start"), obj("b", 900, 600)],
        [{"id": "t", "type": "route", "start": "a", "end": "b", "corridor": corridor}],
    )
    assert check_canvas(params, surface.solve(params)).correct


# ------------------------------------------------------------------------------ tolerances and partial credit

FIFTH = [(x, 250.0) for x in (90.0, 140.0)]


def sticks(count: int = 5, **extra: Any) -> surface.CanvasParams:
    return make(
        [obj("o", 900)],
        [{"id": "t", "type": "place", "region": "box", "count": count, **extra.pop("task", {})}],
        regions=[{"id": "box", "polygon": square(200, 200, 150)}],
        **extra,
    )


def tallies(sheet: Sheet, n: int, gap: float = 30) -> None:
    for i in range(n):
        x = 100 + gap * i
        sheet.line((x, 150), (x, 250), t=300 * i)


def test_tolerances_are_inherited_field_by_field_and_survive_a_round_trip() -> None:
    params = sticks(tolerances={"merge_distance": 25}, task={"tolerances": {"merge_ms": 0}})
    again = surface.CanvasParams.model_validate(params.model_dump(mode="json", by_alias=True))
    sheet = Sheet()
    tallies(sheet, 5, gap=20)  # 20 apart: one mark at 25 unless each must follow the last at once
    for event in sheet.events:
        event["t"] *= 10
    assert one(again, sheet).facts["count"] == 5
    assert one(sticks(tolerances={"merge_distance": 25, "merge_ms": 1e12}), sheet).facts["count"] == 1


def test_a_struck_fifth_tally_stays_its_own_mark_when_only_retraces_merge() -> None:
    sheet = Sheet()
    tallies(sheet, 4)
    sheet.line((80, 230), (210, 170), t=1500)
    sheet.line((101, 152), (101, 248), t=600_000)  # the first stick, gone over much later
    assert one(sticks(), sheet).facts["count"] != 5
    retrace = {"tolerances": {"merge_angle": 25, "merge_overlap": 0.6, "merge_ms": 1e12}}
    assert one(sticks(task=retrace), sheet).ok is True


def test_also_accepts_another_count_and_scores_how_near() -> None:
    sheet = Sheet()
    tallies(sheet, 4)
    assert one(sticks(), sheet).score == 0.8
    assert one(sticks(task={"also": [4]}), sheet).ok is True
    assert one(sticks(task={"also": [0]}), Sheet()).ok is True
    assert one(sticks(task={"also": [3]}), Sheet()).reason == "empty"
    assert one(sticks(task={"also": [4], "ink": "red"}), sheet).reason == "wrong_ink"


@pytest.mark.parametrize("field", ["noise_length", "tap_ms", "palm_ms"])
def test_only_the_sheet_decides_what_is_on_it(field: str) -> None:
    with pytest.raises(ValidationError, match="only the sheet"):
        sticks(task={"tolerances": {field: 1}})


def test_sheet_noise_length_drops_longer_slow_scraps() -> None:
    sheet = Sheet()
    sheet.line((100, 150), (130, 150), ms=900)
    assert one(sticks(1), sheet).ok is True
    assert one(sticks(1, tolerances={"noise_length": 50}), sheet).reason == "empty"


def test_a_ring_drawn_in_two_halves_counts_when_the_task_allows_it() -> None:
    def params(**tolerances: Any) -> surface.CanvasParams:
        return make(
            [obj("a", 200), obj("b", 500)],
            [
                {
                    "id": "t",
                    "type": "select",
                    "targets": ["a", "b"],
                    "correct": ["a"],
                    "mark": "ring",
                    **tolerances,
                }
            ],
        )

    sheet = Sheet()
    sheet.line((200, 110), (300, 120), (290, 280), (200, 290), t=0)
    sheet.line((200, 112), (100, 120), (110, 280), (198, 292), t=60_000)  # drawn the other way round
    sheet.line((700, 500), (760, 500), t=120_000)  # not part of any ring
    sheet.line((200, 290), (400, 600), inkname="red", t=180_000)  # another colour does not join
    assert one(params(), sheet).reason == "empty"
    assert one(params(tolerances={"ring_join": 15}), sheet).ok is True
    loose = Sheet()
    loose.line((200, 110), (300, 120), t=0)
    loose.line((300, 120), (320, 200), t=60_000)  # joins, but never comes round
    assert one(params(tolerances={"ring_join": 15}), loose).reason == "empty"


def test_overpainting_lets_the_later_colour_win() -> None:
    def params(**tolerances: Any) -> surface.CanvasParams:
        return make(
            [obj("a", 200)],
            [{"id": "t", "type": "colour", "targets": ["a"], "rule": {"ids": {"a": "yellow"}}, **tolerances}],
        )

    sheet = Sheet()
    for y in range(155, 250, 10):
        sheet.line((150, y), (250, y), inkname="red")
    for y in range(155, 215, 10):
        sheet.line((150, y), (250, y), inkname="yellow")
    assert one(params(), sheet).reason == "wrong_ink"
    assert one(params(tolerances={"overpaint": True}), sheet).ok is True


def outcome(task: dict[str, Any], sheet: Sheet, tolerances: dict[str, float], **scene: Any) -> surface.TaskResult:
    """One task over two squares 100 wide, centred (200, 200) and (500, 200), marked with these tolerances."""
    objects = scene.pop("objects", [obj("a", 200), obj("b", 500)])
    return one(make(objects, [{"id": "t", **task, "tolerances": tolerances}], **scene), sheet)


def drawn(*lines: list[XY], inkname: str = "black") -> Sheet:
    sheet = Sheet()
    for line in lines:
        sheet.line(*line, inkname=inkname)
    return sheet


COLOUR_A = {"type": "colour", "targets": ["a"], "rule": {"ids": {"a": "red"}}}
SELECT_A = {"type": "select", "targets": ["a", "b"], "correct": ["a"]}
JOIN_AB = {"type": "join", "left": ["a"], "right": ["b"], "pairs": [["a", "b"]]}
GREY_LINE = {"type": "trace", "paths": [[(100, 400), (500, 400)]]}


@pytest.mark.parametrize(
    ("task", "sheet", "tolerances"),
    [
        (COLOUR_A, drawn([(160, 200), (240, 200)], inkname="red"), {"brush_radius": 40}),
        (COLOUR_A, drawn([(150, 180), (250, 180)], inkname="red"), {"fill_share": 0.1}),
        ({**SELECT_A, "mark": "tick"}, drawn([(285, 195), (295, 205)]), {"select_pad": 50}),
        ({**SELECT_A, "mark": "underline"}, drawn([(170, 330), (230, 330)]), {"underline_below": 90}),
        (
            {**SELECT_A, "mark": "ring"},
            drawn([(100, 100), (300, 100), (300, 300), (100, 300), (100, 220)]),
            {"ring_gap": 0.1},
        ),
        (JOIN_AB, drawn([(300, 200), (400, 200)]), {"join_pad": 60}),
    ],
)
def test_each_tolerance_changes_what_passes(task: dict[str, Any], sheet: Sheet, tolerances: dict[str, float]) -> None:
    before = outcome(task, sheet, {})
    after = outcome(task, sheet, tolerances)
    assert before.passed != after.passed, (before.reason, after.reason)


def test_trace_copy_and_route_tolerances() -> None:
    wandering = drawn([(100, 400), (500, 400)], [(100, 470), (240, 470)])
    assert outcome(GREY_LINE, wandering, {}).passed is True
    strict = outcome(GREY_LINE, wandering, {"precision": 0.9})
    assert (strict.reason, strict.score > 0.5) == ("off_line", True)

    cell = {"regions": [{"id": "t-copy1", "polygon": square(800, 400, 80)}]}
    copied = drawn([(100, 400), (500, 400)], [(750, 380), (850, 420)])
    task = {**GREY_LINE, "copies": 1}
    assert outcome(task, copied, {"copy_shape": 1}, **cell).passed is True
    assert outcome(task, copied, {"copy_shape": 0.01}, **cell).reason == "copy_shape"

    road = {"type": "route", "start": "a", "end": "b", "corridor": [(150, 170), (550, 170), (550, 230), (150, 230)]}
    drifted = drawn([(200, 200), (300, 260), (350, 200), (500, 200)])
    off = outcome(road, drifted, {})
    assert (off.reason, 0 < off.score < 1) == ("left_path", True)
    assert outcome(road, drifted, {"route_outside": 0.5}).passed is True


def test_sheet_tap_and_palm_times() -> None:
    dot = Sheet()
    dot.line((100, 150), (102, 150), ms=600)
    assert one(sticks(1), dot).reason == "empty"
    assert one(sticks(1, tolerances={"tap_ms": 1000}), dot).ok is True
    both = Sheet()
    both.line((100, 150), (100, 250), t=0)
    both.line((200, 150), (200, 250), pointer="touch", t=1000)
    assert one(sticks(1), both).ok is True
    assert one(sticks(2, tolerances={"palm_ms": 0}), both).ok is True


def test_partial_credit() -> None:
    half = Sheet()
    half.fill("a", "red")
    two = {"type": "colour", "targets": ["a", "b"], "rule": {"ids": {"a": "red", "b": "red"}}}
    assert outcome(two, half, {}).score == 0.5
    counted = {"type": "colour", "targets": ["a", "b"], "rule": {"counts": {"red": 2}}}
    assert outcome(counted, half, {}).score == 0.5
    both = {**SELECT_A, "correct": ["a", "b"], "mark": "tick"}
    assert outcome(both, drawn([(195, 195), (205, 205)]), {}).score == 0.5
    matched = {"type": "join", "left": ["a", "b"], "right": ["c", "d"], "pairs": [["a", "c"], ["b", "d"]]}
    four = [obj("a", 200), obj("b", 500), obj("c", 200, 500), obj("d", 500, 500)]
    assert outcome(matched, drawn([(200, 250), (200, 450)]), {}, objects=four).score == 0.5


def _shade_params(**task: object) -> surface.CanvasParams:
    return surface.CanvasParams.model_validate(
        {
            "scene": {
                "objects": [{"id": "s", "kind": "square", "shape": [[100, 100], [300, 100], [300, 300], [100, 300]]}]
            },
            "tools": ["pen", "eraser"],
            "inks": ["red", "blue"],
            "line_width": 40,
            "tolerances": {"brush_radius": 20},
            "tasks": [{"id": "t", "type": "shade", "targets": ["s"], **task}],
        }
    )


def _scribble(left: int, right: int, ink: str = "red") -> dict[str, object]:
    points = [
        [x, y, i * 10, 0.5] for i, (x, y) in enumerate((x, y) for y in range(120, 300, 30) for x in (left, right))
    ]
    return {
        "kind": "canvas",
        "version": 1,
        "events": [{"seq": 1, "t": 0, "type": "stroke", "pointer": "pen", "ink": ink, "points": points}],
    }


def test_colouring_in_is_judged_on_how_full_and_how_tidy() -> None:
    params = _shade_params()
    good = surface.interpret(params, _scribble(120, 280)).tasks[0]
    assert good.status == "correct"
    assert good.facts["coverage"] > 0.9
    assert good.facts["inside"] > 0.95
    assert surface.interpret(params, _scribble(40, 360)).tasks[0].reason == "outside"
    assert surface.interpret(params, _scribble(120, 160)).tasks[0].reason == "unfinished"
    empty = {"kind": "canvas", "version": 1, "events": []}
    assert surface.interpret(params, empty).tasks[0].status == "empty"
    blue = _scribble(120, 280, "blue")
    assert surface.feedback(_shade_params(ink="red"), blue)["message"] == "Use the red one."
    assert surface.stimulus(params)["line_width"] == 40


def test_only_a_closed_shape_in_an_offered_ink_can_be_coloured_in() -> None:
    with pytest.raises(ValueError, match="not offered"):
        _shade_params(ink="green")


def test_the_solver_colours_a_shape_in() -> None:
    params = _shade_params()
    assert surface.accepts(params, surface.solve(params))


def test_the_marking_brush_follows_the_crayon_and_the_solver_leaves_a_concave_gap() -> None:
    u = [[100, 100], [200, 100], [200, 300], [400, 300], [400, 100], [500, 100], [500, 400], [100, 400]]
    params = surface.CanvasParams.model_validate(
        {
            "scene": {"objects": [{"id": "s", "kind": "cup", "shape": u}]},
            "tools": ["pen"],
            "inks": ["red"],
            "line_width": 40,
            "tasks": [{"id": "t", "type": "shade", "targets": ["s"]}],
        }
    )
    marked = surface.interpret(params, surface.solve(params)).tasks[0]
    assert marked.status == "correct", marked.facts
    assert marked.facts["coverage"] > 0.9


def test_a_line_cannot_be_coloured_in() -> None:
    with pytest.raises(ValueError, match="only closed shapes"):
        surface.CanvasParams.model_validate(
            {
                "scene": {"objects": [{"id": "s", "kind": "guide", "shape": [[0, 0], [9, 9]], "line": True}]},
                "tools": ["pen"],
                "inks": ["red"],
                "tasks": [{"id": "t", "type": "shade", "targets": ["s"]}],
            }
        )


def test_a_trace_says_how_far_off_the_line_the_ink_was() -> None:
    params = surface.CanvasParams.model_validate(
        {
            "scene": {"objects": [{"id": "g", "kind": "guide", "shape": [[100, 300], [600, 300]], "line": True}]},
            "tools": ["pen"],
            "inks": ["black"],
            "tasks": [{"id": "t", "type": "trace", "paths": [[[100, 300], [600, 300]]]}],
        }
    )
    event = {"seq": 1, "t": 0, "type": "stroke", "pointer": "pen", "ink": "black", "points": [[100, 312], [600, 312]]}
    facts = surface.interpret(params, {"kind": "canvas", "version": 1, "events": [event]}).tasks[0].facts
    assert facts["offset"] == pytest.approx(12, abs=0.5)
