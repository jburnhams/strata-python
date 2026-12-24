"""The ruler spec's authored tasks (`measure`, several drawn lines, `mark`): the worked records' checks."""

from __future__ import annotations

import json
import random
from typing import Any

import pytest
from pydantic import ValidationError

from strata_python.maths._marks import log_response, stroke_event
from strata_python.maths._ruler_measure import quantity
from strata_python.maths.feedback import maths_feedback
from strata_python.maths.ruler import RulerGenerator, RulerParams, check_ruler, example_ruler

GEN = RulerGenerator()


def ruler(**kw: Any) -> RulerParams:
    q = RulerParams.model_validate({"prompt": "Measure.", **kw})
    assert check_ruler(q, example_ruler(q)).correct
    stimulus = GEN.stimulus(q, random.Random(1))  # noqa: S311
    shown = json.dumps(stimulus)
    assert "measures" not in shown
    assert "expr" not in shown
    assert "length_mm" not in shown
    said = maths_feedback("ruler", {"question": q.model_dump(mode="json", by_alias=True, exclude_defaults=True)}, {})
    assert said is not None
    assert said["message"]
    return q


def across(mm: float, y: float = 100, units_per_cm: float = 50) -> list[list[float]]:
    return [[100, y], [100 + mm * units_per_cm / 10, y]]


def typed(q: RulerParams, events: list[dict[str, Any]] | None = None, **inputs: object) -> str:
    return check_ruler(q, log_response(events or [], inputs)).reason or "ok"


def test_quantities() -> None:
    assert quantity("43 mm", "cm")[0] == pytest.approx(4.3)
    assert quantity("12 km 800 m", "m")[0] == pytest.approx(12800)
    assert quantity("6 cm 4 mm", "mm")[0] == pytest.approx(64)
    assert quantity("15 cm²", "cm2") == (15, None)
    assert quantity("15 cm", "cm2") == (None, "wrong_unit")
    assert quantity("4", "cm", typed=True) == (None, "missing_unit")
    assert quantity("about 4", "cm") == (None, "wrong_value")
    assert quantity("4 cm long", "cm") == (None, "wrong_value")
    assert quantity("", "cm") == (None, "empty")


def test_measure_lines_and_units() -> None:
    q = ruler(
        task="measure",
        measures=[{"id": "gap", "points": across(20)}, {"id": "path", "points": across(25, 200), "unit": "half_cm"}],
        boxes=[{"id": "gap", "unit": "mm"}, {"id": "path"}],
    )
    assert typed(q, gap=20, path="2.5") == "ok"
    assert typed(q, gap=21, path="25 mm") == "ok"
    assert typed(q, gap=2, path=2.5) == "wrong_length"
    assert typed(q, gap=20, path=3) == "wrong_length"


def test_perimeter_and_area_follow_the_pupils_sides() -> None:
    q = ruler(
        task="measure",
        measures=[{"id": "a", "points": across(50)}, {"id": "b", "points": across(30, 200)}],
        boxes=[
            {"id": "a", "unit": "mm"},
            {"id": "b", "unit": "mm"},
            {"id": "p", "expr": "2*(a+b)", "unit": "mm"},
            {"id": "area", "expr": "a*b", "unit": "mm2"},
        ],
    )
    assert typed(q, a=50, b=30, p=160, area=1500) == "ok"
    assert typed(q, a=51, b=30, p=162, area=1530) == "ok"  # follows the accepted reading
    assert typed(q, a=51, b=30, p="16 cm", area="15 cm2") == "ok"  # the true values too
    assert typed(q, a=50, b=30, p=80, area=1500) == "wrong_value"
    assert typed(q, a=50, b=30, p=160, area="1500 mm") == "wrong_unit"


def test_scale_without_a_box_for_the_drawing_length() -> None:
    q = ruler(
        task="measure",
        measures=[{"id": "ab", "points": across(16)}],
        boxes=[{"id": "real", "expr": "ab*1", "unit": "m"}],
    )
    assert typed(q, real=16) == typed(q, real="17 m") == "ok"
    assert typed(q, real=19) == "wrong_value"
    assert typed(q, real="16 mm") == "wrong_value"  # the drawing length in the real-life box


def test_estimates_lock_before_the_ruler() -> None:
    q = ruler(
        task="measure",
        measures=[{"id": "route", "points": [[100, 100], [400, 100], [400, 300]], "percent": 4}],
        boxes=[{"id": "guess", "estimate": True}, {"id": "route"}],
    )
    guess = [{"type": "estimate", "line": "guess", "value": 40}]
    assert typed(q, guess, route=101) == "ok"
    assert typed(q, route=100) == "empty"
    assert typed(q, guess, route=110) == "wrong_length"
    only = ruler(task="measure", boxes=[{"id": "guess", "estimate": True, "band": [8, 12]}])
    assert typed(only, [{"type": "estimate", "line": "guess", "value": 30}]) == "wrong_value"


def test_choices_words_and_typed_units() -> None:
    q = ruler(
        task="measure",
        measures=[{"id": "a", "points": across(120), "unit": "cm"}],
        boxes=[
            {"id": "who", "expr": "a", "choices": ["12 cm", "13 cm"]},
            {"id": "shape", "accept": ["rectangle"]},
            {"id": "said", "expr": "a", "type_unit": True, "unit": "cm"},
        ],
    )
    assert typed(q, who="12 cm", shape="Rectangle", said="12 cm") == "ok"
    assert typed(q, who="13 cm", shape="rectangle", said="120 mm") == "wrong_length"
    assert typed(q, who="12 cm", shape="circle", said="12 cm") == "wrong_value"
    assert typed(q, who="12 cm", shape="rectangle", said="12") == "missing_unit"


def segment(mm: float, y: float, x: float = 100) -> dict[str, Any]:
    return {"type": "segment", "a": [x, y], "b": [x + mm * 5, y]}


def test_a_whole_from_its_quarter_and_lines_in_a_range() -> None:
    whole = ruler(task="draw", draw=[{"id": "a", "length_mm": 100}])
    assert typed(whole, [segment(100, 300)]) == "ok"
    assert typed(whole, [segment(25, 300)]) == "wrong_length"
    assert typed(whole, [segment(100, 300), segment(100, 500)]) == "wrong_length"
    four = ruler(
        task="draw",
        distinct=True,
        draw=[{"id": i, "over_mm": 115, "under_mm": 125, "written": "mm"} for i in "abcd"],
    )
    lines = [segment(mm, y) for mm, y in ((116, 50), (118, 220), (120, 400), (122, 600))]
    said = {"len.a": "116", "len.b": "11 cm 8 mm", "len.c": "12 cm", "len.d": "122 mm"}
    assert typed(four, lines, **said) == "ok"
    assert typed(four, lines, **said | {"len.a": "120"}) == "wrong_written"
    assert typed(four, [segment(130, 50), *lines[1:]], **said) == "wrong_length"
    same = [segment(118, y) for y in (50, 220, 400, 600)]
    assert typed(four, same, **dict.fromkeys(said, "118")) == "same_as_other"


def test_multiples_follow_the_drawn_line() -> None:
    q = ruler(task="draw", draw=[{"id": "a", "length_mm": 30}, {"id": "b", "of": "a", "times": 3}])
    assert typed(q, [segment(30, 100), segment(90, 500)]) == "ok"
    assert typed(q, [segment(34, 100), segment(102, 500)]) == "ok"
    assert typed(q, [segment(30, 100), segment(60, 500)]) == "wrong_length"


def test_parallel_lines() -> None:
    q = ruler(task="draw", draw=[{"id": "a", "parallel_mm": 25}])
    assert typed(q, [segment(60, 200), segment(60, 325)]) == "ok"
    assert typed(q, [segment(60, 200), segment(60, 400)]) == "wrong_gap"
    tilted = {"type": "segment", "a": [100, 325], "b": [400, 365]}
    assert typed(q, [segment(60, 200), tilted]) == "not_parallel"
    assert typed(q, [segment(60, 200)]) == "wrong_length"
    bent = stroke_event([(100, 325), (250, 370), (400, 325)])
    assert typed(q, [segment(60, 200), bent]) == "not_straight"


def test_ticks_and_fills() -> None:
    thirds = ruler(task="draw", draw=[{"id": "a", "length_mm": 120, "parts": 3}], boxes=[{"id": "each", "expr": "4"}])
    ticks = [{"type": "tick", "at": [x, 300]} for x in (300, 500)]
    assert typed(thirds, [segment(120, 300), *ticks], each=4) == "ok"
    assert typed(thirds, [segment(120, 300), ticks[0]], each=4) == "wrong_parts"
    marked = ruler(task="draw", draw=[{"id": "a", "length_mm": 80, "ticks_mm": [15, 30]}])
    for xs, reason in (((175, 250), "ok"), ((350, 425), "ok"), ((175, 350), "wrong_distance")):
        assert typed(marked, [segment(80, 300), *[{"type": "tick", "at": [x, 300]} for x in xs]]) == reason
    red = ruler(task="draw", draw=[{"id": "a", "length_mm": 80, "fills": [{"ink": "red", "n": 3, "d": 4}]}])
    line = segment(80, 300)
    assert typed(red, [line, stroke_event([(100, 300), (400, 300)], "red")]) == "ok"
    assert typed(red, [line, stroke_event([(100, 300), (350, 300)], "red")]) == "wrong_fraction"
    assert typed(red, [line, stroke_event([(100, 300), (400, 300)], "blue")]) == "wrong_ink"
    assert typed(red, [line]) == "incomplete"


def test_a_printed_strip_takes_three_colours() -> None:
    fills = [{"ink": "yellow", "mm": 20}, {"ink": "green", "mm": 50}, {"ink": "red", "rest": True}]
    strip = {"a": [100, 300], "b": [900, 300]}
    q = ruler(task="draw", draw=[{"id": "s", "printed": strip, "fills": fills}])
    spans = (("yellow", 100, 200), ("green", 200, 450), ("red", 450, 900))
    strokes = [stroke_event([(a, 300), (b, 300)], ink) for ink, a, b in spans]
    assert typed(q, strokes) == "ok"
    assert typed(q, strokes[:2]) == "wrong_fraction"


def test_marks_with_direction_and_along_a_fold() -> None:
    q = ruler(
        task="mark",
        units_per_cm=30,
        points=[{"id": "fly", "at": [500, 300], "label": "butterfly"}],
        marks=[
            {"id": "tulip", "from": "fly", "mm": 70, "direction": "left", "label": "tulip"},
            {"id": "daisy", "from": "fly", "mm": 60, "direction": "right", "label": "daisy"},
        ],
        boxes=[{"id": "apart", "expr": "13", "unit": "cm"}],
    )
    places = [
        {"type": "place", "object": "tulip", "at": [290, 300]},
        {"type": "place", "object": "daisy", "at": [680, 300]},
    ]
    assert typed(q, places, apart=13) == "ok"
    wrong = [{**places[0], "at": [710, 300]}, places[1]]
    assert typed(q, wrong, apart=13) == "wrong_direction"
    ribbon = ruler(
        task="mark",
        units_per_cm=30,
        figure={"paths": [{"id": "r", "points": [[100, 100], [400, 100], [400, 160], [100, 160]]}]},
        points=[{"id": "s", "at": [100, 100]}],
        marks=[{"id": "end", "from": "s", "mm": 160, "along": "r"}],
    )
    assert typed(ribbon, [{"type": "tick", "at": [280, 160]}]) == "ok"
    assert typed(ribbon, [{"type": "tick", "at": [400, 160]}]) == "wrong_distance"
    assert typed(ribbon, []) == "empty"


def test_marks_chain_and_join() -> None:
    q = ruler(
        task="mark",
        points=[{"id": "c", "at": [300, 300]}],
        marks=[
            {"id": "e", "from": "c", "mm": 20, "direction": "right", "label": "1"},
            {"id": "n", "from": "e", "mm": 20, "direction": "up", "label": "2"},
        ],
        join=[["e", "n"]],
    )
    places = [{"type": "place", "object": "e", "at": [400, 300]}, {"type": "place", "object": "n", "at": [400, 200]}]
    assert typed(q, [*places, stroke_event([(400, 300), (400, 200)])]) == "ok"
    assert typed(q, places) == "incomplete"


def test_perimeter_boxes_on_some_sides() -> None:
    q = RulerParams.model_validate(
        {"task": "perimeter", "shapes": [{"id": "a", "w": 1, "h": 1, "at": [100, 100], "boxes": [1]}]}
    )
    assert check_ruler(q, log_response([], {"len.a.1": 1, "sum.a": "4x1=4"})).correct
    assert GEN.stimulus(q, random.Random(1))["shapes"][0]["boxes"] == [1]  # noqa: S311


def test_authored_questions_are_refused_when_unfit() -> None:
    one = {"id": "a", "points": across(20)}
    bad: tuple[dict[str, Any], ...] = (
        {"task": "measure", "measures": [one]},
        {"task": "measure", "measures": [one], "boxes": [{"id": "a"}], "prompt": None},
        {"task": "measure", "measures": [one], "boxes": [{"id": "b", "expr": "nope"}]},
        {"task": "measure", "measures": [one], "boxes": [{"id": "b", "expr": "a**99"}]},
        {"task": "draw", "draw": [{"id": "b", "of": "a"}]},
        {"task": "measure", "measures": [one], "boxes": [{"id": "a", "unit": "cm"}]},
        {"task": "mark", "points": [{"id": "p", "at": [1, 1]}], "marks": [{"id": "m", "from": "p", "mm": 9}]},
    )
    for kw in bad:
        with pytest.raises(ValidationError):
            RulerParams.model_validate({"prompt": "x", **kw})


@pytest.mark.parametrize("task", ["measure", "mark"])
def test_made_questions(task: str) -> None:
    for seed in range(20):
        q = GEN.question(GEN.params_model.model_validate({"task": task}), random.Random(seed))  # noqa: S311
        assert GEN.judge(q, GEN.example(q)).correct
        assert not GEN.judge(q, {"events": "x"}).correct
        assert not GEN.judge(q, {}).correct


def test_expressions_choices_and_ranges_the_review_found() -> None:
    three = [{"id": i, "points": across(mm, y)} for i, mm, y in (("a", 100, 100), ("b", 30, 200), ("c", 20, 300))]
    ruler(task="measure", measures=three, boxes=[{"id": "r", "expr": "a/(b-c)"}])
    turning = ruler(task="measure", measures=[three[2]], boxes=[{"id": "r", "expr": "(c-19.5)*(c-19.5)"}])
    assert typed(turning, r=0) == typed(turning, r=0.25) == "ok"
    with pytest.raises(ValidationError):
        ruler(task="measure", measures=[three[2]], boxes=[{"id": "r", "expr": "c", "choices": ["13 mm", "14 mm"]}])
    with pytest.raises(ValidationError):
        ruler(task="measure", boxes=[{"id": "r", "accept": ["square"], "choices": ["circle"]}])
    ruler(task="draw", draw=[{"id": "a", "under_mm": 10}])


def test_colour_over_colour_and_equal_lines() -> None:
    fills = [{"ink": "red", "n": 1, "d": 2}, {"ink": "blue", "rest": True}]
    q = ruler(task="draw", draw=[{"id": "s", "printed": {"a": [100, 300], "b": [600, 300]}, "fills": fills}])
    half = [(100, 300), (350, 300)]
    assert typed(q, [stroke_event(half, "red"), stroke_event(half, "blue")]) == "wrong_fraction"
    ranged = {"over_mm": 40, "under_mm": 80}
    two = ruler(task="draw", distinct=True, draw=[{"id": "a", "written": "mm", **ranged}, {"id": "b", **ranged}])
    assert typed(two, [segment(50, 100), segment(50, 500)], **{"len.a": 50}) == "same_as_other"
