"""Handwriting on the pen canvas (MEP handwriting spec): cells to copy, words to write, shapes to draw, more or fewer."""

from __future__ import annotations

import math
from typing import Any

import pytest
from pydantic import ValidationError

from strata_python import pen_canvas as pc

REGION = [[0, 0], [160, 0], [160, 160], [0, 160]]


def square(x: float, y: float, side: float = 160) -> list[list[float]]:
    return [[x, y], [x + side, y], [x + side, y + side], [x, y + side]]


def sheet(task: dict[str, Any], regions: list[dict[str, Any]]) -> pc.CanvasParams:
    decor = {"id": "d", "kind": "decor", "shape": [[0, 650], [10, 650], [10, 660]]}
    return pc.CanvasParams.model_validate(
        {"scene": {"objects": [decor], "regions": regions}, "tools": ["pen"], "inks": ["black"], "tasks": [task]}
    )


def drawing(*lines: list[tuple[float, float]], reads: str | None = None) -> dict[str, Any]:
    events: list[dict[str, Any]] = [
        {
            "seq": i + 1,
            "t": i * 3000,
            "type": "stroke",
            "pointer": "pen",
            "ink": "black",
            "points": [[x, y, k * 10] for k, (x, y) in enumerate(pc.resample(line, 6))],
        }
        for i, line in enumerate(lines)
    ]
    if reads is not None:
        seqs = [e["seq"] for e in events]
        events.append({"seq": len(events) + 1, "t": 9e5, "type": "read", "task": "w", "text": reads, "strokes": seqs})
    return {"kind": "canvas", "version": 1, "events": events}


def only(params: pc.CanvasParams, response: dict[str, Any]) -> pc.TaskResult:
    return pc.interpret(params, response).tasks[0]


def row(tokens: list[str], **extra: Any) -> pc.CanvasParams:
    cells = [{"id": f"c{i}", "region": f"r{i}", "token": t} for i, t in enumerate(tokens)]
    regions = [{"id": f"r{i}", "polygon": square(i * 190, 100)} for i in range(len(tokens))]
    return sheet({"id": "t", "type": "copyrow", "cells": [c | extra for c in cells]}, regions)


def written(token: str, cell: int, mirrored: bool = False) -> list[list[tuple[float, float]]]:
    paths = pc.digit_paths(token, cell * 190 + 40, 130, 100)
    centre = cell * 190 + 90
    return [[(2 * centre - x if mirrored else x, y) for x, y in path] for path in paths]


@pytest.mark.parametrize("token", ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "plus", "minus", "equals"])
def test_each_template_passes_its_own_cell(token: str) -> None:
    assert only(row([token]), drawing(*written(token, 0))).status == "correct"


@pytest.mark.parametrize(
    ("token", "drawn", "mirrored"),
    [
        ("2", "2", True),
        ("6", "6", True),
        ("less", "greater", False),
        ("greater", "less", False),
        ("equals", "minus", False),
        ("plus", "minus", False),
        # Two strokes each, so it is the shape that tells them apart and not the count.
        ("equals", "plus", False),
        ("plus", "equals", False),
        ("3", "5", False),
    ],
)
def test_the_wrong_shape_is_refused(token: str, drawn: str, mirrored: bool) -> None:
    result = only(row([token]), drawing(*written(drawn, 0, mirrored)))
    assert (result.status, result.reason) == ("wrong", "copy_shape")


def test_a_row_names_its_wrong_cells_and_done_only_wants_marks() -> None:
    params = row(["4", "3"])
    missing = only(params, drawing(*written("4", 0)))
    assert (missing.reason, missing.facts["cells"], missing.highlight) == (
        "copy_missing",
        {"c1": "copy_missing"},
        ["r1"],
    )
    assert only(params, drawing()).status == "empty"
    assert (
        only(
            row(
                ["4"],
            ),
            drawing(*written("4", 0)),
        ).status
        == "correct"
    )
    free = sheet(
        {"id": "t", "type": "copyrow", "check": "done", "cells": [{"id": "c", "region": "r", "token": "8"}]},
        [{"id": "r", "polygon": REGION}],
    )
    assert only(free, drawing([(10, 10), (100, 100)])).status == "correct"


def test_traced_cells_send_their_lines_and_check_the_way_round() -> None:
    cells = [{"id": "c", "region": "r", "token": "1", "traced": True}]
    params = sheet({"id": "t", "type": "copyrow", "ordered": True, "cells": cells}, [{"id": "r", "polygon": REGION}])
    paths = pc.stimulus(params)["tasks"][0]["cells"][0]["paths"]
    line = [(x, y) for x, y in paths[0]]
    assert only(params, drawing(line)).status == "correct"
    assert only(params, drawing(line[::-1])).reason in ("wrong_start", "wrong_direction")
    assert only(params, drawing([(20, 140), (140, 140)])).reason == "incomplete"


def writing(accept: list[str], **extra: Any) -> pc.CanvasParams:
    return sheet(
        {"id": "w", "type": "write", "region": "r", "accept": accept, **extra}, [{"id": "r", "polygon": REGION}]
    )


def test_a_matching_reading_is_right_and_no_reading_is_ever_wrong() -> None:
    line = [(10.0, 80.0), (100.0, 80.0)]
    params = writing(["ten and four"])
    assert only(params, drawing(line, reads="tenandfour")).status == "correct"
    assert only(params, drawing(line, reads="Ten and four.")).status == "correct"
    for reads in ("tenandfive", "ten?nd four", None):
        assert only(params, drawing(line, reads=reads)).status == "done"
    assert only(params, drawing()).status == "empty"
    twice = writing(["13"], repeat_min=2)
    assert only(twice, drawing(line, reads="13 13")).status == "correct"
    assert only(twice, drawing(line, reads="13")).status == "done"
    # A sum has signs the reader lacks, so it is taken as done, and the player is not asked to read it.
    assert only(writing(["10 + 4 = 14"]), drawing(line, reads="10414")).status == "done"
    shown = pc.stimulus(writing(["10 + 4 = 14"]))["tasks"][0]
    assert "reads" not in shown
    assert "accept" not in pc.stimulus(params)["tasks"][0]
    assert pc.stimulus(params)["tasks"][0]["reads"] == "letters"


def test_a_reading_of_other_ink_does_not_count() -> None:
    response = drawing([(10, 80), (100, 80)], reads="13")
    response["events"].append(
        {"seq": 9, "t": 1e6, "type": "stroke", "pointer": "pen", "ink": "black", "points": [[20, 20], [60, 60]]}
    )
    assert only(writing(["13"]), response).status == "done"


def shapes(*need: tuple[str, int, int]) -> pc.CanvasParams:
    wanted = [{"shape": s, "count": {"min": a, "max": b}} for s, a, b in need]
    return sheet(
        {"id": "s", "type": "shapes", "region": "r", "need": wanted}, [{"id": "r", "polygon": square(0, 0, 600)}]
    )


ROOF = [(150.0, 50.0), (250.0, 200.0), (50.0, 200.0), (150.0, 50.0)]
WALLS = [(50.0, 220.0), (250.0, 220.0), (250.0, 420.0), (50.0, 420.0), (50.0, 220.0)]
DOOR = [(300.0, 220.0), (360.0, 220.0), (360.0, 420.0), (300.0, 420.0), (300.0, 220.0)]


def test_a_house_needs_its_roof_and_squares() -> None:
    params = shapes(("triangle", 1, 1), ("square", 1, 3), ("rectangle", 1, 1))
    house = only(params, drawing(ROOF, WALLS, DOOR))
    assert (house.status, house.facts["shapes"]) == ("correct", {"triangle": 1, "square": 1, "rectangle": 1})
    assert only(params, drawing(WALLS, DOOR)).reason == "shape_missing"
    assert only(shapes(("triangle", 1, 1)), drawing(ROOF, [(x + 300, y) for x, y in ROOF])).reason == "too_many"


def test_a_shape_may_be_drawn_in_pieces_and_a_circle_is_round() -> None:
    pieces = [WALLS[0:2], WALLS[1:3], WALLS[2:4], WALLS[3:5]]
    assert only(shapes(("square", 1, 1)), drawing(*pieces)).status == "correct"
    ring = pc.digit_paths("circle", 50, 50, 200)[0]
    assert only(shapes(("circle", 1, 1)), drawing(ring)).status == "correct"
    assert only(shapes(("square", 1, 1)), drawing(ring)).reason == "shape_missing"


def test_more_and_fewer_are_strict() -> None:
    def place(relative: dict[str, Any], **extra: Any) -> pc.CanvasParams:
        task = {"id": "p", "type": "place", "region": "r", "relative": relative, **extra}
        return sheet(task, [{"id": "r", "polygon": square(0, 0, 600)}])

    def marks(n: int) -> dict[str, Any]:
        return drawing(*[[(60.0 * i + 20, 100.0), (60.0 * i + 20, 140.0)] for i in range(n)])

    more = place({"than": 3, "is": "more"})
    assert [only(more, marks(n)).status for n in (0, 3, 4)] == ["empty", "wrong", "correct"]
    assert only(more, marks(3)).highlight == ["r"]
    fewer = place({"than": 3, "is": "fewer"}, allowBlank=True)
    assert [only(fewer, marks(n)).status for n in (0, 2, 3)] == ["correct", "correct", "wrong"]
    with pytest.raises(ValidationError):
        place({"than": 1, "is": "fewer"})
    with pytest.raises(ValidationError):
        place({"than": 3, "is": "more"}, count=2)


@pytest.mark.parametrize(
    "params",
    [
        row(["1", "less", "2"]),
        writing(["ten"], repeat_min=2),
        shapes(("square", 2, 2), ("rectangle", 1, 1), ("triangle", 1, 1), ("circle", 1, 1)),
    ],
)
def test_the_made_answer_passes(params: pc.CanvasParams) -> None:
    assert pc.accepts(params, pc.solve(params))


def test_unknown_templates_are_refused() -> None:
    with pytest.raises(ValidationError):
        row(["x"])
    cells = [{"id": i, "region": "r", "token": "1"} for i in ("a", "b")]
    with pytest.raises(ValidationError, match="its own region"):
        sheet({"id": "t", "type": "copyrow", "cells": cells}, [{"id": "r", "polygon": REGION}])


@pytest.mark.parametrize("token", list("0123456789"))
@pytest.mark.parametrize("narrow", [0.8, 1.2])
def test_a_wobbly_digit_still_passes(token: str, narrow: float) -> None:
    lines = [
        [
            (90 + (x - 90) * narrow + 3 * math.sin(i / 3), y + 3 * math.cos(i / 4))
            for i, (x, y) in enumerate(pc.resample(p, 4))
        ]
        for p in written(token, 0)
    ]
    assert only(row([token]), drawing(*lines)).status == "correct"
