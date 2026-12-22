from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from strata_python import pen_canvas as pc


def sheet(kinds: list[str], task: dict[str, Any], **extra: Any) -> pc.CanvasParams:
    objects = [
        {"id": f"o{i}", "kind": k, "shape": [[x - 12, y - 12], [x + 12, y - 12], [x + 12, y + 12], [x - 12, y + 12]]}
        for i, k in enumerate(kinds)
        for x, y in [(60 + 90 * (i % 10), 60 + 60 * (i // 10))]
    ]
    return pc.CanvasParams.model_validate(
        {
            "scene": {"objects": objects},
            "tools": ["pen", "eraser", "stamp"] if "exchange" in task else ["pen", "eraser", "fill"],
            "inks": ["black", "red", "green"],
            "tasks": [{"id": "g", "type": "group", "targets": [o["id"] for o in objects], **task}],
            **extra,
        }
    )


def drawn(*loops: list[tuple[float, float, float, float]]) -> dict[str, Any]:
    events = []
    for n, pieces in enumerate(loops, 1):
        points = []
        for x0, y0, x1, y1 in pieces:
            points += [[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]
        events.append({"seq": n, "t": n * 5000, "type": "stroke", "pointer": "pen", "ink": "black", "points": points})
    return {"kind": "canvas", "version": 1, "events": events, "submittedAt": 1}


def row(start: int, n: int) -> list[tuple[float, float, float, float]]:
    return [(60 + 90 * start - 30, 30, 60 + 90 * (start + n - 1) + 30, 85)]


def reason(p: pc.CanvasParams, response: dict[str, Any]) -> str | None:
    return pc.interpret(p, response).tasks[0].reason


def test_as_many_loops_as_can_be_made() -> None:
    p = sheet(["ball"] * 7, {"size": 3})
    assert reason(p, drawn(row(0, 3), row(3, 3))) is None
    assert reason(p, drawn(row(1, 3), row(4, 3))) is None  # any partition
    assert reason(p, drawn(row(0, 3))) == "more_groups"
    assert reason(p, drawn(row(0, 4), row(4, 3))) == "wrong_group"
    assert reason(p, drawn(row(0, 3), row(2, 3))) == "shared"
    assert reason(p, drawn(row(0, 3), row(3, 3), row(3, 3))) is None
    assert reason(p, drawn()) == "empty"
    half = drawn(row(0, 3))
    half["events"].append(
        {"seq": 2, "t": 9000, "type": "stroke", "pointer": "pen", "ink": "black", "points": [[330, 60], [520, 60]]}
    )
    assert reason(p, half) == "open_loop"


def test_a_loop_in_two_strokes_counts() -> None:
    p = sheet(["ball"] * 3, {"size": 3})
    response = drawn()
    for n, points in enumerate(([[30, 30], [270, 30], [270, 90]], [[270, 90], [30, 90], [30, 31]]), 1):
        response["events"].append(
            {"seq": n, "t": n * 3000, "type": "stroke", "pointer": "pen", "ink": "black", "points": points}
        )
    assert reason(p, response) is None


def test_coins_and_printed_loops() -> None:
    p = sheet(
        ["penny"] * 6,
        {"size": 2, "exchange": "2p", "given": [{"ids": ["o0", "o1"], "coin": True}]},
        stamp={"kind": "2p"},
    )
    loops = drawn(row(2, 2), row(4, 2))
    coins = [
        {"seq": 9 + n, "t": 0, "type": "stamp", "id": f"s{n}", "kind": "2p", "at": [x, 110]}
        for n, x in enumerate((285, 465))
    ]
    assert reason(p, {**loops, "events": [*loops["events"], *coins]}) is None
    assert reason(p, {**loops, "events": [*loops["events"], coins[0]]}) == "wrong_coins"
    assert "given" in pc.stimulus(p)["tasks"][0]
    assert "size" not in pc.stimulus(p)["tasks"][0]


@pytest.mark.parametrize("n", [2, 7, 42, 100])
def test_solutions_pass(n: int) -> None:
    for size in range(2, min(n, 20) + 1):
        p = sheet(["ball"] * n, {"size": size})
        assert pc.accepts(p, pc.solve(p)), size


def test_per_kind_and_mix() -> None:
    kinds = ["apple"] * 8 + ["pear"] * 7
    p = sheet(kinds, {"size": 3, "per_kind": True})
    assert pc.accepts(p, pc.solve(p))
    mix = sheet(["rose"] * 3 + ["leaf"] * 12, {"mix": {"rose": 1, "leaf": 4}})
    assert pc.accepts(mix, pc.solve(mix))


def test_colour_then_ring() -> None:
    p = sheet(["grape"] * 20, {"mix": {"red": 1, "green": 4}})
    data = p.model_dump(mode="json", by_alias=True)
    data["tasks"].insert(
        0,
        {
            "id": "c",
            "type": "colour",
            "targets": [f"o{i}" for i in range(20)],
            "rule": {"counts": {"red": 4, "green": 16}},
        },
    )
    p = pc.CanvasParams.model_validate(data)
    assert pc.accepts(p, pc.solve(p))


def test_questions_with_nothing_to_draw_are_refused() -> None:
    with pytest.raises(ValidationError):
        sheet(["ball"] * 2, {"size": 3})
    with pytest.raises(ValidationError):
        sheet(["ball"] * 4, {})


def test_a_full_scene_of_things_can_be_solved() -> None:
    objects = [
        {"id": f"o{i}", "kind": "ball", "shape": [[x - 9, y - 9], [x + 9, y - 9], [x + 9, y + 9], [x - 9, y + 9]]}
        for i in range(100)
        for x, y in [(20 + 100 * (i % 10), 510 + 20 * (i // 10))]
    ]
    p = pc.CanvasParams.model_validate(
        {
            "scene": {"objects": objects},
            "tools": ["pen"],
            "inks": ["black"],
            "tasks": [{"id": "g", "type": "group", "targets": [o["id"] for o in objects], "size": 2}],
        }
    )
    assert pc.accepts(p, pc.solve(p))
