"""Joining cards (MEP spec link-cards): groups, arrows, coloured relations, choices and line sums."""

from __future__ import annotations

from typing import Any

import pytest

from strata_python import pen_canvas as surface

NAMES = "abcde"


def centre(name: str) -> tuple[float, float]:
    k = NAMES.index(name)
    return 100 + 200 * k, 150 + 250 * (k % 2)


def card(name: str) -> dict[str, Any]:
    x, y = centre(name)
    return {
        "id": name,
        "kind": "card",
        "shape": [[x - 50, y - 50], [x + 50, y - 50], [x + 50, y + 50], [x - 50, y + 50]],
    }


def params(task: dict[str, Any]) -> surface.CanvasParams:
    return surface.CanvasParams.model_validate(
        {
            "scene": {"objects": [card(n) for n in NAMES]},
            "tools": ["pen"],
            "inks": ["red", "blue"],
            "tasks": [{"id": "t", **task}],
        }
    )


def response(events: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "kind": "canvas",
        "version": 1,
        "events": [{"seq": i + 1, "t": i * 3000, **e} for i, e in enumerate(events)],
    }


def draw(*lines: str, ink: str = "red") -> dict[str, Any]:
    return response(
        [
            {"type": "stroke", "pointer": "pen", "ink": ink, "points": [[*centre(a), 0], [*centre(b), 100]]}
            for a, b in lines
        ]
    )


def reason(p: surface.CanvasParams, r: dict[str, Any]) -> str | None:
    return surface.interpret(p, r).tasks[0].reason


def solved(p: surface.CanvasParams) -> bool:
    return surface.accepts(p, surface.solve(p))


def test_three_that_match_need_two_or_three_lines() -> None:
    p = params({"type": "join", "groups": [["a", "c", "e"], ["b", "d"]]})
    assert surface.accepts(p, draw("ac", "ce", "bd"))
    assert surface.accepts(p, draw("ca", "ec", "ae", "db"))
    assert reason(p, draw("ac", "bd")) == "missing"
    assert reason(p, draw("ac", "ce", "bd", "ab")) == "mismatch"
    assert solved(p)


def test_arrows_from_shorter_to_longer() -> None:
    task = {
        "type": "join",
        "directed": True,
        "order": {"rank": {"a": 1, "b": 2, "c": 3, "d": 3}, "given": [["a", "b"]]},
    }
    p = params(task)
    assert surface.accepts(p, draw("ac", "ad", "bc", "bd"))
    assert reason(p, draw("ca", "ad", "bc", "bd")) == "wrong_direction"
    assert reason(p, draw("ac", "ad", "bc", "bd", "cd")) == "mismatch"
    assert reason(p, draw("ac")) == "missing"
    assert reason(p, draw()) == "empty"
    cover = params(task | {"order": task["order"] | {"require": "cover"}})
    assert surface.accepts(cover, draw("bc", "bd"))
    assert surface.accepts(cover, draw("bc", "bd", "ac"))
    assert solved(p)
    assert solved(cover)
    assert surface.stimulus(p)["tasks"][0]["given"] == [["a", "b"]]


def test_a_colour_for_each_relation() -> None:
    p = params(
        {
            "type": "join",
            "directed": True,
            "relations": {"sizes": {"a": 3, "b": 5}, "inks": {"red": "<=", "blue": ">="}},
        }
    )
    good = [*draw("ab", ink="red")["events"], *draw("ba", ink="blue")["events"]]
    assert surface.accepts(p, response([{k: v for k, v in e.items() if k not in ("seq", "t")} for e in good]))
    assert reason(p, draw("ab", ink="blue")) == "mismatch"
    assert reason(p, draw("ab", ink="red")) == "missing"
    assert solved(p)


def test_pairs_between_any_sets_and_in_a_given_colour() -> None:
    p = params(
        {"type": "join", "sets": [["a"], ["b"], ["c"]], "pairs": [["a", "b"], {"a": "b", "b": "c", "ink": "blue"}]}
    )
    assert solved(p)
    assert reason(p, draw("ab", "bc")) == "wrong_ink"
    assert reason(p, draw("ac")) == "mismatch"
    open_ = params({"type": "join", "sets": [["a", "b"], ["c"]], "open": True})
    assert surface.interpret(open_, draw("ac")).tasks[0].status == "done"
    assert surface.interpret(open_, draw("ab")).tasks[0].status == "empty"
    assert solved(open_)


def test_different_meals() -> None:
    p = params({"type": "join", "combos": {"slots": [["a", "b"], ["c", "d"]], "distinct": 3}})

    def meals(*chosen: str) -> dict[str, Any]:
        return response([{"type": "combo", "ids": list(c)} for c in chosen])

    assert surface.accepts(p, meals("ac", "ad", "bc"))
    assert reason(p, meals("ac", "ca", "bc")) == "reused"
    assert reason(p, meals("ab", "ac", "bc")) == "mismatch"
    assert reason(p, meals("ac")) == "missing"
    assert surface.interpret(p, meals("ac", "ad")).tasks[0].score == pytest.approx(0.667)
    assert solved(p)
    with pytest.raises(ValueError, match="not that many"):
        params({"type": "join", "combos": {"slots": [["a"], ["c"]], "distinct": 2}})


def test_any_numbers_that_make_each_line() -> None:
    task = {
        "type": "linesum",
        "nodes": [
            {"id": "a", "symbol": "square"},
            {"id": "b", "symbol": "square"},
            {"id": "c"},
            {"id": "d", "given": 2},
        ],
        "lines": [["a", "b", "c"], ["c", "d", "a"]],
        "total": 8,
    }
    p = params(task)

    def put(**values: int) -> dict[str, Any]:
        return response([{"type": "value", "node": n, "value": v} for n, v in values.items()])

    assert surface.accepts(p, put(a=3, b=3, c=2)) is False  # c + 2 + 3 = 7
    assert surface.accepts(p, put(a=2, b=2, c=4))
    assert reason(p, put(a=2, b=3, c=3)) == "not_same"
    assert reason(p, put(a=4, b=4, c=0)) == "too_small"
    assert reason(p, put(a=2, b=2)) == "missing"
    assert reason(p, put()) == "empty"
    assert reason(p, put(a=2, b=2, c=4, d=3)) == "mismatch"
    assert solved(p)
    used = params(task | {"values": [2, 2, 4]})
    assert solved(used)
    assert reason(params(task | {"values": [1, 1, 6]}), put(a=2, b=2, c=4)) == "wrong_values"
    shown = surface.stimulus(p)["tasks"][0]
    assert shown["total"] == 8
    assert surface.stimulus(params(task | {"printTotal": False}))["tasks"][0].get("total") is None


def test_one_kind_of_join_at_a_time() -> None:
    with pytest.raises(ValueError, match="exactly one"):
        params({"type": "join", "groups": [["a", "b"]], "open": True})
    with pytest.raises(ValueError, match="directed"):
        params({"type": "join", "order": {"rank": {"a": 1, "b": 2}}})


def test_a_typed_number_on_a_placing_sheet_is_not_a_stamp() -> None:
    state = surface.replay(
        params({"type": "linesum", "nodes": [{"id": n} for n in NAMES[:2]], "lines": [list(NAMES[:2])], "total": 3}),
        response([{"seq": 1, "t": 0, "type": "value", "node": NAMES[0], "value": 1}]),
    )
    assert state.values == {NAMES[0]: 1}
    assert not state.stamps


def test_a_number_bank_and_a_symbol_spelt_like_a_node() -> None:
    bank = list(range(1, 11))
    ten = {"nodes": [{"id": f"n{i}"} for i in range(10)], "lines": [[f"n{i}" for i in range(10)]], "total": 55}
    p = surface.CanvasParams.model_validate(
        {
            "scene": {
                "objects": [{"id": f"n{i}", "kind": "card", "shape": [[i, 0], [i + 1, 0], [i, 1]]} for i in range(10)]
            },
            "tools": ["pen"],
            "inks": ["red"],
            "tasks": [{"type": "linesum", "id": "l", "values": bank} | ten],
        }
    )
    assert solved(p)
    clash = surface.LinesumTask.model_validate(
        {"id": "l", "nodes": [{"id": "a", "symbol": "b"}, {"id": "b", "given": 2}], "lines": [["a", "b"]], "total": 3}
    )
    assert surface._numbering(clash) == {"a": 1}  # pyright: ignore[reportPrivateUsage]
