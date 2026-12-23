"""The canvas event log for the drawing families: pen strokes plus their own events (segment, tick, axis, ...).

Undo, erase and clear work as in `pen_canvas`; its replay then reads the live strokes, so palm and noise rules are one
rule everywhere. `estimate` events are locked once made: nothing removes them."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, cast

from strata_python import pen_canvas
from strata_python.maths._geometry import Point
from strata_python.maths._picture_family import as_list, as_map

__all__ = ["InkError", "Log", "log_response", "number", "point", "read_log", "stroke_event"]

InkError = pen_canvas.InkError
MAX_EVENTS = 2000
_LOCKED = ("estimate",)

_SHEET = pen_canvas.CanvasParams.model_validate(
    {
        "scene": {"objects": [{"id": "sheet", "kind": "decor", "shape": [[0, 0], [1, 0], [1, 1]]}]},
        "tools": ["pen", "eraser"],
        "inks": list(pen_canvas.INKS),
        "tasks": [{"id": "t", "type": "trace"}],
    }
)


class Log:
    def __init__(self, strokes: list[pen_canvas.Stroke], events: list[dict[str, object]], inputs: dict[str, object]):
        self.strokes, self.events, self.inputs = strokes, events, inputs

    def of(self, kind: str) -> list[dict[str, object]]:
        return [e for e in self.events if e.get("type") == kind]


def number(value: object, low: float = -1e6, high: float = 1e6) -> float | None:
    """A finite number in range, typed as a number or as its digits."""
    if type(value) is str and 0 < len(value) <= 12:
        try:
            value = float(value.strip())
        except ValueError:
            return None
    if type(value) is not int and type(value) is not float:
        return None
    if not low <= value <= high or not math.isfinite(value):
        return None
    return float(value)


def point(value: object) -> Point | None:
    pair = as_list(list(cast("Sequence[object]", value)) if isinstance(value, tuple) else value, 4)
    if pair is None or len(pair) < 2:
        return None
    x, y = number(pair[0], -100, 1100), number(pair[1], -100, 800)
    return None if x is None or y is None or isinstance(pair[0], str) or isinstance(pair[1], str) else (x, y)


def read_log(response: Mapping[str, object]) -> Log:
    """What is on the sheet; raise `InkError` for anything malformed or oversized."""
    raw = as_list(response.get("events", []), MAX_EVENTS)
    inputs = as_map(response.get("inputs", {}), 200)
    if raw is None or inputs is None:
        raise InkError("invalid_value")
    found: list[tuple[int, dict[str, object]]] = []
    for at, item in enumerate(raw):
        event = as_map(item, 12)
        if event is None or not isinstance(event.get("type"), str):
            raise InkError("invalid_value")
        seq = event.get("seq", at + 1)
        if type(seq) is not int or not 0 <= seq <= 10**9:
            raise InkError("invalid_value")
        found.append((seq, event))
    found.sort(key=lambda e: e[0])
    if len({s for s, _ in found}) != len(found):
        raise InkError("invalid_value")
    undone = {e.get("target") for _, e in found if e["type"] == "undo" and type(e.get("target")) is int}
    live: dict[int, dict[str, object]] = {}
    for seq, event in found:
        kind = event["type"]
        if kind == "undo" or (seq in undone and kind not in _LOCKED):
            continue
        if kind == "clear":
            live = {s: e for s, e in live.items() if e["type"] in _LOCKED}
        elif kind == "erase":
            targets = as_list(event.get("targets"), MAX_EVENTS)
            if targets is None:
                raise InkError("invalid_value")
            for target in targets:
                if type(target) is int and target in live and live[target]["type"] not in _LOCKED:
                    del live[target]
        else:
            live[seq] = event
    # The whole pen history goes to `replay`, not only what is left on the sheet: a touch made while the pen was down
    # is a palm even when that pen stroke was later erased or undone.
    ink: list[dict[str, object]] = []
    for seq, event in found:
        kind = event["type"]
        if kind in ("stroke", "clear"):
            ink.append({**event, "seq": seq})
        elif kind == "undo":
            target = event.get("target")
            if type(target) is int and target >= 0:
                ink.append({"seq": seq, "type": "undo", "target": target})
        elif kind == "erase":
            targets = cast("list[object]", event.get("targets"))
            kept = [t for t in targets if type(t) is int and t >= 0]
            ink.append({"seq": seq, "type": "erase", "targets": kept})
    strokes = pen_canvas.replay(_SHEET, {"kind": "canvas", "version": 1, "events": ink}).strokes
    return Log(strokes, [e for e in live.values() if e["type"] != "stroke"], inputs)


def stroke_event(path: Sequence[Point], ink: str = "black") -> dict[str, Any]:
    dense = pen_canvas.resample(path, 8)
    return {"type": "stroke", "pointer": "pen", "ink": ink, "points": [[x, y, k] for k, (x, y) in enumerate(dense)]}


def log_response(events: Sequence[Mapping[str, object]], inputs: Mapping[str, object] | None = None) -> dict[str, Any]:
    numbered = [{"seq": i + 1, "t": i * 3000, **e} for i, e in enumerate(events)]
    return {"kind": "canvas", "version": 1, "events": numbered, "inputs": dict(inputs or {})}
