"""`strata.maths.mirror_fold@1` (MEP mirror-and-fold spec): draw the other half of a picture across its axis or fold,
put the matching dots on the other side, or finish or cut a folded ribbon to a length.

The response is the pen canvas's event log, in its scene of 1000 by 700. The symmetry-design spec's tasks (`axes`,
`design`, `piece`, and `half` with colours or two axes) are in `_symmetry`."""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, model_validator

from strata_python import pen_canvas
from strata_python.exercises import Verdict
from strata_python.maths import _symmetry as symmetry
from strata_python.maths._parts import Part, verdict
from strata_python.maths._picture_family import BAD, PictureFamily
from strata_python.templates.pool import PooledParams

__all__ = ["MirrorFoldGenerator", "MirrorFoldParams", "check_mirror_fold", "example_mirror_fold", "mirror_fold_parts"]

Point = tuple[float, float]
Path = tuple[Point, ...]
_CM = 40.0  # scene units in a centimetre, unless a question says otherwise
_MERGE = 15.0  # marks closer than this are one dot

# Only there to have the pen canvas read the event log.
_SHEET = pen_canvas.CanvasParams.model_validate(
    {
        "scene": {"objects": [{"id": "sheet", "kind": "decor", "shape": [[0, 0], [1, 0], [1, 1]]}]},
        "tools": ["pen", "eraser"],
        "inks": ["black", "red", "blue", "green", "yellow", "brown", "pink", "violet"],
        "tasks": [{"id": "t", "type": "trace"}],
    }
)


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class Printed(_Frozen):
    """One coloured cell or region of a printed example design."""

    cell: tuple[int, int] | None = None
    region: str | None = None
    ink: symmetry.Ink


class MirrorItem(_Frozen):
    id: str = Field(pattern=r"^[a-z0-9-]{1,20}$")
    axis: tuple[Point, Point] | None = None  # every task but `axes`
    second_axis: tuple[Point, Point] | None = None  # `half`: mirror across both
    fills: tuple[symmetry.Fill, ...] = Field(default=(), max_length=12)  # `half`: colours to mirror
    outline: tuple[Point, ...] = Field(default=(), max_length=24)  # `axes`
    regions: tuple[symmetry.Figure, ...] = Field(default=(), max_length=40)  # `axes`: its colours
    given_axis: tuple[Point, Point] | None = None  # `axes`: printed, need not be drawn
    given: tuple[Path, ...] = Field(default=(), max_length=20)  # lines on one side of the axis
    answer: tuple[Path, ...] = Field(default=(), max_length=20)  # default: the reflection of `given`
    dots: tuple[Point, ...] = Field(default=(), max_length=9)


class Strip(_Frozen):
    fixed: Path = Field(min_length=2, max_length=10)  # the piece drawn whole, such as the top of a folded ribbon
    open: tuple[Point, Point]  # the straight piece to finish or cut, from the fold outwards


class MirrorFoldParams(_Frozen):
    """One stated question."""

    task: Literal["half", "dots", "strip", "axes", "design", "piece"]
    items: tuple[MirrorItem, ...] = Field(default=(), max_length=11)
    need: Literal["all"] | int = "all"  # `axes`: how many each item requires
    count_box: bool = False
    grid: symmetry.Grid | None = None
    cells: int | None = Field(default=None, ge=1, le=144)
    inks: tuple[symmetry.Ink, ...] = Field(default=("red",), min_length=1, max_length=8)
    regions: tuple[symmetry.Region, ...] = Field(default=(), max_length=24)  # `design`: such as butterfly wings
    designs: symmetry.Designs = symmetry.Designs()
    draw_axis: bool = False
    example: tuple[Printed, ...] = Field(default=(), max_length=60)  # a printed design that may not be handed back
    pieces: tuple[symmetry.Tile, ...] = Field(default=(), max_length=30)
    placed: symmetry.Placed | None = None
    axis: tuple[Point, Point] | None = None  # `piece`
    tolerance: float = Field(default=30.0, gt=0, le=100)
    strip: Strip | None = None
    units_per_cm: float = Field(default=_CM, gt=0, le=500)
    total_cm: float = Field(default=20.0, gt=0, le=200)
    tol_cm: float = Field(default=0.5, gt=0, le=5)
    mode: Literal["extend", "cut"] = "extend"

    @model_validator(mode="after")
    def _check(self) -> MirrorFoldParams:
        if _symmetrical(self):
            symmetry.validate(self)
            if not check_mirror_fold(self, example_mirror_fold(self)).correct:
                raise ValueError("this question cannot be answered as stated")
            return self
        if self.task == "strip":
            if self.strip is None or self.items:
                raise ValueError("a strip task has a strip and no items")
            if math.dist(*self.strip.open) < 1:
                raise ValueError("the open piece has a length")
            spare = _target(self) - math.dist(*self.strip.open)
            if self.mode == "extend" and spare <= self.tol_cm * self.units_per_cm:
                raise ValueError("there is nothing to add")
            if self.mode == "cut" and not 0 < _target(self) < math.dist(*self.strip.open):
                raise ValueError("there is nowhere to cut")
            if not all(0 <= x <= 1000 and 0 <= y <= 700 for x, y in _wanted_strip(self)):
                raise ValueError("the finished ribbon leaves the sheet")
            return self
        if not self.items or self.strip is not None or len({i.id for i in self.items}) != len(self.items):
            raise ValueError("items need their own ids")
        for item in self.items:
            if item.axis is None or math.dist(*item.axis) < 1:
                raise ValueError("an axis is two points apart")
            drawn = item.dots if self.task == "dots" else [p for path in item.given for p in path]
            if not drawn or (self.task == "half" and any(len(p) < 2 for p in item.given)):
                raise ValueError(f"{item.id} has nothing to mirror")
            sides = {_side(item, p) for p in drawn} - {0}
            if len(sides) != 1:
                raise ValueError(f"{item.id} must lie on one side of its axis")
        return self


def _symmetrical(q: MirrorFoldParams) -> bool:
    return q.task in ("axes", "design", "piece") or (
        q.task == "half" and any(i.fills or i.second_axis for i in q.items)
    )


def _axis(item: MirrorItem) -> tuple[Point, Point]:
    return cast("tuple[Point, Point]", item.axis)


def _side(item: MirrorItem, p: Point) -> int:
    (ax, ay), (bx, by) = _axis(item)
    cross = (bx - ax) * (p[1] - ay) - (by - ay) * (p[0] - ax)
    return 0 if abs(cross) / math.dist(*_axis(item)) < 2 else 1 if cross > 0 else -1


def _reflect(item: MirrorItem, p: Point) -> Point:
    (ax, ay), (bx, by) = _axis(item)
    dx, dy = bx - ax, by - ay
    t = ((p[0] - ax) * dx + (p[1] - ay) * dy) / (dx * dx + dy * dy)
    return (round(2 * (ax + t * dx) - p[0], 1), round(2 * (ay + t * dy) - p[1], 1))


def _answer(item: MirrorItem) -> list[list[Point]]:
    return [list(p) for p in item.answer] or [[_reflect(item, p) for p in path] for path in item.given]


def _area(q: MirrorFoldParams, points: Sequence[Point]) -> tuple[float, float, float, float]:
    pad = 2 * q.tolerance
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    return min(xs) - pad, min(ys) - pad, max(xs) + pad, max(ys) + pad


def _within(box: tuple[float, float, float, float], p: Point) -> bool:
    return box[0] <= p[0] <= box[2] and box[1] <= p[1] <= box[3]


def _share_near(points: Sequence[Point], reference: Sequence[Point], tolerance: float) -> float:
    return sum(any(math.dist(p, r) <= tolerance for r in reference) for p in points) / len(points)


def _dense(paths: Sequence[Sequence[Point]]) -> list[Point]:
    return [p for path in paths for p in pen_canvas.resample(path, 5)]


def _half(q: MirrorFoldParams, item: MirrorItem, strokes: Sequence[pen_canvas.Stroke]) -> str | None:
    answer = _answer(item)
    given = [p for path in item.given for p in path]
    side = -next(s for p in given if (s := _side(item, p)))
    box = _area(q, [p for path in answer for p in path])
    drawn = [
        p
        for stroke in strokes
        for p in pen_canvas.resample(stroke.points, 5)
        if _within(box, p) and _side(item, p) in (side, 0)
    ]
    # A line along the axis alone is not a half.
    if not any(_side(item, p) == side for p in drawn):
        return "empty"
    reference = _dense(answer)
    if _share_near(reference, drawn, q.tolerance) >= 0.8 and _share_near(drawn, reference, q.tolerance) >= 0.7:
        return None
    # The given half slid across, not turned over.
    original = _dense(item.given)
    mean = [sum(p[k] for p in drawn) / len(drawn) - sum(p[k] for p in original) / len(original) for k in (0, 1)]
    moved = [(x + mean[0], y + mean[1]) for x, y in original]
    if _share_near(moved, drawn, q.tolerance) >= 0.8:
        return "copied"
    return "incomplete" if _share_near(drawn, reference, q.tolerance) >= 0.7 else "off_line"


def _dots(q: MirrorFoldParams, item: MirrorItem, strokes: Sequence[pen_canvas.Stroke]) -> str | None:
    wanted = [_reflect(item, p) for p in item.dots]
    side = -next(s for p in item.dots if (s := _side(item, p)))
    # A domino's half reaches about as far from the axis as its dots do.
    box = _area(q, [*wanted, *item.dots])
    marks: list[Point] = []
    for stroke in strokes:
        centre = (
            sum(p[0] for p in stroke.points) / len(stroke.points),
            sum(p[1] for p in stroke.points) / len(stroke.points),
        )
        if _within(box, centre) and _side(item, centre) == side and all(math.dist(centre, m) > _MERGE for m in marks):
            marks.append(centre)
    if not marks:
        # Dots put beside the given ones, not across the axis, are a wrong answer and not a blank sheet.
        given = any(
            _within(box, s.points[0]) and all(math.dist(s.points[0], d) > q.tolerance for d in item.dots)
            for s in strokes
        )
        return "wrong_side" if given else "empty"
    if len(marks) != len(wanted):
        return "wrong_count"
    left = list(marks)
    for target in wanted:
        nearest = min(left, key=lambda m: math.dist(m, target))
        if math.dist(nearest, target) > q.tolerance:
            return "wrong_place"
        left.remove(nearest)
    return None


def _target(q: MirrorFoldParams) -> float:
    """How far along the open piece the ribbon must end, in scene units."""
    strip = cast("Strip", q.strip)
    fixed = sum(math.dist(a, b) for a, b in zip(strip.fixed, strip.fixed[1:], strict=False))
    return q.total_cm * q.units_per_cm - fixed


def _along(q: MirrorFoldParams, p: Point) -> tuple[float, float]:
    """How far `p` is along the open piece's line, and how far to the side of it."""
    (ax, ay), (bx, by) = cast("Strip", q.strip).open
    length = math.dist((ax, ay), (bx, by))
    ux, uy = (bx - ax) / length, (by - ay) / length
    return (p[0] - ax) * ux + (p[1] - ay) * uy, (p[0] - ax) * -uy + (p[1] - ay) * ux


def _at(q: MirrorFoldParams, along: float, aside: float = 0) -> Point:
    (ax, ay), (bx, by) = cast("Strip", q.strip).open
    length = math.dist((ax, ay), (bx, by))
    ux, uy = (bx - ax) / length, (by - ay) / length
    return (round(ax + ux * along - uy * aside, 1), round(ay + uy * along + ux * aside, 1))


def _wanted_strip(q: MirrorFoldParams) -> list[Point]:
    return [_at(q, 0), _at(q, _target(q))]


def _strip(q: MirrorFoldParams, strokes: Sequence[pen_canvas.Stroke]) -> str | None:
    if not strokes:
        return "empty"
    target, tol = _target(q), q.tol_cm * q.units_per_cm
    open_length = math.dist(*cast("Strip", q.strip).open)
    measured = [[_along(q, p) for p in pen_canvas.resample(s.points, 5)] for s in strokes]
    if q.mode == "extend":
        drawn = [p for stroke in measured for p in stroke if p[0] >= open_length - q.tolerance]
        if not drawn or sum(abs(side) <= q.tolerance for _, side in drawn) / len(drawn) < 0.8:
            return "off_line"
        end = max(a for a, side in drawn if abs(side) <= q.tolerance)
        return None if abs(end - target) <= tol else "too_short" if end < target else "too_long"
    cuts: list[float] = []
    others: list[list[tuple[float, float]]] = []
    for stroke in measured:
        sides = [s for _, s in stroke]
        span = max(a for a, _ in stroke) - min(a for a, _ in stroke)
        across = max(sides) - min(sides)
        # A cut goes from one side of the ribbon to the other, nearly square to it; a slant is a cross-out.
        if (
            min(sides) < 0 < max(sides)
            and across > 2 * span
            and all(-q.tolerance <= a <= open_length for a, _ in stroke)
        ):
            cuts.append(sum(a for a, _ in stroke) / len(stroke))
        else:
            others.append(stroke)
    if not cuts:
        return "incomplete"
    good = [c for c in cuts if abs(c - target) <= tol]
    if not good or len(good) != len(cuts):
        return "wrong_cut"
    crossed = [p for stroke in others for p in stroke if abs(p[1]) <= 3 * q.tolerance]
    if not crossed:
        return "incomplete"
    return None if sum(a > target for a, _ in crossed) / len(crossed) >= 0.8 else "wrong_piece"


def mirror_fold_parts(q: MirrorFoldParams, response: Mapping[str, object]) -> list[Part] | None:
    """For the symmetry-design tasks, each item with why it is wrong; None otherwise."""
    return symmetry.judge(q, response) if _symmetrical(q) else None


def check_mirror_fold(q: MirrorFoldParams, response: Mapping[str, object]) -> Verdict:
    """Judge an untrusted response; never raises."""
    if _symmetrical(q):
        parts = symmetry.judge(q, response)
        return BAD if parts is None else verdict(parts)
    try:
        strokes = pen_canvas.replay(_SHEET, response).strokes
    except pen_canvas.InkError:
        return BAD
    if q.task == "strip":
        reason = _strip(q, strokes)
        return Verdict(reason is None, float(reason is None), reason)
    judge = _half if q.task == "half" else _dots
    reasons = [judge(q, item, strokes) for item in q.items]
    failed = [r for r in reasons if r is not None]
    if not failed:
        return Verdict(True, 1.0)
    # A blank sheet is empty; a blank item beside drawn ones is named after what is wrong with those.
    reason = next((r for r in failed if r != "empty"), "empty" if len(failed) == len(reasons) else "incomplete")
    return Verdict(False, (len(reasons) - len(failed)) / len(reasons), reason)


def _response(lines: Sequence[Sequence[Point]]) -> dict[str, Any]:
    events = [
        {
            "seq": i + 1,
            "t": i * 3000,
            "type": "stroke",
            "pointer": "pen",
            "ink": "black",
            "points": [[x, y, k * 10] for k, (x, y) in enumerate(pen_canvas.resample(line, 8))],
        }
        for i, line in enumerate(lines)
    ]
    return {"kind": "canvas", "version": 1, "events": events, "submittedAt": len(events) * 3000 + 1000}


def _dot(p: Point) -> list[Point]:
    return [p, (p[0] + 6, p[1])]


def example_mirror_fold(q: MirrorFoldParams) -> dict[str, Any]:
    """A correct response."""
    if _symmetrical(q):
        return symmetry.example(q)
    if q.task == "half":
        return _response([path for item in q.items for path in _answer(item)])
    if q.task == "dots":
        return _response([_dot(_reflect(item, p)) for item in q.items for p in item.dots])
    target = _target(q)
    if q.mode == "extend":
        return _response([[_at(q, math.dist(*cast("Strip", q.strip).open)), _at(q, target)]])
    open_length = math.dist(*cast("Strip", q.strip).open)
    spare = (target + open_length) / 2
    return _response([[_at(q, target, -30), _at(q, target, 30)], [_at(q, spare - 20, -20), _at(q, spare + 20, 20)]])


def _made(rng: random.Random, task: str | None) -> MirrorFoldParams:
    task = task or rng.choice(("half", "dots", "strip"))
    axis = ((500.0, 150.0), (500.0, 550.0))
    if task == "axes":
        w, h = rng.choice(((300, 300), (400, 200), (200, 400)))
        outline = [[300, 200], [300 + w, 200], [300 + w, 200 + h], [300, 200 + h]]
        return MirrorFoldParams.model_validate(
            {"task": task, "items": [{"id": "a", "outline": outline}], "count_box": True}
        )
    if task == "design":
        spec = {"grid": {"cols": 4, "rows": 4}, "cells": rng.choice((6, 8)), "designs": {"need": 2}, "draw_axis": True}
        return MirrorFoldParams.model_validate({"task": task, **spec})
    if task == "piece":
        tile: dict[str, Any] = {"id": "t", "shape": "triangle", "colour": "black", "size": "large"}
        tile["polygon"] = [[-60, -40], [60, -40], [-60, 40]]
        placed = {"piece": "t", "at": [350, rng.randint(200, 500)], "turn": rng.choice((0, 90, 180, 270))}
        return MirrorFoldParams.model_validate({"task": task, "pieces": [tile], "placed": placed, "axis": axis})
    if task == "half":
        # Left halves of shapes that are not the same turned over as slid across.
        halves = (
            [[(500, 180), (320, 520)], [(410, 350), (500, 350)]],  # A
            [[(500, 180), (340, 300), (340, 520), (500, 520)]],  # a house
            [[(500, 220), (400, 180), (320, 300), (380, 460), (500, 520)]],  # an apple
        )
        item = {"id": "a", "axis": axis, "given": rng.choice(halves)}
        return MirrorFoldParams.model_validate({"task": task, "items": [item]})
    if task == "dots":
        spots = [(x, y) for x in (330.0, 410.0) for y in (250.0, 350.0, 450.0)]
        item = {"id": "a", "axis": axis, "dots": rng.sample(spots, rng.randint(1, 6))}
        return MirrorFoldParams.model_validate({"task": task, "items": [item]})
    mode = rng.choice(("extend", "cut"))
    fixed_cm = rng.randint(6, 9)
    open_cm = 6 if mode == "extend" else 16
    strip = {"fixed": [(100, 250), (100 + fixed_cm * _CM, 250)], "open": [(100, 350), (100 + open_cm * _CM, 350)]}
    return MirrorFoldParams.model_validate({"task": task, "strip": strip, "mode": mode})


def _prompt(q: MirrorFoldParams) -> str:
    if q.task == "axes":
        return "Draw every mirror line." + (" Write how many." if q.count_box else "")
    if q.task == "design":
        how = f"Colour {q.cells} squares" if q.cells else "Colour it"
        line = " Draw its mirror line." if q.draw_axis else ""
        if q.designs.need > 1:
            how = f"Make {q.designs.need} different symmetrical designs."
            return how + (f" Colour {q.cells} squares in each." if q.cells else "") + line.replace("its", "each")
        return how + " to make a symmetrical design." + line
    if q.task == "piece":
        return "Put down the mirror image of the piece."
    if q.task == "half" and _symmetrical(q):
        return "Draw and colour the other half."
    if q.task == "half":
        return "Draw the other half."
    if q.task == "dots":
        return "Draw the dots on the other side so that both sides match."
    verb = "Finish the ribbon" if q.mode == "extend" else "Draw the cut and cross out the piece you do not need"
    return f"{verb} so that it is {q.total_cm:g} cm long."


class MirrorFoldGeneratorParams(PooledParams, _Frozen):
    task: Literal["half", "dots", "strip", "axes", "design", "piece"] | None = None
    spec: MirrorFoldParams | None = None


class MirrorFoldGenerator(PictureFamily[MirrorFoldParams]):
    """Native generator for `strata.maths.mirror_fold@1`."""

    ref = "strata.maths.mirror_fold"
    question_model = MirrorFoldParams
    params_model = MirrorFoldGeneratorParams
    lean_key = True

    def question(self, params: BaseModel, rng: random.Random) -> MirrorFoldParams:
        p = cast("MirrorFoldGeneratorParams", params)
        return p.spec or _made(rng, p.task)

    def stimulus(self, q: MirrorFoldParams, rng: random.Random) -> dict[str, Any]:
        del rng
        out: dict[str, Any] = {"kind": "mirror_fold", "task": q.task, "prompt": _prompt(q)}
        if q.task == "strip":
            strip = cast("Strip", q.strip)
            out |= {
                "strip": strip.model_dump(mode="json"),
                "mode": q.mode,
                "units_per_cm": q.units_per_cm,  # for the ruler
            }
        elif q.task == "design":
            grid = cast("symmetry.Grid", q.grid)
            out |= {
                "boxes": [f"g{n + 1}" for n in range(grid.boxes)],
                "need": q.designs.need,
                "inks": list(q.inks),
                "draw_axis": q.draw_axis,
                "example": [e.model_dump(mode="json", exclude_none=True) for e in q.example],
            }
            if q.regions:
                out["regions"] = [r.model_dump(mode="json") for r in q.regions]
            else:
                out["grid"] = {"cols": grid.cols, "rows": grid.rows, "origin": [50, 50], "cell": grid.cell}
            if q.cells:
                out["cells"] = q.cells
        elif q.task == "piece":
            out |= {
                "pieces": [p.model_dump(mode="json") for p in q.pieces],
                "placed": cast("symmetry.Placed", q.placed).model_dump(mode="json"),
                "axis": [list(p) for p in cast("tuple[Point, Point]", q.axis)],
                "turn_step": 45,
            }
        elif q.task == "axes":
            out["count_box"] = q.count_box
            out["items"] = [
                i.model_dump(mode="json", include={"id", "outline", "regions", "given_axis"}, exclude_none=True)
                for i in q.items
            ]
        else:
            out["inks"] = ["black", *dict.fromkeys(f.ink for i in q.items for f in i.fills)]
            out["items"] = [
                {"id": i.id, "axis": [list(p) for p in _axis(i)]}
                | ({"given": [[list(p) for p in path] for path in i.given]} if q.task == "half" else {})
                | ({"dots": [list(p) for p in i.dots]} if q.task == "dots" else {})
                | ({"second_axis": [list(p) for p in i.second_axis]} if i.second_axis else {})
                | ({"fills": [f.model_dump(mode="json") for f in i.fills]} if i.fills else {})
                for i in q.items
            ]
        return out

    def example(self, q: MirrorFoldParams) -> dict[str, Any]:
        return example_mirror_fold(q)

    def judge(self, q: MirrorFoldParams, response: Mapping[str, object]) -> Verdict:
        return check_mirror_fold(q, response)

    def traps(self, q: MirrorFoldParams) -> list[tuple[dict[str, Any], str]]:
        if q.task == "dots" and len(q.items) == 1:
            extra = [_dot(_reflect(q.items[0], p)) for p in q.items[0].dots]
            box = _area(q, [*[_reflect(q.items[0], p) for p in q.items[0].dots]])
            return [(_response([*extra, _dot((box[2] - 8, box[3] - 8))]), "wrong_count")]
        return []
