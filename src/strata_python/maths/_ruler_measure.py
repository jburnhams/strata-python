"""The authored side of `strata.maths.ruler@1`: `measure` (read a figure, type lengths and what follows from them),
`draw` with several stated lines, and `mark` (points a distance apart). `ruler` holds the params and the generator.

Everything is judged from true geometry in the key. Arithmetic on measured lengths is a small expression language,
so a real distance, perimeter or area can follow the pupil's own accepted reading."""

from __future__ import annotations

import ast
import itertools
import math
import operator
import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, model_validator

from strata_python import pen_canvas
from strata_python.maths import _marks as marks
from strata_python.maths._geometry import Point, segment_distance
from strata_python.maths._parts import Part
from strata_python.maths._value_parse import Bad, parse_number

__all__ = [
    "Box",
    "DrawLine",
    "Figure",
    "GivenPoint",
    "Mark",
    "Measure",
    "Path",
    "box_unit",
    "chains",
    "check_boxes",
    "covered",
    "draw_example",
    "draw_parts",
    "mark_example",
    "mark_parts",
    "measure_example",
    "measure_parts",
    "quantity",
    "straight_line",
    "zones",
]

Unit = Literal["mm", "cm", "m", "km", "mm2", "cm2", "m2"]
Ink = Literal["red", "blue", "green", "yellow", "brown", "pink", "violet"]  # black is the pencil
Direction = Literal["left", "right", "up", "down"]
_ID = r"^[a-z][a-z0-9_]{0,19}$"  # also a name in an expression
_SIZE = {"mm": 1.0, "cm": 10.0, "m": 1000.0, "km": 1e6, "mm2": 1.0, "cm2": 100.0, "m2": 1e6}
_TOLERANCE = {"mm": 1.0, "cm": 0.5, "half_cm": 0.25}
_NEAR = 0.3  # centimetres: a tick on a line, a join, a bend
_EPS = 1e-6


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


def _on_sheet(points: Sequence[Point]) -> bool:
    return all(0 <= x <= 1000 and 0 <= y <= 700 for x, y in points)


def _length(points: Sequence[Point]) -> float:
    return sum(math.dist(a, b) for a, b in itertools.pairwise(points))


class Path(_Frozen):
    """A drawn line of the figure. `none` is drawn by the figure's art instead."""

    id: str = Field(pattern=_ID)
    points: tuple[Point, ...] = Field(min_length=2, max_length=200)
    closed: bool = False
    style: Literal["solid", "dashed", "dotted", "none"] = "solid"


class Label(_Frozen):
    text: str = Field(min_length=1, max_length=80)
    at: Point


class Figure(_Frozen):
    paths: tuple[Path, ...] = Field(default=(), max_length=60)
    labels: tuple[Label, ...] = Field(default=(), max_length=60)
    picture: str | None = None  # art the app knows by reference, drawn under the paths at sheet scale
    alt: str | None = None


class Measure(_Frozen):
    """A length on the figure, never sent to the browser. Its number in an expression is in `unit` (cm for half_cm)."""

    id: str = Field(pattern=_ID)
    points: tuple[Point, ...] = Field(min_length=2, max_length=200)
    unit: Literal["mm", "cm", "half_cm"] = "mm"
    tolerance: float | None = Field(default=None, ge=0, le=50)
    percent: float | None = Field(default=None, gt=0, le=10)  # for curves

    @model_validator(mode="after")
    def _check(self) -> Measure:
        if not _on_sheet(self.points) or _length(self.points) < 1:
            raise ValueError(f"measure {self.id} must be a length on the sheet")
        return self

    def value(self, units_per_cm: float) -> float:
        return round(_length(self.points) / units_per_cm * (10 if self.unit == "mm" else 1), 1)

    def allowed(self, units_per_cm: float) -> float:
        if self.percent is not None:
            return self.value(units_per_cm) * self.percent / 100
        return _TOLERANCE[self.unit] if self.tolerance is None else self.tolerance


class Box(_Frozen):
    """One answer box. `expr` works over measure ids (left out: the measure with the box's own id)."""

    id: str = Field(pattern=_ID)
    expr: str | None = Field(default=None, max_length=200)
    any_of: tuple[str, ...] = Field(default=(), max_length=8)  # other expressions also right ("pick a rectangle")
    unit: Unit | None = None
    type_unit: bool = False  # the pupil writes the unit; otherwise it is printed after the box
    tolerance: float | None = Field(default=None, ge=0, le=1e6)
    follow: bool = True  # accept what follows from the pupil's own accepted readings
    estimate: bool = False  # stored and locked before the ruler shows; marked only with a band
    band: tuple[float, float] | None = None
    choices: tuple[str, ...] = Field(default=(), max_length=12)  # picked, not typed
    accept: tuple[str, ...] = Field(default=(), max_length=8)  # words instead of a number
    label: str | None = Field(default=None, max_length=80)
    at: Point | None = None


class Printed(_Frozen):
    a: Point
    b: Point


class Fill(_Frozen):
    """A colour over part of a line: a length, a share, or whatever the others leave."""

    ink: Ink
    mm: float | None = Field(default=None, gt=0, le=200)
    n: int | None = Field(default=None, ge=1, le=20)
    d: int | None = Field(default=None, ge=1, le=20)
    rest: bool = False

    @model_validator(mode="after")
    def _one(self) -> Fill:
        if (self.n is None) != (self.d is None) or sum((self.mm is not None, self.n is not None, self.rest)) != 1:
            raise ValueError("a fill is mm, or n and d, or rest")
        return self


class DrawLine(_Frozen):
    """One line the pupil draws (or, `printed`, only colours), in its own band of the sheet."""

    id: str = Field(pattern=_ID)
    label: str | None = Field(default=None, max_length=40)
    length_mm: float | None = Field(default=None, gt=0, le=200)
    over_mm: float | None = Field(default=None, gt=0, le=200)  # strictly longer than this
    under_mm: float | None = Field(default=None, gt=0, le=200)  # and strictly shorter than this
    of: str | None = None  # `times`/`over` of an earlier line
    times: int = Field(default=1, ge=1, le=10)
    over: int = Field(default=1, ge=1, le=10)
    parallel_mm: float | None = Field(default=None, gt=0, le=100)  # two lines this far apart
    printed: Printed | None = None
    parts: int | None = Field(default=None, ge=2, le=10)
    ticks_mm: tuple[float, ...] = Field(default=(), max_length=12)  # from either end
    fills: tuple[Fill, ...] = Field(default=(), max_length=4)
    written: Literal["mm", "cm"] | None = None  # a box for the length the pupil drew


class GivenPoint(_Frozen):
    id: str = Field(pattern=_ID)
    at: Point
    label: str | None = Field(default=None, max_length=40)


class Mark(_Frozen):
    """A point to put `mm` from a given point or an earlier mark. A labelled mark is stamped; else it is a tick."""

    id: str = Field(pattern=_ID)
    start: str = Field(alias="from", pattern=_ID)
    mm: float = Field(gt=0, le=200)
    direction: Direction | None = None
    along: str | None = None  # a figure path: the distance follows its folds or arms
    label: str | None = Field(default=None, max_length=40)
    tolerance_mm: float | None = Field(default=None, gt=0, le=10)


# --------------------------------------------------------------------------------------------------------- expressions

_OPS: dict[type, Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: lambda a, b: a / b,
}


def _walk(node: ast.expr, names: Mapping[str, float]) -> float:
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_walk(node.left, names), _walk(node.right, names))
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return float(cast("float", node.value))
    if isinstance(node, ast.Name):
        return names[node.id]
    raise ValueError("an expression is numbers, measure ids and + - * /")


def names_in(expr: str) -> list[str]:
    tree = ast.parse(expr, mode="eval")
    return sorted({n.id for n in ast.walk(tree) if isinstance(n, ast.Name)})


def evaluate(expr: str, names: Mapping[str, float]) -> float:
    return _walk(ast.parse(expr, mode="eval").body, names)


def _exprs(box: Box) -> tuple[str, ...]:
    return (box.expr or box.id, *box.any_of)


def check_boxes(boxes: Sequence[Box], measures: Sequence[Measure], units_per_cm: float) -> None:
    true = {m.id: m.value(units_per_cm) for m in measures}
    for box in boxes:
        own = next((m for m in measures if m.id == (box.expr or box.id)), None)
        if own and box.unit and box.unit != ("mm" if own.unit == "mm" else "cm"):
            raise ValueError(f"box {box.id} is not in its measure's unit; write the conversion in expr")
        if box.accept or (box.estimate and box.expr is None):
            continue
        for expr in _exprs(box):
            try:
                used = names_in(expr)
                if len(used) > 8 or set(used) - set(true):
                    raise ValueError(f"box {box.id} uses an unknown measure")
                evaluate(expr, true)
            except (SyntaxError, ZeroDivisionError, RecursionError) as error:
                raise ValueError(f"box {box.id} has no usable expression") from error


# ----------------------------------------------------------------------------------------------------------- quantities

_UNIT = re.compile(r"(mm2|cm2|m2|km|mm|cm|m)(?![a-z0-9])")


def quantity(raw: object, unit: str | None, typed: bool = False) -> tuple[float | None, str | None]:
    """What is written, in `unit`, or why not. "43 mm", "4.3 cm" and "12 km 800 m" are read; a bare number is `unit`."""
    if type(raw) in (int, float):
        raw = str(raw)
    if not isinstance(raw, str) or not raw.strip():
        return None, "empty"
    if len(raw) > 60:
        return None, "wrong_value"
    text = raw.strip().lower().replace("²", "2").replace("^2", "2").replace("sq cm", "cm2").replace("sq mm", "mm2")
    pieces = _UNIT.split(text)
    try:
        if len(pieces) == 1:
            value = float(parse_number(text).value)
            return (None, "missing_unit") if typed and unit else (value, None)
        if pieces[-1].strip():
            return None, "wrong_value"
        total = 0.0
        for number, said in zip(pieces[:-1:2], pieces[1::2], strict=True):
            if unit is None or said.endswith("2") != unit.endswith("2"):
                return None, "wrong_unit"
            total += float(parse_number(number.strip()).value) * _SIZE[said] / _SIZE[unit]
    except (Bad, OverflowError, ValueError, ZeroDivisionError):
        return None, "wrong_value"
    return total, None


def written(value: float, unit: str | None) -> str:
    text = f"{value:.4f}".rstrip("0").rstrip(".")
    return f"{text} {unit}" if unit else text


# -------------------------------------------------------------------------------------------------------------- measure


def box_unit(box: Box, measures: Sequence[Measure]) -> str | None:
    """The unit a box is answered in: its own, else that of the one length it reads."""
    if box.unit:
        return box.unit
    m = next((m for m in measures if m.id == (box.expr or box.id)), None)
    return None if m is None else ("mm" if m.unit == "mm" else "cm")


def _fits(
    box: Box,
    value: float,
    measures: Mapping[str, Measure],
    readers: Mapping[str, str],
    pupil: Mapping[str, float],
    units_per_cm: float,
) -> bool:
    """Is `value` what the box's expression gives, from the true lengths or from the pupil's accepted readings?"""
    for expr in _exprs(box):
        bare = expr in measures
        extra = 0.0 if bare else (box.tolerance or 0.0)
        for own in (False, True) if box.follow else (False,):
            choices: list[tuple[float, ...]] = []
            used = names_in(expr)
            # An expression can turn inside the tolerance, so sample across it; an odd count keeps ends and middle.
            steps = max(3, int(4000 ** (1 / max(1, len(used)))) - 1 | 1)
            for name in used:
                m = measures[name]
                true = m.value(units_per_cm)
                if name in readers and readers[name] != box.id:
                    choices.append((pupil.get(name, true) if own else true,))
                else:  # nothing the pupil wrote for it: any reading within tolerance will do
                    allowed = box.tolerance if bare and box.tolerance is not None else m.allowed(units_per_cm)
                    choices.append(tuple(true + allowed * (2 * n / (steps - 1) - 1) for n in range(steps)))
            try:
                found = [evaluate(expr, dict(zip(used, v, strict=True))) for v in itertools.product(*choices)]
            except ZeroDivisionError:
                continue
            if min(found) - extra - _EPS <= value <= max(found) + extra + _EPS:
                return True
    return False


def estimates(log: marks.Log) -> dict[str, float]:
    found: dict[str, float] = {}
    for event in log.of("estimate"):
        line, value = event.get("line"), marks.number(event.get("value"), 0, 1e6)
        if isinstance(line, str) and value is not None:
            found.setdefault(line, value)  # the first is the locked one
    return found


def measure_parts(boxes: Sequence[Box], measures: Sequence[Measure], units_per_cm: float, log: marks.Log) -> list[Part]:
    by_id = {m.id: m for m in measures}
    readers: dict[str, str] = {}
    for box in boxes:
        if not box.estimate and not box.accept and (box.expr or box.id) in by_id:
            readers.setdefault(box.expr or box.id, box.id)
    guessed = estimates(log)
    locked = all(b.id in guessed for b in boxes if b.estimate)
    pupil: dict[str, float] = {}
    found: dict[str, str | None] = {}
    # Readings first, so that everything derived from them can follow them.
    for box in sorted(boxes, key=lambda b: b.id not in readers.values()):
        if box.estimate:
            value = guessed.get(box.id)
            if value is None:
                found[box.id] = "empty"
            else:
                band = box.band
                found[box.id] = None if band is None or band[0] <= value <= band[1] else "wrong_value"
            continue
        raw = log.inputs.get(box.id)
        if not locked:  # the ruler stays hidden until every estimate is in
            found[box.id] = "empty"
        elif box.accept:
            said = raw.strip().casefold() if isinstance(raw, str) else ""
            right = said in {a.casefold() for a in box.accept}
            found[box.id] = None if right else ("wrong_value" if said else "empty")
        else:
            unit = box_unit(box, measures)
            value, reason = quantity(raw, unit, box.type_unit)
            if value is not None and not _fits(box, value, by_id, readers, pupil, units_per_cm):
                reason = "wrong_length" if box.id in readers.values() else "wrong_value"
            found[box.id] = reason
            expr = box.expr or box.id
            if value is not None and reason is None and readers.get(expr) == box.id:
                m = by_id[expr]
                pupil[expr] = value * _SIZE[unit or "cm"] / _SIZE["mm" if m.unit == "mm" else "cm"]
    return [(b.id, found[b.id]) for b in boxes]


def measure_example(
    boxes: Sequence[Box], measures: Sequence[Measure], units_per_cm: float
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    values = {m.id: m.value(units_per_cm) for m in measures}
    events: list[dict[str, Any]] = []
    inputs: dict[str, Any] = {}
    for box in boxes:
        if box.estimate:
            events.append({"type": "estimate", "line": box.id, "value": sum(box.band) / 2 if box.band else 1})
        elif box.accept:
            offered = [c for c in box.choices if c.casefold() in {a.casefold() for a in box.accept}]
            if box.choices and not offered:
                raise ValueError(f"box {box.id} offers no right choice")
            inputs[box.id] = offered[0] if offered else box.accept[0]
        else:
            unit = box_unit(box, measures)
            true = evaluate(box.expr or box.id, values)
            if not box.choices:
                inputs[box.id] = written(true, unit)
                continue
            read = [(c, quantity(c, unit)[0]) for c in box.choices]
            near = [(abs(v - true), c) for c, v in read if v is not None]
            if not near:
                raise ValueError(f"box {box.id} offers no right choice")
            inputs[box.id] = min(near)[1]
    return events, inputs


# ----------------------------------------------------------------------------------------------------------------- draw


def covered(a: Point, b: Point, strokes: Sequence[pen_canvas.Stroke], near: float) -> float:
    """How much of the line from a to b the strokes go over, in scene units."""
    length = math.dist(a, b)
    ux, uy = (b[0] - a[0]) / length, (b[1] - a[1]) / length
    spans: list[tuple[float, float]] = []
    for stroke in strokes:
        dense = pen_canvas.resample(stroke.points, 4)
        for p, q in itertools.pairwise(dense):
            if segment_distance(p, a, b) <= near and segment_distance(q, a, b) <= near:
                s = sorted(max(0.0, min(length, (r[0] - a[0]) * ux + (r[1] - a[1]) * uy)) for r in (p, q))
                spans.append((s[0], s[1]))
    total, end = 0.0, 0.0
    for lo, hi in sorted(spans):
        if hi > end:
            total += hi - max(lo, end)
            end = hi
    return total


def chains(paths: Sequence[Sequence[Point]], near: float) -> int:
    """How many separate lines the strokes make."""
    return len(_groups(paths, near))


def _groups(paths: Sequence[Sequence[Point]], near: float) -> list[list[Sequence[Point]]]:
    """Strokes that make one line: an end of one is on the other."""

    def touches(a: Sequence[Point], b: Sequence[Point]) -> bool:
        sides = list(itertools.pairwise(b)) or [(b[0], b[0])]
        return any(segment_distance(p, *s) <= near for p in (a[0], a[-1]) for s in sides)

    group = list(range(len(paths)))
    for i, j in itertools.combinations(range(len(paths)), 2):
        if group[i] != group[j] and (touches(paths[i], paths[j]) or touches(paths[j], paths[i])):
            old = group[j]
            group = [group[i] if g == old else g for g in group]
    return [[p for p, g in zip(paths, group, strict=True) if g == k] for k in dict.fromkeys(group)]


def straight_line(paths: Sequence[Sequence[Point]], near: float) -> tuple[Point, Point] | None:
    """The ends of strokes that make one straight line, or None if they bend."""
    points = [p for path in paths for p in pen_canvas.resample(path, 8)]
    # The two points furthest apart, found from the furthest of any point: exact for a nearly straight line.
    first = max(points, key=lambda p: math.dist(p, points[0]))
    last = max(points, key=lambda p: math.dist(p, first))
    if math.dist(first, last) < 1 or max(segment_distance(p, first, last) for p in points) >= near:
        return None
    return first, last


def zones(lines: Sequence[DrawLine]) -> list[tuple[float, float]]:
    """The band of the sheet each line is drawn in, top to bottom."""
    height = 700 / len(lines)
    return [(round(n * height, 1), round((n + 1) * height, 1)) for n in range(len(lines))]


def _targets(lines: Sequence[DrawLine], drawn: Mapping[str, float], line: DrawLine) -> list[float]:
    """The lengths (mm) that are right: from the stated base line, or from the one the pupil drew."""
    if line.length_mm is not None:
        return [line.length_mm]
    if line.of is None:
        return []
    base = next(x for x in lines if x.id == line.of)
    bases = _targets(lines, {}, base) + ([drawn[base.id]] if base.id in drawn else [])
    return [b * line.times / line.over for b in bases]


def _length_reason(
    lines: Sequence[DrawLine], line: DrawLine, drawn: Mapping[str, float], mm: float, tolerance: float
) -> str | None:
    if (line.over_mm is not None and mm <= line.over_mm) or (line.under_mm is not None and mm >= line.under_mm):
        return "wrong_length"
    targets = _targets(lines, drawn, line)
    if targets and all(abs(mm - t) > tolerance + 0.2 for t in targets):
        return "wrong_length"
    return None


def _ticks_reason(
    line: DrawLine, ends: tuple[Point, Point], ticks: Sequence[Point], units_per_cm: float, tolerance_cm: float
) -> str | None:
    first, last = ends
    near = _NEAR * units_per_cm
    length = math.dist(first, last)
    ux, uy = (last[0] - first[0]) / length, (last[1] - first[1]) / length
    along: list[float] = []
    for a in sorted(
        (t[0] - first[0]) * ux + (t[1] - first[1]) * uy for t in ticks if segment_distance(t, first, last) <= near
    ):
        if near < a < length - near and (not along or a - along[-1] > near):
            along.append(a)
    limit = tolerance_cm + 0.02
    if line.parts is not None:
        if len(along) != line.parts - 1:
            return "wrong_parts"
        gaps = [b - a for a, b in itertools.pairwise([0.0, *along, length])]
        return "unequal" if any(abs(g - length / line.parts) / units_per_cm > limit for g in gaps) else None
    if len(along) != len(line.ticks_mm):
        return "wrong_parts"
    wants = [t / 10 * units_per_cm for t in sorted(line.ticks_mm)]
    for found in (along, sorted(length - a for a in along)):
        if all(abs(a - w) / units_per_cm <= limit for a, w in zip(found, wants, strict=True)):
            return None
    return "wrong_distance"


def _fill_wants(line: DrawLine, mm: float) -> dict[str, float]:
    wants: dict[str, float] = {}
    for f in line.fills:
        if not f.rest:
            wants[f.ink] = wants.get(f.ink, 0.0) + (f.mm if f.mm is not None else mm * (f.n or 0) / (f.d or 1))
    for f in line.fills:
        if f.rest:
            wants[f.ink] = mm - sum(wants.values())
    return wants


def _fill_reason(
    line: DrawLine,
    ends: tuple[Point, Point],
    colour: Sequence[pen_canvas.Stroke],
    units_per_cm: float,
    tolerance_cm: float,
) -> str | None:
    near = _NEAR * units_per_cm
    mm = math.dist(*ends) / units_per_cm * 10
    wants = _fill_wants(line, mm)

    def over(strokes: Sequence[pen_canvas.Stroke]) -> float:
        return covered(*ends, strokes, near) / units_per_cm

    if over([s for s in colour if s.ink not in wants]) > tolerance_cm:
        return "wrong_ink"
    got = {ink: over([s for s in colour if s.ink == ink]) for ink in wants}
    if not any(got.values()):
        return "empty"
    twice = sum(got.values()) - over([s for s in colour if s.ink in wants])
    bad = twice > tolerance_cm or any(abs(got[ink] - want / 10) > tolerance_cm + 0.02 for ink, want in wants.items())
    return "wrong_fraction" if bad else None


def draw_parts(
    lines: Sequence[DrawLine], distinct: bool, units_per_cm: float, tolerance_cm: float, log: marks.Log
) -> list[Part] | None:
    near = _NEAR * units_per_cm
    # Black is the pencil that draws; any other colour goes over what is drawn.
    pencil: list[list[Point]] = [list(s.points) for s in log.strokes if s.ink == "black"]
    colour = [s for s in log.strokes if s.ink != "black"]
    for event in log.of("segment"):
        a, b = marks.point(event.get("a")), marks.point(event.get("b"))
        if a is None or b is None:
            return None
        pencil.append([a, b])
    ticks: list[Point] = []
    for event in log.of("tick")[:100]:
        at = marks.point(event.get("at"))
        if at is None:
            return None
        ticks.append(at)
    if len(pencil) > 60:
        return None
    pencil = [p for p in pencil if _length(p) > near]
    parts: list[Part] = []
    drawn: dict[str, float] = {}
    said: list[float] = []
    for line, (top, bottom) in zip(lines, zones(lines), strict=True):
        if line.printed:
            ends = (line.printed.a, line.printed.b)
            here: list[tuple[Point, Point] | None] = [ends]
        else:
            mine = [p for p in pencil if top <= sum(y for _, y in p) / len(p) < bottom or len(lines) == 1]
            here = [straight_line(g, near) for g in _groups(mine, near)]
        want = 2 if line.parallel_mm is not None else 1
        reason: str | None = None
        if len(here) != want:
            reason = "empty" if not here else "wrong_length"
        elif any(e is None for e in here):
            reason = "not_straight"
        found = [e for e in here if e is not None] if reason is None else []
        for ends in found:
            mm = math.dist(*ends) / units_per_cm * 10
            if not line.printed:
                reason = reason or _length_reason(lines, line, drawn, mm, tolerance_cm * 10)
            drawn[line.id] = mm
        if len(found) == 2:
            (a, b), (c, d) = found
            angle = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]) - math.atan2(d[1] - c[1], d[0] - c[0]))
            length = math.dist(a, b)
            mid = ((c[0] + d[0]) / 2, (c[1] + d[1]) / 2)
            gap = abs((b[0] - a[0]) * (mid[1] - a[1]) - (b[1] - a[1]) * (mid[0] - a[0])) / length
            if abs((angle + 90) % 180 - 90) > 3:
                reason = reason or "not_parallel"
            elif abs(gap / units_per_cm * 10 - (line.parallel_mm or 0)) > 2.2:
                reason = reason or "wrong_gap"
        parts.append((line.id, reason))
        if line.parts is not None or line.ticks_mm:
            tick = _ticks_reason(line, found[0], ticks, units_per_cm, tolerance_cm) if found else "empty"
            parts.append((f"ticks.{line.id}", tick))
        if line.fills:
            fill = _fill_reason(line, found[0], colour, units_per_cm, tolerance_cm) if found else "empty"
            parts.append((f"fill.{line.id}", fill))
        if line.written:
            value, why = quantity(log.inputs.get(f"len.{line.id}"), line.written)
            if value is not None:
                mm = value * _SIZE[line.written]
                said.append(mm)
                if line.id not in drawn or abs(mm - drawn[line.id]) > 1.2:
                    why = "wrong_written"
            parts.append((f"len.{line.id}", why))
    if distinct:
        own = [drawn[x.id] for x in lines if x.id in drawn]
        # Written lengths say finer differences were meant, so drawn ones then need only not coincide.
        close = 0.5 if said else 1.0
        same = len({round(v, 1) for v in said}) < len(said) or any(
            abs(a - b) <= close for a, b in itertools.combinations(own, 2)
        )
        parts.append(("distinct", "same_as_other" if same else ("empty" if len(own) < len(lines) else None)))
    return parts


def draw_example(lines: Sequence[DrawLine], units_per_cm: float) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    events: list[dict[str, Any]] = []
    inputs: dict[str, Any] = {}
    drawn: dict[str, float] = {}
    for n, (line, (top, bottom)) in enumerate(zip(lines, zones(lines), strict=True)):
        if line.printed:
            a, b = line.printed.a, line.printed.b
        else:
            targets = _targets(lines, drawn, line)
            if targets:
                mm = targets[0]
            else:  # a range, or a parallel pair of any length
                low = line.over_mm or min(20.0, (line.under_mm or 40.0) / 2)
                high = line.under_mm or low + 40
                mm = low + (high - low) * (n + 1) / (len(lines) + 1)
                mm = round(mm, 1)
            y = round(top + 10, 1)
            a, b = (20.0, y), (20.0 + mm / 10 * units_per_cm, y)
            events.append({"type": "segment", "a": list(a), "b": list(b)})
            if line.parallel_mm is not None:
                y2 = y + line.parallel_mm / 10 * units_per_cm
                if y2 >= bottom + 100:
                    raise ValueError("the parallel lines do not fit their band")
                # Both lines keep their middle in the band.
                events.append({"type": "segment", "a": [a[0], y2], "b": [b[0], y2]})
        length = math.dist(a, b)
        drawn[line.id] = length / units_per_cm * 10

        def at(mm: float, start: Point = a, end: Point = b, whole: float = length) -> list[float]:
            t = mm / 10 * units_per_cm / whole
            return [start[0] + (end[0] - start[0]) * t, start[1] + (end[1] - start[1]) * t]

        total = drawn[line.id]
        for k in range(1, line.parts or 1):
            events.append({"type": "tick", "at": at(total * k / cast("int", line.parts))})
        events += [{"type": "tick", "at": at(t)} for t in line.ticks_mm]
        done = 0.0
        for ink, mm in _fill_wants(line, total).items():
            start, end = at(done), at(done + mm)
            events.append(marks.stroke_event([(start[0], start[1]), (end[0], end[1])], ink))
            done += mm
        if line.written:
            inputs[f"len.{line.id}"] = written(total / _SIZE[line.written], line.written)
    return events, inputs


# ----------------------------------------------------------------------------------------------------------------- mark

_HEADING = {"right": 0.0, "down": 90.0, "left": 180.0, "up": -90.0}  # y grows down the sheet


def _arc(path: Sequence[Point], p: Point, near: float) -> float | None:
    """How far along `path` the point is, or None if it is off it."""
    best: tuple[float, float] | None = None
    done = 0.0
    for a, b in itertools.pairwise(path):
        side = math.dist(a, b)
        if side:
            t = max(0.0, min(1.0, ((p[0] - a[0]) * (b[0] - a[0]) + (p[1] - a[1]) * (b[1] - a[1])) / side**2))
            off = math.dist(p, (a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])))
            if off <= near and (best is None or off < best[0]):
                best = (off, done + t * side)
        done += side
    return None if best is None else best[1]


def _mark_reason(
    m: Mark, start: Point, at: Point, path: Sequence[Point] | None, units_per_cm: float, tolerance_cm: float
) -> str | None:
    allowed = (m.tolerance_mm / 10 if m.tolerance_mm is not None else tolerance_cm) + 0.02
    if path is not None:
        here, there = _arc(path, start, _NEAR * units_per_cm * 2), _arc(path, at, _NEAR * units_per_cm * 2)
        if here is None or there is None:
            return "wrong_distance"
        return None if abs(abs(there - here) / units_per_cm - m.mm / 10) <= allowed else "wrong_distance"
    if abs(math.dist(start, at) / units_per_cm - m.mm / 10) > allowed:
        return "wrong_distance"
    if m.direction:
        heading = math.degrees(math.atan2(at[1] - start[1], at[0] - start[0]))
        if abs((heading - _HEADING[m.direction] + 180) % 360 - 180) > 20:
            return "wrong_direction"
    return None


def mark_parts(
    wanted: Sequence[Mark],
    given: Sequence[GivenPoint],
    figure: Figure,
    join: Sequence[tuple[str, str]],
    units_per_cm: float,
    tolerance_cm: float,
    log: marks.Log,
) -> list[Part] | None:
    paths = {p.id: list(p.points) for p in figure.paths}
    stamps: dict[str, Point] = {}
    ticks: list[Point] = []
    for event in log.of("place"):
        thing, at = event.get("object"), marks.point(event.get("at"))
        if not isinstance(thing, str) or at is None:
            return None
        stamps[thing] = at  # moved again: the last place counts
    for event in log.of("tick")[:100]:
        at = marks.point(event.get("at"))
        if at is None:
            return None
        ticks.append(at)
    known: dict[str, Point] = {p.id: p.at for p in given}
    parts: list[Part] = []
    for m in wanted:
        start = known.get(m.start)
        path = paths[m.along] if m.along else None
        if m.label:
            found = [stamps[m.id]] if m.id in stamps else []
        else:  # a tick carries no name: any on its path will do
            found = [t for t in ticks if _arc(path or [], t, _NEAR * units_per_cm) is not None]
        if start is None or not found:
            parts.append((m.id, "empty"))
            continue
        judged = [(_mark_reason(m, start, at, path, units_per_cm, tolerance_cm), at) for at in found]
        reason, at = next((j for j in judged if j[0] is None), judged[0])
        known[m.id] = at  # later marks are measured from where the pupil put this one
        parts.append((m.id, reason))
    if join:
        near = _NEAR * units_per_cm
        lines = [list(s.points) for s in log.strokes]
        for event in log.of("segment"):
            a, b = marks.point(event.get("a")), marks.point(event.get("b"))
            if a is None or b is None:
                return None
            lines.append([a, b])
        drawn = [pen_canvas.Stroke(n, 0.0, "pen", "black", tuple(p), 0.0, _length(p)) for n, p in enumerate(lines[:60])]
        for first, second in join:
            a, b = known.get(first), known.get(second)
            if a is None or b is None or math.dist(a, b) < 1:
                parts.append((f"join.{first}.{second}", "empty"))
                continue
            share = covered(a, b, drawn, near) / math.dist(a, b)
            parts.append((f"join.{first}.{second}", None if share >= 0.85 else ("empty" if share < 0.1 else "open")))
    return parts


def mark_example(
    wanted: Sequence[Mark],
    given: Sequence[GivenPoint],
    figure: Figure,
    join: Sequence[tuple[str, str]],
    units_per_cm: float,
) -> list[dict[str, Any]]:
    paths = {p.id: list(p.points) for p in figure.paths}
    known: dict[str, Point] = {p.id: p.at for p in given}
    events: list[dict[str, Any]] = []
    for m in wanted:
        start = known[m.start]
        reach = m.mm / 10 * units_per_cm
        if m.along:
            path = paths[m.along]
            here = _arc(path, start, _NEAR * units_per_cm * 2)
            if here is None:
                raise ValueError(f"mark {m.id} starts off its path")
            want = here + reach if here + reach <= _length(path) + 0.5 else here - reach
            at, done = None, 0.0
            for a, b in itertools.pairwise(path):
                side = math.dist(a, b)
                if side and done - 0.5 <= want <= done + side + 0.5:
                    t = (want - done) / side
                    at = (a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]))
                    break
                done += side
            if at is None:
                raise ValueError(f"mark {m.id} runs off its path")
        else:
            turn = math.radians(_HEADING[m.direction or "right"])
            at = (start[0] + reach * math.cos(turn), start[1] + reach * math.sin(turn))
        at = (round(at[0], 2), round(at[1], 2))
        if not _on_sheet((at,)):
            raise ValueError(f"mark {m.id} leaves the sheet")
        known[m.id] = at
        events.append(
            {"type": "place", "object": m.id, "at": list(at)} if m.label else {"type": "tick", "at": list(at)}
        )
    events += [marks.stroke_event([known[a], known[b]]) for a, b in join]
    return events
