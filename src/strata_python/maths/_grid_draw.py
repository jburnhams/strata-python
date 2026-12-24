"""`grid_work` `draw`: figures with stated measures, copies and enlargements, views, and cutting a shape into pieces.

A figure is drawn as segments between lattice points or, on squares, as filled cells. Every stated property is computed
from what was drawn, so any figure that has them passes, wherever it is."""

from __future__ import annotations

import itertools
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, model_validator

from strata_python.maths._grid_lattice import (
    Cell,
    Lattice,
    Pt,
    RawSeg,
    Seg,
    area2,
    atoms,
    boundary,
    cells_inside,
    connected,
    exact,
    inside_loop,
    length2,
    loop,
    merged,
    orientations,
    read_cells,
    read_point,
    read_segments,
    signature,
    value_of,
)
from strata_python.maths._parts import Part
from strata_python.maths._picture_family import as_list, as_map

__all__ = ["DrawItem", "DrawSpec", "draw_parts", "draw_problem", "draw_stimulus", "draw_witness"]


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class Given(_Frozen):
    """What is printed and belongs to the figure."""

    segments: tuple[RawSeg, ...] = Field(default=(), max_length=40)
    cells: tuple[Cell, ...] = Field(default=(), max_length=200)


class OpenLine(_Frozen):
    """One straight line marked into lengths, such as a perimeter unrolled."""

    segments: int | None = Field(default=None, ge=1, le=20)
    total: float | None = Field(default=None, gt=0, le=100)
    equal: int | None = Field(default=None, ge=2, le=20)  # at least so many of one length
    lengths: tuple[float, ...] = Field(default=(), max_length=20)  # in order, from either end


class Tile(_Frozen):
    cells: tuple[Cell, ...] = Field(min_length=1, max_length=40)
    count: int = Field(ge=1, le=20)


class Measure(_Frozen):
    """Every stated property must hold."""

    sides: int | None = Field(default=None, ge=3, le=20)
    cls: Literal["any", "rectangle", "square"] = Field(default="any", alias="class")
    size: tuple[int, int] | None = None  # across and down, either way round
    w: int | None = Field(default=None, ge=1, le=40)
    h: int | None = Field(default=None, ge=1, le=30)
    lengths: tuple[float, ...] = Field(default=(), max_length=20)  # the sides' lengths, in any order
    area: float | None = Field(default=None, gt=0, le=1200)  # squares, or unit triangles
    perimeter: float | None = Field(default=None, gt=0, le=300)
    perimeter_is: Literal["min", "max"] | None = None  # over every shape of `area` squares
    right_angles: int | None = Field(default=None, ge=0, le=20)
    open: OpenLine | None = None
    tile: Tile | None = None
    on_context: bool = False  # the sides lie on printed lines

    @model_validator(mode="after")
    def _extreme_of_what(self) -> Measure:
        # Without a stated area every shape is the extreme for its own.
        if self.perimeter_is and self.area is None:
            raise ValueError("`perimeter_is` needs an `area`")
        return self


class WriteBox(_Frozen):
    """A number written beside the figure: one of its own measures, or an authored answer."""

    id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,20}$")
    label: str = Field(default="", max_length=60)
    of: Literal["area", "perimeter"] | None = None
    answer: str | None = Field(default=None, max_length=16)


class DrawItem(_Frozen):
    id: str = Field(pattern=r"^[a-z0-9-]{1,20}$")
    label: str | None = Field(default=None, max_length=40)
    given: Given = Given()
    context: tuple[RawSeg, ...] = Field(default=(), max_length=80)  # printed, not part of the figure
    original: tuple[RawSeg, ...] = Field(default=(), max_length=80)  # the printed shape to copy
    scale: tuple[str, str] = ("1", "1")  # across and down, applied to `original`
    target: tuple[RawSeg, ...] = Field(default=(), max_length=80)  # an answer never shown (a view)
    exact: bool = False  # the position counts too (matching points on a distorted grid)
    basis: tuple[tuple[float, float], tuple[float, float]] | None = None  # how a distorted grid is drawn
    measure: Measure | None = None
    cuts: bool = False  # the printed outline (`given.segments`) is cut into rectangles and triangles, each area written
    writes: tuple[WriteBox, ...] = Field(default=(), max_length=6)


class DrawSpec(_Frozen):
    lattice: Lattice
    items: tuple[DrawItem, ...] = Field(min_length=1, max_length=12)
    distinct: int | None = Field(default=None, ge=2, le=12)  # figures that must differ
    distinct_by: Literal["shape", "place"] = "shape"
    exclude: tuple[tuple[RawSeg, ...], ...] = Field(default=(), max_length=12)  # printed shapes not to repeat
    use: Literal["segments", "cells", "either"] = "segments"


def _segs(raw: Sequence[RawSeg]) -> list[Seg]:
    return [(exact(a), exact(b)) for a, b in raw]


def _lines(item: DrawItem) -> list[Seg]:
    """The drawing a copy or a view must match."""
    if item.target:
        return _segs(item.target)
    sx, sy = (Fraction(s) for s in item.scale)
    return [((a[0] * sx, a[1] * sy), (b[0] * sx, b[1] * sy)) for a, b in _segs(item.original)]


def _shifted(found: frozenset[Seg]) -> frozenset[Seg]:
    x = min(p[0] for s in found for p in s)
    y = min(p[1] for s in found for p in s)
    return frozenset(((a[0] - x, a[1] - y), (b[0] - x, b[1] - y)) for a, b in found)


@dataclass
class _Figure:
    reason: str | None = None
    area: Fraction = Fraction(0)
    perimeter: float = 0.0
    sign: object = None  # what makes it the same figure again


def _close(a: float, b: float) -> bool:
    return abs(a - b) < 1e-6


def _tiles(cells: set[Cell], tile: Tile) -> bool:
    if len(cells) != len(tile.cells) * tile.count:
        return False
    shapes = orientations(tile.cells)
    steps = 0

    def fill(left: frozenset[Cell]) -> bool:
        nonlocal steps
        steps += 1
        if not left:
            return True
        if steps > 20_000:
            return False
        first = min(left, key=lambda p: (p[1], p[0]))
        for shape in shapes:
            c, r = min(shape, key=lambda p: (p[1], p[0]))
            here = {(x + first[0] - c, y + first[1] - r) for x, y in shape}
            if here <= left and fill(left - here):
                return True
        return False

    return fill(frozenset(cells))


def _extremes(n: int) -> tuple[int, int]:
    """The smallest and largest perimeter a shape of `n` squares can have."""
    return 2 * math.ceil(2 * math.sqrt(n) - 1e-9), 2 * n + 2


def _open_line(rule: OpenLine, drawn: Sequence[Seg], grid: Lattice) -> str | None:
    pieces = sorted(tuple(sorted(s)) for s in drawn)
    if len(merged([(a, b) for a, b in pieces])) != 1:
        return "not_straight"
    if any(a[1] < b[0] or a[1] > b[0] for a, b in itertools.pairwise(pieces)):
        return "overlap"
    lengths = [math.sqrt(length2(a, b, grid)) for a, b in pieces]
    if rule.segments is not None and len(lengths) != rule.segments:
        return "wrong_parts"
    if rule.total is not None and not _close(sum(lengths), rule.total):
        return "wrong_length"
    if rule.equal is not None and max(Counter(round(n, 6) for n in lengths).values()) < rule.equal:
        return "unequal"
    if rule.lengths and not any(
        len(want) == len(lengths) and all(map(_close, lengths, want)) for want in (rule.lengths, rule.lengths[::-1])
    ):
        return "wrong_length"
    return None


def _measured(spec: DrawSpec, item: DrawItem, drawn: Sequence[Seg], cells: set[Cell]) -> _Figure:
    grid = spec.lattice
    rule = item.measure or Measure.model_validate({})
    if rule.open is not None:
        return _Figure(_open_line(rule.open, drawn, grid) if drawn else "empty")
    given_cells = set(item.given.cells)
    filled = bool(cells - given_cells) or (bool(given_cells) and not drawn)
    if not drawn and not cells - given_cells:
        return _Figure("empty")
    if filled:
        cells = cells | given_cells
        if not connected(cells):
            return _Figure("not_one_shape")
        edges = boundary(cells)
        path = loop(edges)
        area = Fraction(len(cells))
        perimeter = float(len(edges))
        sign: object = tuple(min(sorted(o) for o in orientations(cells)))
        where: object = frozenset(cells)
    else:
        given = _segs(item.given.segments)
        path = loop([*given, *drawn])
        if isinstance(path, str):
            return _Figure("moved_given" if given and not isinstance(loop(drawn), str) else path)
        area = abs(area2(path)) / (1 if grid.kind == "triangles" else 2)
        perimeter = sum(math.sqrt(length2(a, b, grid)) for a, b in zip(path, [*path[1:], path[0]], strict=True))
        sign = signature(path, grid)
        where = frozenset(path)
        cells = cells_inside(path) if grid.kind != "triangles" and (given_cells or rule.tile) else set()
        if not given_cells <= cells and given_cells:
            return _Figure("moved_given")
    found = _Figure(None, area, perimeter, sign if spec.distinct_by == "shape" else where)
    found.reason = _fails(rule, item, grid, path, cells, found)
    if found.reason is None:
        for shape in spec.exclude:
            other = loop(_segs(shape))
            if (
                not isinstance(path, str)
                and not isinstance(other, str)
                and signature(path, grid) == signature(other, grid)
            ):
                found.reason = "printed_shape"
    return found


def _fails(
    rule: Measure, item: DrawItem, grid: Lattice, path: list[Pt] | str, cells: set[Cell], got: _Figure
) -> str | None:
    # `right_angles: 0` is a stated property too, so test against None.
    shaped = (
        any(v is not None for v in (rule.sides, rule.size, rule.w, rule.h, rule.right_angles))
        or rule.cls != "any"
        or bool(rule.lengths)
    )
    if isinstance(path, str):
        if shaped or rule.on_context:
            return path  # squares around a hole have no one outline
        path = []
    if path:
        sides = [(b[0] - a[0], b[1] - a[1]) for a, b in zip(path, [*path[1:], path[0]], strict=True)]
        skew = Fraction(1, 2) if grid.kind == "triangles" else 0
        square_corners = sum(
            u[0] * v[0] + u[1] * v[1] + skew * (u[0] * v[1] + u[1] * v[0]) == 0
            for u, v in zip(sides, [*sides[1:], sides[0]], strict=True)
        )
        lengths = [math.sqrt(length2(a, b, grid)) for a, b in zip(path, [*path[1:], path[0]], strict=True)]
        across = max(p[0] for p in path) - min(p[0] for p in path)
        down = max(p[1] for p in path) - min(p[1] for p in path)
        if rule.sides is not None and len(path) != rule.sides:
            return "wrong_sides"
        if rule.cls != "any" and not (len(path) == 4 and square_corners == 4):
            return "not_rectangle"
        if rule.cls == "square" and max(lengths) - min(lengths) > 1e-6:
            return "not_rectangle"
        if rule.size and sorted((across, down)) != sorted(rule.size):
            return "wrong_size"
        if (rule.w and across != rule.w) or (rule.h and down != rule.h):
            return "wrong_size"
        if rule.lengths and not (
            len(lengths) == len(rule.lengths) and all(map(_close, sorted(lengths), sorted(rule.lengths)))
        ):
            return "wrong_size"
        if rule.right_angles is not None and square_corners != rule.right_angles:
            return "wrong_angles"
        if rule.on_context:
            printed = atoms([*_segs(item.context), *_segs(item.given.segments)])
            whole = merged([(a, b) for a, b in (sorted(e) for e in printed)])
            for a, b in zip(path, [*path[1:], path[0]], strict=True):
                if merged([*whole, (a, b)]) != whole:
                    return "off_lines"
    if rule.area is not None and not _close(float(got.area), rule.area):
        return "wrong_area"
    if rule.perimeter is not None and not _close(got.perimeter, rule.perimeter):
        return "wrong_perimeter"
    if rule.perimeter_is is not None:
        want = _extremes(int(got.area))[rule.perimeter_is == "max"]
        if not _close(got.perimeter, want):
            return "wrong_perimeter"
    if rule.tile is not None and not _tiles(cells, rule.tile):
        return "not_tiled"
    return None


@dataclass
class _Answer:
    segments: list[Seg] = field(default_factory=list[Seg])
    cells: set[Cell] = field(default_factory=set[Cell])
    writes: dict[str, object] = field(default_factory=dict[str, object])
    areas: list[tuple[Pt, Fraction | None]] = field(default_factory=list[tuple[Pt, Fraction | None]])


def _read(spec: DrawSpec, response: Mapping[str, object]) -> dict[str, _Answer] | None:
    raw = as_list(response.get("figures"), 24)
    if raw is None:
        return None
    ids = {i.id for i in spec.items}
    out: dict[str, _Answer] = {}
    for entry in raw:
        figure = as_map(entry, 6)
        if figure is None:
            return None
        ident = figure.get("item")
        if not isinstance(ident, str) or ident not in ids or ident in out:
            return None
        segments = read_segments(figure.get("segments", []), spec.lattice)
        cells = read_cells(figure.get("cells", []), spec.lattice)
        writes = as_map(figure.get("writes", {}), 8)
        notes = as_list(figure.get("areas", []), 40)
        if segments is None or cells is None or writes is None or notes is None:
            return None
        if (cells and spec.use == "segments") or (segments and spec.use == "cells"):
            return None
        answer = _Answer(segments, cells, writes)
        for note in notes:
            pair = as_map(note, 2)
            at = None if pair is None else _anywhere(pair.get("at"), spec.lattice)
            if pair is None or at is None:
                return None
            answer.areas.append((at, value_of(pair.get("value"))))
        out[ident] = answer
    return out


def _anywhere(value: object, grid: Lattice) -> Pt | None:
    """Where a number is written: any point of the sheet, not only a dot."""
    found = read_point(value, grid)
    if found is not None:
        return found
    pair = as_list(value, 2)
    if pair is None or len(pair) != 2 or any(type(v) not in (int, float) for v in pair):
        return None
    x, y = (v if isinstance(v, (int, float)) else -1 for v in pair)
    return exact((x, y)) if 0 <= x <= grid.cols and 0 <= y <= grid.rows else None


def _faces(segments: Sequence[Seg]) -> list[list[Pt]] | None:
    """The pieces the lines cut the sheet into, or None where a line stops short or floats free."""
    near: dict[Pt, list[Pt]] = {}
    for edge in atoms(segments):
        a, b = sorted(edge)
        near.setdefault(a, []).append(b)
        near.setdefault(b, []).append(a)
    if not near or any(len(v) < 2 for v in near.values()):
        return None
    seen = {min(near)}
    stack = [min(near)]
    while stack:
        for n in near[stack.pop()]:
            if n not in seen:
                seen.add(n)
                stack.append(n)
    if len(seen) != len(near):
        return None

    def angle(a: Pt, b: Pt) -> float:
        return math.atan2(float(b[1] - a[1]), float(b[0] - a[0]))

    for here, ends in near.items():
        ends.sort(key=lambda n: angle(here, n))
    used: set[tuple[Pt, Pt]] = set()
    faces: list[list[Pt]] = []
    for start in near:
        for first in near[start]:
            if (start, first) in used:
                continue
            a, b, face = start, first, list[Pt]()
            while (a, b) not in used:
                used.add((a, b))
                face.append(a)
                a, b = b, near[b][near[b].index(a) - 1]
            if area2(face) > 0:
                faces.append(face)
    return faces


def _on(p: Pt, s: Seg) -> bool:
    a, b = sorted(s)
    return area2([a, b, p]) == 0 and a <= p <= b


def _cut(item: DrawItem, answer: _Answer, grid: Lattice) -> str | None:
    outline = loop(_segs(item.given.segments))
    if isinstance(outline, str) or not answer.segments:
        return "empty"
    sides = _segs(item.given.segments)
    # Every stretch between two meetings is tested, so a line cannot leave a notch unseen.
    for edge in atoms([*sides, *answer.segments]):
        a, b = sorted(edge)
        middle = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
        if not any(_on(middle, s) for s in sides) and not inside_loop((float(middle[0]), float(middle[1])), outline):
            return "outside"
    faces = _faces([*_segs(item.given.segments), *answer.segments])
    if faces is None:
        return "incomplete"
    if len(faces) < 2:
        return "empty"
    notes = list(answer.areas)
    for face in faces:
        corners = [b for i, b in enumerate(face) if area2([face[i - 1], b, face[(i + 1) % len(face)]])]
        sides = [(b[0] - a[0], b[1] - a[1]) for a, b in zip(corners, [*corners[1:], corners[0]], strict=True)]
        right = all(u[0] * v[0] + u[1] * v[1] == 0 for u, v in zip(sides, [*sides[1:], sides[0]], strict=True))
        if not (len(corners) == 3 or (len(corners) == 4 and right)) or grid.kind == "triangles":
            return "wrong_shape"
        mine = [n for n in notes if inside_loop((float(n[0][0]), float(n[0][1])), corners)]
        if len(mine) != 1:
            return "missing_area"
        if mine[0][1] != abs(area2(corners)) / 2:
            return "wrong_area"
        notes.remove(mine[0])
    return "extra_area" if notes else None


def draw_parts(spec: DrawSpec, response: Mapping[str, object]) -> list[Part] | None:
    """Each figure and box with why it is wrong; None for a response that cannot be read."""
    answers = _read(spec, response)
    if answers is None:
        return None
    parts: list[Part] = []
    signs: list[tuple[int, object]] = []
    for item in spec.items:
        answer = answers.get(item.id, _Answer())
        figure = _Figure()
        if item.cuts:
            figure.reason = _cut(item, answer, spec.lattice)
        elif item.original or item.target:
            want = merged(_lines(item))
            got = merged(answer.segments) if answer.segments else frozenset[Seg]()
            if not got:
                figure.reason = "empty"
            elif (got if item.exact else _shifted(got)) != (want if item.exact else _shifted(want)):
                figure.reason = "wrong_shape"
        else:
            figure = _measured(spec, item, answer.segments, answer.cells)
            if figure.reason is None:
                signs.append((len(parts), figure.sign))
        parts.append((item.id, figure.reason))
        for box in item.writes:
            typed = value_of(answer.writes.get(box.id))
            if typed is None:
                reason = "missing_number"
            elif box.of == "area":
                reason = None if figure.reason != "empty" and typed == figure.area else "wrong_number"
            elif box.of == "perimeter":
                ok = figure.reason != "empty" and _close(float(typed), figure.perimeter)
                reason = None if ok else "wrong_number"
            else:
                reason = None if typed == value_of(box.answer) else "wrong_number"
            parts.append((f"{item.id}.{box.id}", reason))
    if spec.distinct:
        kept: list[object] = []
        for at, sign in signs:
            if sign in kept:
                parts[at] = (parts[at][0], "repeated")
            kept.append(sign)
        if len({repr(s) for _, s in signs}) < spec.distinct and all(r is None for _, r in parts):
            parts.append(("distinct", "repeated"))
    return parts


def draw_witness(spec: DrawSpec) -> dict[str, Any] | None:
    """A right answer where it follows from the question (copies and views); otherwise the author gives one."""
    if not all(i.original or i.target for i in spec.items):
        return None
    figures: list[dict[str, Any]] = []
    for item in spec.items:
        lines = _lines(item)
        x = y = Fraction(0)
        if not item.exact:
            x = min(p[0] for s in lines for p in s)
            y = min(p[1] for s in lines for p in s)
        figures.append(
            {
                "item": item.id,
                "segments": [[[float(p[0] - x), float(p[1] - y)] for p in s] for s in lines],
                "writes": {b.id: b.answer for b in item.writes},
            }
        )
    for figure in figures:
        figure["segments"] = [[[int(v) if v == int(v) else v for v in p] for p in s] for s in figure["segments"]]
    return {"figures": figures}


def draw_problem(spec: DrawSpec) -> str | None:
    """Why the question cannot be asked."""
    if len({i.id for i in spec.items}) != len(spec.items):
        return "items need their own ids"
    for item in spec.items:
        printed = [*item.given.segments, *item.context, *item.original]
        if not all(spec.lattice.holds(exact(p)) for s in printed for p in s):
            return "printed lines are on the lattice"
        try:
            if any(Fraction(s) <= 0 for s in item.scale):
                return "a scale is positive"
        except (ValueError, ZeroDivisionError):
            return "a scale is a number"
        if (item.original or item.target) and not all(spec.lattice.holds(p) for s in _lines(item) for p in s):
            return "the copy does not fit the lattice"
        if item.cuts and isinstance(loop(_segs(item.given.segments)), str):
            return "a cut needs a closed outline"
        if len({b.id for b in item.writes}) != len(item.writes) or any(
            (b.of is None) == (b.answer is None) or (b.answer is not None and value_of(b.answer) is None)
            for b in item.writes
        ):
            return "a box has its own id and either `of` or a numeric answer"
    return None


def draw_stimulus(spec: DrawSpec) -> dict[str, Any]:
    """The lattice and what is printed on it; never a target, a measure or a count."""
    items: list[dict[str, Any]] = []
    for item in spec.items:
        row: dict[str, Any] = {"id": item.id}
        if item.label:
            row["label"] = item.label
        if item.given.segments or item.given.cells:
            row["given"] = item.given.model_dump(mode="json")
        for name in ("context", "original"):
            if lines := cast("tuple[RawSeg, ...]", getattr(item, name)):
                row[name] = [[list(a), list(b)] for a, b in lines]
        if item.basis:
            row["basis"] = [list(v) for v in item.basis]
        if item.cuts:
            row["cuts"] = True
        if item.writes:
            row["writes"] = [{"id": b.id, "label": b.label} for b in item.writes]
        items.append(row)
    return {"lattice": spec.lattice.model_dump(mode="json", exclude_none=True), "items": items, "use": spec.use}
