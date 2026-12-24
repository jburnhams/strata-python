"""`grid_work` tasks that mark points, lines, parts and shading: `split`, `plot`, `lines`, `shade`, `terms`."""

from __future__ import annotations

import itertools
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from fractions import Fraction
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, model_validator

from strata_python.maths._grid_lattice import (
    Cell,
    Lattice,
    Pt,
    Raw,
    RawSeg,
    Seg,
    area2,
    connected,
    exact,
    inside_loop,
    merged,
    normal_cells,
    orientations,
    read_cells,
    read_point,
    read_segments,
    value_of,
)
from strata_python.maths._parts import Part
from strata_python.maths._picture_family import as_list, as_map

__all__ = [
    "LinesSpec",
    "PlotSpec",
    "ShadeSpec",
    "SplitSpec",
    "TermsSpec",
    "lines_parts",
    "plot_parts",
    "shade_parts",
    "split_parts",
    "terms_parts",
]


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


def _whole(p: Pt) -> list[int | float]:
    return [int(v) if v.denominator == 1 else float(v) for v in p]


# -------------------------------------------------------------------------------------------------------------- split


class SplitSpec(_Frozen):
    """Cut a printed number grid into connected parts."""

    grid: tuple[tuple[int | None, ...], ...] = Field(min_length=1, max_length=12)  # None where there is no square
    parts: int = Field(ge=2, le=12)
    total: int | None = Field(default=None, ge=0, le=1_000_000)
    congruent: bool = False
    colours: tuple[str, ...] = Field(default=(), max_length=12)

    def cells(self) -> set[Cell]:
        return {(c, r) for r, row in enumerate(self.grid) for c, v in enumerate(row) if v is not None}

    @model_validator(mode="after")
    def _check(self) -> SplitSpec:
        if not self.cells() or any(len(row) > 12 for row in self.grid):
            raise ValueError("a split needs a grid of at most 12 by 12")
        return self


def split_parts(spec: SplitSpec, response: Mapping[str, object]) -> list[Part] | None:
    raw = as_list(response.get("parts"), 24)
    if raw is None:
        return None
    lattice = Lattice(cols=12, rows=12)
    found = [read_cells(part, lattice) for part in raw]
    every = spec.cells()
    if any(p is None or not p <= every for p in found):
        return None
    parts = [p for p in cast("list[set[Cell]]", found) if p]
    if not parts:
        return [("split", "empty")]
    if len(parts) != spec.parts:
        return [("split", "wrong_parts")]
    if sum(map(len, parts)) != len(set[Cell]().union(*parts)):
        return [("split", "overlap")]
    if set[Cell]().union(*parts) != every:
        return [("split", "left_over")]
    # The shape most parts share, so the odd one out is the one named.
    shapes = max(
        (orientations(part) for part in parts),
        key=lambda found: sum(normal_cells(part) in found for part in parts),
    )
    out: list[Part] = []
    for n, part in enumerate(parts):
        reason = None
        if not connected(part):
            reason = "not_one_shape"
        elif spec.total is not None and sum(cast("int", spec.grid[r][c]) for c, r in part) != spec.total:
            reason = "wrong_total"
        elif spec.congruent and normal_cells(part) not in shapes:
            reason = "wrong_shape"
        out.append((f"part{n + 1}", reason))
    return out


# --------------------------------------------------------------------------------------------------------------- plot


class Locus(_Frozen):
    start: Raw = Field(alias="from")
    end: Raw | None = None  # with `start`, a segment
    line: bool = False  # the whole line through both
    distance: float = Field(gt=0, le=40)


class Fill(_Frozen):
    colour: str = Field(min_length=1, max_length=20)
    polygon: tuple[Raw, ...] = Field(min_length=3, max_length=40)


class PlotSpec(_Frozen):
    lattice: Lattice
    points: tuple[Raw, ...] = Field(default=(), max_length=80)  # to plot
    optional: tuple[Raw, ...] = Field(default=(), max_length=40)  # may be left out (off the grid)
    join: tuple[RawSeg, ...] = Field(default=(), max_length=80)
    shown_points: tuple[Raw, ...] = Field(default=(), max_length=80)
    shown_segments: tuple[RawSeg, ...] = Field(default=(), max_length=80)
    mirror: RawSeg | None = None  # images of `points`, `join` and everything shown are wanted too
    locus: Locus | None = None
    fills: tuple[Fill, ...] = Field(default=(), max_length=12)


def _reflect(p: Pt, mirror: Seg) -> Pt:
    (ax, ay), (bx, by) = mirror
    dx, dy = bx - ax, by - ay
    t = ((p[0] - ax) * dx + (p[1] - ay) * dy) / (dx * dx + dy * dy)
    return (2 * (ax + t * dx) - p[0], 2 * (ay + t * dy) - p[1])


def _locus(rule: Locus, grid: Lattice) -> set[Pt]:
    a = exact(rule.start)
    b = None if rule.end is None else exact(rule.end)
    want = Fraction(rule.distance).limit_denominator(1000) ** 2
    out: set[Pt] = set()
    step = 2 if grid.half else 1  # every dot the pupil can mark
    for x in range(grid.cols * step + 1):
        for y in range(grid.rows * step + 1):
            p = (Fraction(x, step), Fraction(y, step))
            at = a
            if b is not None and b != a:
                dx, dy = b[0] - a[0], b[1] - a[1]
                t = ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / (dx * dx + dy * dy)
                if not rule.line:
                    t = min(Fraction(1), max(Fraction(0), t))
                at = (a[0] + t * dx, a[1] + t * dy)
            if (p[0] - at[0]) ** 2 + (p[1] - at[1]) ** 2 == want:
                out.add(p)
    return out


def plot_wanted(spec: PlotSpec) -> tuple[set[Pt], list[Seg]]:
    """The dots and lines the pupil has to add."""
    points = {exact(p) for p in spec.points}
    lines: list[Seg] = [(exact(a), exact(b)) for a, b in spec.join]
    if spec.locus:
        points |= _locus(spec.locus, spec.lattice)
    if spec.mirror:
        mirror = (exact(spec.mirror[0]), exact(spec.mirror[1]))
        shown_points = {exact(p) for p in spec.shown_points}
        shown = [(exact(a), exact(b)) for a, b in spec.shown_segments]
        points |= {_reflect(p, mirror) for p in points | shown_points} - shown_points
        lines += [(_reflect(a, mirror), _reflect(b, mirror)) for a, b in [*lines, *shown]]
    return points, lines


def plot_parts(spec: PlotSpec, response: Mapping[str, object]) -> list[Part] | None:
    raw = as_list(response.get("points", []), 160)
    drawn = read_segments(response.get("segments", []), spec.lattice)
    fills = as_list(response.get("fills", []), 24)
    if raw is None or drawn is None or fills is None:
        return None
    got = {read_point(p, spec.lattice) for p in raw}
    if None in got:
        return None
    found = cast("set[Pt]", got)
    want, lines = plot_wanted(spec)
    # A dot already printed may be tapped again.
    spare = {exact(p) for p in (*spec.shown_points, *spec.optional)}
    parts: list[Part] = []
    if want:
        reason = None
        if not found:
            reason = "empty"
        elif found - want - spare:
            reason = "extra_points"
        elif want - found - spare:
            reason = "missing_points"
        parts.append(("points", reason))
    if lines:
        shown = [(exact(a), exact(b)) for a, b in spec.shown_segments]
        # A line may run over one already printed; what counts is the finished picture.
        reason = None
        if not drawn:
            reason = "empty"
        elif merged([*shown, *drawn]) != merged([*shown, *lines]):
            reason = "wrong_lines"
        parts.append(("lines", reason))
    colours: list[tuple[tuple[float, float], str]] = []
    for item in fills:
        entry = as_map(item, 2)
        at = None if entry is None else as_list(entry.get("at"), 2)
        if entry is None or at is None or len(at) != 2 or not all(type(v) in (int, float) for v in at):
            return None
        colour = entry.get("colour")
        if not isinstance(colour, str):
            return None
        x, y = cast("list[float]", at)
        if not (abs(x) <= 100 and abs(y) <= 100):
            return None
        colours.append(((x, y), colour))
    for n, fill in enumerate(spec.fills):
        polygon = [exact(p) for p in fill.polygon]
        mine = {colour for at, colour in colours if inside_loop(at, polygon)}
        parts.append((f"fill{n + 1}", None if mine == {fill.colour} else "wrong_colour" if mine else "empty"))
    return parts


def plot_example(spec: PlotSpec) -> dict[str, Any]:
    want, lines = plot_wanted(spec)
    out: dict[str, Any] = {"points": [_whole(p) for p in sorted(want)]}
    if lines:
        out["segments"] = [[_whole(a), _whole(b)] for a, b in lines]
    if spec.fills:
        fills: list[dict[str, Any]] = []
        for fill in spec.fills:
            polygon = [exact(p) for p in fill.polygon]
            fills.append({"at": _within(polygon), "colour": fill.colour})
        out["fills"] = fills
    return out


def _within(polygon: Sequence[Pt]) -> list[float]:
    """A point inside a simple polygon: the middle of the first span a scan line crosses."""
    ys = sorted({float(p[1]) for p in polygon})
    y = (ys[0] + ys[1]) / 2 + 1e-4 if len(ys) > 1 else ys[0]
    crossings: list[float] = []
    for a, b in zip(polygon, [*polygon[1:], polygon[0]], strict=True):
        if (a[1] > y) != (b[1] > y):
            crossings.append(float(a[0]) + (y - float(a[1])) * float((b[0] - a[0]) / (b[1] - a[1])))
    crossings.sort()
    return [(crossings[0] + crossings[1]) / 2, y] if len(crossings) > 1 else [float(polygon[0][0]), y]


# -------------------------------------------------------------------------------------------------------------- lines


class Line(_Frozen):
    id: str = Field(pattern=r"^[A-Za-z0-9]{1,8}$")
    a: Raw
    b: Raw


class Relation(_Frozen):
    a: str
    b: str
    kind: Literal["parallel", "perpendicular"]
    distance: float | None = Field(default=None, gt=0, le=40)  # between parallel lines, in grid units


class Quad(_Frozen):
    id: str = Field(pattern=r"^[a-z0-9-]{1,20}$")
    parallel: int = Field(ge=0, le=2)  # pairs of opposite sides, exactly
    perpendicular: bool = False  # and at least one right angle


class LinesSpec(_Frozen):
    mode: Literal["draw", "join", "mark"]
    lattice: Lattice
    shown: tuple[Line, ...] = Field(default=(), max_length=30)
    labels: tuple[str, ...] = Field(default=(), max_length=12)  # draw: the lines to be drawn and named
    relations: tuple[Relation, ...] = Field(default=(), max_length=20)
    dots: tuple[Raw, ...] = Field(default=(), max_length=20)
    quads: tuple[Quad, ...] = Field(default=(), max_length=6)

    @model_validator(mode="after")
    def _check(self) -> LinesSpec:
        names = [line.id for line in self.shown]
        if len(set(names)) != len(names) or set(names) & set(self.labels):
            raise ValueError("lines need their own ids")
        if any(exact(line.a) == exact(line.b) for line in self.shown):
            raise ValueError("a line has two ends")
        if self.mode == "draw":
            known = {*names, *self.labels}
            if not self.relations or any(r.a not in known or r.b not in known or r.a == r.b for r in self.relations):
                raise ValueError("draw needs relations between known lines")
        elif self.mode == "join":
            if len(self.dots) < 4 or not self.quads:
                raise ValueError("join needs dots and quadrilaterals")
        elif len(self.shown) < 2:
            raise ValueError("mark needs lines")
        return self


def _direction(line: Seg) -> Pt:
    return (line[1][0] - line[0][0], line[1][1] - line[0][1])


def _related(one: Seg, other: Seg, kind: str, distance: float | None = None) -> bool:
    u, v = _direction(one), _direction(other)
    if kind == "perpendicular":
        return u[0] * v[0] + u[1] * v[1] == 0
    across = area2([one[0], one[1], other[0]])
    if u[0] * v[1] != u[1] * v[0] or not across:  # the same line is not parallel to itself
        return False
    return distance is None or across**2 / (u[0] ** 2 + u[1] ** 2) == Fraction(distance).limit_denominator(1000) ** 2


def mark_pairs(spec: LinesSpec) -> dict[str, list[list[str]]]:
    lines = {line.id: (exact(line.a), exact(line.b)) for line in spec.shown}
    return {
        kind: [[a, b] for a, b in itertools.combinations(lines, 2) if _related(lines[a], lines[b], kind)]
        for kind in ("parallel", "perpendicular")
    }


def _quad(quad: Quad, points: list[Pt]) -> str | None:
    sides = [(points[n], points[(n + 1) % 4]) for n in range(4)]
    turns = [area2([points[n - 1], points[n], points[(n + 1) % 4]]) for n in range(4)]
    crossed = any(
        area2([a, b, c]) * area2([a, b, d]) < 0 and area2([c, d, a]) * area2([c, d, b]) < 0
        for (a, b), (c, d) in ((sides[0], sides[2]), (sides[1], sides[3]))
    )
    if crossed or len(set(points)) != 4 or not all(turns):
        return "not_quadrilateral"
    parallel = sum(
        _direction(a)[0] * _direction(b)[1] == _direction(a)[1] * _direction(b)[0]
        for a, b in ((sides[0], sides[2]), (sides[1], sides[3]))
    )
    if parallel != quad.parallel:
        return "wrong_parallel"
    if quad.perpendicular and not any(_related(sides[n - 1], sides[n], "perpendicular") for n in range(4)):
        return "no_right_angle"
    return None


def lines_parts(spec: LinesSpec, response: Mapping[str, object]) -> list[Part] | None:
    grid = spec.lattice
    if spec.mode == "mark":
        want = mark_pairs(spec)
        ids = {line.id for line in spec.shown}
        parts: list[Part] = []
        for kind, pairs in want.items():
            raw = as_list(response.get(kind, []), 100)
            if raw is None:
                return None
            got: set[frozenset[str]] = set()
            for item in raw:
                pair = as_list(item, 2)
                if pair is None or len(pair) != 2 or not all(isinstance(v, str) and v in ids for v in pair):
                    return None
                got.add(frozenset(cast("list[str]", pair)))
            wanted = {frozenset(p) for p in pairs}
            parts.append((kind, None if got == wanted else "empty" if not got else "wrong_pairs"))
        return parts
    if spec.mode == "join":
        raw_quads = as_map(response.get("quads"), 12)
        if raw_quads is None or not set(raw_quads) <= {q.id for q in spec.quads}:
            return None
        dots = {exact(p) for p in spec.dots}
        parts = []
        for quad in spec.quads:
            raw = as_list(raw_quads.get(quad.id, []), 4)
            if raw is None:
                return None
            points = [read_point(p, grid) for p in raw]
            if None in points:
                return None
            found = cast("list[Pt]", points)
            if len(found) != 4:
                reason = "empty" if not found else "not_quadrilateral"
            else:
                reason = "off_dots" if not set(found) <= dots else _quad(quad, found)
            parts.append((quad.id, reason))
        return parts
    raw = as_list(response.get("segments", []), 40)
    if raw is None:
        return None
    drawn: dict[str, Seg] = {}
    for item in raw:
        entry = as_map(item, 3)
        if entry is None:
            return None
        label = entry.get("label")
        line = read_segments([[entry.get("a"), entry.get("b")]], grid)
        if not isinstance(label, str) or label not in spec.labels or label in drawn or line is None:
            return None
        if line:
            drawn[label] = line[0]
    lines = {line.id: (exact(line.a), exact(line.b)) for line in spec.shown} | drawn
    parts = []
    for n, rule in enumerate(spec.relations):
        reason = None
        if rule.a not in lines or rule.b not in lines:
            reason = "empty"
        elif not _related(lines[rule.a], lines[rule.b], rule.kind, rule.distance):
            apart = rule.distance is not None and _related(lines[rule.a], lines[rule.b], rule.kind)
            reason = "wrong_distance" if apart else f"not_{rule.kind}"
        parts.append((f"relation{n + 1}", reason))
    # Two named lines lying on top of each other are one line.
    if len({merged([s]) for s in drawn.values()}) != len(drawn):
        parts.append(("lines", "repeated"))
    return parts


# -------------------------------------------------------------------------------------------------------------- shade


class ShadeItem(_Frozen):
    id: str = Field(pattern=r"^[a-z0-9-]{1,20}$")
    outline: tuple[Raw, ...] = Field(min_length=3, max_length=180)
    share: str = Field(pattern=r"^\d{1,4}/\d{1,4}$")
    divisions: tuple[RawSeg, ...] = Field(default=(), max_length=40)  # printed part-divisions


class ShadeSpec(_Frozen):
    items: tuple[ShadeItem, ...] = Field(min_length=1, max_length=8)
    snap: float | None = Field(default=None, gt=0, le=100)

    @model_validator(mode="after")
    def _check(self) -> ShadeSpec:
        if len({i.id for i in self.items}) != len(self.items):
            raise ValueError("items need their own ids")
        for item in self.items:
            share = value_of(item.share)
            if share is None or not 0 < share <= 1 or not area2([exact(p) for p in item.outline]):
                raise ValueError("a share is part of a shape with some area")
        return self


_SAMPLES = 160


def _span(poly: Sequence[Raw], y: float) -> list[float]:
    out: list[float] = []
    for (x1, y1), (x2, y2) in zip(poly, [*poly[1:], poly[0]], strict=True):
        if (y1 > y) != (y2 > y):
            out.append(x1 + (x2 - x1) * (y - y1) / (y2 - y1))
    return sorted(out)


def _share(outline: Sequence[Raw], shaded: Sequence[Sequence[Raw]]) -> tuple[float, float]:
    """The part of the outline shaded, and the part of the shading that is outside it, by scanning rows of samples."""
    xs, ys = [p[0] for p in outline], [p[1] for p in outline]
    for poly in shaded:
        xs += [p[0] for p in poly]
        ys += [p[1] for p in poly]
    x0, y0 = min(xs), min(ys)
    dx, dy = (max(xs) - x0) / _SAMPLES or 1, (max(ys) - y0) / _SAMPLES or 1

    def row(poly: Sequence[Raw], y: float) -> set[int]:
        spans = _span(poly, y)
        found: set[int] = set()
        for a, b in zip(spans[::2], spans[1::2], strict=False):
            found.update(range(max(0, math.ceil((a - x0) / dx - 0.5)), math.ceil((b - x0) / dx - 0.5)))
        return found

    whole = inked = outside = 0
    for j in range(_SAMPLES):
        y = y0 + (j + 0.5) * dy
        shape = row(outline, y)
        paint = set[int]().union(*(row(p, y) for p in shaded))
        whole += len(shape)
        inked += len(shape & paint)
        outside += len(paint - shape)
    return inked / max(whole, 1), outside / max(whole, 1)


def shade_parts(spec: ShadeSpec, response: Mapping[str, object]) -> list[Part] | None:
    raw = response.get("shaded", [])
    listed: object = [cast("object", raw)] if isinstance(raw, Mapping) else raw
    entries = as_list(listed, 16)
    if entries is None:
        return None
    found: dict[str, list[list[Raw]]] = {}
    for item in entries:
        entry = as_map(item, 2)
        polygons = None if entry is None else as_list(entry.get("polygons"), 60)
        if entry is None or polygons is None:
            return None
        ident = entry.get("item")
        if not isinstance(ident, str) or ident not in {i.id for i in spec.items}:
            return None
        for polygon in polygons:
            points = as_list(polygon, 300)
            if points is None or len(points) < 3:
                return None
            ring: list[Raw] = []
            for p in points:
                pair = as_list(p, 2)
                if pair is None or len(pair) != 2 or not all(type(v) in (int, float) for v in pair):
                    return None
                x, y = cast("list[float]", pair)
                if not (abs(x) <= 10_000 and abs(y) <= 10_000):
                    return None
                ring.append((x, y))
            found.setdefault(ident, []).append(ring)
    parts: list[Part] = []
    for item in spec.items:
        shaded = found.get(item.id, [])
        reason: str | None = "empty"
        if shaded:
            share, outside = _share(item.outline, shaded)
            want = float(cast("Fraction", value_of(item.share)))
            if outside > 0.03:
                reason = "outside"
            else:
                reason = None if abs(share - want) <= max(want * 0.08, 0.004) else "wrong_share"
        parts.append((item.id, reason))
    return parts


# -------------------------------------------------------------------------------------------------------------- terms


class TermsSpec(_Frozen):
    """A pupil's own diagram of a sum of fractions, or of a difference with the taken parts crossed out."""

    lattice: Lattice
    terms: tuple[str, ...] = Field(min_length=2, max_length=4)
    subtract: bool = False

    @model_validator(mode="after")
    def _check(self) -> TermsSpec:
        values = [value_of(t) for t in self.terms]
        if any(v is None or v <= 0 for v in values):
            raise ValueError("terms are fractions")
        if self.subtract and (len(values) != 2 or cast("Fraction", values[1]) > cast("Fraction", values[0])):
            raise ValueError("a difference takes the smaller from the larger")
        return self


def terms_parts(spec: TermsSpec, response: Mapping[str, object]) -> list[Part] | None:
    grid = spec.lattice
    raw_units = as_list(response.get("units", []), 12)
    fills = as_map(response.get("fills", {}), 8)
    crossed = read_cells(response.get("crossed", []), grid)
    if raw_units is None or fills is None or crossed is None:
        return None
    units = [read_cells(u, grid) for u in raw_units]
    colours = [read_cells(fills.get(str(n), []), grid) for n in range(len(spec.terms))]
    if any(u is None for u in units) or any(c is None for c in colours) or not set(fills) <= set(map(str, range(4))):
        return None
    wholes = [u for u in cast("list[set[Cell]]", units) if u]
    painted = cast("list[set[Cell]]", colours)
    if not wholes:
        return [("units", "empty")]
    every = set[Cell]().union(*wholes)
    size = len(wholes[0])
    reason = None
    if len(every) != sum(map(len, wholes)):
        reason = "overlap"
    elif len(Counter(map(len, wholes))) != 1 or not all(map(connected, wholes)):
        reason = "unequal_units"
    parts: list[Part] = [("units", reason)]
    used: set[Cell] = set()
    for n, term in enumerate(spec.terms[: 1 if spec.subtract else None]):
        want = cast("Fraction", value_of(term)) * size
        mine = painted[n]
        reason = None
        if not mine:
            reason = "empty"
        elif not mine <= every or mine & used:
            reason = "overlap"
        elif len(mine) != want:
            reason = "wrong_count"
        used |= mine
        parts.append((f"term{n + 1}", reason))
    if spec.subtract:
        want = cast("Fraction", value_of(spec.terms[1])) * size
        ok = crossed <= painted[0] and len(crossed) == want
        parts.append(("crossed", None if ok else "not_crossed" if not crossed else "wrong_count"))
    return parts
