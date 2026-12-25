"""`strata.maths.draw_cut@1` (MEP draw-and-cut spec): draw straight-sided figures on dots or squares, cut a shape with
straight lines, and ink chosen edges.

A figure is judged on the dots its ends snap to (whole numbers, exact); a cut on the pieces it really makes. Outlines
to cut are convex (or a circle), which keeps splitting closed form."""

from __future__ import annotations

import itertools
import math
import random
from collections.abc import Mapping, Sequence
from fractions import Fraction
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, model_validator

from strata_python import pen_canvas
from strata_python.exercises import Verdict
from strata_python.maths import _marks as marks
from strata_python.maths._geometry import (
    Point,
    area,
    bbox,
    centroid,
    corners,
    cross,
    inside,
    segment_distance,
)
from strata_python.maths._parts import Part, verdict
from strata_python.maths._picture_family import BAD, PictureFamily, as_list, as_map
from strata_python.templates.pool import PooledParams

__all__ = ["DrawCutGenerator", "DrawCutParams", "check_draw_cut", "draw_cut_parts", "example_draw_cut"]

Ink = Literal["red", "blue", "green", "yellow", "brown", "black", "pink", "violet"]
Dot = tuple[int, int]
Seg = tuple[Dot, Dot]
_MARGIN = 50.0
_MAX_SEGMENTS = 60  # per figure
_MAX_CUTS = 12


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class Grid(_Frozen):
    cols: int = Field(ge=2, le=24)
    rows: int = Field(ge=2, le=16)
    kind: Literal["dots", "squares"] = "dots"

    @property
    def step(self) -> float:
        return min(900 / self.cols, 600 / self.rows)


class Circle(_Frozen):
    center: Point
    r: float = Field(ge=20, le=340)


class Want(_Frozen):
    parts: int | None = Field(default=None, ge=2, le=12)
    equal: bool = False
    sides: tuple[int, int] | None = None
    square: bool = False
    lengths_diff: float | None = Field(default=None, gt=0, le=20)
    boxes: bool = False  # the lengths of the two pieces are written too

    @model_validator(mode="after")
    def _one(self) -> Want:
        kinds = [self.parts is not None, self.sides is not None, self.square, self.lengths_diff is not None]
        if sum(kinds) != 1 or (self.parts is not None and not self.equal):
            raise ValueError("a cut wants one of equal parts, sides, a square or lengths_diff")
        return self


class Item(_Frozen):
    id: str = Field(pattern=r"^[a-z0-9-]{1,20}$")
    given: tuple[Seg, ...] = Field(default=(), max_length=12)  # in dots
    outline: tuple[Point, ...] | Circle | None = Field(default=None, union_mode="left_to_right")
    colour: str | None = Field(default=None, max_length=20)
    want: Want | None = None
    congruent: tuple[int, int] | None = None  # this figure's size, over `shape.congruent`


class ShapeRule(_Frozen):
    sides: int | None = Field(default=None, ge=3, le=12)
    cls: Literal["any", "rectangle", "square"] = Field(default="any", alias="class")
    congruent: tuple[int, int] | None = None
    area: int | None = Field(default=None, ge=1, le=200)
    distinct: int | None = Field(default=None, ge=1, le=8)


class CutRule(_Frozen):
    lines: int = Field(default=1, ge=1, le=6)
    want: Want | None = None
    shade: Literal["none", "square", "triangle"] = "none"


class Edge(_Frozen):
    id: str = Field(pattern=r"^[a-z0-9-]{1,20}$")
    shape: str = Field(pattern=r"^[a-z0-9-]{1,20}$")
    path: tuple[Point, ...] = Field(min_length=2, max_length=60)
    cls: Literal["straight", "curved"] | None = Field(default=None, alias="class")
    length: float | None = Field(default=None, gt=0, le=3000)


class ByClass(_Frozen):
    straight: Ink
    curved: Ink


class EdgeRule(_Frozen):
    by_class: ByClass


class Tolerance(_Frozen):
    snap: float = Field(default=20.0, gt=0, le=60)
    length_pct: float = Field(default=5.0, gt=0, le=15)
    area_pct: float = Field(default=8.0, gt=0, le=15)


class DrawCutParams(_Frozen):
    """One stated question."""

    task: Literal["shape", "cut", "edges"]
    grid: Grid | None = None
    items: tuple[Item, ...] = Field(default=(), max_length=8)
    shape: ShapeRule | None = None
    cut: CutRule | None = None
    edges: tuple[Edge, ...] = Field(default=(), max_length=60)
    rule: EdgeRule | Literal["equal_length"] | None = None
    inks: tuple[Ink, ...] = Field(default=("black",), min_length=1, max_length=8)
    units_per_cm: float = Field(default=50.0, ge=20, le=100)
    tolerance: Tolerance = Tolerance()
    witness: dict[str, Any] | None = None  # an author's right answer, where one cannot be worked out

    @model_validator(mode="after")
    def _check(self) -> DrawCutParams:
        if len({i.id for i in self.items}) != len(self.items) or len({e.id for e in self.edges}) != len(self.edges):
            raise ValueError("items and edges need their own ids")
        if self.task == "edges":
            if not self.edges or self.rule is None:
                raise ValueError("an edges task has edges and a rule")
            if self.rule != "equal_length" and any(e.cls is None for e in self.edges):
                raise ValueError("by_class needs every edge's class")
            if any(_edge_length(e) < 20 for e in self.edges):
                raise ValueError("an edge is at least 20 units long")
        elif not self.items:
            raise ValueError("this task needs items")
        elif self.task == "shape":
            if self.shape is None or self.grid is None:
                raise ValueError("a shape task needs a grid and a shape")
            if any(not all(_on_grid(self.grid, p) for s in i.given for p in s) for i in self.items):
                raise ValueError("given sides are on the grid")
        else:
            if self.cut is None:
                raise ValueError("a cut task needs a cut")
            for item in self.items:
                if item.outline is None or (item.want or self.cut.want) is None:
                    raise ValueError("every item needs an outline and something wanted")
                poly = _polygon(item)
                if len(poly) < 3 or len(poly) > 180 or not all(0 <= x <= 1000 and 0 <= y <= 700 for x, y in poly):
                    raise ValueError("an outline is on the sheet")
                if area(poly) < 400 or not _convex(poly):
                    raise ValueError("an outline to cut is convex")
        if not check_draw_cut(self, example_draw_cut(self)).correct:
            raise ValueError("no right answer is known: give a witness that passes")
        return self


def _on_grid(grid: Grid, p: Dot) -> bool:
    return 0 <= p[0] <= grid.cols and 0 <= p[1] <= grid.rows


def _convex(poly: Sequence[Point]) -> bool:
    signs = [cross(poly[i - 2], poly[i - 1], poly[i]) for i in range(len(poly))]
    turns = sum(
        math.atan2(cross((0, 0), _sub(b, a), _sub(c, b)), _dot(_sub(b, a), _sub(c, b)))
        for a, b, c in ((poly[i - 2], poly[i - 1], poly[i]) for i in range(len(poly)))
    )
    return (all(s >= -1e-6 for s in signs) or all(s <= 1e-6 for s in signs)) and abs(abs(turns) - 2 * math.pi) < 0.1


def _sub(a: Point, b: Point) -> Point:
    return (a[0] - b[0], a[1] - b[1])


def _dot(a: Point, b: Point) -> float:
    return a[0] * b[0] + a[1] * b[1]


def _polygon(item: Item) -> list[Point]:
    if isinstance(item.outline, Circle):
        (x, y), r = item.outline.center, item.outline.r
        return [(x + r * math.cos(k * math.pi / 90), y + r * math.sin(k * math.pi / 90)) for k in range(180)]
    return list(item.outline or ())


def _scene(grid: Grid, p: Dot) -> Point:
    return (round(_MARGIN + p[0] * grid.step, 2), round(_MARGIN + p[1] * grid.step, 2))


# ------------------------------------------------------------------------------------------------------------- shapes


def _cross(o: tuple[Fraction, ...], a: tuple[Fraction, ...], b: tuple[Fraction, ...]) -> Fraction:
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


Vertex = tuple[Fraction, Fraction]


def _atoms(segments: Sequence[Seg]) -> set[frozenset[Vertex]]:
    """The segments split wherever one meets another, so overlapping repeats become one."""
    ends = [((Fraction(a[0]), Fraction(a[1])), (Fraction(b[0]), Fraction(b[1]))) for a, b in segments]
    out: set[frozenset[Vertex]] = set()
    for a, b in ends:
        dx, dy = b[0] - a[0], b[1] - a[1]
        cuts = {Fraction(0), Fraction(1)}
        for c, d in ends:
            den = dx * (d[1] - c[1]) - dy * (d[0] - c[0])
            if den:
                t = ((c[0] - a[0]) * (d[1] - c[1]) - (c[1] - a[1]) * (d[0] - c[0])) / den
                u = ((c[0] - a[0]) * dy - (c[1] - a[1]) * dx) / den
                if 0 <= t <= 1 and 0 <= u <= 1:
                    cuts.add(t)
            elif _cross(a, b, c) == 0:
                for p in (c, d):
                    t = ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / (dx * dx + dy * dy)
                    if 0 <= t <= 1:
                        cuts.add(t)
        marks_ = sorted(cuts)
        for s, t in itertools.pairwise(marks_):
            out.add(frozenset(((a[0] + s * dx, a[1] + s * dy), (a[0] + t * dx, a[1] + t * dy))))
    return out


def _loop(segments: Sequence[Seg]) -> list[Vertex] | str:
    """The corners of the one closed figure the segments make, or why they make none."""
    near: dict[Vertex, list[Vertex]] = {}
    for edge in _atoms(segments):
        a, b = sorted(edge)
        near.setdefault(a, []).append(b)
        near.setdefault(b, []).append(a)
    if any(len(v) > 2 for v in near.values()):
        return "open" if any(len(v) == 1 for v in near.values()) else "crossing"
    if any(len(v) < 2 for v in near.values()):
        return "open"
    start = min(near)
    path = [start, min(near[start])]
    while path[-1] != start:
        here, back = path[-1], path[-2]
        path.append(next(n for n in near[here] if n != back))
    path.pop()
    if len(path) != len(near):
        return "crossing"  # two loops
    return [b for i, b in enumerate(path) if _cross(path[i - 1], b, path[(i + 1) % len(path)])]


def _vectors(loop: Sequence[Vertex]) -> list[tuple[Fraction, Fraction]]:
    return [(b[0] - a[0], b[1] - a[1]) for a, b in zip(loop, [*loop[1:], loop[0]], strict=True)]


def _signature(loop: Sequence[Vertex]) -> tuple[tuple[Fraction, ...], ...]:
    """Equal for figures that are the same moved, turned or flipped."""
    found: list[tuple[tuple[Fraction, ...], ...]] = []
    for flip in (1, -1):
        poly = [(p[0] * flip, p[1]) for p in loop]
        if _area2(poly) < 0:
            poly.reverse()
        sides = _vectors(poly)
        row = [
            (u[0] ** 2 + u[1] ** 2, u[0] * v[0] + u[1] * v[1], u[0] * v[1] - u[1] * v[0])
            for u, v in zip(sides, [*sides[1:], sides[0]], strict=True)
        ]
        found += [tuple(row[i:] + row[:i]) for i in range(len(row))]
    return min(found)


def _area2(loop: Sequence[Vertex]) -> Fraction:
    return sum((a[0] * b[1] - b[0] * a[1] for a, b in zip(loop, [*loop[1:], loop[0]], strict=True)), Fraction(0))


def _figure(rule: ShapeRule, item: Item, drawn: Sequence[Seg]) -> tuple[str | None, list[Vertex]]:
    if not drawn:
        return "empty", []
    loop = _loop([*item.given, *drawn])
    if isinstance(loop, str):
        alone = _loop(drawn)
        return ("moved_given" if item.given and not isinstance(alone, str) else loop), []
    sides = _vectors(loop)
    lengths = [u[0] ** 2 + u[1] ** 2 for u in sides]
    right = len(sides) == 4 and all(
        u[0] * v[0] + u[1] * v[1] == 0 for u, v in zip(sides, [*sides[1:], sides[0]], strict=True)
    )
    congruent = item.congruent or rule.congruent
    reason = None
    if rule.sides is not None and len(loop) != rule.sides:
        reason = "wrong_sides"
    elif ((rule.cls != "any" or congruent) and not right) or (rule.cls == "square" and len(set(lengths)) != 1):
        reason = "not_rectangle"
    elif congruent and sorted(lengths) != sorted(Fraction(n * n) for n in congruent * 2):
        reason = "wrong_size"
    elif rule.area is not None and abs(_area2(loop)) != 2 * rule.area:
        reason = "wrong_area"
    return reason, loop


def _overlaps(a: Sequence[Vertex], b: Sequence[Vertex]) -> bool:
    """Whether two figures share any area; touching along sides or at corners does not."""
    pa, pb = [(float(x), float(y)) for x, y in a], [(float(x), float(y)) for x, y in b]
    for p, q in itertools.pairwise([*pa, pa[0]]):
        for r, s in itertools.pairwise([*pb, pb[0]]):
            if cross(p, q, r) * cross(p, q, s) < -1e-9 and cross(r, s, p) * cross(r, s, q) < -1e-9:
                return True
    for one, other in ((pa, pb), (pb, pa)):
        samples = [*one, *[((p[0] + q[0]) / 2, (p[1] + q[1]) / 2) for p, q in itertools.pairwise([*one, one[0]])]]
        samples.append(centroid(one))
        for p in samples:
            on_edge = any(segment_distance(p, r, s) < 1e-9 for r, s in itertools.pairwise([*other, other[0]]))
            if not on_edge and inside(p, other):
                return True
    return False


def _segments(q: DrawCutParams, log: marks.Log) -> list[tuple[object, Point, Point]] | None:
    out: list[tuple[object, Point, Point]] = []
    for event in log.of("segment"):
        a, b = marks.point(event.get("a")), marks.point(event.get("b"))
        if a is None or b is None:
            return None
        out.append((event.get("item"), a, b))
    return out


def _shape_parts(q: DrawCutParams, log: marks.Log) -> list[Part] | None:
    grid, rule = cast("Grid", q.grid), cast("ShapeRule", q.shape)
    found = _segments(q, log)
    if found is None:
        return None

    def snap(p: Point) -> Dot:
        return (
            min(grid.cols, max(0, round((p[0] - _MARGIN) / grid.step))),
            min(grid.rows, max(0, round((p[1] - _MARGIN) / grid.step))),
        )

    parts: list[Part] = []
    loops: list[list[Vertex]] = []
    seen: list[tuple[tuple[Fraction, ...], ...]] = []
    repeats: list[int] = []
    for item in q.items:
        drawn = [(snap(a), snap(b)) for name, a, b in found if name == item.id and snap(a) != snap(b)]
        if len(drawn) > _MAX_SEGMENTS:
            return None
        reason, loop = _figure(rule, item, drawn)
        if reason is None:
            if any(_overlaps(loop, other) for other in loops):
                reason = "crossing"
            else:
                loops.append(loop)
                signature = _signature(loop)
                if signature in seen:
                    repeats.append(len(parts))
                seen.append(signature)
        parts.append((item.id, reason))
    if rule.distinct and len(set(seen)) < rule.distinct:
        for at in repeats:
            parts[at] = (parts[at][0], "repeated")
        if not repeats and all(r is None for _, r in parts):
            parts.append(("distinct", "repeated"))
    return parts


# --------------------------------------------------------------------------------------------------------------- cuts


def _split(piece: list[Point], a: Point, b: Point, reach: float) -> list[list[Point]] | None:
    """A convex piece cut by the segment a to b, or None when the segment does not go right across it."""
    sides = [cross(a, b, p) / math.dist(a, b) for p in piece]
    if max(sides) <= 1.0 or min(sides) >= -1.0:
        return None
    one: list[Point] = []
    other: list[Point] = []
    ends: list[Point] = []
    for i, p in enumerate(piece):
        q, s, t = piece[(i + 1) % len(piece)], sides[i], sides[(i + 1) % len(piece)]
        if s >= 0:
            one.append(p)
        if s <= 0:
            other.append(p)
        if s * t < 0:
            k = s / (s - t)
            hit = (p[0] + (q[0] - p[0]) * k, p[1] + (q[1] - p[1]) * k)
            one.append(hit)
            other.append(hit)
            ends.append(hit)
        elif s == 0:
            ends.append(p)
    if any(segment_distance(e, a, b) > reach for e in ends):
        return None
    return [one, other]


def _cut_pieces(q: DrawCutParams, item: Item, cuts: Sequence[tuple[Point, Point]]) -> list[list[Point]] | str:
    outline, reach = _polygon(item), q.tolerance.snap
    vertices = [] if isinstance(item.outline, Circle) else outline
    sides = list(itertools.pairwise([*outline, outline[0]]))
    lines: list[tuple[Point, Point]] = []
    for a, b in cuts:
        # An end close to a corner is that corner.
        ends = [next((v for v in vertices if math.dist(v, p) <= reach), p) for p in (a, b)]
        if math.dist(*ends) < 5:  # both ends snapped to one corner: nothing is cut
            return "incomplete"
        lines.append((ends[0], ends[1]))
    for n, (a, b) in enumerate(lines):
        for end in (a, b):
            if inside(end, outline) and all(
                segment_distance(end, *s) > reach for s in [*sides, *(c for m, c in enumerate(lines) if m != n)]
            ):
                return "incomplete"
    pieces = [outline]
    least = area(outline) * 0.005
    used = [False] * len(lines)
    for _ in range(2):  # a cut that stops on a later one is made on the second go
        for n, (a, b) in enumerate(lines):
            made: list[list[Point]] = []
            for piece in pieces:
                two = _split(piece, a, b, reach)
                if two is not None and min(area(x) for x in two) > least:
                    made += two
                    used[n] = True
                else:
                    made.append(piece)
            pieces = made
    return pieces if all(used) else "incomplete"


def _shape_of(q: DrawCutParams, piece: Sequence[Point]) -> list[Point]:
    return corners(piece, 8.0, q.tolerance.snap)


def _is_square(q: DrawCutParams, piece: Sequence[Point]) -> bool:
    found = _shape_of(q, piece)
    if len(found) != 4:
        return False
    sides = [_sub(b, a) for a, b in itertools.pairwise([*found, found[0]])]
    lengths = [math.hypot(*s) for s in sides]
    return (max(lengths) - min(lengths)) <= max(lengths) * q.tolerance.length_pct / 100 and all(
        abs(_dot(u, v)) <= math.hypot(*u) * math.hypot(*v) * math.sin(math.radians(5))
        for u, v in itertools.pairwise([*sides, sides[0]])
    )


def _lengths(item: Item, pieces: Sequence[Sequence[Point]]) -> list[float]:
    """Each piece's length along the ribbon's long side."""
    outline = _polygon(item)
    a, b = max(itertools.pairwise([*outline, outline[0]]), key=lambda s: math.dist(*s))
    u = _sub(b, a)
    u = (u[0] / math.hypot(*u), u[1] / math.hypot(*u))
    return [max(_dot(p, u) for p in piece) - min(_dot(p, u) for p in piece) for piece in pieces]


def _judge_pieces(
    q: DrawCutParams, item: Item, pieces: list[list[Point]], fills: Sequence[Point], log: marks.Log
) -> str | None:
    rule = cast("CutRule", q.cut)
    want = cast("Want", item.want or rule.want)
    if want.parts is not None:
        if len(pieces) != want.parts:
            return "wrong_parts"
        share = area(_polygon(item)) / want.parts
        return "unequal" if any(abs(area(p) - share) > share * q.tolerance.area_pct / 100 for p in pieces) else None
    if len(pieces) != 2:
        return "wrong_parts"
    shaded = [i for i, p in enumerate(pieces) if any(inside(f, p) for f in fills)]
    if want.lengths_diff is not None:
        lengths = [n / q.units_per_cm for n in _lengths(item, pieces)]
        if abs(abs(lengths[0] - lengths[1]) - want.lengths_diff) > 0.27:
            return "unequal"
        if want.boxes:
            raw = [marks.number(log.inputs.get(f"{item.id}.{n}"), 0, 1000) for n in (1, 2)]
            if raw[0] is None or raw[1] is None:
                return "incomplete"
            wrong = sorted((raw[0], raw[1]))
            if any(abs(x - y) > 0.27 for x, y in zip(wrong, sorted(lengths), strict=True)):
                return "unequal"
        return None
    if want.square:
        squares = [i for i, p in enumerate(pieces) if _is_square(q, p)]
        if not squares:
            return "wrong_shape"
        return "wrong_shade" if rule.shade == "square" and not (len(shaded) == 1 and shaded[0] in squares) else None
    wanted = cast("tuple[int, int]", want.sides)
    counts = [len(_shape_of(q, p)) for p in pieces]
    if sorted(counts) != sorted(wanted):
        return "wrong_shape"
    if rule.shade == "triangle" and not (len(shaded) == 1 and counts[shaded[0]] == 3):
        return "wrong_shade"
    return None


def _cut_parts(q: DrawCutParams, log: marks.Log) -> list[Part] | None:
    found = _segments(q, log)
    if found is None:
        return None
    bent: list[Point] = []
    for stroke in log.strokes:
        a, b = stroke.points[0], stroke.points[-1]
        if math.dist(a, b) < 20:
            continue
        if stroke.length - math.dist(a, b) > stroke.length * q.tolerance.length_pct / 100:
            bent.append(((a[0] + b[0]) / 2, (a[1] + b[1]) / 2))
        else:
            found.append((None, a, b))
    fills: list[tuple[object, Point]] = []
    for event in log.of("fill"):
        at = marks.point(event.get("at"))
        if at is None:
            return None
        fills.append((event.get("item"), at))
    if len(found) > 100:
        return None
    parts: list[Part] = []
    rule = cast("CutRule", q.cut)
    for item in q.items:
        outline = _polygon(item)
        cuts = [
            (a, b)
            for name, a, b in found
            if math.dist(a, b) >= 5
            and (name == item.id or (name is None and inside(((a[0] + b[0]) / 2, (a[1] + b[1]) / 2), outline)))
        ]
        reason: str | None
        if any(inside(p, outline) for p in bent):
            reason = "not_straight"
        elif not cuts:
            reason = "empty"
        elif len(cuts) > min(rule.lines, _MAX_CUTS):
            reason = "too_many_cuts"
        else:
            pieces = _cut_pieces(q, item, cuts)
            mine = [at for name, at in fills if name == item.id]
            reason = pieces if isinstance(pieces, str) else _judge_pieces(q, item, pieces, mine, log)
        parts.append((item.id, reason))
    return parts


# -------------------------------------------------------------------------------------------------------------- edges


def _edge_length(e: Edge) -> float:
    return e.length or sum(math.dist(a, b) for a, b in itertools.pairwise(e.path))


def _to_path(p: Point, path: Sequence[Point]) -> float:
    return min(segment_distance(p, a, b) for a, b in itertools.pairwise(path))


def _rule_inks(q: DrawCutParams) -> tuple[str, ...]:
    """The colours an edge rule asks for, which the board has to offer."""
    if not isinstance(q.rule, EdgeRule):
        return ()
    return (q.rule.by_class.straight, q.rule.by_class.curved)


def _edge_inks(q: DrawCutParams, log: marks.Log) -> dict[str, str | None]:
    """The ink each edge is gone over with: it covers 70% of the edge."""
    reach = q.tolerance.snap
    drawn: dict[str, dict[str, list[Point]]] = {}
    budget = 3_000  # points of ink looked at, so a scribble cannot make marking slow
    for stroke in log.strokes:
        dense = pen_canvas.resample(stroke.points, 10)[:budget]
        budget -= len(dense)
        if not dense:
            break
        # One stroke may go over several edges, so each point counts for the edge it is on (both, at a corner).
        for p in dense:
            away = [(_to_path(p, e.path), e.id) for e in q.edges]
            nearest = min(distance for distance, _ in away)
            for distance, name in away:
                if distance <= reach and distance <= nearest + 2:
                    drawn.setdefault(name, {}).setdefault(stroke.ink, []).append(p)
    out: dict[str, str | None] = {}
    for e in q.edges:
        samples = pen_canvas.resample(e.path, 10)
        shares = {
            ink: sum(any(math.dist(s, p) <= reach for p in points) for s in samples) / len(samples)
            for ink, points in drawn.get(e.id, {}).items()
        }
        best = max(shares, key=lambda k: shares[k], default=None)
        out[e.id] = best if best is not None and shares[best] >= 0.7 else None
    return out


def _groups(q: DrawCutParams, shape: str) -> list[list[Edge]]:
    groups: list[list[Edge]] = []
    for e in sorted((e for e in q.edges if e.shape == shape), key=_edge_length):
        last = groups[-1][0] if groups else None
        if last and _edge_length(e) - _edge_length(last) <= _edge_length(e) * q.tolerance.length_pct / 100:
            groups[-1].append(e)
        else:
            groups.append([e])
    return groups


def _edge_parts(q: DrawCutParams, log: marks.Log) -> list[Part]:
    inks = _edge_inks(q, log)
    parts: list[Part] = []
    for shape in dict.fromkeys(e.shape for e in q.edges):
        mine = [e for e in q.edges if e.shape == shape]
        reason: str | None = None
        if all(inks[e.id] is None for e in mine):
            reason = "empty"
        elif isinstance(q.rule, EdgeRule):
            for e in mine:
                want = q.rule.by_class.straight if e.cls == "straight" else q.rule.by_class.curved
                if inks[e.id] != want:
                    reason = "missing_edge" if inks[e.id] is None else "wrong_ink"
                    break
        else:
            groups = _groups(q, shape)
            used: list[str] = []
            for group in (g for g in groups if len(g) > 1):
                found = {inks[e.id] for e in group}
                if None in found:
                    reason = "missing_edge"
                elif len(found) > 1:
                    reason = "split_equal"
                elif found & set(used):
                    reason = "same_ink_unequal"
                used += [i for i in found if i is not None]
                if reason:
                    break
            for group in (g for g in groups if len(g) == 1 and reason is None):
                ink = inks[group[0].id]
                if ink is not None:
                    reason = "same_ink_unequal" if ink in used else None
                    used.append(ink)
        parts.append((shape, reason))
    return parts


# ----------------------------------------------------------------------------------------------------------- judging


def draw_cut_parts(q: DrawCutParams, response: Mapping[str, object]) -> list[Part] | None:
    """Each figure or shape with why it is wrong; None for a response that cannot be read."""
    try:
        log = marks.read_log(response)
    except marks.InkError:
        return None
    if q.task == "shape":
        return _shape_parts(q, log)
    return _cut_parts(q, log) if q.task == "cut" else _edge_parts(q, log)


def check_draw_cut(q: DrawCutParams, response: Mapping[str, object]) -> Verdict:
    """Judge an untrusted response; never raises."""
    parts = draw_cut_parts(q, response)
    return BAD if parts is None else verdict(parts)


# ----------------------------------------------------------------------------------------------------------- examples


def _polygon_for(sides: int) -> list[Dot]:
    """A simple polygon on the dots with exactly so many corners: a flat base and a zigzag top."""
    top = [(x, 0 if x % 2 == 0 else 1) for x in range(sides - 3, -1, -1)]
    if sides == 3:
        return [(0, 2), (2, 2), (0, 0)]
    if sides == 4:
        return [(0, 0), (2, 0), (2, 2), (0, 2)]
    return [(0, 3), (sides - 3, 3), *top]


def _built(q: DrawCutParams) -> dict[str, list[Seg]] | None:
    """Figures side by side on the grid for items with no given sides."""
    grid, rule = cast("Grid", q.grid), cast("ShapeRule", q.shape)
    out: dict[str, list[Seg]] = {}
    x = y = tall = 0
    pairs = [(w, (rule.area or 0) // w) for w in range(1, grid.cols + 1) if rule.area and rule.area % w == 0]
    pairs = [(w, h) for w, h in pairs if h <= grid.rows and (rule.cls != "square" or w == h)]
    pairs.sort(key=lambda p: (p[0] < p[1], abs(p[0] - p[1])))
    for n, item in enumerate(q.items):
        size = item.congruent or rule.congruent
        if rule.sides not in (None, 4) and rule.cls == "any" and not size:
            shape = _polygon_for(rule.sides)
        else:
            if size is None and rule.area:
                if not pairs:
                    return None
                size = pairs[n % len(pairs)]
            w, h = size or (((n % 4) + 2, 2) if rule.cls != "square" else (2, 2))
            shape = [(0, 0), (w, 0), (w, h), (0, h)]
        width, height = max(p[0] for p in shape), max(p[1] for p in shape)
        if x + width > grid.cols:
            x, y, tall = 0, y + tall + 1, 0
        if x + width > grid.cols or y + height > grid.rows:
            return None
        placed = [(p[0] + x, p[1] + y) for p in shape]
        out[item.id] = list(itertools.pairwise([*placed, placed[0]]))
        x, tall = x + width + 1, max(tall, height)
    return out


def _at_area(poly: Sequence[Point], x: float) -> float:
    """The area left of a vertical line."""
    two = _split(list(poly), (x, -1000), (x, 2000), 5000)
    if two is None:
        return area(poly) if x >= bbox(poly)[2] - 1 else 0.0
    return area(min(two, key=lambda p: min(v[0] for v in p)))


def _candidates(q: DrawCutParams, item: Item) -> list[list[tuple[Point, Point]]]:
    rule = cast("CutRule", q.cut)
    want = cast("Want", item.want or rule.want)
    poly = _polygon(item)
    x0, y0, x1, y1 = bbox(poly)
    out: list[list[tuple[Point, Point]]] = []

    def upright(x: float) -> tuple[Point, Point]:
        return (x, y0 - 10), (x, y1 + 10)

    def level(y: float) -> tuple[Point, Point]:
        return (x0 - 10, y), (x1 + 10, y)

    if want.parts is not None:
        parts = want.parts
        for across in (d for d in range(1, parts + 1) if parts % d == 0):
            down = parts // across
            if across - 1 + down - 1 <= rule.lines:
                xs = [x0 + (x1 - x0) * k / across for k in range(1, across)]
                ys = [y0 + (y1 - y0) * k / down for k in range(1, down)]
                out.append([upright(x) for x in xs] + [level(y) for y in ys])
        if parts % 2 == 0 and parts // 2 <= rule.lines:
            cx, cy = centroid(poly)
            r = math.hypot(x1 - x0, y1 - y0)
            turns = [math.pi * k / (parts // 2) for k in range(parts // 2)]
            ends = [(r * math.cos(t), r * math.sin(t)) for t in turns]
            out.append([((cx - dx, cy - dy), (cx + dx, cy + dy)) for dx, dy in ends])
        if parts - 1 <= rule.lines:
            xs: list[float] = []
            for k in range(1, parts):
                lo, hi = x0, x1
                for _ in range(30):
                    mid = (lo + hi) / 2
                    lo, hi = (mid, hi) if _at_area(poly, mid) < area(poly) * k / parts else (lo, mid)
                xs.append(lo)
            out.append([upright(x) for x in xs])
    elif want.lengths_diff is not None:
        cut = want.lengths_diff * q.units_per_cm
        if x1 - x0 >= y1 - y0:
            out.append([upright((x0 + x1 - cut) / 2)])
        else:
            out.append([level((y0 + y1 - cut) / 2)])
    else:
        side = min(x1 - x0, y1 - y0)
        if want.square:
            out.append([upright(x0 + side) if x1 - x0 > y1 - y0 else level(y0 + side)])
        if len(poly) <= 12:
            sides = list(itertools.pairwise([*poly, poly[0]]))
            points = [
                *poly,
                *((a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t) for a, b in sides for t in (0.5, 0.3)),
            ]
            out += [[(a, b)] for a, b in itertools.combinations(points, 2) if math.dist(a, b) > q.tolerance.snap]
    return out


def example_draw_cut(q: DrawCutParams) -> dict[str, Any]:
    """A correct response; the witness where one is authored."""
    if q.witness is not None:
        return q.witness
    events: list[dict[str, Any]] = []
    inputs: dict[str, Any] = {}
    if q.task == "shape":
        grid = cast("Grid", q.grid)
        for name, sides in (_built(q) or {}).items():
            events += [
                {"type": "segment", "item": name, "a": list(_scene(grid, a)), "b": list(_scene(grid, b))}
                for a, b in sides
            ]
    elif q.task == "cut":
        rule = cast("CutRule", q.cut)
        for item in q.items:
            want = cast("Want", item.want or rule.want)
            for cuts in _candidates(q, item):
                pieces = _cut_pieces(q, item, cuts)
                if isinstance(pieces, str) or len(cuts) > rule.lines:
                    continue
                fills: list[Point] = []
                if rule.shade == "square":
                    fills = [centroid(p) for p in pieces if _is_square(q, p)][:1]
                elif rule.shade == "triangle":
                    fills = [centroid(p) for p in pieces if len(_shape_of(q, p)) == 3][:1]
                values: dict[str, Any] = {}
                if want.boxes and len(pieces) == 2:
                    values = {
                        f"{item.id}.{n}": round(v / q.units_per_cm, 1) for n, v in enumerate(_lengths(item, pieces), 1)
                    }
                if _judge_pieces(q, item, pieces, fills, marks.Log([], [], dict(values))) is None:
                    events += [{"type": "segment", "item": item.id, "a": list(a), "b": list(b)} for a, b in cuts]
                    events += [{"type": "fill", "item": item.id, "at": list(f)} for f in fills]
                    inputs |= values
                    break
    elif isinstance(q.rule, EdgeRule):
        for e in q.edges:
            ink = q.rule.by_class.straight if e.cls == "straight" else q.rule.by_class.curved
            events.append(marks.stroke_event(e.path, ink))
    else:
        for shape in dict.fromkeys(e.shape for e in q.edges):
            paired = [g for g in _groups(q, shape) if len(g) > 1]
            singles = [g for g in _groups(q, shape) if len(g) == 1]
            # Sides with no equal partner may be blank; a shape with no equal sides still needs a mark to be done.
            for group, ink in zip(paired or singles[:1], q.inks, strict=False):
                events += [marks.stroke_event(e.path, ink) for e in group]
    return marks.log_response(events, inputs)


def _prompt(q: DrawCutParams) -> str:
    if q.task == "edges":
        if isinstance(q.rule, EdgeRule):
            return f"Go over straight sides {q.rule.by_class.straight} and curved sides {q.rule.by_class.curved}."
        return "Colour sides of the same length the same colour."
    if q.task == "cut":
        rule = cast("CutRule", q.cut)
        want = cast("Want", q.items[0].want or rule.want)
        if want.parts is not None:
            return f"Cut into {want.parts} equal pieces."
        if want.square:
            return "Draw one line to make a square." + (" Colour it." if rule.shade == "square" else "")
        if want.lengths_diff is not None:
            return f"Cut it so that one piece is {want.lengths_diff:g} cm longer than the other."
        more = " Colour the triangle." if rule.shade == "triangle" else ""
        one, other = cast("tuple[int, int]", want.sides)
        return f"Draw one line to make a shape with {one} sides and one with {other}.{more}"
    rule_ = cast("ShapeRule", q.shape)
    what = rule_.cls if rule_.cls != "any" else f"shape with {rule_.sides} sides" if rule_.sides else "shape"
    if rule_.area:
        return f"Draw different {what}s made of {rule_.area} squares."
    if rule_.congruent or any(i.congruent for i in q.items):
        return "Draw each rectangle the pieces were cut from."
    return f"Finish each {what}." if any(i.given for i in q.items) else f"Draw a {what}."


class DrawCutGeneratorParams(PooledParams, _Frozen):
    task: Literal["shape", "cut", "edges"] | None = None
    spec: DrawCutParams | None = None
    # Bounds on a drawn (not authored) figure, so a ladder can go from halving a square to harder cuts.
    figure: Literal["square", "rectangle"] | None = None  # cut: what is cut
    parts: int | None = Field(default=None, ge=2, le=4)  # cut: into how many equal pieces
    sides: int | None = Field(default=None, ge=3, le=8)  # shape: how many sides to draw

    @model_validator(mode="after")
    def _bounds_fit_the_task(self) -> DrawCutGeneratorParams:
        # A bound for another task would be silently ignored, and the ladder it was meant to make would not be there.
        wanted = {name for name in ("figure", "parts") if getattr(self, name) is not None}
        if (wanted and self.task != "cut") or (self.sides is not None and self.task != "shape"):
            raise ValueError("figure and parts need task 'cut'; sides needs task 'shape'")
        return self


def _made(rng: random.Random, p: DrawCutGeneratorParams) -> DrawCutParams:
    task = p.task or rng.choice(("shape", "cut", "edges"))
    if task == "shape":
        sides = p.sides or rng.choice((3, 4, 5, 6, 8))
        spec: dict[str, Any] = {
            "task": task,
            "grid": {"cols": 12, "rows": 8},
            "items": [{"id": "a"}],
            "shape": {"sides": sides},
        }
    elif task == "cut":
        sizes = {"square": ((200, 200), (300, 300), (400, 400)), "rectangle": ((400, 300), (600, 200), (400, 200))}
        w, h = rng.choice(sizes[p.figure] if p.figure else ((400, 300), (600, 200), (300, 300)))
        outline = [[200, 200], [200 + w, 200], [200 + w, 200 + h], [200, 200 + h]]
        parts = p.parts or rng.choice((2, 4))
        spec = {
            "task": task,
            "items": [{"id": "a", "outline": outline}],
            "cut": {"lines": 3, "want": {"parts": parts, "equal": True}},
        }
    else:
        w, h = rng.randint(4, 8) * 50, rng.randint(2, 3) * 50
        ring = [(200, 200), (200 + w, 200), (200 + w, 200 + h), (200, 200 + h)]
        edges = [{"id": f"e{n}", "shape": "a", "path": [ring[n], ring[(n + 1) % 4]]} for n in range(4)]
        spec = {"task": task, "edges": edges, "rule": "equal_length", "inks": ["red", "blue", "green"]}
    return DrawCutParams.model_validate(spec)


class DrawCutGenerator(PictureFamily[DrawCutParams]):
    """Native generator for `strata.maths.draw_cut@1`."""

    ref = "strata.maths.draw_cut"
    question_model = DrawCutParams
    params_model = DrawCutGeneratorParams

    def question(self, params: BaseModel, rng: random.Random) -> DrawCutParams:
        p = cast("DrawCutGeneratorParams", params)
        return p.spec or _made(rng, p)

    def stimulus(self, q: DrawCutParams, rng: random.Random) -> dict[str, Any]:
        del rng
        out: dict[str, Any] = {
            "kind": "draw_cut",
            "task": q.task,
            "prompt": _prompt(q),
            "inks": list(dict.fromkeys([*q.inks, *_rule_inks(q)])),
            "snap": q.tolerance.snap,
        }
        if q.grid:
            out["grid"] = q.grid.model_dump(mode="json") | {"origin": [_MARGIN, _MARGIN], "step": q.grid.step}
        if q.task == "edges":
            out["edges"] = [{"id": e.id, "shape": e.shape, "path": [list(p) for p in e.path]} for e in q.edges]
            return out
        items: list[dict[str, Any]] = []
        for i in q.items:
            row: dict[str, Any] = {"id": i.id} | ({"colour": i.colour} if i.colour else {})
            if q.task == "shape":
                grid = cast("Grid", q.grid)
                row["given"] = [[list(_scene(grid, p)) for p in s] for s in i.given]
            elif isinstance(i.outline, Circle):
                row["circle"] = i.outline.model_dump(mode="json")
            else:
                row["outline"] = [list(p) for p in _polygon(i)]
            if q.task == "cut" and (i.want or cast("CutRule", q.cut).want or Want(square=True)).boxes:
                row["boxes"] = [f"{i.id}.1", f"{i.id}.2"]
            items.append(row)
        out["items"] = items
        if q.cut:
            out |= {"max_cuts": q.cut.lines, "shade": q.cut.shade}
        return out

    def example(self, q: DrawCutParams) -> dict[str, Any]:
        return example_draw_cut(q)

    def judge(self, q: DrawCutParams, response: Mapping[str, object]) -> Verdict:
        return check_draw_cut(q, response)

    def traps(self, q: DrawCutParams) -> list[tuple[dict[str, Any], str]]:
        if q.task == "shape" and q.witness is None:
            good = example_draw_cut(q)
            events = cast("list[dict[str, Any]]", as_list(good["events"]))
            first = q.items[0].id
            if not q.items[0].given:
                last = max(i for i, e in enumerate(events) if (as_map(e) or {}).get("item") == first)
                short = [e for i, e in enumerate(events) if i != last]
                if len(q.items) == 1:
                    return [(good | {"events": short}, "open")]
        return []
