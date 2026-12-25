"""`strata.maths.shape_attributes@1`: sides and corners, colour by class, names, sticks, what differs, grid
constructions, layers, mirrors and symmetry (MEP family:shape-attributes spec).

Properties are derived from geometry, never authored: a polygon's sides are its corners once points within
`STRAIGHT_DEGREES` of straight are dropped, so the count does not change under rotation, scale or flip."""

from __future__ import annotations

import itertools
import math
import random
from collections.abc import Mapping, Sequence
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, model_validator

from strata_python.exercises import Verdict
from strata_python.maths._picture_family import (
    BAD,
    PictureFamily,
    as_int,
    as_list,
    as_map,
    distinct_strings,
    string_pairs,
)
from strata_python.scene import Scene
from strata_python.templates.pool import PooledParams

__all__ = [
    "STRAIGHT_DEGREES",
    "ShapeAttributesGenerator",
    "ShapeAttributesGeneratorParams",
    "ShapeAttributesParams",
    "ShapeSpec",
    "check_shape_attributes",
    "classify",
    "corners",
    "example_shape_attributes",
    "generate_shape_attributes",
    "side_count",
    "transform",
]

Point = tuple[float, float]
Task = Literal[
    "count_sides", "colour_by_class", "match_name", "count_sticks", "differs", "construct", "layer_count", "mirror",
    "symmetry",
]  # fmt: skip
TASKS: tuple[Task, ...] = (
    "count_sides", "colour_by_class", "match_name", "count_sticks", "differs", "construct", "layer_count", "mirror",
    "symmetry",
)  # fmt: skip
STRAIGHT_DEGREES = 8.0
Name = Literal["square", "triangle", "circle", "rectangle"]
CURVED = ("circle", "ellipse", "semicircle")


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ShapeSpec(_Model):
    """A polygon (`points`), a curve (`form`) or a figure of straight sticks (`segments`)."""

    id: str = Field(pattern=r"^[a-z0-9-]+$", max_length=30)
    points: tuple[tuple[float, float], ...] | None = Field(default=None, min_length=3, max_length=12)
    form: Literal["circle", "ellipse", "semicircle"] | None = None
    segments: tuple[tuple[tuple[float, float], tuple[float, float]], ...] | None = Field(
        default=None, min_length=1, max_length=12
    )
    size: float = Field(default=140, ge=40, le=400, allow_inf_nan=False)
    rotate: int = Field(default=0, ge=0, le=359)
    flip: bool = False

    @model_validator(mode="after")
    def _check(self) -> ShapeSpec:
        if sum(v is not None for v in (self.points, self.form, self.segments)) != 1:
            raise ValueError(f"{self.id} needs exactly one of points, form or segments")
        all_points = list(self.points or ()) + [p for s in self.segments or () for p in s]
        if not all(math.isfinite(v) and abs(v) <= 10_000 for p in all_points for v in p):
            raise ValueError("points must be finite")
        if self.points is not None:
            pts = corners(self.points)
            if len(pts) < 3 or len(pts) > 10:
                raise ValueError(f"{self.id} is not a polygon of 3 to 10 corners")
            if _crosses(pts):
                raise ValueError(f"{self.id} crosses itself")
            _clear(self, pts)
        return self


class Option(_Model):
    id: str = Field(pattern=r"^[a-z0-9-]+$", max_length=30)
    points: tuple[tuple[float, float], ...] = Field(min_length=3, max_length=12)
    correct: bool


class ShapeAttributesParams(BaseModel):
    """One stated question."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    task: Task
    shapes: tuple[ShapeSpec, ...] = Field(default=(), max_length=20)
    ask: tuple[Literal["sides", "vertices", "total", "signs"], ...] = ("sides",)
    key: dict[str, int] = Field(default_factory=dict, max_length=4)
    names: tuple[Name, ...] = ("square", "triangle", "circle", "rectangle")
    op: Literal["ge", "le"] = "ge"
    pairs: tuple[tuple[str, str], ...] = Field(default=(), max_length=10)
    constraint: Literal["squares", "triangle", "copies", "house"] | None = None
    min_distinct: int = Field(default=3, ge=1, le=4)
    grid: tuple[int, int] = (6, 6)
    triangle_sides: tuple[Literal[2, 3], ...] = (2, 3)
    figure: Literal["rhombus", "triangle"] = "rhombus"  # what the unit triangles lie on: a lattice, or one triangle
    side: int = Field(default=3, ge=2, le=4)  # of the triangle figure
    reference: Literal["in_grid", "outside"] = "in_grid"  # where the shapes to copy are shown
    positions: int = Field(default=4, ge=1, le=4)
    copies: dict[str, tuple[tuple[int, int], ...]] = Field(default_factory=dict, max_length=4)
    heights: tuple[tuple[int, ...], ...] = ()
    options: tuple[Option, ...] = Field(default=(), max_length=6)
    axes: dict[str, tuple[tuple[tuple[float, float], tuple[float, float]], ...]] = Field(default_factory=dict)

    def shape(self, shape_id: str) -> ShapeSpec:
        return next(s for s in self.shapes if s.id == shape_id)

    @model_validator(mode="after")
    def _check(self) -> ShapeAttributesParams:
        ids = [s.id for s in self.shapes]
        if len(set(ids)) != len(ids):
            raise ValueError("shape ids must be unique")
        task = self.task
        if not all(2 <= v <= 12 for v in self.grid):
            raise ValueError("grid is 2 to 12 each way")
        compared = ("count_sides", "colour_by_class", "match_name", "count_sticks", "differs", "symmetry")
        if task in compared and len(self.shapes) < 2:
            raise ValueError(f"{task} needs at least 2 shapes")
        if task == "count_sides":
            if not self.ask or any(s.points is None for s in self.shapes):
                raise ValueError("count_sides counts polygons")
        elif task == "colour_by_class":
            if not self.key or any(not 3 <= v <= 10 for v in self.key.values()):
                raise ValueError("key maps colours to side counts")
            if len(set(self.key.values())) != len(self.key):
                raise ValueError("each side count has one colour")
            if not any(side_count(s) in self.key.values() for s in self.shapes):
                raise ValueError("nothing to colour")
        elif task == "match_name":
            if not any(classify(s, self.names) for s in self.shapes):
                raise ValueError("nothing to join")
        elif task == "count_sticks":
            if not _stick_answer(self):
                raise ValueError("no figure meets the relation")
        elif task == "differs":
            if not self.pairs or any(a not in ids or b not in ids or a == b for a, b in self.pairs):
                raise ValueError("differs needs pairs of shape ids")
            if any(s.segments is not None for s in self.shapes):
                raise ValueError("differs compares polygons and curves, not stick figures")
        elif task == "layer_count":
            rows = [list(row) for row in self.heights]
            if not rows or len(rows) > 8 or not 1 <= len(rows[0]) <= 8 or any(len(r) != len(rows[0]) for r in rows):
                raise ValueError("heights is a rectangle up to 8 by 8")
            if any(not 0 <= h <= 6 for r in rows for h in r) or not any(h for r in rows for h in r):
                raise ValueError("heights are 0 to 6 with a cube somewhere")
        elif task == "mirror":
            if len(self.shapes) != 1 or self.shapes[0].points is None:
                raise ValueError("mirror needs one polygon")
            if len(self.options) < 2 or len({o.id for o in self.options}) != len(self.options):
                raise ValueError("mirror needs distinct options")
            # Compared as drawn: every option is scaled to one size, and the source may be turned or flipped.
            target = _unit_figure([(-x, y) for x, y in _shown(self.shapes[0])])
            drawn = [_unit_figure(o.points) for o in self.options]
            if any(_same_figure(a, b) for a, b in itertools.combinations(drawn, 2)):
                raise ValueError("mirror needs options that look different")
            matching = [o.id for o, d in zip(self.options, drawn, strict=True) if _same_figure(d, target)]
            if matching != [o.id for o in self.options if o.correct] or len(matching) != 1:
                raise ValueError("exactly the one true option must be the reflection")
        elif task == "symmetry":
            if not self.axes or not set(self.axes) <= set(ids):
                raise ValueError("axes name symmetric shapes")
            for shape_id, lines in self.axes.items():
                shape = self.shape(shape_id)
                if shape.points is None or not lines or any(not _is_axis(shape.points, a) for a in lines):
                    raise ValueError(f"{shape_id} has an axis that is not a line of symmetry")
        elif self.constraint is None:
            raise ValueError("construct needs a constraint")
        elif self.constraint == "squares":
            if self.min_distinct > min(self.grid):
                raise ValueError("the grid cannot hold that many sizes")
        elif self.constraint == "triangle":
            if len(_targets(self)) < self.positions:
                raise ValueError("the grid cannot hold that many triangles")
        elif self.constraint == "copies":
            if not self.copies or any(not c for c in self.copies.values()):
                raise ValueError("copies needs a shape per colour")
            taken: set[tuple[int, int]] = set()
            for cells in self.copies.values():
                for c, r in cells:
                    if not (0 <= c < self.grid[0] and 0 <= r < self.grid[1]) or (
                        self.reference == "in_grid" and (c, r) in taken
                    ):
                        raise ValueError("originals must sit in the grid without overlapping")
                    taken.add((c, r))
            _free_copy(self)  # raises when the copies cannot all fit
        return self


# ------------------------------------------------------------ geometry


def corners(points: Sequence[Sequence[float]]) -> list[Point]:
    """The polygon without repeated points and without points where it turns by less than `STRAIGHT_DEGREES`."""
    pts = [(float(p[0]), float(p[1])) for p in points]
    changed = True
    while changed and len(pts) > 2:
        changed = False
        for i, b in enumerate(pts):
            a, c = pts[i - 1], pts[(i + 1) % len(pts)]
            if math.dist(a, b) < 1e-9 or _turn(a, b, c) < STRAIGHT_DEGREES:
                del pts[i]
                changed = True
                break
    return pts


def _turn(a: Point, b: Point, c: Point) -> float:
    first = math.atan2(b[1] - a[1], b[0] - a[0])
    second = math.atan2(c[1] - b[1], c[0] - b[0])
    return abs(math.degrees(math.remainder(second - first, math.tau)))


def _cross(a: Point, b: Point, c: Point) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _crosses(pts: Sequence[Point]) -> bool:
    n = len(pts)
    for i in range(n):
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            a, b, c, d = pts[i], pts[(i + 1) % n], pts[j], pts[(j + 1) % n]
            if _cross(a, b, c) * _cross(a, b, d) < 0 and _cross(c, d, a) * _cross(c, d, b) < 0:
                return True
    return False


def _clear(shape: ShapeSpec, pts: Sequence[Point]) -> None:
    """Corners a child can see: drawn sides of 30 units or more, angles of 25 to 160 degrees (or reflex past 200)."""
    k = shape.size / _extent(pts)
    n = len(pts)
    area = sum(pts[i - 1][0] * pts[i][1] - pts[i][0] * pts[i - 1][1] for i in range(n))
    for i, b in enumerate(pts):
        a, c = pts[i - 1], pts[(i + 1) % n]
        if math.dist(b, c) * k < 30 - 1e-6:
            raise ValueError(f"{shape.id} has a side too short to see")
        turn = _turn(a, b, c)
        interior = 180 - turn if _cross(a, b, c) * area > 0 else 180 + turn
        if interior < 25 - 1e-6 or 160 + 1e-6 < interior < 200 - 1e-6:
            raise ValueError(f"{shape.id} has a corner that is not clear")


def _extent(pts: Sequence[Point]) -> float:
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    return max(max(xs) - min(xs), max(ys) - min(ys)) or 1.0


def transform(
    points: Sequence[Sequence[float]], *, rotate: float = 0, scale: float = 1, flip: bool = False
) -> list[Point]:
    """Points flipped left to right, turned by `rotate` degrees and scaled about the origin."""
    a = math.radians(rotate)
    out: list[Point] = []
    for x, y in ((float(p[0]), float(p[1])) for p in points):
        x = -x if flip else x
        out.append((scale * (x * math.cos(a) - y * math.sin(a)), scale * (x * math.sin(a) + y * math.cos(a))))
    return out


def side_count(shape: ShapeSpec) -> int | None:
    """Sides of a polygon, sticks of a stick figure; a curve has none."""
    if shape.points is not None:
        return len(corners(shape.points))
    return None if shape.segments is None else len(shape.segments)


def classify(shape: ShapeSpec, names: Sequence[str]) -> str | None:
    """The name from `names` the shape is joined to. A square is a rectangle only when squares have no name of their own."""
    if shape.form is not None:
        return "circle" if shape.form == "circle" and "circle" in names else None
    if shape.points is None:
        return None
    pts = corners(shape.points)
    if len(pts) == 3:
        return "triangle" if "triangle" in names else None
    if len(pts) != 4 or any(abs(_turn(pts[i - 1], pts[i], pts[(i + 1) % 4]) - 90) > 5 for i in range(4)):
        return None
    sides = [math.dist(pts[i], pts[(i + 1) % 4]) for i in range(4)]
    if max(sides) <= min(sides) * 1.05 and "square" in names:
        return "square"
    return "rectangle" if "rectangle" in names else None


def _centred(points: Sequence[Sequence[float]]) -> list[Point]:
    pts = corners(points)
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    cx, cy = (max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2
    return [(x - cx, y - cy) for x, y in pts]


def _same_points(a: Sequence[Point], b: Sequence[Point], tolerance: float) -> bool:
    return len(a) == len(b) and all(any(math.dist(p, q) <= tolerance for q in b) for p in a)


def _same_figure(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> bool:
    """The same polygon up to where it is."""
    first, second = _centred(a), _centred(b)
    return _same_points(first, second, _extent(second) * 0.02)


def _unit_figure(points: Sequence[Sequence[float]]) -> list[Point]:
    pts = _centred(points)
    k = 1 / _extent(pts)
    return [(x * k, y * k) for x, y in pts]


def _shown(shape: ShapeSpec) -> list[Point]:
    """A polygon's points as turned and flipped on screen."""
    return transform(cast("Sequence[Point]", shape.points), rotate=shape.rotate, flip=shape.flip)


def _appearance_differs(a: ShapeSpec, b: ShapeSpec) -> bool:
    """A change of form, orientation or size that can be seen."""
    if a.form != b.form or abs(a.size - b.size) > 1:
        return True
    if a.form is not None:
        period = {"circle": 1, "ellipse": 180, "semicircle": 360}[a.form]
        return period > 1 and (a.rotate - b.rotate) % period != 0
    drawn: list[list[Point]] = []
    for s in (a, b):
        pts = _centred(transform(cast("Sequence[Point]", s.points), rotate=s.rotate, flip=s.flip))
        k = s.size / _extent(pts)
        drawn.append([(x * k, y * k) for x, y in pts])
    return not _same_points(drawn[0], drawn[1], 3.0)


def _reflect(p: Point, axis: Sequence[Sequence[float]]) -> Point:
    (ax, ay), (bx, by) = (float(axis[0][0]), float(axis[0][1])), (float(axis[1][0]), float(axis[1][1]))
    dx, dy = bx - ax, by - ay
    t = ((p[0] - ax) * dx + (p[1] - ay) * dy) / (dx * dx + dy * dy)
    return 2 * (ax + t * dx) - p[0], 2 * (ay + t * dy) - p[1]


def _is_axis(points: Sequence[Sequence[float]], axis: Sequence[Sequence[float]]) -> bool:
    if math.dist((axis[0][0], axis[0][1]), (axis[1][0], axis[1][1])) < 1e-6:
        return False
    pts = corners(points)
    return _same_points([_reflect(p, axis) for p in pts], pts, _extent(pts) * 0.02)


def _fold_ok(shape: ShapeSpec, axes: Sequence[Sequence[Sequence[float]]], fold: tuple[Point, Point]) -> bool:
    """Within 10 degrees of a true axis, and within 5% of the shape's width of it at the fold's middle."""
    pts = corners(cast("Sequence[Point]", shape.points))
    width = _extent(pts)
    (ax, ay), (bx, by) = fold
    if math.dist((ax, ay), (bx, by)) < width * 0.2:
        return False
    middle = ((ax + bx) / 2, (ay + by) / 2)
    angle = math.degrees(math.atan2(by - ay, bx - ax))
    for axis in axes:
        other = math.degrees(math.atan2(axis[1][1] - axis[0][1], axis[1][0] - axis[0][0]))
        if abs(math.remainder(angle - other, 180)) > 10 + 1e-6:
            continue
        if math.dist(middle, _reflect(middle, axis)) / 2 <= width * 0.05 + 1e-6:
            return True
    return False


def _stick_answer(q: ShapeAttributesParams) -> list[str]:
    counts = {s.id: side_count(s) for s in q.shapes}
    if any(v is None for v in counts.values()):
        return []
    first = cast("int", counts[q.shapes[0].id])
    return [
        s.id
        for s in q.shapes[1:]
        if (cast("int", counts[s.id]) >= first if q.op == "ge" else cast("int", counts[s.id]) <= first)
    ]


Cell = tuple[int, int, str]


def _triangles(grid: tuple[int, int], sizes: Sequence[int]) -> list[frozenset[Cell]]:
    """Every equilateral triangle of the given sides on a skew lattice of `grid` rhombi, pointing up or down."""
    found: list[frozenset[Cell]] = []
    for s in sizes:
        for a in range(grid[0] - s + 1):
            for b in range(grid[1] - s + 1):
                up = {(a + i, b + j, "up") for i in range(s) for j in range(s) if i + j <= s - 1}
                up |= {(a + i, b + j, "down") for i in range(s) for j in range(s) if i + j <= s - 2}
                down = {(a + i, b + j, "down") for i in range(s) for j in range(s) if i + j >= s - 1}
                down |= {(a + i, b + j, "up") for i in range(s) for j in range(s) if i + j >= s}
                found += [frozenset(up), frozenset(down)]
    return list(dict.fromkeys(found))  # a size listed twice adds no new position


def _figure_triangles(side: int) -> list[frozenset[tuple[int, int]]]:
    """Every up or down triangle of side 2 or more inside one triangle of `side`, as its unit cells `(row, i)`: in a
    row, even `i` point up and odd point down."""

    def lies(r: int, c: int) -> bool:
        return 0 <= c <= r <= side

    def centre(r: int, i: int) -> tuple[float, float]:
        c = i // 2
        corners = ((r, c), (r + 1, c), (r + 1, c + 1)) if i % 2 == 0 else ((r, c), (r, c + 1), (r + 1, c + 1))
        return sum(y for y, _ in corners) / 3, sum(x for _, x in corners) / 3

    cells = {(r, i): centre(r, i) for r in range(side) for i in range(2 * r + 1)}
    found: list[frozenset[tuple[int, int]]] = []
    for s in range(2, side + 1):
        for r in range(side + 1):
            for c in range(r + 1):
                # Up: apex at (r, c), base s rows down. In (row, column) terms: column >= c, row - column >= r - c,
                # row <= r + s. Down: top edge at row r, point s rows down.
                if lies(r + s, c) and lies(r + s, c + s):
                    inside = {k for k, (y, x) in cells.items() if x > c and y - x > r - c and y < r + s}
                    found.append(frozenset(inside))
                if lies(r, c + s) and lies(r + s, c + s):
                    inside = {k for k, (y, x) in cells.items() if y > r and x < c + s and y - x < r - c}
                    found.append(frozenset(inside))
    return list(dict.fromkeys(found))


def _targets(q: ShapeAttributesParams) -> list[frozenset[Any]]:
    if q.figure == "triangle":
        return cast("list[frozenset[Any]]", _figure_triangles(q.side))
    return cast("list[frozenset[Any]]", _triangles(q.grid, q.triangle_sides))


def _square_at(grid: tuple[int, int], n: int, at: int = 0) -> list[list[int]]:
    return [[at, at], [at + n, at], [at + n, at + n], [at, at + n]]


def _originals(q: ShapeAttributesParams) -> set[tuple[int, int]]:
    """The cells the shapes to copy stand in; none where they are shown beside the grid."""
    return {cell for cells in q.copies.values() for cell in cells} if q.reference == "in_grid" else set()


def _free_copy(q: ShapeAttributesParams) -> list[list[Any]]:
    """One translation of each colour's shape that overlaps nothing; `ValueError` if none is found. Placement is
    first-fit, tried in every order of the (at most four) colours."""
    for order in itertools.permutations(q.copies):
        taken = _originals(q)
        out: list[list[Any]] = []
        for colour in order:
            cells = q.copies[colour]
            x0, y0 = min(c for c, _ in cells), min(r for _, r in cells)
            moves = (
                {(c - x0 + dx, r - y0 + dy) for c, r in cells} for dy in range(q.grid[1]) for dx in range(q.grid[0])
            )
            free = (m for m in moves if not m & taken and all(c < q.grid[0] and r < q.grid[1] for c, r in m))
            moved = next(free, None)
            if moved is None:
                break
            taken |= moved
            out += [[c, r, colour] for c, r in sorted(moved)]
        else:
            return out
    raise ValueError("the grid has no room for the copies")


def example_shape_attributes(q: ShapeAttributesParams) -> dict[str, Any]:
    """The canonical correct response."""
    match q.task:
        case "count_sides":
            counts = {s.id: cast("int", side_count(s)) for s in q.shapes}
            out: dict[str, Any] = {}
            if "sides" in q.ask:
                out["sides"] = counts
            if "vertices" in q.ask:
                out["vertices"] = counts
            if "total" in q.ask:
                out["total"] = sum(counts.values())
            if "signs" in q.ask:
                values = list(counts.values())
                out["signs"] = ["<" if a < b else ">" if a > b else "=" for a, b in itertools.pairwise(values)]
            return out
        case "colour_by_class":
            by_count = {v: k for k, v in q.key.items()}
            return {
                "colours": {
                    s.id: by_count[cast("int", side_count(s))]
                    for s in q.shapes
                    if s.points is not None and side_count(s) in by_count
                }
            }
        case "match_name":
            joins = [[classify(s, q.names), s.id] for s in q.shapes]
            return {"joins": [j for j in joins if j[0] is not None]}
        case "count_sticks":
            return {"selected": _stick_answer(q)}
        case "differs":
            return {"selected": [b for a, b in q.pairs if _appearance_differs(q.shape(a), q.shape(b))]}
        case "layer_count":
            return {"count": sum(h > 0 for row in q.heights for h in row)}
        case "mirror":
            return {"choice": next(o.id for o in q.options if o.correct)}
        case "symmetry":
            circled = [s.id for s in q.shapes if s.id in q.axes]
            return {"circled": circled, "fold": {i: [list(p) for p in q.axes[i][0]] for i in circled}}
        case "construct":
            if q.constraint == "squares":
                sizes = list(range(1, q.min_distinct + 1))
                return {"squares": [_square_at(q.grid, n) for n in sizes], "areas": [n * n for n in sizes]}
            if q.constraint == "triangle":
                found = _targets(q)[: q.positions]
                shapes = [[list(c) for c in sorted(t)] for t in found]
                return {"cells": shapes[0]} if q.positions == 1 else {"triangles": shapes}
            if q.constraint == "copies":
                return {"cells": _free_copy(q)}
            return {
                "square": [[30, 50], [70, 50], [70, 90], [30, 90]],
                "triangle": [[30, 50], [70, 50], [50, 25]],
                "windows": [[[35, 55], [45, 55], [45, 65], [35, 65]]],
                "door": [[52, 68], [62, 68], [62, 90], [52, 90]],
            }


def _points(value: object, length: int) -> list[Point] | None:
    items = as_list(value, length)
    if items is None or len(items) != length:
        return None
    out: list[Point] = []
    for item in items:
        pair = as_list(item, 2)
        if pair is None or len(pair) != 2:
            return None
        numbers = [v for v in pair if isinstance(v, (int, float)) and not isinstance(v, bool) and -1e4 <= v <= 1e4]
        if len(numbers) != 2:
            return None
        out.append((float(numbers[0]), float(numbers[1])))
    return out


def _box(pts: Sequence[Point]) -> tuple[float, float, float, float]:
    return min(p[0] for p in pts), min(p[1] for p in pts), max(p[0] for p in pts), max(p[1] for p in pts)


def _axis_rect(pts: Sequence[Point], tolerance: float) -> bool:
    """Four points that are the corners of an upright rectangle."""
    x0, y0, x1, y1 = _box(pts)
    if x1 - x0 <= tolerance or y1 - y0 <= tolerance:
        return False
    return all(any(math.dist(p, c) <= tolerance for p in pts) for c in ((x0, y0), (x1, y0), (x1, y1), (x0, y1)))


def _house(response: Mapping[str, object]) -> Verdict:
    square, roof = _points(response.get("square"), 4), _points(response.get("triangle"), 3)
    raw = as_list(response.get("windows"), 8)
    door = _points(response.get("door"), 4)
    if square is None or roof is None or raw is None or door is None:
        return BAD
    windows = [_points(w, 4) for w in raw]
    if any(w is None for w in windows):
        return BAD
    x0, y0, x1, y1 = _box(square)
    body = _axis_rect(square, 10) and abs((x1 - x0) - (y1 - y0)) <= 10
    shared = all(any(math.dist(p, c) <= 10 for p in roof) for c in ((x0, y0), (x1, y0)))
    apex = min(p[1] for p in roof) < y0 - 10

    def inside(pts: Sequence[Point]) -> bool:
        a, b, c, d = _box(pts)
        return a >= x0 - 5 and b >= y0 - 5 and c <= x1 + 5 and d <= y1 + 5

    def square_window(pts: Sequence[Point]) -> bool:
        a, b, c, d = _box(pts)
        return _axis_rect(pts, 5) and abs((c - a) - (d - b)) <= 3 and inside(pts)

    a, b, c, d = _box(door)
    oblong = max(c - a, d - b) >= 1.1 * min(c - a, d - b)
    parts = {
        "no_square": body,
        "roof_not_on_square": shared and apex,
        "no_window": any(square_window(cast("list[Point]", w)) for w in windows),
        "no_door": _axis_rect(door, 5) and oblong and inside(door),
    }
    failed = [name for name, ok in parts.items() if not ok]
    return Verdict(True, 1.0) if not failed else Verdict(False, 1 - len(failed) / 4, failed[0])


def _construct(q: ShapeAttributesParams, response: Mapping[str, object]) -> Verdict:
    ok = Verdict(True, 1.0)
    cols, rows = q.grid
    if q.constraint == "house":
        return _house(response)
    if q.constraint == "squares":
        raw, areas = as_list(response.get("squares"), 30), as_list(response.get("areas"), 30)
        if raw is None or areas is None or len(areas) != len(raw):
            return BAD
        sizes: list[int] = []
        counted = 0
        for item, area in zip(raw, areas, strict=True):
            pts = _points(item, 4)
            number = as_int(area, 0, 10_000)
            if pts is None or number is None:
                return BAD
            x0, y0, x1, y1 = _box(pts)
            on_grid = all(x == int(x) and y == int(y) and 0 <= x <= cols and 0 <= y <= rows for x, y in pts)
            if not on_grid or not _axis_rect(pts, 0.01) or x1 - x0 != y1 - y0:
                return Verdict(False, 0.0, "not_a_square")
            sizes.append(int(x1 - x0))
            counted += number == int(x1 - x0) ** 2
        if len(set(sizes)) < q.min_distinct:
            return Verdict(False, len(set(sizes)) / q.min_distinct, "too_few_sizes")
        return ok if counted == len(sizes) else Verdict(False, counted / len(sizes), "wrong_unit_count")
    if q.constraint == "triangle":
        raw = [response.get("cells")] if q.positions == 1 else as_list(response.get("triangles"), 8)
        if raw is None:
            return BAD
        allowed = set(_targets(q))
        found: list[frozenset[Any]] = []
        for item in raw:
            cells = as_list(item, 40)
            if cells is None:
                return BAD
            shape: set[Any] = set()
            for cell in cells:
                if q.figure == "triangle":
                    place = as_list(cell, 2)
                    if place is None or len(place) != 2:
                        return BAD
                    r, i = as_int(place[0], 0, q.side - 1), as_int(place[1], 0, 2 * q.side)
                    if r is None or i is None or (r, i) in shape:
                        return BAD
                    shape.add((r, i))
                    continue
                parts = as_list(cell, 3)
                if parts is None or len(parts) != 3:
                    return BAD
                c, r, way = as_int(parts[0], 0, cols), as_int(parts[1], 0, rows), parts[2]
                if c is None or r is None or way not in ("up", "down") or (c, r, way) in shape:
                    return BAD
                shape.add((c, r, cast("str", way)))
            found.append(frozenset(shape))
        good = {t for t in found if t in allowed}
        if len(good) >= q.positions and len(good) == len(found):
            return ok
        reason = "not_a_triangle" if len(good) < len(set(found)) else "too_few_positions"
        return Verdict(False, min(1.0, len(good) / q.positions), reason)
    raw = as_list(response.get("cells"), 200)
    if raw is None:
        return BAD
    placed: dict[str, set[tuple[int, int]]] = {}
    taken = _originals(q)
    for item in raw:
        parts = as_list(item, 3)
        if parts is None or len(parts) != 3:
            return BAD
        c, r, colour = as_int(parts[0], 0, cols - 1), as_int(parts[1], 0, rows - 1), parts[2]
        if c is None or r is None or not isinstance(colour, str) or colour not in q.copies:
            return BAD
        if (c, r) in taken:
            return Verdict(False, 0.0, "overlap")
        taken.add((c, r))
        placed.setdefault(colour, set()).add((c, r))

    def normal(cells: Sequence[tuple[int, int]] | set[tuple[int, int]]) -> set[tuple[int, int]]:
        if not cells:
            return set()
        x0, y0 = min(c for c, _ in cells), min(r for _, r in cells)
        return {(c - x0, r - y0) for c, r in cells}

    hits = sum(normal(placed.get(colour, set())) == normal(cells) for colour, cells in q.copies.items())
    return ok if hits == len(q.copies) else Verdict(False, hits / len(q.copies), "not_a_copy")


def check_shape_attributes(q: ShapeAttributesParams, response: Mapping[str, object]) -> Verdict:
    """Judge an untrusted response."""
    ids = [s.id for s in q.shapes]
    ok = Verdict(True, 1.0)
    match q.task:
        case "count_sides":
            want = example_shape_attributes(q)
            marks: list[bool] = []
            for part in q.ask:
                if part in ("sides", "vertices"):
                    got = as_map(response.get(part), 20)
                    if got is None or set(got) != set(ids) or any(as_int(v, 0, 100) is None for v in got.values()):
                        return BAD
                    marks += [got[i] == want[part][i] for i in ids]
                elif part == "total":
                    total = as_int(response.get("total"), 0, 1000)
                    if total is None:
                        return BAD
                    marks.append(total == want["total"])
                else:
                    signs = as_list(response.get("signs"), 20)
                    if (
                        signs is None
                        or len(signs) != len(want["signs"])
                        or not all(s in ("<", ">", "=") for s in signs)
                    ):
                        return BAD
                    marks += [a == b for a, b in zip(signs, want["signs"], strict=True)]
            return ok if all(marks) else Verdict(False, sum(marks) / len(marks), "miscounted")
        case "colour_by_class":
            colours = as_map(response.get("colours"), 20)
            if (
                colours is None
                or not set(colours) <= set(ids)
                or not all(isinstance(c, str) and c in q.key for c in colours.values())
            ):
                return BAD
            want_colours = cast("dict[str, str]", example_shape_attributes(q)["colours"])
            hits = sum(colours.get(i) == want_colours.get(i) for i in ids)
            if hits == len(ids):
                return ok
            curved = any(q.shape(i).form is not None for i in colours)
            return Verdict(False, hits / len(ids), "curve_coloured" if curved else "wrong_colour")
        case "match_name":
            joins = string_pairs(response.get("joins"), list(q.names), ids)
            if joins is None or len(set(joins)) != len(joins):
                return BAD
            right = {(n, i) for n, i in example_shape_attributes(q)["joins"]}
            got_joins = set(joins)
            if got_joins == right:
                return ok
            score = len(got_joins & right) / len(got_joins | right)
            return Verdict(False, score, "missing" if got_joins < right else "wrong_join")
        case "count_sticks" | "differs":
            known = ids[1:] if q.task == "count_sticks" else [b for _, b in q.pairs]
            chosen = distinct_strings(response.get("selected"), known)
            if chosen is None:
                return BAD
            want_ids = set(cast("list[str]", example_shape_attributes(q)["selected"]))
            got_ids = set(chosen)
            if got_ids == want_ids:
                return ok
            union = got_ids | want_ids
            score = len(got_ids & want_ids) / len(union)
            return Verdict(False, score, "missing" if got_ids < want_ids else "extra")
        case "layer_count":
            count = as_int(response.get("count"), 0, 1000)
            if count is None:
                return BAD
            want_count = cast("int", example_shape_attributes(q)["count"])
            if count == want_count:
                return ok
            all_cubes = sum(h for row in q.heights for h in row)
            return Verdict(False, 0.0, "counted_every_cube" if count == all_cubes else "wrong_value")
        case "mirror":
            choice = response.get("choice")
            if not isinstance(choice, str) or choice not in [o.id for o in q.options]:
                return BAD
            if choice == example_shape_attributes(q)["choice"]:
                return ok
            picked = next(o for o in q.options if o.id == choice)
            original = _shown(q.shapes[0])
            same = _same_figure(_unit_figure(picked.points), _unit_figure(original))
            return Verdict(False, 0.0, "not_flipped" if same else "wrong_choice")
        case "symmetry":
            circled = distinct_strings(response.get("circled"), ids)
            folds = as_map(response.get("fold"), 20)
            if circled is None or folds is None or not set(folds) <= set(ids):
                return BAD
            lines: dict[str, tuple[Point, Point]] = {}
            for i, value in folds.items():
                line = _points(value, 2)
                if line is None:
                    return BAD
                lines[i] = (line[0], line[1])
            want_set = set(q.axes)
            got_set = set(circled)
            folded = sum(
                i in lines and _fold_ok(q.shape(i), q.axes[i], lines[i]) for i in got_set & want_set
            )  # fmt: skip
            circle_ok = got_set == want_set
            if circle_ok and folded == len(want_set):
                return ok
            score = (len(got_set & want_set) / len(got_set | want_set) + folded / len(want_set)) / 2
            return Verdict(False, score, "wrong_fold" if circle_ok else "wrong_shapes")
        case "construct":
            return _construct(q, response)


# ------------------------------------------------------------ generate


def _regular(n: int, radius: float = 70) -> list[Point]:
    return [
        (round(radius * math.cos(math.tau * i / n), 2), round(radius * math.sin(math.tau * i / n), 2)) for i in range(n)
    ]


# Irregular outlines with clear corners, three to six sides.
_IRREGULAR: tuple[tuple[Point, ...], ...] = (
    ((0, 0), (120, 0), (30, 90)),
    ((0, 0), (140, 0), (140, 70), (0, 70)),
    ((0, 0), (90, 0), (90, 90), (0, 90)),
    ((30, 0), (140, 0), (110, 80), (0, 80)),
    ((0, 40), (60, 0), (120, 40), (120, 120), (0, 120)),
    ((0, 0), (140, 0), (140, 60), (70, 60), (70, 130), (0, 130)),
)
# Asymmetric, so a reflection is visibly not the shape itself nor any turn of it.
_LOPSIDED: tuple[tuple[Point, ...], ...] = (
    ((0, 0), (50, 0), (50, 90), (120, 90), (120, 140), (0, 140)),
    ((0, 0), (110, 0), (40, 130)),
    ((0, 30), (70, 0), (150, 100), (0, 100)),
)


def _polygon(rng: random.Random, shape_id: str) -> dict[str, Any]:
    points = _regular(rng.randint(3, 8)) if rng.random() < 0.6 else list(rng.choice(_IRREGULAR))
    return {
        "id": shape_id,
        "points": points,
        "rotate": rng.randrange(0, 360, 5),
        "flip": rng.random() < 0.5,
        "size": rng.choice((140, 170, 200)),
    }


def generate_shape_attributes(rng: random.Random, task: Task | None = None) -> ShapeAttributesParams:
    """Make up a question from the shape library."""
    task = task or rng.choice(TASKS)
    ids = [f"s{i + 1}" for i in range(4)]
    data: dict[str, Any] = {"task": task}
    if task == "count_sides":
        data |= {
            "shapes": [_polygon(rng, i) for i in ids[: rng.randint(2, 3)]],
            "ask": rng.choice((["sides"], ["sides", "vertices"], ["sides", "total"], ["sides", "signs"])),
        }
    elif task in ("colour_by_class", "match_name"):
        shapes: list[dict[str, Any]] = [
            {"id": "s1", "points": _regular(3)},
            {"id": "s2", "points": list(_IRREGULAR[2])},
            {"id": "s3", "form": "circle"},
            _polygon(rng, "s4"),
        ]
        for s in shapes:
            s["rotate"] = rng.randrange(0, 360, 5)
        rng.shuffle(shapes)
        data["shapes"] = shapes
        if task == "colour_by_class":
            data["key"] = {"red": 3, "blue": 4}
    elif task == "count_sticks":
        square = [[(0, 0), (80, 0)], [(80, 0), (80, 80)], [(80, 80), (0, 80)], [(0, 80), (0, 0)]]
        figures = {
            "plus": [[(40, 0), (40, 80)], [(0, 40), (80, 40)]],
            "triangle": [[(0, 80), (80, 80)], [(80, 80), (40, 0)], [(40, 0), (0, 80)]],
            "diag": [*square, [(0, 0), (80, 80)]],
            "cross": [*square, [(0, 0), (80, 80)], [(80, 0), (0, 80)]],
        }
        names = rng.sample(sorted(figures), 3)
        data["op"] = rng.choice(("ge", "le"))
        # The relation must be met by something.
        meets = ("diag", "cross") if data["op"] == "ge" else ("plus", "triangle")
        if not set(names) & set(meets):
            names[0] = rng.choice(meets)
        data["shapes"] = [{"id": "first", "segments": square}] + [{"id": n, "segments": figures[n]} for n in names]
    elif task == "differs":
        shapes: list[dict[str, Any]] = []
        pairs: list[list[str]] = []
        changed = rng.sample(range(3), rng.randint(1, 3))
        for k in range(3):
            base: dict[str, Any] = {
                "points": [(0, 0), (130, 0), (30, 100)],
                "rotate": rng.randrange(0, 360, 45),
                "size": 160,
            }
            other = dict(base)
            if k in changed:
                change = rng.choice(("rotate", "size", "points"))
                other[change] = {
                    "rotate": (base["rotate"] + rng.choice((45, 90, 180))) % 360,
                    "size": 110,
                    "points": _regular(4),
                }[change]
            shapes += [{"id": f"a{k + 1}", **base}, {"id": f"b{k + 1}", **other}]
            pairs.append([f"a{k + 1}", f"b{k + 1}"])
        data |= {"shapes": shapes, "pairs": pairs}
    elif task == "layer_count":
        rows, cols = rng.randint(2, 3), rng.randint(2, 4)
        data["heights"] = [[rng.randint(1, 3) for _ in range(cols)] for _ in range(rows)]
    elif task == "mirror":
        original = list(rng.choice(_LOPSIDED))
        reflected = transform(original, flip=True)
        detail = [*reflected]
        x, y = detail[0]
        detail[0] = (x - 35, y)
        rows = [
            (reflected, True),
            (original, False),
            (transform(original, rotate=rng.choice((90, 180, 270))), False),
            (detail, False),
        ]
        rng.shuffle(rows)
        data |= {
            "shapes": [{"id": "s1", "points": original}],
            "options": [
                {"id": f"o{i + 1}", "points": [(round(x, 2), round(y, 2)) for x, y in pts], "correct": good}
                for i, (pts, good) in enumerate(rows)
            ],
        }
    elif task == "symmetry":
        isosceles = [(0, 100), (100, 100), (50, 0)]
        kite = [(50, 0), (100, 45), (50, 140), (0, 45)]
        house = [(0, 50), (50, 0), (100, 50), (100, 130), (0, 130)]
        picked = rng.sample((("iso", isosceles), ("kite", kite), ("home", house)), 2)
        shapes = list[dict[str, Any]]({"id": name, "points": pts} for name, pts in picked)
        shapes += [{"id": "odd", "points": list(_LOPSIDED[rng.randrange(3)])}]
        rng.shuffle(shapes)
        data |= {"shapes": shapes, "axes": {name: [[[50, 0], [50, 140]]] for name, _ in picked}}
    else:
        constraint = rng.choice(("squares", "triangle", "copies", "house"))
        data["constraint"] = constraint
        if constraint == "squares":
            data |= {"grid": [rng.randint(4, 6)] * 2, "min_distinct": 3}
        elif constraint == "triangle":
            data |= {"grid": [4, 4], "positions": rng.randint(1, 4)}
        elif constraint == "copies":
            data |= {
                "grid": [8, 8],
                "copies": {"red": [(0, 0), (1, 0), (0, 1)], "blue": [(4, 0), (4, 1), (4, 2), (5, 2)]},
            }
    return ShapeAttributesParams.model_validate(data)


_PROMPTS: dict[str, str] = {
    "count_sides": "Trace round each shape and count.",
    "colour_by_class": "Colour the shapes by how many sides they have.",
    "match_name": "Join each shape to its name.",
    "differs": "Which shapes on the bottom are different from the one above?",
    "layer_count": "How many cubes are on the bottom layer?",
    "mirror": "Which one is the mirror picture?",
    "symmetry": "Circle the shapes that fold onto themselves. Draw the fold line on each.",
    "squares": "Draw squares of different sizes. How many small squares are in each?",
    "triangle": "Shade small triangles to make a bigger triangle.",
    "copies": "Copy each shape somewhere else on the grid, in the same colour.",
    "house": "Draw a house: a square, a triangle roof, a square window and a long door.",
}


def _prompt(q: ShapeAttributesParams) -> str:
    if q.task == "count_sticks":
        word = "as many sticks as, or more than," if q.op == "ge" else "as many sticks as, or fewer than,"
        return f"Which pictures use {word} the first one?"
    if q.task == "colour_by_class":
        key = ", ".join(f"{colour} for {n} sides" for colour, n in q.key.items())
        return f"Colour: {key}."
    if q.task == "construct":
        text = _PROMPTS[cast("str", q.constraint)]
        if q.constraint == "squares":
            return f"{text} Make at least {q.min_distinct} sizes."
        if q.constraint == "triangle" and q.positions > 1:
            return f"{text} Do it in {q.positions} different places."
        return text
    return _PROMPTS[q.task]


def _figure(
    shape_id: str, spec: ShapeSpec | Option, number: int, common: tuple[float, float] | None = None
) -> dict[str, Any]:
    """One shape as a one-thing scene (200 by 200), so strata-react draws it with `PictureScene`."""
    nodes: list[dict[str, Any]] = []
    # `common` is (scale, turned shrink) shared by a whole task, so that sizes can be compared between tiles.
    size = 140.0
    if isinstance(spec, ShapeSpec):
        size = min(180.0, spec.size * 0.9) if common is None else spec.size * common[0]
    rotate = spec.rotate if isinstance(spec, ShapeSpec) else 0
    flip = spec.flip if isinstance(spec, ShapeSpec) else False
    if isinstance(spec, ShapeSpec) and spec.segments is not None:
        xs = [p[0] for s in spec.segments for p in s]
        ys = [p[1] for s in spec.segments for p in s]
        k = 160 / (max(max(xs) - min(xs), max(ys) - min(ys)) or 1)
        ox, oy = 100 - k * (max(xs) + min(xs)) / 2, 100 - k * (max(ys) + min(ys)) / 2
        for i, (a, b) in enumerate(spec.segments):
            start = [round(ox + k * a[0], 1), round(oy + k * a[1], 1)]
            end = [round(ox + k * b[0], 1), round(oy + k * b[1], 1)]
            middle = ((start[0] + end[0]) / 2, (start[1] + end[1]) / 2)
            nodes.append({"id": f"stick-{i + 1}", "type": "line", "at": middle, "props": {"from": start, "to": end}})
    else:
        form = spec.form if isinstance(spec, ShapeSpec) else None
        props: dict[str, Any] = {"form": form or "polygon"}
        if form is None:
            props["points"] = [list(p) for p in cast("Sequence[Point]", spec.points)]
        # A turned shape's box grows; shrink so it stays inside the tile.
        shrink = common[1] if common is not None else 0.75 if rotate % 90 else 1.0
        nodes.append(
            {
                "id": "shape",
                "type": "shape",
                "at": (100, 100),
                "size": round(size * shrink, 1),
                "rotate": rotate,
                "flip": flip,
                "props": props,
            }
        )
    scene = Scene.model_validate({"viewBox": (200, 200), "nodes": nodes})
    return {"id": shape_id, "alt": f"Picture {number}", "scene": scene.to_dict()}


def _cubes(heights: Sequence[Sequence[int]]) -> dict[str, Any]:
    node = {
        "id": "cubes",
        "type": "cubes",
        "at": (300, 250),
        "size": 400,
        "props": {"heights": [list(r) for r in heights]},
    }
    return Scene.model_validate({"viewBox": (600, 500), "nodes": [node]}).to_dict()


class ShapeAttributesGeneratorParams(PooledParams):
    model_config = ConfigDict(extra="forbid", frozen=True)

    task: Task | None = None
    spec: ShapeAttributesParams | None = None


class ShapeAttributesGenerator(PictureFamily[ShapeAttributesParams]):
    """Native generator for `strata.maths.shape_attributes@1`."""

    ref = "strata.maths.shape_attributes"
    question_model = ShapeAttributesParams
    params_model = ShapeAttributesGeneratorParams

    def question(self, params: BaseModel, rng: random.Random) -> ShapeAttributesParams:
        p = cast("ShapeAttributesGeneratorParams", params)
        return p.spec or generate_shape_attributes(rng, p.task)

    def stimulus(self, q: ShapeAttributesParams, rng: random.Random) -> dict[str, Any]:
        del rng
        common = None
        if q.task == "differs":
            turned = any(s.rotate % 90 for s in q.shapes)
            common = (min(0.9, 180 / max(s.size for s in q.shapes)), 0.75 if turned else 1.0)
        shapes = [_figure(s.id, s, i + 1, common) for i, s in enumerate(q.shapes)]
        points = {
            s.id: [list(p) for p in cast("Sequence[Point]", s.points)]
            for s in q.shapes
            if q.task == "symmetry" and s.points is not None
        }
        return {
            "kind": "shape_attributes",
            "task": q.task,
            "prompt": _prompt(q),
            "shapes": shapes,
            "ask": list(q.ask) if q.task == "count_sides" else [],
            "colours": list(q.key),
            "names": list(q.names) if q.task == "match_name" else [],
            "pairs": [list(p) for p in q.pairs],
            "constraint": q.constraint,
            "grid": list(q.grid),
            "positions": q.positions,
            "figure": q.figure,
            "side": q.side,
            "reference": q.reference,
            "copies": {k: [list(c) for c in v] for k, v in q.copies.items()},
            # The solid to count, as a scene.
            "scene": _cubes(q.heights) if q.task == "layer_count" else None,
            "options": [_figure(o.id, o, i + 1) for i, o in enumerate(q.options)],
            # Outlines in their own coordinates, to draw a fold line on.
            "outlines": points,
        }

    def example(self, q: ShapeAttributesParams) -> dict[str, Any]:
        return example_shape_attributes(q)

    def judge(self, q: ShapeAttributesParams, response: Mapping[str, object]) -> Verdict:
        return check_shape_attributes(q, response)

    def traps(self, q: ShapeAttributesParams) -> list[tuple[dict[str, Any], str]]:
        want = example_shape_attributes(q)
        if q.task == "layer_count":
            all_cubes = sum(h for row in q.heights for h in row)
            return [] if all_cubes == want["count"] else [({"count": all_cubes}, "counted_every_cube")]
        if q.task == "colour_by_class":
            curved = [s.id for s in q.shapes if s.form is not None]
            if curved:
                colours = {**want["colours"], curved[0]: next(iter(q.key))}
                return [({"colours": colours}, "curve_coloured")]
        return []
