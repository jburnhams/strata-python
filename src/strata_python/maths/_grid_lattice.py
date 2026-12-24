"""The lattice `grid_work` draws on, and exact geometry over it.

Points are `[column, row]` from the top left. On a triangle lattice they are the two slanted axes of an isometric grid
(a unit step along either, and along `(-1, 1)`, is one edge), so copying and enlarging stay plain vector sums. Whole or
half coordinates keep every test exact with `Fraction`."""

from __future__ import annotations

import itertools
import math
from collections.abc import Iterable, Sequence
from fractions import Fraction
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from strata_python.maths._picture_family import as_list

__all__ = [
    "Cell",
    "Lattice",
    "Pt",
    "Raw",
    "RawSeg",
    "Seg",
    "area2",
    "atoms",
    "boundary",
    "cells_inside",
    "connected",
    "exact",
    "inside_loop",
    "length2",
    "loop",
    "merged",
    "normal_cells",
    "orientations",
    "read_cells",
    "read_point",
    "read_segments",
    "signature",
    "value_of",
]

Raw = tuple[float, float]  # a point as authored
RawSeg = tuple[Raw, Raw]
Pt = tuple[Fraction, Fraction]
Seg = tuple[Pt, Pt]
Cell = tuple[int, int]
MAX_SEGMENTS = 120
MAX_CELLS = 400


class Lattice(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["squares", "dots", "triangles"] = "squares"
    cols: int = Field(ge=1, le=40)
    rows: int = Field(ge=1, le=30)
    half: bool = False  # ends may sit half way between dots
    unit_label: str | None = Field(default=None, max_length=30)
    cm: float | None = Field(default=None, gt=0, le=10)

    def holds(self, p: Pt) -> bool:
        scale = 2 if self.half else 1
        return 0 <= p[0] <= self.cols and 0 <= p[1] <= self.rows and all((v * scale).denominator == 1 for v in p)


def exact(p: Raw) -> Pt:
    return (Fraction(p[0]).limit_denominator(1000), Fraction(p[1]).limit_denominator(1000))


def value_of(raw: object) -> Fraction | None:
    """A typed number: `12`, `1.5` or `3/4`."""
    if type(raw) not in (int, float, str) or len(str(raw)) > 16:
        return None
    try:
        return Fraction(str(raw).strip())
    except (ValueError, ZeroDivisionError):
        return None


def read_point(value: object, grid: Lattice) -> Pt | None:
    pair = as_list(value, 2)
    if pair is None or len(pair) != 2 or any(type(v) not in (int, float) for v in pair):
        return None
    x, y = (v if isinstance(v, (int, float)) else 0 for v in pair)
    if not (abs(x) <= 100 and abs(y) <= 100):  # also refuses NaN
        return None
    p = exact((x, y))
    return p if grid.holds(p) else None


def read_segments(value: object, grid: Lattice) -> list[Seg] | None:
    """Segments as `[[[x, y], [x, y]], ...]`; a segment of no length is dropped."""
    raw = as_list(value, MAX_SEGMENTS)
    if raw is None:
        return None
    out: list[Seg] = []
    for item in raw:
        ends = as_list(item, 2)
        if ends is None or len(ends) != 2:
            return None
        a, b = read_point(ends[0], grid), read_point(ends[1], grid)
        if a is None or b is None:
            return None
        if a != b:
            out.append((a, b))
    return out


def read_cells(value: object, grid: Lattice) -> set[Cell] | None:
    raw = as_list(value, MAX_CELLS)
    if raw is None:
        return None
    out: set[Cell] = set()
    for item in raw:
        pair = as_list(item, 2)
        if pair is None or len(pair) != 2:
            return None
        c, r = pair
        if not (type(c) is int and type(r) is int and 0 <= c < grid.cols and 0 <= r < grid.rows):
            return None
        out.add((c, r))
    return out


def _cross(o: Pt, a: Pt, b: Pt) -> Fraction:
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def length2(a: Pt, b: Pt, grid: Lattice) -> Fraction:
    dx, dy = b[0] - a[0], b[1] - a[1]
    return dx * dx + dy * dy + (dx * dy if grid.kind == "triangles" else 0)


def atoms(segments: Sequence[Seg]) -> set[frozenset[Pt]]:
    """The segments split wherever one meets another, so overlapping repeats become one."""
    out: set[frozenset[Pt]] = set()
    for a, b in segments:
        dx, dy = b[0] - a[0], b[1] - a[1]
        cuts = {Fraction(0), Fraction(1)}
        for c, d in segments:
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
        for s, t in itertools.pairwise(sorted(cuts)):
            out.add(frozenset(((a[0] + s * dx, a[1] + s * dy), (a[0] + t * dx, a[1] + t * dy))))
    return out


def merged(segments: Sequence[Seg]) -> frozenset[Seg]:
    """The drawing as its longest straight lines: the same however it was drawn in pieces."""
    lines: dict[tuple[Fraction | None, Fraction], list[tuple[Pt, Pt]]] = {}
    for one, other in segments:
        a, b = sorted((one, other))
        if a[0] == b[0]:
            key = (None, a[0])
        else:
            slope = (b[1] - a[1]) / (b[0] - a[0])
            key = (slope, a[1] - slope * a[0])
        lines.setdefault(key, []).append((a, b))
    out: set[Seg] = set()
    for found in lines.values():
        found.sort()
        start, end = found[0]
        for a, b in found[1:]:
            if a <= end:
                end = max(end, b)
            else:
                out.add((start, end))
                start, end = a, b
        out.add((start, end))
    return frozenset(out)


def area2(path: Sequence[Pt]) -> Fraction:
    return sum((a[0] * b[1] - b[0] * a[1] for a, b in zip(path, [*path[1:], path[0]], strict=True)), Fraction(0))


def loop(segments: Sequence[Seg]) -> list[Pt] | str:
    """The corners of the one closed figure the segments make, or why they make none."""
    near: dict[Pt, list[Pt]] = {}
    for edge in atoms(segments):
        a, b = sorted(edge)
        near.setdefault(a, []).append(b)
        near.setdefault(b, []).append(a)
    if not near or any(len(v) < 2 for v in near.values()):
        return "open"
    if any(len(v) > 2 for v in near.values()):
        return "crossing"
    start = min(near)
    path = [start, min(near[start])]
    while path[-1] != start:
        here, back = path[-1], path[-2]
        path.append(next(n for n in near[here] if n != back))
    path.pop()
    if len(path) != len(near):
        return "crossing"  # two loops
    return [b for i, b in enumerate(path) if _cross(path[i - 1], b, path[(i + 1) % len(path)])]


def inside_loop(p: tuple[float, float], path: Sequence[Pt]) -> bool:
    x, y = p
    found = False
    for a, b in zip(path, [*path[1:], path[0]], strict=True):
        x1, y1, x2, y2 = float(a[0]), float(a[1]), float(b[0]), float(b[1])
        if (y1 > y) != (y2 > y) and x < x1 + (x2 - x1) * (y - y1) / (y2 - y1):
            found = not found
    return found


def cells_inside(path: Sequence[Pt]) -> set[Cell]:
    xs, ys = [p[0] for p in path], [p[1] for p in path]
    return {
        (c, r)
        for c in range(math.floor(min(xs)), math.ceil(max(xs)))
        for r in range(math.floor(min(ys)), math.ceil(max(ys)))
        if inside_loop((c + 0.5, r + 0.5), path)
    }


def boundary(cells: Iterable[Cell]) -> list[Seg]:
    """The unit edges around a set of squares."""
    edges: set[tuple[Cell, Cell]] = set()
    for c, r in cells:
        for edge in (
            ((c, r), (c + 1, r)),
            ((c + 1, r), (c + 1, r + 1)),
            ((c, r + 1), (c + 1, r + 1)),
            ((c, r), (c, r + 1)),
        ):
            edges ^= {edge}
    return [(exact(a), exact(b)) for a, b in sorted(edges)]


def connected(cells: set[Cell]) -> bool:
    """One piece, joined along sides: squares that only touch at a corner are two."""
    if not cells:
        return False
    seen = {min(cells)}
    stack = [min(cells)]
    while stack:
        c, r = stack.pop()
        for n in ((c + 1, r), (c - 1, r), (c, r + 1), (c, r - 1)):
            if n in cells and n not in seen:
                seen.add(n)
                stack.append(n)
    return len(seen) == len(cells)


def normal_cells(cells: Iterable[Cell]) -> frozenset[Cell]:
    found = list(cells)
    x, y = min(c for c, _ in found), min(r for _, r in found)
    return frozenset((c - x, r - y) for c, r in found)


def orientations(cells: Iterable[Cell], turns: bool = True, flips: bool = True) -> list[frozenset[Cell]]:
    out: list[frozenset[Cell]] = []
    found = list(cells)
    for flip in (False, True) if flips else (False,):
        here = [(-c, r) for c, r in found] if flip else found
        for _ in range(4 if turns else 1):
            shape = normal_cells(here)
            if shape not in out:
                out.append(shape)
            here = [(-r, c) for c, r in here]
    return out


def signature(path: Sequence[Pt], grid: Lattice) -> tuple[tuple[Fraction, ...], ...]:
    """Equal for figures that are the same moved, turned or flipped."""
    found: list[tuple[tuple[Fraction, ...], ...]] = []
    skew = Fraction(1, 2) if grid.kind == "triangles" else Fraction(0)
    for flip in (False, True):
        poly = list(path)
        if flip:
            poly = [(-p[0] - (p[1] if grid.kind == "triangles" else 0), p[1]) for p in poly]
        if area2(poly) < 0:
            poly.reverse()
        sides = [(b[0] - a[0], b[1] - a[1]) for a, b in zip(poly, [*poly[1:], poly[0]], strict=True)]
        row = [
            (
                u[0] ** 2 + u[1] ** 2 + 2 * skew * u[0] * u[1],
                u[0] * v[0] + u[1] * v[1] + skew * (u[0] * v[1] + u[1] * v[0]),
                u[0] * v[1] - u[1] * v[0],
            )
            for u, v in zip(sides, [*sides[1:], sides[0]], strict=True)
        ]
        found += [tuple(row[i:] + row[:i]) for i in range(len(row))]
    return min(found)
