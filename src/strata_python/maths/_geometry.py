"""Small, bounded plane geometry for the drawing families (ruler, draw-and-cut, arrange-pieces, symmetry).

Everything is closed form or a loop over the vertices: no search, so hostile input costs only as much as its size,
which the callers cap."""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence

__all__ = [
    "Point",
    "area",
    "bbox",
    "ccw",
    "centroid",
    "corners",
    "inside",
    "is_simple",
    "overlap",
    "reflect",
    "segment_distance",
    "triangles",
]

Point = tuple[float, float]


def cross(o: Point, a: Point, b: Point) -> float:
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def _signed(poly: Sequence[Point]) -> float:
    return sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(poly, [*poly[1:], poly[0]], strict=True)) / 2


def area(poly: Sequence[Point]) -> float:
    return abs(_signed(poly)) if len(poly) > 2 else 0.0


def ccw(poly: Sequence[Point]) -> list[Point]:
    return list(poly) if _signed(poly) >= 0 else list(reversed(poly))


def centroid(poly: Sequence[Point]) -> Point:
    total = _signed(poly)
    if abs(total) < 1e-9:
        return (sum(p[0] for p in poly) / len(poly), sum(p[1] for p in poly) / len(poly))
    x = y = 0.0
    for a, b in zip(poly, [*poly[1:], poly[0]], strict=True):
        k = a[0] * b[1] - b[0] * a[1]
        x += (a[0] + b[0]) * k
        y += (a[1] + b[1]) * k
    return (x / (6 * total), y / (6 * total))


def bbox(points: Sequence[Point]) -> tuple[float, float, float, float]:
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    return min(xs), min(ys), max(xs), max(ys)


def segment_distance(p: Point, a: Point, b: Point) -> float:
    dx, dy = b[0] - a[0], b[1] - a[1]
    norm = dx * dx + dy * dy
    t = 0.0 if not norm else max(0.0, min(1.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / norm))
    return math.hypot(p[0] - a[0] - t * dx, p[1] - a[1] - t * dy)


def inside(p: Point, poly: Sequence[Point]) -> bool:
    x, y = p
    found = False
    for (x1, y1), (x2, y2) in zip(poly, [*poly[1:], poly[0]], strict=True):
        if (y1 > y) != (y2 > y) and x < x1 + (x2 - x1) * (y - y1) / (y2 - y1):
            found = not found
    return found


def reflect(p: Point, a: Point, b: Point) -> Point:
    dx, dy = b[0] - a[0], b[1] - a[1]
    t = ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / (dx * dx + dy * dy)
    return (2 * (a[0] + t * dx) - p[0], 2 * (a[1] + t * dy) - p[1])


def is_simple(poly: Sequence[Point]) -> bool:
    """No two sides that are not neighbours touch."""
    n = len(poly)
    if n < 3 or area(poly) < 1e-6:
        return False
    for i, j in itertools.combinations(range(n), 2):
        if j - i in (1, n - 1):
            continue
        a, b, c, d = poly[i], poly[(i + 1) % n], poly[j], poly[(j + 1) % n]
        if cross(a, b, c) * cross(a, b, d) < 0 and cross(c, d, a) * cross(c, d, b) < 0:
            return False
        if min(segment_distance(c, a, b), segment_distance(a, c, d)) < 1e-9:
            return False
    return True


def triangles(poly: Sequence[Point]) -> list[list[Point]]:
    """Ear clipping of a simple polygon."""
    rest = ccw(poly)
    out: list[list[Point]] = []
    while len(rest) > 3:
        for i in range(len(rest)):
            a, b, c = rest[i - 1], rest[i], rest[(i + 1) % len(rest)]
            turn = cross(a, b, c)
            if abs(turn) < 1e-9:
                del rest[i]
                break
            if turn > 0 and not any(
                cross(a, b, p) >= -1e-9 and cross(b, c, p) >= -1e-9 and cross(c, a, p) >= -1e-9
                for p in rest
                if p not in (a, b, c)
            ):
                out.append([a, b, c])
                del rest[i]
                break
        else:
            return out  # not simple: what was clipped is all there is
    if len(rest) == 3:
        out.append(rest)
    return out


def _clip(subject: list[Point], a: Point, b: Point) -> list[Point]:
    """The part of a convex polygon left of the line a to b."""
    out: list[Point] = []
    for i, p in enumerate(subject):
        q = subject[(i + 1) % len(subject)]
        sp, sq = cross(a, b, p), cross(a, b, q)
        if sp >= 0:
            out.append(p)
        if sp * sq < 0:
            t = sp / (sp - sq)
            out.append((p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t))
    return out


def overlap(first: Sequence[Sequence[Point]], second: Sequence[Sequence[Point]]) -> float:
    """The area shared by two sets of triangles (each set's triangles not overlapping one another)."""
    total = 0.0
    boxes = [bbox(t) for t in second]
    for one in first:
        x0, y0, x1, y1 = bbox(one)
        for other, box in zip(second, boxes, strict=True):
            if box[0] >= x1 or box[2] <= x0 or box[1] >= y1 or box[3] <= y0:
                continue
            piece = list(one)
            tri = ccw(other)
            for k in range(3):
                piece = _clip(piece, tri[k], tri[(k + 1) % 3])
                if len(piece) < 3:
                    break
            total += area(piece)
    return total


def corners(poly: Sequence[Point], angle: float = 1.0, short: float = 1e-6) -> list[Point]:
    """The polygon without vertices closer than `short` to the last one, or where it goes straight on."""
    kept: list[Point] = []
    for p in poly:
        if not kept or math.dist(p, kept[-1]) > short:
            kept.append(p)
    if len(kept) > 1 and math.dist(kept[0], kept[-1]) <= short:
        kept.pop()
    i = 0
    while len(kept) > 3 and i < len(kept):
        a, b, c = kept[i - 1], kept[i], kept[(i + 1) % len(kept)]
        u, v = (b[0] - a[0], b[1] - a[1]), (c[0] - b[0], c[1] - b[1])
        bend = math.degrees(math.atan2(u[0] * v[1] - u[1] * v[0], u[0] * v[0] + u[1] * v[1]))
        if abs(bend) <= angle:
            del kept[i]
            i = 0
        else:
            i += 1
    return kept
