"""Properties of a drawing, for `strata_python.rubric`: is there a triangle, square, rectangle or circle, and is the
picture symmetrical about its own middle line. Collecting ink belongs to the board; this only reads the lines.

Forgiving on purpose, as a child draws: a ring may be left a little open, corners are found on the simplified outline and
symmetry allows a margin of a few hundredths of the drawing's size."""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping, Sequence
from typing import Any, cast

from strata_python.ink import Brush, Stroke, closed_shapes

__all__ = ["SHAPES", "is_symmetrical", "lines_of", "shape_names"]

SHAPES = ("triangle", "square", "rectangle", "circle")
Point = tuple[float, float]
_MAX_LINES = 200
_MAX_POINTS = 5000


def lines_of(response: Mapping[str, Any]) -> list[list[Point]] | None:
    """The drawn lines, from `strokes` of `{"points": [[x, y, ...]]}` or bare point lists; None when malformed."""
    raw = response.get("strokes")
    if not isinstance(raw, list) or len(cast("list[object]", raw)) > _MAX_LINES:
        return None
    lines: list[list[Point]] = []
    total = 0
    for item in cast("list[object]", raw):
        points = cast("Mapping[str, object]", item).get("points") if isinstance(item, Mapping) else item
        if not isinstance(points, list):
            return None
        line: list[Point] = []
        for p in cast("list[object]", points):
            pair = cast("list[object]", p) if isinstance(p, list) else []
            if len(pair) < 2 or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in pair[:2]):
                return None
            line.append((float(cast("float", pair[0])), float(cast("float", pair[1]))))
        total += len(line)
        if total > _MAX_POINTS:
            return None
        if line:
            lines.append(line)
    return lines


def _box(points: Sequence[Point]) -> tuple[float, float, float, float]:
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    return min(xs), min(ys), max(xs), max(ys)


def _off(p: Point, a: Point, b: Point) -> float:
    (px, py), (ax, ay), (bx, by) = p, a, b
    dx, dy = bx - ax, by - ay
    length = dx * dx + dy * dy
    k = 0.0 if not length else max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / length))
    return math.hypot(px - ax - k * dx, py - ay - k * dy)


def _simplify(points: Sequence[Point], slack: float) -> list[Point]:
    if len(points) < 3:
        return list(points)
    far = max(range(1, len(points) - 1), key=lambda i: _off(points[i], points[0], points[-1]))
    if _off(points[far], points[0], points[-1]) <= slack:
        return [points[0], points[-1]]
    return _simplify(points[: far + 1], slack)[:-1] + _simplify(points[far:], slack)


def _dense(line: Sequence[Point], step: float) -> list[Point]:
    out = [line[0]]
    for (ax, ay), (bx, by) in itertools.pairwise(line):
        n = max(1, math.ceil(math.hypot(bx - ax, by - ay) / step))
        out += [(ax + (bx - ax) * i / n, ay + (by - ay) * i / n) for i in range(1, n + 1)]
    return out


def _name(ring: Sequence[Point]) -> set[str]:
    x0, y0, x1, y1 = _box(ring)
    size = math.hypot(x1 - x0, y1 - y0)
    dense = _dense([*ring, ring[0]], size / 60)
    cx, cy = sum(p[0] for p in dense) / len(dense), sum(p[1] for p in dense) / len(dense)
    radii = [math.hypot(x - cx, y - cy) for x, y in dense]
    mean = sum(radii) / len(radii)
    spread = math.sqrt(sum((r - mean) ** 2 for r in radii) / len(radii)) / mean
    # Start the outline at its farthest point, a corner if it has one, so simplifying does not invent one mid side.
    start = max(range(len(dense)), key=lambda i: radii[i])
    turned = [*dense[start:], *dense[:start], dense[start]]
    half = max(range(len(turned)), key=lambda i: math.dist(turned[0], turned[i]))
    corners = _simplify(turned[: half + 1], size * 0.07)[:-1] + _simplify(turned[half:], size * 0.07)[:-1]
    if spread < 0.1 and len(corners) > 4:
        return {"circle"}
    if len(corners) == 3:
        return {"triangle"}
    if len(corners) != 4:
        return set()
    sides: list[float] = []
    for i in range(4):
        a, b, c = corners[i - 1], corners[i], corners[(i + 1) % 4]
        u, v = (a[0] - b[0], a[1] - b[1]), (c[0] - b[0], c[1] - b[1])
        cos = (u[0] * v[0] + u[1] * v[1]) / (math.hypot(*u) * math.hypot(*v) or 1)
        if abs(cos) > 0.4:  # a corner more than about 24 degrees from square
            return set()
        sides.append(math.hypot(*v))
    return {"rectangle", "square"} if max(sides) <= 1.3 * min(sides) else {"rectangle"}


def shape_names(lines: Sequence[Sequence[Point]]) -> list[set[str]]:
    """What each closed shape in the drawing could be called (a square is also a rectangle)."""
    if not lines:
        return []
    width = max(1.0, _box([p for line in lines for p in line])[2])
    strokes = [
        Stroke(id=str(i), brush=Brush(), points=[list(p) for p in line])
        for i, line in enumerate(lines)
        if len(line) > 1
    ]
    return [_name(ring) for ring in closed_shapes(strokes, width)]


def is_symmetrical(lines: Sequence[Sequence[Point]], axis: str) -> bool:
    """Whether every part of the drawing has a partner across the middle line (`vertical` or `horizontal`)."""
    drawn = [line for line in lines if len(line) > 1]
    if not drawn:
        return False
    x0, y0, x1, y1 = _box([p for line in drawn for p in line])
    size = math.hypot(x1 - x0, y1 - y0)
    if size <= 0:
        return False
    points = [p for line in drawn for p in _dense(line, size / 80)]
    across = axis == "vertical"
    mirrored = [(x0 + x1 - x, y) if across else (x, y0 + y1 - y) for x, y in points]
    return all(min(math.dist(m, p) for p in points) <= size * 0.08 for m in mirrored)
