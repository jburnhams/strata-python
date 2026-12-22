"""Properties of a drawing, for `strata_python.rubric`: is there a triangle, square, rectangle or circle, and is the
picture symmetrical about its own middle line. Collecting ink belongs to the board; this only reads the lines.

Forgiving on purpose, as a child draws: a ring may be left a little open, corners are found on the simplified outline and
symmetry allows a margin of a few hundredths of the drawing's size."""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping, Sequence
from typing import Any, cast

__all__ = ["SHAPES", "is_symmetrical", "lines_of", "shape_names"]

SHAPES = ("triangle", "square", "rectangle", "circle")
Point = tuple[float, float]
_MAX_LINES = 200
_MAX_POINTS = 5000
_SAMPLES = 4000  # most points taken along all the lines for the mirror test
_SHORTEST = 0.024  # of the drawing's extent: a smaller ring is a blob
_CLOSE = 0.3  # a ring's ends are within this share of its own size
_REACH = 0.03  # of the drawing's extent: lines ending this close are joined
_SCRIBBLE = 10  # a ring longer than this many times its size is scribble, not a shape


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


def _length(line: Sequence[Point]) -> float:
    return sum(math.dist(a, b) for a, b in itertools.pairwise(line))


def _even(line: Sequence[Point], step: float) -> list[Point]:
    """Points every `step` along the line. Their number depends on its length, never on how many points were sent."""
    out = [line[0]]
    left = step
    for (ax, ay), (bx, by) in itertools.pairwise(line):
        length = math.hypot(bx - ax, by - ay)
        at = left
        while at <= length:
            out.append((ax + (bx - ax) * at / length, ay + (by - ay) * at / length))
            at += step
        left = at - length
    out.append(line[-1])
    return out


def _closes(points: Sequence[Point], extent: float) -> bool:
    x0, y0, x1, y1 = _box(points)
    size = math.hypot(x1 - x0, y1 - y0)
    return (
        size >= _SHORTEST * extent
        # Some area both ways, about that far round (a there-and-back line is not a ring), and not a scribble.
        and min(x1 - x0, y1 - y0) >= 0.25 * max(x1 - x0, y1 - y0)
        and 1.9 * size <= _length(points) <= _SCRIBBLE * size
        and math.dist(points[0], points[-1]) <= _CLOSE * size
    )


def _rings(lines: Sequence[Sequence[Point]], extent: float) -> list[list[Point]]:
    """Lines, or chains of lines drawn end to end, that come back to where they began."""
    rings: list[list[Point]] = []
    loose: list[list[Point]] = []
    for line in lines:
        (rings if _closes(line, extent) else loose).append(list(line))
    gap = _REACH * extent
    while loose:
        chain = loose.pop(0)
        grew = True
        while grew and not _closes(chain, extent):
            grew = False
            for k, other in enumerate(loose):
                if math.dist(chain[-1], other[0]) <= gap:
                    chain = chain + loose.pop(k)
                elif math.dist(chain[-1], other[-1]) <= gap:
                    chain = chain + loose.pop(k)[::-1]
                else:
                    continue
                grew = True
                break
        if _closes(chain, extent):
            rings.append(chain)
    return rings


def _name(ring: Sequence[Point]) -> set[str]:
    x0, y0, x1, y1 = _box(ring)
    size = math.hypot(x1 - x0, y1 - y0)
    dense = _even([*ring, ring[0]], size / 60)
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
    drawn = [line for line in lines if len(line) > 1]
    if not drawn:
        return []
    x0, y0, x1, y1 = _box([p for line in drawn for p in line])
    # Measured against the drawing's own extent, so moving it on the sheet changes nothing.
    extent = max(x1 - x0, y1 - y0)
    return [_name(ring) for ring in _rings(drawn, extent)] if extent > 0 else []


def is_symmetrical(lines: Sequence[Sequence[Point]], axis: str) -> bool:
    """Whether every part of the drawing has a partner across the middle line (`vertical` or `horizontal`)."""
    drawn = [line for line in lines if len(line) > 1]
    if not drawn:
        return False
    x0, y0, x1, y1 = _box([p for line in drawn for p in line])
    size = math.hypot(x1 - x0, y1 - y0)
    if size <= 0:
        return False
    # Both bounds keep the work small however much was sent: samples are capped by the length drawn, then snapped to
    # a grid a hundredth of the size, so ink gone over again adds no points and each search looks only next door.
    step = max(size / 80, sum(_length(line) for line in drawn) / _SAMPLES)
    snap = size / 100
    points = {(round((x - x0) / snap), round((y - y0) / snap)) for line in drawn for x, y in _even(line, step)}
    near = 8.0  # grid units: the margin of 0.08 of the size
    cells: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for p in points:
        cells.setdefault((int(p[0] // near), int(p[1] // near)), []).append(p)
    wide, high = (x1 - x0) / snap, (y1 - y0) / snap
    across = axis == "vertical"

    def partnered(m: Point) -> bool:
        cx, cy = int(m[0] // near), int(m[1] // near)
        return any(
            math.dist(m, p) <= near
            for i in (cx - 1, cx, cx + 1)
            for j in (cy - 1, cy, cy + 1)
            for p in cells.get((i, j), ())
        )

    return all(partnered((wide - x, y) if across else (x, high - y)) for x, y in points)
