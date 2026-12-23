"""The symmetry-design tasks of `mirror_fold` (MEP symmetry-design spec): find every mirror line of a patterned shape,
make symmetrical designs, lay the mirror image of a piece, and finish coloured drawings across one or two axes.

The true axes are worked out from the shapes and colours, never authored. A mirror line of a shape passes through its
centroid and a corner or the middle of a side, so there are only so many to try."""

from __future__ import annotations

import itertools
import math
import random
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field

from strata_python import pen_canvas
from strata_python.maths import _marks as marks
from strata_python.maths._geometry import (
    Point,
    area,
    bbox,
    centroid,
    inside,
    is_simple,
    overlap,
    reflect,
    triangles,
)
from strata_python.maths._parts import Part
from strata_python.maths._picture_family import as_list

__all__ = [
    "Designs",
    "Figure",
    "Fill",
    "Grid",
    "Placed",
    "Region",
    "Tile",
    "axes_of",
    "example",
    "judge",
    "validate",
]

Ink = Literal["red", "blue", "green", "yellow", "brown", "black", "pink", "violet"]
Axis = tuple[Point, float]  # a point on the line and its angle in degrees, 0 to 180
_ANGLE, _OFF, _SPAN, _SAME = 10.0, 0.05, 0.6, 0.98
_BRUSH = 12.0  # how far colouring reaches from the line
_CELL_TOP = 50.0


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class Fill(_Frozen):
    polygon: tuple[Point, ...] = Field(min_length=3, max_length=12)
    ink: Ink


class Figure(_Frozen):
    """A coloured part of a shape."""

    polygon: tuple[Point, ...] = Field(min_length=3, max_length=12)
    fill: Ink


class Region(_Frozen):
    id: str = Field(pattern=r"^[a-z0-9-]{1,20}$")
    polygon: tuple[Point, ...] = Field(min_length=3, max_length=12)


class Grid(_Frozen):
    cols: int = Field(ge=2, le=12)
    rows: int = Field(ge=2, le=12)
    boxes: int = Field(default=2, ge=1, le=6)

    @property
    def cell(self) -> float:
        return min(900 / self.cols, 600 / self.rows)


class Designs(_Frozen):
    need: int = Field(default=1, ge=1, le=6)
    max: int = Field(default=4, ge=1, le=6)


class Tile(_Frozen):
    """A piece in the tray."""

    id: str = Field(pattern=r"^[a-z0-9-]{1,30}$")
    shape: str = Field(max_length=20)
    colour: str = Field(max_length=20)
    size: str = Field(max_length=20)
    polygon: tuple[Point, ...] = Field(min_length=3, max_length=40)


class Placed(_Frozen):
    piece: str
    at: Point
    turn: float = Field(default=0, ge=-360, le=360)
    flip: bool = False


# ------------------------------------------------------------------------------------------------------------- axes


def _weighted(polys: Sequence[Sequence[Point]]) -> Point:
    total = sum(area(p) for p in polys)
    pts = [(centroid(p), area(p)) for p in polys]
    return (sum(c[0] * a for c, a in pts) / total, sum(c[1] * a for c, a in pts) / total)


def _candidates(centre: Point, polys: Sequence[Sequence[Point]]) -> list[float]:
    found: list[float] = []
    for poly in polys:
        sides = itertools.pairwise([*poly, poly[0]])
        for p in [*poly, *(((a[0] + b[0]) / 2, (a[1] + b[1]) / 2) for a, b in sides)]:
            if math.dist(p, centre) < 1:
                continue
            angle = math.degrees(math.atan2(p[1] - centre[1], p[0] - centre[0])) % 180
            if all(_turn_between(angle, other) > 0.7 for other in found):
                found.append(angle)
    return sorted(found)


def _turn_between(a: float, b: float) -> float:
    return abs((a - b + 90) % 180 - 90)


def _ends(axis: Axis) -> tuple[Point, Point]:
    (x, y), angle = axis
    dx, dy = math.cos(math.radians(angle)) * 100, math.sin(math.radians(angle)) * 100
    return (x - dx, y - dy), (x + dx, y + dy)


def _mirrored(poly: Sequence[Point], axis: Axis) -> list[Point]:
    a, b = _ends(axis)
    return [reflect(p, a, b) for p in poly]


def axes_of(outline: Sequence[Point], regions: Sequence[Figure]) -> list[Axis]:
    """Every line that maps the outline and each colour onto itself (98% of the area)."""
    centre = centroid(outline)
    classes: list[list[Sequence[Point]]] = [[outline]]
    for ink in sorted({r.fill for r in regions}):
        classes.append([r.polygon for r in regions if r.fill == ink])
    cut = [[triangles(p) for p in group] for group in classes]
    found: list[Axis] = []
    for angle in _candidates(centre, [outline, *(r.polygon for r in regions)]):
        axis = (centre, angle)
        for group, parts in zip(classes, cut, strict=True):
            flat = [t for part in parts for t in part]
            turned = [t for p in group for t in triangles(_mirrored(p, axis))]
            if overlap(turned, flat) < _SAME * sum(area(p) for p in group):
                break
        else:
            found.append(axis)
    return found


def _is_axis_line(line: tuple[Point, Point], axis: Axis, points: Sequence[Point]) -> bool:
    """A drawn line is that axis: near its angle and place, and long enough across the shape."""
    a, b = line
    length = math.dist(a, b)
    if length < 1:
        return False
    centre, angle = axis
    x0, y0, x1, y1 = bbox(points)
    off = abs((b[0] - a[0]) * (centre[1] - a[1]) - (b[1] - a[1]) * (centre[0] - a[0])) / length
    if _turn_between(math.degrees(math.atan2(b[1] - a[1], b[0] - a[0])), angle) > _ANGLE:
        return False
    if off > _OFF * max(x1 - x0, y1 - y0):
        return False
    ux, uy = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    along = [(p[0] - centre[0]) * ux + (p[1] - centre[1]) * uy for p in points]
    drawn = sorted((p[0] - centre[0]) * ux + (p[1] - centre[1]) * uy for p in line)
    return min(drawn[1], max(along)) - max(drawn[0], min(along)) >= _SPAN * (max(along) - min(along))


def _lines(
    log: marks.Log, items: Sequence[tuple[str, Sequence[Point] | None]]
) -> dict[str, list[tuple[Point, Point]]] | None:
    """The lines drawn for each item: `axis` events, and strokes that are straight enough."""
    out: dict[str, list[tuple[Point, Point]]] = {name: [] for name, _ in items}
    for event in log.of("axis"):
        a, b, name = marks.point(event.get("a")), marks.point(event.get("b")), event.get("item")
        if a is None or b is None or not isinstance(name, str) or name not in out:
            return None
        out[name].append((a, b))
    for stroke in log.strokes:
        dense = pen_canvas.resample(stroke.points, 8)
        first = max(dense, key=lambda p: math.dist(p, dense[0]))
        last = max(dense, key=lambda p: math.dist(p, first))
        length = math.dist(first, last)
        if length < 30:
            continue
        away = max(
            abs((last[0] - first[0]) * (p[1] - first[1]) - (last[1] - first[1]) * (p[0] - first[0])) / length
            for p in dense
        )
        if away > length * 0.1:
            continue  # curved: the board asks for it to be drawn straight
        mid = ((first[0] + last[0]) / 2, (first[1] + last[1]) / 2)
        for name, points in items:
            if points is None:
                continue
            x0, y0, x1, y1 = bbox(points)
            if x0 <= mid[0] <= x1 and y0 <= mid[1] <= y1:
                out[name].append((first, last))
                break
    return out if sum(map(len, out.values())) <= 100 else None


def _axes(q: Any, log: marks.Log) -> list[Part] | None:
    lines = _lines(log, [(i.id, i.outline) for i in q.items])
    if lines is None:
        return None
    parts: list[Part] = []
    for item in q.items:
        true = axes_of(item.outline, item.regions)
        drawn = lines[item.id]
        hit: set[int] = set()
        false = False
        for line in drawn:
            found = [n for n, axis in enumerate(true) if _is_axis_line(line, axis, item.outline)]
            if found:
                hit.add(found[0])
            else:
                false = True
        given = {
            n for n, axis in enumerate(true) if item.given_axis and _is_axis_line(item.given_axis, axis, item.outline)
        }
        need = len(true) - len(given) if q.need == "all" else min(q.need, len(true) - len(given))
        reason = None
        if false:
            reason = "false_axis"
        elif len(hit - given) < need:
            reason = "empty" if not drawn else "missing_axis"
        parts.append((item.id, reason))
        if q.count_box:
            raw = log.inputs.get(item.id)
            if raw is None or raw == "":
                if true:
                    parts.append((f"count.{item.id}", "empty"))
            else:
                parts.append((f"count.{item.id}", None if marks.number(raw, 0, 100) == len(true) else "wrong_count"))
    return parts


# ----------------------------------------------------------------------------------------------------------- designs

Cells = dict[tuple[int, int], str]


def _cell_axes(cells: Cells) -> list[float]:
    """The angles of the mirror lines of a set of coloured cells, exactly; each passes through their box's middle."""
    if not cells:
        return []
    xs, ys = [2 * c + 1 for c, _ in cells], [2 * r + 1 for _, r in cells]
    sx, sy = min(xs) + max(xs), min(ys) + max(ys)  # four times the centre, halved
    square = max(xs) - min(xs) == max(ys) - min(ys)

    def upright(x: int, y: int) -> tuple[int, int]:
        return sx - x, y

    def level(x: int, y: int) -> tuple[int, int]:
        return x, sy - y

    def falling(x: int, y: int) -> tuple[int, int]:
        return (sx - sy) // 2 + y, (sy - sx) // 2 + x

    def rising(x: int, y: int) -> tuple[int, int]:
        return (sx + sy) // 2 - y, (sx + sy) // 2 - x

    maps: list[tuple[float, Callable[[int, int], tuple[int, int]]]] = [(90.0, upright), (0.0, level)]
    if square:
        maps += [(45.0, falling), (135.0, rising)]
    out: list[float] = []
    for angle, move in maps:
        image: Cells = {}
        for (c, r), ink in cells.items():
            x, y = move(2 * c + 1, 2 * r + 1)
            image[((x - 1) // 2, (y - 1) // 2)] = ink
        if image == cells:
            out.append(angle)
    return out


def _cell_points(q: Any, cells: Cells) -> list[Point]:
    u = q.grid.cell
    return [
        (_CELL_TOP + (c + i) * u, _CELL_TOP + (r + j) * u)
        for c, r in cells
        for i, j in itertools.product((0, 1), (0, 1))
    ]


def _shape_key(cells: Cells) -> tuple[tuple[int, int, str], ...]:
    """The same for a design moved, turned or flipped."""
    found: list[tuple[tuple[int, int, str], ...]] = []
    for swap, fx, fy in itertools.product((False, True), (1, -1), (1, -1)):
        moved = [((r if swap else c) * fx, (c if swap else r) * fy, ink) for (c, r), ink in cells.items()]
        x, y = min(m[0] for m in moved), min(m[1] for m in moved)
        found.append(tuple(sorted((m[0] - x, m[1] - y, m[2]) for m in moved)))
    return min(found)


def _layout(regions: Sequence[Region]) -> list[tuple[Axis, dict[str, str]]]:
    """The mirror lines of the drawing of regions, each with the region every region lands on."""
    polys = [r.polygon for r in regions]
    centre = _weighted(polys)
    cut = [triangles(p) for p in polys]
    middles = [centroid(p) for p in polys]
    out: list[tuple[Axis, dict[str, str]]] = []
    angles = _candidates(centre, polys)
    # A line that swaps two regions is square to the line between their middles.
    for a, b in itertools.combinations(middles, 2):
        angle = (math.degrees(math.atan2(b[1] - a[1], b[0] - a[0])) + 90) % 180
        if math.dist(a, b) > 1 and all(_turn_between(angle, other) > 0.7 for other in angles):
            angles.append(angle)
    for angle in angles:
        axis = (centre, angle)
        lands: dict[str, str] = {}
        for region in regions:
            image = _mirrored(region.polygon, axis)
            mid, size = centroid(image), area(image)
            turned = triangles(image)
            for other, middle, part in zip(regions, middles, cut, strict=True):
                if math.dist(mid, middle) < 10 and overlap(turned, part) >= _SAME * max(size, area(other.polygon)):
                    lands[region.id] = other.id
                    break
            else:
                break
        else:
            out.append((axis, lands))
    return out


def _region_key(inks: Mapping[str, str], layout: Sequence[tuple[Axis, dict[str, str]]]) -> tuple[tuple[str, str], ...]:
    images = [dict(inks), *({lands[k]: v for k, v in inks.items()} for _, lands in layout)]
    return min(tuple(sorted(i.items())) for i in images)


def _painted(q: Any, log: marks.Log) -> dict[str, dict[Any, str]] | None:
    """Each box's coloured cells or regions; the same ink again takes it off."""
    out: dict[str, dict[Any, str]] = {f"g{n + 1}": {} for n in range(q.grid.boxes)}
    regions = {r.id for r in q.regions}
    for event in log.of("fill"):
        name, ink = event.get("item"), event.get("ink")
        if not isinstance(name, str) or name not in out or not isinstance(ink, str) or ink not in q.inks:
            return None
        key: Any
        if q.regions:
            key = event.get("region")
            if not isinstance(key, str) or key not in regions:
                return None
        else:
            cell = as_list(event.get("cell"), 2)
            if cell is None or len(cell) != 2 or not all(type(v) is int for v in cell):
                return None
            c, r = cast("list[int]", cell)
            if not (0 <= c < q.grid.cols and 0 <= r < q.grid.rows):
                return None
            key = (c, r)
        if out[name].get(key) == ink:
            del out[name][key]
        else:
            out[name][key] = ink
    return out


def _design(q: Any, log: marks.Log) -> list[Part] | None:
    painted = _painted(q, log)
    # Where the board puts several boxes is its own business, so only a lone box can claim a pen stroke as its
    # mirror line; with more, the board says which box in an `axis` event.
    sheet: list[Point] | None = None
    if q.grid.boxes == 1:
        side = 50 + q.grid.cell * q.grid.cols, 50 + q.grid.cell * q.grid.rows
        sheet = [p for r in q.regions for p in r.polygon] or [(50, 50), side]
    lines = _lines(log, [(f"g{n + 1}", sheet) for n in range(q.grid.boxes)])
    if painted is None or lines is None:
        return None
    layout = _layout(q.regions) if q.regions else []
    seen: set[Any] = set()
    if q.example:
        if q.regions:
            seen.add(_region_key({e.region: e.ink for e in q.example}, layout))
        else:
            seen.add(_shape_key({e.cell: e.ink for e in q.example}))
    parts: list[Part] = []
    good = 0
    for name, inks in painted.items():
        drawn = lines[name]
        if not inks and not drawn:
            continue
        axes: list[Axis]
        points: list[Point]
        if q.regions:
            axes = [axis for axis, lands in layout if all(inks.get(lands[k]) == v for k, v in inks.items())]
            points = [p for r in q.regions for p in r.polygon]
            key: Any = _region_key(inks, layout) if inks else None
        else:
            axes = [(_weighted_cells(q, inks), angle) for angle in _cell_axes(inks)] if inks else []
            points = _cell_points(q, inks)
            key = _shape_key(inks) if inks else None
        reason = None
        if not inks:
            reason = "empty"
        elif q.cells is not None and len(inks) != q.cells:
            reason = "wrong_count"
        elif not axes:
            reason = "not_symmetric"
        elif q.draw_axis and not drawn:
            reason = "no_axis"
        elif any(not any(_is_axis_line(line, axis, points) for axis in axes) for line in drawn):
            reason = "false_axis"
        elif key in seen:
            reason = "repeated"
        if reason is None:
            good += 1
            seen.add(key)
        parts.append((name, reason))
    for n in range(max(0, q.designs.need - good)):
        if not any(r is not None for _, r in parts):
            parts.append((f"more{n + 1}", "empty" if not good else "too_few"))
    return parts


def _weighted_cells(q: Any, cells: Cells) -> Point:
    """The middle of the box round the coloured cells, which every mirror line of theirs passes through."""
    x0, y0, x1, y1 = bbox(_cell_points(q, cells))
    return ((x0 + x1) / 2, (y0 + y1) / 2)


# ------------------------------------------------------------------------------------------------------------ pieces


def _outline_at(piece: Tile, at: Point, turn: float, flip: bool) -> list[Point]:
    c, s = math.cos(math.radians(turn)), math.sin(math.radians(turn))
    out: list[Point] = []
    for x, y in piece.polygon:
        x = -x if flip else x
        out.append((at[0] + x * c - y * s, at[1] + x * s + y * c))
    return out


def _same_place(a: Sequence[Point], b: Sequence[Point]) -> bool:
    ca, cb = centroid(a), centroid(b)
    x0, y0, x1, y1 = bbox(a)
    if math.dist(ca, cb) > _OFF * max(x1 - x0, y1 - y0):
        return False
    shifted = [(x - cb[0] + ca[0], y - cb[1] + ca[1]) for x, y in b]
    reach = max(math.dist(p, ca) for p in a) * 2 * math.sin(math.radians(4))
    return all(min(math.dist(p, r) for r in shifted) <= reach for p in a) and all(
        min(math.dist(p, r) for r in a) <= reach for p in shifted
    )


def _target_outline(q: Any) -> list[Point]:
    given = next(p for p in q.pieces if p.id == q.placed.piece)
    outline = _outline_at(given, q.placed.at, q.placed.turn, q.placed.flip)
    return [reflect(p, *q.axis) for p in outline]


def _piece(q: Any, log: marks.Log) -> list[Part] | None:
    laid = log.of("piece")
    if not laid:
        return [("piece", "empty")]
    event = laid[-1]
    at, turn, flip = (
        marks.point(event.get("at")),
        marks.number(event.get("turn", 0), -3600, 3600),
        event.get("flip", False),
    )
    found = next((p for p in q.pieces if p.id == event.get("id")), None)
    if at is None or turn is None or found is None or not isinstance(flip, bool):
        return None
    given = next(p for p in q.pieces if p.id == q.placed.piece)
    if (found.shape, found.colour, found.size) != (given.shape, given.colour, given.size):
        return [("piece", "wrong_piece")]
    right = _same_place(_target_outline(q), _outline_at(found, at, turn, flip))
    return [("piece", None if right else "not_mirrored")]


# -------------------------------------------------------------------------------------------------------------- half


class _Near:
    """Points looked up by place, one kept for each 3 by 3 square, so a scribble costs no more than a line."""

    def __init__(self, points: Iterable[Point], reach: float):
        self.reach = reach
        self.buckets: dict[tuple[int, int], dict[tuple[int, int], Point]] = {}
        for p in points:
            key = (int(p[0] // reach), int(p[1] // reach))
            self.buckets.setdefault(key, {})[(int(p[0] // 3), int(p[1] // 3))] = p

    def has(self, p: Point) -> bool:
        i, j = int(p[0] // self.reach), int(p[1] // self.reach)
        return any(
            math.dist(p, other) <= self.reach
            for a in (i - 1, i, i + 1)
            for b in (j - 1, j, j + 1)
            for other in self.buckets.get((a, b), {}).values()
        )

    def share(self, points: Sequence[Point]) -> float:
        return sum(map(self.has, points)) / len(points) if points else 0.0


def _area_points(poly: Sequence[Point], step: float = 8.0) -> list[Point]:
    x0, y0, x1, y1 = bbox(poly)
    out = [
        (x0 + i * step + step / 2, y0 + j * step + step / 2)
        for i in range(min(130, int((x1 - x0) / step) + 1))
        for j in range(min(90, int((y1 - y0) / step) + 1))
    ]
    return [p for p in out if inside(p, poly)] or [centroid(poly)]


def _images(item: Any, path: Sequence[Point]) -> list[list[Point]]:
    """A path's reflections: one for one axis, three for two."""
    one = [reflect(p, *item.axis) for p in path]
    if item.second_axis is None:
        return [one]
    return [one, [reflect(p, *item.second_axis) for p in path], [reflect(p, *item.second_axis) for p in one]]


def _half_item(item: Any, strokes: Sequence[pen_canvas.Stroke], tolerance: float) -> str | None:
    lines = [q for path in item.given for image in _images(item, path) for q in [image]]
    areas = [(image, f.ink) for f in item.fills for image in _images(item, f.polygon)]
    targets = [pen_canvas.resample(line, 5) for line in lines]
    insides = [(_area_points(poly), ink) for poly, ink in areas]
    every = [p for t in targets for p in t] + [p for pts, _ in insides for p in pts]
    pad = 2 * tolerance
    x0, y0, x1, y1 = bbox(every)
    dense: list[tuple[Point, str]] = []
    for stroke in strokes:
        dense += [
            (p, stroke.ink)
            for p in pen_canvas.resample(stroke.points, 5)
            if x0 - pad <= p[0] <= x1 + pad and y0 - pad <= p[1] <= y1 + pad
        ]
    given = [p for path in item.given for p in pen_canvas.resample(path, 5)] + [
        p for f in item.fills for p in _area_points(f.polygon)
    ]
    original = _Near(given, tolerance)
    new = [(p, ink) for p, ink in dense if not original.has(p)]
    if not new:
        return "empty"
    drawn = _Near((p for p, _ in dense), tolerance)
    lines_done = all(drawn.share(t) >= 0.8 for t in targets)
    wrong = False
    fills_done = True
    for points, ink in insides:
        if _Near((p for p, i in dense if i == ink), _BRUSH).share(points) < 0.8:
            fills_done = False
            wrong = wrong or _Near((p for p, i in dense if i != ink), _BRUSH).share(points) >= 0.5
    wanted = _Near(every, max(tolerance, _BRUSH))
    precise = wanted.share([p for p, _ in new]) >= 0.7
    if lines_done and fills_done and precise:
        return None
    if wrong:
        return "wrong_colour"
    shift = [sum(p[k] for p, _ in new) / len(new) - sum(p[k] for p in given) / len(given) for k in (0, 1)]
    moved = [(x + shift[0], y + shift[1]) for x, y in given]
    if _Near((p for p, _ in new), tolerance).share(moved) >= 0.8 and not precise:
        return "copied"
    return "incomplete"


# ----------------------------------------------------------------------------------------------------------- outward


def judge(q: Any, response: Mapping[str, object]) -> list[Part] | None:
    """Each item with why it is wrong; None for a response that cannot be read."""
    try:
        log = marks.read_log(response)
    except marks.InkError:
        return None
    if q.task == "axes":
        return _axes(q, log)
    if q.task == "design":
        return _design(q, log)
    if q.task == "piece":
        return _piece(q, log)
    return [(i.id, _half_item(i, log.strokes, q.tolerance)) for i in q.items]


def _sheet(points: Iterable[Point]) -> bool:
    return all(0 <= x <= 1000 and 0 <= y <= 700 for x, y in points)


def _symmetrical_cells(q: Any, rng: random.Random) -> Cells:
    """A design mirrored across a middle column of the grid, with the right number of cells."""
    cols, rows = q.grid.cols, q.grid.rows
    count = q.cells or min(8, cols * rows // 2)
    width = rng.randint(1, cols)
    pairs = [[(c, r), (width - 1 - c, r)] for c in range(width // 2) for r in range(rows)]
    singles = [[(width // 2, r)] for r in range(rows)] if width % 2 else []
    orbits = pairs + singles
    rng.shuffle(orbits)
    out: Cells = {}
    for orbit in orbits:
        if len(out) + len(orbit) <= count:
            ink: str = rng.choice(q.inks)  # one ink to an orbit, so it stays symmetrical
            out |= dict.fromkeys(orbit, ink)
    return out if len(out) == count else {}


def _made_designs(q: Any) -> list[dict[Any, str]]:
    """Enough different symmetrical designs, from a fixed seed; fewer when the question allows no more."""
    rng = random.Random(0)  # noqa: S311
    layout = _layout(q.regions) if q.regions else []
    seen: set[Any] = set()
    if q.example:
        if q.regions:
            seen.add(_region_key({e.region: e.ink for e in q.example}, layout))
        else:
            seen.add(_shape_key({e.cell: e.ink for e in q.example}))
    out: list[dict[Any, str]] = []
    if q.regions and not layout:
        return out
    for _ in range(200):
        if len(out) >= q.designs.need:
            break
        design: dict[Any, str]
        if q.regions:
            _, lands = layout[0]
            design = {}
            for r in q.regions:
                if r.id not in design and rng.random() < 0.7:
                    design[r.id] = design[lands[r.id]] = rng.choice(q.inks)
            if not design or (q.cells is not None and len(design) != q.cells):
                continue
            key: Any = _region_key(design, layout)
        else:
            design = _symmetrical_cells(q, rng)
            if not design:
                continue
            key = _shape_key(design)
        if key not in seen:
            seen.add(key)
            out.append(design)
    return out


def _scribble(poly: Sequence[Point]) -> list[list[Point]]:
    _, y0, _, y1 = bbox(poly)
    out: list[list[Point]] = []
    y = y0 + 4
    while y < y1:
        hits = sorted(
            a[0] + (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1])
            for a, b in itertools.pairwise([*poly, poly[0]])
            if (a[1] > y) != (b[1] > y)
        )
        out += [[(lo, y), (max(hi, lo + 1), y)] for lo, hi in zip(hits[::2], hits[1::2], strict=False)]
        y += 9
    return out or [[centroid(poly), centroid(poly)]]


def example(q: Any) -> dict[str, Any]:
    """A correct response."""
    events: list[dict[str, Any]] = []
    inputs: dict[str, Any] = {}

    def line(item: str, axis: Axis, points: Sequence[Point]) -> None:
        (cx, cy), angle = axis
        ux, uy = math.cos(math.radians(angle)), math.sin(math.radians(angle))
        along = [(p[0] - cx) * ux + (p[1] - cy) * uy for p in points]
        ends = [[round(cx + ux * t, 2), round(cy + uy * t, 2)] for t in (min(along), max(along))]
        events.append({"type": "axis", "item": item, "a": ends[0], "b": ends[1]})

    if q.task == "axes":
        for item in q.items:
            true = axes_of(item.outline, item.regions)
            for axis in true:
                line(item.id, axis, item.outline)
            if q.count_box:
                inputs[item.id] = len(true)
    elif q.task == "design":
        layout = _layout(q.regions) if q.regions else []
        for n, design in enumerate(_made_designs(q), 1):
            name = f"g{n}"
            for key, ink in design.items():
                where: dict[str, Any] = {"region": key} if q.regions else {"cell": list(key)}
                events.append({"type": "fill", "item": name, "ink": ink, **where})
            if q.draw_axis:
                if q.regions:
                    axis = next(a for a, lands in layout if all(design.get(lands[k]) == v for k, v in design.items()))
                    line(name, axis, [p for r in q.regions for p in r.polygon])
                else:
                    angle = _cell_axes(design)[0]
                    line(name, (_weighted_cells(q, design), angle), _cell_points(q, design))
    elif q.task == "piece":
        target = _target_outline(q)
        (ax, ay), (bx, by) = q.axis
        at = reflect(q.placed.at, *q.axis)
        turn = 2 * math.degrees(math.atan2(by - ay, bx - ax)) - q.placed.turn + 180
        events.append(
            {"type": "piece", "id": q.placed.piece, "at": list(at), "turn": turn % 360, "flip": not q.placed.flip}
        )
        if not _sheet(target):
            events = []
    else:
        for item in q.items:
            for path in item.given:
                events += [marks.stroke_event(image) for image in _images(item, path)]
            for fill in item.fills:
                for image in _images(item, fill.polygon):
                    events += [marks.stroke_event(s, fill.ink) for s in _scribble(image)]
    return marks.log_response(events, inputs)


def validate(q: Any) -> None:
    """Refuse a question these tasks cannot state; whether it can be answered is checked by the caller."""
    if q.task == "axes":
        if not q.items or len({i.id for i in q.items}) != len(q.items):
            raise ValueError("items need their own ids")
        for item in q.items:
            polys = [item.outline, *(r.polygon for r in item.regions)]
            if len(item.outline) < 3 or not all(is_simple(p) and _sheet(p) for p in polys):
                raise ValueError(f"{item.id} needs a simple outline and regions on the sheet")
            if item.given_axis is not None and not any(
                _is_axis_line(item.given_axis, a, item.outline) for a in axes_of(item.outline, item.regions)
            ):
                raise ValueError(f"the given axis of {item.id} is not a mirror line")
    elif q.task == "design":
        if q.grid is None or q.designs.need > min(q.designs.max, q.grid.boxes) or q.items:
            raise ValueError("design needs a grid with a box for each design")
        if not all(is_simple(r.polygon) and _sheet(r.polygon) for r in q.regions):
            raise ValueError("regions are simple shapes on the sheet")
        if len({r.id for r in q.regions}) != len(q.regions):
            raise ValueError("regions need their own ids")
        if q.regions:
            ids = {r.id for r in q.regions}
            if any(e.region not in ids for e in q.example):
                raise ValueError("the example colours known regions")
        elif any(e.cell is None for e in q.example):
            raise ValueError("the example colours cells")
    elif q.task == "piece":
        if q.placed is None or q.axis is None or math.dist(*q.axis) < 1:
            raise ValueError("piece needs a placed piece and an axis")
        if q.placed.piece not in {p.id for p in q.pieces}:
            raise ValueError("the placed piece is in the tray")
        if not all(is_simple(p.polygon) for p in q.pieces):
            raise ValueError("pieces are simple shapes")
    else:
        if not q.items or len({i.id for i in q.items}) != len(q.items):
            raise ValueError("items need their own ids")
        for item in q.items:
            if item.axis is None or math.dist(*item.axis) < 1 or (not item.given and not item.fills):
                raise ValueError(f"{item.id} needs an axis and something to mirror")
            if item.second_axis is not None and math.dist(*item.second_axis) < 1:
                raise ValueError(f"the second axis of {item.id} is two points apart")
            points = [p for path in item.given for p in path] + [p for f in item.fills for p in f.polygon]
            images = [p for path in item.given for i in _images(item, path) for p in i]
            images += [p for f in item.fills for i in _images(item, f.polygon) for p in i]
            if not _sheet(points + images) or not all(is_simple(f.polygon) for f in item.fills):
                raise ValueError(f"{item.id} leaves the sheet or has a bad region")
            if any(len(p) < 2 for p in item.given):
                raise ValueError("a given line has two points")
