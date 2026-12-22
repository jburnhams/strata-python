"""Pen strokes on a printed sheet, turned into things that can be counted and marked.

A pupil draws on a scene or worksheet; the page sends every stroke with its places and times (the `Stroke` of
strata-react's `SketchPad`). This module reads them: which strokes are one mark, which close into a ring, what a ring,
tick or line touches, how much of a printed object is coloured in, and whether a part of the sheet is answered.

    sheet = Worksheet(width=1000, height=700, objects=[...], parts=[CountMarks(id="six", area=box, expected=6)])
    results = score(sheet, drawing)          # one PartResult per part: correct, score, reason, what was found

Why it is shaped this way:

- **The strokes are the record, the reading is derived.** Nothing here changes them, so a stored response can be read
  again with better tolerances. Times are kept for playback and are not needed for marking.
- **Lengths are shares of the sheet's width**, so one tolerance means the same on a phone and a pen display.
- **Tolerances belong to the part** (`Tolerance`): what counts as one tally stick is not what counts as a ring. The
  defaults are a first guess and are to be tested against recorded strokes from the children who will use them.
- **Verdicts are `exercises.Verdict`'s shape**, with fixed words for a near miss (`off_by_one`, `too_few`, `too_many`,
  `wrong_colour`, `wrong_objects`, `missing_join`, `wrong_join`), so an app counts them like any other check.
- Rubbing out removes whole strokes in the page, so no stroke here undoes another.

Standard library and pydantic only; pure functions.
"""

from __future__ import annotations

import colorsys
import math
from collections.abc import Callable, Sequence
from itertools import pairwise
from typing import Annotated, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field, model_validator

from strata_python.exercises import Circle, Polygon, Rect, Region, in_region

__all__ = [
    "Box",
    "Brush",
    "ColourObjects",
    "CountMarks",
    "Disc",
    "Done",
    "Drawing",
    "JoinObjects",
    "Outline",
    "Part",
    "PartResult",
    "RingObjects",
    "SheetObject",
    "Stroke",
    "Tolerance",
    "Worksheet",
    "closed_shapes",
    "colour_name",
    "coverage",
    "joins",
    "marks",
    "ringed",
    "score",
]

Point = tuple[float, float]

MAX_STROKES = 3000
MAX_POINTS = 20000
# Marking runs while someone waits and reads strokes a browser sent, so the work is bounded: the points in one
# response, and the samples `marks` compares pair by pair (a sheet's worth of tallies is a few hundred).
MAX_SCORED_POINTS = 100_000
MAX_MARK_SAMPLES = 8000
MAX_COVERAGE_CHECKS = 5_000_000  # segment against blank cell, per object; a coloured-in apple is under a million
_K = TypeVar("_K", str, tuple[str, str])


class Brush(BaseModel):
    """How a stroke looks, as strata-react's `Brush` sends it."""

    kind: Literal["pen", "pencil", "marker", "highlighter", "brush"] = "pen"
    colour: Annotated[str, Field(pattern=r"^#[0-9a-fA-F]{6}$")] = "#1b1b1f"
    width: Annotated[float, Field(gt=0, le=2000)] = 4
    opacity: Annotated[float, Field(ge=0, le=1)] = 1
    hardness: Annotated[float, Field(ge=0, le=1)] = 1
    nib: Literal["round", "square", "chisel"] = "round"
    nibAngle: float | None = None
    pressure: bool = False
    blend: Literal["normal", "multiply"] | None = None
    rainbow: bool | None = None


class Stroke(BaseModel):
    """One line: its points are `[x, y]`, `[x, y, pressure]` or `[x, y, pressure, ms since it began]`."""

    model_config = ConfigDict(allow_inf_nan=False)

    id: Annotated[str, Field(max_length=64)]
    brush: Brush
    points: Annotated[
        list[Annotated[list[float], Field(min_length=2, max_length=4)]], Field(min_length=1, max_length=MAX_POINTS)
    ]
    note: Annotated[str, Field(max_length=2000)] | None = None
    at: float | None = None
    stamp: Annotated[str, Field(max_length=500)] | None = None

    def xy(self) -> list[Point]:
        return [(p[0], p[1]) for p in self.points]


class Drawing(BaseModel):
    """A drawing as the page holds it: its coordinate space and its strokes, bottom first."""

    model_config = ConfigDict(allow_inf_nan=False)

    width: Annotated[float, Field(gt=0, le=20000)]
    height: Annotated[float, Field(gt=0, le=20000)]
    strokes: Annotated[list[Stroke], Field(max_length=MAX_STROKES)] = Field(default_factory=list[Stroke])


class Box(BaseModel):
    shape: Literal["box"] = "box"
    x0: float
    y0: float
    x1: float
    y1: float

    def region(self) -> Region:
        return Rect(self.x0, self.y0, self.x1, self.y1)


class Disc(BaseModel):
    shape: Literal["disc"] = "disc"
    x: float
    y: float
    r: Annotated[float, Field(gt=0)]

    def region(self) -> Region:
        return Circle(self.x, self.y, self.r)


class Outline(BaseModel):
    shape: Literal["outline"] = "outline"
    points: Annotated[list[tuple[float, float]], Field(min_length=3)]

    def region(self) -> Region:
        return Polygon(tuple(self.points))


Area = Annotated[Box | Disc | Outline, Field(discriminator="shape")]


class SheetObject(BaseModel):
    """A printed thing and where it sits, in the sheet's units."""

    id: str
    area: Area


class Tolerance(BaseModel):
    """How forgiving a part is. Lengths are shares of the sheet's width."""

    same_mark: float = 0.012  # two strokes closer than this, running the same way, are one mark gone over twice
    same_mark_overlap: Annotated[float, Field(gt=0, le=1)] = 0.6  # the share of the shorter that must be that close
    same_mark_angle: float = 25  # degrees between their directions for that
    shortest: float = 0.012  # a shorter stroke is an accidental dot, not a mark
    close_gap: float = 0.3  # a ring is closed when its ends are within this share of its own size
    reach: float = 0.025  # how far from an object a line may start or end and still join it
    fill: Annotated[float, Field(gt=0, le=1)] = 0.3  # the share of an object inked for it to count as coloured in


class _Part(BaseModel):
    id: str
    ask: str
    tolerance: Tolerance = Field(default_factory=Tolerance)


class CountMarks(_Part):
    """Draw this many marks in a place ("draw 6 sticks")."""

    kind: Literal["count_marks"] = "count_marks"
    area: Area
    expected: Annotated[int, Field(ge=0)]
    also: list[int] = Field(default_factory=list[int])  # other counts accepted, where a script allows two


class ColourObjects(_Part):
    """Colour this many of these objects in one colour ("colour 2 of the 5 apples red")."""

    kind: Literal["colour"] = "colour"
    objects: list[str]
    count: Annotated[int, Field(ge=0)]
    colour: Literal["red", "orange", "yellow", "green", "blue", "purple", "black"]


class RingObjects(_Part):
    """Ring or tick exactly these of the objects offered."""

    kind: Literal["ring"] = "ring"
    objects: list[str]
    correct: list[str]


class JoinObjects(_Part):
    """Draw a line from each object on one side to its partner."""

    kind: Literal["join"] = "join"
    pairs: dict[str, str]


class Done(_Part):
    """A drawing with no checkable answer (free drawing, tracing with no reference): any mark in the area is done."""

    kind: Literal["done"] = "done"
    area: Area


Part = Annotated[CountMarks | ColourObjects | RingObjects | JoinObjects | Done, Field(discriminator="kind")]


class Worksheet(BaseModel):
    id: str
    title: str
    width: Annotated[float, Field(gt=0)]
    height: Annotated[float, Field(gt=0)]
    objects: list[SheetObject]
    parts: list[Part]

    @model_validator(mode="after")
    def _known_objects(self) -> Worksheet:
        ids = {o.id for o in self.objects}
        if len(ids) != len(self.objects):
            raise ValueError("object ids must be unique")
        for part in self.parts:
            named: list[str] = []
            if isinstance(part, ColourObjects):
                named = part.objects
            elif isinstance(part, RingObjects):
                named = part.objects + part.correct
            elif isinstance(part, JoinObjects):
                named = [*part.pairs, *part.pairs.values()]
            if unknown := sorted(set(named) - ids):
                raise ValueError(f"part {part.id} names unknown objects: {', '.join(unknown)}")
        return self


class PartResult(BaseModel):
    part: str
    correct: bool
    score: float
    reason: str | None = None
    found: list[str] = Field(default_factory=list)  # what was read: ids of marks, objects or joins, for feedback


# ---------------------------------------------------------------- geometry


def _length(points: Sequence[Point]) -> float:
    return sum(math.dist(a, b) for a, b in pairwise(points))


def _resample(points: Sequence[Point], step: float) -> list[Point]:
    """Points no further than `step` apart along the line, so closeness does not depend on how fast it was drawn."""
    out = [points[0]]
    for a, b in pairwise(points):
        n = max(1, math.ceil(math.dist(a, b) / step))
        out.extend((a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n) for k in range(1, n + 1))
    return out


def _segment_distance(p: Point, a: Point, b: Point) -> float:
    dx, dy = b[0] - a[0], b[1] - a[1]
    length = dx * dx + dy * dy
    t = max(0.0, min(1.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / length)) if length else 0.0
    return math.dist(p, (a[0] + t * dx, a[1] + t * dy))


def _line_distance(p: Point, line: Sequence[Point]) -> float:
    if len(line) == 1:
        return math.dist(p, line[0])
    return min(_segment_distance(p, a, b) for a, b in pairwise(line))


def _bounds(points: Sequence[Point]) -> tuple[float, float, float, float]:
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    return min(xs), min(ys), max(xs), max(ys)


def _centre(points: Sequence[Point]) -> Point:
    x0, y0, x1, y1 = _bounds(points)
    return ((x0 + x1) / 2, (y0 + y1) / 2)


def _direction(points: Sequence[Point]) -> float:
    """The angle of the line's main axis, 0 to 180 degrees, whichever end it was drawn from."""
    mx = sum(p[0] for p in points) / len(points)
    my = sum(p[1] for p in points) / len(points)
    sxx = sum((p[0] - mx) ** 2 for p in points)
    syy = sum((p[1] - my) ** 2 for p in points)
    sxy = sum((p[0] - mx) * (p[1] - my) for p in points)
    return math.degrees(0.5 * math.atan2(2 * sxy, sxx - syy)) % 180


def _distance_to(point: Point, region: Region) -> float:
    if in_region(point, region):
        return 0.0
    if isinstance(region, Circle):
        return math.dist(point, (region.x, region.y)) - region.r
    if isinstance(region, Rect):
        x0, x1 = sorted((region.x0, region.x1))
        y0, y1 = sorted((region.y0, region.y1))
        return math.hypot(max(x0 - point[0], 0, point[0] - x1), max(y0 - point[1], 0, point[1] - y1))
    return _line_distance(point, [*region.points, region.points[0]])


def _region_centre(region: Region) -> Point:
    if isinstance(region, Circle):
        return (region.x, region.y)
    if isinstance(region, Rect):
        return ((region.x0 + region.x1) / 2, (region.y0 + region.y1) / 2)
    return _centre(region.points)


# ---------------------------------------------------------------- reading strokes


def marks(strokes: Sequence[Stroke], width: float, tolerance: Tolerance | None = None) -> list[list[Stroke]]:
    """The strokes grouped into marks: a line gone over again is one mark; a line crossing others is its own.

    A short dot is dropped. Two strokes are one mark when they run the same way and most of the shorter lies on the
    longer, so the fifth stick struck across four stays a fifth mark."""
    t = tolerance or Tolerance()
    near = t.same_mark * width
    step = max(near, 1e-6) / 2
    long_enough = [(s, length) for s in strokes if not s.stamp and (length := _length(s.xy())) >= t.shortest * width]
    # Counted before resampling, so a huge line is refused without being built.
    if sum(length / step + len(s.points) for s, length in long_enough) > MAX_MARK_SAMPLES:
        raise ValueError("too much drawing to count as marks")
    lines = [(s, _resample(s.xy(), step)) for s, _ in long_enough]
    group = list(range(len(lines)))

    def root(i: int) -> int:
        while group[i] != i:
            group[i] = group[group[i]]
            i = group[i]
        return i

    boxes = [_bounds(points) for _, points in lines]
    for i, (_, a) in enumerate(lines):
        for j in range(i + 1, len(lines)):
            b = lines[j][1]
            (ax0, ay0, ax1, ay1), (bx0, by0, bx1, by1) = boxes[i], boxes[j]
            if ax0 > bx1 + near or bx0 > ax1 + near or ay0 > by1 + near or by0 > ay1 + near:
                continue
            angle = abs(_direction(a) - _direction(b))
            if min(angle, 180 - angle) > t.same_mark_angle:
                continue
            short, long = (a, b) if _length(a) <= _length(b) else (b, a)
            covered = sum(1 for p in short if _line_distance(p, long) <= near)
            if covered / len(short) >= t.same_mark_overlap:
                group[root(j)] = root(i)
    found: dict[int, list[Stroke]] = {}
    for i, (stroke, _) in enumerate(lines):
        found.setdefault(root(i), []).append(stroke)
    return list(found.values())


def closed_shapes(strokes: Sequence[Stroke], width: float, tolerance: Tolerance | None = None) -> list[list[Point]]:
    """The rings: strokes, or chains of strokes drawn end to end, that come back to where they began."""
    t = tolerance or Tolerance()

    def closes(points: Sequence[Point]) -> bool:
        x0, y0, x1, y1 = _bounds(points)
        size = math.hypot(x1 - x0, y1 - y0)
        # Round enough: it has some area both ways and goes about that far round, so a there-and-back line is not a ring.
        return (
            size >= 2 * t.shortest * width
            and min(x1 - x0, y1 - y0) >= 0.25 * max(x1 - x0, y1 - y0)
            and _length(points) >= 1.9 * size
            and math.dist(points[0], points[-1]) <= t.close_gap * size
        )

    rings: list[list[Point]] = []
    open_lines: list[list[Point]] = []
    for s in strokes:
        if s.stamp or len(s.points) < 2:
            continue
        points = s.xy()
        (rings if closes(points) else open_lines).append(points)
    gap = t.reach * width
    while open_lines:
        chain = open_lines.pop(0)
        grew = True
        while grew and not closes(chain):
            grew = False
            for k, other in enumerate(open_lines):
                if math.dist(chain[-1], other[0]) <= gap:
                    chain = chain + open_lines.pop(k)
                elif math.dist(chain[-1], other[-1]) <= gap:
                    chain = chain + open_lines.pop(k)[::-1]
                else:
                    continue
                grew = True
                break
        if closes(chain):
            rings.append(chain)
    return rings


def ringed(
    strokes: Sequence[Stroke], objects: Sequence[SheetObject], width: float, tolerance: Tolerance | None = None
) -> list[str]:
    """The ids of the objects ringed or ticked: a ring round an object's middle, or a small mark on it."""
    t = tolerance or Tolerance()
    rings = closed_shapes(strokes, width, t)
    centres = {o.id: _region_centre(o.area.region()) for o in objects}
    chosen = {
        key
        for ring in rings
        for key, centre in centres.items()
        if len(ring) >= 3 and in_region(centre, Polygon(tuple(ring)))
    }
    ringed_points = {p for ring in rings for p in ring}
    for s in strokes:
        points = s.xy()
        if s.stamp or points[0] in ringed_points or _length(points) < t.shortest * width:
            continue
        middle = _centre(points)
        for o in objects:
            region = o.area.region()
            x0, y0, x1, y1 = _bounds(points)
            # A tick is small beside what it ticks; a long line passing over is not a tick.
            size = _object_size(region)
            if max(x1 - x0, y1 - y0) <= 1.3 * size and _distance_to(middle, region) <= t.reach * width:
                chosen.add(o.id)
    return [o.id for o in objects if o.id in chosen]


def _object_size(region: Region) -> float:
    if isinstance(region, Circle):
        return 2 * region.r
    if isinstance(region, Rect):
        return max(abs(region.x1 - region.x0), abs(region.y1 - region.y0))
    x0, y0, x1, y1 = _bounds(region.points)
    return max(x1 - x0, y1 - y0)


def joins(
    strokes: Sequence[Stroke], objects: Sequence[SheetObject], width: float, tolerance: Tolerance | None = None
) -> list[tuple[str, str]]:
    """The pairs of objects joined by a line from one to the other, each pair once, ids in order."""
    t = tolerance or Tolerance()

    def at(point: Point) -> str | None:
        near = [(_distance_to(point, o.area.region()), o.id) for o in objects]
        distance, key = min(near, default=(math.inf, ""))
        return key if distance <= t.reach * width else None

    found: set[tuple[str, str]] = set()
    for s in strokes:
        if s.stamp or len(s.points) < 2:
            continue
        points = s.xy()
        a, b = at(points[0]), at(points[-1])
        if a and b and a != b:
            found.add((a, b) if a < b else (b, a))
    return sorted(found)


def colour_name(hex_colour: str) -> str:
    """The everyday name of a `#rrggbb` colour: red, orange, yellow, green, blue, purple or black."""
    r, g, b = (int(hex_colour[i : i + 2], 16) / 255 for i in (1, 3, 5))
    hue, lightness, saturation = colorsys.rgb_to_hls(r, g, b)
    if lightness < 0.18 or saturation < 0.15:
        return "black"
    degrees = hue * 360
    for limit, name in ((15, "red"), (40, "orange"), (70, "yellow"), (170, "green"), (255, "blue"), (335, "purple")):
        if degrees < limit:
            return name
    return "red"


def coverage(strokes: Sequence[Stroke], region: Region, grid: int = 24) -> dict[str, float]:
    """The share of `region` inked in each colour, later strokes over earlier ones, sampled on a `grid` across it."""
    if isinstance(region, Circle):
        box = (region.x - region.r, region.y - region.r, region.x + region.r, region.y + region.r)
    elif isinstance(region, Rect):
        box = _bounds([(region.x0, region.y0), (region.x1, region.y1)])
    else:
        box = _bounds(region.points)
    x0, y0, x1, y1 = box
    cells = [
        p
        for i in range(grid)
        for j in range(grid)
        if in_region(p := (x0 + (x1 - x0) * (i + 0.5) / grid, y0 + (y1 - y0) * (j + 0.5) / grid), region)
    ]
    painted: list[str | None] = [None] * len(cells)
    # Newest first: a cell takes the first colour that reaches it and is not looked at again, so going over a
    # shape many times costs little. Running out of the budget is an error, never a part-read answer: older
    # colours not yet reached would read as not there.
    blank = list(range(len(cells)))
    budget = MAX_COVERAGE_CHECKS
    for s in reversed(strokes):
        if not blank:
            break
        if s.stamp:
            continue
        points = s.xy()
        half = s.brush.width / 2
        sx0, sy0, sx1, sy1 = _bounds(points)
        if sx0 - half > x1 or sx1 + half < x0 or sy0 - half > y1 or sy1 + half < y0:
            continue
        name = "rainbow" if s.brush.rainbow else colour_name(s.brush.colour)
        segments = list(pairwise(points)) or [(points[0], points[0])]
        for a, b in reversed(segments):
            low_x, high_x = min(a[0], b[0]) - half, max(a[0], b[0]) + half
            low_y, high_y = min(a[1], b[1]) - half, max(a[1], b[1]) + half
            if low_x > x1 or high_x < x0 or low_y > y1 or high_y < y0:
                continue
            budget -= len(blank)
            if budget < 0:
                raise ValueError("too much drawing to read the colouring")
            left: list[int] = []
            for k in blank:
                cell = cells[k]
                if low_x <= cell[0] <= high_x and low_y <= cell[1] <= high_y and _segment_distance(cell, a, b) <= half:
                    painted[k] = name
                else:
                    left.append(k)
            blank = left
            if not blank:
                break
    shares: dict[str, float] = {}
    for name in painted:
        if name:
            shares[name] = shares.get(name, 0) + 1 / len(cells)
    return shares


# ---------------------------------------------------------------- marking


def _count_result(part: str, found: list[str], expected: int) -> PartResult:
    n = len(found)
    if n == expected:
        return PartResult(part=part, correct=True, score=1, found=found)
    reason = "off_by_one" if abs(n - expected) == 1 else "too_few" if n < expected else "too_many"
    share = max(0.0, 1 - abs(n - expected) / max(expected, 1))
    return PartResult(part=part, correct=False, score=share, reason=reason, found=found)


def _set_result(part: str, found: set[_K], wanted: set[_K], wrong: str, name: Callable[[_K], str]) -> PartResult:
    right = len(found & wanted)
    score_ = right / len(found | wanted) if found | wanted else 1.0
    reason = None if found == wanted else ("too_few" if found < wanted else wrong)
    return PartResult(part=part, correct=found == wanted, score=score_, reason=reason, found=sorted(map(name, found)))


def score(sheet: Worksheet, drawing: Drawing) -> list[PartResult]:
    """Marks every part of the sheet from the strokes. The drawing must be in the sheet's units."""
    if (drawing.width, drawing.height) != (sheet.width, sheet.height):
        raise ValueError("the drawing is not the size of the sheet")
    if sum(len(s.points) for s in drawing.strokes) > MAX_SCORED_POINTS:
        raise ValueError("there is too much drawing on the sheet to mark")
    strokes = drawing.strokes
    by_id = {o.id: o for o in sheet.objects}
    results: list[PartResult] = []
    for part in sheet.parts:
        t = part.tolerance
        if isinstance(part, CountMarks):
            region = part.area.region()
            # Only what is in the part's place is compared, so colouring elsewhere costs nothing here.
            inside = [s for s in strokes if in_region(_centre(s.xy()), region)]
            try:
                here = marks(inside, sheet.width, t)
            except ValueError:  # a box scribbled over is an answer, and it is not this many marks
                results.append(PartResult(part=part.id, correct=False, score=0, reason="too_many"))
                continue
            expected = min([part.expected, *part.also], key=lambda n: abs(n - len(here)))
            results.append(_count_result(part.id, [m[0].id for m in here], expected))
        elif isinstance(part, Done):
            region = part.area.region()
            drawn = [s.id for s in strokes if not s.stamp and any(in_region(p, region) for p in s.xy())]
            results.append(
                PartResult(
                    part=part.id,
                    correct=bool(drawn),
                    score=1 if drawn else 0,
                    reason=None if drawn else "empty",
                    found=drawn,
                )
            )
        elif isinstance(part, ColourObjects):
            try:
                shares_of = {key: coverage(strokes, by_id[key].area.region()) for key in part.objects}
            except ValueError:  # scribbled over far more than colouring in takes
                results.append(PartResult(part=part.id, correct=False, score=0, reason="too_many"))
                continue
            filled = {
                key: max(shares, key=lambda name: shares[name])
                for key, shares in shares_of.items()
                if shares and sum(shares.values()) >= t.fill
            }
            right = [key for key, name in filled.items() if name == part.colour]
            if len(right) != part.count and len(filled) == part.count:
                results.append(
                    PartResult(part=part.id, correct=False, score=0, reason="wrong_colour", found=sorted(filled))
                )
            else:
                result = _count_result(part.id, sorted(right), part.count)
                if result.correct and len(filled) != part.count:  # the right number in the colour, others coloured too
                    result = result.model_copy(update={"correct": False, "score": 0.5, "reason": "too_many"})
                results.append(result)
        elif isinstance(part, RingObjects):
            offered = [by_id[key] for key in part.objects]
            found = set(ringed(strokes, offered, sheet.width, t))
            results.append(_set_result(part.id, found, set(part.correct), "wrong_objects", str))
        else:
            involved = [by_id[key] for key in dict.fromkeys([*part.pairs, *part.pairs.values()])]
            made = set(joins(strokes, involved, sheet.width, t))
            # Compared as pairs: ids are free text, so a joined-up name could mean two different pairs.
            wanted = {(a, b) if a < b else (b, a) for a, b in part.pairs.items()}
            result = _set_result(part.id, made, wanted, "wrong_join", "-".join)
            if result.reason == "too_few":
                result = result.model_copy(update={"reason": "missing_join"})
            results.append(result)
    return results
