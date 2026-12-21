"""Reading strokes: marks, rings, ticks, joins, colouring, and the marking of a sheet, on deliberately wobbly lines."""

import math
import random

import pytest

from strata_python import ink
from strata_python.ink import (
    Box,
    Brush,
    ColourObjects,
    CountMarks,
    Disc,
    Done,
    Drawing,
    JoinObjects,
    Outline,
    RingObjects,
    SheetObject,
    Stroke,
    Worksheet,
)

_ids = iter(range(10_000))


def line(a: tuple[float, float], b: tuple[float, float], colour: str = "#1b1b1f", width: float = 6) -> Stroke:
    """A hand's line from a to b: twenty points that wobble a few units."""
    rng = random.Random(f"{a}{b}")  # noqa: S311 - a seeded wobble, not a secret
    points = [
        [a[0] + (b[0] - a[0]) * i / 19 + rng.uniform(-2, 2), a[1] + (b[1] - a[1]) * i / 19 + rng.uniform(-2, 2)]
        for i in range(20)
    ]
    return Stroke(id=f"s{next(_ids)}", brush=Brush(colour=colour, width=width), points=points)


def loop(x: float, y: float, r: float, turn: float = 0.95) -> Stroke:
    """A child's ring: nearly all the way round, not quite a circle."""
    points = [
        [x + r * (1 + 0.1 * math.sin(3 * a)) * math.cos(a), y + 0.8 * r * math.sin(a)]
        for a in (2 * math.pi * turn * i / 40 for i in range(41))
    ]
    return Stroke(id=f"s{next(_ids)}", brush=Brush(), points=points)


def test_a_line_gone_over_again_is_one_mark_and_a_crossing_one_is_not() -> None:
    sticks = [line((100 + 40 * i, 100), (100 + 40 * i, 220)) for i in range(4)]
    again = line((101, 110), (101, 215))
    across = line((70, 200), (250, 120))
    dot = Stroke(id="dot", brush=Brush(), points=[[500, 500], [501, 501]])
    found = ink.marks([*sticks, again, across, dot], 1000)
    assert sorted(len(m) for m in found) == [1, 1, 1, 1, 2]


def test_rings_closed_shapes_and_there_and_back_lines() -> None:
    assert len(ink.closed_shapes([loop(300, 300, 60)], 1000)) == 1
    assert not ink.closed_shapes([line((0, 0), (200, 0)), line((200, 4), (0, 4))], 1000)
    assert not ink.closed_shapes([loop(300, 300, 60, turn=0.5)], 1000)
    square = [line((0, 0), (100, 0)), line((102, 2), (100, 100)), line((0, 101), (100, 100)), line((0, 100), (2, 2))]
    assert len(ink.closed_shapes(square, 1000)) == 1


def test_a_ring_or_a_tick_chooses_an_object_and_a_passing_line_does_not() -> None:
    objects = [SheetObject(id=k, area=Disc(x=x, y=100, r=40)) for k, x in (("a", 100), ("b", 300), ("c", 500))]
    tick = Stroke(id="tick", brush=Brush(), points=[[285, 100], [300, 118], [325, 75]])
    passing = line((420, 100), (900, 100))
    assert ink.ringed([loop(100, 100, 55), tick, passing], objects, 1000) == ["a", "b"]


def test_joins_reach_from_one_object_to_another() -> None:
    objects = [
        SheetObject(id="left", area=Box(x0=0, y0=0, x1=100, y1=100)),
        SheetObject(id="right", area=Outline(points=[(400, 0), (500, 0), (500, 100), (400, 100)])),
    ]
    assert ink.joins([line((115, 50), (390, 60))], objects, 1000) == [("left", "right")]
    assert ink.joins([line((95, 50), (250, 60))], objects, 1000) == []
    assert ink.joins([line((10, 10), (90, 90))], objects, 1000) == []


@pytest.mark.parametrize(
    ("hex_colour", "name"),
    [
        ("#d92d20", "red"),
        ("#f97316", "orange"),
        ("#f5b301", "yellow"),
        ("#ffe600", "yellow"),
        ("#1f9d55", "green"),
        ("#2563eb", "blue"),
        ("#7c3aed", "purple"),
        ("#1b1b1f", "black"),
        ("#ff0033", "red"),
    ],
)
def test_colour_names(hex_colour: str, name: str) -> None:
    assert ink.colour_name(hex_colour) == name


def scribble(x: float, y: float, r: float, colour: str) -> list[Stroke]:
    return [line((x - r, y + dy), (x + r, y + dy), colour, 14) for dy in range(int(-r), int(r) + 1, 16)]


def sheet() -> Worksheet:
    apples = [SheetObject(id=f"apple{i}", area=Disc(x=100 + 150 * i, y=400, r=50)) for i in range(5)]
    numbers = [SheetObject(id=k, area=Disc(x=x, y=y, r=40)) for k, x, y in (("two", 200, 650), ("group", 700, 650))]
    return Worksheet(
        id="s",
        title="Sheet",
        width=1000,
        height=700,
        objects=apples + numbers,
        parts=[
            CountMarks(id="count", ask="Draw 3 sticks", area=Box(x0=0, y0=0, x1=1000, y1=250), expected=3),
            ColourObjects(id="colour", ask="Colour 2 red", objects=[a.id for a in apples], count=2, colour="red"),
            RingObjects(id="ring", ask="Ring the group", objects=["two", "group"], correct=["group"]),
            JoinObjects(id="join", ask="Join them", pairs={"two": "group"}),
        ],
    )


def draw(*strokes: Stroke) -> Drawing:
    return Drawing(width=1000, height=700, strokes=list(strokes))


def test_a_right_sheet_scores_every_part() -> None:
    sticks = [line((100 + 50 * i, 60), (100 + 50 * i, 180)) for i in range(3)]
    colouring = scribble(100, 400, 45, "#d92d20") + scribble(250, 400, 45, "#d92d20")
    results = ink.score(sheet(), draw(*sticks, *colouring, loop(700, 650, 46), line((245, 650), (655, 650))))
    assert [(r.part, r.correct, r.reason) for r in results] == [
        ("count", True, None),
        ("colour", True, None),
        ("ring", True, None),
        ("join", True, None),
    ]


def test_near_misses_are_named() -> None:
    sticks = [line((100 + 50 * i, 60), (100 + 50 * i, 180)) for i in range(2)]
    blue = scribble(100, 400, 45, "#2563eb") + scribble(250, 400, 45, "#2563eb")
    reasons = {r.part: r.reason for r in ink.score(sheet(), draw(*sticks, *blue, loop(200, 650, 46)))}
    assert reasons == {"count": "off_by_one", "colour": "wrong_colour", "ring": "wrong_objects", "join": "missing_join"}
    extra = scribble(100, 400, 45, "#d92d20") + scribble(250, 400, 45, "#d92d20") + scribble(400, 400, 45, "#2563eb")
    assert ink.score(sheet(), draw(*extra))[1].reason == "too_many"
    assert ink.score(sheet(), draw())[1].reason == "too_few"


def test_the_drawing_must_fit_the_sheet_and_parts_name_real_objects() -> None:
    with pytest.raises(ValueError, match="size of the sheet"):
        ink.score(sheet(), Drawing(width=10, height=10))
    with pytest.raises(ValueError, match="unknown objects: ghost"):
        Worksheet(
            id="s",
            title="t",
            width=1,
            height=1,
            objects=[],
            parts=[RingObjects(id="r", ask="?", objects=["ghost"], correct=[])],
        )
    with pytest.raises(ValueError, match="finite"):
        Stroke(id="s", brush=Brush(), points=[[math.nan, 0]])


def test_a_second_accepted_count_and_free_drawing_that_only_has_to_be_done() -> None:
    area = Box(x0=0, y0=0, x1=1000, y1=700)
    free = Worksheet(
        id="f",
        title="f",
        width=1000,
        height=700,
        objects=[],
        parts=[CountMarks(id="n", ask="3 or 4", area=area, expected=3, also=[4]), Done(id="d", ask="Draw", area=area)],
    )
    sticks = [line((100 + 50 * i, 60), (100 + 50 * i, 180)) for i in range(4)]
    assert [r.correct for r in ink.score(free, draw(*sticks))] == [True, True]
    assert [r.reason for r in ink.score(free, draw())] == ["too_few", "empty"]


def test_marking_refuses_or_bounds_far_more_drawing_than_a_child_makes() -> None:
    box = Box(x0=0, y0=0, x1=1000, y1=700)
    sheet = Worksheet(
        id="s",
        title="S",
        width=1000,
        height=700,
        objects=[],
        parts=[CountMarks(id="n", ask="Draw 2", area=box, expected=2)],
    )
    zigzag = Stroke(id="z", brush=Brush(), points=[[1000 * (i % 2), 350] for i in range(200)])
    with pytest.raises(ValueError, match="too much drawing to count"):
        ink.marks([zigzag], 1000)
    [result] = ink.score(sheet, Drawing(width=1000, height=700, strokes=[zigzag]))
    assert (result.correct, result.reason) == (False, "too_many")
    dots = [Stroke(id=f"d{i}", brush=Brush(), points=[[1, 1]] * 20_000) for i in range(6)]
    with pytest.raises(ValueError, match="too much drawing on the sheet"):
        ink.score(sheet, Drawing(width=1000, height=700, strokes=dots))


def test_joins_between_ids_with_hyphens_stay_apart() -> None:
    objects = [
        SheetObject(id=key, area=Disc(x=x, y=y, r=20))
        for key, x, y in (("a-b", 100, 100), ("c", 300, 100), ("a", 100, 300), ("b-c", 300, 300))
    ]
    part = JoinObjects(id="j", ask="Join", pairs={"a-b": "c", "a": "b-c"})
    sheet = Worksheet(id="s", title="S", width=1000, height=700, objects=objects, parts=[part])
    [result] = ink.score(sheet, Drawing(width=1000, height=700, strokes=[line((100, 100), (300, 100))]))
    assert (result.correct, result.score, result.reason) == (False, 0.5, "missing_join")


def test_colouring_keeps_the_newest_colour_and_looks_at_a_bounded_number_of_segments() -> None:
    disc = Disc(x=100, y=100, r=30).region()
    red = Stroke(id="r", brush=Brush(colour="#dc2626", width=200), points=[[100, 100], [101, 100]])
    blue = Stroke(id="b", brush=Brush(colour="#2563eb", width=200), points=[[100, 100], [101, 100]])
    assert list(ink.coverage([red, blue], disc)) == ["blue"]


def test_colouring_refuses_rather_than_half_reading_far_more_drawing_than_colouring_takes() -> None:
    # An older red under a great many newer segments that cover nothing: the red is never reached.
    disc = Disc(x=100, y=100, r=30)
    red = Stroke(id="r", brush=Brush(colour="#dc2626", width=200), points=[[100, 100], [101, 100]])
    idle = Stroke(id="i", brush=Brush(width=0.001), points=[[100, 100]] * 12_000)
    with pytest.raises(ValueError, match="too much drawing to read"):
        ink.coverage([red, idle], disc.region())
    part = ColourObjects(id="c", ask="Colour it red", objects=["a"], count=1, colour="red")
    objects = [SheetObject(id="a", area=disc)]
    sheet = Worksheet(id="s", title="S", width=1000, height=700, objects=objects, parts=[part])
    [result] = ink.score(sheet, Drawing(width=1000, height=700, strokes=[red, idle]))
    assert (result.correct, result.reason) == (False, "too_many")
