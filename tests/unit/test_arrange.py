"""arrange: the dot layouts a counting round draws, checked by what a child would see (rows, spacing, a full circle)."""

import itertools
import math

import pytest

from strata_python.arrange import KINDS, MARGIN, _scattered, arrange


def _rows(points: list[tuple[float, float]]) -> dict[float, int]:
    counts: dict[float, int] = {}
    for _x, y in points:
        counts[y] = counts.get(y, 0) + 1
    return counts


def _dist(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("count", range(0, 21))
def test_every_kind_gives_the_count_inside_the_margin(kind, count):
    points = arrange(kind, count, seed=5)
    assert len(points) == count
    for x, y in points:
        assert MARGIN - 1e-9 <= x <= 1 - MARGIN + 1e-9
        assert MARGIN - 1e-9 <= y <= 1 - MARGIN + 1e-9


def test_zero_dots_is_no_points():
    assert arrange("array", 0) == []


def test_a_line_is_one_row_evenly_spaced():
    points = arrange("line", 5)
    assert {y for _, y in points} == {0.5}
    gaps = [round(b[0] - a[0], 6) for a, b in itertools.pairwise(points)]
    assert gaps == [gaps[0]] * 4
    assert arrange("line", 1) == [(0.5, 0.5)]


def test_an_array_fills_rows_of_the_square_root_and_is_short_only_at_the_end():
    assert _rows(arrange("array", 4)) == {0.08: 2, 0.92: 2}
    assert sorted(_rows(arrange("array", 6)).values()) == [3, 3]
    seven = _rows(arrange("array", 7))
    assert [seven[y] for y in sorted(seven)] == [3, 3, 1]


def test_a_circle_is_evenly_spaced_round_from_the_top():
    points = arrange("circle", 8)
    centre = (0.5, 0.5)
    radii = [_dist(p, centre) for p in points]
    assert max(radii) - min(radii) < 1e-2
    first = points[0]
    assert first[0] == pytest.approx(0.5, abs=1e-3)  # the top, where counting starts
    assert first[1] < 0.5
    side = [_dist(a, b) for a, b in itertools.pairwise([*points, points[0]])]  # the closing edge too
    assert max(side) - min(side) < 1e-2


def test_scattered_dots_keep_a_gap_from_each_other():
    for count in range(2, 21):
        for seed in range(30):
            points = arrange("scattered", count, seed=seed)
            gap = 0.7 / (math.sqrt(count) + 1)
            for i, a in enumerate(points):
                for b in points[i + 1 :]:
                    assert _dist(a, b) >= gap - 1e-3


def test_scattered_is_the_same_for_the_same_seed_and_differs_between_seeds():
    assert arrange("scattered", 9, seed=4) == arrange("scattered", 9, seed=4)
    assert arrange("scattered", 9, seed=4) != arrange("scattered", 9, seed=5)


def test_scattered_points_come_back_in_reading_order():
    points = arrange("scattered", 12, seed=2)
    assert points == sorted(points, key=lambda p: (p[1], p[0]))


def test_a_hundred_dots_with_a_seed_that_jams_its_first_run_still_come_back():
    # The first run of seed 55 jams at dot 99; a supported count must come back from a later run, not raise.
    assert len(arrange("scattered", 100, seed=55)) == 100


def test_a_layout_that_jams_every_run_is_refused_rather_than_crowded():
    # A dot that finds no free spot within its tries stops the layout with an error, never a crowded picture.
    with pytest.raises(ValueError, match="cannot scatter 20 dots"):
        _scattered(20, seed=1, tries=1, restarts=3)
    assert len(_scattered(20, seed=1)) == 20


@pytest.mark.parametrize("count", [-1, 101, 2.5, True, "3"])
def test_a_count_it_cannot_draw_is_refused(count):
    with pytest.raises(ValueError, match="count must be"):
        arrange("line", count)  # type: ignore[arg-type]


def test_an_unknown_kind_is_refused():
    with pytest.raises(ValueError, match="kind must be"):
        arrange("spiral", 3)  # type: ignore[arg-type]
