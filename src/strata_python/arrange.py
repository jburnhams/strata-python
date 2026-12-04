"""Where the dots of a picture go, so every app draws the same count the same way.

A counting round shows a few dots and asks how many, and the answer depends on how they are laid out: a line is read
at a glance, an array by its rows, a circle by counting round, and scattered dots by counting one at a time. This is
the layout, as points in the unit square (x across, y down, 0 to 1), computed on the server from a seed so a round
repeats exactly and the picture is drawn by the browser from the points alone (`DotArrangement` in strata-react).

    arrange("array", 7, seed=3)     # [(x, y), ...] seven points: rows of three, three, then one
    KINDS                           # ("line", "array", "circle", "scattered")

Points keep a margin of 0.08 from every edge, so a dot drawn with a radius fits the picture. "scattered" is the only
kind that uses the seed: random points with a minimum gap that shrinks as the count grows (0.7 / (sqrt(n) + 1)), placed
one at a time with a few hundred tries per dot. A run that jams is started again from the seed's next draws; only a
layout that jams every run raises `ValueError`, rather than returning a crowded picture.
"""

from __future__ import annotations

import math
import random
from typing import Literal

Kind = Literal["line", "array", "circle", "scattered"]
KINDS: tuple[Kind, ...] = ("line", "array", "circle", "scattered")
MAX_COUNT = 100
MARGIN = 0.08
_TRIES = 400
_RESTARTS = 50
_ROUND = 3


def arrange(kind: Kind, count: int, seed: int = 0) -> list[tuple[float, float]]:
    """The points of `count` dots in `kind`'s arrangement, in the order a child counts them.

    A line, an array and scattered dots are in reading order (left to right, top to bottom); a circle starts at the top
    and goes clockwise.
    """
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {', '.join(KINDS)}, not {kind!r}")
    if type(count) is not int or not 0 <= count <= MAX_COUNT:  # a bool or a float is not a count of dots
        raise ValueError(f"count must be a whole number from 0 to {MAX_COUNT}, not {count!r}")
    if count == 0:
        return []
    if kind == "line":
        return _line(count)
    if kind == "array":
        return _array(count)
    if kind == "circle":
        return _circle(count)
    return _scattered(count, seed)


def _spread(n: int) -> list[float]:
    """`n` positions evenly across the margin, centred when there is only one."""
    if n == 1:
        return [0.5]
    span = 1 - 2 * MARGIN
    return [MARGIN + span * i / (n - 1) for i in range(n)]


def _line(count: int) -> list[tuple[float, float]]:
    return [(_round(x), 0.5) for x in _spread(count)]


def _array(count: int) -> list[tuple[float, float]]:
    # Columns are the square root rounded up, so 4 is 2 by 2, 6 is three then three and 7 is three, three, then one:
    # every row holds that many dots at most and only the last may be short, as a child counting row by row expects.
    cols = math.ceil(math.sqrt(count))
    rows = math.ceil(count / cols)
    xs = _spread(cols)
    ys = _spread(rows)
    return [(_round(xs[i % cols]), _round(ys[i // cols])) for i in range(count)]


def _circle(count: int) -> list[tuple[float, float]]:
    # Starts at the top and goes clockwise, so a child counting round finds the first dot without searching.
    radius = 0.5 - MARGIN - 0.02
    if count == 1:
        return [(0.5, 0.5)]
    return [
        (
            _round(0.5 + radius * math.sin(2 * math.pi * i / count)),
            _round(0.5 - radius * math.cos(2 * math.pi * i / count)),
        )
        for i in range(count)
    ]


def _scattered(count: int, seed: int, tries: int = _TRIES, restarts: int = _RESTARTS) -> list[tuple[float, float]]:
    # Random sequential placement jams near the densest packing, so one dot can find no room after many tries. A
    # jammed run is started again from the seed's next draws rather than refused: a supported count must always
    # come back, and only a count that cannot fit in the square (none up to MAX_COUNT) raises.
    rng = random.Random(seed)  # noqa: S311 - a seeded layout, not a secret
    gap = 0.7 / (math.sqrt(count) + 1)
    low, high = MARGIN, 1 - MARGIN
    for _ in range(restarts):
        points: list[tuple[float, float]] = []
        for _ in range(count):
            for _ in range(tries):
                x, y = rng.uniform(low, high), rng.uniform(low, high)
                if all((x - px) ** 2 + (y - py) ** 2 >= gap * gap for px, py in points):
                    points.append((_round(x), _round(y)))
                    break
            else:
                break  # jammed: this run is abandoned and the next one starts from the same generator
        else:
            # Reading order, so the same set of dots always comes back the same way whatever order it was placed in.
            return sorted(points, key=lambda p: (p[1], p[0]))
    raise ValueError(f"cannot scatter {count} dots with seed {seed}: the square jammed in {restarts} runs")


def _round(v: float) -> float:
    return round(v, _ROUND)
