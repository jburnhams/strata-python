"""Square grid mazes: carving, ways through, and the turns a walker is asked for. Seeded by the caller's `Random`.

A maze of `size` x `size` rooms is drawn on a `2 * size + 1` square of cells, so a wall is a cell like any other and a
game that builds it in 3D needs one rule: a `#` is solid. Rooms are the cells with two odd numbers; the cell between two
rooms is where a passage, a gate or a removed wall is. A cell is `(x, y)` with y going south, and a grid is its rows.

What a level is (traps, keys, how many splits) is the game's to say, not this module's."""

from __future__ import annotations

import itertools
import random
from collections import deque
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from typing import Literal

from strata_python.search import anneal_state

__all__ = [
    "HEADINGS",
    "Aim",
    "Cell",
    "Design",
    "Heading",
    "Turn",
    "carve",
    "choices",
    "dead_ends",
    "design",
    "facing",
    "heading",
    "neighbours",
    "open_walls",
    "rooms",
    "shortest_path",
    "step",
    "turn",
]

Cell = tuple[int, int]
Heading = Literal["north", "east", "south", "west"]
Turn = Literal["ahead", "right", "back", "left"]

HEADINGS: tuple[Heading, ...] = ("north", "east", "south", "west")  # clockwise, which `turn` leans on
_STEPS: dict[Heading, Cell] = {"north": (0, -1), "east": (1, 0), "south": (0, 1), "west": (-1, 0)}
_TURNS: tuple[Turn, ...] = ("ahead", "right", "back", "left")
WALL, FLOOR = "#", "."


def step(cell: Cell, way: Heading) -> Cell:
    dx, dy = _STEPS[way]
    return cell[0] + dx, cell[1] + dy


def rooms(size: int) -> list[Cell]:
    return [(2 * x + 1, 2 * y + 1) for y in range(size) for x in range(size)]


def neighbours(grid: Sequence[str], cell: Cell) -> list[Cell]:
    """The open cells beside this one, in the order of `HEADINGS`."""
    return [
        (x, y)
        for x, y in (step(cell, way) for way in HEADINGS)
        if 0 <= y < len(grid) and 0 <= x < len(grid[y]) and grid[y][x] != WALL
    ]


def carve(size: int, rng: random.Random, *, winding: float = 1.0) -> list[str]:
    """A maze with exactly one way between any two rooms.

    `winding` is how often it grows from the newest room: 1 gives long wandering ways with few splits, 0 gives many short
    dead ends."""
    if size < 2:
        raise ValueError("A maze needs at least 2 rooms each way.")
    side = 2 * size + 1
    grid = [[WALL] * side for _ in range(side)]
    every = rooms(size)
    first = rng.choice(every)
    grid[first[1]][first[0]] = FLOOR
    growing, seen = [first], {first}
    inside = set(every)
    while growing:
        at = len(growing) - 1 if rng.random() < winding else rng.randrange(len(growing))
        x, y = growing[at]
        ahead = [c for c in ((x, y - 2), (x + 2, y), (x, y + 2), (x - 2, y)) if c in inside and c not in seen]
        if not ahead:
            growing.pop(at)
            continue
        nx, ny = rng.choice(ahead)
        seen.add((nx, ny))
        grid[ny][nx] = grid[(y + ny) // 2][(x + nx) // 2] = FLOOR
        growing.append((nx, ny))
    return ["".join(row) for row in grid]


def open_walls(grid: Sequence[str], count: int, rng: random.Random) -> list[str]:
    """The maze with `count` walls between rooms taken down, so there is a way round something. Fewer if it has fewer."""
    side = len(grid)
    walls = [(x, y) for y in range(1, side - 1) for x in range(1, side - 1) if (x + y) % 2 and grid[y][x] == WALL]
    rows = [list(row) for row in grid]
    for x, y in rng.sample(walls, min(count, len(walls))):
        rows[y][x] = FLOOR
    return ["".join(row) for row in rows]


def dead_ends(grid: Sequence[str], size: int) -> list[Cell]:
    return [cell for cell in rooms(size) if len(neighbours(grid, cell)) == 1]


def shortest_path(grid: Sequence[str], a: Cell, b: Cell, shut: Collection[Cell] = ()) -> list[Cell] | None:
    """The cells from `a` to `b`, both included, treading on nothing in `shut`; None when there is no way."""
    x, y = a
    if a in shut or not (0 <= y < len(grid) and 0 <= x < len(grid[y])) or grid[y][x] == WALL:
        return None
    before: dict[Cell, Cell] = {}
    queue = deque([a])
    while queue:
        here = queue.popleft()
        if here == b:
            way = [here]
            while way[-1] != a:
                way.append(before[way[-1]])
            return way[::-1]
        for there in neighbours(grid, here):
            if there != a and there not in before and there not in shut:
                before[there] = here
                queue.append(there)
    return None


def heading(a: Cell, b: Cell) -> Heading:
    """Which way it is from a cell to the one beside it."""
    for way in HEADINGS:
        if step(a, way) == b:
            return way
    raise ValueError(f"{b} is not beside {a}.")


def turn(facing: Heading, to: Heading) -> Turn:
    return _TURNS[(HEADINGS.index(to) - HEADINGS.index(facing)) % 4]


def choices(grid: Sequence[str], walk: Sequence[Cell], facing: Heading) -> list[tuple[Cell, Turn, int]]:
    """The splits along a walk: where, which way to turn there, and how many ways there were to choose from.

    A walker follows bends by itself, so only a cell with more than one way on is a choice. The way just come does not
    count, except at the start, where there is none."""
    asked: list[tuple[Cell, Turn, int]] = []
    face, came = facing, None
    for here, there in itertools.pairwise(walk):
        ways = [c for c in neighbours(grid, here) if c != came]
        to = heading(here, there)
        if len(ways) > 1:
            asked.append((here, turn(face, to), len(ways)))
        face, came = to, here
    return asked


def facing(grid: Sequence[str], start: Cell) -> Heading:
    """The way a walker is put down facing: the first open one."""
    ways = neighbours(grid, start)
    if not ways:
        raise ValueError(f"{start} has no open way to face.")
    return heading(start, ways[0])


@dataclass(frozen=True)
class Aim:
    """What a maze should be like. `choices` is the splits on the shortest way; `length` its steps between cells, left to
    chance when None; `loops` the walls taken down to give a second way round."""

    choices: int
    length: int | None = None
    loops: int = 0


@dataclass(frozen=True)
class Design:
    grid: list[str]
    start: Cell
    goal: Cell
    walk: list[Cell]
    choices: int
    error: int  # how far it is from the aim: 0 is exact


_State = tuple[tuple[str, ...], Cell, Cell]


def _reshape(grid: tuple[str, ...], rng: random.Random) -> tuple[str, ...]:
    """Takes one wall down and puts one passage up on the loop that makes, so every room is still reached and there are
    as many ways round as before."""
    side = len(grid)
    between = [(x, y) for y in range(1, side - 1) for x in range(1, side - 1) if (x + y) % 2]
    shut = [c for c in between if grid[c[1]][c[0]] == WALL]
    if not shut:
        return grid
    x, y = rng.choice(shut)
    a, b = ((x, y - 1), (x, y + 1)) if y % 2 == 0 else ((x - 1, y), (x + 1, y))
    loop = shortest_path(grid, a, b)
    if loop is None:  # pragma: no cover - a carved maze is all joined up
        return grid
    cx, cy = rng.choice([c for c in loop if (c[0] + c[1]) % 2])
    rows = [list(row) for row in grid]
    rows[y][x], rows[cy][cx] = FLOOR, WALL
    return tuple("".join(row) for row in rows)


def design(size: int, aim: Aim, rng: random.Random, *, iters: int = 600) -> Design:
    """The maze nearest to an aim, found by annealing: each move reshapes a wall or moves the start or the goal.

    The start is on the outside edge and the goal is a dead end where there is one. The same generator state gives the
    same maze."""
    if size < 2:
        raise ValueError(f"A maze is at least 2 rooms wide, not {size}.")
    every = rooms(size)
    last = 2 * size - 1
    edge = [c for c in every if 1 in c or last in c]

    def settle(grid: tuple[str, ...], start: Cell, goal: Cell) -> Cell:
        # Held to as a rule rather than scored, so the goal is a dead end however short the search.
        ends = [c for c in dead_ends(grid, size) if c != start]
        return goal if not ends or goal in ends else rng.choice(ends)

    def measure(state: _State) -> tuple[int, list[Cell]]:
        grid, start, goal = state
        walk = shortest_path(grid, start, goal) or []
        asked = len(choices(grid, walk, facing(grid, start)))
        error = 10 * abs(asked - aim.choices)
        if aim.length is not None:
            error += abs(len(walk) - 1 - aim.length)
        return error, walk

    def move(state: _State, _step: int, _temperature: float) -> _State | None:
        grid, start, goal = state
        roll = rng.random()
        if roll < 0.6:
            grid = _reshape(grid, rng)
            return grid, start, settle(grid, start, goal)
        if roll < 0.8:
            start = rng.choice(edge)
        else:
            goal = rng.choice(every)
        return None if start == goal else (grid, start, settle(grid, start, goal))

    grid = tuple(open_walls(carve(size, rng), aim.loops, rng))
    start = rng.choice(edge)
    goal = rng.choice([c for c in every if c != start])
    state, _ = anneal_state(
        (grid, start, settle(grid, start, goal)),
        move,
        lambda s: -float(measure(s)[0]),
        iters=iters,
        t0=6.0,
        schedule="linear",
        rng=rng,
    )
    grid, start, goal = state
    error, walk = measure(state)
    asked = len(choices(grid, walk, facing(grid, start)))
    return Design(list(grid), start, goal, walk, asked, error)
