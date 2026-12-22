"""Building with rods and with unit cubes (MEP stick-and-build spec): the server half of the two build boards.

Kept beside `manipulatives` (whose generator serves both) because a build is judged on its shape, not on rules about
counts. Pure standard library and pydantic, no clock.

- **Rods** are sticks laid into lattice slots, each with a colour. The build must equal the goal, by default after
  sliding it by whole lattice steps (never turning or flipping it). The build and each number box are separate parts, so
  a right count beside a wrong build still earns its share.
- **Cubes** are a height grid. `copy` and `count` send the picture as flat polygons, not as heights, so the page holds
  no total and nothing the drawing does not show; a shape with a column wholly out of sight is refused.
- **The event record** (`replay_*`) is for review; the response is the authority."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import pairwise
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, model_validator

from strata_python.exercises import Verdict
from strata_python.manipulatives import MAX_EVENTS, Slot

__all__ = [
    "CubeBuild",
    "RodBuild",
    "cube_picture",
    "cube_stimulus",
    "example_cubes",
    "example_rods",
    "grade_cubes",
    "grade_rods",
    "replay_cubes",
    "replay_rods",
    "rod_stimulus",
]

_BAD = Verdict(False, 0.0, "invalid_value")
_SIDE = 5
_TALL = 4


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Rod(_Model):
    slot: str = Field(min_length=1, max_length=20)
    colour: str | None = Field(default=None, max_length=20)


class CountBox(_Model):
    id: str = Field(min_length=1, max_length=20)
    label: str = Field(min_length=1, max_length=60)
    answer: int = Field(ge=0, le=1000)


class RodBuild(_Model):
    slots: tuple[Slot, ...] = Field(min_length=1, max_length=80)
    goal: tuple[Rod, ...] = Field(min_length=1, max_length=40)
    colours: tuple[str, ...] = Field(default=(), max_length=6)
    match: Literal["exact", "congruent"] = "congruent"
    show_model: bool = True
    counts: tuple[CountBox, ...] = Field(default=(), max_length=16)

    @model_validator(mode="after")
    def _check(self) -> RodBuild:
        ids = [s.id for s in self.slots]
        drawn = {frozenset(((s.x1, s.y1), (s.x2, s.y2))) for s in self.slots}
        if len(set(ids)) != len(ids) or len(drawn) != len(self.slots):
            raise ValueError("each slot has its own id and its own place")
        if any((s.x1, s.y1) == (s.x2, s.y2) for s in self.slots):
            raise ValueError("a slot has a length")
        if len({r.slot for r in self.goal}) != len(self.goal) or not {r.slot for r in self.goal} <= set(ids):
            raise ValueError("the goal names different, known slots")
        if len(set(self.colours)) != len(self.colours) or any(not 0 < len(c) <= 20 for c in self.colours):
            raise ValueError("colours are different names of 1 to 20 characters")
        if any((r.colour not in self.colours) if self.colours else r.colour is not None for r in self.goal):
            raise ValueError("every goal rod has one of the colours, or there are no colours")
        if len({c.id for c in self.counts}) != len(self.counts):
            raise ValueError("count boxes have their own ids")
        return self


Segment = tuple[tuple[float, float], tuple[float, float]]


def _segment(slot: Slot) -> Segment:
    a, b = sorted(((slot.x1, slot.y1), (slot.x2, slot.y2)))
    return a, b


def _pairing(options: Mapping[str, Sequence[str]]) -> bool:
    """Whether every built slot can have a goal slot of its own (augmenting paths): close slots can suit several."""
    taken: dict[str, str] = {}

    def place(slot: str, tried: set[str]) -> bool:
        for goal in options[slot]:
            if goal in tried:
                continue
            tried.add(goal)
            if goal not in taken or place(taken[goal], tried):
                taken[goal] = slot
                return True
        return False

    return all(place(slot, set()) for slot in options)


def _shifts(build: RodBuild, built: Sequence[str]) -> list[dict[str, list[str]]]:
    """For each slide that could put the built slots on the goal, which goal slots each built one then lies on."""
    goal = [r.slot for r in build.goal]
    if len(built) != len(goal):
        return []
    if build.match == "exact":
        return [{s: [s] for s in built}] if set(built) == set(goal) else []
    at = {s.id: _segment(s) for s in build.slots}
    near = 0.02 * min(abs(a[0] - b[0]) + abs(a[1] - b[1]) for a, b in at.values())

    def same(a: Segment, b: Segment, dx: float, dy: float) -> bool:
        def meet(p: tuple[float, float], q: tuple[float, float]) -> bool:
            return abs(p[0] + dx - q[0]) <= near and abs(p[1] + dy - q[1]) <= near

        return (meet(a[0], b[0]) and meet(a[1], b[1])) or (meet(a[0], b[1]) and meet(a[1], b[0]))

    def middle(s: str) -> tuple[float, float]:
        (x1, y1), (x2, y2) = at[s]
        return (x1 + x2) / 2, (y1 + y2) / 2

    found: list[dict[str, list[str]]] = []
    for target in goal:
        dx, dy = middle(target)[0] - middle(built[0])[0], middle(target)[1] - middle(built[0])[1]
        options = {s: [g for g in goal if same(at[s], at[g], dx, dy)] for s in built}
        if _pairing(options):
            found.append(options)
    return found


def _rods(build: RodBuild, raw: object) -> dict[str, str | None] | None:
    """The response's sticks as slot to colour; None if malformed, repeated or unknown."""
    if not isinstance(raw, list) or len(cast("list[object]", raw)) > 80:
        return None
    known = {s.id for s in build.slots}
    out: dict[str, str | None] = {}
    for item in cast("list[object]", raw):
        if not isinstance(item, Mapping):
            return None
        rod = cast("Mapping[str, object]", item)
        slot, colour = rod.get("slot"), rod.get("colour")
        if not isinstance(slot, str) or slot not in known or slot in out:
            return None
        if build.colours and colour not in build.colours:
            return None
        out[slot] = cast("str", colour) if build.colours else None
    return out


def grade_rods(build: RodBuild, response: Mapping[str, Any]) -> Verdict:
    """The build is one part and each box another. Reasons: `empty`, `missing_rods`, `extra_rods`, `wrong_colour`,
    `wrong_count`. As many rods as wanted but in the wrong places reads as `missing_rods`."""
    rods = _rods(build, response.get("sticks", []))
    inputs = response.get("inputs", {})
    if rods is None or not isinstance(inputs, Mapping):
        return _BAD
    said = cast("Mapping[object, object]", inputs)
    if set(said) - {c.id for c in build.counts}:
        return _BAD
    if any(v is not None and type(v) is not int for v in said.values()):
        return _BAD
    if not rods and all(v is None for v in said.values()):
        return Verdict(False, 0.0, "empty")
    want = {r.slot: r.colour for r in build.goal}
    matches = _shifts(build, sorted(rods))
    shaped = any(_pairing({s: [g for g in gs if rods[s] == want[g]] for s, gs in m.items()}) for m in matches)
    boxes = sum(said.get(c.id) == c.answer for c in build.counts)
    score = (shaped + boxes) / (1 + len(build.counts))
    if shaped and boxes == len(build.counts):
        return Verdict(True, 1.0)
    if shaped:
        return Verdict(False, score, "wrong_count")
    if matches:
        reason = "wrong_colour"
    elif not rods:
        reason = "empty"
    else:
        reason = "extra_rods" if len(rods) > len(want) else "missing_rods"
    return Verdict(False, score, reason)


def rod_stimulus(build: RodBuild) -> dict[str, Any]:
    """The empty lattice, the colours of rod on offer and the boxes; the goal only when it is the model to copy."""
    out: dict[str, Any] = {
        "kind": "manipulatives",
        "mode": "rods",
        "items": [],
        "zones": [],
        "inputs": [c.id for c in build.counts],
        "boxes": [{"id": c.id, "label": c.label} for c in build.counts],
        "sticks": {"slots": [s.model_dump() for s in build.slots], "preset": []},
        "colours": list(build.colours),
    }
    if build.show_model:
        out["model"] = [r.model_dump(exclude_none=True) for r in build.goal]
    return out


def example_rods(build: RodBuild) -> dict[str, Any]:
    return {
        "sticks": [r.model_dump(exclude_none=True) for r in build.goal],
        "inputs": {c.id: c.answer for c in build.counts},
        "events": [],
    }


def _whole(events: Sequence[Mapping[str, Any]]) -> Sequence[Mapping[str, Any]]:
    """A log that has lost its oldest events (more than the cap, or numbered from past 1) would rebuild the board
    short of work already done, so it is refused rather than replayed."""
    first = events[0].get("seq") if events else None
    if len(events) > MAX_EVENTS or (type(first) is int and first > 1):
        raise ValueError("the log is not complete, so the board cannot be rebuilt from it.")
    return events


def replay_rods(events: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The sticks and boxes a complete log leaves. A `drop` puts `colour` at `target.stick` (dragged `from` another slot
    or the tray); `remove` takes `target.stick` away; `input`, `undo` and `reset` are as in manipulatives."""
    rods: dict[str, object] = {}
    inputs: dict[str, int] = {}
    history: list[tuple[dict[str, object], dict[str, int]]] = []
    for event in _whole(events):
        action = event.get("action")
        raw: object = event.get("target")
        target = cast("Mapping[str, Any]", raw if isinstance(raw, Mapping) else {})
        if action == "undo":
            if history:
                rods, inputs = history.pop()
            continue
        if action not in ("drop", "remove", "input", "reset"):
            continue
        history.append((dict(rods), dict(inputs)))
        stick = target.get("stick")
        if action == "reset":
            rods, inputs = {}, {}
        elif action == "input":
            key, value = target.get("input"), event.get("value")
            if isinstance(key, str):
                if type(value) is int:
                    inputs[key] = value
                else:
                    inputs.pop(key, None)
        elif isinstance(stick, str):
            source = event.get("from")
            if isinstance(source, str):
                rods.pop(source, None)
            if action == "drop":
                rods[stick] = event.get("colour")
            else:
                rods.pop(stick, None)
    sticks = [{"slot": s} if c is None else {"slot": s, "colour": c} for s, c in rods.items()]
    return {"sticks": sticks, "inputs": inputs}


# ---------------------------------------------------------------- cubes


class Grid(_Model):
    cols: int = Field(ge=1, le=_SIDE)
    rows: int = Field(ge=1, le=_SIDE)


class CubeBuild(_Model):
    """`heights[row][col]`; row 0 is the back, and the picture is seen from the front right."""

    grid: Grid
    heights: tuple[tuple[int, ...], ...]
    task: Literal["copy", "count", "from_top_view", "any_with_total"]
    total: int | None = Field(default=None, ge=1, le=20)

    @model_validator(mode="after")
    def _check(self) -> CubeBuild:
        if len(self.heights) != self.grid.rows or any(len(r) != self.grid.cols for r in self.heights):
            raise ValueError("heights must fill the grid")
        cells = [h for row in self.heights for h in row]
        if any(not 0 <= h <= _TALL for h in cells) or not 1 <= sum(cells) <= 20:
            raise ValueError("columns are 0 to 4 high, 1 to 20 cubes in all")
        if (self.task == "any_with_total") != (self.total is not None):
            raise ValueError("total is given for any_with_total, and only then")
        if self.total is not None and self.total > _TALL * self.grid.rows * self.grid.cols:
            raise ValueError("that many cubes do not fit on the grid")
        if self.task in ("copy", "count") and _hidden(self.heights):
            raise ValueError("every column must show in the picture")
        return self


Point = tuple[int, int]
Face = tuple[str, tuple[Point, Point, Point, Point], tuple[int, int]]


def _faces(heights: Sequence[Sequence[int]]) -> list[Face]:
    """The open faces the viewer could see, far to near, on an isometric lattice (x in half widths, y in half edges),
    each with its cell."""
    cubes = {(c, r, z) for r, row in enumerate(heights) for c, h in enumerate(row) for z in range(h)}
    out: list[Face] = []
    for c, r, z in sorted(cubes, key=lambda k: (sum(k), k)):
        x, y = c - r, c + r - 2 * z
        if (c, r, z + 1) not in cubes:
            out.append(("top", ((x, y), (x + 1, y + 1), (x, y + 2), (x - 1, y + 1)), (r, c)))
        if (c, r + 1, z) not in cubes:
            out.append(("left", ((x - 1, y + 1), (x, y + 2), (x, y + 4), (x - 1, y + 3)), (r, c)))
        if (c + 1, r, z) not in cubes:
            out.append(("right", ((x + 1, y + 1), (x, y + 2), (x, y + 4), (x + 1, y + 3)), (r, c)))
    return out


def _hidden(heights: Sequence[Sequence[int]]) -> bool:
    """Whether some column's top is painted over completely."""
    painted: dict[frozenset[Point], tuple[str, tuple[int, int]]] = {}
    for side, (a, b, c, d), cell in _faces(heights):
        # Each face is two triangles of the lattice, cut along its short diagonal.
        halves = ((a, b, c), (a, c, d)) if side == "top" else ((a, b, d), (b, c, d))
        for half in halves:
            painted[frozenset(half)] = (side, cell)
    seen = {cell for side, cell in painted.values() if side == "top"}
    return any(h and (r, c) not in seen for r, row in enumerate(heights) for c, h in enumerate(row))


def cube_picture(heights: Sequence[Sequence[int]]) -> dict[str, Any]:
    """Polygons to draw in order, in units of one cube edge, with the drawing's own size."""
    faces = _faces(heights)
    left = min(x for _, points, _ in faces for x, _ in points)
    top = min(y for _, points, _ in faces for _, y in points)
    drawn = [
        {"side": side, "points": [[round((x - left) * 0.866, 3), (y - top) / 2] for x, y in points]}
        for side, points, _ in faces
    ]
    return {
        "faces": drawn,
        "width": max(p[0] for f in drawn for p in cast("list[list[float]]", f["points"])),
        "height": max(p[1] for f in drawn for p in cast("list[list[float]]", f["points"])),
    }


def cube_stimulus(build: CubeBuild) -> dict[str, Any]:
    out: dict[str, Any] = {
        "kind": "manipulatives",
        "mode": "cubes",
        "task": build.task,
        "grid": build.grid.model_dump(),
    }
    if build.task in ("copy", "count"):
        out["picture"] = cube_picture(build.heights)
    elif build.task == "from_top_view":
        out["top_view"] = [list(r) for r in build.heights]
    else:
        out["total"] = build.total
    return out


Heights = tuple[tuple[int, ...], ...]


def _trim(heights: Sequence[Sequence[int]]) -> Heights:
    rows = [i for i, row in enumerate(heights) if any(row)]
    cols = [j for j in range(len(heights[0])) if any(row[j] for row in heights)] if heights else []
    if not rows or not cols:
        return ()
    return tuple(tuple(heights[i][cols[0] : cols[-1] + 1]) for i in range(rows[0], rows[-1] + 1))


def _turns(heights: Heights) -> list[Heights]:
    out = [heights]
    for _ in range(3):
        out.append(tuple(zip(*reversed(out[-1]), strict=True)))
    return out


def _joined(heights: Sequence[Sequence[int]]) -> bool:
    left = {(r, c) for r, row in enumerate(heights) for c, h in enumerate(row) if h}
    todo = [left.pop()]
    while todo:
        r, c = todo.pop()
        near = {(r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)} & left
        left -= near
        todo += near
    return not left


def _heights(raw: object) -> list[list[int]] | None:
    if not isinstance(raw, list) or not 1 <= len(cast("list[object]", raw)) <= _SIDE:
        return None
    rows = cast("list[object]", raw)
    if not all(isinstance(r, list) and 1 <= len(cast("list[object]", r)) <= _SIDE for r in rows):
        return None
    grid = cast("list[list[object]]", rows)
    if any(len(a) != len(b) for a, b in pairwise(grid)):
        return None
    if any(type(h) is not int or not 0 <= h <= _TALL for row in grid for h in row):
        return None
    return cast("list[list[int]]", grid)


def grade_cubes(build: CubeBuild, response: Mapping[str, Any]) -> Verdict:
    """`count` judges `total` alone; the others judge the height grid. Reasons: `empty`, `wrong_count`, `wrong_shape`,
    `not_joined`."""
    if build.task == "count":
        total = response.get("total")
        if total is None:
            return Verdict(False, 0.0, "empty")
        if type(total) is not int or not 0 <= total <= 100:
            return _BAD
        right = total == sum(map(sum, build.heights))
        return Verdict(True, 1.0) if right else Verdict(False, 0.0, "wrong_count")
    built = _heights(response.get("heights"))
    if built is None:
        return _BAD
    if not _trim(built):
        return Verdict(False, 0.0, "empty")
    if build.task == "any_with_total":
        if sum(map(sum, built)) != build.total:
            return Verdict(False, 0.0, "wrong_count")
        return Verdict(True, 1.0) if _joined(built) else Verdict(False, 0.0, "not_joined")
    want = _trim(build.heights)
    wanted = _turns(want) if build.task == "copy" else [want]
    return Verdict(True, 1.0) if _trim(built) in wanted else Verdict(False, 0.0, "wrong_shape")


def example_cubes(build: CubeBuild) -> dict[str, Any]:
    if build.task == "count":
        return {"total": sum(map(sum, build.heights))}
    heights = [list(r) for r in build.heights]
    if build.task == "any_with_total":
        # Fill the grid in a snake, so what is built is in one piece.
        left = cast("int", build.total)
        heights = [[0] * build.grid.cols for _ in range(build.grid.rows)]
        for r in range(build.grid.rows):
            for c in range(build.grid.cols) if r % 2 == 0 else reversed(range(build.grid.cols)):
                heights[r][c] = min(left, _TALL)
                left -= heights[r][c]
    return {"heights": heights, "total": sum(map(sum, heights)), "events": []}


def replay_cubes(grid: Grid, events: Sequence[Mapping[str, Any]]) -> list[list[int]]:
    """The heights a complete log leaves: `drop` adds a cube on `target.cell` ([row, col]), `remove` takes the top one
    off; `undo` and `reset` are as in manipulatives."""
    heights = [[0] * grid.cols for _ in range(grid.rows)]
    history: list[list[list[int]]] = []
    for event in _whole(events):
        action = event.get("action")
        if action == "undo":
            if history:
                heights = history.pop()
            continue
        if action not in ("drop", "remove", "reset"):
            continue
        history.append([list(r) for r in heights])
        if action == "reset":
            heights = [[0] * grid.cols for _ in range(grid.rows)]
            continue
        raw: object = event.get("target")
        cell = cast("Mapping[str, Any]", raw).get("cell") if isinstance(raw, Mapping) else None
        if not isinstance(cell, list) or len(cast("list[object]", cell)) != 2:
            continue
        r, c = cast("list[object]", cell)
        if isinstance(r, int) and isinstance(c, int) and 0 <= r < grid.rows and 0 <= c < grid.cols:
            heights[r][c] = max(0, min(_TALL, heights[r][c] + (1 if action == "drop" else -1)))
    return heights
