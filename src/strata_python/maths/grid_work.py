"""`strata.maths.grid_work@1` (MEP grid-and-shapes spec): find a printed shape on a number grid so that it makes a
total (or cover an outline with shapes), follow a string of arrows from a dot, and say where cut picture pieces belong.

Cells and points are `[column, row]`, counted from the top left."""

from __future__ import annotations

import random
import re
from collections.abc import Mapping, Sequence
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, model_validator

from strata_python.exercises import Verdict
from strata_python.maths._picture_family import BAD, PictureFamily, as_int, as_list, as_map

__all__ = ["GridWorkGenerator", "GridWorkParams", "check_grid_work", "example_grid_work"]

ARROWS: dict[str, tuple[int, int]] = {
    "N": (0, -1),
    "NE": (1, -1),
    "E": (1, 0),
    "SE": (1, 1),
    "S": (0, 1),
    "SW": (-1, 1),
    "W": (-1, 0),
    "NW": (-1, -1),
}
Way = Literal["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
_PLACE = re.compile(r"[A-H][1-8]")


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class GridTemplate(_Frozen):
    id: str = Field(pattern=r"^[a-z0-9-]{1,20}$")
    cells: tuple[tuple[int, int], ...] = Field(min_length=1, max_length=20)
    colour: str | None = None


class GridPiece(_Frozen):
    id: str = Field(pattern=r"^[a-z0-9-]{1,20}$")
    art: str = Field(min_length=1, max_length=64)  # a picture id the player draws
    answer: str = Field(pattern=r"^[A-H][1-8]$")  # a column letter and a row number


class GridWorkParams(_Frozen):
    """One stated question."""

    task: Literal["find", "path", "pieces"]
    # find: rows of digits, `.` for no cell. With `total` absent the digits are ignored and the cells are an outline.
    grid: tuple[str, ...] = Field(default=(), max_length=12)
    templates: tuple[GridTemplate, ...] = Field(default=(), max_length=8)
    total: int | None = Field(default=None, ge=0, le=200)
    need: int | Literal["each"] = "each"
    overlap: bool = True
    write: bool = False  # the pupil also writes the covered numbers into the shape
    # path
    cols: int = Field(default=7, ge=1, le=12)
    rows: int = Field(default=9, ge=1, le=12)
    start: tuple[int, int] = (0, 0)
    steps: tuple[Way, ...] = Field(default=(), max_length=60)
    # pieces
    pieces: tuple[GridPiece, ...] = Field(default=(), max_length=64)

    @model_validator(mode="after")
    def _check(self) -> GridWorkParams:
        if self.task == "find":
            if not self.grid or any(not re.fullmatch(r"[0-9.]{1,12}", row) for row in self.grid):
                raise ValueError("grid is rows of digits")
            if not self.templates or len({t.id for t in self.templates}) != len(self.templates):
                raise ValueError("find needs templates with their own ids")
            if any(len(set(t.cells)) != len(t.cells) or min(min(c) for c in t.cells) < 0 for t in self.templates):
                raise ValueError("a template's cells are distinct and start from 0")
            if self.total is None:
                if self.write:
                    raise ValueError("there are no numbers to write on an outline")
                if _cover(self) is None:
                    raise ValueError("the shapes cannot cover the outline")
            elif self.need == "each":
                if _each(self) is None:
                    raise ValueError("a template makes the total nowhere")
            elif len(_solve(self)) < self.need or self.need < 1:
                raise ValueError("the total cannot be made that many times")
        elif self.task == "path":
            if not self.steps:
                raise ValueError("path needs arrows")
            if any(not (0 <= c < self.cols and 0 <= r < self.rows) for c, r in _walk(self)):
                raise ValueError("the arrows leave the grid")
        else:
            if not self.pieces or len({p.id for p in self.pieces}) != len(self.pieces):
                raise ValueError("pieces need their own ids")
            places = [p.answer for p in self.pieces]
            if len(set(places)) != len(places):
                raise ValueError("each square takes one piece")
            if any(ord(a[0]) - ord("A") >= self.cols or int(a[1]) > self.rows for a in places):
                raise ValueError("a piece belongs off the grid")
        return self


def _covered(q: GridWorkParams, template: GridTemplate, at: tuple[int, int]) -> list[tuple[int, int]] | None:
    """The cells the template covers there, or `None` if any is off the grid."""
    cells = [(c + at[0], r + at[1]) for c, r in template.cells]
    inside = all(0 <= r < len(q.grid) and 0 <= c < len(q.grid[r]) and q.grid[r][c] != "." for c, r in cells)
    return cells if inside else None


def _places(q: GridWorkParams) -> list[tuple[int, int]]:
    return [(c, r) for r in range(len(q.grid)) for c in range(len(q.grid[r]))]


def _digits(q: GridWorkParams, cells: Sequence[tuple[int, int]]) -> list[int]:
    return [int(q.grid[r][c]) for c, r in cells]


def _fits(q: GridWorkParams, template: GridTemplate) -> list[tuple[int, int]]:
    """Where the template makes the total."""
    return [
        at
        for at in _places(q)
        if (cells := _covered(q, template, at)) is not None and sum(_digits(q, cells)) == q.total
    ]


def _solve(q: GridWorkParams) -> list[tuple[str, tuple[int, int]]]:
    """Every valid placement there is, without shared cells where they may not be shared (taken greedily)."""
    found: list[tuple[str, tuple[int, int]]] = []
    used: set[tuple[int, int]] = set()
    for template in q.templates:
        for at in _fits(q, template):
            cells = set(cast("list[tuple[int, int]]", _covered(q, template, at)))
            if q.overlap or not cells & used:
                found.append((template.id, at))
                used |= cells
    return found


def _each(q: GridWorkParams) -> list[tuple[str, tuple[int, int]]] | None:
    """One place for every template, sharing no cells unless they may."""
    steps = 0

    def place(n: int, used: set[tuple[int, int]]) -> list[tuple[str, tuple[int, int]]] | None:
        nonlocal steps
        if n == len(q.templates):
            return []
        template = q.templates[n]
        for at in _fits(q, template):
            steps += 1
            if steps > 5_000:  # templates that cannot be laid apart must not search for ever
                return None
            cells = set(cast("list[tuple[int, int]]", _covered(q, template, at)))
            if (q.overlap or not cells & used) and (rest := place(n + 1, used | cells)) is not None:
                return [(template.id, at), *rest]
        return None

    return place(0, set())


def _cover(q: GridWorkParams) -> list[tuple[str, tuple[int, int]]] | None:
    """An exact cover of the outline by the templates, each used any number of times."""
    cells = {(c, r) for r, row in enumerate(q.grid) for c, v in enumerate(row) if v != "."}
    steps = 0

    def fill(left: set[tuple[int, int]]) -> list[tuple[str, tuple[int, int]]] | None:
        nonlocal steps
        steps += 1
        if not left:
            return []
        if steps > 5_000:  # an outline with no cover must not search for ever
            return None
        c0, r0 = min(left, key=lambda p: (p[1], p[0]))
        for t in q.templates:
            c, r = min(t.cells, key=lambda p: (p[1], p[0]))
            at = (c0 - c, r0 - r)
            here = {(x + at[0], y + at[1]) for x, y in t.cells}
            if here <= left and (rest := fill(left - here)) is not None:
                return [(t.id, at), *rest]
        return None

    return fill(cells)


def _walk(q: GridWorkParams) -> list[tuple[int, int]]:
    points = [q.start]
    for way in q.steps:
        dc, dr = ARROWS[way]
        points.append((points[-1][0] + dc, points[-1][1] + dr))
    return points


def example_grid_work(q: GridWorkParams) -> dict[str, Any]:
    """The canonical correct response."""
    if q.task == "path":
        return {"points": [list(p) for p in _walk(q)]}
    if q.task == "pieces":
        return {"pieces": {p.id: p.answer for p in q.pieces}}
    if q.total is None:
        chosen = cast("list[tuple[str, tuple[int, int]]]", _cover(q))
    elif q.need == "each":
        chosen = cast("list[tuple[str, tuple[int, int]]]", _each(q))
    else:
        chosen = _solve(q)[: q.need]
    by_id = {t.id: t for t in q.templates}
    return {
        "placements": [
            {"template": i, "at": list(at)}
            | ({"written": _digits(q, cast("list[tuple[int, int]]", _covered(q, by_id[i], at)))} if q.write else {})
            for i, at in chosen
        ]
    }


def _point(value: object) -> tuple[int, int] | None:
    pair = as_list(value, 2)
    if pair is None or len(pair) != 2:
        return None
    c, r = as_int(pair[0], -100, 100), as_int(pair[1], -100, 100)
    return None if c is None or r is None else (c, r)


def _find(q: GridWorkParams, response: Mapping[str, object]) -> Verdict:
    raw = as_list(response.get("placements"), 100)
    if raw is None:
        return BAD
    by_id = {t.id: t for t in q.templates}
    good: dict[tuple[str, tuple[int, int]], set[tuple[int, int]]] = {}
    reason: str | None = None
    for item in raw:
        placement = as_map(item, 3)
        if placement is None:
            return BAD
        ident, at = placement.get("template"), _point(placement.get("at"))
        if not isinstance(ident, str) or ident not in by_id or at is None:
            return BAD
        cells = _covered(q, by_id[ident], at)
        if cells is None:
            reason = reason or "outside_grid"
            continue
        if (ident, at) in good:
            reason = reason or "repeated"
            continue
        if (not q.overlap or q.total is None) and any(set(cells) & other for other in good.values()):
            reason = reason or "overlap"
            continue
        if q.total is not None and sum(_digits(q, cells)) != q.total:
            reason = reason or "wrong_total"
            continue
        if q.write:
            written = as_list(placement.get("written"), 20)
            numbers = None if written is None else [as_int(n, 0, 200) for n in written]
            if numbers is None or None in numbers or sorted(cast("list[int]", numbers)) != sorted(_digits(q, cells)):
                reason = reason or "wrong_numbers"
                continue
        good[ident, at] = set(cells)
    if q.total is None:
        outline = sum(v != "." for row in q.grid for v in row)
        covered = sum(len(cells) for cells in good.values())
        done, wanted = covered, outline
    elif q.need == "each":
        done, wanted = len({ident for ident, _ in good}), len(q.templates)
    else:
        done, wanted = len(good), q.need
    if done >= wanted and reason is None:
        return Verdict(True, 1.0)
    share = min(done / wanted, 0.99)
    return Verdict(False, share, reason or ("empty" if not raw else "too_few"))


def check_grid_work(q: GridWorkParams, response: Mapping[str, object]) -> Verdict:
    """Judge an untrusted response; never raises."""
    if q.task == "find":
        return _find(q, response)
    if q.task == "path":
        raw = as_list(response.get("points"), 100)
        points = None if raw is None else [_point(p) for p in raw]
        if points is None or None in points:
            return BAD
        want = _walk(q)
        right = 0
        for got, wanted in zip(points, want, strict=False):
            if got != wanted:
                break
            right += 1
        steps = max(right - 1, 0)
        if right == len(want) == len(points):
            return Verdict(True, 1.0)
        reason = "empty" if len(points) < 2 else "too_few" if right == len(points) else "wrong_step"
        return Verdict(False, min(steps / len(q.steps), 0.99), reason)
    placed = as_map(response.get("pieces"), 64)
    ids = {p.id for p in q.pieces}
    if placed is None or not set(placed) <= ids:
        return BAD
    if any(not isinstance(v, str) or not _PLACE.fullmatch(v) for v in placed.values()):
        return BAD
    right = sum(placed.get(p.id) == p.answer for p in q.pieces)
    if right == len(q.pieces):
        return Verdict(True, 1.0)
    return Verdict(False, right / len(q.pieces), "empty" if not placed else "wrong_place")


def _made(rng: random.Random, task: str | None) -> GridWorkParams:
    task = task or rng.choice(("find", "path", "pieces"))
    if task == "path":
        cols, rows = 7, 9
        at = start = (rng.randrange(2, 5), rng.randrange(2, 7))
        steps: list[str] = []
        for _ in range(rng.randint(4, 8)):
            way = rng.choice([w for w, (dc, dr) in ARROWS.items() if 0 <= at[0] + dc < cols and 0 <= at[1] + dr < rows])
            at = (at[0] + ARROWS[way][0], at[1] + ARROWS[way][1])
            steps.append(way)
        return GridWorkParams.model_validate({"task": task, "cols": cols, "rows": rows, "start": start, "steps": steps})
    if task == "pieces":
        places = rng.sample([f"{c}{r}" for c in "ABCD" for r in range(1, 5)], 6)
        pieces = [{"id": f"p{i + 1}", "art": f"piece-{i + 1}", "answer": a} for i, a in enumerate(places)]
        return GridWorkParams.model_validate({"task": task, "cols": 4, "rows": 4, "pieces": pieces})
    grid = ["".join(str(rng.randint(1, 5)) for _ in range(4)) for _ in range(4)]
    cells = rng.choice(([(0, 0), (1, 0), (0, 1), (1, 1)], [(0, 0), (1, 0), (2, 0), (3, 0)]))
    total = sum(int(grid[r][c]) for c, r in cells)
    return GridWorkParams.model_validate(
        {"task": task, "grid": grid, "templates": [{"id": "a", "cells": cells}], "total": total, "need": 1}
    )


def _prompt(q: GridWorkParams) -> str:
    if q.task == "path":
        return "Start at the dot and follow the arrows."
    if q.task == "pieces":
        return "Where does each piece belong?"
    if q.total is None:
        return "Cover the shape with the pieces."
    return f"Find each shape where its numbers add up to {q.total}."


class GridWorkGeneratorParams(_Frozen):
    task: Literal["find", "path", "pieces"] | None = None
    spec: GridWorkParams | None = None


class GridWorkGenerator(PictureFamily[GridWorkParams]):
    """Native generator for `strata.maths.grid_work@1`."""

    ref = "strata.maths.grid_work"
    question_model = GridWorkParams
    params_model = GridWorkGeneratorParams

    def question(self, params: BaseModel, rng: random.Random) -> GridWorkParams:
        p = cast("GridWorkGeneratorParams", params)
        return p.spec or _made(rng, p.task)

    def stimulus(self, q: GridWorkParams, rng: random.Random) -> dict[str, Any]:
        out: dict[str, Any] = {"kind": "grid_work", "task": q.task, "prompt": _prompt(q)}
        if q.task == "find":
            out |= {
                "grid": list(q.grid),
                "templates": [t.model_dump(mode="json", exclude_none=True) for t in q.templates],
                "outline": q.total is None,
                "total": q.total,
                "need": len(q.templates) if q.need == "each" else q.need,
                "write": q.write,
            }
        elif q.task == "path":
            out |= {"cols": q.cols, "rows": q.rows, "start": list(q.start), "steps": list(q.steps)}
        else:
            shown = [{"id": p.id, "art": p.art} for p in q.pieces]
            rng.shuffle(shown)
            out |= {"cols": q.cols, "rows": q.rows, "pieces": shown}
        return out

    def example(self, q: GridWorkParams) -> dict[str, Any]:
        return example_grid_work(q)

    def judge(self, q: GridWorkParams, response: Mapping[str, object]) -> Verdict:
        return check_grid_work(q, response)

    def traps(self, q: GridWorkParams) -> list[tuple[dict[str, Any], str]]:
        if q.task == "path":
            points = example_grid_work(q)["points"]
            c, r = points[-1]
            return [({"points": [*points[:-1], [c + 1, r]]}, "wrong_step")]
        return []
