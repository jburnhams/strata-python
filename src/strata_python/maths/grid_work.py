"""`strata.maths.grid_work@1` (MEP grid-and-shapes spec): find a printed shape on a number grid so that it makes a
total or product (or cover an outline with shapes), follow or write a string of moves, say where cut picture pieces
belong, split a number grid into equal parts, draw, copy and measure figures, plot points, relate lines and shade a
share of a shape. Numbers and choices the question also asks for are `boxes` and `choices`.

Cells and points are `[column, row]`, counted from the top left (`plot` answers too: an app that labels axes from the
bottom flips the picture, not the data)."""

from __future__ import annotations

import itertools
import math
import random
import re
from collections.abc import Mapping, Sequence
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, model_validator

from strata_python.exercises import Verdict
from strata_python.maths._grid_draw import DrawSpec, draw_parts, draw_problem, draw_stimulus, draw_witness
from strata_python.maths._grid_lattice import value_of
from strata_python.maths._grid_marks import (
    LinesSpec,
    PlotSpec,
    ShadeSpec,
    SplitSpec,
    TermsSpec,
    lines_parts,
    mark_pairs,
    plot_example,
    plot_parts,
    plot_wanted,
    shade_parts,
    split_parts,
    terms_parts,
)
from strata_python.maths._parts import Part, verdict
from strata_python.maths._picture_family import BAD, PictureFamily, as_int, as_list, as_map
from strata_python.templates.pool import PooledParams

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
# How a move list may name a way.
_WAYS = {"U": "N", "D": "S", "L": "W", "R": "E"} | {w: w for w in ARROWS}
Task = Literal["find", "path", "pieces", "split", "draw", "plot", "lines", "shade", "terms"]
# The tasks whose question is one nested object of the same name.
_NESTED = ("split", "draw", "plot", "lines", "shade", "terms")


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Rule(_Frozen):
    """What the covered numbers must make."""

    sum: int | None = Field(default=None, ge=0, le=1_000_000)
    product: int | None = Field(default=None, ge=0, le=1_000_000_000)

    @model_validator(mode="after")
    def _one(self) -> Rule:
        if (self.sum is None) == (self.product is None):
            raise ValueError("a rule is a sum or a product")
        return self


class GridTemplate(_Frozen):
    id: str = Field(pattern=r"^[a-z0-9-]{1,20}$")
    cells: tuple[tuple[int, int], ...] = Field(min_length=1, max_length=20)
    colour: str | None = None
    rule: Rule | None = None  # over the question's `rule` or `total`


class Box(_Frozen):
    """A number the question also asks for."""

    id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,20}$")
    label: str = Field(default="", max_length=80)
    answer: str = Field(max_length=16)


class Choice(_Frozen):
    id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,20}$")
    label: str = Field(default="", max_length=80)
    options: tuple[str, ...] = Field(min_length=2, max_length=12)
    answer: tuple[str, ...] = Field(min_length=1, max_length=12)  # every option to pick


class GridPiece(_Frozen):
    id: str = Field(pattern=r"^[a-z0-9-]{1,20}$")
    art: str = Field(min_length=1, max_length=64)  # a picture id the player draws
    answer: str = Field(pattern=r"^[A-H][1-8]$")  # a column letter and a row number


class GridWorkParams(_Frozen):
    """One stated question."""

    task: Task
    instruction: str | None = Field(default=None, max_length=500)  # required beyond find, path and pieces
    # find: rows of digits (`.` for no cell) or of numbers (null for none). With no `total` or rule the numbers are
    # ignored and the cells are an outline.
    grid: tuple[str | tuple[int | None, ...], ...] = Field(default=(), max_length=12)
    templates: tuple[GridTemplate, ...] = Field(default=(), max_length=8)
    total: int | None = Field(default=None, ge=0, le=10_000)
    rule: Rule | None = None
    need: int | Literal["each"] = "each"
    orient: Literal["translate", "rotate", "any"] = "translate"
    overlap: bool = True
    colour: bool = False  # each placement is coloured with its template's colour
    # find: the covered numbers are written too, in any order, or ("cells") in the order of the template's cells.
    # path: the pupil writes the moves (of `steps`, or of their own drawing when `own`).
    write: bool | Literal["cells"] = False
    own: bool = False
    # path
    cols: int = Field(default=7, ge=1, le=12)
    rows: int = Field(default=9, ge=1, le=12)
    start: tuple[int, int] = (0, 0)
    steps: tuple[Way, ...] = Field(default=(), max_length=60)
    # pieces; with labels a square is answered by its column and row labels in either order (`3b`, `b3`)
    pieces: tuple[GridPiece, ...] = Field(default=(), max_length=64)
    col_labels: tuple[str, ...] = Field(default=(), max_length=8)
    row_labels: tuple[str, ...] = Field(default=(), max_length=8)
    split: SplitSpec | None = None
    draw: DrawSpec | None = None
    plot: PlotSpec | None = None
    lines: LinesSpec | None = None
    shade: ShadeSpec | None = None
    terms: TermsSpec | None = None
    boxes: tuple[Box, ...] = Field(default=(), max_length=12)
    choices: tuple[Choice, ...] = Field(default=(), max_length=8)
    witness: dict[str, Any] | None = None  # an author's right answer, where one is not worked out

    @model_validator(mode="after")
    def _check(self) -> GridWorkParams:
        _check_extras(self)
        if self.task == "find":
            _check_find(self)
        elif self.task == "path":
            if not self.steps and not (self.own and self.write):
                raise ValueError("path needs arrows")
            if any(not (0 <= c < self.cols and 0 <= r < self.rows) for c, r in _walk(self)):
                raise ValueError("the arrows leave the grid")
        elif self.task == "pieces":
            if not self.pieces or len({p.id for p in self.pieces}) != len(self.pieces):
                raise ValueError("pieces need their own ids")
            places = [p.answer for p in self.pieces]
            if len(set(places)) != len(places):
                raise ValueError("each square takes one piece")
            if any(ord(a[0]) - ord("A") >= self.cols or int(a[1]) > self.rows for a in places):
                raise ValueError("a piece belongs off the grid")
            if bool(self.col_labels) != bool(self.row_labels) or (
                self.col_labels and (len(self.col_labels) != self.cols or len(self.row_labels) != self.rows)
            ):
                raise ValueError("label every column and row")
            if self.col_labels and len(_labelled(self)) != 2 * self.cols * self.rows:
                raise ValueError("labels must not be confusable")
        else:
            if getattr(self, self.task) is None or not self.instruction:
                raise ValueError(f"{self.task} needs its `{self.task}` and an instruction")
            if self.draw and (problem := draw_problem(self.draw)):
                raise ValueError(problem)
            if _derived(self) is None and self.witness is None:
                raise ValueError("give a witness: a right answer that passes")
            if not check_grid_work(self, example_grid_work(self)).correct:
                raise ValueError("no right answer is known: give a witness that passes")
        return self


def _check_extras(q: GridWorkParams) -> None:
    ids = [b.id for b in q.boxes] + [c.id for c in q.choices]
    if len(set(ids)) != len(ids):
        raise ValueError("boxes and choices need their own ids")
    if any(value_of(b.answer) is None for b in q.boxes):
        raise ValueError("a box's answer is a number")
    if any(len(set(c.options)) != len(c.options) or not set(c.answer) <= set(c.options) for c in q.choices):
        raise ValueError("a choice's answers are among its options")


def _check_find(q: GridWorkParams) -> None:
    if not q.grid or any(
        not re.fullmatch(r"[0-9.]{1,12}", row) if isinstance(row, str) else len(row) > 12 for row in q.grid
    ):
        raise ValueError("grid is rows of digits or numbers")
    if any(v is not None and not 0 <= v <= 10_000 for row in _values(q) for v in row):
        raise ValueError("grid numbers run to 10000")
    if not q.templates or len({t.id for t in q.templates}) != len(q.templates):
        raise ValueError("find needs templates with their own ids")
    if any(len(set(t.cells)) != len(t.cells) or min(min(c) for c in t.cells) < 0 for t in q.templates):
        raise ValueError("a template's cells are distinct and start from 0")
    if q.colour and any(t.colour is None for t in q.templates):
        raise ValueError("every template needs its colour")
    if _outline(q):
        if q.write:
            raise ValueError("there are no numbers to write on an outline")
        if _cover(q) is None:
            raise ValueError("the shapes cannot cover the outline")
    elif any(_rule(q, t) is None for t in q.templates):
        raise ValueError("every template needs a total or a rule")
    elif q.need == "each":
        if _each(q) is None:
            raise ValueError("a template makes the total nowhere")
    elif len(_solve(q)) < q.need or q.need < 1:
        raise ValueError("the total cannot be made that many times")


Placing = tuple[tuple[int, int], int, bool]  # where, quarter turns, flipped
Cells = list[tuple[int, int]]


def _values(q: GridWorkParams) -> list[list[int | None]]:
    return [[None if v == "." else int(v) for v in row] if isinstance(row, str) else list(row) for row in q.grid]


def _outline(q: GridWorkParams) -> bool:
    return q.total is None and q.rule is None and all(t.rule is None for t in q.templates)


def _rule(q: GridWorkParams, template: GridTemplate) -> Rule | None:
    return template.rule or q.rule or (None if q.total is None else Rule(sum=q.total))


def _turned(cells: Sequence[tuple[int, int]], turn: int, flip: bool) -> Cells:
    """The template flipped, then turned by quarters, its cells kept in order and starting from 0."""
    out = [(-c, r) for c, r in cells] if flip else list(cells)
    for _ in range(turn % 4):
        out = [(-r, c) for c, r in out]
    x, y = min(c for c, _ in out), min(r for _, r in out)
    return [(c - x, r - y) for c, r in out]


def _turns(q: GridWorkParams, template: GridTemplate) -> list[tuple[int, bool]]:
    """The turns and flips that give different shapes."""
    if q.orient == "translate":
        return [(0, False)]
    seen: set[frozenset[tuple[int, int]]] = set()
    out: list[tuple[int, bool]] = []
    for flip in (False, True) if q.orient == "any" else (False,):
        for turn in range(4):
            shape = frozenset(_turned(template.cells, turn, flip))
            if shape not in seen:
                seen.add(shape)
                out.append((turn, flip))
    return out


def _covered(q: GridWorkParams, template: GridTemplate, placing: Placing) -> Cells | None:
    """The cells the template covers there, in its cells' order, or `None` if any is off the grid."""
    at, turn, flip = placing
    values = _values(q)
    cells = [(c + at[0], r + at[1]) for c, r in _turned(template.cells, turn, flip)]
    inside = all(0 <= r < len(values) and 0 <= c < len(values[r]) and values[r][c] is not None for c, r in cells)
    return cells if inside else None


def _digits(q: GridWorkParams, cells: Cells) -> list[int]:
    values = _values(q)
    return [cast("int", values[r][c]) for c, r in cells]


def _makes(q: GridWorkParams, template: GridTemplate, cells: Cells) -> bool:
    rule = _rule(q, template)
    if rule is None:
        return True
    numbers = _digits(q, cells)
    return sum(numbers) == rule.sum if rule.sum is not None else math.prod(numbers) == rule.product


def _fits(q: GridWorkParams, template: GridTemplate) -> list[tuple[Placing, Cells]]:
    """Where the template makes its total."""
    out: list[tuple[Placing, Cells]] = []
    seen: set[frozenset[tuple[int, int]]] = set()
    for turn, flip in _turns(q, template):
        for r, row in enumerate(q.grid):
            for c in range(len(row)):
                placing = ((c, r), turn, flip)
                cells = _covered(q, template, placing)
                if cells is not None and frozenset(cells) not in seen and _makes(q, template, cells):
                    seen.add(frozenset(cells))
                    out.append((placing, cells))
    return out


Placed = list[tuple[str, Placing]]


def _solve(q: GridWorkParams) -> Placed:
    """Every valid placement there is, without shared cells where they may not be shared (taken greedily)."""
    found: Placed = []
    used: set[tuple[int, int]] = set()
    for template in q.templates:
        for placing, cells in _fits(q, template):
            if q.overlap or not set(cells) & used:
                found.append((template.id, placing))
                used |= set(cells)
    return found


def _each(q: GridWorkParams) -> Placed | None:
    """One place for every template, sharing no cells unless they may."""
    steps = 0
    fits = [_fits(q, t) for t in q.templates]

    def place(n: int, used: set[tuple[int, int]]) -> Placed | None:
        nonlocal steps
        if n == len(q.templates):
            return []
        for placing, cells in fits[n]:
            steps += 1
            if steps > 5_000:  # templates that cannot be laid apart must not search for ever
                return None
            if (q.overlap or not set(cells) & used) and (rest := place(n + 1, used | set(cells))) is not None:
                return [(q.templates[n].id, placing), *rest]
        return None

    return place(0, set())


def _cover(q: GridWorkParams) -> Placed | None:
    """An exact cover of the outline by the templates, each used any number of times."""
    cells = {(c, r) for r, row in enumerate(_values(q)) for c, v in enumerate(row) if v is not None}
    shapes = [(t.id, turn, flip, _turned(t.cells, turn, flip)) for t in q.templates for turn, flip in _turns(q, t)]
    steps = 0

    def fill(left: set[tuple[int, int]]) -> Placed | None:
        nonlocal steps
        steps += 1
        if not left:
            return []
        if steps > 5_000:  # an outline with no cover must not search for ever
            return None
        c0, r0 = min(left, key=lambda p: (p[1], p[0]))
        for ident, turn, flip, shape in shapes:
            c, r = min(shape, key=lambda p: (p[1], p[0]))
            at = (c0 - c, r0 - r)
            here = {(x + at[0], y + at[1]) for x, y in shape}
            if here <= left and (rest := fill(left - here)) is not None:
                return [(ident, (at, turn, flip)), *rest]
        return None

    return fill(cells)


def _walk(q: GridWorkParams) -> list[tuple[int, int]]:
    points = [q.start]
    for way in q.steps:
        dc, dr = ARROWS[way]
        points.append((points[-1][0] + dc, points[-1][1] + dr))
    return points


def _runs(points: Sequence[tuple[int, int]]) -> list[tuple[str, int]] | None:
    """A drawn path as its moves, straight runs joined; None for a jump that is no compass way."""
    out: list[tuple[str, int]] = []
    for a, b in itertools.pairwise(points):
        dc, dr = b[0] - a[0], b[1] - a[1]
        n = max(abs(dc), abs(dr))
        if not n:
            continue
        if dc and dr and abs(dc) != abs(dr):
            return None
        way = next(w for w, step in ARROWS.items() if step == (dc // n, dr // n))
        _extend(out, way, n)
    return out


def _extend(out: list[tuple[str, int]], way: str, n: int) -> None:
    if out and out[-1][0] == way:
        out[-1] = (way, out[-1][1] + n)
    else:
        out.append((way, n))


def _labelled(q: GridWorkParams) -> dict[str, str]:
    """What a pupil may type for a square, either label first, to the square's `B3` name."""
    out: dict[str, str] = {}
    for c, col in enumerate(q.col_labels):
        for r, row in enumerate(q.row_labels):
            name = f"{chr(ord('A') + c)}{r + 1}"
            out[f"{col}{row}".lower()] = name
            out[f"{row}{col}".lower()] = name
    return out


def _label(q: GridWorkParams, name: str) -> str:
    return f"{q.col_labels[ord(name[0]) - ord('A')]}{q.row_labels[int(name[1]) - 1]}" if q.col_labels else name


def _derived(q: GridWorkParams) -> dict[str, Any] | None:
    """A right answer worked out from the question, where one can be."""
    if q.draw:
        return draw_witness(q.draw)
    if q.plot:
        return plot_example(q.plot)
    if q.lines and q.lines.mode == "mark":
        return mark_pairs(q.lines)
    return None


def example_grid_work(q: GridWorkParams) -> dict[str, Any]:
    """The canonical correct response."""
    response = _task_example(q)
    values: dict[str, Any] = {b.id: b.answer for b in q.boxes} | {c.id: list(c.answer) for c in q.choices}
    return response | {"values": values} if values else response


def _task_example(q: GridWorkParams) -> dict[str, Any]:
    if q.witness is not None:
        return q.witness
    if q.task in _NESTED:
        return _derived(q) or {}
    if q.task == "path":
        if not q.write:
            return {"points": [list(p) for p in _walk(q)]}
        points = _walk(q) if q.steps else [(0, 0), (1, 0), (1, 1), (0, 1), (0, 0)]
        moves = [{"way": w, "n": n} for w, n in cast("list[tuple[str, int]]", _runs(points))]
        return {"moves": moves} | ({"points": [list(p) for p in points]} if q.own else {})
    if q.task == "pieces":
        return {"pieces": {p.id: _label(q, p.answer) for p in q.pieces}}
    if _outline(q):
        chosen = cast("Placed", _cover(q))
    elif q.need == "each":
        chosen = cast("Placed", _each(q))
    else:
        chosen = _solve(q)[: q.need]
    by_id = {t.id: t for t in q.templates}
    placements: list[dict[str, Any]] = []
    for ident, (at, turn, flip) in chosen:
        row: dict[str, Any] = {"template": ident, "at": list(at)}
        if turn:
            row["turn"] = turn
        if flip:
            row["flip"] = True
        if q.colour:
            row["colour"] = by_id[ident].colour
        if q.write:
            row["written"] = _digits(q, cast("Cells", _covered(q, by_id[ident], (at, turn, flip))))
        placements.append(row)
    return {"placements": placements}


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
    outline = _outline(q)
    good: dict[tuple[str, frozenset[tuple[int, int]]], set[tuple[int, int]]] = {}
    reason: str | None = None
    for item in raw:
        placement = as_map(item, 6)
        if placement is None:
            return BAD
        ident, at = placement.get("template"), _point(placement.get("at"))
        turn, flip = as_int(placement.get("turn", 0), 0, 3), placement.get("flip", False)
        if not isinstance(ident, str) or ident not in by_id or at is None or turn is None or type(flip) is not bool:
            return BAD
        template = by_id[ident]
        shapes = {frozenset(_turned(template.cells, t, f)) for t, f in _turns(q, template)}
        if frozenset(_turned(template.cells, turn, flip)) not in shapes:
            reason = reason or "wrong_shape"
            continue
        cells = _covered(q, template, (at, turn, flip))
        if cells is None:
            reason = reason or "outside_grid"
            continue
        key = (ident, frozenset(cells))
        if key in good:
            reason = reason or "repeated"
            continue
        if (not q.overlap or outline) and any(set(cells) & other for other in good.values()):
            reason = reason or "overlap"
            continue
        if not outline and not _makes(q, template, cells):
            reason = reason or "wrong_total"
            continue
        if q.colour and placement.get("colour") != template.colour:
            reason = reason or "wrong_colour"
            continue
        if q.write and not _written(q, cells, placement.get("written")):
            reason = reason or "wrong_numbers"
            continue
        good[key] = set(cells)
    if outline:
        done, wanted = sum(map(len, good.values())), sum(v is not None for row in _values(q) for v in row)
    elif q.need == "each":
        done, wanted = len({ident for ident, _ in good}), len(q.templates)
    else:
        done, wanted = len(good), q.need
    if done >= wanted and reason is None:
        return Verdict(True, 1.0)
    share = min(done / wanted, 0.99)
    return Verdict(False, share, reason or ("empty" if not raw else "too_few"))


def _written(q: GridWorkParams, cells: Cells, value: object) -> bool:
    written = as_list(value, 20)
    numbers = None if written is None else [as_int(n, 0, 10_000) for n in written]
    if numbers is None or None in numbers:
        return False
    found, want = cast("list[int]", numbers), _digits(q, cells)
    return found == want if q.write == "cells" else sorted(found) == sorted(want)


def _moves(q: GridWorkParams, response: Mapping[str, object]) -> Verdict:
    raw = as_list(response.get("moves"), 100)
    if raw is None:
        return BAD
    said: list[tuple[str, int]] = []
    for item in raw:
        move = as_map(item, 2)
        if move is None:
            return BAD
        way, n = move.get("way"), as_int(move.get("n"), 1, 100)
        if not isinstance(way, str) or way.upper() not in _WAYS or n is None:
            return BAD
        _extend(said, _WAYS[way.upper()], n)
    if q.own:
        drawn = as_list(response.get("points"), 100)
        points = None if drawn is None else [_point(p) for p in drawn]
        if points is None or None in points:
            return BAD
        found = cast("list[tuple[int, int]]", points)
        if any(not (0 <= c < q.cols and 0 <= r < q.rows) for c, r in found):
            return BAD
        want = _runs(found)
        if want is None or len(want) < 3:
            return Verdict(False, 0.0, "empty" if len(found) < 2 else "too_few")
    else:
        want = cast("list[tuple[str, int]]", _runs(_walk(q)))
    if said == want:
        return Verdict(True, 1.0)
    right = 0
    for one, other in zip(said, want, strict=False):
        if one != other:
            break
        right += 1
    reason = "empty" if not said else "too_few" if right == len(said) else "wrong_step"
    return Verdict(False, min(right / len(want), 0.99), reason)


def _follow(q: GridWorkParams, response: Mapping[str, object]) -> Verdict:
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


def _pieces(q: GridWorkParams, response: Mapping[str, object]) -> Verdict:
    placed = as_map(response.get("pieces"), 64)
    if placed is None or not set(placed) <= {p.id for p in q.pieces}:
        return BAD
    if q.col_labels:
        names = _labelled(q)
        # An unreadable square is a wrong one: these are typed by hand.
        if any(not isinstance(v, str) or len(v) > 12 for v in placed.values()):
            return BAD
        placed = {k: names.get("".join(cast("str", v).split()).lower(), "") for k, v in placed.items()}
    elif any(not isinstance(v, str) or not _PLACE.fullmatch(v) for v in placed.values()):
        return BAD
    right = sum(placed.get(p.id) == p.answer for p in q.pieces)
    if right == len(q.pieces):
        return Verdict(True, 1.0)
    return Verdict(False, right / len(q.pieces), "empty" if not placed else "wrong_place")


def _parts_of(q: GridWorkParams, response: Mapping[str, object]) -> list[Part] | None:
    if q.split:
        return split_parts(q.split, response)
    if q.draw:
        return draw_parts(q.draw, response)
    if q.plot:
        return plot_parts(q.plot, response)
    if q.lines:
        return lines_parts(q.lines, response)
    if q.shade:
        return shade_parts(q.shade, response)
    return terms_parts(cast("TermsSpec", q.terms), response)


def _task_verdict(q: GridWorkParams, response: Mapping[str, object]) -> Verdict:
    if q.task == "find":
        return _find(q, response)
    if q.task == "path":
        return _moves(q, response) if q.write else _follow(q, response)
    if q.task == "pieces":
        return _pieces(q, response)
    parts = _parts_of(q, response)
    return BAD if parts is None else verdict(parts)


def check_grid_work(q: GridWorkParams, response: Mapping[str, object]) -> Verdict:
    """Judge an untrusted response; never raises."""
    base = _task_verdict(q, response)
    if not (q.boxes or q.choices) or base.reason == "invalid_value":
        return base
    values = as_map(response.get("values", {}), 24)
    if values is None:
        return BAD
    wrong: list[str] = []
    for box in q.boxes:
        typed = value_of(values.get(box.id))
        if typed is None:
            wrong.append("missing_number")
        elif typed != value_of(box.answer):
            wrong.append("wrong_number")
    for choice in q.choices:
        raw = values.get(choice.id, [])
        picked = as_list([raw] if isinstance(raw, str) else raw, 12)
        if picked is None or not all(isinstance(v, str) for v in picked):
            return BAD
        if sorted(cast("list[str]", picked)) != sorted(choice.answer):
            wrong.append("wrong_choice")
    if base.correct and not wrong:
        return Verdict(True, 1.0)
    asked = len(q.boxes) + len(q.choices)
    share = (base.score + asked - len(wrong)) / (1 + asked)
    return Verdict(False, min(share, 0.99), base.reason or wrong[0])


def _made_nested(rng: random.Random, task: str) -> GridWorkParams:
    """A small made-up question for the tasks that are otherwise always authored."""
    n = rng.randint(2, 5)
    lattice = {"cols": 8, "rows": 6}
    spec: dict[str, Any]
    witness: dict[str, Any] | None = None
    if task == "split":
        spec = {"grid": [[1] * n, [1] * n], "parts": 2, "total": n}
        witness = {"parts": [[[c, r] for c in range(n)] for r in range(2)]}
        said = f"Split the grid into 2 parts that each add up to {n}."
    elif task == "draw":
        spec = {"lattice": lattice, "items": [{"id": "a", "original": [[[0, 0], [n, 0]], [[0, 0], [0, 2]]]}]}
        said = "Copy the lines."
    elif task == "plot":
        points = [[x, rng.randint(0, 6)] for x in rng.sample(range(9), n)]
        spec = {"lattice": lattice, "points": points}
        said = f"Mark the points {', '.join(f'({x}, {y})' for x, y in points)}."
    elif task == "lines":
        shown = [
            {"id": "a", "a": [0, 0], "b": [n, 0]},
            {"id": "b", "a": [0, 2], "b": [n, 2]},
            {"id": "c", "a": [0, 3], "b": [0, 6]},
        ]
        spec = {"mode": "mark", "lattice": lattice, "shown": shown}
        said = "Which lines are parallel, and which are perpendicular?"
    elif task == "shade":
        ring = [[0, 0], [100 * n, 0], [100 * n, 100], [0, 100]]
        spec = {"items": [{"id": "a", "outline": ring, "share": f"1/{n}"}]}
        part = [[0, 0], [100, 0], [100, 100], [0, 100]]
        witness = {"shaded": [{"item": "a", "polygons": [part]}]}
        said = f"Shade 1/{n} of the shape."
    else:
        spec = {"lattice": lattice, "terms": [f"1/{n}", f"1/{n}"]}
        unit = [[c, 0] for c in range(n)]
        witness = {"units": [unit], "fills": {"0": [[0, 0]], "1": [[1, 0]]}}
        said = f"Draw a diagram to show 1/{n} + 1/{n}."
    return GridWorkParams.model_validate({"task": task, "instruction": said, task: spec, "witness": witness})


def _made(rng: random.Random, p: GridWorkGeneratorParams) -> GridWorkParams:
    task = p.task or rng.choice(("find", "path", "pieces"))
    if task in _NESTED:
        return _made_nested(rng, task)
    if task == "path":
        cols, rows = 7, 9
        at = start = (rng.randrange(2, 5), rng.randrange(2, 7))
        steps: list[str] = []
        ways = {w: d for w, d in ARROWS.items() if p.diagonals or len(w) == 1}
        for _ in range(rng.randint(*p.moves())):
            way = rng.choice([w for w, (dc, dr) in ways.items() if 0 <= at[0] + dc < cols and 0 <= at[1] + dr < rows])
            at = (at[0] + ARROWS[way][0], at[1] + ARROWS[way][1])
            steps.append(way)
        return GridWorkParams.model_validate({"task": task, "cols": cols, "rows": rows, "start": start, "steps": steps})
    if task == "pieces":
        places = rng.sample([f"{c}{r}" for c in "ABCD" for r in range(1, 5)], p.pieces or 6)
        pieces = [{"id": f"p{i + 1}", "art": f"piece-{i + 1}", "answer": a} for i, a in enumerate(places)]
        return GridWorkParams.model_validate({"task": task, "cols": 4, "rows": 4, "pieces": pieces})
    # One place only makes the total, so finding a block is finding the block.
    while True:
        grid = ["".join(str(rng.randint(1, p.digit_max or 5)) for _ in range(4)) for _ in range(4)]
        cells = rng.choice(([(0, 0), (1, 0), (0, 1), (1, 1)], [(0, 0), (1, 0), (2, 0), (3, 0)]))
        total = sum(int(grid[r][c]) for c, r in cells)
        width, height = 1 + max(c for c, _ in cells), 1 + max(r for _, r in cells)
        places = [(x, y) for x in range(5 - width) for y in range(5 - height)]
        if sum(sum(int(grid[y + r][x + c]) for c, r in cells) == total for x, y in places) == 1:
            break
    return GridWorkParams.model_validate(
        {"task": task, "grid": grid, "templates": [{"id": "a", "cells": cells}], "total": total, "need": 1}
    )


def _prompt(q: GridWorkParams) -> str:
    if q.instruction:
        return q.instruction
    if q.task == "path":
        if q.write:
            return "Draw a shape and write its moves." if q.own else "Write the moves that draw this shape."
        return "Start at the dot and follow the arrows."
    if q.task == "pieces":
        return "Where does each piece belong?"
    if _outline(q):
        return "Cover the shape with the pieces."
    rules = [_rule(q, t) for t in q.templates]
    rule = rules[0]
    if any(other != rule for other in rules) or rule is None:
        return "Find each shape where its numbers make the number shown."
    if rule.product is not None:
        return f"Find each shape where its numbers multiply to {rule.product}."
    return f"Find each shape where its numbers add up to {rule.sum}."


class GridWorkGeneratorParams(PooledParams, _Frozen):
    task: Task | None = None
    spec: GridWorkParams | None = None
    # Bounds on a drawn (not authored) question, so a ladder can start small.
    moves_min: int | None = Field(default=None, ge=1, le=20)  # path: fewest arrows (4)
    moves_max: int | None = Field(default=None, ge=1, le=20)  # path: most arrows (8)
    diagonals: bool = True  # path: false uses up, down, left and right only
    pieces: int | None = Field(default=None, ge=2, le=12)  # pieces: how many to place (6)
    digit_max: int | None = Field(default=None, ge=1, le=9)  # find: the biggest digit on the grid (5)

    @model_validator(mode="after")
    def _bounds_fit_the_task(self) -> GridWorkGeneratorParams:
        # A bound for another task would be silently ignored, and the ladder it was meant to make would not be there.
        path = self.moves_min is not None or self.moves_max is not None or not self.diagonals
        if (
            (path and self.task != "path")
            or (self.pieces is not None and self.task != "pieces")
            or (self.digit_max is not None and self.task != "find")
        ):
            raise ValueError("moves and diagonals need task 'path'; pieces needs 'pieces'; digit_max needs 'find'")
        low, high = self.moves()
        if low > high:
            raise ValueError("moves_min is above moves_max")
        return self

    def moves(self) -> tuple[int, int]:
        low = self.moves_min if self.moves_min is not None else min(4, self.moves_max or 4)
        return low, self.moves_max if self.moves_max is not None else max(8, low)


def _nested_stimulus(q: GridWorkParams) -> dict[str, Any]:
    """What each nested task shows: what is printed, never what is to be found."""
    if q.split:
        return q.split.model_dump(mode="json", include={"grid", "parts", "total", "congruent", "colours"})
    if q.draw:
        return draw_stimulus(q.draw)
    if q.plot:
        plot = q.plot
        out = plot.model_dump(mode="json", include={"lattice", "shown_points", "shown_segments", "mirror"})
        out["draws"] = {"lines": bool(plot_wanted(plot)[1]), "fills": bool(plot.fills)}
        if plot.fills:
            out["colours"] = sorted({f.colour for f in plot.fills})
        return out
    if q.lines:
        lines = q.lines
        out = lines.model_dump(mode="json", include={"mode", "lattice", "shown", "labels", "dots"})
        if lines.mode == "join":
            out["quads"] = [quad.id for quad in lines.quads]
        return out
    if q.shade:
        return {
            "items": [i.model_dump(mode="json", include={"id", "outline", "divisions"}) for i in q.shade.items],
            "snap": q.shade.snap,
        }
    terms = cast("TermsSpec", q.terms)
    return {"lattice": terms.lattice.model_dump(mode="json"), "terms": len(terms.terms), "subtract": terms.subtract}


class GridWorkGenerator(PictureFamily[GridWorkParams]):
    """Native generator for `strata.maths.grid_work@1`."""

    ref = "strata.maths.grid_work"
    question_model = GridWorkParams
    params_model = GridWorkGeneratorParams
    lean_key = True

    def question(self, params: BaseModel, rng: random.Random) -> GridWorkParams:
        p = cast("GridWorkGeneratorParams", params)
        return p.spec or _made(rng, p)

    def stimulus(self, q: GridWorkParams, rng: random.Random) -> dict[str, Any]:
        out: dict[str, Any] = {"kind": "grid_work", "task": q.task, "prompt": _prompt(q)}
        if q.task == "find":
            outline = _outline(q)
            out |= {
                "grid": [row if isinstance(row, str) else list(row) for row in q.grid],
                "templates": [t.model_dump(mode="json", exclude_none=True) for t in q.templates],
                "outline": outline,
                "total": q.total,
                "need": len(q.templates) if q.need == "each" else q.need,
                "write": q.write,
            }
            if q.rule:
                out["rule"] = q.rule.model_dump(mode="json", exclude_none=True)
            if q.orient != "translate":
                out["orient"] = q.orient
            if q.colour:
                out["colour"] = True
        elif q.task == "path":
            out |= {"cols": q.cols, "rows": q.rows, "start": list(q.start), "steps": list(q.steps)}
            if q.write:
                # The arrows are the answer: a shape to describe is shown as its drawing instead.
                del out["start"], out["steps"]
                out |= {"write": True, "own": q.own}
                if not q.own:
                    out["shape"] = [list(p) for p in _walk(q)]
        elif q.task == "pieces":
            shown = [{"id": p.id, "art": p.art} for p in q.pieces]
            rng.shuffle(shown)
            out |= {"cols": q.cols, "rows": q.rows, "pieces": shown}
            if q.col_labels:
                out |= {"col_labels": list(q.col_labels), "row_labels": list(q.row_labels)}
        else:
            out |= _nested_stimulus(q)
        if q.boxes:
            out["boxes"] = [{"id": b.id, "label": b.label} for b in q.boxes]
        if q.choices:
            out["choices"] = [{"id": c.id, "label": c.label, "options": list(c.options)} for c in q.choices]
        return out

    def example(self, q: GridWorkParams) -> dict[str, Any]:
        return example_grid_work(q)

    def judge(self, q: GridWorkParams, response: Mapping[str, object]) -> Verdict:
        return check_grid_work(q, response)

    def traps(self, q: GridWorkParams) -> list[tuple[dict[str, Any], str]]:
        if q.task == "path" and not q.write:
            points = example_grid_work(q)["points"]
            c, r = points[-1]
            return [({"points": [*points[:-1], [c + 1, r]]}, "wrong_step")]
        return []
