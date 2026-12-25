"""Five small interactions no other family covers (MEP `other-interactions`), each its own generator:

`strata.maths.heard_count@1`, `mark_correct@1`, `basket_additions@1`, `number_crossword@1` and `round_route@1`.

No search here is unbounded: the crossword fill has a node budget and the route is solved over at most ten places."""

from __future__ import annotations

import itertools
import operator
import random
from collections import Counter
from collections.abc import Callable, Mapping
from typing import Any, Literal, TypeVar, cast

from pydantic import BaseModel, ConfigDict, Field, model_validator

from strata_python.exercises import Verdict
from strata_python.maths._picture_family import BAD, PictureFamily, as_int, as_list, as_map
from strata_python.templates.pool import PooledParams

__all__ = [
    "BasketGenerator",
    "BasketParams",
    "CrosswordGenerator",
    "CrosswordParams",
    "HeardCountGenerator",
    "HeardCountParams",
    "MarkCorrectGenerator",
    "MarkCorrectParams",
    "RoundRouteGenerator",
    "RoundRouteParams",
]


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


T = TypeVar("T")


def _made_or[T](spec: T | None, make: Callable[[], T]) -> T:
    return make() if spec is None else spec


# ---------------------------------------------------------------- heard count

_GAP_MS = 600  # sounds are evenly spaced, at least 450 ms apart
_SOUNDS = {"clap": "claps", "stamp": "stamps", "knock": "knocks"}


class HeardCountParams(_Frozen):
    sound: Literal["clap", "stamp", "knock"]
    count: int = Field(ge=1, le=40)
    change: int = Field(default=0, ge=-10, le=10)

    @model_validator(mode="after")
    def _check(self) -> HeardCountParams:
        if self.count + self.change < 0:
            raise ValueError("the answer cannot be below 0")
        return self


class _HeardGeneratorParams(PooledParams, _Frozen):
    """Without `spec` each round is drawn, within these bounds, so a step can be easy and still vary."""

    spec: HeardCountParams | None = None
    count_min: int = Field(default=3, ge=1, le=40)
    count_max: int = Field(default=12, ge=1, le=40)
    change_max: int = Field(default=5, ge=0, le=10)  # 0: only "how many?"

    @model_validator(mode="after")
    def _check(self) -> _HeardGeneratorParams:
        if self.count_min > self.count_max:
            raise ValueError("count_min is above count_max")
        return self


class HeardCountGenerator(PictureFamily[HeardCountParams]):
    """Native generator for `strata.maths.heard_count@1`.

    The player has to be told when to sound, so `times_ms` is in the stimulus: it must never be drawn."""

    ref = "strata.maths.heard_count"
    question_model = HeardCountParams
    params_model = _HeardGeneratorParams

    def question(self, params: BaseModel, rng: random.Random) -> HeardCountParams:
        p = cast("_HeardGeneratorParams", params)

        def make() -> HeardCountParams:
            sound = rng.choice(("clap", "stamp", "knock"))
            count = rng.randint(p.count_min, p.count_max)
            fewer = min(p.change_max, count - 1)
            change = 0
            if p.change_max:
                change = rng.choice((0, 0, rng.randint(1, p.change_max), -rng.randint(1, fewer) if fewer else 0))
            return HeardCountParams(sound=sound, count=count, change=change)

        return _made_or(p.spec, make)

    def stimulus(self, q: HeardCountParams, rng: random.Random) -> dict[str, Any]:
        del rng
        many = _SOUNDS[q.sound]
        if q.change:
            prompt = f"Listen. Write {abs(q.change)} {'more' if q.change > 0 else 'fewer'} than the number of {many}."
        else:
            prompt = f"Listen. How many {many} do you hear?"
        times = [i * _GAP_MS for i in range(q.count)]
        return {"kind": "heard_count", "sound": q.sound, "times_ms": times, "needs_sound": True, "prompt": prompt}

    def example(self, q: HeardCountParams) -> dict[str, Any]:
        return {"heard": q.count + q.change}

    def judge(self, q: HeardCountParams, response: Mapping[str, object]) -> Verdict:
        heard = as_int(response.get("heard"), -1000, 1000)
        if heard is None:
            return BAD
        right = heard == q.count + q.change
        return Verdict(right, float(right), None if right else "wrong_number")

    def traps(self, q: HeardCountParams) -> list[tuple[dict[str, Any], str]]:
        return [({"heard": q.count + q.change + 1}, "wrong_number")]


# ---------------------------------------------------------------- mark and correct

_COMPARE: dict[str, Callable[[int, int], bool]] = {"<": operator.lt, ">": operator.gt, "=": operator.eq}


class Statement(_Frozen):
    id: str = Field(pattern=r"^[a-z0-9-]{1,20}$")
    left: tuple[int, Literal["+", "-"], int]
    sign: Literal["<", ">", "="]
    right: int = Field(ge=0, le=1000)
    unit: str = Field(default="", max_length=10)

    @property
    def value(self) -> int:
        a, op, b = self.left
        return a + b if op == "+" else a - b

    @property
    def true(self) -> bool:
        return _COMPARE[self.sign](self.value, self.right)


class MarkCorrectParams(_Frozen):
    statements: tuple[Statement, ...] = Field(min_length=1, max_length=8)

    @model_validator(mode="after")
    def _check(self) -> MarkCorrectParams:
        if len({s.id for s in self.statements}) != len(self.statements):
            raise ValueError("statements need their own ids")
        if any(not 0 <= v <= 1000 for s in self.statements for v in (s.left[0], s.left[2], s.value)):
            raise ValueError("sides run from 0 to 1000")
        return self


class _MarkGeneratorParams(PooledParams, _Frozen):
    """Without `spec` the statements are drawn: `statements` of them, with sides no bigger than `number_max`."""

    spec: MarkCorrectParams | None = None
    statements: int = Field(default=3, ge=1, le=8)
    number_max: int | None = Field(default=None, ge=5, le=1000)  # unset: two-digit sums, to 60 and 19
    operations: tuple[Literal["+", "-"], ...] = Field(default=("+", "-"), min_length=1, max_length=2)
    signs: tuple[Literal["<", ">", "="], ...] = Field(default=("<", ">", "="), min_length=1, max_length=3)


def _mark_one(s: Statement, raw: object) -> str | None:
    """Why this statement is not dealt with, or None; "invalid_value" for something unreadable."""
    if raw is None:
        return "wrong_mark"
    got = as_map(raw, 3)
    if got is None or set(got) - {"mark", "sign", "right"} or got.get("mark") not in ("tick", "cross"):
        return "invalid_value"
    if (got["mark"] == "tick") != s.true:
        return "wrong_mark"
    if s.true:
        return None  # a tick ignores edits
    sign, right = got.get("sign", s.sign), got.get("right", s.right)
    if right is None:
        return "not_corrected"
    if not isinstance(sign, str) or sign not in _COMPARE or (number := as_int(right, 0, 100_000)) is None:
        return "invalid_value"
    if (sign, number) == (s.sign, s.right):
        return "not_corrected"
    return None if _COMPARE[sign](s.value, number) else "still_false"


class MarkCorrectGenerator(PictureFamily[MarkCorrectParams]):
    """Native generator for `strata.maths.mark_correct@1`."""

    ref = "strata.maths.mark_correct"
    question_model = MarkCorrectParams
    params_model = _MarkGeneratorParams

    def question(self, params: BaseModel, rng: random.Random) -> MarkCorrectParams:
        p = cast("_MarkGeneratorParams", params)

        def make() -> MarkCorrectParams:
            made: list[Statement] = []
            top = p.number_max
            for i in range(p.statements):
                op: Literal["+", "-"]
                if top is None:
                    a, b = rng.randint(20, 60), rng.randint(2, 19)
                    op = rng.choice(p.operations)
                else:
                    op = rng.choice(p.operations)
                    # The answer of a sum and the start of a take-away stay within the top.
                    a = rng.randint(1, top - 1) if op == "+" else rng.randint(2, top)
                    b = rng.randint(1, top - a) if op == "+" else rng.randint(1, a)
                value = a + b if op == "+" else a - b
                sign: Literal["<", ">", "="] = rng.choice(p.signs)
                step = 3 if top is None or top > 20 else 1
                right = max(0, value + rng.choice((-step, 0, step)))
                made.append(Statement(id=f"s{i + 1}", left=(a, op, b), sign=sign, right=right))
            return MarkCorrectParams(statements=tuple(made))

        return _made_or(p.spec, make)

    def stimulus(self, q: MarkCorrectParams, rng: random.Random) -> dict[str, Any]:
        del rng
        return {
            "kind": "mark_correct",
            "statements": [s.model_dump(mode="json") for s in q.statements],
            "prompt": "Tick the true ones. Cross the wrong ones and put them right.",
        }

    def faults(self, q: MarkCorrectParams, response: Mapping[str, object]) -> list[str | None]:
        return [_mark_one(s, response.get(s.id)) for s in q.statements]

    def example(self, q: MarkCorrectParams) -> dict[str, Any]:
        return {
            s.id: {"mark": "tick"} if s.true else {"mark": "cross", "sign": "=", "right": s.value} for s in q.statements
        }

    def judge(self, q: MarkCorrectParams, response: Mapping[str, object]) -> Verdict:
        if set(response) - {s.id for s in q.statements}:
            return BAD
        faults = self.faults(q, response)
        if "invalid_value" in faults:
            return BAD
        wrong = [f for f in faults if f]
        score = 1 - len(wrong) / len(faults)
        return Verdict(True, 1.0) if not wrong else Verdict(False, score, wrong[0])

    def traps(self, q: MarkCorrectParams) -> list[tuple[dict[str, Any], str]]:
        first = q.statements[0]
        flipped = {"mark": "cross" if first.true else "tick"}
        return [({**self.example(q), first.id: flipped}, "wrong_mark")]


# ---------------------------------------------------------------- basket additions

_MAX_COPIES = 40


class Priced(_Frozen):
    id: str = Field(pattern=r"^[a-z0-9-]{1,20}$")
    art: str = Field(min_length=1, max_length=40)
    p: int = Field(ge=1, le=1000)


class Box(_Frozen):
    id: str = Field(pattern=r"^[a-z0-9-]{1,20}$")
    total: int | None = Field(default=None, ge=1, le=2000)
    purse: tuple[Literal[1, 2, 5, 10, 20, 50, 100, 200], ...] = Field(default=(), max_length=20)


def _fill(items: tuple[Priced, ...], most: int) -> dict[int, list[Priced]]:
    """The fewest things that cost each sum up to `most`."""
    made: dict[int, list[Priced]] = {0: []}
    for amount in range(1, most + 1):
        choices = [[*made[amount - i.p], i] for i in items if amount - i.p in made]
        if choices:
            made[amount] = min(choices, key=len)
    return made


class BasketParams(_Frozen):
    items: tuple[Priced, ...] = Field(min_length=1, max_length=10)
    boxes: tuple[Box, ...] = Field(min_length=1, max_length=6)

    @model_validator(mode="after")
    def _check(self) -> BasketParams:
        if len({i.id for i in self.items}) != len(self.items) or len({b.id for b in self.boxes}) != len(self.boxes):
            raise ValueError("items and boxes need their own ids")
        if any((b.total is None) == (not b.purse) for b in self.boxes):
            raise ValueError("a box has one of total or purse")
        for box in self.boxes:
            if box.total is not None:
                made = _fill(self.items, box.total).get(box.total)
                if made is None or len(made) > _MAX_COPIES:
                    raise ValueError(f"nothing costs {box.total}p")
            elif min(i.p for i in self.items) > sum(box.purse):
                raise ValueError("the purse cannot pay for anything")
        return self


class _BasketGeneratorParams(PooledParams, _Frozen):
    spec: BasketParams | None = None


def _money(value: object) -> int | None:
    """Pence, or `{pounds, pence}` as two boxes."""
    if isinstance(value, Mapping):
        got = as_map(cast("object", value), 2)
        if got is None or set(got) - {"pounds", "pence"}:
            return None
        pounds, pence = as_int(got.get("pounds", 0), 0, 100), as_int(got.get("pence", 0), 0, 10_000)
        return None if pounds is None or pence is None else 100 * pounds + pence
    return as_int(value, 0, 100_000)


def _box_fault(q: BasketParams, box: Box, raw: object) -> str | None:
    if raw is None:
        return "empty"
    got = as_map(raw, 3)
    if got is None or set(got) - {"items", "terms", "total"}:
        return "invalid_value"
    prices = {i.id: i.p for i in q.items}
    ids = as_list(got.get("items", []), _MAX_COPIES)
    terms = as_list(got.get("terms", []), _MAX_COPIES)
    if ids is None or terms is None or not all(isinstance(i, str) and i in prices for i in ids):
        return "invalid_value"
    written = [_money(t) for t in terms]
    total = None if got.get("total") is None else _money(got["total"])
    if None in written or (got.get("total") is not None and total is None):
        return "invalid_value"
    if not ids:
        return "empty"
    cost = [prices[i] for i in cast("list[str]", ids)]
    spent = sum(cost)
    if box.total is not None:
        if spent != box.total:
            return "wrong_sum"
    elif spent > sum(box.purse):
        return "overspend"
    if Counter(written) != Counter(cost) or (total != spent and (box.purse or total is not None)):
        return "addition_mismatch"
    return None


class BasketGenerator(PictureFamily[BasketParams]):
    """Native generator for `strata.maths.basket_additions@1`."""

    ref = "strata.maths.basket_additions"
    question_model = BasketParams
    params_model = _BasketGeneratorParams

    def question(self, params: BaseModel, rng: random.Random) -> BasketParams:
        def make() -> BasketParams:
            prices = rng.sample((10, 20, 30, 40, 50), 3)
            items = tuple(Priced(id=f"i{n}", art=art, p=p) for n, (art, p) in
                          enumerate(zip(("bun", "crisps", "apple"), prices, strict=True)))  # fmt: skip
            boxes = tuple(Box(id=f"b{n + 1}", total=sum(rng.choices(prices, k=2))) for n in range(2))
            return BasketParams(items=items, boxes=boxes)

        return _made_or(cast("_BasketGeneratorParams", params).spec, make)

    def stimulus(self, q: BasketParams, rng: random.Random) -> dict[str, Any]:
        del rng
        return {
            "kind": "basket_additions",
            "items": [i.model_dump(mode="json") for i in q.items],
            "boxes": [b.model_dump(mode="json", exclude_none=True, exclude_defaults=True) for b in q.boxes],
            "prompt": "Put things in each box and write the addition.",
        }

    def example(self, q: BasketParams) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for box in q.boxes:
            if box.total is not None:
                chosen = _fill(q.items, box.total)[box.total]
            else:
                chosen = [min(q.items, key=lambda i: i.p)]
            out[box.id] = {
                "items": [i.id for i in chosen],
                "terms": [i.p for i in chosen],
                "total": sum(i.p for i in chosen),
            }
        return out

    def faults(self, q: BasketParams, response: Mapping[str, object]) -> list[str | None]:
        return [_box_fault(q, box, response.get(box.id)) for box in q.boxes]

    def judge(self, q: BasketParams, response: Mapping[str, object]) -> Verdict:
        if set(response) - {b.id for b in q.boxes}:
            return BAD
        faults = self.faults(q, response)
        if "invalid_value" in faults:
            return BAD
        wrong = [f for f in faults if f]
        score = 1 - len(wrong) / len(faults)
        return Verdict(True, 1.0) if not wrong else Verdict(False, score, wrong[0])

    def traps(self, q: BasketParams) -> list[tuple[dict[str, Any], str]]:
        good = self.example(q)
        first = q.boxes[0].id
        return [({**good, first: {**good[first], "terms": []}}, "addition_mismatch")]


# ---------------------------------------------------------------- number crossword

_FILL_BUDGET = 200_000


class Digits(_Frozen):
    units_times_tens: int = Field(ge=0, le=9)


class ClueRule(_Frozen):
    equals: int | None = Field(default=None, ge=0, le=9999)
    odd: bool | None = None
    over: int | None = Field(default=None, ge=0, le=9999)
    under: int | None = Field(default=None, ge=0, le=10_000)
    divisible_by: int | None = Field(default=None, ge=1, le=100)
    digits: Digits | None = None
    largest_digits: int | None = Field(default=None, ge=1, le=4)

    def holds(self, n: int) -> bool:
        return not (
            (self.equals is not None and n != self.equals)
            or (self.odd is not None and bool(n % 2) != self.odd)
            or (self.over is not None and not n > self.over)
            or (self.under is not None and not n < self.under)
            or (self.divisible_by is not None and n % self.divisible_by)
            or (self.digits is not None and (n < 10 or n % 10 != self.digits.units_times_tens * (n // 10 % 10)))
            or (self.largest_digits is not None and n != 10**self.largest_digits - 1)
        )


class Entry(_Frozen):
    label: str = Field(min_length=1, max_length=4)
    dir: Literal["across", "down"]
    cells: tuple[int, ...] = Field(min_length=1, max_length=4)
    text: str = Field(min_length=1, max_length=120)
    rule: ClueRule


def _number_of(entry: Entry, digits: Mapping[int, int]) -> int | None:
    """The number an entry reads, or None with a leading zero."""
    if len(entry.cells) > 1 and digits[entry.cells[0]] == 0:
        return None
    return int("".join(str(digits[c]) for c in entry.cells))


class CrosswordParams(_Frozen):
    cells: tuple[tuple[int, int], ...] = Field(min_length=2, max_length=30)
    entries: tuple[Entry, ...] = Field(min_length=1, max_length=12)

    @model_validator(mode="after")
    def _check(self) -> CrosswordParams:
        if len(set(self.cells)) != len(self.cells) or any(not 0 <= v <= 20 for c in self.cells for v in c):
            raise ValueError("cells are different squares of a small grid")
        if len({(e.label, e.dir) for e in self.entries}) != len(self.entries):
            raise ValueError("entries need their own label and direction")
        for entry in self.entries:
            if any(not 0 <= c < len(self.cells) for c in entry.cells):
                raise ValueError("an entry names a cell that is not there")
            squares = [self.cells[c] for c in entry.cells]
            step = (0, 1) if entry.dir == "across" else (1, 0)
            if any((b[0] - a[0], b[1] - a[1]) != step for a, b in itertools.pairwise(squares)):
                raise ValueError("an entry runs across or down without a gap")
        if {c for e in self.entries for c in e.cells} != set(range(len(self.cells))):
            raise ValueError("every cell belongs to an entry")
        if solve_crossword(self) is None:
            raise ValueError("there is no way to fill the grid (or too many to search)")
        return self


def solve_crossword(q: CrosswordParams) -> list[int] | None:
    """One filling, or None when there is none within the search budget."""
    options: list[list[tuple[int, ...]]] = []
    for entry in q.entries:
        low = 0 if len(entry.cells) == 1 else 10 ** (len(entry.cells) - 1)
        fits = [tuple(int(d) for d in str(n)) for n in range(low, 10 ** len(entry.cells)) if entry.rule.holds(n)]
        options.append(fits)
    order = sorted(range(len(q.entries)), key=lambda i: len(options[i]))
    budget = _FILL_BUDGET

    def walk(at: int, filled: dict[int, int]) -> dict[int, int] | None:
        nonlocal budget
        if at == len(order):
            return filled
        entry = q.entries[order[at]]
        for digits in options[order[at]]:
            budget -= 1
            if budget <= 0:
                return None
            if any(filled.get(c, d) != d for c, d in zip(entry.cells, digits, strict=True)):
                continue
            found = walk(at + 1, filled | dict(zip(entry.cells, digits, strict=True)))
            if found is not None:
                return found
        return None

    found = walk(0, {})
    return None if found is None else [found[i] for i in range(len(q.cells))]


class _CrosswordGeneratorParams(PooledParams, _Frozen):
    """Without `spec` a two by two grid is drawn from digits up to `digit_max`."""

    spec: CrosswordParams | None = None
    digit_max: int = Field(default=9, ge=2, le=9)


class CrosswordGenerator(PictureFamily[CrosswordParams]):
    """Native generator for `strata.maths.number_crossword@1`."""

    ref = "strata.maths.number_crossword"
    question_model = CrosswordParams
    params_model = _CrosswordGeneratorParams

    def question(self, params: BaseModel, rng: random.Random) -> CrosswordParams:
        def make() -> CrosswordParams:
            top = cast("_CrosswordGeneratorParams", params).digit_max
            a, b, c, d = (rng.randint(1, top) for _ in range(4))
            rows = [(10 * a + b, "across", (0, 1)), (10 * c + d, "across", (2, 3))]
            rows += [(10 * a + c, "down", (0, 2)), (10 * b + d, "down", (1, 3))]
            entries = tuple(
                Entry(
                    label="ab"[i % 2],
                    dir=cast("Literal['across', 'down']", way),
                    cells=cells,
                    text=f"{n - (k := rng.randint(1, min(9, n)))} + {k}",
                    rule=ClueRule(equals=n),
                )
                for i, (n, way, cells) in enumerate(rows)
            )
            return CrosswordParams(cells=((0, 0), (0, 1), (1, 0), (1, 1)), entries=entries)

        return _made_or(cast("_CrosswordGeneratorParams", params).spec, make)

    def stimulus(self, q: CrosswordParams, rng: random.Random) -> dict[str, Any]:
        del rng
        return {
            "kind": "number_crossword",
            "cells": [list(c) for c in q.cells],
            "entries": [e.model_dump(mode="json", exclude={"rule"}) for e in q.entries],
            "prompt": "Fill in the number puzzle.",
        }

    def example(self, q: CrosswordParams) -> dict[str, Any]:
        return {"cells": solve_crossword(q)}

    def failed(self, q: CrosswordParams, response: Mapping[str, object]) -> list[Entry] | str:
        """The clues the filling breaks, or why it cannot be marked."""
        raw = as_list(response.get("cells"), 30)
        if raw is None or len(raw) != len(q.cells):
            return "invalid_value"
        if any(v is None for v in raw):
            return "incomplete"
        digits = {i: d for i, v in enumerate(raw) if (d := as_int(v, 0, 9)) is not None}
        if len(digits) != len(raw):
            return "invalid_value"
        return [e for e in q.entries if (n := _number_of(e, digits)) is None or not e.rule.holds(n)]

    def judge(self, q: CrosswordParams, response: Mapping[str, object]) -> Verdict:
        failed = self.failed(q, response)
        if isinstance(failed, str):
            return BAD if failed == "invalid_value" else Verdict(False, 0.0, failed)
        if not failed:
            return Verdict(True, 1.0)
        return Verdict(False, 1 - len(failed) / len(q.entries), "clue_failed")

    def traps(self, q: CrosswordParams) -> list[tuple[dict[str, Any], str]]:
        return [({"cells": [None] * len(q.cells)}, "incomplete")]


# ---------------------------------------------------------------- round route

_MAX_PLACES = 10


class Place(_Frozen):
    id: str = Field(pattern=r"^[A-Za-z0-9-]{1,20}$")
    label: str = Field(min_length=1, max_length=40)
    x: float = Field(ge=0, le=1000)
    y: float = Field(ge=0, le=1000)


class Road(_Frozen):
    a: str
    b: str
    m: int = Field(ge=1, le=1000)


class Part(_Frozen):
    id: str = Field(pattern=r"^[a-z0-9-]{1,20}$")
    max: int | None = Field(default=None, ge=1, le=100_000)  # the walk must be shorter than this


def _lengths(q: RoundRouteParams) -> dict[frozenset[str], int]:
    return {frozenset((e.a, e.b)): e.m for e in q.edges}


def shortest_round(q: RoundRouteParams) -> list[str] | None:
    """The shortest walk from the start through every place and back (Held-Karp over shortest ways between places)."""
    ids = [q.start, *(n.id for n in q.nodes if n.id != q.start)]
    size = len(ids)
    far = 10**9
    away = [[0 if a == b else far for b in range(size)] for a in range(size)]
    via = [list(range(size)) for _ in range(size)]
    for edge in q.edges:
        a, b = ids.index(edge.a), ids.index(edge.b)
        away[a][b] = away[b][a] = edge.m
    for k in range(size):
        for i in range(size):
            for j in range(size):
                if away[i][k] + away[k][j] < away[i][j]:
                    away[i][j] = away[i][k] + away[k][j]
                    via[i][j] = via[i][k]
    if any(far in row for row in away):
        return None
    best: dict[tuple[int, int], tuple[int, list[int]]] = {(1, 0): (0, [0])}
    for seen in range(1, 1 << size, 2):
        for last in range(size):
            if (seen, last) not in best:
                continue
            length, order = best[(seen, last)]
            for new in range(1, size):
                if seen >> new & 1:
                    continue
                key, made = (seen | 1 << new, new), length + away[last][new]
                if key not in best or made < best[key][0]:
                    best[key] = (made, [*order, new])
    full = (1 << size) - 1
    _, order = min((best[(full, k)][0] + away[k][0], best[(full, k)][1]) for k in range(size) if (full, k) in best)
    walk = [0]
    for goal in [*order[1:], 0]:
        while walk[-1] != goal:
            walk.append(via[walk[-1]][goal])
    return [ids[i] for i in walk]


def _walk_length(q: RoundRouteParams, route: list[str]) -> int:
    lengths = _lengths(q)
    return sum(lengths[frozenset(pair)] for pair in itertools.pairwise(route))


class RoundRouteParams(_Frozen):
    nodes: tuple[Place, ...] = Field(min_length=2, max_length=_MAX_PLACES)
    edges: tuple[Road, ...] = Field(min_length=1, max_length=45)
    start: str
    parts: tuple[Part, ...] = Field(min_length=1, max_length=4)

    @model_validator(mode="after")
    def _check(self) -> RoundRouteParams:
        ids = {n.id for n in self.nodes}
        if len(ids) != len(self.nodes) or len({p.id for p in self.parts}) != len(self.parts) or self.start not in ids:
            raise ValueError("places and parts need their own ids, and the start is a place")
        if any(e.a not in ids or e.b not in ids or e.a == e.b for e in self.edges):
            raise ValueError("an edge joins two places")
        if len(_lengths(self)) != len(self.edges):
            raise ValueError("one edge between two places")
        route = shortest_round(self)
        if route is None:
            raise ValueError("some place cannot be reached")
        if any(p.max is not None and _walk_length(self, route) >= p.max for p in self.parts):
            raise ValueError("no walk is short enough")
        return self


class _RouteGeneratorParams(PooledParams, _Frozen):
    """Without `spec` a zoo map is drawn: the start and `places` others in a loop, with one short cut from three up."""

    spec: RoundRouteParams | None = None
    places: int = Field(default=3, ge=2, le=6)
    road_min: int = Field(default=10, ge=1, le=100)
    road_max: int = Field(default=25, ge=1, le=100)

    @model_validator(mode="after")
    def _check(self) -> _RouteGeneratorParams:
        if self.road_min > self.road_max:
            raise ValueError("road_min is above road_max")
        return self


def _route_fault(q: RoundRouteParams, part: Part, raw: object) -> str | None:
    if raw is None:
        return "empty"
    got = as_map(raw, 2)
    if got is None or set(got) - {"route", "length"}:
        return "invalid_value"
    route = as_list(got.get("route", []), 100)  # ten places, at most nine roads between two
    ids = {n.id for n in q.nodes}
    if route is None or not all(isinstance(r, str) and r in ids for r in route):
        return "invalid_value"
    walk = cast("list[str]", route)
    if len(walk) < 2 or walk[0] != q.start or walk[-1] != q.start:
        return "not_round"
    lengths = _lengths(q)
    if any(frozenset(pair) not in lengths for pair in itertools.pairwise(walk)):
        return "no_path"
    if set(walk) != ids:
        return "missed_place"
    total = _walk_length(q, walk)
    typed = got.get("length")
    if typed is None or as_int(typed, 0, 10**9) != total:
        return "wrong_length"
    return "too_long" if part.max is not None and total >= part.max else None


_START = ("s", "Start", 500, 900)
_ZOO: dict[int, tuple[tuple[str, str, int, int], ...]] = {
    n: (_START, *spots)
    for n, spots in {
        2: (("a", "Lions", 150, 200), ("b", "Seals", 850, 200)),
        3: (("a", "Lions", 150, 500), ("b", "Zebras", 500, 100), ("c", "Seals", 850, 500)),
        4: (("a", "Lions", 120, 560), ("b", "Zebras", 290, 120), ("c", "Seals", 710, 120), ("d", "Owls", 880, 560)),
        5: (("a", "Lions", 110, 620), ("b", "Zebras", 180, 220), ("c", "Seals", 500, 90), ("d", "Owls", 820, 220),
            ("e", "Bears", 890, 620)),
        6: (("a", "Lions", 110, 650), ("b", "Zebras", 100, 320), ("c", "Seals", 320, 100), ("d", "Owls", 680, 100),
            ("e", "Bears", 900, 320), ("f", "Snakes", 890, 650)),
    }.items()
}  # fmt: skip


class RoundRouteGenerator(PictureFamily[RoundRouteParams]):
    """Native generator for `strata.maths.round_route@1`."""

    ref = "strata.maths.round_route"
    question_model = RoundRouteParams
    params_model = _RouteGeneratorParams

    def question(self, params: BaseModel, rng: random.Random) -> RoundRouteParams:
        p = cast("_RouteGeneratorParams", params)

        def make() -> RoundRouteParams:
            spots = _ZOO[p.places]
            nodes = tuple(Place(id=i, label=name, x=x, y=y) for i, name, x, y in spots)
            ids = [i for i, _, _, _ in spots]
            pairs = [*itertools.pairwise(ids), (ids[-1], ids[0])]
            if len(ids) > 3:
                pairs.append((ids[0], ids[2]))
            edges = tuple(Road(a=a, b=b, m=rng.randint(p.road_min, p.road_max)) for a, b in pairs)
            return RoundRouteParams(nodes=nodes, edges=edges, start="s", parts=(Part(id="a"),))

        return _made_or(p.spec, make)

    def stimulus(self, q: RoundRouteParams, rng: random.Random) -> dict[str, Any]:
        del rng
        name = next(n.label for n in q.nodes if n.id == q.start)
        return {
            "kind": "round_route",
            "nodes": [n.model_dump(mode="json") for n in q.nodes],
            "edges": [e.model_dump(mode="json") for e in q.edges],
            "start": q.start,
            "parts": [p.model_dump(mode="json", exclude_none=True) for p in q.parts],
            "prompt": f"Walk from {name} past every place and back. How long is your walk?",
        }

    def example(self, q: RoundRouteParams) -> dict[str, Any]:
        route = cast("list[str]", shortest_round(q))
        return {p.id: {"route": route, "length": _walk_length(q, route)} for p in q.parts}

    def faults(self, q: RoundRouteParams, response: Mapping[str, object]) -> list[str | None]:
        return [_route_fault(q, p, response.get(p.id)) for p in q.parts]

    def judge(self, q: RoundRouteParams, response: Mapping[str, object]) -> Verdict:
        if set(response) - {p.id for p in q.parts}:
            return BAD
        faults = self.faults(q, response)
        if "invalid_value" in faults:
            return BAD
        wrong = [f for f in faults if f]
        score = 1 - len(wrong) / len(faults)
        return Verdict(True, 1.0) if not wrong else Verdict(False, score, wrong[0])

    def traps(self, q: RoundRouteParams) -> list[tuple[dict[str, Any], str]]:
        good = self.example(q)
        first = q.parts[0].id
        return [({**good, first: {**good[first], "length": good[first]["length"] + 1}}, "wrong_length")]
