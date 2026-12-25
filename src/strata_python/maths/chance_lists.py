"""`strata.maths.chance_lists@1` (MEP `chance-and-lists`): tally given data or chance throws, and write out every
outcome of a small chance or ordering problem.

How many outcomes or marks there are is worked out here and never sent to the browser. The throws are fixed by the
seed and are sent, as the player has to show each one."""

from __future__ import annotations

import itertools
import random
from collections import Counter
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, model_validator

from strata_python import pen_canvas as surface
from strata_python.exercises import Verdict
from strata_python.maths._picture_family import BAD, PictureFamily, as_int, as_list, as_map
from strata_python.templates.pool import PooledParams

__all__ = [
    "ChanceListsGenerator",
    "ChanceListsParams",
    "check_chance_lists",
    "count_marks",
    "example_chance_lists",
    "throw_results",
]

MARBLE_ROWS = ("same", "different", "mixed")
_MESSAGES = {
    "wrong_tally": "Count the marks in this row again.",
    "wrong_total": "Count the marks and write the total again.",
    "wrong_row": "Look at the totals again.",
    "wrong_cell": "Is that what this throw showed?",
    "two_marks": "Each throw gets one mark.",
    "missing": "There are more.",
    "wrong_size": "Count how long each block is.",
    "wrong_shapes": "Use the right number of each shape.",
    "repeat": "You have this one already.",
    "out_of_range": "A die cannot show that.",
    "already_listed": "You have this one already, in an earlier column.",
    "incomplete": "Finish the one you started.",
}


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Row(_Frozen):
    id: str = Field(pattern=r"^[A-Za-z0-9-]{1,20}$")
    label: str = Field(min_length=1, max_length=40)
    over: int | None = Field(default=None, ge=-1, le=10_000)
    upto: int | None = Field(default=None, ge=0, le=10_000)


class Question(_Frozen):
    id: str = Field(pattern=r"^[a-z0-9-]{1,20}$")
    text: str = Field(min_length=1, max_length=200)
    ask: Literal["most", "least", "highest", "lowest"]


class Tiles(_Frozen):
    circle: int = Field(ge=1, le=4)
    square: int = Field(ge=1, le=4)


class ChanceListsParams(_Frozen):
    kind: Literal["tally", "throws", "list"]
    rows: tuple[Row, ...] = Field(default=(), max_length=8)
    data: tuple[int, ...] = Field(default=(), max_length=40)
    questions: tuple[Question, ...] = Field(default=(), max_length=6)
    source: Literal["coin", "die", "marbles"] | None = None
    bag: dict[str, int] | None = None
    draw: int | None = Field(default=None, ge=1, le=10)
    throws: int | None = Field(default=None, ge=5, le=20)
    seed: int = Field(default=0, ge=0, le=2**31)
    listing: Literal["sequence", "order", "pairs", "columns"] | None = Field(default=None, alias="list")
    total: int | None = Field(default=None, ge=1, le=6)
    parts: tuple[int, ...] = Field(default=(), max_length=6)
    tiles: Tiles | None = None
    faces: int = Field(default=6, ge=2, le=6)
    given: tuple[tuple[int, ...] | str, ...] = Field(default=(), max_length=12)
    lines: int | None = Field(default=None, ge=1, le=40)  # a page that prints a fixed number of blank lines

    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)

    @model_validator(mode="after")
    def _check(self) -> ChanceListsParams:
        if len({r.id for r in self.rows}) != len(self.rows):
            raise ValueError("rows need their own ids")
        if self.kind == "tally":
            if not len(self.rows) >= 2 or not len(self.data) >= 5:
                raise ValueError("a tally has 2 to 8 rows and 5 to 40 values")
            if len({q.id for q in self.questions}) != len(self.questions):
                raise ValueError("questions need their own ids")
            for value in self.data:
                if len(_rows_of(self, value)) != 1:
                    raise ValueError(f"{value} must fall in exactly one row")
        elif self.kind == "throws":
            if self.source is None or self.throws is None:
                raise ValueError("throws need a source and a number of throws")
            if self.source == "marbles":
                bag = self.bag or {}
                if not bag or self.draw is None or any(not 1 <= n <= 20 for n in bag.values()) or len(bag) > 6:
                    raise ValueError("marbles need a bag and how many to draw")
                if self.draw > sum(bag.values()):
                    raise ValueError("the bag does not hold that many")
            wanted = _outcomes(self)
            if tuple(r.id for r in self.rows) != wanted:
                raise ValueError(f"the rows are {', '.join(wanted)}")
        else:
            self._check_list()
        return self

    def _check_list(self) -> None:
        if self.listing is None:
            raise ValueError("say what is listed")
        total = self.total
        if self.listing == "sequence" and (
            total is None or not self.parts or any(not 1 <= p <= total for p in self.parts)
        ):
            raise ValueError("a sequence has a total and parts")
        if self.listing == "order" and self.tiles is None:
            raise ValueError("an order has tiles")
        everything = _all_ways(self)
        printed = [_key(self, g) for g in self.given]
        if any(k not in everything for k in printed) or len(set(printed)) != len(printed):
            raise ValueError("a given entry must be a different right one")
        if len(printed) >= len(everything):
            raise ValueError("the given entries leave none to find")


def _rows_of(q: ChanceListsParams, value: int) -> list[str]:
    return [r.id for r in q.rows if (r.over is None or value > r.over) and (r.upto is None or value <= r.upto)]


def _outcomes(q: ChanceListsParams) -> tuple[str, ...]:
    if q.source == "coin":
        return ("H", "T")
    if q.source == "die":
        return tuple(str(n) for n in range(1, q.faces + 1))
    return MARBLE_ROWS


def throw_results(q: ChanceListsParams) -> list[tuple[str, list[str]]]:
    """Each throw as its row and, for marbles, the colours drawn; the same seed gives the same throws."""
    rng = random.Random(q.seed)  # noqa: S311
    out: list[tuple[str, list[str]]] = []
    for _ in range(q.throws or 0):
        if q.source == "marbles":
            bag = [colour for colour, n in sorted((q.bag or {}).items()) for _ in range(n)]
            drawn = rng.sample(bag, q.draw or 1)
            kinds = len(set(drawn))
            out.append(("same" if kinds == 1 else "different" if kinds == len(drawn) else "mixed", drawn))
        else:
            out.append((rng.choice(_outcomes(q)), []))
    return out


def _all_ways(q: ChanceListsParams) -> Sequence[Hashable]:
    """Every outcome, in a fixed order; bounded by the params (at most 70)."""
    if q.listing == "sequence":
        total, parts = q.total or 0, sorted(set(q.parts))

        def split(left: int) -> list[tuple[int, ...]]:
            if not left:
                return [()]
            return [(p, *rest) for p in parts if p <= left for rest in split(left - p)]

        return list(split(total))
    if q.listing == "order":
        tiles = cast("Tiles", q.tiles)
        row = "C" * tiles.circle + "S" * tiles.square
        return sorted({"".join(p) for p in itertools.permutations(row)})
    faces = range(1, q.faces + 1)
    if q.listing == "pairs":
        return [(a, b) for a in faces for b in faces]
    return [(a, b) for a in faces for b in faces if b >= a]


def _key(q: ChanceListsParams, entry: object) -> Hashable:
    if q.listing == "order":
        return entry if isinstance(entry, str) else None
    return tuple(cast("tuple[int, ...]", entry)) if isinstance(entry, tuple) else None


# A blank cell to replay one tally cell's pen log on.
_TALLY_SHEET = surface.CanvasParams.model_validate(
    {
        "scene": {
            "objects": [{"id": "cell", "kind": "cell", "shape": [[0, 0]]}],
            "regions": [{"id": "r", "polygon": [[0, 0], [1000, 0], [1000, 700]]}],
        },
        "tools": ["pen", "eraser", "stamp"],
        "inks": list(surface.INKS),
        "stamp": {"kind": "tally"},
        "tasks": [{"id": "t", "type": "place", "region": "r"}],
    }
)


def count_marks(events: object) -> int | None:
    """The tally marks in one cell's pen-canvas log: a stroke each (a tap too short to be a line is noise) and a
    `tally` stamp for each press of "+1". None for a log that cannot be read."""
    try:
        state = surface.replay(_TALLY_SHEET, {"kind": "canvas", "version": 1, "events": events})
    except surface.InkError:
        return None
    return sum(s.length >= 8 for s in state.strokes) + len(state.stamps)


@dataclass
class Faults:
    """What is wrong, in the order found, and where: row ids, question ids or entry numbers."""

    reasons: list[str] = field(default_factory=list[str])
    where: list[str] = field(default_factory=list[str])
    right: int = 0
    asked: int = 0

    def add(self, reason: str, where: str = "") -> None:
        self.reasons.append(reason)
        if where:
            self.where.append(where)


def _cell(raw: object) -> tuple[int, int | None] | None:
    """Marks and written total of one tally cell, or None when unreadable."""
    if raw is None:
        return 0, None
    got = as_map(raw, 3)
    if got is None or set(got) - {"marks", "events", "total"}:
        return None
    marks = count_marks(got["events"]) if "events" in got else as_int(got.get("marks", 0), 0, 1000)
    total = got.get("total")
    if marks is None or (total is not None and as_int(total, 0, 1000) is None):
        return None
    return marks, cast("int | None", total)


def _tally_rows(response: Mapping[str, object], counts: Mapping[str, int], out: Faults) -> bool:
    cells = as_map(response.get("tally", {}), 8)
    if cells is None or set(cells) - set(counts):
        return False
    for row, want in counts.items():
        cell = _cell(cells.get(row))
        if cell is None:
            return False
        marks, total = cell
        out.asked += 1
        if marks != want:
            out.add("wrong_tally", row)
        elif total != want and not (want == 0 and total is None):
            out.add("wrong_total", row)
        else:
            out.right += 1
    return True


def _tally(q: ChanceListsParams, response: Mapping[str, object]) -> Faults | None:
    counts = {r.id: 0 for r in q.rows}
    for value in q.data:
        counts[_rows_of(q, value)[0]] += 1
    out = Faults()
    if not _tally_rows(response, counts, out):
        return None
    answers = as_map(response.get("questions", {}), 6)
    if answers is None or set(answers) - {x.id for x in q.questions}:
        return None
    for question in q.questions:
        if question.ask in ("most", "least"):
            best = (max if question.ask == "most" else min)(counts.values())
            right = {r for r, n in counts.items() if n == best}
        else:
            # By the values, not the order the rows are printed in.
            end = max(q.data) if question.ask == "highest" else min(q.data)
            right = {_rows_of(q, end)[0]}
        out.asked += 1
        if answers.get(question.id) in [*right]:
            out.right += 1
        else:
            out.add("wrong_row", question.id)
    return out


def _throws(q: ChanceListsParams, response: Mapping[str, object]) -> Faults | None:
    thrown = [row for row, _ in throw_results(q)]
    seen = as_list(response.get("throws", thrown), 20)
    if seen is None or (q.source != "marbles" and seen != thrown):
        return None
    counts = {r.id: thrown.count(r.id) for r in q.rows}
    out = Faults()
    if q.source == "marbles":
        return out if _tally_rows(response, counts, out) else None
    cells = as_list(response.get("cells", []), 200)
    totals = as_map(response.get("totals", {}), 8)
    if cells is None or totals is None or set(totals) - set(counts):
        return None
    marks: dict[int, list[str]] = {}
    for raw in cells:
        cell = as_list(raw, 2)
        if cell is None or len(cell) != 2 or cell[0] not in [*counts]:
            return None
        column = as_int(cell[1], 0, len(thrown) - 1)
        if column is None:
            return None
        marks.setdefault(column, []).append(cast("str", cell[0]))
    for column, want in enumerate(thrown):
        out.asked += 1
        got = marks.get(column, [])
        if len(got) > 1:
            out.add("two_marks", str(column))
        elif not got:
            out.add("missing", str(column))
        elif got[0] != want:
            out.add("wrong_cell", str(column))
        else:
            out.right += 1
    for row, want in counts.items():
        total = totals.get(row)
        out.asked += 1
        if total is not None and as_int(total, 0, 1000) is None:
            return None
        if total == want or (want == 0 and total is None):
            out.right += 1
        else:
            out.add("wrong_total", row)
    return out


def _entry(q: ChanceListsParams, raw: object) -> tuple[str | None, Hashable] | None:
    """One written entry as (fault, key); fault "skip" for a blank one. None when unreadable."""
    drawn: object = None
    if q.listing == "sequence" and isinstance(raw, Mapping):
        got = as_map(cast("object", raw), 2)
        if got is None or set(got) - {"blocks", "sizes"}:
            return None
        drawn, raw = got.get("blocks"), got.get("sizes", [])
    if q.listing == "order":
        if not isinstance(raw, str) or len(raw) > 12 or set(raw) - set("CS_"):
            return None
        if not raw.strip("_"):
            return "skip", None
        tiles = cast("Tiles", q.tiles)
        if len(raw) < tiles.circle + tiles.square or "_" in raw:
            return "incomplete", None
        right = raw.count("C") == tiles.circle and raw.count("S") == tiles.square
        return (None, raw) if right else ("wrong_shapes", None)
    items = as_list(raw, 12)
    if items is None or not all(v is None or as_int(v, 0, 1000) is not None for v in items):
        return None
    if all(v is None for v in items) and drawn is None:
        return "skip", None
    if any(v is None for v in items) or not items:
        return "incomplete", None
    values = tuple(cast("list[int]", items))
    if q.listing == "sequence":
        if drawn is not None and drawn != list(values):
            return "wrong_size", None
        right = all(v in q.parts for v in values) and sum(values) == q.total
        return (None, values) if right else ("wrong_size", None)
    if len(values) != 2:
        return "incomplete", None
    if not all(1 <= v <= q.faces for v in values):
        return "out_of_range", None
    if q.listing == "columns" and values[1] < values[0]:
        return "already_listed", None
    return None, values


def _lists(q: ChanceListsParams, response: Mapping[str, object]) -> Faults | None:
    possible = _all_ways(q)
    # Room for every way there is, and some wrong ones beside them.
    entries = as_list(response.get("ways", []), len(possible) + 30)
    if entries is None:
        return None
    printed = {_key(q, g) for g in q.given}
    wanted = [w for w in possible if w not in printed]
    seen = set(printed)
    out = Faults(asked=len(wanted))
    for number, raw in enumerate(entries):
        read = _entry(q, raw)
        if read is None:
            return None
        fault, key = read
        if fault == "skip":
            continue
        if fault is None and key in seen:
            fault = "repeat"
        if fault is None:
            seen.add(key)
            out.right += 1
        else:
            out.add(fault, str(number))
    if out.right < len(wanted):
        out.add("missing")
    return out


def _faults(q: ChanceListsParams, response: Mapping[str, object]) -> Faults | None:
    return {"tally": _tally, "throws": _throws, "list": _lists}[q.kind](q, response)


def check_chance_lists(q: ChanceListsParams, response: Mapping[str, object]) -> Verdict:
    """Judge an untrusted response; never raises."""
    found = _faults(q, response)
    if found is None:
        return BAD
    if not found.reasons:
        return Verdict(True, 1.0)
    return Verdict(False, min(0.99, found.right / found.asked) if found.asked else 0.0, found.reasons[0])


def chance_lists_feedback(q: ChanceListsParams, response: Mapping[str, object]) -> tuple[str, list[str]] | None:
    """The sentence for the first fault and the rows, questions, columns or entry numbers to highlight."""
    found = _faults(q, response)
    if found is None:
        return "Look again.", []  # an unreadable response is never praised
    if not found.reasons:
        return None
    return _MESSAGES.get(found.reasons[0], "Look again."), found.where


def example_chance_lists(q: ChanceListsParams) -> dict[str, Any]:
    if q.kind == "list":
        printed = {_key(q, g) for g in q.given}
        return {"ways": [w if isinstance(w, str) else list(cast("tuple[int, ...]", w))
                         for w in _all_ways(q) if w not in printed]}  # fmt: skip
    if q.kind == "throws":
        results = [row for row, _ in throw_results(q)]
        counts = Counter(results)
        if q.source == "marbles":
            return {"tally": {r.id: {"marks": counts[r.id], "total": counts[r.id]} for r in q.rows}}
        return {
            "throws": results,
            "cells": [[row, n] for n, row in enumerate(results)],
            "totals": {r.id: counts[r.id] for r in q.rows},
        }
    counts = Counter(_rows_of(q, v)[0] for v in q.data)
    answers: dict[str, str] = {}
    for question in q.questions:
        if question.ask in ("most", "least"):
            best = (max if question.ask == "most" else min)(counts[r.id] for r in q.rows)
            answers[question.id] = next(r.id for r in q.rows if counts[r.id] == best)
        else:
            answers[question.id] = _rows_of(q, max(q.data) if question.ask == "highest" else min(q.data))[0]
    return {"tally": {r.id: {"marks": counts[r.id], "total": counts[r.id]} for r in q.rows}, "questions": answers}


_LIST_PROMPTS = {
    "sequence": "Find all the other ways to make the steps.",
    "order": "Stamp all the other orders.",
    "pairs": "Write all the ways the two dice can land.",
    "columns": "Write all the different pairs.",
}


def _made(rng: random.Random, kind: str) -> ChanceListsParams:
    if kind == "tally":
        rows = tuple(Row(id=f"r{n}", label=f"{10 * n + 1} to {10 * n + 10}", over=10 * n, upto=10 * n + 10)
                     for n in range(3))  # fmt: skip
        # "Which has most?" needs one answer: a tie for first is drawn again.
        while True:
            data = tuple(rng.randint(1, 30) for _ in range(rng.randint(8, 12)))
            counts = sorted(
                sum(r.over < v <= r.upto for v in data) for r in rows if r.over is not None and r.upto is not None
            )
            if counts[-1] > counts[-2]:
                break
        return ChanceListsParams(
            kind="tally", rows=rows, data=data, questions=(Question(id="a", text="Which has most?", ask="most"),)
        )
    if kind == "throws":
        source = rng.choice(("coin", "die"))
        ids = ("H", "T") if source == "coin" else tuple("123456")
        names = {"H": "Heads", "T": "Tails"}
        rows = tuple(Row(id=i, label=names.get(i, i)) for i in ids)
        return ChanceListsParams(kind="throws", source=source, rows=rows, throws=10, seed=rng.randrange(2**31))
    return ChanceListsParams.model_validate(
        rng.choice(
            (
                {"kind": "list", "list": "sequence", "total": 3, "parts": [1, 2, 3], "given": [[1, 1, 1]]},
                {"kind": "list", "list": "order", "tiles": {"circle": 2, "square": 2}, "given": ["CCSS"]},
                {"kind": "list", "list": "columns", "faces": 3},
            )
        )
    )


class ChanceListsGeneratorParams(PooledParams, _Frozen):
    kind: Literal["tally", "throws", "list"] | None = None
    spec: ChanceListsParams | None = None


class ChanceListsGenerator(PictureFamily[ChanceListsParams]):
    """Native generator for `strata.maths.chance_lists@1`."""

    ref = "strata.maths.chance_lists"
    question_model = ChanceListsParams
    params_model = ChanceListsGeneratorParams

    def question(self, params: BaseModel, rng: random.Random) -> ChanceListsParams:
        p = cast("ChanceListsGeneratorParams", params)
        return p.spec or _made(rng, p.kind or rng.choice(("tally", "throws", "list")))

    def stimulus(self, q: ChanceListsParams, rng: random.Random) -> dict[str, Any]:
        del rng
        out: dict[str, Any] = {"kind": "chance_lists", "way": q.kind}
        rows = [{"id": r.id, "label": r.label} for r in q.rows]
        if q.kind == "tally":
            return out | {
                "rows": rows,
                "data": list(q.data),
                "questions": [{"id": x.id, "text": x.text} for x in q.questions],
                "prompt": "Make a tally mark for each one, then write the totals.",
            }
        if q.kind == "throws":
            results = [{"row": row, **({"drawn": drawn} if drawn else {})} for row, drawn in throw_results(q)]
            out |= {"source": q.source, "rows": rows, "results": results}
            if q.source == "marbles":
                out |= {"bag": dict(q.bag or {}), "draw": q.draw}
            return out | {"prompt": "Throw, and record each throw."}
        out |= {
            "list": q.listing,
            "given": [g if isinstance(g, str) else list(g) for g in q.given],
            "prompt": _LIST_PROMPTS[cast("str", q.listing)],
        }
        if q.listing == "sequence":
            out |= {"total": q.total, "parts": list(q.parts)}
        elif q.listing == "order":
            out["tiles"] = cast("Tiles", q.tiles).model_dump()
        else:
            out["faces"] = q.faces
        if q.lines:
            out["lines"] = q.lines
        return out

    def example(self, q: ChanceListsParams) -> dict[str, Any]:
        return example_chance_lists(q)

    def judge(self, q: ChanceListsParams, response: Mapping[str, object]) -> Verdict:
        return check_chance_lists(q, response)

    def traps(self, q: ChanceListsParams) -> list[tuple[dict[str, Any], str]]:
        good = self.example(q)
        if q.kind == "list":
            return [({"ways": good["ways"][:-1]}, "missing")]
        if q.kind == "throws" and q.source != "marbles":
            return [({**good, "cells": good["cells"][:-1]}, "missing")]
        row = q.rows[0].id
        cell = good["tally"][row]
        return [({**good, "tally": {**good["tally"], row: {**cell, "marks": cell["marks"] + 1}}}, "wrong_tally")]
