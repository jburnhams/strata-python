"""`strata.maths.growing_pattern@1` (MEP growing-patterns spec): patterns that grow a run at a time or by growing
differences, change shape, colour and size, are the pupil's own to make, or follow a rule the pupil states.

The spec calls these modes of `pattern_continue`; they are a generator of their own so that the repeating-unit one stays
as it is. Runs, differences and attribute progressions are never sent to the browser."""

from __future__ import annotations

import itertools
import random
from collections.abc import Mapping, Sequence
from itertools import pairwise
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, model_validator

from strata_python.exercises import Verdict
from strata_python.maths._picture_family import BAD, PictureFamily, as_int, as_list
from strata_python.maths.pattern_continue import normalise_token
from strata_python.templates.pool import PooledParams

__all__ = ["GrowingPatternGenerator", "GrowingPatternParams", "check_growing", "example_growing", "first_failing_pair"]

Mode = Literal["runs", "differences", "attributes", "one_change", "rule", "free", "explicit", "shade"]
_ATTRIBUTES = ("shape", "colour", "size")
_STEPS = tuple(range(-5, 6))


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Run(_Frozen):
    item: str = Field(min_length=1, max_length=20)
    start: int = Field(ge=0, le=20)
    step: int = Field(ge=0, le=5)


class RunRow(_Frozen):
    runs: tuple[Run, ...] = Field(min_length=1, max_length=4)
    shown: int = Field(ge=1, le=48)  # counted in things, so a line may stop in the middle of a run
    ask: int = Field(ge=1, le=36)


class Difference(_Frozen):
    first: int = Field(ge=-100, le=100)
    step: int | None = Field(default=None, ge=-100, le=100)
    times: int | None = Field(default=None, ge=2, le=10)

    @model_validator(mode="after")
    def _one_of(self) -> Difference:
        if (self.step is None) == (self.times is None):
            raise ValueError("a difference grows by exactly one of step or times")
        return self


class Piece(_Frozen):
    id: str = Field(pattern=r"^[a-z0-9-]{1,24}$")
    shape: str | None = Field(default=None, max_length=20)
    sides: int | None = Field(default=None, ge=0, le=12)
    colour: str | None = Field(default=None, max_length=20)
    size: str | None = Field(default=None, max_length=10)


class Sides(_Frozen):
    start: int = Field(ge=3, le=12)
    step: int = Field(ge=0, le=3)


class Attributes(_Frozen):
    sides: Sides | None = None
    colour: tuple[str, ...] = Field(default=(), max_length=6)
    size: tuple[str, ...] = Field(default=(), max_length=4)


class GrowingPatternParams(_Frozen):
    """One stated question."""

    mode: Mode
    rows: tuple[RunRow, ...] = Field(default=(), max_length=4)  # runs
    start: int | None = Field(default=None, ge=0, le=100)  # differences
    diff: Difference | None = None
    shown: int = Field(default=3, ge=0, le=36)
    ask: int = Field(default=3, ge=1, le=16)
    ask_diffs: bool = False
    attributes: Attributes | None = None
    bank: tuple[Piece, ...] = Field(default=(), max_length=24)
    first: str | None = None  # one_change: a piece already laid
    length: int = Field(default=8, ge=4, le=16)  # one_change and rule
    sequences: int = Field(default=1, ge=1, le=3)
    terms: tuple[int, ...] = Field(default=(), max_length=16)  # rule: the numbers printed
    rule_entry: Literal["none", "steps"] = "steps"
    tokens: tuple[str, ...] = Field(default=(), max_length=16)  # free: the things to choose from
    count_of: str | None = None  # free: then count how many of this one was written
    given: tuple[str, ...] = Field(default=(), max_length=24)  # explicit: what is printed
    explicit: tuple[str, ...] = Field(default=(), max_length=16)  # explicit: the authored continuation
    cells: int = Field(default=0, ge=0, le=36)  # shade: shapes already drawn
    shaded: tuple[int, ...] = ()  # shade: the ones printed shaded
    answer: tuple[int, ...] = ()  # shade: the ones to shade

    @model_validator(mode="after")
    def _check(self) -> GrowingPatternParams:
        if self.mode == "runs" and any(len(_run_line(r)) <= r.shown for r in self.rows):
            raise ValueError("a row's runs must make more than is shown")
        if self.mode == "runs" and not self.rows:
            raise ValueError("runs needs rows")
        if self.mode == "differences":
            if self.start is None or self.diff is None or self.shown < 2:
                raise ValueError("differences needs a start, a diff and two shown terms")
            if any(abs(t) > 100_000 for t in _terms(self)):
                raise ValueError("the terms grow too large")
        if self.mode in ("attributes", "one_change") and (
            len({p.id for p in self.bank}) != len(self.bank) or len(self.bank) < 2
        ):
            raise ValueError("the bank needs pieces with their own ids")
        if self.mode == "attributes":
            if self.attributes is None or not (self.attributes.sides or self.attributes.colour or self.attributes.size):
                raise ValueError("attributes needs something that changes")
            if any(not any(self.matches(p, i) for p in self.bank) for i in range(self.shown + self.ask)):
                raise ValueError("the bank lacks a piece of the pattern")
        if self.mode == "one_change":
            if self.first is not None and self.first not in {p.id for p in self.bank}:
                raise ValueError("the first piece is in the bank")
            if len(_chain_of(self)) < self.length:
                raise ValueError("the bank cannot make a row this long")
        if self.mode == "rule":
            if len(self.terms) < 2 or len(self.terms) >= self.length or any(t < 0 for t in self.terms):
                raise ValueError("rule needs two or more printed terms, fewer than the length, none negative")
            if _extend(self, _cycles_for(self.terms)) is None:
                raise ValueError("no simple rule starts with these terms")
        if self.mode == "free" and (len(set(self.tokens)) != len(self.tokens) or len(self.tokens) < 2):
            raise ValueError("free needs different tokens")
        if self.mode == "free" and self.count_of is not None and self.count_of not in self.tokens:
            raise ValueError("count_of is one of the tokens")
        if self.mode == "explicit" and not (self.given and self.explicit):
            raise ValueError("explicit needs what is printed and the continuation")
        if self.mode == "shade":
            every = {*self.shaded, *self.answer}
            if not self.answer or set(self.shaded) & set(self.answer) or not every <= set(range(self.cells)):
                raise ValueError("shade needs shapes still to shade among those drawn")
        return self

    def matches(self, piece: Piece, at: int) -> bool:
        a = cast("Attributes", self.attributes)
        return (
            (a.sides is None or piece.sides == a.sides.start + a.sides.step * at)
            and (not a.colour or piece.colour == a.colour[at % len(a.colour)])
            and (not a.size or piece.size == a.size[at % len(a.size)])
        )


def _run_line(row: RunRow) -> list[str]:
    """The row's things in order, far enough for what is shown and asked."""
    line: list[str] = []
    repeat = 0
    while len(line) < row.shown + row.ask and repeat < 100:
        for run in row.runs:
            line += [run.item] * (run.start + repeat * run.step)
        repeat += 1
    return line[: row.shown + row.ask]


def _terms(q: GrowingPatternParams) -> list[int]:
    diff = cast("Difference", q.diff)
    terms, gap = [cast("int", q.start)], diff.first
    for _ in range(q.shown + q.ask - 1):
        terms.append(terms[-1] + gap)
        gap = gap + diff.step if diff.step is not None else gap * cast("int", diff.times)
    return terms


def _changes(a: Piece, b: Piece) -> int:
    return sum(getattr(a, k) != getattr(b, k) for k in _ATTRIBUTES)


def _chain_of(q: GrowingPatternParams) -> list[str]:
    """One row that changes one thing at a time; pieces may come back, but not next to themselves."""
    by_id = {p.id: p for p in q.bank}
    for start in [q.first] if q.first else [p.id for p in q.bank]:
        chain = [start]
        while len(chain) < q.length:
            after = [p.id for p in q.bank if _changes(by_id[chain[-1]], p) == 1]
            if not after:
                break
            chain.append(min(after, key=chain.count))
        if len(chain) == q.length:
            return chain
    return []


def first_failing_pair(q: GrowingPatternParams, row: Sequence[str]) -> int | None:
    """The place of the first piece in a `one_change` pair that does not change exactly one thing."""
    by_id = {p.id: p for p in q.bank}
    for i, (a, b) in enumerate(pairwise(row)):
        if a in by_id and b in by_id and _changes(by_id[a], by_id[b]) != 1:
            return i
    return None


def _follow(first: int, cycle: Sequence[tuple[str, int]], length: int) -> list[int] | None:
    out = [first]
    for i in range(length - 1):
        op, n = cycle[i % len(cycle)]
        out.append(out[-1] + n if op == "+" else out[-1] - n if op == "-" else out[-1] * n)
        if not 0 <= out[-1] <= 100_000:
            return None
    return out


def _cycles_for(terms: Sequence[int]) -> list[tuple[str, int]] | None:
    """The shortest cycle of up to four steps of at most five, or one doubling and so on, that gives these terms."""
    for size in range(1, 5):
        for steps in itertools.product(_STEPS, repeat=size):
            cycle = [("+", s) for s in steps]
            if _follow(terms[0], cycle, len(terms)) == list(terms):
                return cycle
    for n in (2, 3, 10):
        if _follow(terms[0], [("x", n)], len(terms)) == list(terms):
            return [("x", n)]
    return None


def _extend(q: GrowingPatternParams, cycle: Sequence[tuple[str, int]] | None) -> list[int] | None:
    return None if cycle is None else _follow(q.terms[0], cycle, q.length)


def _parse_cycle(raw: object) -> list[tuple[str, int]] | None:
    steps = as_list(raw, 6)
    if not steps:
        return None
    out: list[tuple[str, int]] = []
    for step in steps:
        pair = as_list(step, 2)
        if pair is None or len(pair) != 2:
            return None
        op, n = pair
        sign = {"+": "+", "-": "-", "\u2212": "-", "x": "x", "\u00d7": "x", "*": "x"}.get(str(op))
        number = as_int(n, 0, 1000)
        if sign is None or number is None:
            return None
        out.append((sign, number))
    return out


def _rows(response: Mapping[str, object], limit: int = 4) -> list[list[str]] | None:
    rows = as_list(response.get("rows"), limit)
    if rows is None:
        return None
    out: list[list[str]] = []
    for row in rows:
        cells = as_list(row, 64)
        if cells is None or not all(c is None or (isinstance(c, (str, int)) and len(str(c)) <= 24) for c in cells):
            return None
        out.append(["" if c is None else str(c) for c in cells])
    return out


def _slots(got: Sequence[str], want: Sequence[str]) -> Verdict:
    if not any(got):
        return Verdict(False, 0.0, "empty")
    right = sum(normalise_token(g) == normalise_token(w) for g, w in zip(got, want, strict=False))
    if right == len(want) == len(got):
        return Verdict(True, 1.0)
    short = len(got) < len(want) or not all(got)
    return Verdict(False, right / len(want), "incomplete" if short else "wrong_item")


def _number(text: str) -> int | None:
    plain = text.strip().replace("\u2212", "-")
    body = plain.removeprefix("-")
    return int(plain) if body.isascii() and body.isdigit() and len(body) <= 7 else None


def check_growing(q: GrowingPatternParams, response: Mapping[str, object]) -> Verdict:
    """Judge an untrusted response; never raises."""
    if q.mode == "shade":
        cells = as_list(response.get("shaded"), 36)
        if cells is None or not all(type(c) is int and 0 <= c < q.cells for c in cells):
            return BAD
        mine = set(cast("list[int]", cells)) - set(q.shaded)
        right = mine == set(q.answer)
        return Verdict(right, float(right), None if right else "empty" if not mine else "wrong_shading")
    rows = _rows(response)
    if rows is None:
        return BAD
    if q.mode == "runs":
        if len(rows) != len(q.rows):
            return Verdict(False, 0.0, "wrong_length")
        parts = [_slots(g, _run_line(r)[r.shown :]) for g, r in zip(rows, q.rows, strict=True)]
        wrong = [p for p in parts if not p.correct]
        return Verdict(not wrong, sum(p.score for p in parts) / len(parts), wrong[0].reason if wrong else None)
    if q.mode != "rule" and len(rows) != 1:
        return Verdict(False, 0.0, "wrong_length")
    if q.mode == "differences":
        return _differences(q, rows[0], response)
    if q.mode == "attributes":
        by_id = {p.id: p for p in q.bank}
        got = rows[0]
        if not any(got):
            return Verdict(False, 0.0, "empty")
        right = sum(i < len(got) and got[i] in by_id and q.matches(by_id[got[i]], q.shown + i) for i in range(q.ask))
        done = right == q.ask == len(got)
        return Verdict(done, right / q.ask, None if done else "wrong_item")
    if q.mode == "one_change":
        row = rows[0]
        ids = {p.id for p in q.bank}
        if not any(row):
            return Verdict(False, 0.0, "empty")
        if any(c and c not in ids for c in row):
            return BAD
        if len(row) != q.length or not all(row) or (q.first is not None and row[0] != q.first):
            return Verdict(False, 0.0, "incomplete")
        at = first_failing_pair(q, row)
        if at is None:
            return Verdict(True, 1.0)
        by_id = {p.id: p for p in q.bank}
        reason = "no_change" if _changes(by_id[row[at]], by_id[row[at + 1]]) == 0 else "two_changes"
        return Verdict(False, at / (q.length - 1), reason)
    if q.mode == "rule":
        return _rule(q, rows, response)
    if q.mode == "free":
        return _free(q, rows[0], response)
    return _slots(rows[0], q.explicit)


def _differences(q: GrowingPatternParams, got: Sequence[str], response: Mapping[str, object]) -> Verdict:
    terms = _terms(q)
    parts = [_slots(got, [str(t) for t in terms[q.shown :]])]
    if q.ask_diffs:
        written = _rows({"rows": response.get("diffs")}, 1)
        if written is None or len(written) != 1:
            return Verdict(False, parts[0].score / 2, "incomplete")
        parts.append(_slots(written[0], [str(b - a) for a, b in pairwise(terms)]))
    score = sum(p.score for p in parts) / len(parts)
    if all(p.correct for p in parts):
        return Verdict(True, 1.0)
    return Verdict(False, score, "wrong_item" if not parts[0].correct else "wrong_difference")


def _rule(q: GrowingPatternParams, rows: Sequence[Sequence[str]], response: Mapping[str, object]) -> Verdict:
    wanted = q.length - len(q.terms)
    if len(rows) != q.sequences or any(len(r) != wanted for r in rows):
        return Verdict(False, 0.0, "wrong_length")
    numbers = [[_number(c) for c in row] for row in rows]
    if any(n is None for row in numbers for n in row):
        return Verdict(False, 0.0, "incomplete")
    whole = [[*q.terms, *cast("list[int]", row)] for row in numbers]
    if any(n < 0 for line in whole for n in line):
        return Verdict(False, 0.0, "negative")
    if len({tuple(line) for line in whole}) != len(whole):
        return Verdict(False, 0.0, "repeated_sequence")
    if q.rule_entry == "none":
        fits = sum(_cycles_for(line) is not None for line in whole)
        # A rule this cannot find may still be a rule, so a person looks.
        return Verdict(True, 1.0) if fits == len(whole) else Verdict(False, fits / len(whole), "review")
    rules = as_list(response.get("rules"), 3)
    if rules is None or len(rules) != len(whole):
        return Verdict(False, 0.0, "missing_rule")
    fits = 0
    for line, raw in zip(whole, rules, strict=True):
        cycle = _parse_cycle(raw)
        fits += cycle is not None and _follow(line[0], cycle, len(line)) == line
    done = fits == len(whole)
    return Verdict(done, fits / len(whole), None if done else "rule_does_not_fit")


def _is_free_pattern(seq: Sequence[str]) -> bool:
    size = len(seq)
    repeats = any(all(seq[i] == seq[i % n] for i in range(size)) for n in range(1, min(6, size // 2) + 1))
    return repeats or (size >= 4 and list(seq) == list(reversed(seq)))


def _free(q: GrowingPatternParams, row: Sequence[str], response: Mapping[str, object]) -> Verdict:
    if not any(row):
        return Verdict(False, 0.0, "empty")
    if any(c and c not in q.tokens for c in row):
        return BAD
    if len(row) != q.ask or not all(row):
        return Verdict(False, 0.0, "incomplete")
    if q.count_of is not None:
        count = as_int(response.get("count"), 0, 64)
        right = count == list(row).count(q.count_of)
        if not right:
            return Verdict(False, 0.5, "wrong_count")
    # There is no wrong pattern of one's own: what is not found goes to a person.
    return Verdict(True, 1.0) if _is_free_pattern(row) else Verdict(False, 0.0, "review")


def example_growing(q: GrowingPatternParams) -> dict[str, Any]:
    """A correct response."""
    if q.mode == "shade":
        return {"shaded": list(q.answer)}
    if q.mode == "runs":
        return {"rows": [_run_line(r)[r.shown :] for r in q.rows]}
    if q.mode == "differences":
        terms = _terms(q)
        out: dict[str, Any] = {"rows": [[str(t) for t in terms[q.shown :]]]}
        if q.ask_diffs:
            out["diffs"] = [[str(b - a) for a, b in pairwise(terms)]]
        return out
    if q.mode == "attributes":
        return {"rows": [[next(p.id for p in q.bank if q.matches(p, q.shown + i)) for i in range(q.ask)]]}
    if q.mode == "one_change":
        return {"rows": [_chain_of(q)]}
    if q.mode == "rule":
        first = cast("list[tuple[str, int]]", _cycles_for(q.terms))
        cycles = [first]
        # Other rows: the printed steps and then something else, so each row differs and has its own rule.
        gaps = [("+", b - a) if b >= a else ("-", a - b) for a, b in pairwise(q.terms)] or [first[0]]
        for extra in range(1, 6):
            if len(cycles) == q.sequences:
                break
            cycle = [*gaps, *[("+", extra)] * (q.length - len(q.terms))]
            if _follow(q.terms[0], cycle, q.length) not in [_follow(q.terms[0], c, q.length) for c in cycles]:
                cycles.append(cycle[:6])
        lines = [cast("list[int]", _follow(q.terms[0], c, q.length)) for c in cycles]
        return {
            "rows": [[str(n) for n in line[len(q.terms) :]] for line in lines],
            "rules": [[list(step) for step in c] for c in cycles],
        }
    if q.mode == "free":
        row = [q.tokens[i % 2] for i in range(q.ask)]
        return {"rows": [row], **({} if q.count_of is None else {"count": row.count(q.count_of)})}
    return {"rows": [list(q.explicit)]}


def _stick_row(rng: random.Random) -> RunRow:
    step = rng.randint(1, 2)
    zeros = rng.randint(1, 2)
    runs = (Run(item="|", start=1, step=step), Run(item="0", start=zeros, step=0))
    shown = 2 * (1 + zeros) + step  # the first two goes round
    return RunRow(runs=runs, shown=shown, ask=rng.randint(4, 9))


def _made(rng: random.Random, mode: Mode | None) -> GrowingPatternParams:
    mode = mode or rng.choice(("runs", "differences", "attributes", "one_change", "rule"))
    if mode == "runs":
        return GrowingPatternParams(mode=mode, rows=(_stick_row(rng),))
    if mode == "differences":
        if rng.random() < 0.5:
            diff = Difference(first=1, times=2)
        else:
            diff = Difference(first=rng.randint(1, 3), step=rng.randint(1, 2))
        return GrowingPatternParams(
            mode=mode, start=rng.randint(0, 3), diff=diff, shown=4, ask=rng.randint(2, 3), ask_diffs=True
        )
    if mode in ("attributes", "one_change"):
        colours = rng.sample(("red", "blue", "green", "yellow"), 2)
        shapes = ((3, "triangle"), (4, "square"), (5, "pentagon"), (6, "hexagon"), (7, "heptagon"), (8, "octagon"))
        bank = tuple(
            Piece(id=f"{name}-{colour}-{size}", shape=name, sides=sides, colour=colour, size=size)
            for sides, name in shapes
            for colour in colours
            for size in (("small",) if mode == "attributes" else ("small", "big"))
        )[:24]
        if mode == "one_change":
            return GrowingPatternParams(mode=mode, bank=bank, length=rng.randint(6, 10))
        attributes = Attributes(sides=Sides(start=3, step=1), colour=tuple(colours))
        return GrowingPatternParams(mode=mode, bank=bank, attributes=attributes, shown=3, ask=2)
    if mode == "rule":
        first, step = rng.randint(0, 5), rng.randint(1, 3)
        terms = (first, first + step, first + 2 * step)
        return GrowingPatternParams(mode=mode, terms=terms, length=6)
    if mode == "free":
        return GrowingPatternParams(mode=mode, tokens=("5", "0"), count_of="5", ask=8)
    if mode == "explicit":
        return GrowingPatternParams(mode=mode, given=("11-1=10",), explicit=("11-10=1",))
    cells = rng.randint(6, 10)
    return GrowingPatternParams(mode=mode, cells=cells, shaded=(0, 2), answer=tuple(range(4, cells, 2)))


def _prompt(q: GrowingPatternParams) -> str:
    if q.mode == "one_change":
        return f"Make a row of {q.length} shapes. Change just one thing each time."
    if q.mode == "rule":
        ways = "" if q.sequences == 1 else f" in {q.sequences} different ways"
        rule = " and give your rule" if q.rule_entry == "steps" else ""
        return f"Carry on the numbers{ways}{rule}."
    if q.mode == "free":
        return "Carry on with a pattern of your own."
    if q.mode == "shade":
        return "Carry on the shading."
    if q.mode == "differences" and q.ask_diffs:
        return "Carry on the numbers. Write the differences underneath."
    return "Carry on the pattern."


class GrowingGeneratorParams(PooledParams, _Frozen):
    mode: Mode | None = None
    spec: GrowingPatternParams | None = None


class GrowingPatternGenerator(PictureFamily[GrowingPatternParams]):
    """Native generator for `strata.maths.growing_pattern@1`."""

    ref = "strata.maths.growing_pattern"
    question_model = GrowingPatternParams
    params_model = GrowingGeneratorParams

    def question(self, params: BaseModel, rng: random.Random) -> GrowingPatternParams:
        p = cast("GrowingGeneratorParams", params)
        return p.spec or _made(rng, p.mode)

    def stimulus(self, q: GrowingPatternParams, rng: random.Random) -> dict[str, Any]:
        del rng
        out: dict[str, Any] = {"kind": "growing_pattern", "mode": q.mode, "prompt": _prompt(q)}
        if q.mode == "runs":
            out["rows"] = [{"shown": _run_line(r)[: r.shown], "ask": r.ask} for r in q.rows]
            out["bank"] = sorted({run.item for r in q.rows for run in r.runs})
        elif q.mode == "differences":
            out["rows"] = [{"shown": [str(t) for t in _terms(q)[: q.shown]], "ask": q.ask}]
            out["ask_diffs"] = q.ask_diffs
        elif q.mode in ("attributes", "one_change"):
            out["bank"] = [p.model_dump(mode="json", exclude_none=True) for p in q.bank]
            if q.mode == "attributes":
                shown = [next(p.id for p in q.bank if q.matches(p, i)) for i in range(q.shown)]
                out["rows"] = [{"shown": shown, "ask": q.ask}]
            else:
                out["rows"] = [{"shown": [q.first] if q.first else [], "ask": q.length - int(q.first is not None)}]
                out["length"] = q.length
        elif q.mode == "rule":
            out["rows"] = [{"shown": [str(t) for t in q.terms], "ask": q.length - len(q.terms)}] * q.sequences
            out["rule_entry"] = q.rule_entry
        elif q.mode == "free":
            out["rows"] = [{"shown": [], "ask": q.ask}]
            out["bank"] = list(q.tokens)
            if q.count_of is not None:
                out["count_of"] = q.count_of
        elif q.mode == "explicit":
            out["rows"] = [{"shown": list(q.given), "ask": len(q.explicit)}]
        else:
            out["cells"] = q.cells
            out["shaded"] = list(q.shaded)
        return out

    def example(self, q: GrowingPatternParams) -> dict[str, Any]:
        return example_growing(q)

    def judge(self, q: GrowingPatternParams, response: Mapping[str, object]) -> Verdict:
        return check_growing(q, response)

    def traps(self, q: GrowingPatternParams) -> list[tuple[dict[str, Any], str]]:
        if q.mode == "runs":
            good = example_growing(q)["rows"]
            swapped = [["0" if c == "|" else "|" for c in good[0]], *good[1:]]
            return [({"rows": swapped}, "wrong_item")]
        if q.mode == "one_change" and q.first is None:
            return [({"rows": [[q.bank[0].id] * q.length]}, "no_change")]
        if q.mode == "shade":
            others = [c for c in range(q.cells) if c not in q.answer and c not in q.shaded]
            return [({"shaded": others[:1]}, "wrong_shading")] if others else []
        return []
