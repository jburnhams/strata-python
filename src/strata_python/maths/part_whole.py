"""`strata.maths.part_whole@1`: split a whole into parts and write the facts around it (MEP spec `family-part-whole`).

Seven modes: `facts` (a fact family), `share` and `triple` (any split that fits the constraints), `tens-units`,
`equal-strips`, `complement` and `bridge` (split a jump at the next ten). Anything with several right answers is judged
against the constraints, never against one stored answer.

Decisions where the spec leaves room:
- `share` and `triple` take 2 to 4 parts, so the search that proves a row impossible stays small; `equal-strips` takes
  up to 20 cells (twenty ones).
- `constraints.parity` lists "even", "odd" or null per part; `max_part` is added for "single digits".
- With several rows, a single impossible row (or too few distinct answers) makes the whole item impossible.
- `tens-units` accepts `[2]` or `[0,2]` for 2, and `[20]`, `[20,0]` or `[10,10]` for 20 (the spec's "10+10").
- A `facts` answer with a repeated fact still passes if enough different true facts are there."""

# ruff: noqa: S101
# Asserts restate what the params already checked.

from __future__ import annotations

import itertools
import random
from collections.abc import Iterator, Mapping, Sequence
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, model_validator

from strata_python.equations import Sentence, parse
from strata_python.exercises import Verdict
from strata_python.maths._common import format_text, parse_int_list
from strata_python.maths._picture_family import literal
from strata_python.templates.model import (
    BuiltRound,
    EmptyModel,
    SampleResponses,
    Step,
    TrapResponse,
    VerificationContext,
    Wording,
)
from strata_python.templates.pool import PooledParams, drawn

__all__ = [
    "PartWholeGenerator",
    "PartWholeGeneratorParams",
    "PartWholeParams",
    "accepts",
    "check_part_whole",
    "example",
    "fact_keys",
    "feedback",
    "is_impossible",
    "row_solutions",
]

Mode = Literal["facts", "share", "triple", "tens-units", "equal-strips", "complement", "bridge"]
MAX_STRIP_CELLS = 20


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Difference(_Frozen):
    a: int = Field(ge=0, le=9)
    b: int = Field(ge=0, le=9)
    n: int = Field(ge=-100, le=100)


class Constraints(_Frozen):
    min_part: int = Field(default=0, ge=0, le=100)
    max_part: int = Field(default=100, ge=0, le=100)
    parity: tuple[Literal["even", "odd"] | None, ...] = ()
    equal: tuple[tuple[int, int], ...] = ()
    fixed: dict[int, int] = Field(default_factory=dict[int, int])
    difference: Difference | None = None


class Row(_Frozen):
    # None: an open column, "any a + b = c" (p123/q01). The learner writes the whole after the parts.
    whole: int | None = Field(ge=0, le=100)
    parts: tuple[int | None, ...] = Field(min_length=2, max_length=MAX_STRIP_CELLS)
    # Names on the boxes ("Part A", "Part B"), which make the order of the parts meaningful.
    names: tuple[str, ...] = Field(default=(), max_length=MAX_STRIP_CELLS)


class PartWholeParams(_Frozen):
    mode: Mode
    whole: int = Field(default=0, ge=0, le=100)
    parts: tuple[int | None, ...] = Field(default=(), max_length=MAX_STRIP_CELLS)
    rows: tuple[Row, ...] = Field(default=(), max_length=12)
    required_facts: int = Field(default=4, ge=1, le=8)
    constraints: Constraints = Field(default_factory=Constraints)
    distinct: bool = False
    allow_impossible: bool = False
    start: int | None = Field(default=None, ge=0, le=100)
    change: int | None = Field(default=None, ge=-100, le=100)
    instruction: str = Field(default="", max_length=200)

    @model_validator(mode="after")
    def _check(self) -> PartWholeParams:
        if self.mode == "bridge":
            self._check_bridge()
            return self
        if self.mode == "facts":
            a, b = self.parts if len(self.parts) == 2 else (None, None)
            if a is None or b is None or a < 0 or b < 0 or a + b != self.whole:
                raise ValueError("facts needs two known parts that make the whole")
            return self
        rows = self.all_rows()
        if not rows:
            raise ValueError("needs parts or rows")
        for row in rows:
            self._check_row(row)
            self._check_indexes(row)
        return self

    def _check_bridge(self) -> None:
        if self.start is None or self.change is None or not 0 <= self.start + self.change <= 100:
            raise ValueError("bridge needs a start and a change that stay from 0 to 100")
        if self.start % 10 == 0 or abs(self.change) <= self.to_ten:
            raise ValueError("the change must cross a ten")

    def _check_indexes(self, row: Row) -> None:
        c = self.constraints
        named = [*(i for pair in c.equal for i in pair), *c.fixed]
        if c.difference is not None:
            named += [c.difference.a, c.difference.b]
        if any(not 0 <= i < len(row.parts) for i in named):
            raise ValueError("a constraint names a part the row does not have")

    def _check_row(self, row: Row) -> None:
        if row.names and len(row.names) != len(row.parts):
            raise ValueError("one name for each part")
        if row.whole is None:
            if (
                self.mode != "share"
                or len(row.parts) != 2
                or any(p is not None and not 0 <= p <= 100 for p in row.parts)
            ):
                raise ValueError("an open column is a two-part share")
            return
        low, high = {"share": (2, 4), "triple": (3, 4), "equal-strips": (2, MAX_STRIP_CELLS)}.get(self.mode, (2, 2))
        if not low <= len(row.parts) <= high:
            raise ValueError(f"{self.mode} takes {low} to {high} parts")
        if any(p is not None and not 0 <= p <= 100 for p in row.parts):
            raise ValueError("parts are 0 to 100")
        if sum(p for p in row.parts if p is not None) > row.whole:
            raise ValueError("the given parts make more than the whole")
        if self.mode == "equal-strips" and (row.whole % len(row.parts) or any(p is not None for p in row.parts)):
            raise ValueError("a strip is blank cells that divide the whole")
        if self.mode == "complement" and sum(p is None for p in row.parts) != 1:
            raise ValueError("complement hides exactly one of two parts")
        if self.mode == "tens-units" and any(p is not None for p in row.parts):
            raise ValueError("tens-units leaves both parts blank")

    @property
    def to_ten(self) -> int:
        """In `bridge`, how far the start is from the next ten in the direction of the change."""
        start, change = self.start or 0, self.change or 0
        return 10 - start % 10 if change > 0 else start % 10

    def all_rows(self) -> tuple[Row, ...]:
        if self.rows:
            return self.rows
        return (Row(whole=self.whole, parts=self.parts),) if len(self.parts) >= 2 else ()


# ---------------------------------------------------------------- what is right


def _fits(c: Constraints, parts: Sequence[int]) -> bool:
    if any(not c.min_part <= p <= c.max_part for p in parts):
        return False
    if any(want and p % 2 != (want == "odd") for p, want in zip(parts, c.parity, strict=False)):
        return False
    if any(i < len(parts) and j < len(parts) and parts[i] != parts[j] for i, j in c.equal):
        return False
    if any(0 <= i < len(parts) and parts[i] != n for i, n in c.fixed.items()):
        return False
    d = c.difference
    return d is None or d.a >= len(parts) or d.b >= len(parts) or parts[d.a] - parts[d.b] == d.n


def row_solutions(p: PartWholeParams, row: Row) -> Iterator[tuple[int, ...]]:
    """Every filling of a row's blanks, smallest first (lazily: there can be many)."""
    if row.whole is None:
        a, b = row.parts
        firsts = range(101) if a is None else (a,)
        for x in firsts:
            for y in range(101 - x) if b is None else (b,):
                if x + y <= 100 and _fits(p.constraints, (x, y)):
                    yield (x, y, x + y)
        return
    blanks = [i for i, part in enumerate(row.parts) if part is None]
    given = [part or 0 for part in row.parts]
    rest = row.whole - sum(given)
    if p.mode == "equal-strips":
        yield (row.whole // len(row.parts),) * len(row.parts)
        return
    if p.mode == "tens-units":
        yield (row.whole - row.whole % 10, row.whole % 10)
        return
    if not blanks:
        if rest == 0 and _fits(p.constraints, given):
            yield tuple(given)
        return
    # The last blank is whatever is left, so only the others are searched.
    for chosen in itertools.product(range(rest + 1), repeat=len(blanks) - 1):
        last = rest - sum(chosen)
        if last < 0:
            continue
        parts = list(given)
        for i, value in zip(blanks, (*chosen, last), strict=True):
            parts[i] = value
        if _fits(p.constraints, parts):
            yield tuple(parts)


def _first_solutions(p: PartWholeParams) -> list[tuple[int, ...]] | None:
    """One answer per row, all different when `distinct` asks; None when there is no such set."""
    rows = p.all_rows()
    pools = [list(itertools.islice(row_solutions(p, row), len(rows) if p.distinct else 1)) for row in rows]

    if not all(pools):
        return None
    if not p.distinct:
        return [pool[0] for pool in pools]
    # A bipartite matching of rows to answers (augmenting paths): trying orderings instead is factorial.
    owner: dict[tuple[int, ...], int] = {}
    chosen: dict[int, tuple[int, ...]] = {}

    def assign(i: int, seen: set[tuple[int, ...]]) -> bool:
        for parts in pools[i]:
            split = _split(rows[i], parts)
            if split in seen:
                continue
            seen.add(split)
            if split not in owner or assign(owner[split], seen):
                owner[split] = i
                chosen[i] = parts
                return True
        return False

    if not all(assign(i, set()) for i in range(len(rows))):
        return None
    return [chosen[i] for i in range(len(rows))]


def is_impossible(p: PartWholeParams) -> bool:
    return p.mode in ("share", "triple", "complement") and _first_solutions(p) is None


def fact_keys(a: int, b: int) -> set[str]:
    """The distinct facts of a family (four, or two when the parts are equal), in canonical spelling."""
    whole = a + b
    sentences = [[a, "+", b, "=", whole], [b, "+", a, "=", whole], [whole, "-", a, "=", b], [whole, "-", b, "=", a]]
    out: set[str] = set()
    for tokens in sentences:
        sentence = parse(tokens)
        assert sentence is not None
        out.add(sentence.canonical())
    return out


def _required(p: PartWholeParams) -> int:
    a, b = cast("tuple[int, int]", p.parts)
    return min(p.required_facts, len(fact_keys(a, b)))


def _uses_family(sentence: Sentence, a: int, b: int) -> bool:
    return sentence.canonical() in fact_keys(a, b)


# ---------------------------------------------------------------- judging


def _check_facts(p: PartWholeParams, raw: object) -> Verdict:
    if not isinstance(raw, (list, tuple)):
        return Verdict(False, 0.0, "invalid_value")
    a, b = cast("tuple[int, int]", p.parts)
    want = _required(p)
    seen: set[str] = set()
    repeated = False
    fault: str | None = None
    items = cast("Sequence[object]", raw)
    if len(items) > 12:
        return Verdict(False, 0.0, "invalid_value")
    for tokens in items:
        if tokens in ([], ()):
            continue
        sentence = parse(tokens)
        if sentence is None:
            fault = fault or "invalid_value"
        elif not sentence.true:
            fault = fault or "false_equation"
        elif not _uses_family(sentence, a, b):
            fault = fault or "wrong_numbers"
        elif sentence.canonical() in seen:
            repeated = True
        else:
            seen.add(sentence.canonical())
    score = min(len(seen), want) / want
    if fault:
        return Verdict(False, min(score, (want - 1) / want), fault)
    if len(seen) >= want:
        return Verdict(True, 1.0)
    return Verdict(False, score, "repeat" if repeated else "incomplete")


def _row_values(p: PartWholeParams, raw: object) -> list[int] | None:
    """A row's numbers. In tens-units one blank box of the two reads as 0, so its position still counts."""
    cleaned: object = raw
    if p.mode == "tens-units" and isinstance(raw, (list, tuple)):
        items = list(cast("Sequence[object]", raw))
        if len(items) == 2 and any(v is not None for v in items):
            cleaned = [0 if v is None else v for v in items]
    return parse_int_list(cleaned)


def _row_fault(p: PartWholeParams, row: Row, raw: object) -> str | None:
    values = _row_values(p, raw)
    if values is None:
        return "invalid_value"
    if row.whole is None:
        if len(values) != 3:
            return "wrong_length"
        if any(not 0 <= v <= 100 for v in values):
            return "invalid_value"
        if any(given is not None and given != v for given, v in zip(row.parts, values[:2], strict=True)):
            return "given_changed"
        if values[0] + values[1] != values[2]:
            return "wrong_total"
        return None if _fits(p.constraints, values[:2]) else "constraint"
    if p.mode == "tens-units":
        tens = row.whole - row.whole % 10
        units = row.whole % 10
        good = [[tens, units]]
        if not units:
            good += [[tens]] + ([[tens - 10, 10]] if tens >= 10 else [])
        if not tens:
            good.append([units])
        return None if values in good else "wrong_total" if sum(values) != row.whole else "not_tens_and_units"
    if len(values) != len(row.parts):
        return "wrong_length"
    if any(not 0 <= v <= 100 for v in values):
        return "invalid_value"
    if any(given is not None and given != v for given, v in zip(row.parts, values, strict=True)):
        return "given_changed"
    if p.mode == "equal-strips":
        return None if all(v == row.whole // len(row.parts) for v in values) else "unequal_parts"
    if sum(values) != row.whole:
        return "wrong_total"
    return None if _fits(p.constraints, values) else "constraint"


def _check_bridge(p: PartWholeParams, rows: Sequence[object]) -> Verdict:
    values = parse_int_list(rows[0]) if len(rows) == 1 else None
    if values is None or len(values) != 2:
        return Verdict(False, 0.0, "invalid_value")
    size = abs(cast("int", p.change))
    if values == [p.to_ten, size - p.to_ten]:
        return Verdict(True, 1.0)
    if sum(values) != size:
        return Verdict(False, 0.0, "wrong_total")
    return Verdict(False, 0.0, "not_to_ten")


def _split(row: Row, values: Sequence[int]) -> tuple[int, ...]:
    """What makes two answers the same split: the parts, without the total an open column also sends."""
    return tuple(values[: len(row.parts)])


def _row_statuses(p: PartWholeParams, rows: Sequence[object]) -> list[str | None]:
    """A fault name (or None) for each row of an answer, repeats included."""
    seen: set[tuple[int, ...]] = set()
    faults: list[str | None] = []
    for row, raw in zip(p.all_rows(), rows, strict=False):
        fault = _row_fault(p, row, raw)
        values = parse_int_list(raw)
        if fault is None and values is not None:
            split = _split(row, values)
            if p.distinct and split in seen:
                fault = "repeat"
            seen.add(split)
        faults.append(fault)
    return faults


def check_part_whole(p: PartWholeParams, response: object) -> Verdict:
    if not isinstance(response, Mapping):
        return Verdict(False, 0.0, "invalid_value")
    data = cast("Mapping[str, object]", response)
    if "impossible" in data:
        if data["impossible"] is not True or not p.allow_impossible:
            return Verdict(False, 0.0, "invalid_value")
        return Verdict(True, 1.0) if is_impossible(p) else Verdict(False, 0.0, "is_possible")
    if p.mode == "facts":
        return _check_facts(p, data.get("facts"))
    raw = data.get("rows")
    if not isinstance(raw, (list, tuple)):
        return Verdict(False, 0.0, "invalid_value")
    rows = cast("Sequence[object]", raw)
    if p.mode == "bridge":
        return _check_bridge(p, rows)
    if len(rows) != len(p.all_rows()):
        return Verdict(False, 0.0, "wrong_length")
    faults = _row_statuses(p, rows)
    good = sum(f is None for f in faults)
    if good == len(faults):
        return Verdict(True, 1.0)
    return Verdict(False, good / len(faults), next(f for f in faults if f))


def accepts(p: PartWholeParams, response: object) -> bool:
    return check_part_whole(p, response).correct


def feedback(p: PartWholeParams, response: object) -> list[tuple[Literal["correct", "wrong"] | None, str]]:
    """A status and message per row (or per fact), e.g. "8 and 5 make 13, we need 14"."""
    if not isinstance(response, Mapping):
        return []
    data = cast("Mapping[str, object]", response)
    raw = data.get("facts" if p.mode == "facts" else "rows")
    if not isinstance(raw, (list, tuple)):
        return []
    rows = cast("Sequence[object]", raw)
    out: list[tuple[Literal["correct", "wrong"] | None, str]] = []
    if p.mode == "facts":
        a, b = cast("tuple[int, int]", p.parts)
        seen: set[str] = set()
        for tokens in rows[:12]:
            sentence = parse(tokens)
            if isinstance(tokens, (list, tuple)) and not tokens:
                out.append((None, ""))
            elif sentence is None or not sentence.true or not _uses_family(sentence, a, b):
                out.append(("wrong", f"Use only {a}, {b} and {p.whole}"))
            elif sentence.canonical() in seen:
                out.append(("wrong", "You have written that one already"))
            else:
                seen.add(sentence.canonical())
                out.append(("correct", ""))
        return out
    if p.mode == "bridge":
        right = _check_bridge(p, rows).correct
        return [("correct", "") if right else ("wrong", "Jump to the next ten first")]
    for row, raw_row, fault in zip(p.all_rows(), rows, _row_statuses(p, rows), strict=False):
        values = parse_int_list(raw_row)
        if fault is None:
            out.append(("correct", ""))
        elif fault == "wrong_total" and values:
            given = values[:2] if row.whole is None else values[:4]
            made = " and ".join(str(v) for v in given)
            need = values[-1] if row.whole is None else row.whole
            out.append(("wrong", f"{made} make {sum(given)}, we need {need}"))
        else:
            out.append(("wrong", "You have written that one already" if fault == "repeat" else "Look again"))
    return out


def example(p: PartWholeParams) -> dict[str, Any]:
    """One right response; `{"impossible": True}` exactly when nothing else is right."""
    if p.mode == "facts":
        a, b = cast("tuple[int, int]", p.parts)
        w = p.whole
        all_facts = [[a, "+", b, "=", w], [b, "+", a, "=", w], [w, "-", a, "=", b], [w, "-", b, "=", a]]
        chosen: dict[str, list[int | str]] = {}
        for tokens in all_facts:
            sentence = parse(tokens)
            assert sentence is not None
            chosen.setdefault(sentence.canonical(), tokens)
        return {"facts": list(chosen.values())[: _required(p)]}
    if p.mode == "bridge":
        return {"rows": [[p.to_ten, abs(cast("int", p.change)) - p.to_ten]]}
    solutions = _first_solutions(p)
    if solutions is None:
        return {"impossible": True}
    return {"rows": [list(s) for s in solutions]}


# ---------------------------------------------------------------- generator


_INSTRUCTIONS: dict[str, str] = {
    "facts": "Write the number facts for these three numbers.",
    "share": "Split the number into parts.",
    "triple": "Split the number into three parts.",
    "tens-units": "Split the number into tens and units.",
    "equal-strips": "Cut each strip into equal parts.",
    "complement": "How many more make the whole?",
    "bridge": "Split the jump so that you land on a ten first.",
}


def _conditions(p: PartWholeParams) -> list[str]:
    """Words for every limit the checker holds an answer to, so a pupil is never marked on one they were not told."""
    if p.mode not in ("share", "triple", "complement"):
        return ["Use a different split each time."] if p.distinct and len(p.all_rows()) > 1 else []
    c = p.constraints
    names = ("first", "second", "third", "fourth")
    out: list[str] = []
    if c.min_part > 0:
        out.append(f"Every part must be at least {c.min_part}.")
    if c.max_part < 100:
        out.append(f"No part may be more than {c.max_part}.")
    out += [f"The {names[i]} part must be {want}." for i, want in enumerate(c.parity[:4]) if want]
    out += [f"The {names[i]} and {names[j]} parts must be the same." for i, j in c.equal if i != j]
    out += [f"The {names[i]} part must be {n}." for i, n in c.fixed.items()]
    d = c.difference
    # A generated difference item already says this in its instruction.
    if d is not None and p.instruction != _describe(p):
        out.append(f"The {names[d.a]} part take away the {names[d.b]} part must be {d.n}.")
    if p.distinct and len(p.all_rows()) > 1:
        out.append("Use a different split each time.")
    return out


def _stimulus(p: PartWholeParams) -> dict[str, Any]:
    out: dict[str, Any] = {
        "kind": "part_whole",
        "mode": p.mode,
        "instruction": " ".join([p.instruction or _INSTRUCTIONS[p.mode], *_conditions(p)]),
        "allow_impossible": p.allow_impossible,
    }
    if p.mode == "facts":
        out |= {"whole": p.whole, "parts": list(p.parts), "required_facts": _required(p)}
    elif p.mode == "bridge":
        out |= {"start": p.start, "change": p.change}
    else:
        out["rows"] = [
            {"whole": r.whole, "parts": list(r.parts)} | ({"names": list(r.names)} if r.names else {})
            for r in p.all_rows()
        ]
    return out


class PartWholeGeneratorParams(PooledParams, _Frozen):
    mode: Mode | Literal["any"] = "any"
    max_whole: int = Field(default=20, ge=10, le=100)
    item: PartWholeParams | None = None

    @model_validator(mode="after")
    def _check(self) -> PartWholeGeneratorParams:
        if self.item is None and self.mode == "bridge" and self.max_whole < 11:
            raise ValueError("bridge crosses ten, so max_whole must be at least 11")
        return self


def _make(mode: Mode, max_whole: int, rng: random.Random) -> PartWholeParams:
    data: dict[str, Any] = {"mode": mode}
    constraints: dict[str, Any] = {"min_part": 1}
    if mode == "bridge":
        start = rng.randint(5, 9)
        data |= {"start": start, "change": rng.randint(10 - start + 1, min(9, max_whole - start))}
    elif mode == "facts":
        a, b = rng.sample(range(1, 10), 2)
        while a + b > max_whole:
            a, b = rng.sample(range(1, 10), 2)
        data |= {"whole": a + b, "parts": [a, b]}
    elif mode == "equal-strips":
        whole = rng.choice([w for w in (10, 20) if w <= max_whole])
        sizes = [d for d in (10, 5, 4, 2, 1) if whole % d == 0 and d < whole]
        data["rows"] = [{"whole": whole, "parts": [None] * (whole // d)} for d in sizes]
    else:
        whole = rng.randint(5, max_whole)
        data["whole"] = whole
        if mode == "triple":
            data["parts"] = [None, None, None]
        elif mode == "complement":
            data["parts"] = [rng.randint(1, whole - 1), None]
        else:
            data["parts"] = [None, None]
        if mode in ("share", "triple"):
            # A witness split: constraints are read off it, so there is always an answer.
            count = len(data["parts"])
            cuts = sorted(rng.sample(range(1, whole), count - 1))
            witness = [b - a for a, b in itertools.pairwise([0, *cuts, whole])]
            data["constraints"] = constraints
            if mode == "share" and rng.random() < 0.5:
                constraints["difference"] = {"a": 0, "b": 1, "n": witness[0] - witness[1]}
    return PartWholeParams.model_validate(data)


def _item(key: Mapping[str, Any]) -> PartWholeParams:
    return PartWholeParams.model_validate(key["item"])


def _describe(p: PartWholeParams) -> str:
    """The wording for constraints a generated item carries, so the picture and words agree."""
    d = p.constraints.difference
    if p.mode != "share" or d is None:
        return _INSTRUCTIONS[p.mode]
    if d.n == 0:
        return "Split the number into two equal parts."
    bigger, smaller = ("first", "second") if d.n > 0 else ("second", "first")
    return f"Split the number so that the {bigger} part is {abs(d.n)} more than the {smaller}."


class PartWholeGenerator:
    """Native generator for `strata.maths.part_whole@1`; `params.item` plays an authored question."""

    ref = "strata.maths.part_whole"
    version = 1

    @property
    def ParamsModel(self) -> type[BaseModel]:
        return PartWholeGeneratorParams

    @property
    def DataModel(self) -> type[BaseModel]:
        return EmptyModel

    @property
    def ExtensionsModel(self) -> type[BaseModel]:
        return EmptyModel

    @property
    def allowed_mechanics(self) -> frozenset[str]:
        return frozenset({"encode_compose"})

    @property
    def allowed_scoring(self) -> frozenset[str]:
        return frozenset({"verifier_check"})

    def placeholders(self, params: BaseModel, data: BaseModel) -> frozenset[str]:
        del params, data
        return frozenset()

    def generate(
        self,
        ctx: VerificationContext,
        params: BaseModel,
        data: BaseModel,
        wording: Wording,
        step: Step,
        rng: random.Random,
    ) -> BuiltRound:
        params = drawn(params, rng)
        del ctx, data, step
        p = cast("PartWholeGeneratorParams", params)
        item = p.item
        if item is None:
            modes: tuple[Mode, ...] = (
                "facts", "share", "triple", "tens-units", "equal-strips", "complement", "bridge",
            )  # fmt: skip
            if p.max_whole < 11:
                modes = tuple(m for m in modes if m != "bridge")
            item = _make(p.mode if p.mode != "any" else rng.choice(modes), p.max_whole, rng)
            item = item.model_copy(update={"instruction": _describe(item)})
        stimulus = _stimulus(item)
        prompt = format_text(wording.prompt, literal(stimulus["instruction"]), {})
        return BuiltRound(
            prompt=prompt,
            say=format_text(wording.say, literal(prompt), {}),
            answer=str(next(iter(example(item).values()))),
            stimulus=stimulus,
            key={"item": item.model_dump(mode="json")},
        )

    def check(self, key: Mapping[str, Any], response: Mapping[str, Any]) -> Verdict:
        return check_part_whole(_item(key), response)

    def sample_responses(self, built: BuiltRound, key: Mapping[str, Any]) -> SampleResponses:
        del built
        item = _item(key)
        good = example(item)
        traps: list[TrapResponse] = []
        if item.mode == "facts":
            facts = cast("list[list[int | str]]", good["facts"])
            traps.append(TrapResponse(response={"facts": facts[:-1]}, misconception="incomplete"))
            a, b = cast("tuple[int, int]", item.parts)
            bad = [[a, "+", b, "=", item.whole + 1], *facts[1:]]
            traps.append(TrapResponse(response={"facts": bad}, misconception="false_equation"))
        elif "rows" in good:
            rows = [list(r) for r in cast("list[list[int]]", good["rows"])]
            rows[0][-1] += 1
            reason = {"equal-strips": "unequal_parts"}.get(item.mode, "wrong_total")
            traps.append(TrapResponse(response={"rows": rows}, misconception=reason))
        return SampleResponses(
            valid=(good,),
            invalid=({"rows": "x", "facts": "x"}, {"rows": [["a"]], "facts": [["a"]]}, {}),
            traps=tuple(traps),
        )

    def verify_round(self, built: BuiltRound, key: Mapping[str, Any]) -> list[str]:
        item = _item(key)
        issues: list[str] = []
        if not accepts(item, example(item)) and not (is_impossible(item) and not item.allow_impossible):
            issues.append("The example response is not accepted.")
        if is_impossible(item) and not item.allow_impossible:
            issues.append("Nothing solves this item and it cannot be answered as impossible.")
        if {"facts", "answer", "constraints"} & set(built.stimulus):
            issues.append("Stimulus must not leak the key.")
        return issues
