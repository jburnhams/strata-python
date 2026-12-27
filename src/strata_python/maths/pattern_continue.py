"""`strata.maths.pattern_continue@1`: carry on a repeating or growing pattern (MEP pattern-continue spec).

Object, stroke, token and open "make your own" patterns. Numeric constant-step and multiply-and-add gaps are the
`number_sequence` and affine-sequence families; this one repeats a unit, optionally adding `growth` once per repeat."""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from itertools import pairwise
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, model_validator

from strata_python.exercises import Verdict
from strata_python.maths._common import format_text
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
    "Growth",
    "PatternContinueGenerator",
    "PatternContinueParams",
    "PatternItem",
    "PatternRow",
    "check_pattern",
    "expected_rows",
    "feedback",
    "first_wrong_slot",
    "normalise_token",
]

Mode = Literal["objects", "strokes", "cells", "tokens", "open"]
InputKind = Literal["choose", "type", "colour", "pen"]
# A response longer than this is junk, not a long answer: 4 rows of at most 12 asked slots.
_MAX_SLOTS = 48
_MAX_TOKEN = 40


class PatternItem(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    token: str = Field(min_length=1, max_length=_MAX_TOKEN)
    colour: str | None = Field(default=None, max_length=20)
    shape: str | None = Field(default=None, max_length=20)
    count: int | None = Field(default=None, ge=0, le=1000)


class Growth(BaseModel):
    """What changes each time the unit repeats: add `step`, or multiply by `times` (the "1, 10, 100" reading)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    field: Literal["token", "count"] = "token"
    step: int | None = Field(default=None, ge=-1000, le=1000)
    times: int | None = Field(default=None, ge=2, le=100)

    @model_validator(mode="after")
    def _one_of(self) -> Growth:
        if (self.step is None) == (self.times is None):
            raise ValueError("growth needs exactly one of step or times.")
        return self


class AlternativeUnit(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    unit: tuple[PatternItem | None, ...] = Field(min_length=1, max_length=6)
    growth: tuple[Growth, ...] = ()


class PatternRow(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    unit: tuple[PatternItem | None, ...] = Field(default=(), max_length=6)
    shown: int = Field(ge=0, le=36)
    ask: int = Field(ge=1, le=12)
    alternatives: tuple[AlternativeUnit, ...] = ()


class OpenRule(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    min_repeats: int = Field(default=2, ge=2, le=6)
    own_choices: int = Field(default=1, ge=1, le=4)
    # Exactly this many different tokens per row ("rows use two colours"); None for any number.
    distinct: int | None = Field(default=None, ge=1, le=6)


class PatternContinueParams(PooledParams):
    model_config = ConfigDict(extra="forbid", frozen=True)

    mode: Mode = "objects"
    # None: `generate` invents rows from `level`. Authored rows are used as they are.
    rows: tuple[PatternRow, ...] | None = Field(default=None, min_length=1, max_length=4)
    growth: tuple[Growth, ...] = ()
    bank: tuple[PatternItem, ...] | None = Field(default=None, min_length=2, max_length=12)
    input: InputKind = "choose"
    open: OpenRule | None = None
    level: int = Field(default=1, ge=1, le=3)

    @model_validator(mode="after")
    def _check_rows(self) -> PatternContinueParams:
        if self.bank is not None:
            tokens = [b.token for b in self.bank]
            if len(set(tokens)) != len(tokens):
                raise ValueError("bank tokens must be distinct.")
            if self.input == "colour" and any(b.colour is None for b in self.bank):
                raise ValueError("every bank item needs a colour for colour input.")
        if self.growth and self.input in ("choose", "colour"):
            raise ValueError("a growing pattern needs input 'type' or 'pen': its values are not all in a bank.")
        if self.rows is None:
            if self.growth:
                raise ValueError("growth needs authored rows: generated patterns only repeat.")
            if self.mode == "strokes" and self.input == "colour":
                raise ValueError("generated strokes have no colours.")
        if self.mode == "open":
            if self.open is None or self.bank is None:
                raise ValueError("open mode needs `open` and a bank.")
            if self.rows is None:
                raise ValueError("open mode needs authored rows.")
            return self
        for row in self.rows or ():
            if not row.unit:
                raise ValueError("a row needs a unit outside open mode.")
            if row.shown < max(len(row.unit), 1):
                raise ValueError("shown must be at least the unit length.")
            if all(i is None for i in row.unit):
                raise ValueError("a unit cannot be all gaps.")
            for field_growth in self.growth:
                for item in row.unit:
                    if item is None:
                        continue
                    if field_growth.field == "count" and item.count is None:
                        raise ValueError("count growth needs counted items.")
                    if field_growth.field == "token" and _as_int(item.token) is None:
                        raise ValueError("token growth needs whole-number tokens.")
            if self.bank is not None and self.input in ("choose", "colour"):
                have = {_answer_of(b, self.input) for b in self.bank}
                need = {_answer_of(i, self.input) for i in row.unit if i is not None}
                if not need <= have:
                    raise ValueError("the bank must include every unit item.")
            units = [(row.unit, self.growth), *((a.unit, a.growth) for a in row.alternatives)]
            for unit, growth in units:
                if unit and growth:
                    _check_grown(unit, row.shown + row.ask, growth)
        return self


def _check_grown(unit: Sequence[PatternItem | None], length: int, growth: Sequence[Growth]) -> None:
    """Every grown value must be one an answer can hold, or even the keyed answer is refused."""
    for i in range(length):
        item = _slot(unit, i, growth)
        if item is None:
            continue
        number = item.token.removeprefix("-")
        if len(item.token) > _MAX_TOKEN or (number.isdigit() and len(number) > 12):
            raise ValueError("growth makes a number too long to answer.")
        if item.count is not None and not 0 <= item.count <= 1000:
            raise ValueError("growth must keep counts between 0 and 1000.")


def normalise_token(value: str) -> str:
    """Case-folded, spaces and hyphens gone, numerals without leading zeros (a leading minus kept)."""
    folded = value.casefold().strip()
    text = "".join(c for c in folded if c not in " \t\n-\u2010\u2011\u2012\u2013\u2014\u2212")
    number = _as_int(text)
    if number is None:
        return text
    return str(-number if folded[:1] in ("-", "\u2212", "\u2013") else number)


def _as_int(text: str) -> int | None:
    stripped = text.strip()
    # ASCII only: `str.isdigit` also accepts superscripts, which `int` refuses.
    if not stripped or len(stripped) > 12 or not stripped.isascii() or not stripped.isdigit():
        return None
    return int(stripped)


def _answer_of(item: PatternItem, input_kind: InputKind) -> str:
    return (item.colour or item.token) if input_kind == "colour" else item.token


def _grown(item: PatternItem | None, repeats: int, growth: Sequence[Growth]) -> PatternItem | None:
    if item is None:
        return None
    update: dict[str, Any] = {}
    for g in growth:
        base = item.count if g.field == "count" else _as_int(item.token)
        if base is None:
            continue
        value = base + g.step * repeats if g.step is not None else base * cast("int", g.times) ** repeats
        update[g.field] = value if g.field == "count" else str(value)
    return item.model_copy(update=update) if update else item


def _slot(unit: Sequence[PatternItem | None], index: int, growth: Sequence[Growth]) -> PatternItem | None:
    return _grown(unit[index % len(unit)], index // len(unit), growth)


def _token_of(item: PatternItem | None, input_kind: InputKind, growth: Sequence[Growth]) -> str | None:
    if item is None:
        return None
    # Count growth changes the answer too: a counted item is answered by its count.
    if any(g.field == "count" for g in growth) and item.count is not None:
        return str(item.count)
    return _answer_of(item, input_kind)


def expected_rows(
    params: PatternContinueParams,
    unit_of: Sequence[Sequence[PatternItem | None]] | None = None,
    growth: Sequence[Growth] | None = None,
) -> list[list[str | None]]:
    """The keyed answer: for slot `i` after the shown ones, `unit[(shown + i) % len]`, grown once per whole unit."""
    rows = params.rows or ()
    used = params.growth if growth is None else growth
    out: list[list[str | None]] = []
    for r, row in enumerate(rows):
        unit = row.unit if unit_of is None else unit_of[r]
        out.append([_token_of(_slot(unit, row.shown + i, used), params.input, used) for i in range(row.ask)])
    return out


def _parse_rows(response: Mapping[str, Any]) -> list[list[str | None]] | None:
    raw = response.get("rows")
    if not isinstance(raw, list):
        return None
    rows = cast("list[object]", raw)
    if len(rows) > 4:
        return None
    out: list[list[str | None]] = []
    total = 0
    for row in rows:
        if not isinstance(row, list):
            return None
        cells = cast("list[object]", row)
        total += len(cells)
        if total > _MAX_SLOTS:
            return None
        parsed: list[str | None] = []
        for cell in cells:
            if cell is None or cell == "":
                parsed.append(None)
            elif isinstance(cell, str) and len(cell) <= _MAX_TOKEN:
                parsed.append(normalise_token(cell) or None)
            elif type(cell) is int and abs(cell) < 10**12:
                parsed.append(str(cell))
            else:
                return None
        out.append(parsed)
    return out


def _slot_matches(got: str | None, want: str | None, mode: Mode, input_kind: InputKind) -> bool:
    if want is None:
        return got is None
    if got is None:
        return False
    # A stroke the recogniser cannot name still counts in its cell: any mark in the right cell passes.
    if mode == "strokes" and input_kind == "pen" and got == "?":
        return True
    return got == normalise_token(want)


def _shown_items(params: PatternContinueParams, row: PatternRow) -> list[PatternItem | None]:
    if not row.unit:
        return []
    return [_slot(row.unit, i, params.growth) for i in range(row.shown)]


def first_wrong_slot(params: PatternContinueParams, response: Mapping[str, Any]) -> tuple[int, int] | None:
    """(row, slot) of the first asked slot that is wrong under the keyed unit, for feedback; None if all match."""
    got = _parse_rows(response) or []
    for r, want_row in enumerate(expected_rows(params)):
        for i, want in enumerate(want_row):
            have = got[r][i] if r < len(got) and i < len(got[r]) else None
            if not _slot_matches(have, want, params.mode, params.input):
                return (r, i)
    return None


def feedback(params: PatternContinueParams, response: Mapping[str, Any]) -> dict[str, list[str | None]]:
    """What a board says after a check, in the shape of its verdict.

    `item_statuses` runs the rows' asked slots together and marks only the first wrong one, so the board points at one
    place; `item_messages` replays the shown unit ("Say it with me: red, blue"). An open row has no key, so it asks for
    the rule instead (not scored)."""
    nothing: dict[str, list[str | None]] = {"item_statuses": [], "item_messages": []}
    if check_pattern(params, response).correct:
        return nothing
    if params.mode == "open":
        return {"item_statuses": [], "item_messages": ["What is your rule?"]}
    wrong = first_wrong_slot(params, response)
    if wrong is None:  # every slot matches the keyed unit: the answer was a different shape
        return nothing
    row, slot = wrong
    rows = params.rows or ()
    before = sum(r.ask for r in rows[:row])
    words = [_words(i, params.input) for i in _shown_items(params, rows[row])[: len(rows[row].unit)]]
    return {
        "item_statuses": [None] * (before + slot) + ["wrong"],
        "item_messages": [f"Say it with me: {', '.join(words)}\u2026"],
    }


def _words(item: PatternItem | None, input_kind: InputKind) -> str:
    if item is None:
        return "empty"
    if input_kind == "colour":
        return item.colour or item.token
    if item.colour and item.shape:
        return f"{item.colour} {item.shape}"  # either may be what differs, so both are said
    return item.shape or item.token


def _wrong_reason(params: PatternContinueParams, got: list[list[str | None]]) -> str:
    rows = params.rows or ()

    def matches(want: list[list[str | None]]) -> bool:
        return all(
            _slot_matches(g, w, params.mode, params.input)
            for gr, wr in zip(got, want, strict=True)
            for g, w in zip(gr, wr, strict=True)
        )

    restarted = [
        [_token_of(_slot(row.unit, i, params.growth), params.input, params.growth) for i in range(row.ask)]
        for row in rows
    ]
    if matches(restarted):
        return "restarted"
    if params.growth and matches(expected_rows(params, growth=())):
        return "no_growth"
    last = [
        [_token_of(_slot(row.unit, row.shown - 1, params.growth), params.input, params.growth)] * row.ask
        for row in rows
    ]
    if matches(last):
        return "repeated_last"
    return "wrong_item"


def _is_repeat(seq: Sequence[str], min_repeats: int) -> bool:
    return any(
        len(seq) >= size * min_repeats and all(seq[i] == seq[i % size] for i in range(len(seq))) for size in range(1, 7)
    )


def _is_open_pattern(seq: Sequence[str], min_repeats: int) -> bool:
    if _is_repeat(seq, min_repeats):
        return True
    if len(seq) >= 4 and list(seq) == list(reversed(seq)):
        return True
    numbers = [_as_int(s) for s in seq]
    if len(seq) >= 3 and all(n is not None for n in numbers):
        steps = {b - a for a, b in pairwise(cast("list[int]", numbers))}
        return len(steps) == 1 and min(steps) > 0
    return False


def _check_open(params: PatternContinueParams, got: list[list[str | None]]) -> Verdict:
    rule = cast("OpenRule", params.open)
    rows = cast("tuple[PatternRow, ...]", params.rows)
    if len(got) != len(rows) or any(len(g) != row.ask for g, row in zip(got, rows, strict=False)):
        return Verdict(False, 0.0, "wrong_length")
    if any(cell is None for g in got for cell in g):
        return Verdict(False, 0.0, "incomplete")
    bank = {normalise_token(_answer_of(b, params.input)) for b in params.bank or ()}
    if any(cell not in bank for g in got for cell in g):
        return Verdict(False, 0.0, "invalid_value")
    given = [
        [normalise_token(_answer_of(i, params.input)) for i in _shown_items(params, row) if i is not None]
        for row in rows
    ]
    whole = [g + cast("list[str]", a) for g, a in zip(given, got, strict=True)]
    passes = [
        _is_open_pattern(seq, rule.min_repeats) and (rule.distinct is None or len(set(seq)) == rule.distinct)
        for seq in whole
    ]
    if rule.own_choices > 1:
        # "Make your own" twice over: the learner's rows differ from each other and from the examples shown.
        mine = [tuple(cast("list[str]", a)) for a in got]
        if len(set(mine)) != len(mine) or any(m and list(m) in given for m in mine):
            return Verdict(False, sum(passes) / len(passes), "review")
    if all(passes):
        return Verdict(True, 1.0)
    # Unmatched open answers are not wrong: a person (rubric-marker) looks at them.
    return Verdict(False, sum(passes) / len(passes), "review")


def check_pattern(params: PatternContinueParams, response: Mapping[str, Any]) -> Verdict:
    """Judge `{"rows": [[token | null, ...], ...]}`; all asked slots are needed."""
    got = _parse_rows(response)
    if got is None:
        return Verdict(False, 0.0, "invalid_value")
    if params.mode == "open":
        return _check_open(params, got)
    want = expected_rows(params)
    if len(got) != len(want) or any(len(g) != len(w) for g, w in zip(got, want, strict=False)):
        return Verdict(False, 0.0, "wrong_length")
    total = sum(len(w) for w in want)
    right = sum(
        _slot_matches(g, w, params.mode, params.input)
        for gr, wr in zip(got, want, strict=True)
        for g, w in zip(gr, wr, strict=True)
    )
    if right == total:
        return Verdict(True, 1.0)
    for alt_row in _alternative_keys(params):
        if all(
            _slot_matches(g, w, params.mode, params.input)
            for gr, wr in zip(got, alt_row, strict=True)
            for g, w in zip(gr, wr, strict=True)
        ):
            return Verdict(True, 1.0)
    if any(
        g is None and w is not None for gr, wr in zip(got, want, strict=False) for g, w in zip(gr, wr, strict=False)
    ):
        return Verdict(False, right / total, "incomplete")
    return Verdict(False, right / total, _wrong_reason(params, got))


def _alternative_keys(params: PatternContinueParams) -> list[list[list[str | None]]]:
    """One whole key per alternative: the i-th alternative of every row that has one, else that row's own unit."""
    rows = params.rows or ()
    count = max((len(r.alternatives) for r in rows), default=0)
    keys: list[list[list[str | None]]] = []
    for n in range(count):
        key: list[list[str | None]] = []
        for row, plain in zip(rows, expected_rows(params), strict=False):
            if n < len(row.alternatives):
                alt = row.alternatives[n]
                key.append(
                    [
                        _token_of(_slot(alt.unit, row.shown + i, alt.growth), params.input, alt.growth)
                        for i in range(row.ask)
                    ]
                )
            else:
                key.append(plain)
        keys.append(key)
    return keys


_SHAPE_NAMES = ("circle", "square", "triangle", "star", "nut", "pebble")
_COLOUR_NAMES = ("red", "blue", "yellow", "green", "brown", "grey")
# Things `PictureScene` can draw, so an object pattern is not always one of shapes.
_OBJECTS = ("apple", "ball", "duck", "egg", "fish", "flower", "leaf", "star")
_STROKES = ("line", "cross", "dot", "hoop", "wave")
_PATTERNS = {1: ("AB",), 2: ("AAB", "ABB", "ABC"), 3: ("AAB", "ABB", "ABC", "AABB", "ABAC")}


def _attribute_items(
    params: PatternContinueParams, letters: Sequence[str], rng: random.Random
) -> tuple[list[PatternItem], list[PatternItem]]:
    """One item per letter differing in one attribute (shape, colour or object), and the rest to draw a decoy from.

    Colour input varies colour; typing and tapping vary whichever the seed picks."""
    how = "colour" if params.input == "colour" else rng.choice(("shape", "colour", "object"))
    if how == "colour":
        shape = rng.choice(_SHAPE_NAMES[:4])
        pool = [PatternItem(token=c, shape=shape, colour=c) for c in _COLOUR_NAMES]
    elif how == "shape":
        colour = rng.choice(_COLOUR_NAMES)
        pool = [PatternItem(token=s, shape=s, colour=colour) for s in _SHAPE_NAMES]
    else:
        pool = [PatternItem(token=o) for o in _OBJECTS]
    picks = rng.sample(pool, len(letters))
    return picks, [i for i in pool if i not in picks]


def _two_attribute_unit(rng: random.Random) -> tuple[tuple[PatternItem, ...], list[PatternItem]]:
    """Shape and colour repeating on their own cycles (2 and 3 long, or the reverse), so both must be followed."""
    first, second = rng.choice(((2, 3), (3, 2)))
    shapes = rng.sample(_SHAPE_NAMES, first)
    colours = rng.sample(_COLOUR_NAMES, second)

    def item(s: str, c: str) -> PatternItem:
        return PatternItem(token=f"{c} {s}", shape=s, colour=c)

    unit = tuple(item(shapes[i % first], colours[i % second]) for i in range(6))
    others = [item(s, c) for s in shapes for c in colours if item(s, c) not in unit]
    return unit, others


def _generated_rows(params: PatternContinueParams, rng: random.Random) -> PatternContinueParams:
    """Random rows: ABAB at level 1; AAB, ABB, ABC higher up, varying one attribute; level 3 may vary two."""
    if params.level == 3 and params.mode != "strokes" and params.input in ("choose", "pen") and rng.random() < 0.5:
        unit_items, others = _two_attribute_unit(rng)
        unit: tuple[PatternItem | None, ...] = unit_items
        bank = [*unit_items, *others][:12]
    else:
        shape = rng.choice(_PATTERNS[params.level])
        letters = sorted(set(shape))
        if params.mode == "strokes":
            marks = rng.sample(_STROKES[:4], len(letters))
            items: dict[str, PatternItem | None] = {
                letter: PatternItem(token=mark) for letter, mark in zip(letters, marks, strict=True)
            }
            if params.level == 1:
                items["B"] = None  # every other cell
            bank = [i for i in items.values() if i is not None]
            if len(bank) < 2:
                bank.append(PatternItem(token="wave"))  # noqa: S106 - a stroke name, not a password
        else:
            picks, others = _attribute_items(params, letters, rng)
            items = dict(zip(letters, picks, strict=True))
            bank = [*picks, rng.choice(others)]
        unit = tuple(items[letter] for letter in shape)
    shown = 2 * len(unit) + rng.randrange(len(unit))
    ask = rng.randint(2, 5)
    rng.shuffle(bank)
    return PatternContinueParams(
        mode=params.mode,
        rows=(PatternRow(unit=unit, shown=shown, ask=ask),),
        bank=tuple(bank),
        input=params.input,
        level=params.level,
    )


def _item_json(item: PatternItem | None) -> dict[str, Any] | None:
    return None if item is None else item.model_dump(exclude_none=True)


_DEFAULT_PROMPT = "Carry on the pattern."


class PatternContinueGenerator:
    """Native generator for `strata.maths.pattern_continue@1`."""

    ref = "strata.maths.pattern_continue"
    version = 1

    @property
    def ParamsModel(self) -> type[BaseModel]:
        return PatternContinueParams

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
        return frozenset({"ask"})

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
        p = cast("PatternContinueParams", params)
        if p.rows is None:
            p = _generated_rows(p, rng)
        rows = cast("tuple[PatternRow, ...]", p.rows)
        ask = sum(r.ask for r in rows)
        # How far to carry on is said when there is more than one box: one token is otherwise a fair answer.
        default = (
            "Carry on the pattern for {ask} more." if len(rows) == 1 and ask > 1 and rows[0].shown else _DEFAULT_PROMPT
        )
        prompt = format_text(wording.prompt, default, {"ask": ask})
        stimulus: dict[str, Any] = {
            "kind": "pattern_continue",
            "mode": p.mode,
            "input": p.input,
            "instruction": prompt,
            "rows": [{"shown": [_item_json(i) for i in _shown_items(p, r)], "ask": r.ask} for r in rows],
            "bank": [_item_json(b) for b in p.bank or ()],
        }
        answer = "" if p.mode == "open" else ";".join(",".join(t or "-" for t in r) for r in expected_rows(p))
        return BuiltRound(
            prompt=prompt,
            say=format_text(wording.say, prompt, {"ask": ask}),
            answer=answer or None,
            stimulus=stimulus,
            key={"params": p.model_dump(mode="json")},
        )

    def check(self, key: Mapping[str, Any], response: Mapping[str, Any]) -> Verdict:
        return check_pattern(PatternContinueParams.model_validate(key["params"]), response)

    def sample_responses(self, built: BuiltRound, key: Mapping[str, Any]) -> SampleResponses:
        del built
        p = PatternContinueParams.model_validate(key["params"])
        if p.mode == "open":
            valid = self._open_answer(p)
            return SampleResponses(valid=({"rows": valid},) if valid else (), invalid=({"rows": "x"}, {}))
        want = expected_rows(p)
        short = [want[0][:-1], *want[1:]]
        wrong = [list(r) for r in want]
        wrong[0][0] = "zzz" if wrong[0][0] is not None else "x"
        traps = [TrapResponse(response={"rows": wrong}, misconception="wrong_item")]  # a junk token matches no rule
        return SampleResponses(valid=({"rows": want},), invalid=({"rows": short}, {"rows": "bad"}), traps=tuple(traps))

    def _open_answer(self, p: PatternContinueParams) -> list[list[str]] | None:
        bank = [_answer_of(b, p.input) for b in p.bank or ()]
        rule = cast("OpenRule", p.open)
        rows = cast("tuple[PatternRow, ...]", p.rows)
        size = rule.distinct or min(3, len(bank))
        out: list[list[str]] = []
        for n, row in enumerate(rows):
            shown = [_answer_of(i, p.input) for i in _shown_items(p, row) if i is not None]
            unit = [bank[(n + k) % len(bank)] for k in range(size)]
            seq = shown + [unit[i % len(unit)] for i in range(row.ask)]
            out.append(seq[len(shown) :])
        return out if _check_open(p, [[normalise_token(t) for t in r] for r in out]).correct else None

    def verify_round(self, built: BuiltRound, key: Mapping[str, Any]) -> list[str]:
        issues: list[str] = []
        p = PatternContinueParams.model_validate(key["params"])
        rows = cast("list[dict[str, Any]]", built.stimulus.get("rows", []))
        # Field names only: a token may well be "unit" or "community".
        if any({"unit", "alternatives"} & set(part) for part in (built.stimulus, *rows)):
            issues.append("Stimulus must not leak the unit.")
        for row, shown in zip(p.rows or (), rows, strict=False):
            if len(shown["shown"]) != (row.shown if row.unit else 0):
                issues.append("Stimulus shows the wrong number of items.")
        if p.mode != "open" and not check_pattern(p, {"rows": expected_rows(p)}).correct:
            issues.append("The keyed answer does not pass.")
        return issues
