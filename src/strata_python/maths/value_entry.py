"""`strata.maths.value_entry@1` (MEP value-entry spec): typed answer fields marked by what they are worth.

One screen holds several items (numbers, fractions, quantities, lists, chains, units, words...), relations that judge
some of them together, and optionally a list the pupil extends. Each field is matched whole. Nothing sent to the
browser says what an answer is, how many a list holds, or which unit is wanted."""

from __future__ import annotations

import math
import random
import re
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, model_validator

from strata_python.exercises import Verdict
from strata_python.maths._grid_lattice import Lattice
from strata_python.maths._picture_family import BAD, PictureFamily, as_list
from strata_python.maths._value_parse import (
    MAX_TEXT,
    PLACES,
    SMALL,
    TENS,
    UNITS,
    Bad,
    Number,
    Quantity,
    decimal_text,
    mapping,
    parse_boxes,
    parse_expression,
    parse_number,
    parse_number_words,
    parse_quantity,
    parse_step,
    tidy,
    unit_name,
)
from strata_python.maths.roman_numerals import int_to_roman, roman_to_int
from strata_python.scene import Scene
from strata_python.templates.model import Step
from strata_python.templates.pool import PooledParams

__all__ = [
    "Art",
    "Figure",
    "FigureLabel",
    "Item",
    "OpenList",
    "Polygon",
    "Relation",
    "ValueEntryGenerator",
    "ValueEntryGeneratorParams",
    "ValueEntryParams",
    "check_value_entry",
    "example_value_entry",
    "value_entry_parts",
]

Kind = Literal[
    "number",
    "fraction",
    "quantity",
    "set",
    "chain",
    "none",
    "unit",
    "text",
    "number_words",
    "roman",
    "step",
    "expression",
]
Form = Literal["any", "fraction", "lowest", "mixed", "decimal", "as_percent_of_unit", "not_given"]
Dimension = Literal["length", "mass", "capacity", "money", "time", "area"]
MAX_MEMBERS = 40
_NUMERIC = ("number", "fraction", "quantity")


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


def _rational(text: str) -> Fraction:
    try:
        return parse_number(text).value
    except Bad:
        raise ValueError(f"{text!r} is not an exact number") from None


class Polygon(_Frozen):
    points: tuple[tuple[float, float], ...] = Field(min_length=3, max_length=100)
    fill: str | None = Field(default=None, max_length=20)  # shaded with this colour


class FigureLabel(_Frozen):
    at: tuple[float, float]
    text: str = Field(min_length=1, max_length=20)  # a letter or a house number: never its class or size


class Figure(_Frozen):
    """A figure to read, drawn from geometry on a lattice (`[column, row]` from the top left, as `grid_work`)."""

    lattice: Lattice
    polygons: tuple[Polygon, ...] = Field(default=(), max_length=60)
    segments: tuple[tuple[tuple[float, float], tuple[float, float]], ...] = Field(default=(), max_length=200)
    labels: tuple[FigureLabel, ...] = Field(default=(), max_length=60)


class Art(_Frozen):
    """The question's drawing: a `strata_python.scene` scene, a lattice figure, or a picture the app knows by
    reference."""

    scene: Scene | None = None
    figure: Figure | None = None
    picture: str | None = None
    alt: str = Field(min_length=1)

    @model_validator(mode="after")
    def _one(self) -> Art:
        if sum(v is not None for v in (self.scene, self.figure, self.picture)) != 1:
            raise ValueError("art is one of a scene, a figure or a picture reference")
        return self

    def shown(self) -> dict[str, Any]:
        if self.figure:
            drawing: dict[str, Any] = {"figure": self.figure.model_dump(mode="json", exclude_none=True)}
        else:
            drawing = {"scene": self.scene.to_dict()} if self.scene else {"picture": self.picture}
        return {**drawing, "alt": self.alt}


class Bounds(_Frozen):
    """An open range: the ends themselves fail."""

    above: str | None = None
    below: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _pair(cls, data: object) -> object:
        if isinstance(data, (list, tuple)):
            pair = list(cast("list[object]", data))
            if len(pair) != 2:
                raise ValueError("a range is [low, high]")
            return {"above": pair[0], "below": pair[1]}
        return data

    @model_validator(mode="after")
    def _ordered(self) -> Bounds:
        ends = [_rational(v) for v in (self.above, self.below) if v is not None]
        if not ends or (len(ends) == 2 and ends[0] >= ends[1]):
            raise ValueError("a range needs an end, and low below high")
        return self

    def holds(self, value: Fraction) -> bool:
        return (self.above is None or value > _rational(self.above)) and (
            self.below is None or value < _rational(self.below)
        )

    def inside(self) -> Fraction:
        if self.above is None:
            return _rational(cast("str", self.below)) - 1
        if self.below is None:
            return _rational(self.above) + 1
        return (_rational(self.above) + _rational(self.below)) / 2


Answer = str | tuple[str | tuple[str, ...], ...] | None


class Item(_Frozen):
    """One answer field. `answer` is the book's answer, or one solution when the item is `free`."""

    id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,24}$")
    kind: Kind = "number"
    answer: Answer = None
    form: Form = "any"
    given: str | None = None
    words: bool = False
    dimension: Dimension | None = None
    unit: str | None = None
    unit_entry: Literal["choose", "type", "fixed"] = "choose"
    of: str | None = None
    element: Literal["number", "digits", "sequence", "group"] = "number"
    chain: tuple[tuple[str, ...], ...] = Field(default=(), max_length=12)
    forms: tuple[Form, ...] = ()
    printed: tuple[tuple[str, ...], ...] = ()
    between: Bounds | None = None
    approx: Bounds | None = None
    tolerance: str | None = None
    any_of: tuple[str, ...] = ()
    not_literal: bool = False
    expression_forms: tuple[Literal["sum", "product", "place_value"], ...] = ()
    free: bool = False
    input: Literal["text", "fraction", "mixed"] | None = None
    label: str | None = None
    art: Art | None = None

    @model_validator(mode="after")
    def _check(self) -> Item:
        where = f"item {self.id}"
        ranged = self.between or self.approx or self.any_of
        if self.kind == "set":
            if not isinstance(self.answer, tuple) or len(self.answer) > MAX_MEMBERS:
                raise ValueError(f"{where}: a set's answer is a list of up to {MAX_MEMBERS}")
            try:
                keys = [_member(self, m) for m in self.answer]
            except Bad:
                raise ValueError(f"{where}: a member does not read as a {self.element}") from None
            if len(set(keys)) != len(keys):
                raise ValueError(f"{where}: a set holds no repeats")
        elif self.kind == "chain":
            width = len(self.chain[0]) if self.chain else 0
            if width < 1 or any(len(row) != width or len({_rational(t) for t in row}) != 1 for row in self.chain):
                raise ValueError(f"{where}: chain rows are equal terms, the same number in each")
            if self.forms and len(self.forms) != width:
                raise ValueError(f"{where}: one form per chain column")
            if self.printed and len(self.printed) != len(self.chain):
                raise ValueError(f"{where}: printed terms are listed row by row")
        elif self.kind == "none":
            if self.answer is not None:
                raise ValueError(f"{where}: kind none has no answer")
        elif self.kind == "number_words" and not (
            isinstance(self.answer, str)
            and _rational(self.answer).denominator == 1
            and 0 <= _rational(self.answer) < 1_000_000
        ):
            raise ValueError(f"{where}: number_words needs a whole number from 0 to 999999")
        elif not (isinstance(self.answer, str) or (self.answer is None and ranged and self.kind in _NUMERIC)):
            raise ValueError(f"{where}: needs an answer")
        if self.tolerance is not None and (self.answer is None or _rational(self.tolerance) < 0):
            raise ValueError(f"{where}: a tolerance goes with an answer")
        if self.kind == "quantity" and (self.dimension is None or self.unit not in UNITS[self.dimension]):
            raise ValueError(f"{where}: a quantity needs a dimension and one of its units")
        if (self.form == "not_given") != (self.given is not None) and self.kind != "quantity":
            raise ValueError(f"{where}: not_given and given go together")
        if self.kind in _NUMERIC:
            for text in (*([self.answer] if isinstance(self.answer, str) else []), *self.any_of):
                _rational(text)
        return self

    @property
    def style(self) -> str:
        """The field the board draws. Stacked boxes appear only where the question asks for that form."""
        if self.input:
            return self.input
        if self.form == "mixed":
            return "mixed"
        return "fraction" if self.form in ("fraction", "lowest") else "text"


class Relation(_Frozen):
    """A condition over several items' values, judged together.

    `sum`: weighted values add to `total` (or to item `total_item`). `equal`: all the same (and `total`, if set).
    `rule`: the second is `times` x the first + `plus`. `table_of`: every value is in the `of` times table."""

    type: Literal["sum", "equal", "rule", "table_of"]
    items: tuple[str, ...] = Field(min_length=1, max_length=24)
    total: str | None = None
    total_item: str | None = None
    weights: tuple[str, ...] = ()
    times: str = "1"
    plus: str = "0"
    of: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def _check(self) -> Relation:
        if self.type == "sum" and (self.total is None) == (self.total_item is None):
            raise ValueError("a sum has a total or a total_item")
        if self.type == "rule" and len(self.items) != 2:
            raise ValueError("a rule relates two items")
        if self.type == "table_of" and self.of is None:
            raise ValueError("table_of needs of")
        if self.weights and len(self.weights) != len(self.items):
            raise ValueError("one weight per item")
        for text in (self.total, self.times, self.plus, *self.weights):
            if text is not None:
                _rational(text)
        return self

    @property
    def ids(self) -> tuple[str, ...]:
        return (*self.items, *((self.total_item,) if self.total_item else ()))

    def holds(self, values: Mapping[str, Fraction]) -> bool:
        if any(i not in values for i in self.ids):
            return False
        found = [values[i] for i in self.items]
        if self.type == "sum":
            weights = [_rational(w) for w in self.weights] or [Fraction(1)] * len(found)
            total = values[self.total_item] if self.total_item else _rational(cast("str", self.total))
            return sum((w * v for w, v in zip(weights, found, strict=True)), Fraction(0)) == total
        if self.type == "equal":
            return len({*found, *((_rational(self.total),) if self.total is not None else ())}) == 1
        if self.type == "rule":
            return found[1] == _rational(self.times) * found[0] + _rational(self.plus)
        return all(v.denominator == 1 and v.numerator % cast("int", self.of) == 0 for v in found)


class OpenList(_Frozen):
    """Entries the pupil adds, each checked by rule, at least `min` of them.

    `steps`: each is the next term from `start`, taking `steps` in turn. `pairs`: each is a pair of quantities that
    makes `total` `unit`, none repeated or already printed."""

    rule: Literal["steps", "pairs"]
    min: int = Field(default=1, ge=1, le=20)
    start: str | None = None
    steps: tuple[str, ...] = ()
    total: str | None = None
    dimension: Dimension | None = None
    unit: str | None = None
    printed: tuple[tuple[str, str], ...] = ()
    label: str | None = None

    @model_validator(mode="after")
    def _check(self) -> OpenList:
        if self.rule == "steps":
            if self.start is None or not self.steps:
                raise ValueError("steps needs start and steps")
            for text in (self.start, *self.steps):
                _rational(text)
        elif self.total is None or self.dimension is None or self.unit not in UNITS[self.dimension]:
            raise ValueError("pairs needs total, dimension and unit")
        elif _rational(self.total) <= 0:
            raise ValueError("pairs needs a positive total")
        for text in (t for pair in self.printed for t in pair):
            try:
                parse_quantity(text, words=True)
            except Bad:
                raise ValueError(f"{text!r} is not a quantity") from None
        return self


class ValueEntryParams(_Frozen):
    prompt: str = Field(min_length=1)
    items: tuple[Item, ...] = Field(default=(), max_length=24)
    relations: tuple[Relation, ...] = ()
    open_list: OpenList | None = None
    art: Art | None = None
    # The "no number" key shows on every number field or none, so it cannot point at one of them.
    none_key: bool = False

    @model_validator(mode="after")
    def _check(self) -> ValueEntryParams:
        ids = [i.id for i in self.items]
        if not ids and self.open_list is None:
            raise ValueError("a screen needs an item or an open list")
        if len(set(ids)) != len(ids) or "open_list" in ids:
            raise ValueError("item ids are unique, and open_list is reserved")
        related = {i for r in self.relations for i in r.ids}
        if related - set(ids):
            raise ValueError("a relation names an unknown item")
        for item in self.items:
            if item.id in related and item.kind not in _NUMERIC:
                raise ValueError(f"item {item.id}: relations are over numbers, fractions and quantities")
            if item.free and item.id not in related:
                raise ValueError(f"item {item.id}: a free item belongs to a relation")
        # The stated answers must themselves pass, in the unit and form asked.
        _, results = _judge_all(self, example_value_entry(self))
        wrong = [f"{i} ({r.reason})" for i, r in results if r.reason is not None]
        if wrong:
            raise ValueError("the stated answers do not pass: " + ", ".join(wrong))
        return self


# ---------------------------------------------------------------- reading a field


@dataclass(frozen=True)
class _Result:
    score: float
    reason: str | None = None
    value: Fraction | None = None


_RIGHT = 1.0


def _form_ok(form: Form, n: Number) -> bool:
    if form == "decimal":
        return n.style == "decimal"
    if form == "as_percent_of_unit":
        return n.style == "percent"
    if n.style == "percent":
        return False
    if form == "fraction":
        return n.style != "decimal"
    whole_number = n.style == "decimal" and n.value.denominator == 1
    if form == "lowest":
        if whole_number:
            return True
        return (
            n.num is not None
            and n.den is not None
            and math.gcd(n.num, n.den) == 1
            and (n.whole is None or n.num < n.den)
        )
    if form == "mixed":
        if whole_number:
            return True
        if n.num is None or n.den is None or n.num >= n.den:
            return False
        return n.whole is not None if abs(n.value) > 1 else True
    return True


def _text_of(entry: Mapping[str, object]) -> str:
    """The typed text of a field, `value` and `unit` chips joined; empty if nothing was typed."""
    raw = entry.get("text", entry.get("value"))
    text = "" if raw is None else tidy(raw)
    unit = entry.get("unit")
    if unit is not None and text:
        _, name = unit_name(unit)
        if name != "£":
            text = f"{text} {name}"
        elif not text.lstrip("- ").startswith("£"):
            text = f"-£{text[1:].lstrip()}" if text.startswith("-") else f"£{text}"
    return text.strip()


def _boxed(entry: Mapping[str, object]) -> bool:
    return any(entry.get(k) not in (None, "") for k in ("whole", "num", "den"))


def _number(item: Item, entry: Mapping[str, object]) -> Number:
    if _boxed(entry):
        return parse_boxes(entry)
    text = _text_of(entry)
    if not text:
        raise Bad("incomplete")
    return parse_number(text, words=item.words, tails=(item.of,) if item.of else ())


def _quantity(item: Item, entry: Mapping[str, object]) -> tuple[Quantity, tuple[Number, ...]]:
    """The quantity typed, in the smallest unit; a bare number counts only where the unit is printed."""
    dimension = cast("Dimension", item.dimension)
    tails = (item.of,) if item.of else ()
    if _boxed(entry):
        boxes = parse_boxes(entry)
        unit = entry.get("unit")
        if unit is None and item.unit_entry != "fixed":
            raise Bad("missing_unit")
        found, name = unit_name(unit) if unit is not None else (dimension, cast("str", item.unit))
        if found != dimension:
            raise Bad("wrong_unit")
        return Quantity(boxes.value * UNITS[dimension][name], dimension, ((*boxes.written(), name),)), (boxes,)
    text = _text_of(entry)
    if not text:
        raise Bad("incomplete")
    try:
        typed = parse_quantity(text, words=item.words, tails=tails)
    except Bad as bad:
        if bad.reason != "missing_unit" or item.unit_entry != "fixed":
            raise
        bare = parse_number(text, words=item.words, tails=tails)
        unit = cast("str", item.unit)
        return Quantity(bare.value * UNITS[dimension][unit], dimension, ((*bare.written(), unit),)), (bare,)
    if typed.dimension != dimension:
        raise Bad("wrong_unit")
    return typed, typed.numbers


def _value_fault(item: Item, value: Fraction) -> str | None:
    """Whether a value (in the item's unit) is one the item takes."""
    if item.free:
        ok = True
    elif item.any_of:
        ok = value in {_rational(a) for a in item.any_of}
    elif item.between or item.approx:
        ok = True  # the range below decides
    else:
        off = abs(value - _rational(cast("str", item.answer)))
        ok = off <= _rational(item.tolerance or "0")
    for bounds in (item.between, item.approx):
        ok = ok and (bounds is None or bounds.holds(value))
    return None if ok else "wrong_value"


def _numeric(item: Item, entry: Mapping[str, object]) -> _Result:
    if item.kind == "quantity":
        typed, numbers = _quantity(item, entry)
        value = typed.value / UNITS[cast("str", item.dimension)][cast("str", item.unit)]
        if item.given is not None and typed.written == parse_quantity(item.given, words=True).written:
            return _Result(0.0, "wrong_form", value)
        fault = _value_fault(item, value)
    else:
        number = _number(item, entry)
        value, numbers = number.value, (number,)
        fault = _value_fault(item, value)
        if (
            fault is None
            and item.given is not None
            and number.written() == parse_number(item.given, words=True).written()
        ):
            fault = "wrong_form"
    if fault is None and not all(_form_ok(item.form, n) for n in numbers):
        fault = "wrong_form"
    return _Result(0.0 if fault else _RIGHT, fault, value)


def _member(item: Item, raw: object) -> object:
    """A set member as something equal to any other way of writing it."""
    if item.element == "group":
        labels = as_list(raw, MAX_MEMBERS) if not isinstance(raw, (str, tuple)) else None
        if isinstance(raw, tuple):
            labels = list(cast("tuple[object, ...]", raw))
        if isinstance(raw, str):
            labels = [t for t in re.split(r"[ ,]+", tidy(raw)) if t]
        if not labels:
            raise Bad
        names = [tidy(x).upper() for x in labels]
        if len(set(names)) != len(names) or not all(names):
            raise Bad
        return frozenset(names)
    if item.element == "sequence":
        tokens = [t for t in re.split(r"[ ,]+", tidy(raw)) if t]
        # "231" is 2 3 1 where the things ordered are single digits.
        if len(tokens) == 1 and isinstance(item.answer, tuple) and all(len(str(t)) == 1 for t in _tokens(item)):
            tokens = list(tokens[0])
        if not tokens:
            raise Bad
        return tuple(t.upper() for t in tokens)
    if item.element == "digits":
        text = tidy(raw)
        if not re.fullmatch(r"[0-9]+|[0-9]{1,3}(?: [0-9]{3})+", text):
            raise Bad
        return text.replace(" ", "")
    return parse_number(raw).value


def _tokens(item: Item) -> list[str]:
    return [t for m in cast("tuple[object, ...]", item.answer) for t in re.split(r"[ ,]+", str(m).strip())]


def _set(item: Item, entry: Mapping[str, object]) -> _Result:
    want = {_member(item, m) for m in cast("tuple[object, ...]", item.answer)}
    raw = as_list(entry.get("members", []), MAX_MEMBERS * 2)
    if raw is None:
        raise Bad
    # Blank rows in the list are not answers.
    raw = [m for m in raw if not (isinstance(m, str) and not m.strip())]
    if entry.get("none") is True:
        if raw:
            raise Bad
        return _Result(_RIGHT) if not want else _Result(0.0, "incomplete")
    if not raw:
        raise Bad("incomplete")
    got = [_member(item, m) for m in raw]
    right = len(want & set(got))
    wrong = len(got) - right
    if not wrong and right == len(want):
        return _Result(_RIGHT)
    score = max(0.0, (right - wrong) / len(want)) if want else 0.0
    return _Result(score, "extra" if wrong else "incomplete")


def _chain(item: Item, entry: Mapping[str, object]) -> _Result:
    rows = as_list(entry.get("rows"), len(item.chain))
    if rows is None:
        raise Bad("incomplete")
    left = Counter(_rational(row[0]) for row in item.chain)
    width = len(item.chain[0])
    forms = item.forms or (item.form,) * width
    printed = [{parse_number(t).written() for t in row} for row in item.printed]
    right, reason = 0, None
    for row in rows:
        try:
            cells = as_list(row, width)
            if cells is None or len(cells) != width:
                raise Bad("incomplete")
            terms = [
                _number(item, cast("Mapping[str, object]", c) if isinstance(c, Mapping) else {"text": c}) for c in cells
            ]
            value = terms[0].value
            if any(t.value != value for t in terms) or not left[value]:
                raise Bad("wrong_value")
            written = [t.written() for t in terms]
            # The row's printed terms are found by its class.
            shown = {w for i, r in enumerate(item.chain) if printed and _rational(r[0]) == value for w in printed[i]}
            if len(set(written)) != len(written) or shown & set(written):
                raise Bad("extra")
            if not all(_form_ok(f, t) for f, t in zip(forms, terms, strict=True)):
                raise Bad("wrong_form")
            left[value] -= 1
            right += 1
        except Bad as bad:
            reason = reason or bad.reason
    if right < len(item.chain):
        reason = reason or "incomplete"
    return _Result(right / len(item.chain), reason)


def _is_empty(entry: Mapping[str, object]) -> bool:
    return not _boxed(entry) and entry.get("text") in (None, "") and entry.get("value") in (None, "")


def _attempted(item: Item, entry: Mapping[str, object]) -> bool:
    """Whether this field was answered, by what its own kind is answered with; stray keys are no evidence."""

    def said(value: object) -> bool:
        if isinstance(value, str):
            return bool(value.strip())
        if isinstance(value, list):
            return any(said(v) for v in cast("list[object]", value))
        if isinstance(value, Mapping):
            return any(said(v) for v in cast("Mapping[str, object]", value).values())
        return value is not None

    if entry.get("none") is True:
        return True
    if item.kind == "set":
        return said(entry.get("members"))
    if item.kind == "chain":
        return said(entry.get("rows"))
    return any(said(entry.get(k)) for k in ("text", "value", "whole", "num", "den"))


def _fold(text: str) -> str:
    said = " ".join(text.split()).casefold()
    return {"x": "×", "*": "×", "/": "÷"}.get(said, said)  # noqa: RUF001


def _exact(item: Item, entry: Mapping[str, object]) -> _Result:
    """The kinds with one right reading: unit, text, number_words, roman, step, expression."""
    text = _text_of({"text": entry.get("text", entry.get("value"))})
    if not text:
        raise Bad("incomplete")
    answer = cast("str", item.answer)
    ok, reason = False, "wrong_value"
    if item.kind == "text":
        ok = _fold(text) == _fold(tidy(answer))
    elif item.kind == "unit":
        ok, reason = unit_name(text) == unit_name(answer), "wrong_unit"
    elif item.kind == "number_words":
        ok = parse_number_words(text) == _rational(answer)
    elif item.kind == "roman":
        value = roman_to_int(text)
        if value is None:
            raise Bad
        ok = value == _rational(answer)
    elif item.kind == "step":
        op, number = parse_step(text)
        want_op, want = parse_step(answer)
        ok = op == want_op and number.value == want.value
    else:
        value, used = parse_expression(text)
        ok = value == _rational(answer)
        literal = not used
        if ok and ((item.not_literal and literal) or (item.expression_forms and not used & set(item.expression_forms))):
            ok, reason = False, "wrong_form"
    return _Result(_RIGHT) if ok else _Result(0.0, reason)


def _judge_item(item: Item, entry: Mapping[str, object], others_filled: bool) -> _Result:
    try:
        if item.kind == "none":
            text = tidy(entry.get("text") or entry.get("value") or "")
            if entry.get("none") is True or text == "-":
                return _Result(_RIGHT) if not _boxed(entry) else _Result(0.0, "not_a_value")
            if _is_empty(entry):
                # Left empty on purpose only once everything else has been done.
                return _Result(_RIGHT) if others_filled else _Result(0.0, "incomplete")
            return _Result(0.0, "wrong_value")
        if item.kind == "set":
            return _set(item, entry)
        if entry.get("none") is True:
            return _Result(0.0, "wrong_value")
        if item.kind == "chain":
            return _chain(item, entry)
        if item.kind in _NUMERIC:
            return _numeric(item, entry)
        return _exact(item, entry)
    except Bad as bad:
        return _Result(0.0, bad.reason)


def _open(rules: OpenList, raw: object) -> _Result:
    entries = as_list(raw if raw is not None else [], MAX_MEMBERS)
    if entries is None:
        return _Result(0.0, "not_a_value")
    try:
        if rules.rule == "steps":
            term = _rational(cast("str", rules.start))
            filled = [e for e in entries if not (isinstance(e, str) and not e.strip())]
            for n, entry in enumerate(filled):
                term += _rational(rules.steps[n % len(rules.steps)])
                if parse_number(entry).value != term:
                    return _Result(0.0, "wrong_value")
            count = len(filled)
        else:
            dimension = cast("str", rules.dimension)
            size = UNITS[dimension][cast("str", rules.unit)]
            total = _rational(cast("str", rules.total)) * size

            def pair(values: object) -> tuple[Fraction, ...]:
                both = as_list(list(cast("tuple[object, ...]", values)) if isinstance(values, tuple) else values, 2)
                if both is None or len(both) != 2:
                    raise Bad
                found = [parse_quantity(v, words=True) for v in both]
                if any(q.dimension != dimension for q in found):
                    raise Bad("wrong_unit")
                return tuple(sorted(q.value for q in found))

            seen = {pair(p) for p in rules.printed}
            for entry in entries:
                found = pair(entry)
                if sum(found) != total or found[0] < 0:
                    return _Result(0.0, "wrong_value")
                if found in seen:
                    return _Result(0.0, "extra")
                seen.add(found)
            count = len(entries)
    except Bad as bad:
        return _Result(0.0, bad.reason)
    return _Result(_RIGHT) if count >= rules.min else _Result(0.0, "incomplete")


def _judge_all(q: ValueEntryParams, response: Mapping[str, object]) -> tuple[bool, list[tuple[str, _Result]]]:
    """Whether the response has the right shape, and each item's result in order (the open list last)."""
    rows = as_list(response.get("items"), 24)
    if rows is None:
        return False, []
    entries: dict[str, Mapping[str, object]] = {}
    known = {i.id for i in q.items}
    for row in rows:
        try:
            entry = mapping(row)
        except Bad:
            return False, []
        ident = entry.get("id")
        if not isinstance(ident, str) or ident not in known or ident in entries:
            return False, []
        entries[ident] = entry
    filled = {i.id for i in q.items if _attempted(i, entries.get(i.id, {}))}
    results: list[tuple[str, _Result]] = []
    for item in q.items:
        others = known - {item.id}
        results.append((item.id, _judge_item(item, entries.get(item.id, {}), bool(others) and others <= filled)))
    values = {i: r.value for i, r in results if r.value is not None and r.reason is None}
    broken = {i for relation in q.relations if not relation.holds(values) for i in relation.ids}
    results = [(i, _Result(0.0, "wrong_value") if i in broken and r.reason is None else r) for i, r in results]
    if q.open_list:
        results.append(("open_list", _open(q.open_list, response.get("extra"))))
    return True, results


def value_entry_parts(q: ValueEntryParams, response: Mapping[str, object]) -> list[tuple[str, str | None]] | None:
    """`(item id, reason)` per item, None for a right one; None for a response of the wrong shape."""
    shaped, results = _judge_all(q, response)
    return [(i, r.reason) for i, r in results] if shaped else None


def check_value_entry(q: ValueEntryParams, response: Mapping[str, object]) -> Verdict:
    """The score is the mean over items; a set earns its right members less its wrong ones."""
    shaped, results = _judge_all(q, response)
    if not shaped:
        return BAD
    reason = next((r.reason for _, r in results if r.reason), None)
    score = sum(r.score for _, r in results) / len(results)
    return Verdict(reason is None, score, reason)


# ---------------------------------------------------------------- a correct response


def _plain(value: Fraction) -> str:
    return decimal_text(value) or f"{value.numerator}/{value.denominator}"


def _written(form: str, value: Fraction) -> list[dict[str, Any]]:
    """Ways of writing `value` that might suit `form`, most natural first."""
    num, den = abs(value.numerator), value.denominator
    sign = "-" if value < 0 else ""
    boxes: list[dict[str, Any]] = [
        {"whole": None, "num": f"{sign}{num}", "den": str(den)},
        {"whole": f"{sign}{num // den}", "num": str(num % den), "den": str(den)},
        {"whole": None, "num": f"{sign}{num * 2}", "den": str(den * 2)},
    ]
    texts: list[dict[str, Any]] = [{"text": _plain(value)}]
    percent = decimal_text(value * 100)
    if form == "as_percent_of_unit" and percent is not None:
        return [{"text": f"{percent}%"}]
    if form == "mixed" and num > den and num % den:
        return [boxes[1], *texts]
    return [*boxes, *texts] if form in ("fraction", "lowest") else [*texts, *boxes]


def _targets(item: Item) -> list[Fraction]:
    """Values an example might use: the stated ones, then a short decimal inside everything that limits the value."""
    if item.any_of:
        out = [_rational(a) for a in item.any_of]
    else:
        out = [_rational(item.answer)] if isinstance(item.answer, str) else []
    ranges = [b for b in (item.between, item.approx) if b]
    lows = [_rational(b.above) for b in ranges if b.above is not None]
    highs = [_rational(b.below) for b in ranges if b.below is not None]
    # A tolerance limits the value only where no range does, as in `_value_fault`.
    if not ranges:
        if item.tolerance is None or item.any_of or item.free:
            return out
        centre, slack = _rational(cast("str", item.answer)), _rational(item.tolerance)
        lows, highs = [centre - slack], [centre + slack]
    low, high = max(lows, default=None), min(highs, default=None)
    out += [end for end in (low, high) if end is not None]
    if low is not None and high is not None:
        out.append((low + high) / 2)
    # The coarsest decimal that fits; no typed answer holds more places than a field takes characters.
    for places in range(MAX_TEXT):
        step = Fraction(1, 10**places)
        # Just above the lower end, or with none just below the upper.
        up = (low // step + 1) * step if low is not None else None
        inside = up if up is not None else (-(-cast("Fraction", high) // step) - 1) * step
        if high is None or inside < high:
            out.append(inside)
            break
    return out


def _candidates(item: Item, value: Fraction) -> list[dict[str, Any]]:
    if item.kind != "quantity":
        return _written(item.form, value)
    units = UNITS[cast("str", item.dimension)]
    own = cast("str", item.unit)
    out: list[dict[str, Any]] = []
    for unit in (own, *(u for u in units if u != own)):
        for way in _written(item.form, value * units[own] / units[unit]):
            if "text" not in way:
                if item.style != "text":
                    out.append({**way, "unit": unit})
            elif item.unit_entry == "fixed" and unit == own:
                out.append({"value": way["text"]})
            elif item.unit_entry == "choose":
                out.append({"value": way["text"], "unit": unit})
            else:
                out.append({"text": f"£{way['text']}" if unit == "£" else f"{way['text']} {unit}"})
    return out


def _example_item(item: Item) -> dict[str, Any]:
    ident = item.id
    if item.kind == "none":
        return {"id": ident, "none": True}
    if item.kind == "set":
        answers = cast("tuple[str | tuple[str, ...], ...]", item.answer)
        members = [list(m) if isinstance(m, tuple) else m for m in answers]
        return {"id": ident, "members": members, "none": not members}
    if item.kind == "chain":
        forms = item.forms or (item.form,) * len(item.chain[0])
        # The authored term where it suits its column; rewriting it could repeat its neighbour.
        rows = [
            [
                term
                if _form_ok(form, parse_number(term))
                else next(w for w in _written(form, _rational(term)) if _form_ok(form, _number(item, w)))
                for form, term in zip(forms, row, strict=True)
            ]
            for row in item.chain
        ]
        return {"id": ident, "rows": rows}
    if item.kind == "number_words":
        return {"id": ident, "text": _say(int(_rational(cast("str", item.answer))))}
    if item.kind == "roman":
        return {"id": ident, "text": int_to_roman(int(_rational(cast("str", item.answer))))}
    if item.kind == "expression":
        value = _rational(cast("str", item.answer))
        size = _plain(abs(value))
        places = _place_terms(abs(value))
        if value < 0:  # no leading minus is read, so a negative is taken from nought
            said = [f"0 - {size}", f"0 - {size} × 1", *([f"0 U - {places}"] if places else [])]  # noqa: RUF001
        else:
            said = [f"{size} + 0", f"{size} × 1", *([places] if places else []), size]  # noqa: RUF001
        rows = [{"id": ident, "text": text} for text in said]
        return next((r for r in rows if _judge_item(item, r, False).reason is None), rows[-1])
    if item.kind not in _NUMERIC:
        return {"id": ident, "text": item.answer}
    ways = [way for value in _targets(item) for way in _candidates(item, value)]
    good = next((w for w in ways if _judge_item(item, w, False).reason is None), ways[0] if ways else {})
    return {"id": ident, **good}


def _say(n: int) -> str:
    """`n` (below a million) in English."""
    if n >= 1000:
        thousands, rest = divmod(n, 1000)
        return f"{_say(thousands)} thousand" + (f"{' and' if rest < 100 else ''} {_say(rest)}" if rest else "")
    if n >= 100:
        hundreds, rest = divmod(n, 100)
        return f"{_say(hundreds)} hundred" + (f" and {_say(rest)}" if rest else "")
    if n >= 20:
        tens, unit = divmod(n, 10)
        return TENS[tens - 2] + (f"-{SMALL[unit]}" if unit else "")
    return SMALL[n]


def _place_terms(value: Fraction) -> str | None:
    """`value` (not negative) in thousands to hundredths, "1 H 5 t"; None if it is finer than that."""
    if (value * 100).denominator != 1:
        return None
    terms: list[str] = []
    for place, size in PLACES.items():
        count = value // size
        value -= count * size
        if count:
            terms.append(f"{count} {place}")
    return " ".join(terms) or "0 U"


def example_value_entry(q: ValueEntryParams) -> dict[str, Any]:
    """A correct response, built from the stated answers."""
    out: dict[str, Any] = {"items": [_example_item(i) for i in q.items]}
    rules = q.open_list
    if rules is None:
        return out
    if rules.rule == "steps":
        term, terms = _rational(cast("str", rules.start)), list[str]()
        for n in range(rules.min):
            term += _rational(rules.steps[n % len(rules.steps)])
            terms.append(_plain(term))
        out["extra"] = terms
    else:
        total, unit = _rational(cast("str", rules.total)), cast("str", rules.unit)
        said: Callable[[Fraction], str] = lambda v: f"£{_plain(v)}" if unit == "£" else f"{_plain(v)} {unit}"  # noqa: E731
        size = UNITS[cast("str", rules.dimension)]
        seen = {tuple(sorted(parse_quantity(v, words=True).value / size[unit] for v in p)) for p in rules.printed}
        pairs: list[list[str]] = []
        n = 1
        while len(pairs) < rules.min:
            # Halving steps through ever finer parts of the total, so printed pairs can be passed over.
            first = total * Fraction(2 * n - 1, 2 ** (n.bit_length() + 1))
            if tuple(sorted((first, total - first))) not in seen:
                pairs.append([said(first), said(total - first)])
                seen.add(tuple(sorted((first, total - first))))
            n += 1
        out["extra"] = pairs
    return out


# ---------------------------------------------------------------- what the browser is sent


def _field(q: ValueEntryParams, item: Item) -> dict[str, Any]:
    """Only what is needed to draw the field: a number, a fraction and "no number" all look alike."""
    public = "number" if item.kind in ("number", "fraction", "none") else item.kind
    out: dict[str, Any] = {"id": item.id, "kind": public}
    if item.label:
        out["label"] = item.label
    if item.art:
        out["art"] = item.art.shown()
    if item.kind == "set":
        out |= {"input": "groups" if item.element == "group" else "list", "element": item.element}
    elif item.kind == "chain":
        forms = item.forms or (item.form,) * len(item.chain[0])
        columns = [
            {"input": "mixed" if f == "mixed" else "fraction" if f in ("fraction", "lowest") else "text"} for f in forms
        ]
        out |= {"input": "chain", "rows": len(item.chain), "columns": columns}
    else:
        out["input"] = "text" if item.kind == "none" else item.style
    if item.kind == "quantity":
        out["unit_entry"] = item.unit_entry
        if item.unit_entry == "choose":
            out["units"] = list(UNITS[cast("str", item.dimension)])
        elif item.unit_entry == "fixed":
            out["unit"] = item.unit
    if public == "number" and (q.none_key or any(i.kind == "none" for i in q.items)):
        out["none_key"] = True
    return out


# ---------------------------------------------------------------- generator


def _made(rng: random.Random, kind: str | None) -> ValueEntryParams:
    kind = kind or rng.choice(("number", "fraction", "quantity", "set", "number_words", "roman", "step"))
    n = rng.randint(2, 98)
    item: dict[str, Any] = {"id": "a", "kind": kind}
    if kind == "number":
        item |= {"answer": _plain(Fraction(n + 100, 10)), "form": "decimal"}
        prompt = f"Write {n + 100} tenths as a decimal."
    elif kind == "fraction":
        parts = rng.randint(3, 12)
        top = rng.randint(1, parts - 1)
        item |= {"answer": f"{top}/{parts}", "words": True}
        prompt = f"A bar has {parts} equal parts and {top} are shaded. What part is shaded?"
    elif kind == "quantity":
        item |= {"answer": str(n), "unit": "cm", "dimension": "length"}
        prompt = f"Write the length of {n * 10} mm another way."
        item |= {"form": "not_given", "given": f"{n * 10} mm"}
    elif kind == "set":
        number = rng.choice((12, 16, 18, 20, 24, 28, 30, 36))
        item["answer"] = [str(d) for d in range(1, number + 1) if number % d == 0]
        prompt = f"List the whole numbers that divide {number} exactly."
    elif kind == "chain":
        parts = rng.randint(2, 9)
        item |= {"chain": [[f"1/{parts}", f"2/{2 * parts}"]], "forms": ["fraction", "fraction"]}
        prompt = f"Write two fractions equal to 3/{3 * parts}."
        item["printed"] = [[f"3/{3 * parts}"]]
    elif kind == "none":
        prompt = f"Which number makes this true? ? ÷ 0 = {n}"
    elif kind == "unit":
        item["answer"] = "cm"
        prompt = f"Write the missing unit: {100 + n} cm = 1 m {n} ..."
    elif kind == "text":
        item["answer"] = rng.choice(("+", "-", "×"))  # noqa: RUF001
        prompt = f"Which sign makes this true? {n} ? {n if item['answer'] != '+' else 1} = " + str(
            {"+": n + 1, "-": 0, "×": n * n}[cast("str", item["answer"])]  # noqa: RUF001
        )
    elif kind == "number_words":
        item["answer"] = str(n)
        prompt = f"Write {n} in words."
    elif kind == "roman":
        item["answer"] = str(n)
        prompt = f"Write {n} as a Roman numeral."
    elif kind == "step":
        item["answer"] = f"+{n}"
        prompt = f"Write the rule with its sign: 0, {n}, {2 * n}, {3 * n}"
    else:
        item |= {"answer": str(n + 100), "not_literal": True}
        prompt = f"Write {n + 100} another way."
    return ValueEntryParams.model_validate({"prompt": prompt, "items": [item]})


class ValueEntryGeneratorParams(PooledParams, _Frozen):
    kind: Kind | None = None
    spec: ValueEntryParams | None = None


class ValueEntryGenerator(PictureFamily[ValueEntryParams]):
    """Native generator for `strata.maths.value_entry@1`."""

    ref = "strata.maths.value_entry"
    question_model = ValueEntryParams
    params_model = ValueEntryGeneratorParams

    def question(self, params: BaseModel, rng: random.Random) -> ValueEntryParams:
        p = cast("ValueEntryGeneratorParams", params)
        return p.spec or _made(rng, p.kind)

    def stimulus(self, q: ValueEntryParams, rng: random.Random) -> dict[str, Any]:
        del rng
        out: dict[str, Any] = {"kind": "value_entry", "prompt": q.prompt, "items": [_field(q, i) for i in q.items]}
        if q.art:
            out["art"] = q.art.shown()
        if q.open_list:
            rules = q.open_list
            listed: dict[str, Any] = {"input": "numbers" if rules.rule == "steps" else "pairs"}
            if rules.label:
                listed["label"] = rules.label
            out["open_list"] = listed
        return out

    def expected_cardinality(self, params: BaseModel, data: BaseModel, step: Step) -> int | None:
        """An authored screen is the same for every seed, so the sweep must not ask it for variety."""
        del data, step
        return 1 if cast("ValueEntryGeneratorParams", params).spec else None

    def example(self, q: ValueEntryParams) -> dict[str, Any]:
        return example_value_entry(q)

    def judge(self, q: ValueEntryParams, response: Mapping[str, object]) -> Verdict:
        return check_value_entry(q, response)

    def traps(self, q: ValueEntryParams) -> list[tuple[dict[str, Any], str]]:
        # Every field left out: nothing done. (A lone "no number" item is incomplete too.)
        if q.open_list is None or q.items:
            return [({"items": []}, "incomplete")]
        return [({"items": [], "extra": []}, "incomplete")]
