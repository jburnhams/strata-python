"""`strata.maths.diagram_entry@1` (MEP diagram-entry spec): typed answers placed where the gaps are on a drawn table,
picture or factor tree, each marked in its place.

One screen is a `table`, a `scene` of boxes over a drawing, or a `tree`. `answers` says what each box takes, `links`
judge boxes together (a magic square, two numbers making 14, swappable circles), and scenes may add marks on a scale
and arrows the pupil draws. Nothing sent to the browser says what an answer is, links boxes, shows how many digits or
set members an answer has, or which cell takes a dash."""

from __future__ import annotations

import random
import re
from collections import Counter
from collections.abc import Mapping
from fractions import Fraction
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, model_validator

from strata_python.exercises import Verdict
from strata_python.maths._parts import Part, verdict
from strata_python.maths._picture_family import BAD, PictureFamily, as_list
from strata_python.maths._value_parse import (
    Bad,
    Number,
    mapping,
    parse_boxes,
    parse_number,
    parse_step,
    tidy,
)
from strata_python.maths.value_entry import Art
from strata_python.templates.model import Step
from strata_python.templates.pool import PooledParams

__all__ = [
    "Answer",
    "Box",
    "DiagramEntryGenerator",
    "DiagramEntryGeneratorParams",
    "DiagramEntryParams",
    "Link",
    "check_diagram_entry",
    "diagram_entry_parts",
    "example_diagram_entry",
]

Layout = Literal["table", "scene", "tree"]
Type = Literal["int", "decimal", "fraction", "op", "sign", "word", "digit", "dash", "set", "choice"]
Relation = Literal[
    "sum", "product", "greater", "less", "multiple", "times", "equal", "distinct", "compare", "any_of", "any_order"
]
MAX_BLANKS = 80
MAX_SCENE_BOXES = 30
MAX_MEMBERS = 40
_NUMERIC = ("int", "decimal", "fraction", "digit")
_SIGNS = ("+", "-", "×", "÷", "<", ">", "=")  # noqa: RUF001
# Never starting as a number does: a link term that does is a printed number.
_ID = r"^[A-Za-z_][A-Za-z0-9_-]{0,23}$"

Value = Fraction | str | tuple[object, ...]


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


# ---------------------------------------------------------------- reading a box


def _number(raw: object) -> Number:
    """Typed text or the stacked boxes `{whole, num, den}`."""
    if isinstance(raw, Mapping):
        return parse_boxes(mapping(cast("object", raw)))
    return parse_number(raw)


def _word(text: object) -> str:
    """ "north east", "North-East" and "northeast" are one word."""
    return re.sub(r"[\s-]+", "", tidy(text)).casefold()


def _sign(text: object) -> str:
    said = tidy(text)
    found = {"x": "×", "X": "×", "*": "×", "/": "÷"}.get(said, said)  # noqa: RUF001
    if found not in _SIGNS:
        raise Bad
    return found


class Answer(_Frozen):
    """What a box takes. Server only.

    `value` is the book's answer, or one solution where `free` leaves the box to its links. A `digit` value of "" is a
    leading (or trailing) column, right when left empty or 0. `accept` lists other answers (words, operations, signs).
    `exact` holds a fraction to the numerator and denominator written."""

    type: Type = "int"
    value: str | tuple[str, ...] | None = None
    accept: tuple[str, ...] = Field(default=(), max_length=20)
    exact: bool = False
    free: bool = False

    @model_validator(mode="after")
    def _check(self) -> Answer:
        if self.type == "dash":
            if self.value not in (None, "-"):
                raise ValueError("a dash has no other value")
            return self
        if self.type == "set":
            if not isinstance(self.value, tuple) or not self.value or len(self.value) > MAX_MEMBERS:
                raise ValueError(f"a set's value is a list of 1 to {MAX_MEMBERS}")
        elif not isinstance(self.value, str):
            raise ValueError(f"a {self.type} needs a value")
        if self.free and self.type not in _NUMERIC and self.type not in ("sign", "word"):
            raise ValueError(f"a {self.type} cannot be free")
        if self.skipped:
            return self
        texts = (list(self.value),) if isinstance(self.value, tuple) else (self.value or "", *self.accept)
        for text in texts:
            try:
                self.read(text)
            except Bad:
                raise ValueError(f"{text!r} does not read as a {self.type}") from None
        return self

    @property
    def skipped(self) -> bool:
        return self.type == "digit" and self.value == ""

    def read(self, raw: object) -> Value:
        """What was typed, as something equal to every other way of writing it; `Bad` if it is not one."""
        if self.type in _NUMERIC:
            if self.type == "digit" and not (isinstance(raw, str) and re.fullmatch("[0-9]", tidy(raw))):
                raise Bad
            number = _number(raw)
            if number.style == "percent":
                raise Bad("wrong_form")
            if self.type in ("int", "decimal") and number.style != "decimal":
                raise Bad("wrong_form")
            if self.type == "int" and number.value.denominator != 1:
                raise Bad("wrong_value")
            if self.type == "fraction" and number.style == "decimal" and number.value.denominator != 1:
                raise Bad("wrong_form")
            return number.value
        if self.type == "word" or self.type == "choice":
            said = _word(raw)
            if not said:
                raise Bad
            return said
        if self.type == "sign":
            return _sign(raw)
        if self.type == "op":
            op, number = parse_step(raw)
            return (op, number.value)
        if self.type == "dash":
            if tidy(raw) != "-":
                raise Bad("wrong_value")
            return "-"
        members = as_list(raw, MAX_MEMBERS * 2)
        if members is None:
            raise Bad
        found = [_member(m) for m in members if not (isinstance(m, str) and not m.strip())]
        if not found:
            raise Bad("incomplete")
        return tuple(sorted(found, key=str))

    def judge(self, raw: object) -> tuple[str | None, Value | None]:
        """`(reason, value read)`. A free box is only read; its links judge it."""
        if _blank(raw):
            return ("empty", None)
        try:
            value = self.read(raw)
            if self.free or self.type == "dash":
                return (None, value)
            if self.type == "set":
                want = Counter(_member(m) for m in cast("tuple[str, ...]", self.value))
                got = Counter(cast("tuple[object, ...]", value))
                return (None if want == got else "extra" if got - want else "incomplete", value)
            good = [self.read(t) for t in (cast("str", self.value), *self.accept)]
            if value not in good:
                return ("wrong_value", value)
            if self.exact and self.type == "fraction":
                typed, stated = _number(raw), _number(self.value)
                if (typed.whole, typed.num, typed.den) != (stated.whole, stated.num, stated.den):
                    return ("wrong_form", value)
            return (None, value)
        except Bad as bad:
            return (bad.reason, None)


def _member(raw: object) -> object:
    try:
        return parse_number(raw).value
    except Bad:
        return _word(raw)


def _blank(raw: object, depth: int = 0) -> bool:
    """Nothing typed. No answer nests past a list of boxes, and a deeper one is something typed (and unreadable)."""
    if raw is None:
        return True
    if isinstance(raw, str):
        return not raw.strip()
    if depth < 3 and isinstance(raw, Mapping):
        return all(_blank(v, depth + 1) for v in cast("Mapping[str, object]", raw).values())
    if depth < 3 and isinstance(raw, list):
        return all(_blank(v, depth + 1) for v in cast("list[object]", raw))
    return False


# ---------------------------------------------------------------- what is on the screen


class Head(_Frozen):
    """A row or column heading: words, a drawing, or both."""

    label: str | None = None
    art: Art | None = None


class Cell(_Frozen):
    """A table cell: printed `given` text, or the box `id`."""

    given: str | None = None
    id: str | None = Field(default=None, pattern=_ID)

    @model_validator(mode="before")
    @classmethod
    def _text(cls, data: object) -> object:
        return {"given": data} if isinstance(data, str) else data

    @model_validator(mode="after")
    def _one(self) -> Cell:
        if (self.given is None) == (self.id is None):
            raise ValueError("a cell is printed or a box")
        return self


class Table(_Frozen):
    cols: tuple[Head, ...] = Field(default=(), max_length=24)
    rows: tuple[Head, ...] = Field(default=(), max_length=30)
    cells: tuple[tuple[Cell | None, ...], ...] = Field(min_length=1, max_length=30)

    @model_validator(mode="after")
    def _shape(self) -> Table:
        widths = {len(r) for r in self.cells}
        if len(widths) != 1 or not 1 <= next(iter(widths)) <= 24:
            raise ValueError("rows have the same number of cells, 1 to 24")
        if self.cols and len(self.cols) != next(iter(widths)):
            raise ValueError("one heading per column")
        if self.rows and len(self.rows) != len(self.cells):
            raise ValueError("one heading per row")
        return self


class Box(_Frozen):
    """A box placed on a scene (or listed below any layout, without `at`), or a printed `given` shape."""

    id: str = Field(pattern=_ID)
    at: tuple[float, float] | None = None
    w: float | None = Field(default=None, gt=0)
    shape: Literal["square", "circle", "hexagon", "leaf"] = "square"
    label: str | None = None
    given: str | None = None


class Edge(_Frozen):
    """A printed line or arrow between two boxes; `label` is printed text or a box id drawn on it."""

    frm: str = Field(alias="from")
    to: str
    label: str | None = None
    arrow: bool = True


class Node(_Frozen):
    """A factor-tree node. With no `value` it is a box."""

    node: str = Field(pattern=_ID)
    parent: str | None = None
    value: int | None = Field(default=None, ge=2, le=10**9)


class Mark(_Frozen):
    """A level the pupil marks on a scale, right within half a division `step`."""

    id: str = Field(pattern=_ID)
    min: float
    max: float
    step: float = Field(gt=0)
    value: float
    at: tuple[float, float] | None = None
    label: str | None = None

    @model_validator(mode="after")
    def _within(self) -> Mark:
        if not self.min <= self.value <= self.max:
            raise ValueError("a mark's value is on its scale")
        return self


class ArrowRule(_Frozen):
    """Draw every arrow a -> b among `boxes` where b is a multiple of a (or `factor` x a), printed ones aside."""

    relation: Literal["multiple", "times"]
    boxes: tuple[str, ...] = Field(min_length=2, max_length=12)
    factor: str | None = None

    @model_validator(mode="after")
    def _check(self) -> ArrowRule:
        if (self.relation == "times") != (self.factor is not None):
            raise ValueError("factor goes with times")
        if self.factor is not None:
            _literal(self.factor)
        return self


def _literal(text: str) -> Fraction:
    try:
        return parse_number(text).value
    except Bad:
        raise ValueError(f"{text!r} is not a number") from None


def _is_literal(term: str) -> bool:
    return term[:1].isdigit() or term[:1] == "-"


class Link(_Frozen):
    """Boxes judged together. A term in `boxes` or `total` starting with a digit or "-" is a printed number.

    `sum`/`product`: the boxes make `total`. `greater`/`less`: the first against the second. `multiple`: the second is
    a multiple of the first. `times`: the second is `factor` x the first. `equal`: all the same. `distinct`: no value
    twice, and with `values`, only those. `compare`: [a, sign box, b]. `any_of`: the boxes, in order, hold one of
    `sets`. `any_order`: the `groups` of boxes hold the stated rows, in any order."""

    relation: Relation
    boxes: tuple[str, ...] = Field(default=(), max_length=MAX_BLANKS)
    total: str | None = None
    factor: str | None = None
    values: tuple[str, ...] = ()
    sets: tuple[tuple[str, ...], ...] = Field(default=(), max_length=50)
    groups: tuple[tuple[str, ...], ...] = Field(default=(), max_length=30)

    @model_validator(mode="after")
    def _check(self) -> Link:
        kind, n = self.relation, len(self.boxes)
        if kind == "any_order":
            if len(self.groups) < 2 or len({len(g) for g in self.groups}) != 1 or not self.groups[0] or n:
                raise ValueError("any_order takes two or more groups of the same size")
        elif kind in ("greater", "less", "multiple", "times") and n != 2:
            raise ValueError(f"{kind} relates two boxes")
        elif kind == "compare" and n != 3:
            raise ValueError("compare is [a, sign, b]")
        elif n < 1:
            raise ValueError(f"{kind} needs boxes")
        if (kind in ("sum", "product")) != (self.total is not None):
            raise ValueError("sum and product take a total")
        if (kind == "times") != (self.factor is not None):
            raise ValueError("times takes a factor")
        if kind == "any_of" and (not self.sets or any(len(s) != n for s in self.sets)):
            raise ValueError("any_of takes value sets as long as boxes")
        literals = (t for t in (*self.boxes, self.total) if t and _is_literal(t))
        for text in (self.factor, *self.values, *literals):
            if text is not None:
                _literal(text)
        return self

    @property
    def ids(self) -> tuple[str, ...]:
        terms = (*self.boxes, *(t for g in self.groups for t in g), *((self.total,) if self.total else ()))
        return tuple(t for t in terms if not _is_literal(t))


class DiagramEntryParams(_Frozen):
    prompt: str = Field(min_length=1)
    layout: Layout
    table: Table | None = None
    boxes: tuple[Box, ...] = Field(default=(), max_length=40)
    edges: tuple[Edge, ...] = Field(default=(), max_length=60)
    size: tuple[float, float] | None = None
    art: Art | None = None
    tree: tuple[Node, ...] = Field(default=(), max_length=60)
    primes: bool = False  # every leaf of the finished tree must be prime
    split: bool = False  # the pupil may give a leaf two children
    answers: dict[str, Answer] = Field(default_factory=dict[str, Answer])
    links: tuple[Link, ...] = Field(default=(), max_length=60)
    marks: tuple[Mark, ...] = Field(default=(), max_length=10)
    draw_arrows: tuple[tuple[str, str], ...] = Field(default=(), max_length=30)
    arrow_rule: ArrowRule | None = None
    words: tuple[str, ...] = Field(default=(), max_length=30)  # word keys shown under every word box
    choices: tuple[str, ...] = Field(default=(), max_length=10)

    @property
    def cell_ids(self) -> list[str]:
        cells = (c for r in self.table.cells for c in r if c) if self.table else ()
        return [c.id for c in cells if c.id]

    @property
    def node_ids(self) -> list[str]:
        return [n.node for n in self.tree if n.value is None]

    @property
    def blank_ids(self) -> list[str]:
        """Every box to fill, in reading order."""
        return [*self.cell_ids, *self.node_ids, *(b.id for b in self.boxes if b.given is None)]

    @property
    def box_ids(self) -> set[str]:
        return {*self.blank_ids, *(b.id for b in self.boxes), *(n.node for n in self.tree)}

    @model_validator(mode="after")
    def _check(self) -> DiagramEntryParams:
        if (self.layout == "table") != (self.table is not None):
            raise ValueError("a table layout has a table")
        if (self.layout == "tree") != bool(self.tree):
            raise ValueError("a tree layout has a tree")
        ids = [*self.cell_ids, *(b.id for b in self.boxes), *(n.node for n in self.tree)]
        ids += [m.id for m in self.marks]
        if len(set(ids)) != len(ids):
            raise ValueError("box ids are unique")
        blanks = self.blank_ids
        if len(blanks) > MAX_BLANKS:
            raise ValueError(f"at most {MAX_BLANKS} blanks: split the screen")
        if self.layout == "scene" and len(self.boxes) > MAX_SCENE_BOXES:
            raise ValueError(f"at most {MAX_SCENE_BOXES} boxes on a scene")
        if set(self.answers) != set(blanks):
            raise ValueError(f"one answer per box: {sorted(set(self.answers) ^ set(blanks))}")
        if not blanks and not self.marks and not self.draw_arrows and not self.arrow_rule:
            raise ValueError("a screen needs something to fill")
        known = self.box_ids
        arrowed = [i for pair in self.draw_arrows for i in pair]
        arrowed += list(self.arrow_rule.boxes) if self.arrow_rule else []
        arrowed += [i for e in self.edges for i in (e.frm, e.to)]
        unknown = {i for link in self.links for i in link.ids} | set(arrowed)
        if unknown - known:
            raise ValueError(f"unknown box: {sorted(unknown - known)}")
        linked = {i for link in self.links for i in link.ids}
        for ident, answer in self.answers.items():
            if answer.free and ident not in linked:
                raise ValueError(f"{ident}: a free box belongs to a link")
            if answer.type == "choice" and not (
                self.choices and _word(answer.value) in {_word(c) for c in self.choices}
            ):
                raise ValueError(f"{ident}: a choice is one of choices")
        for link in self.links:
            self._check_sets(link)
        if self.tree:
            self._check_tree()
        # The stated answers must themselves pass.
        parts = _judge(self, example_diagram_entry(self))
        wrong = [f"{i} ({r})" for i, r in parts or [("response", "malformed")] if r is not None]
        if wrong or not parts:
            raise ValueError("the stated answers do not pass: " + ", ".join(wrong or ["nothing is marked"]))
        return self

    def _check_sets(self, link: Link) -> None:
        """`any_of` and `any_order` compare what was typed with stated values, so each must read as its box does."""
        if link.relation not in ("any_of", "any_order"):
            return
        ids = link.boxes if link.relation == "any_of" else link.ids
        if any(i not in self.answers or self.answers[i].type in ("set", "dash") for i in ids):
            raise ValueError(f"{link.relation} is over boxes with one stated value each")
        for row in link.sets:
            for ident, text in zip(link.boxes, row, strict=True):
                try:
                    self.answers[ident].read(text)
                except Bad:
                    raise ValueError(f"{ident}: {text!r} is not a {self.answers[ident].type}") from None

    def _check_tree(self) -> None:
        seen: set[str] = set()
        for node in self.tree:
            if node.parent is not None and node.parent not in seen:
                raise ValueError(f"{node.node}: a parent comes before its children")
            seen.add(node.node)
        children = Counter(n.parent for n in self.tree if n.parent)
        if any(c != 2 for c in children.values()):
            raise ValueError("a node has two children or none")
        if any(self.answers[i].type != "int" for i in self.node_ids):
            raise ValueError("tree boxes are ints")


# ---------------------------------------------------------------- judging


def _number_of(term: str, values: Mapping[str, Value]) -> Fraction | None:
    if term not in values:
        return _literal(term) if _is_literal(term) else None
    value = values[term]
    return value if isinstance(value, Fraction) else None


def _holds(link: Link, values: Mapping[str, Value], answers: Mapping[str, Answer]) -> bool:
    kind = link.relation
    if kind == "distinct":
        found = [v for t in link.boxes if (v := values.get(t, _number_of(t, values))) is not None]
        allowed = {_literal(v) for v in link.values}
        return len(found) == len(link.boxes) == len(set(found)) and (not allowed or set(found) <= allowed)
    if kind == "compare":
        a, sign, b = link.boxes
        x, y, said = _number_of(a, values), _number_of(b, values), values.get(sign)
        if x is None or y is None:
            return False
        return said == ("<" if x < y else ">" if x > y else "=")
    if kind == "any_of":
        if not all(i in values for i in link.boxes):
            return False
        got = [values[i] for i in link.boxes]
        return any(got == [answers[i].read(t) for i, t in zip(link.boxes, row, strict=True)] for row in link.sets)
    if kind == "any_order":
        if not all(i in values for g in link.groups for i in g):
            return False
        want = Counter(tuple(answers[i].read(answers[i].value) for i in g) for g in link.groups)
        return want == Counter(tuple(values[i] for i in g) for g in link.groups)
    numbers = [_number_of(t, values) for t in link.boxes]
    if any(n is None for n in numbers):
        return False
    found = cast("list[Fraction]", numbers)
    if kind in ("sum", "product"):
        total = _number_of(cast("str", link.total), values)
        made = sum(found, Fraction(0))
        if kind == "product":
            made = Fraction(1)
            for n in found:
                made *= n
        return made == total
    if kind == "equal":
        return len(set(found)) == 1
    a, b = found
    if kind == "greater":
        return a > b
    if kind == "less":
        return a < b
    if kind == "times":
        return b == _literal(cast("str", link.factor)) * a
    return a != 0 and (b / a).denominator == 1


def _is_prime(n: int) -> bool:
    return n > 1 and all(n % d for d in range(2, int(n**0.5) + 1))


def _tree_parts(q: DiagramEntryParams, typed: Mapping[str, object], splits: Mapping[str, object]) -> list[Part] | None:
    """A factor tree is judged by rule: each pair of children multiplies to its parent, in either order."""
    value: dict[str, int | None] = {}
    reason: dict[str, str | None] = {}
    children: dict[str, list[str]] = {}

    def read(ident: str, raw: object) -> None:
        if _blank(raw):
            value[ident], reason[ident] = None, "empty"
            return
        try:
            found = Answer(type="int", value="2", free=True).read(raw)
        except Bad as bad:
            value[ident], reason[ident] = None, bad.reason
            return
        number = cast("Fraction", found)
        # A factor of 1 (or nought, or a part) builds nothing.
        ok = number.denominator == 1 and 1 < number <= 10**9
        value[ident] = int(number) if ok else None
        reason[ident] = None if ok else "wrong_value"

    for node in q.tree:
        if node.parent:
            children.setdefault(node.parent, []).append(node.node)
        if node.value is None:
            read(node.node, typed.get(node.node))
        else:
            value[node.node] = node.value
    pending = dict(splits)
    queue = [n.node for n in q.tree]
    for ident in queue:  # grows as the pupil's own nodes are added
        if ident not in pending:
            continue
        pair = as_list(pending.pop(ident), 2)
        if not q.split or ident in children or pair is None or len(pair) != 2 or len(queue) > MAX_BLANKS:
            return None
        children[ident] = [f"{ident}.0", f"{ident}.1"]
        for child, raw in zip(children[ident], pair, strict=True):
            read(child, raw)
            queue.append(child)
    if pending:
        return None
    for parent, (a, b) in children.items():
        x, y, whole = value[a], value[b], value[parent]
        if x is not None and y is not None and x * y != whole:
            for child in (a, b):
                reason[child] = reason.get(child) or "wrong_value"
    if q.primes:
        for ident in queue:
            number = value[ident]
            if ident not in children and number is not None and not _is_prime(number):
                reason[ident] = reason.get(ident) or "incomplete"
    return [(i, reason[i]) for i in queue if i in reason]


def _follows(rule: ArrowRule, printed: set[tuple[str, str]], held: Mapping[str, Value]) -> set[tuple[str, str]]:
    """The arrows the rule calls for between the numbers the boxes hold."""
    found: set[tuple[str, str]] = set()
    for a in rule.boxes:
        for b in rule.boxes:
            x, y = _number_of(a, held), _number_of(b, held)
            if a == b or x is None or y is None or x == 0 or (a, b) in printed:
                continue
            factor = y / x
            good = factor == _literal(rule.factor) if rule.factor else factor.denominator == 1 and factor != 1
            if good:
                found.add((a, b))
    return found


def _arrow_parts(q: DiagramEntryParams, raw: object, values: Mapping[str, Value]) -> list[Part] | None:
    rule = q.arrow_rule
    if not q.draw_arrows and rule is None:
        return [] if not raw else None
    pairs = as_list([] if raw is None else raw, 60)
    if pairs is None:
        return None
    known = q.box_ids
    drawn: set[tuple[str, str]] = set()
    for item in pairs:
        pair = as_list(item, 2)
        if pair is None or len(pair) != 2 or not all(isinstance(i, str) and i in known for i in pair):
            return None
        a, b = cast("list[str]", pair)
        drawn.add((a, b))
    printed = {(e.frm, e.to) for e in q.edges if e.arrow}
    drawn -= printed
    if rule is None:
        want, true = set(q.draw_arrows), drawn & set(q.draw_arrows)
        missing = len(want - drawn)
    else:
        want = _follows(rule, printed, values)
        true = drawn & want
        # An unfilled box leaves arrows nobody can name yet.
        missing = len(want - drawn) or int(any(i not in values for i in rule.boxes))
    # A missing arrow is not named: its ends are the answer, and feedback passes these ids on.
    out: list[Part] = [(f"arrow:{a}>{b}", None) for a, b in sorted(true)]
    out += [(f"arrow:missing{n}", "incomplete") for n in range(missing)]
    return out + [(f"arrow:{a}>{b}", "extra") for a, b in sorted(drawn - want)]


def _values(q: DiagramEntryParams, typed: Mapping[str, object]) -> dict[str, Value]:
    """What each box holds, printed or typed, leaving out what cannot be read."""
    values: dict[str, Value] = {}
    cells = [(b.id, b.given) for b in q.boxes if b.given is not None]
    cells += [(n.node, str(n.value)) for n in q.tree if n.value is not None]
    for ident, given in cells:
        try:
            values[ident] = parse_number(given).value
        except Bad:
            values[ident] = _word(given)
    for ident, answer in q.answers.items():
        try:
            if not _blank(typed.get(ident)):
                values[ident] = answer.read(typed[ident])
        except Bad:
            pass
    return values


def _judge(q: DiagramEntryParams, response: Mapping[str, object]) -> list[Part] | None:
    """Parts in reading order, or None for a response of the wrong shape."""
    if set(response) - {"values", "marks", "arrows", "splits"}:
        return None
    try:
        typed = mapping(response.get("values", {}))
        marked = mapping(response.get("marks", {}))
        splits = mapping(response.get("splits", {}))
    except Bad:
        return None
    blanks = q.blank_ids
    if set(typed) - set(blanks) or set(marked) - {m.id for m in q.marks} or (splits and not q.tree):
        return None
    reasons: dict[str, str | None] = {}
    skipped: set[str] = set()
    for ident in blanks:
        answer = q.answers[ident]
        if answer.skipped:
            # A leading column is judged only when something other than 0 is put in it.
            raw = typed.get(ident)
            if _blank(raw) or raw == "0":
                skipped.add(ident)
            else:
                reasons[ident] = "wrong_value"
        elif ident not in q.node_ids:
            reasons[ident] = answer.judge(typed.get(ident))[0]
    tree: list[Part] = []
    if q.tree:
        found = _tree_parts(q, typed, splits)
        if found is None:
            return None
        tree = found
        reasons |= dict(found)
    values = _values(q, typed)
    values |= {i: Fraction(0) for i in skipped if q.answers[i].type == "digit"}
    for link in q.links:
        if not _holds(link, values, q.answers):
            for ident in link.ids:
                if ident in reasons and reasons[ident] is None:
                    reasons[ident] = "wrong_value"
    parts: list[Part] = [(i, reasons[i]) for i, _ in tree]
    parts += [(i, reasons[i]) for i in blanks if i in reasons and i not in q.node_ids]
    for mark in q.marks:
        raw = marked.get(mark.id)
        if raw is None:
            parts.append((mark.id, "empty"))
        elif isinstance(raw, bool) or not isinstance(raw, (int, float)):
            parts.append((mark.id, "not_a_value"))
        elif not mark.min - mark.step <= raw <= mark.max + mark.step:  # before arithmetic: an int may be huge
            parts.append((mark.id, "wrong_value"))
        else:
            parts.append((mark.id, None if abs(raw - mark.value) <= mark.step / 2 + 1e-9 else "wrong_value"))
    arrows = _arrow_parts(q, response.get("arrows"), values)
    return None if arrows is None else parts + arrows


def diagram_entry_parts(q: DiagramEntryParams, response: Mapping[str, object]) -> list[Part] | None:
    """`(box, mark or arrow id, reason)` per part, None for a right one; None for a response of the wrong shape."""
    return _judge(q, response)


def check_diagram_entry(q: DiagramEntryParams, response: Mapping[str, object]) -> Verdict:
    """The score is the fraction of parts right."""
    parts = _judge(q, response)
    return BAD if parts is None else verdict(parts)


# ---------------------------------------------------------------- a correct response


def example_boxes(q: DiagramEntryParams) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for ident in q.blank_ids:
        answer = q.answers[ident]
        if answer.type == "dash":
            out[ident] = "-"
        elif answer.type == "set":
            out[ident] = list(cast("tuple[str, ...]", answer.value))
        elif not answer.skipped:
            out[ident] = answer.value
    return out


def example_diagram_entry(q: DiagramEntryParams) -> dict[str, Any]:
    """A correct response, built from the stated answers."""
    out: dict[str, Any] = {"values": example_boxes(q)}
    if q.marks:
        out["marks"] = {m.id: m.value for m in q.marks}
    if q.draw_arrows:
        out["arrows"] = [list(p) for p in q.draw_arrows]
    elif q.arrow_rule:
        printed = {(e.frm, e.to) for e in q.edges if e.arrow}
        out["arrows"] = [list(p) for p in sorted(_follows(q.arrow_rule, printed, _values(q, out["values"])))]
    if q.tree and q.primes and q.split:
        out["splits"] = _splits(q, out["values"])
    return out


def _splits(q: DiagramEntryParams, typed: Mapping[str, Any]) -> dict[str, list[str]]:
    parents = {n.parent for n in q.tree}
    queue: list[tuple[str, int]] = []
    for node in q.tree:
        if node.node in parents:
            continue
        value = Fraction(node.value) if node.value is not None else None
        if value is None:
            try:
                value = _number(typed.get(node.node)).value
            except Bad:
                continue
        if value.denominator == 1 and 1 < value <= 10**9:
            queue.append((node.node, int(value)))
    out: dict[str, list[str]] = {}
    for ident, n in queue:  # grows as each composite is split
        if _is_prime(n):
            continue
        low = next(d for d in range(2, n) if n % d == 0)
        out[ident] = [str(low), str(n // low)]
        queue += [(f"{ident}.0", low), (f"{ident}.1", n // low)]
    return out


# ---------------------------------------------------------------- what the browser is sent


def _input(answer: Answer) -> str:
    """The pad a box opens. A dash looks like a number, and every number and fraction pad has a dash key."""
    if answer.type in ("int", "decimal", "dash"):
        return "number"
    return "list" if answer.type == "set" else answer.type


def _field(q: DiagramEntryParams, ident: str) -> dict[str, Any]:
    out: dict[str, Any] = {"id": ident, "input": _input(q.answers[ident])}
    if out["input"] == "choice":
        out["options"] = list(q.choices)
    elif out["input"] == "word" and q.words:
        out["options"] = list(q.words)
    elif out["input"] == "sign":
        out["options"] = list(_SIGNS)
    return out


def _head(head: Head) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if head.label is not None:
        out["label"] = head.label
    if head.art:
        out["art"] = head.art.shown()
    return out


def _placed(q: DiagramEntryParams, box: Box) -> dict[str, Any]:
    out: dict[str, Any] = {"id": box.id} if box.given is not None else _field(q, box.id)
    out["shape"] = box.shape
    if box.given is not None:
        out["given"] = box.given
    if box.at:
        out["at"] = list(box.at)
    if box.w:
        out["w"] = box.w
    if box.label:
        out["label"] = box.label
    return out


def _stimulus(q: DiagramEntryParams) -> dict[str, Any]:
    out: dict[str, Any] = {"kind": "diagram_entry", "prompt": q.prompt, "layout": q.layout}
    if q.art:
        out["art"] = q.art.shown()
    if q.table:
        out["table"] = {
            "cols": [_head(h) for h in q.table.cols],
            "rows": [_head(h) for h in q.table.rows],
            "cells": [
                [None if c is None else {"given": c.given} if c.id is None else _field(q, c.id) for c in row]
                for row in q.table.cells
            ],
        }
    if q.tree:
        out["tree"] = [
            {"node": n.node, "parent": n.parent, **({"value": n.value} if n.value is not None else {"input": "number"})}
            for n in q.tree
        ]
        out["split"] = q.split
    if q.boxes:
        out["boxes"] = [_placed(q, b) for b in q.boxes]
    if q.edges:
        out["edges"] = [e.model_dump(by_alias=True, exclude_none=True) for e in q.edges]
    if q.size:
        out["size"] = list(q.size)
    if q.marks:
        out["marks"] = [m.model_dump(exclude={"value"}, exclude_none=True, mode="json") for m in q.marks]
    if q.draw_arrows or q.arrow_rule:
        out["draw_arrows"] = True
    return out


# ---------------------------------------------------------------- generator


def _made(rng: random.Random, layout: Layout | None) -> DiagramEntryParams:
    layout = layout or rng.choice(("table", "scene", "tree"))
    if layout == "table":
        step = rng.randint(2, 12)
        cells: list[list[object]] = [[str(n) for n in range(1, 6)], [{"id": f"c{n}"} for n in range(1, 6)]]
        answers = {f"c{n}": {"value": str(n * step)} for n in range(1, 6)}
        return DiagramEntryParams.model_validate(
            {
                "prompt": f"Multiply each number by {step}.",
                "layout": "table",
                "table": {"cells": cells},
                "answers": answers,
            }
        )
    if layout == "scene":
        total = rng.randint(9, 30)
        first = rng.randint(1, total - 1)
        return DiagramEntryParams.model_validate(
            {
                "prompt": f"Write two numbers which make {total}.",
                "layout": "scene",
                "size": [200, 100],
                "boxes": [{"id": "a", "at": [50, 50]}, {"id": "b", "at": [150, 50]}],
                "answers": {"a": {"value": str(first), "free": True}, "b": {"value": str(total - first), "free": True}},
                "links": [{"relation": "sum", "boxes": ["a", "b"], "total": str(total)}],
            }
        )
    a, b = rng.choice((2, 3, 5, 7)), rng.choice((4, 6, 9, 10, 14, 15))
    low = next(d for d in range(2, b) if b % d == 0)
    tree = [
        {"node": "n", "value": a * b},
        {"node": "l", "parent": "n"},
        {"node": "r", "parent": "n"},
        {"node": "s", "parent": "r"},
        {"node": "t", "parent": "r"},
    ]
    answers = {k: {"value": str(v)} for k, v in {"l": a, "r": b, "s": low, "t": b // low}.items()}
    return DiagramEntryParams.model_validate(
        {"prompt": "Complete the factor tree.", "layout": "tree", "tree": tree, "primes": True, "answers": answers}
    )


class DiagramEntryGeneratorParams(PooledParams, _Frozen):
    layout: Layout | None = None
    spec: DiagramEntryParams | None = None


class DiagramEntryGenerator(PictureFamily[DiagramEntryParams]):
    """Native generator for `strata.maths.diagram_entry@1`."""

    ref = "strata.maths.diagram_entry"
    question_model = DiagramEntryParams
    params_model = DiagramEntryGeneratorParams

    def question(self, params: BaseModel, rng: random.Random) -> DiagramEntryParams:
        p = cast("DiagramEntryGeneratorParams", params)
        return p.spec or _made(rng, p.layout)

    def stimulus(self, q: DiagramEntryParams, rng: random.Random) -> dict[str, Any]:
        del rng
        return _stimulus(q)

    def expected_cardinality(self, params: BaseModel, data: BaseModel, step: Step) -> int | None:
        """An authored screen is the same for every seed, so the sweep must not ask it for variety."""
        del data, step
        return 1 if cast("DiagramEntryGeneratorParams", params).spec else None

    def example(self, q: DiagramEntryParams) -> dict[str, Any]:
        return example_diagram_entry(q)

    def judge(self, q: DiagramEntryParams, response: Mapping[str, object]) -> Verdict:
        return check_diagram_entry(q, response)

    def traps(self, q: DiagramEntryParams) -> list[tuple[dict[str, Any], str]]:
        # Nothing done. A screen with only a leading column or a prime to leave alone still has something empty.
        return [({"values": {}}, check_diagram_entry(q, {"values": {}}).reason or "empty")]
