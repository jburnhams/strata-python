"""The pupil writes their own number statements (MEP equation-composer spec), for `equation_from_picture@1`.

A statement passes when it is true and the picture shows it: each side's numbers are counts of one way of splitting the
things up (authored groups or partitions, or `group_by` over listed items), a regrouping of those blocks, or the whole.
`facts` replace the picture for number lines and word problems. Balances (`choose`) have a hidden number the pupil
picks first. Nothing sent to the browser holds a count, a total or a grouping.

Where the spec leaves room: zero terms are ignored when matching a side; addends in another order are the same statement
unless `ordered`; in a sheet of "=" only, at least one side needs two numbers; a picture's counted things may total 60
(three towers of 13, 15 and 20 pass 40)."""

# ruff: noqa: RUF001
# The minus sign is the tile the learner sees.

from __future__ import annotations

import functools
import itertools
import random
import re
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from typing import Any, Literal, TypeVar, cast

from pydantic import BaseModel, ConfigDict, Field, model_validator

from strata_python import scene as scenes
from strata_python.equations import MAX_NUMBER, RELATIONS, Side, Statement, parse_statement
from strata_python.exercises import Verdict

__all__ = [
    "MESSAGES",
    "ComposerParams",
    "check_composer",
    "composer_feedback",
    "composer_stimulus",
    "example_composer",
]

MINUS = "−"
MAX_BLOCKS = 8
MAX_ITEMS = 60
MESSAGES: dict[str, str] = {
    "invalid_value": "Make a number sentence with the tiles",
    "wrong_form": "Keep the tiles that are already there",
    "too_many_operands": "Use fewer numbers",
    "false_equation": "Count both sides again",
    "not_in_picture": "Which things in the picture is that?",
    "repeat": "Find a different one",
}
Relation = Literal["=", "<", ">", "≤", "≥", "≠"]
Key = Literal["row", "col", "kind", "colour", "shape"]


_F = TypeVar("_F", bound=Callable[..., object])


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)


def _memo[F: Callable[..., object]](fn: F) -> F:
    """`lru_cache` over frozen models. They hash by value, but type checkers cannot see it, hence the cast."""
    return cast("F", functools.lru_cache(maxsize=64)(fn))


class ComposerGroup(_Frozen):
    id: str = Field(pattern=r"^[a-z0-9-]{1,20}$")
    kind: str = Field(min_length=1, max_length=20)
    count: int = Field(ge=0, le=MAX_ITEMS)
    colour: str | None = None


class ComposerItem(_Frozen):
    kind: str = Field(min_length=1, max_length=20)
    colour: str | None = None
    shape: Literal["circle", "square", "triangle"] | None = None
    row: int | None = Field(default=None, ge=0, le=9)
    col: int | None = Field(default=None, ge=0, le=9)


class Choose(_Frozen):
    """A hidden number on a balance: "?" in a pan stands for the value the pupil picks."""

    name: str = Field(default="?", max_length=10)
    values: tuple[int, ...] = Field(min_length=2, max_length=12)
    left: tuple[int | Literal["?"], ...] = Field(min_length=1, max_length=4)
    relation: Literal["=", "<", ">"]
    right: tuple[int | Literal["?"], ...] = Field(min_length=1, max_length=4)

    def pans(self, value: int) -> tuple[list[int], list[int]]:
        return [value if v == "?" else v for v in self.left], [value if v == "?" else v for v in self.right]

    def fits(self, value: int) -> bool:
        left, right = self.pans(value)
        return value in self.values and RELATIONS[self.relation](sum(left), sum(right))

    @model_validator(mode="after")
    def _check(self) -> Choose:
        numbers = [v for v in (*self.values, *self.left, *self.right) if v != "?"]
        if any(not 0 <= v <= MAX_NUMBER for v in numbers):
            raise ValueError("a balance's numbers are whole numbers from 0 to 1000")
        if "?" not in (*self.left, *self.right) or not any(self.fits(v) for v in self.values):
            raise ValueError("a balance needs a hidden number that some value fits")
        return self


class Panel(_Frozen):
    scene: tuple[ComposerGroup, ...] = Field(default=(), max_length=16)
    items: tuple[ComposerItem, ...] = Field(default=(), max_length=MAX_ITEMS)
    facts: tuple[tuple[int, int, int], ...] = Field(default=(), max_length=4)
    partitions: tuple[tuple[tuple[str, ...], ...], ...] = Field(default=(), max_length=8)
    group_by: tuple[Key, ...] = Field(default=(), max_length=5)
    removed: tuple[str, ...] = Field(default=(), max_length=8)
    choose: Choose | None = None

    @property
    def counts(self) -> dict[str, int]:
        return {g.id: g.count for g in self.scene}

    @property
    def whole(self) -> int:
        return len(self.items) or sum(g.count for g in self.scene)

    def groupings(self) -> list[list[int]]:
        """Each way of splitting the picture's things, as block sizes."""
        found: list[list[int]] = []
        counts = self.counts
        found += [[sum(counts[i] for i in block) for block in split] for split in self.partitions]
        if not self.partitions and self.scene:
            found.append([g.count for g in self.scene])
        for key in self.group_by:
            values: dict[object, int] = {}
            for item in self.items:
                value = getattr(item, key)
                values[value] = values.get(value, 0) + 1
            found.append(list(values.values()))
        if self.items and not self.group_by:
            found.append([len(self.items)])
        return [[n for n in g if n] for g in found if any(g)]

    @model_validator(mode="after")
    def _checked(self) -> Panel:
        # The sheet's own fields are a panel only when it has no `panels`.
        if not isinstance(self, ComposerParams):
            self.check_picture()
        return self

    def check_picture(self) -> None:
        if sum((bool(self.scene), bool(self.items), bool(self.facts), self.choose is not None)) != 1:
            raise ValueError("a panel has one of scene, items, facts or choose")
        ids = [g.id for g in self.scene]
        if len(set(ids)) != len(ids) or self.whole > MAX_ITEMS:
            raise ValueError("group ids are unique and a picture holds at most 60 things")
        named = {*self.removed, *(i for split in self.partitions for block in split for i in block)}
        if not named <= set(ids):
            raise ValueError("partitions and removed name groups of the scene")
        if any(not 2 <= len(split) <= MAX_BLOCKS for split in self.partitions):
            raise ValueError("a partition has 2 to 8 blocks")
        if any(len({i for b in split for i in b}) != sum(len(b) for b in split) for split in self.partitions):
            raise ValueError("a group is in one block")
        if self.group_by and not self.items:
            raise ValueError("group_by sorts listed items")
        if any(getattr(item, key) is None for item in self.items for key in self.group_by):
            raise ValueError("every item needs what it is grouped by")
        if any(len(g) > MAX_BLOCKS for g in self.groupings()):
            raise ValueError("a grouping has at most 8 blocks")
        if any(not 0 <= n <= MAX_NUMBER for fact in self.facts for n in fact):
            raise ValueError("a fact's numbers are from 0 to 1000")
        if any(a + b != c for a, b, c in self.facts):
            raise ValueError("a fact [a, b, c] says a + b = c")
        if any(c.colour is not None and c.colour not in scenes.COLOURS for c in (*self.scene, *self.items)):
            raise ValueError("unknown colour")


class ComposerSlot(_Frozen):
    template: tuple[str, ...] = Field(default=(), max_length=17)  # "_" is a blank; empty means a free line


class ComposerRequire(_Frozen):
    add: int = Field(default=0, ge=0, le=12)
    sub: int = Field(default=0, ge=0, le=12)
    min: int = Field(default=0, ge=0, le=12)


class ComposerParams(Panel):
    """One sheet of statements. Give the picture here, or several as `panels`."""

    panels: tuple[Panel, ...] = Field(default=(), max_length=4)
    relations: tuple[Relation, ...] = ("=",)
    chain: bool = False
    form: Literal["sentence", "expression"] = "sentence"
    operands_max: int = Field(default=4, ge=1, le=8)
    splits: bool = False  # a block may be written as ones ("1+1" for a half showing 2)
    ordered: bool = False  # "3+4" and "4+3" are two statements
    slots: tuple[ComposerSlot, ...] = Field(min_length=1, max_length=12)
    require: ComposerRequire | None = None
    fixed_side: tuple[str, ...] = Field(default=(), max_length=6)  # printed after every line, such as "=12"
    annotate: Literal["between"] | None = None
    words: bool = False
    instruction: str = Field(default="Write something true about the picture.", max_length=200)

    @model_validator(mode="after")
    def _check(self) -> ComposerParams:
        if self.panels:
            if self.scene or self.items or self.facts or self.choose:
                raise ValueError("give the picture at the top or as panels, not both")
        else:
            self.check_picture()
        if self.annotate and (self.panels or len(self.scene) < 2):
            raise ValueError("annotate compares the neighbouring groups of one scene")
        if self.form == "sentence" and not self.relations:
            raise ValueError("a sentence needs a relation")
        if self.form == "expression" and self.fixed_side:
            raise ValueError("an expression has no printed side")
        allowed = {"_", "+", "-", MINUS, *self.relations, *(str(n) for n in range(201))}
        if any(t not in allowed for slot in self.slots for t in (*slot.template, *self.fixed_side)):
            raise ValueError("unknown token in a slot template")
        if any(v.facts for v in self.views) and "instruction" not in self.model_fields_set:
            raise ValueError("a facts sheet needs an instruction that states its numbers")
        if self.require and self.require.add + self.require.sub > len(self.slots):
            raise ValueError("more statements are required than there are lines")
        if not _need(self)[2] and not self.annotate:
            raise ValueError("the picture has no statement to ask for")
        return self

    @property
    def views(self) -> tuple[Panel, ...]:
        return self.panels or (self,)


# ---------------------------------------------------------------- what the picture shows


def _coarsenings(blocks: Sequence[int]) -> Iterator[list[int]]:
    """Every way of putting the blocks into piles, as pile sizes."""
    if not blocks:
        yield []
        return
    first, *rest = blocks
    for piles in _coarsenings(rest):
        yield [first, *piles]
        for i in range(len(piles)):
            yield [*piles[:i], piles[i] + first, *piles[i + 1 :]]


def _refinements(p: ComposerParams, grouping: list[int]) -> Iterator[list[int]]:
    yield grouping
    if p.splits:
        for i, n in enumerate(grouping):
            if n > 1 and len(grouping) + n - 1 <= MAX_BLOCKS:
                yield [*grouping[:i], *([1] * n), *grouping[i + 1 :]]


def _sub_sums(blocks: Sequence[int]) -> set[int]:
    sums = {0}
    for n in blocks:
        sums |= {s + n for s in sums}
    return sums - {0}


class _Shown:
    """The sides one panel shows."""

    def __init__(self, p: ComposerParams, groupings: list[list[int]], removed: list[int]) -> None:
        refined = [r for g in groupings for r in _refinements(p, g)]
        self.sums = {tuple(sorted(c)) for g in refined for c in _coarsenings(g)}
        self.values = {v for g in refined for v in _sub_sums(g)}
        # Comparing one number with another compares two piles: their total is not on the board to be compared.
        if p.operands_max == 1 and "=" not in p.relations:
            self.values = {n for g in groupings for n in g} | ({0} & self.values)
        self.whole = max((sum(g) for g in groupings), default=0)
        self.removed = removed
        # With `splits`, one block on its own may be counted out as ones: "1+1" for a half showing 2.
        self.blocks = {n for g in groupings for n in g if n > 1} if p.splits else set[int]()

    def side(self, side: Side) -> bool:
        first, rest = side.terms[0], side.terms[1:]
        if "-" not in side.signs:
            kept = tuple(sorted(t for t in side.terms if t))
            if set(kept) == {1} and len(kept) in self.blocks:
                return True
            # One number may be any pile; several must account for everything.
            return kept in self.sums if len(kept) > 1 else not kept or kept[0] in self.values
        if "+" in side.signs:
            return False
        if self.removed:
            left = list(self.removed)
            for taken in rest:
                if taken not in left:
                    return False
                left.remove(taken)
            return first == self.whole
        return len(rest) == 1 and first in self.values and (rest[0] in self.values or rest[0] == 0)


@_memo
def _pan_shown(p: ComposerParams, pan: tuple[int, ...]) -> _Shown:
    return _Shown(p, [list(pan)], [])


@_memo
def _shown(p: ComposerParams, panel: Panel) -> _Shown:
    counts = panel.counts
    removed = [counts[i] for i in panel.removed]
    return _Shown(p, panel.groupings(), removed)


def _fact_match(facts: Iterable[tuple[int, int, int]], s: Statement) -> bool:
    if len(s.sides) != 2 or s.relations != ("=",):
        return False
    for one, other in (s.sides, s.sides[::-1]):
        if len(one.terms) == 2 and len(other.terms) == 1:
            x, y = one.terms
            z = other.terms[0]
            for a, b, c in facts:
                if one.signs == ("+",) and z == c and sorted((x, y)) == sorted((a, b)):
                    return True
                if one.signs == ("-",) and x == c and {(y, z), (z, y)} & {(a, b)}:
                    return True
    return False


def _panel_fits(p: ComposerParams, panel: Panel, s: Statement, choice: int | None) -> bool:
    """Whether this panel shows the statement (which is already true)."""
    if panel.facts:
        return _fact_match(panel.facts, s)
    if panel.choose:
        if choice is None or not panel.choose.fits(choice) or len(s.sides) != 2:
            return False
        if choice not in [t for side in s.sides for t in side.terms]:
            return False
        left, right = (_pan_shown(p, tuple(pan)) for pan in panel.choose.pans(choice))
        a, b = s.sides
        lv, rv = (sum(pan) for pan in panel.choose.pans(choice))
        return any(x.value == lv and y.value == rv and left.side(x) and right.side(y) for x, y in ((a, b), (b, a)))
    shown = _shown(p, panel)
    if not all(shown.side(side) for side in s.sides):
        return False
    if p.form == "expression":
        return len(s.sides[0].terms) > 1
    if set(s.relations) == {"="} and set(p.relations) == {"="}:
        return any(len(side.terms) > 1 for side in s.sides)
    return True


def _statement(p: ComposerParams, tokens: Sequence[object]) -> Statement | str:
    """The statement a filled line spells, or the name of its fault."""
    s = parse_statement([*tokens, *p.fixed_side])
    if s is None:
        return "invalid_value"
    if p.form == "expression":
        if s.relations:
            return "invalid_value"
    elif not s.relations or (len(s.relations) > 1 and not p.chain) or any(r not in p.relations for r in s.relations):
        return "invalid_value"
    if any(len(side.terms) > p.operands_max for side in s.sides):
        return "too_many_operands"
    return s


def _fits_template(template: Sequence[str], tokens: Sequence[object]) -> bool:
    if not template:
        return True
    minus = ("-", MINUS)
    return len(tokens) == len(template) and all(
        want == "_" or want == got or (want in minus and got in minus)
        for want, got in zip(template, tokens, strict=True)
    )


def _spellings(s: Statement) -> Iterator[Statement]:
    """The statement, and read from the other end."""
    yield s
    mirror = {"=": "=", "≠": "≠", "<": ">", ">": "<", "≤": "≥", "≥": "≤"}
    if s.relations:
        yield Statement(s.sides[::-1], tuple(mirror[r] for r in reversed(s.relations)))


def _key(p: ComposerParams, s: Statement) -> str:
    return s.canonical(p.ordered or any(v.facts for v in p.views))


# ---------------------------------------------------------------- what is asked


def _sides(p: ComposerParams, panel: Panel, choice: int | None) -> list[Side]:
    """Sides worth trying against a panel: every sum and difference of its piles."""
    if panel.choose:
        assert choice is not None  # noqa: S101
        groupings = [list(pan) for pan in panel.choose.pans(choice)]
    else:
        groupings = panel.groupings()
    found: dict[str, Side] = {}
    values: set[int] = set()
    for g in groupings:
        for refined in _refinements(p, g):
            values |= _sub_sums(refined)
            if p.splits:
                for n in (n for n in g if 1 < n <= p.operands_max):
                    ones = Side((1,) * n, ("+",) * (n - 1))
                    found[ones.text()] = ones
            for piles in _coarsenings(refined):
                if len(piles) <= p.operands_max:
                    side = Side(tuple(piles), ("+",) * (len(piles) - 1))
                    found[side.text()] = side
    for v in sorted(values):
        found.setdefault(str(v), Side((v,), ()))
    for a, b in itertools.product(sorted(values), repeat=2):
        if a >= b:
            found[f"{a}-{b}"] = Side((a, b), ("-",))
    if panel.removed:
        counts = [panel.counts[i] for i in panel.removed]
        for k in range(1, min(len(counts), p.operands_max - 1) + 1):
            for taken in itertools.permutations(counts, k):
                side = Side((panel.whole, *taken), ("-",) * k)
                found[side.text()] = side
    return list(found.values())


def _candidates(p: ComposerParams, panel: Panel) -> Iterator[tuple[Statement, int | None]]:
    """True statements the panel shows, the plainest first."""
    if panel.facts:
        for a, b, c in panel.facts:
            for side, z in (
                (Side((a, b), ("+",)), c),
                (Side((b, a), ("+",)), c),
                (Side((c, a), ("-",)), b),
                (Side((c, b), ("-",)), a),
            ):
                yield Statement((side, Side((z,), ())), ("=",)), None
        return
    choices: list[int | None] = [v for v in panel.choose.values if panel.choose.fits(v)] if panel.choose else [None]
    for choice in choices:
        sides = sorted(_sides(p, panel, choice), key=lambda s: (len(s.terms), "-" in s.signs, s.text()))
        if p.form == "expression":
            for side in sides:
                s = Statement((side,), ())
                if _panel_fits(p, panel, s, choice):
                    yield s, choice
            continue
        if not panel.choose:
            shown = _shown(p, panel)
            sides = [s for s in sides if shown.side(s)]
        for relation in p.relations:
            for a, b in itertools.product(sides, repeat=2):
                if RELATIONS[relation](a.value, b.value):
                    s = Statement((a, b), (relation,))
                    if _panel_fits(p, panel, s, choice):
                        yield s, choice


def _tokens(p: ComposerParams, s: Statement) -> list[str]:
    """The line as the pupil fills it: without the printed side."""
    out: list[str] = []
    for k, side in enumerate(s.sides):
        if k:
            out.append(s.relations[k - 1])
        out.append(str(side.terms[0]))
        for sign, term in zip(side.signs, side.terms[1:], strict=True):
            out += ["+" if sign == "+" else MINUS, str(term)]
    if not p.fixed_side:
        return out
    tail = list(p.fixed_side)
    return out[: -len(tail)] if len(out) > len(tail) and out[-len(tail) :] == tail else []


@_memo
def _pool(p: ComposerParams, limit: int = 40) -> tuple[tuple[int, Statement, int | None, list[str]], ...]:
    """Distinct statements each panel shows, some of each kind: (panel, statement, choice, tokens)."""
    out: list[tuple[int, Statement, int | None, list[str]]] = []
    can_subtract = p.fixed_side == () or any(t in ("-", MINUS) for t in p.fixed_side)
    for at, panel in enumerate(p.views):
        seen: set[str] = set()
        found = {False: 0, True: 0}
        for s, choice in _candidates(p, panel):
            if any(t > MAX_NUMBER for side in s.sides for t in side.terms):
                continue  # a derived total the parser would refuse back
            tokens = _tokens(p, s)
            subtracts = any("-" in side.signs for side in s.sides)
            key = _key(p, s)
            if not tokens or key in seen or found[subtracts] >= limit:
                continue
            seen.add(key)
            found[subtracts] += 1
            out.append((at, s, choice, tokens))
            if found[False] >= limit and (found[True] >= limit or not can_subtract):
                break
    return tuple(out)


def _need(p: ComposerParams) -> tuple[int, int, int]:
    """How many additions, subtractions and statements are asked, capped at what exists."""
    # Two pictures may show the same statement, which only counts once.
    pool = list({_key(p, s): s for _, s, _, _ in _pool(p)}.values())
    want = p.require or ComposerRequire(min=max(len(p.panels), 1))
    sub = sum(any("-" in side.signs for side in s.sides) for s in pool)
    add = len(pool) - sub
    add_need, sub_need = min(want.add, add), min(want.sub, sub)
    least = min(max(want.min, len(p.panels)), len(pool), len(p.slots))
    return add_need, sub_need, max(least, min(add_need + sub_need, len(p.slots)))


# ---------------------------------------------------------------- words


_NUMBERS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty"]  # fmt: skip
_TENS = {20: "twenty", 30: "thirty", 40: "forty", 50: "fifty", 60: "sixty", 70: "seventy", 80: "eighty", 90: "ninety"}
_SIGN_WORDS: dict[str, tuple[str, ...]] = {
    "+": ("and", "plus", "add", "addedto"),
    "-": ("takeaway", "minus", "subtract", "lessthe"),
    "=": ("are", "is", "equals", "equal", "make", "makes", "isequalto", "leaves"),
    "<": ("islessthan", "lessthan", "isfewerthan", "arefewerthan"),
    ">": ("isgreaterthan", "greaterthan", "ismorethan", "morethan", "aremorethan"),
    "≤": ("isnotmorethan", "isatmost", "islessthanorequalto"),
    "≥": ("isnotlessthan", "isatleast", "isgreaterthanorequalto"),
    "≠": ("isnotequalto", "isnot"),
}


def _number_word(n: int) -> tuple[str, ...]:
    def spoken(m: int) -> str:  # joined up, as `_says` compares with the spaces taken out
        if m <= 20:
            return _NUMBERS[m]
        if m < 100:
            return _TENS[m - m % 10] + (_NUMBERS[m % 10] if m % 10 else "")
        size, word = (1000, "thousand") if m >= 1000 else (100, "hundred")
        rest = m % size
        return spoken(m // size) + word + ("and" + spoken(rest) if rest else "")

    return (spoken(n), str(n))


def _says(words: object, s: Statement) -> bool:
    if not isinstance(words, str) or len(words) > 200:
        return False
    plain = re.sub(r"[\s\-,.]", "", words.lower())
    parts: list[tuple[str, ...]] = []
    for k, side in enumerate(s.sides):
        if k:
            parts.append(_SIGN_WORDS[s.relations[k - 1]])
        parts.append(_number_word(side.terms[0]))
        for sign, term in zip(side.signs, side.terms[1:], strict=True):
            parts += [_SIGN_WORDS[sign], _number_word(term)]
    pattern = "".join("(?:" + "|".join(sorted(part, key=len, reverse=True)) + ")" for part in parts)
    return re.fullmatch(pattern, plain) is not None


# ---------------------------------------------------------------- judging


def _list(value: object, limit: int) -> list[object] | None:
    if not isinstance(value, (list, tuple)):
        return None
    items = list(cast("Sequence[object]", value))
    return items if len(items) <= limit else None


def _judge(p: ComposerParams, response: object) -> tuple[list[str | None], list[Statement], set[int]] | None:
    """Per slot: None (empty), "" (good) or a fault; the good statements; the pictures they are about.
    None: not a response."""
    if not isinstance(response, Mapping):
        return None
    body = cast("Mapping[str, object]", response)
    lines = _list(body.get("sentences", []), len(p.slots))
    choices = _list(body.get("choices", []), len(p.views))
    words = _list(body.get("words", []), len(p.slots))
    if lines is None or choices is None or words is None:
        return None
    faults: list[str | None] = [None] * len(p.slots)
    good: list[Statement] = []
    seen: set[str] = set()
    matched: set[int] = set()
    chosen = [c if type(c) is int else None for c in choices]
    for i, line in enumerate(lines):
        tokens = _list(line, 25)
        if tokens is None:
            faults[i] = "invalid_value"
            continue
        if not tokens or "_" in tokens:
            continue
        s = _statement(p, tokens)
        if isinstance(s, str):
            faults[i] = s
        elif not _fits_template(p.slots[i].template, tokens):
            faults[i] = "wrong_form"
        elif not s.true:
            faults[i] = "false_equation"
        else:
            # With a line for each picture, each line is about its own.
            own = [i] if len(p.views) > 1 and len(p.views) == len(p.slots) else range(len(p.views))
            shown = [
                v
                for v in own
                if _panel_fits(
                    p,
                    p.views[v],
                    s,
                    chosen[v] if v < len(chosen) else None,
                )
            ]
            if not shown:
                faults[i] = "not_in_picture"
            elif _key(p, s) in seen:
                faults[i] = "repeat"
            elif p.words and not _says(words[i] if i < len(words) else None, s):
                faults[i] = "wrong_words"
            else:
                seen.add(_key(p, s))
                matched |= set(shown)
                good.append(s)
                faults[i] = ""
    return faults, good, matched


def _links(p: ComposerParams, response: object) -> tuple[int, int]:
    """Neighbouring groups compared rightly, out of how many."""
    counts = [g.count for g in p.scene]
    body = cast("Mapping[str, object]", response if isinstance(response, Mapping) else {})
    links = _list(body.get("links", []), len(counts)) or []
    right = 0
    for k, (a, b) in enumerate(itertools.pairwise(counts)):
        link = _list(links[k], 2) if k < len(links) else None
        if not link or not isinstance(link[0], str) or link[0] not in ("<", ">", "="):
            continue
        number = str(link[1]) if len(link) > 1 and type(link[1]) in (int, str) else ""
        right += RELATIONS[link[0]](a, b) and number == (str(abs(a - b)) if a != b else "")
    return right, len(counts) - 1


def check_composer(p: ComposerParams, response: object) -> Verdict:
    judged = _judge(p, response)
    if judged is None:
        return Verdict(False, 0.0, "invalid_value")
    faults, good, matched = judged
    add_need, sub_need, least = _need(p)
    subs = sum(any("-" in side.signs for side in s.sides) for s in good)
    met = max(min(len(good), least), min(len(good) - subs, add_need) + min(subs, sub_need))
    asked = max(least, add_need + sub_need)
    if p.annotate:
        right, total = _links(p, response)
        met, asked = met + right, asked + total
    asked = max(asked, 1)
    score = min(met / asked, 1.0)
    wrong = [f for f in faults if f]
    if wrong:
        return Verdict(False, min(score, (asked - 1) / asked), wrong[0])
    # Every picture needs a statement of its own.
    short = len(p.views) > 1 and len(matched) < len(p.views)
    if short or score < 1 or len(good) - subs < add_need or subs < sub_need or len(good) < least:
        return Verdict(False, min(score, (asked - 1) / asked), "incomplete")
    return Verdict(True, 1.0)


def composer_feedback(p: ComposerParams, response: object) -> list[tuple[Literal["correct", "wrong"] | None, str]]:
    judged = _judge(p, response)
    if judged is None:
        return [(None, "")] * len(p.slots)
    messages = MESSAGES | {"wrong_words": "Say the sentence in words"}
    return [(None, "") if f is None else ("correct", "") if f == "" else ("wrong", messages[f]) for f in judged[0]]


def _spoken(s: Statement) -> str:
    parts: list[str] = []
    for k, side in enumerate(s.sides):
        if k:
            parts.append({"=": "is", "<": "is less than", ">": "is more than", "≤": "is at most",
                          "≥": "is at least", "≠": "is not"}[s.relations[k - 1]])  # fmt: skip
        parts.append(_number_word(side.terms[0])[0])
        for sign, term in zip(side.signs, side.terms[1:], strict=True):
            parts += ["and" if sign == "+" else "take away", _number_word(term)[0]]
    return " ".join(parts)


def example_composer(p: ComposerParams) -> dict[str, Any]:
    """A response that passes."""
    add_need, sub_need, least = _need(p)
    pool = _pool(p)
    lines: list[list[str]] = [[] for _ in p.slots]
    words: list[str] = ["" for _ in p.slots]
    choices: list[int | None] = [None] * len(p.views)
    used: set[str] = set()
    covered: set[int] = set()
    got = {False: 0, True: 0}

    def put(slot: int, at: int, s: Statement, choice: int | None, tokens: list[str]) -> None:
        lines[slot], words[slot] = tokens, _spoken(s)
        if choice is not None:
            choices[at] = choice
        used.add(_key(p, s))
        covered.add(at)
        got[any("-" in side.signs for side in s.sides)] += 1

    paired = len(p.views) > 1 and len(p.views) == len(p.slots)
    order = sorted(range(len(p.slots)), key=lambda i: not p.slots[i].template)
    for i in order:
        if sum(got.values()) >= least and got[False] >= add_need and got[True] >= sub_need:
            break
        fitting = [
            (at, spelt, choice, tokens)
            for at, s, choice, _ in pool
            for spelt in _spellings(s)
            if (tokens := _tokens(p, spelt))
            and _key(p, spelt) not in used
            and _fits_template(p.slots[i].template, tokens)
            and (not paired or at == i)
            and (choice is None or choices[at] in (None, choice))
        ]
        if not fitting:
            continue
        ranked = sorted(
            fitting,
            key=lambda f: (
                f[0] in covered,
                not (got[True] < sub_need if any("-" in s.signs for s in f[1].sides) else got[False] < add_need),
            ),
        )
        put(i, *ranked[0])
    out: dict[str, Any] = {"sentences": lines}
    if any(v.choose for v in p.views):
        out["choices"] = choices
    if p.words:
        out["words"] = words
    if p.annotate:
        out["links"] = [
            ["<" if a < b else ">" if a > b else "=", str(abs(a - b)) if a != b else ""]
            for a, b in itertools.pairwise(g.count for g in p.scene)
        ]
    return out


# ---------------------------------------------------------------- drawing


def _picture(panel: Panel, rng: random.Random) -> dict[str, Any] | None:
    nodes: list[dict[str, Any]] = []

    def thing(ident: str, kind: str, colour: str | None, shape: str | None, at: tuple[float, float]) -> None:
        props: dict[str, Any] = {"colour": colour} if colour else {}
        if shape:
            corners = {"square": [[0, 0], [1, 0], [1, 1], [0, 1]], "triangle": [[0.5, 0], [1, 1], [0, 1]]}
            props |= {"form": "polygon", "points": corners[shape]} if shape in corners else {"form": "circle"}
        else:
            props["kind"] = kind
        nodes.append({"id": ident, "type": "shape" if shape else "object", "at": at, "size": 70, "props": props})

    if panel.choose:
        c = panel.choose
        tilt = {"=": "level", ">": "left", "<": "right"}[c.relation]
        nodes.append({"id": "balance", "type": "balance", "at": (500, 360), "size": 700, "props": {"tilt": tilt}})
        for x, pan, side in ((276, c.left, "l"), (724, c.right, "r")):
            y = 395 + {"left": 70, "level": 0, "right": -70}[tilt] * (1 if side == "l" else -1)
            for i, v in enumerate(pan):
                at = (x + (i - (len(pan) - 1) / 2) * 90, y - 60)
                props = {"text": "?" if v == "?" else str(v)}
                nodes.append({"id": f"{side}{i + 1}", "type": "label", "at": at, "size": 80, "props": props})
        return scenes.Scene.model_validate({"viewBox": (1000, 700), "nodes": nodes}).to_dict()
    if panel.facts:
        return None
    if panel.items:
        order = list(range(len(panel.items)))
        if any(i.row is None for i in panel.items):
            rng.shuffle(order)
        # An item given only a row or a column keeps it, and takes the next free place along it.
        taken = {(i.row, i.col) for i in panel.items if i.row is not None and i.col is not None}
        for place, j in enumerate(order):
            item = panel.items[j]
            if item.row is not None and item.col is not None:
                row, col = item.row, item.col
            else:
                if item.row is not None:
                    row, col = next((item.row, c) for c in range(MAX_ITEMS) if (item.row, c) not in taken)
                elif item.col is not None:
                    row, col = next((r, item.col) for r in range(MAX_ITEMS) if (r, item.col) not in taken)
                else:
                    row, col = next(divmod(n, 10) for n in itertools.count(place) if divmod(n, 10) not in taken)
                taken.add((row, col))
            thing(f"i{place + 1}", item.kind, item.colour, item.shape, (60 + 90 * col, 60 + 90 * row))
    else:
        line = 0
        for g, group in enumerate(panel.scene):
            for i in range(group.count):
                row, col = divmod(i, 10)
                at = (68 + 90 * col, 60 + 90 * (line + row) + 24 * g)
                ident = f"{group.id}-{i + 1}"
                thing(ident, group.kind, group.colour, None, at)
                if group.id in panel.removed:
                    ends = {"from": [at[0] - 35, at[1] + 35], "to": [at[0] + 35, at[1] - 35]}
                    nodes.append({"id": f"{ident}-x", "type": "line", "at": at, "props": ends})
            line += max(1, -(-group.count // 10))
    bottom = max((n["at"][1] for n in nodes), default=100) + 60
    # A full row moves past column 10 when one row is given more than ten items: widen rather than cut them off.
    right = max((n["at"][0] for n in nodes), default=0) + 60
    size = (max(1000, round(right)), max(160, round(bottom)))
    return scenes.Scene.model_validate({"viewBox": size, "nodes": nodes}).to_dict()


def _alt(panel: Panel) -> str:
    """What is in the picture, never how many."""
    if panel.choose:
        return "A balance with numbers in its pans"
    kinds = [" ".join(x for x in (c.colour, c.kind) if x) for c in (*panel.scene, *panel.items)]
    return "Groups of " + ", ".join(dict.fromkeys(kinds)) if kinds else ""


def composer_stimulus(p: ComposerParams, rng: random.Random) -> dict[str, Any]:
    needed = {t for _, _, _, tokens in _pool(p) for t in tokens if t.isdigit()}
    needed |= {t for slot in p.slots for t in slot.template if t.isdigit()}
    top = max([20, *(int(t) for t in needed)]) if needed else 20
    numbers = sorted({*map(str, range(21)), *needed}, key=int) if top > 20 else [str(n) for n in range(21)]
    relations = [] if p.form == "expression" else list(p.relations)
    panels: list[dict[str, Any]] = []
    for panel in p.views:
        out: dict[str, Any] = {"scene": _picture(panel, rng), "alt": _alt(panel)}
        if panel.choose:
            out["choose"] = {"name": panel.choose.name, "values": list(panel.choose.values)}
        panels.append(out)
    return {
        "kind": "equation_from_picture",
        "mode": "compose",
        "panels": panels,
        "slots": [{"template": [MINUS if t == "-" else t for t in s.template]} for s in p.slots],
        "tiles": [*numbers, "+", MINUS, *relations],
        "fixed_side": list(p.fixed_side),
        "lines": max(_need(p)[2], 1),
        "annotate": len(p.scene) - 1 if p.annotate else 0,
        "words": p.words,
        "instruction": p.instruction,
    }
