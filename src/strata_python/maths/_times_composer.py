# ruff: noqa: RUF001, RUF002, RUF003
"""Version 2 of the sentence composer (MEP `times-divide-composer`), played by `equation_from_picture`'s `times` param:
sentences with × ÷, brackets and remainders about pictures, stories and tables, and rules with letters.

Two expressions are the same when they differ only in the order of addends or factors (`equations.canon`); nothing is
worked out, so "40÷1=40" never stands for "8×5". Every search here has a budget."""

from __future__ import annotations

import itertools
import json
import math
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, model_validator

from strata_python import pen_canvas as surface
from strata_python import scene as scenes
from strata_python.equations import MAX_LINE, RELATIONS, Line, Node, canon, parse_line, value_of
from strata_python.exercises import Verdict
from strata_python.maths._picture_family import as_list, as_map

__all__ = ["TimesParams", "check_times", "example_times", "times_feedback", "times_stimulus"]

Form = Literal["add", "mul", "div", "check", "rem"]
MESSAGES = {
    "invalid_value": "Finish the sum.",
    "false_equation": "That sum is not true.",
    "not_in_picture": "Which things in the picture is that?",
    "wrong_remainder": "What is left over?",
    "repeat": "You have written that one already.",
    "wrong_form": "Keep what is printed, and write the kind of sum asked for.",
    "needs_brackets": "Does it need brackets?",
    "same_results": "Make each answer different.",
    "not_a_rule": "Try your rule with another column.",
    "own_column": "Try your rule with another column.",
    "not_coloured": "Colour the picture with both colours first.",
    "incomplete": "There are more to write.",
}
_MAX_LINES = 20
_LARGEST = 100_000
_COMPARE = ("<", ">", "≤", "≥")
# Letters, and the drawn shapes a book writes its rules with.
_VARIABLE = re.compile("[A-Za-z■□▲△●○★☆◆◇♥♡]")
_BUDGET = 100_000
_SIGNS = ("+", "−", "×", "÷", "(", ")")
_NAME = re.compile(r"\d+|rem|[^\s]")


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Part(_Frozen):
    groups: int = Field(ge=1, le=20)
    each: int = Field(ge=1, le=1000)


class Structure(_Frozen):
    """What one picture shows. `equal`, `array`, `jumps` and `share` are `groups` of `each` with `rest` over; `mixed`
    has `parts`; `parts` is one whole made of `counts`; `loose` is any true sentence that starts from or ends at
    `total`; `repeat` is `groups` turns of the `counts` one after another."""

    kind: Literal["equal", "array", "jumps", "share", "mixed", "parts", "loose", "repeat"]
    groups: int = Field(default=1, ge=0, le=20)
    each: int = Field(default=1, ge=0, le=1000)
    rest: int = Field(default=0, ge=0, le=1000)
    split: bool = False
    parts: tuple[Part, ...] = Field(default=(), max_length=6)
    counts: tuple[int, ...] = Field(default=(), max_length=4)
    total: int | None = Field(default=None, ge=1, le=_LARGEST)


class Slot(_Frozen):
    structure: int | None = Field(default=None, ge=0, le=7)
    template: tuple[str, ...] = Field(
        default=(), max_length=MAX_LINE
    )  # "?" one gap tile, "_" an optional one, "#" a number
    stem: tuple[str, ...] = Field(default=(), max_length=8)  # printed before the line; the response holds the rest


class Require(_Frozen):
    add: int = Field(default=0, ge=0, le=8)
    mul: int = Field(default=0, ge=0, le=8)
    div: int = Field(default=0, ge=0, le=8)
    check: int = Field(default=0, ge=0, le=8)
    rem: int = Field(default=0, ge=0, le=8)
    min: int = Field(default=0, ge=0, le=12)


class Sides(_Frozen):
    sides: tuple[str, str]
    brackets: Literal["required", "barred"] | None = None


class Expression(_Frozen):
    """An accepted expression that says whether it is written with brackets."""

    expr: str
    brackets: Literal["required", "barred"]


Accept = str | Sides | Expression


class Open(_Frozen):
    numbers: tuple[int, ...] = Field(default=(), max_length=4)  # use exactly these, each as often as listed
    pools: tuple[tuple[int, ...], ...] = Field(default=(), max_length=3)  # one number from each pool
    choose: int | None = Field(default=None, ge=1, le=3)  # this many of `from_`
    from_: tuple[int, ...] = Field(default=(), max_length=64, alias="from")
    count: int | None = Field(default=None, ge=2, le=4)
    ops: tuple[Literal["+", "−", "×", "÷"], ...] = ("+", "−", "×", "÷")
    value: int | None = Field(default=None, ge=0, le=_LARGEST)
    relation: Literal["=", "<", ">"] = "="  # how an expression stands to `value`
    positional: bool = False  # the nth number comes from the nth pool
    optional: tuple[str, ...] = Field(default=(), max_length=8)  # right, but not counted towards `require`
    pair_equal: bool = False
    given: tuple[str, ...] = Field(default=(), max_length=24)  # printed expressions that do not count

    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)


class Rule(_Frozen):
    """`vars`, the `equations` that hold between them and the free variables' ranges in `domain`; a variable with no
    range is worked out from an equation `[name, expression]`."""

    vars: tuple[str, ...] = Field(min_length=1, max_length=6)
    equations: tuple[tuple[str, str], ...] = Field(min_length=1, max_length=4)
    domain: dict[str, tuple[int, int]] = Field(max_length=6)
    repeats: bool = False  # a letter may be written more than once: "y = x × x + 1"
    bounds: tuple[tuple[str, Literal["<", "≤"], str], ...] = Field(default=(), max_length=3)
    printed: tuple[tuple[str, str], ...] = Field(default=(), max_length=4)  # forms that do not count as another way


class Table(_Frozen):
    rows: tuple[str, ...] = Field(min_length=2, max_length=6)
    rule: Rule
    printed: tuple[dict[str, int], ...] = Field(default=(), max_length=8)
    own: int = Field(ge=1, le=8)


class ColourFirst(_Frozen):
    objects: tuple[surface.SceneObject, ...] = Field(min_length=2, max_length=60)
    rows: tuple[tuple[str, ...], ...] = Field(default=(), max_length=4)  # each row has its own sentence
    inks: tuple[surface.Ink, surface.Ink]
    min_each: int = Field(default=1, ge=1, le=10)


class TimesParams(_Frozen):
    task: Literal["picture", "story", "signs", "open", "rule", "table"] = "picture"
    structures: tuple[Structure, ...] = Field(default=(), max_length=8)
    slots: tuple[Slot, ...] = Field(default=(), max_length=_MAX_LINES)
    forms: tuple[Form, ...] = ()
    require: Require | None = None
    accept: tuple[Accept, ...] = Field(default=(), max_length=12)
    # Whole ways of working: the sheet passes when every line of one of them is written.
    methods: tuple[tuple[Accept, ...], ...] = Field(default=(), max_length=4)
    bare: bool = False  # story: an accepted expression is written on its own, with no "="
    ordered: bool = False  # "7×8=56" and "8×7=56" are two lines
    template: tuple[str, ...] = Field(default=(), max_length=MAX_LINE)
    gap_tiles: tuple[Literal["+", "−", "×", "÷", "(", ")"], ...] = ("+", "−", "×", "÷")
    differ: bool = False  # signs: the lines' results must all differ
    open: Open | None = None
    rule: Rule | None = None
    table: Table | None = None
    colour_first: ColourFirst | None = None
    scene: dict[str, Any] | None = None
    text: str | None = Field(default=None, max_length=600)
    instruction: str = Field(default="Write the number sentences.", max_length=300)

    @model_validator(mode="after")
    def _check(self) -> TimesParams:
        if self.scene is not None:
            scenes.Scene.model_validate(self.scene)
        if self.task == "picture":
            if not self.structures and self.colour_first is None:
                raise ValueError("a picture task has structures")
            for s in self.structures:
                if (s.kind == "mixed" and not s.parts) or (s.kind in ("parts", "repeat") and len(s.counts) < 2):
                    raise ValueError(f"a {s.kind} structure needs its parts")
                if s.kind == "loose" and s.total is None:
                    raise ValueError("a loose structure needs its total")
        beyond = max(1, len(self.structures))
        if self.colour_first is None and any(s.structure is not None and s.structure >= beyond for s in self.slots):
            raise ValueError("a slot names a picture that is not there")
        if self.methods and (self.task != "story" or self.accept or not all(self.methods)):
            raise ValueError("methods take the place of accept in a story")
        if self.task == "story" and (not self.entries or any(_accepted(a) is None for a in self.entries)):
            raise ValueError("a story has expressions or equations it accepts")
        if self.task == "signs" and not (self.template or any(s.template for s in self.slots)):
            raise ValueError("signs need a template")
        if self.task == "open" and (
            self.open is None or any(_words(g) is None for g in (*self.open.given, *self.open.optional))
        ):
            raise ValueError("open needs its terms")
        if self.task == "rule":
            _checked_rule(self.rule)
        if self.task == "table":
            if self.table is None or set(self.table.rows) != set(self.table.rule.vars):
                raise ValueError("a table has the rule's variables as rows")
            _checked_rule(self.table.rule)
        if self.colour_first is not None:
            known = {o.id for o in self.colour_first.objects}
            if len(known) != len(self.colour_first.objects) or self.colour_first.inks[0] == self.colour_first.inks[1]:
                raise ValueError("colouring needs different objects and two inks")
            if any(i not in known for row in self.colour_first.rows for i in row):
                raise ValueError("a row names an unknown object")
            if any(len(row) < 2 * self.colour_first.min_each for row in _colour_rows(self.colour_first)):
                raise ValueError("a row is too short for both colours")
        if not check_times(self, example_times(self)).correct:
            raise ValueError("no response meets the requirement")
        return self

    @property
    def entries(self) -> tuple[Accept, ...]:
        """Everything a story line may be, however it is grouped into methods."""
        return tuple(dict.fromkeys(e for m in self.methods for e in m)) if self.methods else self.accept

    @property
    def lines(self) -> tuple[Slot, ...]:
        if self.slots:
            return self.slots
        if self.colour_first is not None:
            return tuple(Slot(structure=i) for i in range(len(_colour_rows(self.colour_first))))
        return tuple(Slot() for _ in range(6))


def _words(text: str) -> list[str] | None:
    """An authored expression as tokens, checked to parse."""
    tokens = ["−" if t == "-" else t for t in _NAME.findall(text)]
    return tokens if parse_line(tokens, _letters_in(tokens), "rem", _LARGEST) else None


def _letters_in(tokens: Sequence[str]) -> list[str]:
    return [t for t in tokens if _VARIABLE.fullmatch(t)]


def _side(text: str, letters: Sequence[str] = ()) -> Node | None:
    line = parse_line(_NAME.findall(text.replace("-", "−")), letters, largest=_LARGEST)
    return line.sides[0] if line and len(line.sides) == 1 else None


def _accepted(entry: Accept) -> list[Node] | None:
    if isinstance(entry, str) and any(sign in entry for sign in _COMPARE):
        tokens = ["−" if t == "-" else t for t in _NAME.findall(entry)]
        compared = _comparison(tokens)
        return None if compared is None else [compared[1], compared[2]]
    texts = (entry.expr,) if isinstance(entry, Expression) else (entry,) if isinstance(entry, str) else entry.sides
    nodes = [_side(t) for t in texts]
    if any(n is None or (value_of(n) is None and not _is_division(n)) for n in nodes):
        return None
    return cast("list[Node]", nodes)


def _comparison(tokens: Sequence[str]) -> tuple[str, Node, Node] | None:
    """(sign, left, right) of a line that compares two expressions."""
    at = [i for i, t in enumerate(tokens) if t in _COMPARE]
    if len(at) != 1:
        return None
    sides = [parse_line(list(part), largest=_LARGEST) for part in (tokens[: at[0]], tokens[at[0] + 1 :])]
    if any(s is None or len(s.sides) != 1 or s.remainder is not None for s in sides):
        return None
    left, right = (cast("Line", s).sides[0] for s in sides)
    return tokens[at[0]], left, right


def _compared_key(sign: str, left: Node, right: Node) -> str:
    """The same for "1<2" and "2>1"."""
    if sign in (">", "≥"):
        sign, left, right = {">": "<", "≥": "≤"}[sign], right, left
    return canon(left) + sign + canon(right)


def _compared_true(sign: str, left: Node, right: Node) -> bool:
    a, b = value_of(left), value_of(right)
    return a is not None and b is not None and RELATIONS[sign](a, b)


def _is_division(node: Node | None) -> bool:
    return isinstance(node, tuple) and node[0] == "÷"


# ---------------------------------------------------------------- facts


@dataclass(frozen=True)
class Fact:
    """One thing that can be said: a line holds it when both `sides` are among its sides and every other side is one
    of `steps`."""

    sides: tuple[Node, ...]
    steps: frozenset[str]
    form: Form | None = None
    rem: int | None = None

    @property
    def key(self) -> str:
        return "=".join(sorted(canon(s) for s in self.sides)) + ("" if self.rem is None else f"r{self.rem}")


def _sum(*terms: Node) -> Node:
    return terms[0] if len(terms) == 1 else ("+", tuple(("+", t) for t in terms))


def _less(first: Node, *taken: Node) -> Node:
    return ("+", (("+", first), *(("-", t) for t in taken)))


def _by(a: Node, b: Node) -> Node:
    return ("×", (a, b))


def _over(a: Node, b: Node) -> Node:
    return ("÷", a, b)


def _reductions(node: Node, limit: int = 200) -> list[Node]:
    """`node` with any of its parts worked out."""
    if isinstance(node, (int, str)):
        return [node]
    out: list[Node] = [node]
    value = value_of(node)
    if value is not None:
        out.append(value)
    if node[0] == "÷":
        a, b = cast("Node", node[1]), cast("Node", cast("tuple[object, ...]", node)[2])
        out += [_over(x, y) for x in _reductions(a, 20) for y in _reductions(b, 20)]
    else:
        pairs = cast("tuple[tuple[str, Node], ...]", node[1]) if node[0] == "+" else None
        children = [c for _, c in pairs] if pairs else list(cast("tuple[Node, ...]", node[1]))
        choices = [_reductions(c, 12) for c in children]
        for chosen in itertools.islice(itertools.product(*choices), limit):
            if pairs:
                made = tuple((s, c) for (s, _), c in zip(pairs, chosen, strict=True))
                out.append(("+", made))
                # The first few worked out left to right, or everything added and everything taken, worked out apart.
                for cut in range(2, len(made)):
                    start = value_of(("+", made[:cut]))
                    if start is not None:
                        out.append(("+", (("+", start), *made[cut:])))
                plus = value_of(("+", tuple(t for t in made if t[0] == "+")))
                minus = value_of(_sum(*[c for s, c in made if s == "-"])) if any(s == "-" for s, _ in made) else None
                if plus is not None and minus is not None:
                    out.append(_less(plus, minus))
            else:
                out.append(("×", tuple(chosen)))
    return out


def _fact(a: Node, b: Node, form: Form | None = None, rem: int | None = None) -> Fact:
    """`a` = `b`, where a number as `b` is the value the line ends at."""
    steps = {canon(n) for side in (a, b) for n in _reductions(side)}
    return Fact((a, b), frozenset(steps), form, rem)


def _group_facts(s: Structure) -> Iterator[Fact]:
    k, n, rest = s.groups, s.each, s.rest
    total = k * n + rest
    tail = (rest,) if rest else ()
    yield _fact(_sum(_by(k, n), *tail), total, "mul")
    ways = [(k, n), (n, k)] if s.kind == "array" else [(k, n)]
    for turns, size in ways:
        if turns > 1 and turns <= 20:
            yield _fact(_sum(*([size] * turns), *tail), total, "add")
    if n and rest < n:
        yield _fact(_over(total, n), k, "rem" if rest else "div", rest)
    if k and rest < k:
        yield _fact(_over(total, k), n, "rem" if rest else "div", rest)
    taken = _less(total, rest) if rest else total
    if n:
        yield _fact(_over(taken, n), k, "check" if rest else "div")
    if k:
        yield _fact(_over(taken, k), n, "check" if rest else "div")
    yield _fact(_less(total, _by(k, n)), rest, "check")
    if rest:
        yield _fact(_less(total, rest), _by(k, n), "check")
    if s.split:
        for turns, size in ways:
            for a in range(1, turns):
                yield _fact(_sum(_by(a, size), _by(turns - a, size)), total, "mul")


def _orders(fact: Fact) -> list[Fact]:
    """The fact, and with its factors or addends written the other way round."""
    first = fact.sides[0]
    if not isinstance(first, tuple) or first[0] == "÷":
        return [fact]
    if first[0] == "×":
        turned: Node = ("×", tuple(reversed(cast("tuple[Node, ...]", first[1]))))
    else:
        pairs = cast("tuple[tuple[str, Node], ...]", first[1])
        if any(sign != "+" for sign, _ in pairs):
            return [fact]
        turned = ("+", tuple(reversed(pairs)))
    return [fact] if turned == first else [fact, Fact((turned, fact.sides[1]), fact.steps, fact.form, fact.rem)]


def _facts(s: Structure) -> list[Fact]:
    if s.kind == "mixed":
        choices = [[_by(p.groups, p.each)] + ([p.each] if p.groups == 1 else []) for p in s.parts]
        total = sum(p.groups * p.each for p in s.parts)
        out = [_fact(_sum(*chosen), total, "mul") for chosen in itertools.product(*choices)]
        if len({p.groups for p in s.parts}) == 1 and s.parts[0].groups > 1 and len(s.parts) > 1:
            out.append(_fact(_by(s.parts[0].groups, _sum(*(p.each for p in s.parts))), total, "mul"))
        return out
    if s.kind == "parts":
        total = sum(s.counts)
        out = [_fact(_sum(*s.counts), total, "add")]
        if len(s.counts) == 2:
            out += [_fact(_less(total, a), total - a, "check") for a in s.counts]
        return out
    if s.kind == "repeat":
        turn = sum(s.counts)
        total = s.groups * turn
        out = [_fact(_by(s.groups, _sum(*s.counts)), total, "mul")]
        out.append(_fact(_sum(*(_by(s.groups, c) for c in s.counts)), total, "mul"))
        if s.groups * len(s.counts) <= 12:
            out.append(_fact(_sum(*(list(s.counts) * s.groups)), total, "add"))
        return out
    if s.kind == "loose":
        return []
    return list(_group_facts(s))


def _holds(fact: Fact, line: Line) -> bool | str:
    """True when `line` says `fact`; "wrong_remainder" when only what is left over is wrong."""
    said = [canon(s) for s in line.sides]
    wanted = [canon(s) for s in fact.sides]
    if fact.rem is not None and line.remainder is not None:
        quotient = canon(fact.sides[1])
        if said != [wanted[0], quotient]:
            return False
        return True if value_of(line.remainder) == fact.rem else "wrong_remainder"
    if line.remainder is not None or (fact.rem or 0) > 0:
        return False
    left = list(said)
    for side in wanted:
        if side not in left:
            return False
        left.remove(side)
    return all(s in fact.steps for s in left)


def _loose(total: int, line: Line) -> Fact | None:
    """Any true sentence with one side that is, or starts from, the number of things."""

    def starts(node: Node) -> bool:
        if isinstance(node, tuple) and node[0] == "+":
            return starts(cast("tuple[tuple[str, Node], ...]", node[1])[0][1])
        if _is_division(node):
            return starts(cast("Node", cast("tuple[object, ...]", node)[1]))
        return node == total

    if len(line.sides) != 2 or not any(starts(s) for s in line.sides):
        return None
    if canon(line.sides[0]) == canon(line.sides[1]):
        return None
    said = [canon(s) for s in line.sides]
    form: Form = (
        "rem"
        if line.remainder is not None
        else "div"
        if any(_is_division(s) for s in line.sides)
        else "mul"
        if any("×" in _signs_in(s) for s in line.sides)
        else "check"
        if any("-" in s for s in said)
        else "add"
    )
    return Fact(line.sides, frozenset(), form)


def _true(line: Line) -> bool:
    values = [value_of(s) for s in line.sides]
    if line.remainder is not None:
        # "a ÷ b = q r s" and nothing else.
        if len(line.sides) != 2 or not _is_division(line.sides[0]):
            return False
        divided = cast("tuple[str, Node, Node]", line.sides[0])
        a, b = value_of(divided[1]), value_of(divided[2])
        q, s = values[1], value_of(line.remainder)
        if a is None or not b or q is None or s is None:
            return False
        return a == b * q + s and s < b
    return None not in values and len(set(values)) == 1 and len(values) > 1


# ---------------------------------------------------------------- templates


def _fits(template: Sequence[str], tokens: Sequence[str], gaps: Sequence[str]) -> bool:
    """Whether `tokens` are the template with each "?" filled by one gap tile and each "_" by up to two."""
    if not template:
        return True
    reach = {0}
    for want in template:
        after: set[int] = set()
        for at in reach:
            if want == "_":
                after.add(at)
                if at < len(tokens) and tokens[at] in gaps:
                    after.add(at + 1)
                    if at + 1 < len(tokens) and tokens[at + 1] in gaps:
                        after.add(at + 2)
            elif at < len(tokens) and (
                tokens[at] in gaps if want == "?" else tokens[at].isdigit() if want == "#" else tokens[at] == want
            ):
                after.add(at + 1)
        reach = after
    return len(tokens) in reach


def _template(p: TimesParams, slot: Slot) -> tuple[str, ...]:
    return slot.template or p.template


# ---------------------------------------------------------------- rules


@lru_cache(maxsize=256)
def _rule_nodes_of(letters: tuple[str, ...], pairs: tuple[tuple[str, str], ...]) -> tuple[tuple[Node, Node], ...]:
    out = [(_side(a, letters), _side(b, letters)) for a, b in pairs]
    if any(a is None or b is None for a, b in out):
        raise ValueError("an equation of the rule cannot be read")
    return cast("tuple[tuple[Node, Node], ...]", tuple(out))


def _rule_nodes(rule: Rule, pairs: Sequence[tuple[str, str]]) -> tuple[tuple[Node, Node], ...]:
    return _rule_nodes_of(rule.vars, tuple(pairs))


def _all_fit(rule: Rule, values: Mapping[str, int]) -> bool:
    for a, b in _rule_nodes(rule, rule.equations):
        left, right = value_of(a, values), value_of(b, values)
        if left is None or left != right:
            return False
    ops = {"<": int.__lt__, "≤": int.__le__}
    return all(ops[op](values[a], values[b]) for a, op, b in rule.bounds)


@lru_cache(maxsize=64)
def _tuples_of(dumped: str) -> tuple[dict[str, int], ...]:
    rule = Rule.model_validate_json(dumped)
    free = [v for v in rule.vars if v in rule.domain]
    ranges = [range(rule.domain[v][0], rule.domain[v][1] + 1) for v in free]
    derived = [(a, _side(b, rule.vars)) for a, b in rule.equations if a in rule.vars and a not in rule.domain]
    out: list[dict[str, int]] = []
    for chosen in itertools.product(*ranges):
        values = dict(zip(free, chosen, strict=True))
        # One derived letter may need another, so go round until nothing new comes out (a cycle never does).
        pending = list(derived)
        while pending:
            left: list[tuple[str, Node | None]] = []
            for name, node in pending:
                made = value_of(cast("Node", node), values)
                if made is None:
                    left.append((name, node))
                else:
                    values[name] = made
            if len(left) == len(pending):
                break
            pending = left
        if len(values) == len(rule.vars) and _all_fit(rule, values):
            out.append(values)
    return tuple(out)


def _tuples(rule: Rule) -> tuple[dict[str, int], ...]:
    """The numbers that fit the rule, worked out once; the dicts are shared, so never changed."""
    return _tuples_of(rule.model_dump_json())


def _checked_rule(rule: Rule | None) -> None:
    if rule is None:
        raise ValueError("a rule is needed")
    if len(set(rule.vars)) != len(rule.vars) or any(not _VARIABLE.fullmatch(v) for v in rule.vars):
        raise ValueError("variables are single letters or shapes")
    if any(v not in rule.vars or not 0 <= lo <= hi <= _LARGEST for v, (lo, hi) in rule.domain.items()):
        raise ValueError("domain gives ranges for variables")
    if math.prod(hi - lo + 1 for lo, hi in rule.domain.values()) > 20_000:
        raise ValueError("the domain is too large")
    if any(a not in rule.vars or b not in rule.vars for a, _, b in rule.bounds):
        raise ValueError("bounds compare variables")
    _rule_nodes(rule, rule.equations)
    _rule_nodes(rule, rule.printed)
    if not _tuples(rule):
        raise ValueError("no numbers fit the rule")


def _says(line: Line, values: Mapping[str, int]) -> bool:
    if line.remainder is not None:
        if len(line.sides) != 2 or not _is_division(line.sides[0]):
            return False
        divided = cast("tuple[str, Node, Node]", line.sides[0])
        a, b = value_of(divided[1], values), value_of(divided[2], values)
        q, s = value_of(line.sides[1], values), value_of(line.remainder, values)
        if a is None or not b:
            return False
        return divmod(a, b) == (q, s)
    made = [value_of(s, values) for s in line.sides]
    return None not in made and len(set(made)) == 1


def _named(node: Node) -> list[str]:
    if isinstance(node, str):
        return [node]
    if isinstance(node, int):
        return []
    if node[0] == "+":
        return [v for _, c in cast("tuple[tuple[str, Node], ...]", node[1]) for v in _named(c)]
    if node[0] == "×":
        return [v for c in cast("tuple[Node, ...]", node[1]) for v in _named(c)]
    return _named(cast("Node", node[1])) + _named(cast("Node", cast("tuple[object, ...]", node)[2]))


def _line_key(line: Line) -> str:
    sides = [canon(s) for s in line.sides]
    if line.remainder is not None:
        return "=".join(sides) + "r" + canon(line.remainder)
    return "=".join(sorted(sides))


def _is_form_of(rule: Rule, line: Line) -> bool:
    """A rewrite of the rule: true for every tuple, false for some other, with at least two letters, none twice."""
    names = [v for s in (*line.sides, *((line.remainder,) if line.remainder is not None else ())) for v in _named(s)]
    # One name alone holds only for a rule that fixes it ("L = 0"): the search for a counter-example sees to that.
    if len(line.sides) != 2 or not names or (not rule.repeats and len(set(names)) != len(names)):
        return False
    printed = {"=".join(sorted((canon(a), canon(b)))) for a, b in _rule_nodes(rule, rule.printed)}
    if _line_key(line) in printed:
        return False
    tuples = _tuples(rule)
    if not all(_says(line, t) for t in tuples):
        return False
    known = {tuple(sorted(t.items())) for t in tuples}
    for base in tuples[:200]:
        for name, step in itertools.product(rule.vars, (1, -1, 2)):
            other = {**base, name: base[name] + step}
            if other[name] >= 0 and tuple(sorted(other.items())) not in known and not _says(line, other):
                return True
    return False


# ---------------------------------------------------------------- open


def _numbers_in(node: Node) -> list[int]:
    if isinstance(node, int):
        return [node]
    if isinstance(node, str):
        return []
    if node[0] == "+":
        return [v for _, c in cast("tuple[tuple[str, Node], ...]", node[1]) for v in _numbers_in(c)]
    if node[0] == "×":
        return [v for c in cast("tuple[Node, ...]", node[1]) for v in _numbers_in(c)]
    return _numbers_in(cast("Node", node[1])) + _numbers_in(cast("Node", cast("tuple[object, ...]", node)[2]))


def _signs_in(node: Node) -> set[str]:
    if isinstance(node, (int, str)):
        return set()
    if node[0] == "+":
        pairs = cast("tuple[tuple[str, Node], ...]", node[1])
        own = {"+" if s == "+" else "−" for s, _ in pairs[1:]}
        return own.union(*(_signs_in(c) for _, c in pairs))
    if node[0] == "×":
        return {"×"}.union(*(_signs_in(c) for c in cast("tuple[Node, ...]", node[1])))
    return {"÷"} | _signs_in(cast("Node", node[1])) | _signs_in(cast("Node", cast("tuple[object, ...]", node)[2]))


def _numbers_allowed(o: Open, used: Sequence[int]) -> bool:
    if o.count is not None and len(used) != o.count:
        return False
    if o.numbers:
        return sorted(used) == sorted(o.numbers)
    if o.pools:
        orders = [tuple(used)] if o.positional else itertools.permutations(used)
        return len(used) == len(o.pools) and any(
            all(v in pool for v, pool in zip(order, o.pools, strict=True)) for order in orders
        )
    if o.choose is not None:
        left = list(o.from_)
        for value in used:
            if value not in left:
                return False
            left.remove(value)
        return len(used) == o.choose
    return True


def _open_key(o: Open, line: Line) -> str | None:
    """The line's identity when it does what the task asks, else None."""
    if line.remainder is not None or not _true(line):
        return None
    if o.pair_equal:
        if len(line.sides) != 2 or any(isinstance(s, int) for s in line.sides):
            return None
        if canon(line.sides[0]) == canon(line.sides[1]):
            return None
        expressions = list(line.sides)
    else:
        expressions = [s for s in line.sides if not isinstance(s, int)]
        if len(expressions) != 1:
            return None
    if o.value is not None:
        made = value_of(expressions[0])
        if made is None or not RELATIONS[o.relation](made, o.value):
            return None
    if any(_signs_in(e) - set(o.ops) for e in expressions):
        return None
    if not _numbers_allowed(o, [v for e in expressions for v in _numbers_in(e)]):
        return None
    given = {canon(n) for text in o.given if (n := _side(text)) is not None}
    if any(canon(e) in given for e in expressions):
        return None
    return "=".join(sorted(canon(e) for e in expressions)) if o.pair_equal else canon(expressions[0])


def _expressions(numbers: Sequence[int], ops: Sequence[str]) -> Iterator[tuple[list[str], Node]]:
    """Every way of writing these numbers in this order with the signs, with up to one pair of brackets."""
    for chosen in itertools.product(ops, repeat=len(numbers) - 1):
        flat = [str(numbers[0])]
        for op, n in zip(chosen, numbers[1:], strict=True):
            flat += [op, str(n)]
        spans: list[tuple[int, int] | None] = [None]
        spans += [(i, j) for i in range(len(numbers)) for j in range(i + 1, len(numbers)) if j - i < len(numbers) - 1]
        for span in spans:
            tokens = list(flat)
            if span:
                tokens.insert(2 * span[1] + 1, ")")
                tokens.insert(2 * span[0], "(")
            line = parse_line(tokens, largest=_LARGEST)
            if line:
                yield tokens, line.sides[0]


def _number_sets(o: Open) -> Iterator[tuple[int, ...]]:
    if o.numbers:
        yield from dict.fromkeys(itertools.permutations(o.numbers))
    elif o.pools:
        for chosen in itertools.product(*(tuple(dict.fromkeys(pool)) for pool in o.pools)):
            yield from itertools.permutations(chosen)
    elif o.choose is not None:
        yield from itertools.permutations(o.from_, o.choose)
    else:
        if o.value is not None and o.count in (None, 2):
            # A large target is out of reach of small numbers: share it out, or take from above it.
            target = o.value + {"=": 0, "<": -1, ">": 1}[o.relation]
            for a in range(1, 40):
                if target - a >= 0:
                    yield a, target - a
                if target >= 0:
                    yield target + a, a
        for count in (o.count,) if o.count else (2, 3):
            yield from itertools.product(range(1, 13), repeat=count)


def _open_lines(o: Open, numbers: tuple[int, ...]) -> Iterator[tuple[Line, list[str]] | None]:
    """Candidate lines using these numbers in this order: a sum and its value, or two sides sharing them out.
    None for one tried and thrown away, so the caller's budget is charged for it too."""
    if o.pair_equal:
        for cut in range(2, len(numbers) - 1):
            right = list(_expressions(numbers[cut:], o.ops))
            for a, x in _expressions(numbers[:cut], o.ops):
                for b, y in right:
                    yield Line((x, y)), [*a, "=", *b]
        return
    for tokens, node in _expressions(numbers, o.ops):
        value = value_of(node)
        if value is not None and value <= _LARGEST:
            yield Line((node, value)), [*tokens, "=", str(value)]
        else:
            yield None


def _open_example(o: Open, need: int) -> list[list[str]]:
    found: dict[str, list[str]] = {}
    budget = _BUDGET
    # A pair of sums needs four numbers to share between them.
    sets = _number_sets(o.model_copy(update={"count": o.count or 4}) if o.pair_equal else o)
    for numbers in sets:
        for made in _open_lines(o, numbers):
            budget -= 1
            if made is not None:
                key = _open_key(o, made[0])
                if key is not None:
                    found.setdefault(key, made[1])
            if len(found) >= need or budget <= 0:
                return list(found.values())[:need]
    return list(found.values())


# ---------------------------------------------------------------- colouring


def _colour_rows(c: ColourFirst) -> list[list[str]]:
    return [list(r) for r in c.rows] or [[o.id for o in c.objects]]


def _sheet(c: ColourFirst) -> surface.CanvasParams:
    return surface.CanvasParams(
        scene=surface.Scene(objects=list(c.objects)),
        tools=["pen", "fill", "eraser"],
        inks=list(c.inks),
        tasks=[surface.ColourTask(id="c", targets=[o.id for o in c.objects], rule="any")],
    )


def _coloured(c: ColourFirst, events: object) -> list[Structure] | None:
    """Each row's two counts from the pupil's colouring, or None when a row lacks a colour."""
    try:
        result = surface.interpret(_sheet(c), {"kind": "canvas", "version": 1, "events": events})
    except surface.InkError:
        return None
    colours = cast("dict[str, str]", result.tasks[0].facts.get("colours", {}))
    out: list[Structure] = []
    for row in _colour_rows(c):
        counts = tuple(sum(colours.get(i) == ink for i in row) for ink in c.inks)
        if min(counts) < c.min_each or sum(counts) != len(row):
            return None
        out.append(Structure(kind="parts", counts=counts))
    return out


# ---------------------------------------------------------------- judging


@dataclass
class Judged:
    faults: list[str | None]  # one per line or own column; None for blank or good
    good: list[tuple[int | None, Form | None]]  # for each good line: its picture and form
    missing: str | None = None


def _caps(p: TimesParams, structures: Sequence[Structure]) -> dict[int | None, Require]:
    """What is asked of each picture, capped at what it has."""
    want = p.require or Require(min=len(p.slots) or 1)
    if p.task != "picture":
        return {None: want if p.require else Require(min=len(p.slots) or 1)}
    named = sorted({s.structure for s in p.lines if s.structure is not None})
    out: dict[int | None, Require] = {}
    for index in named or [None]:
        chosen = structures if index is None else [structures[index]]
        if any(s.kind == "loose" for s in chosen):
            out[index] = want
            continue
        facts = {
            "".join(_fact_tokens(f)) if p.ordered else f.key: f
            for s in chosen
            for found in _facts(s)
            for f in (_orders(found) if p.ordered else [found])
            if not p.forms or f.form in p.forms
        }
        if p.require is None:
            here = sum(1 for s in p.lines if s.structure == index) if index is not None else len(p.slots) or 1
            out[index] = Require(min=min(here, len(facts)))
            continue
        have = {form: sum(f.form == form for f in facts.values()) for form in ("add", "mul", "div", "check", "rem")}
        capped = {form: min(getattr(want, form), n) for form, n in have.items()}
        out[index] = Require(min=min(want.min, len(facts)), **capped)
    return out


def _short(want: Require, good: Sequence[str | None]) -> bool:
    return len(good) < want.min or any(
        good.count(form) < getattr(want, form) for form in ("add", "mul", "div", "check", "rem")
    )


def _judge_line(
    p: TimesParams, slot: Slot, tokens: list[str], structures: Sequence[Structure]
) -> tuple[str | None, str | None, int | None, Form | None]:
    """(fault, identity, picture, form) of one written line."""
    letters = p.rule.vars if p.rule else ()
    if p.task in ("signs", "story", "open") and any(t in _COMPARE for t in tokens):
        return _judge_comparison(p, slot, tokens)
    line = parse_line(tokens, letters, "rem" if p.task == "rule" else "r", _LARGEST)
    if line is None or len(line.sides) < (1 if p.bare else 2):
        return "invalid_value", None, None, None
    if not _fits(_template(p, slot), tokens, p.gap_tiles):
        return "wrong_form", None, None, None
    if p.task == "rule":
        rule = cast("Rule", p.rule)
        if not _is_form_of(rule, line):
            return "not_a_rule", None, None, None
        return None, "".join(tokens) if p.ordered else _line_key(line), None, None
    if len(line.sides) == 1:
        for number, entry in enumerate(p.entries):
            nodes = cast("list[Node]", _accepted(entry))
            if len(nodes) == 1 and canon(nodes[0]) == canon(line.sides[0]) and not _bracket_fault(entry, tokens):
                return None, f"a{number}", None, None
        return "not_in_picture", None, None, None
    if not _true(line):
        return "false_equation", None, None, None
    if p.task == "signs":
        return None, _written_key(tokens) if p.ordered else _line_key(line), None, None
    if p.task == "open":
        key = _open_key(cast("Open", p.open), line)
        if key is not None and p.ordered:
            key = _written_key(tokens)
        return (None, key, None, None) if key is not None else ("wrong_form", None, None, None)
    if p.task == "story":
        value = value_of(line.sides[-1])
        refused: str | None = None
        for number, entry in enumerate(p.entries):
            if isinstance(entry, str) and any(sign in entry for sign in _COMPARE):
                continue
            nodes = cast("list[Node]", _accepted(entry))
            if isinstance(entry, (str, Expression)):
                node = nodes[0]
                steps = {canon(n) for n in _reductions(node)}
                ends = value_of(node)
                if ends is None:
                    divided = cast("tuple[str, Node, Node]", node)
                    a, b = cast("int", value_of(divided[1])), cast("int", value_of(divided[2]))
                    said = [canon(s) for s in line.sides]
                    matched = b > 0 and said == [canon(node), str(a // b)] and line.remainder == a % b
                else:
                    said = [canon(s) for s in line.sides]
                    matched = canon(node) in said and all(s in steps for s in said) and isinstance(line.sides[-1], int)
                    matched = matched and value == ends
            else:
                matched = sorted(canon(s) for s in line.sides) == sorted(canon(n) for n in nodes)
            if matched:
                refused = _bracket_fault(entry, tokens)
                if refused is None:
                    return None, f"a{number}", None, None
        if refused:
            return refused, None, None, None
        if any(t in ("(", ")") for t in tokens):
            return "not_in_picture", None, None, None
        brackets = any("(" in _entry_text(e) for e in p.entries)
        return ("needs_brackets" if brackets else "not_in_picture"), None, None, None
    chosen = range(len(structures)) if slot.structure is None else (slot.structure,)
    fault = "not_in_picture"
    for index in chosen:
        picture = structures[index]
        if picture.kind == "loose":
            found = _loose(cast("int", picture.total), line)
            facts = [found] if found else []
        else:
            facts = _facts(picture)
        for fact in facts:
            held = True if picture.kind == "loose" else _holds(fact, line)
            if held == "wrong_remainder":
                fault = "wrong_remainder"
            if held is True:
                if p.forms and fact.form not in p.forms:
                    return "wrong_form", None, None, None
                return None, _written_key(tokens) if p.ordered else fact.key, slot.structure, fact.form
        joined = _chain(facts, line)
        if joined is not None and (not p.forms or joined.form in p.forms):
            return None, _written_key(tokens) if p.ordered else joined.key, slot.structure, joined.form
    return fault, None, None, None


def _entry_text(entry: Accept) -> str:
    return entry if isinstance(entry, str) else entry.expr if isinstance(entry, Expression) else " ".join(entry.sides)


def _bracket_fault(entry: Accept, tokens: Sequence[str]) -> str | None:
    """`canon` drops redundant brackets, so where the book asks about them the tiles themselves are looked at."""
    if isinstance(entry, str) or entry.brackets is None:
        return None
    if entry.brackets == "required":
        return None if "(" in tokens else "needs_brackets"
    return "wrong_form" if "(" in tokens else None


def _written_key(tokens: Sequence[str]) -> str:
    """A line as written, but the same read from either end."""
    return "=".join(sorted("".join(tokens).split("=")))


def _chain(facts: Sequence[Fact], line: Line) -> Fact | None:
    """ "7+7+7+7=4×7=28": three or more sides, each a side of some fact of this picture and all one value."""
    if len(line.sides) < 3 or line.remainder is not None:
        return None
    sides = {canon(s): f for f in facts if f.rem is None for s in f.sides if not isinstance(s, int)}
    total = {canon(s) for f in facts if f.rem is None for s in f.sides if isinstance(s, int)}
    said = [canon(s) for s in line.sides]
    if len(set(said)) != len(said) or not all(s in sides or s in total for s in said):
        return None
    named = [sides[s] for s in said if s in sides]
    if not named:
        return None
    return Fact(line.sides, frozenset(), named[0].form)


def _judge_comparison(p: TimesParams, slot: Slot, tokens: list[str]) -> tuple[str | None, str | None, int | None, None]:
    compared = _comparison(tokens)
    if compared is None:
        return "invalid_value", None, None, None
    if not _fits(_template(p, slot), tokens, p.gap_tiles):
        return "wrong_form", None, None, None
    if not _compared_true(*compared):
        return "false_equation", None, None, None
    key = _compared_key(*compared)
    if p.task == "signs":
        return None, key, None, None
    if p.task == "story":
        for number, entry in enumerate(p.entries):
            if isinstance(entry, str) and any(sign in entry for sign in _COMPARE):
                wanted = _comparison(["−" if t == "-" else t for t in _NAME.findall(entry)])
                if wanted is not None and _compared_key(*wanted) == key:
                    return None, f"a{number}", None, None
        return "not_in_picture", None, None, None
    # open: "expression > target"
    o = cast("Open", p.open)
    sign, left, right = compared
    if isinstance(left, int):
        sign, left, right = {"<": ">", ">": "<", "≤": "≥", "≥": "≤"}[sign], right, left
    fits = sign == o.relation and right == o.value and not isinstance(left, int)
    fits = fits and not _signs_in(left) - set(o.ops) and _numbers_allowed(o, _numbers_in(left))
    if not fits or canon(left) in {canon(n) for text in o.given if (n := _side(text)) is not None}:
        return "wrong_form", None, None, None
    return None, canon(left), None, None


def _judge(p: TimesParams, response: Mapping[str, object]) -> Judged | str:
    """What is wrong with each line, or why the response cannot be read at all."""
    if p.task == "table":
        return _judge_table(cast("Table", p.table), response)
    raw = as_list(response.get("lines"), _MAX_LINES)
    if raw is None:
        return "invalid_value"
    slots = p.lines
    if len(raw) > max(len(slots), _MAX_LINES if not p.slots else len(slots)):
        return "invalid_value"
    structures: Sequence[Structure] = p.structures
    if p.colour_first is not None:
        coloured = _coloured(p.colour_first, response.get("events"))
        if coloured is None:
            return "not_coloured"
        structures = coloured
    faults: list[str | None] = []
    good: list[tuple[int | None, Form | None]] = []
    seen: set[str] = set()
    results: set[int | None] = set()
    for number, item in enumerate(raw):
        tokens = as_list(item, MAX_LINE)
        if tokens is None or not all(isinstance(t, str) and len(t) <= 6 for t in tokens):
            return "invalid_value"
        if not tokens:
            faults.append(None)
            continue
        slot = slots[number] if number < len(slots) else Slot()
        words = ["−" if t == "-" else t for t in (*slot.stem, *cast("list[str]", tokens))]
        fault, key, picture, form = _judge_line(p, slot, words, structures)
        if fault is None:
            if key in seen:
                fault = "repeat"
            else:
                seen.add(cast("str", key))
                if p.differ:
                    line = parse_line(words, largest=_LARGEST)
                    value = None if line is None else value_of(line.sides[-1])
                    if value in results:
                        fault = "same_results"
                    results.add(value)
                if fault is None and not _is_optional(p, words):
                    good.append((picture, form))
        faults.append(fault)
    judged = Judged(faults, good)
    if p.methods:
        wanted = [{f"a{p.entries.index(e)}" for e in method} for method in p.methods]
        judged.missing = None if any(w <= seen for w in wanted) else "incomplete"
        return judged
    for index, want in _caps(p, structures).items():
        if _short(want, [form for picture, form in good if index is None or picture == index]):
            judged.missing = "incomplete"
    return judged


def _is_optional(p: TimesParams, tokens: Sequence[str]) -> bool:
    if p.task != "open" or p.open is None or not p.open.optional:
        return False
    line = parse_line(list(tokens), largest=_LARGEST)
    optional = {canon(n) for text in p.open.optional if (n := _side(text)) is not None}
    return line is not None and any(canon(s) in optional for s in line.sides)


def _judge_table(table: Table, response: Mapping[str, object]) -> Judged | str:
    columns = as_list(response.get("columns"), 12)
    if columns is None:
        return "invalid_value"
    seen = {tuple(sorted(c.items())) for c in table.printed}
    faults: list[str | None] = []
    good: list[tuple[int | None, Form | None]] = []
    for raw in columns:
        column = as_map(raw, 4)
        if column is None or set(column) - set(table.rows):
            return "invalid_value"
        if all(v is None for v in column.values()):
            faults.append(None)
            continue
        if not all(type(column.get(r)) is int and 0 <= cast("int", column[r]) <= 100_000 for r in table.rows):
            faults.append("own_column")
            continue
        values = cast("dict[str, int]", column)
        key = tuple(sorted(values.items()))
        if not _all_fit(table.rule, values):
            faults.append("own_column")
        elif key in seen:
            faults.append("repeat")
        else:
            seen.add(key)
            good.append((None, None))
            faults.append(None)
    return Judged(faults, good, "incomplete" if len(good) < table.own else None)


def check_times(p: TimesParams, response: object) -> Verdict:
    """Judge an untrusted response; never raises."""
    answer = as_map(response)
    if answer is None:
        return Verdict(False, 0.0, "invalid_value")
    judged = _judge(p, answer)
    if isinstance(judged, str):
        return Verdict(False, 0.0, judged)
    wrong = [f for f in judged.faults if f]
    reason = wrong[0] if wrong else judged.missing
    if reason is None:
        return Verdict(True, 1.0)
    return Verdict(False, min(0.9, len(judged.good) / (len(judged.good) + len(wrong) + 1)), reason)


def times_feedback(p: TimesParams, response: object) -> list[tuple[Literal["correct", "wrong"] | None, str]]:
    """A status and a sentence for each line; none says a group count, size or result."""
    answer = as_map(response)
    judged = None if answer is None else _judge(p, answer)
    if judged is None or isinstance(judged, str):
        return [(None, MESSAGES.get(judged or "", ""))] * len(p.lines)
    given = cast("Mapping[str, object]", answer)
    raw = cast("list[object]", given["columns" if p.task == "table" else "lines"])
    out: list[tuple[Literal["correct", "wrong"] | None, str]] = []
    for item, fault in zip(raw, judged.faults, strict=True):
        out.append(("wrong", MESSAGES[fault]) if fault else ("correct" if item else None, ""))
    return out


# ---------------------------------------------------------------- an answer


def _written(node: Node, inside: str = "") -> list[str]:
    """A node as tiles, with the brackets it needs."""
    if isinstance(node, (int, str)):
        return [str(node)]
    if node[0] == "+":
        tokens: list[str] = []
        for at, (sign, child) in enumerate(cast("tuple[tuple[str, Node], ...]", node[1])):
            if at:
                tokens.append("+" if sign == "+" else "−")
            tokens += _written(child, "+" if sign == "+" else "-")
        return ["(", *tokens, ")"] if inside in ("×", "-") else tokens
    if node[0] == "×":
        a = cast("tuple[Node, ...]", node[1])
        tokens = _written(a[0], "×")
        for child in a[1:]:
            inner = _written(child, "×")
            # "4×6÷3" reads left to right, so a division as a later factor keeps its brackets.
            tokens += ["×", "(", *inner, ")"] if isinstance(child, tuple) and child[0] == "÷" else ["×", *inner]
        return tokens
    left, right = cast("Node", node[1]), cast("Node", cast("tuple[object, ...]", node)[2])
    bracket = isinstance(right, tuple)
    tail = ["(", *_written(right), ")"] if bracket else _written(right)
    return [*_written(left, "×"), "÷", *tail]


def _fact_tokens(fact: Fact) -> list[str]:
    out = [*_written(fact.sides[0]), "=", *_written(fact.sides[1])]
    return [*out, "r", str(fact.rem)] if fact.rem else out


def _fill_template(
    p: TimesParams, template: Sequence[str], seen: set[str], results: set[int | None], stem: Sequence[str] = ()
) -> list[str]:
    """A true filling of a template not written yet, searching the gaps within the budget."""
    choices: list[list[tuple[str, ...]]] = []
    for want in template:
        if want == "#":
            choices.append([("#",)])
        elif want == "?":
            choices.append([(t,) for t in p.gap_tiles])
        elif want == "_":
            choices.append([(), *((t,) for t in p.gap_tiles), *itertools.product(p.gap_tiles, repeat=2)])
        else:
            choices.append([(want,)])
    for chosen in itertools.islice(itertools.product(*choices), _BUDGET):
        tokens = [t for part in chosen for t in part]
        if "#" in tokens:
            # A typed result is worked out from what stands on the other side of the sign before it.
            at = tokens.index("#")
            made = parse_line(tokens[: at - 1], largest=_LARGEST) if at > 1 else None
            value = None if made is None or len(made.sides) != 1 else value_of(made.sides[0])
            if value is None:
                continue
            tokens[at] = str(value)
        compared = _comparison(tokens)
        if compared is not None:
            key, result = _compared_key(*compared), value_of(compared[1])
            if not _compared_true(*compared):
                continue
        else:
            line = parse_line(tokens, largest=_LARGEST)
            if line is None or len(line.sides) < 2 or not _true(line):
                continue
            key, result = _line_key(line), value_of(line.sides[-1])
        if key in seen or (p.differ and result in results):
            continue
        seen.add(key)
        results.add(result)
        return tokens[len(stem) :]
    return []


def _rule_lines(rule: Rule, need: int, stem: Sequence[str] = ()) -> list[list[str]]:
    """Rewrites of the rule: a letter or number against two others, then the remainder form."""
    constants = sorted({n for a, b in _rule_nodes(rule, (*rule.equations, *rule.printed)) for n in
                        (*_numbers_in(a), *_numbers_in(b))})[:3]  # fmt: skip
    atoms = [*rule.vars, *(str(c) for c in constants)]
    signs = ("+", "−", "×", "÷")
    small = [[a] for a in atoms] + [[a, s, b] for a, s, b in itertools.product(atoms, signs, atoms)]
    lefts = [list(stem[:-1])] if stem else [[a] for a in atoms]
    longer = [[*two, s, c] for two, s, c in itertools.product(small[len(atoms) :], signs, atoms)]
    found: dict[str, list[str]] = {}
    budget = _BUDGET
    for right in [*small, *longer]:
        for left in lefts:
            budget -= 1
            tokens = [*left, "=", *right]
            line = cast("Line", parse_line(tokens, rule.vars, "rem", _LARGEST))
            key = _line_key(line)
            if key not in found and _is_form_of(rule, line):
                found[key] = tokens
                if len(found) >= need:
                    return list(found.values())
            if budget <= 0:
                return list(found.values())
    return list(found.values())


def _loose_pool(total: int, forms: Sequence[Form]) -> list[tuple[str | None, str | None, list[str]]]:
    """Sentences about a loose set, each with the form and identity the checker gives it."""
    small = range(1, min(total, 12))
    divisors = [a for a in range(1, total + 1) if total % a == 0]
    lines = [f"{total} − {a} = {total - a}" for a in small]
    lines += [f"{a} + {total - a} = {total}" for a in small]
    lines += [f"{total} ÷ {a} = {total // a}" for a in divisors]
    lines += [f"{a} × {total // a} = {total}" for a in divisors]
    # A divisor above the total leaves a quotient of nought, which the smallest sets need.
    remainders = [*range(2, min(total, 20)), *range(total + 1, total + 9)]
    lines += [f"{total} ÷ {a} = {total // a} r {total % a}" for a in remainders if total % a]
    # A small or prime number has few products of two numbers: more factors and bracketed ones make up a quota.
    lines += [" × ".join([str(total), *["1"] * n]) + f" = {total}" for n in range(1, 9)]
    lines += [f"( {x} + {a - x} ) × {total // a} = {total}" for a in divisors for x in range(1, min(a, 9))]
    pool: list[tuple[str | None, str | None, list[str]]] = []
    for text in lines:
        tokens = text.split()
        line = parse_line(tokens)
        fact = _loose(total, line) if line and _true(line) else None
        if fact and (not forms or fact.form in forms):
            pool.append((fact.form, fact.key, tokens))
    return pool


def example_times(p: TimesParams) -> dict[str, Any]:
    """A response meeting the requirement (when the question allows one)."""
    if p.task == "table":
        table = cast("Table", p.table)
        printed = [tuple(sorted(c.items())) for c in table.printed]
        spare = (dict(t) for t in _tuples(table.rule) if tuple(sorted(t.items())) not in printed)
        return {"columns": list(itertools.islice(spare, table.own))}
    events: list[dict[str, Any]] = []
    structures: Sequence[Structure] = p.structures
    if p.colour_first is not None:
        c = p.colour_first
        for row in _colour_rows(c):
            for at, ident in enumerate(row):
                ink = c.inks[0 if at < max(c.min_each, len(row) // 2) else 1]
                events.append({"seq": len(events) + 1, "t": 0, "type": "fill", "object": ident, "ink": ink})
        structures = _coloured(c, events) or []
    slots = p.lines
    lines: list[list[str]] = [[] for _ in slots]
    if p.task == "signs":
        seen: set[str] = set()
        results: set[int | None] = set()
        lines = [_fill_template(p, _template(p, s), seen, results, s.stem) for s in slots]
    elif p.task == "open":
        want = _caps(p, structures)[None]
        o = cast("Open", p.open)
        lines = _open_example(o, want.min or 1)
        if o.relation != "=":
            # Said as a comparison with the target, not as a worked-out value.
            lines = [[*line[: line.index("=")], o.relation, str(o.value)] for line in lines]
    elif p.task == "rule":
        rule, need = cast("Rule", p.rule), _caps(p, structures)[None].min or 1
        if not any(s.stem for s in slots):
            lines = _rule_lines(rule, need)
        else:
            written: list[list[str]] = []
            for at, slot in enumerate(slots):
                spare = _rule_lines(rule, len(slots), slot.stem)
                line: list[str] = next((t for t in spare if t not in written and need > 0), list[str]())
                written.append(line)
                need -= bool(line)
                lines[at] = line[len(slot.stem) :]
    elif p.task == "story":
        need = len(p.methods[0]) if p.methods else _caps(p, structures)[None].min or 1
        options: list[list[str]] = []
        for entry in p.methods[0] if p.methods else p.accept:
            nodes = cast("list[Node]", _accepted(entry))
            if isinstance(entry, str) and any(sign in entry for sign in _COMPARE):
                options.append(["−" if t == "-" else t for t in _NAME.findall(entry)])
            elif isinstance(entry, Expression):
                # As authored: `_written` would drop the brackets the book asks for.
                words = ["−" if t == "-" else t for t in _NAME.findall(entry.expr)]
                made = value_of(nodes[0])
                options.append(words if p.bare else [*words, "=", str(made)] if made is not None else [])
            elif p.bare and len(nodes) == 1:
                options.append(_written(nodes[0]))
            elif isinstance(entry, Sides):
                options.append([*_written(nodes[0]), "=", *_written(nodes[1])])
            elif (value := value_of(nodes[0])) is not None:
                options.append([*_written(nodes[0]), "=", str(value)])
            else:
                divided = cast("tuple[str, Node, Node]", nodes[0])
                a, b = cast("int", value_of(divided[1])), cast("int", value_of(divided[2]))
                options.append([*_written(nodes[0]), "=", str(a // b), "r", str(a % b)] if b else [])
        free = list(range(len(slots)))
        for tokens in options:
            if not need:
                break
            if not tokens:
                continue
            at = next(
                (
                    i
                    for i in free
                    if tokens[: len(slots[i].stem)] == list(slots[i].stem)
                    and _fits(_template(p, slots[i]), tokens, p.gap_tiles)
                ),
                None,
            )
            if at is not None:
                free.remove(at)
                lines[at] = tokens[len(slots[at].stem) :]
                need -= 1
    else:
        caps = _caps(p, structures)
        used: set[str] = set()
        for index, want in caps.items():
            here = [i for i, s in enumerate(slots) if index is None or s.structure == index]
            chosen = structures if index is None else [structures[index]]
            pool: list[tuple[str | None, str | None, list[str]]] = []
            for picture in chosen:
                if picture.kind == "loose":
                    pool += _loose_pool(cast("int", picture.total), p.forms)
                else:
                    found = [f for fact in _facts(picture) for f in (_orders(fact) if p.ordered else [fact])]
                    pool += [
                        (f.form, "".join(_fact_tokens(f)) if p.ordered else f.key, _fact_tokens(f))
                        for f in found
                        if not p.forms or f.form in p.forms
                    ]
            got: list[str | None] = []
            for at in here:
                for form, key, tokens in sorted(
                    pool, key=lambda o: got.count(o[0]) >= (getattr(want, o[0]) if o[0] else 0)
                ):
                    stem = slots[at].stem
                    if stem and "r" not in tokens:
                        # "15 =" is finished by the fact read from its other end.
                        cut = tokens.index("=")
                        turned = [*tokens[cut + 1 :], "=", *tokens[:cut]]
                        tokens = turned if turned[: len(stem)] == list(stem) else tokens
                    fits = tokens[: len(stem)] == list(stem) and _fits(_template(p, slots[at]), tokens, p.gap_tiles)
                    if key is not None and key not in used and fits and _short(want, got):
                        used.add(key)
                        got.append(form)
                        lines[at] = tokens[len(stem) :]
                        break
    out: dict[str, Any] = {"lines": lines}
    if p.colour_first is not None:
        out["events"] = events
    return out


def times_stimulus(p: TimesParams) -> dict[str, Any]:
    """What the board draws: never a count of groups, a total or what is accepted."""
    tiles = [str(n) for n in range(10)] + ["+", "−", "×", "÷", "=", "(", ")"]
    if p.task == "rule":
        tiles += [*cast("Rule", p.rule).vars, "rem"]
    elif p.task in ("picture", "story"):
        tiles.append("r")
    if p.task == "story":
        used = [sign for sign in _COMPARE if any(sign in _entry_text(e) for e in p.entries)]
        if used:
            tiles += list(dict.fromkeys(["<", ">", *used]))
    if p.task == "open" and p.open is not None and p.open.relation != "=":
        tiles += ["<", ">"]
    out: dict[str, Any] = {
        "kind": "equation_from_picture",
        "mode": "times",
        "task": p.task,
        "instruction": p.instruction,
        "tiles": tiles,
        "slots": [
            {
                **({"template": list(_template(p, s))} if _template(p, s) else {}),
                **({"picture": s.structure} if s.structure is not None else {}),
                **({"stem": list(s.stem)} if s.stem else {}),
            }
            for s in p.lines
        ],
    }
    if p.task == "signs":
        out["tiles"] = out["gap_tiles"] = list(p.gap_tiles)
    if p.scene is not None:
        out["scene"] = p.scene
    if p.text:
        out["text"] = p.text
    if p.table is not None:
        out["table"] = {"rows": list(p.table.rows), "printed": list(p.table.printed), "own": p.table.own}
    if p.colour_first is not None:
        c = p.colour_first
        out["colour_first"] = {"canvas": surface.stimulus(_sheet(c)), "rows": _colour_rows(c)}
    return json.loads(json.dumps(out))
