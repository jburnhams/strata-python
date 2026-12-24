"""Addition and subtraction sentences as tile lists: parse, judge true, and give one canonical spelling.

Shared by the MEP `equation-from-picture`, `part-whole` and `word-problem-story` families so that "5 = 2 + 3" and
"2 + 3 = 5" are one fact everywhere. A sentence is a list of tokens (whole numbers, "+", "-" or "−", and exactly one
"="); numbers and signs alternate. Input is untrusted, so everything is bounded and `parse` never raises.
Standard library only."""

# ruff: noqa: RUF001, RUF002, RUF003, S105
# The minus sign is the tile the learner sees; "token" is a sentence token, not a secret.

from __future__ import annotations

import operator
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import cast

__all__ = [
    "MAX_LINE",
    "MAX_NUMBER",
    "MAX_TOKENS",
    "RELATIONS",
    "Line",
    "Node",
    "Sentence",
    "Side",
    "Statement",
    "canon",
    "parse",
    "parse_line",
    "parse_statement",
    "value_of",
]

MAX_TOKENS = 25
MAX_NUMBER = 1000
_MINUS = ("-", "−")
RELATIONS: dict[str, Callable[[int, int], bool]] = {
    "=": operator.eq,
    "<": operator.lt,
    ">": operator.gt,
    "≤": operator.le,
    "≥": operator.ge,
    "≠": operator.ne,
}
_MIRROR = {"=": "=", ">": "<", "≥": "≤"}
_FLIP = {"<": ">", "≤": "≥", "≠": "≠"}


@dataclass(frozen=True)
class Side:
    """One side of "=": the numbers in order and the sign before each number after the first."""

    terms: tuple[int, ...]
    signs: tuple[str, ...]  # "+" or "-", one fewer than the terms

    @property
    def value(self) -> int:
        total = self.terms[0]
        for sign, term in zip(self.signs, self.terms[1:], strict=True):
            total += term if sign == "+" else -term
        return total

    def text(self) -> str:
        out = str(self.terms[0])
        for sign, term in zip(self.signs, self.terms[1:], strict=True):
            out += f"{sign}{term}"
        return out


@dataclass(frozen=True)
class Sentence:
    """`left = right`."""

    left: Side
    right: Side

    @property
    def true(self) -> bool:
        return self.left.value == self.right.value

    def canonical(self) -> str:
        """The same for a sentence and its mirror image ("5=2+3" and "2+3=5"); addend order is kept."""
        a, b = sorted((self.left, self.right), key=lambda s: (-len(s.terms), s.text()))
        return f"{a.text()}={b.text()}"

    @property
    def subtracts(self) -> bool:
        return "-" in self.left.signs or "-" in self.right.signs


def _number(token: object, symbols: Mapping[str, int], largest: int = MAX_NUMBER) -> int | None:
    if type(token) is int:
        return token if 0 <= token <= largest else None
    if not isinstance(token, str):
        return None
    if token in symbols:
        return symbols[token]
    if not (1 <= len(token) <= len(str(largest)) and token.isascii() and token.isdigit()):
        return None
    value = int(token)
    return value if value <= largest else None


def parse(tokens: object, symbols: Mapping[str, int] | None = None) -> Sentence | None:
    """The sentence a token list spells, or None if it is not one. `symbols` names stand for numbers."""
    if not isinstance(tokens, (list, tuple)):
        return None
    items = cast("Sequence[object]", tokens)
    if not 3 <= len(items) <= MAX_TOKENS:
        return None
    sides: list[Side] = []
    terms: list[int] = []
    signs: list[str] = []
    want_number = True
    for token in items:
        if want_number:
            value = _number(token, symbols or {})
            if value is None:
                return None
            terms.append(value)
            want_number = False
            continue
        if token == "+":
            signs.append("+")
        elif token in _MINUS:
            signs.append("-")
        elif token == "=" and not sides:
            sides.append(Side(tuple(terms), tuple(signs)))
            terms, signs = [], []
        else:
            return None
        want_number = True
    if want_number or len(sides) != 1:
        return None
    return Sentence(sides[0], Side(tuple(terms), tuple(signs)))


@dataclass(frozen=True)
class Statement:
    """Sides joined by relations: a sentence, a chain ("13<15<20") or, with no relation, an expression."""

    sides: tuple[Side, ...]
    relations: tuple[str, ...]  # one fewer than the sides

    @property
    def true(self) -> bool:
        values = [s.value for s in self.sides]
        return all(RELATIONS[r](a, b) for a, r, b in zip(values[:-1], self.relations, values[1:], strict=True))

    def canonical(self, ordered: bool = False) -> str:
        """The same for a statement and its mirror ("1<2" and "2>1"); addend order counts only when `ordered`."""

        def text(side: Side) -> str:
            if ordered or "-" in side.signs:
                return side.text()
            return "+".join(str(t) for t in sorted(side.terms))

        parts = [text(s) for s in self.sides]
        relations = list(self.relations)
        if all(r in (">", "≥", "=") for r in relations) and any(r != "=" for r in relations):
            parts.reverse()
            relations = [_MIRROR[r] for r in reversed(relations)]
        elif all(r in ("=", "≠") for r in relations) and len(set(relations)) <= 1:
            parts.sort()

        def joined(sides: list[str], signs: list[str]) -> str:
            return sides[0] + "".join(r + p for r, p in zip(signs, sides[1:], strict=True))

        down = any(r in (">", "≥") for r in relations)
        up = any(r in ("<", "≤") for r in relations)
        if (up and down) or ("≠" in relations and len(set(relations)) > 1):
            # "1<3>2" and "2<3>1", or "1<2≠3" and "3≠2>1", are each other read backwards.
            back = [_MIRROR.get(r, _FLIP.get(r, r)) for r in reversed(relations)]
            return min(joined(parts, relations), joined(parts[::-1], back))
        return joined(parts, relations)


def parse_statement(tokens: object) -> Statement | None:
    """Like `parse`, with any of the `RELATIONS` any number of times; None if the tokens spell no statement."""
    if not isinstance(tokens, (list, tuple)):
        return None
    items = cast("Sequence[object]", tokens)
    if not 1 <= len(items) <= MAX_TOKENS:
        return None
    sides: list[Side] = []
    relations: list[str] = []
    terms: list[int] = []
    signs: list[str] = []
    for at, token in enumerate(items):
        if at % 2 == 0:
            value = _number(token, {})
            if value is None:
                return None
            terms.append(value)
        elif token == "+":
            signs.append("+")
        elif token in _MINUS:
            signs.append("-")
        elif isinstance(token, str) and token in RELATIONS:
            sides.append(Side(tuple(terms), tuple(signs)))
            relations.append(token)
            terms, signs = [], []
        else:
            return None
    if len(items) % 2 == 0:
        return None
    sides.append(Side(tuple(terms), tuple(signs)))
    return Statement(tuple(sides), tuple(relations))


# ---------------------------------------------------------------- four operations, brackets, remainders

MAX_LINE = 41
_TIMES = ("×", "x", "*")
_DIVIDE = ("÷", "/")

# A number, a letter, ("+", ((sign, node), ...)), ("×", (node, ...)) or ("÷", dividend, divisor).
Node = int | str | tuple[str, object] | tuple[str, object, object]


@dataclass(frozen=True)
class Line:
    """Sides joined by "=", perhaps ending in a remainder after the last side."""

    sides: tuple[Node, ...]
    remainder: Node | None = None


def parse_line(
    tokens: object, letters: Sequence[str] = (), remainder: str = "r", largest: int = MAX_NUMBER
) -> Line | None:
    """Expressions with + - × ÷ and brackets joined by "=", normal precedence; "`remainder` s" may end the last side.
    `letters` are names that may stand for numbers ("x" among
    them is then a letter, not a times sign) and no number passes `largest`. At most `MAX_LINE` tokens; never raises."""
    if not isinstance(tokens, (list, tuple)):
        return None
    items = cast("Sequence[object]", tokens)
    if not 1 <= len(items) <= MAX_LINE:
        return None
    at = 0
    times = tuple(t for t in _TIMES if t not in letters)

    def peek() -> object:
        return items[at] if at < len(items) else None

    def atom() -> Node | None:
        nonlocal at
        token = peek()
        at += 1
        if token == "(":
            inner = side()
            if inner is None or peek() != ")":
                return None
            at += 1
            return inner
        if isinstance(token, str) and token in letters:
            return token
        return _number(token, {}, largest)

    def term() -> Node | None:
        nonlocal at
        node = atom()
        while node is not None and isinstance(peek(), str) and peek() in (*times, *_DIVIDE):
            sign = peek()
            at += 1
            other = atom()
            if other is None:
                return None
            node = ("÷", node, other) if sign in _DIVIDE else ("×", (node, other))
        return node

    def side() -> Node | None:
        nonlocal at
        first = term()
        if first is None:
            return None
        terms: list[tuple[str, Node]] = [("+", first)]
        while isinstance(peek(), str) and peek() in ("+", *_MINUS):
            sign = "+" if peek() == "+" else "-"
            at += 1
            other = term()
            if other is None:
                return None
            terms.append((sign, other))
        return first if len(terms) == 1 else ("+", tuple(terms))

    sides: list[Node] = []
    left: Node | None = None
    while True:
        node = side()
        if node is None:
            return None
        sides.append(node)
        if peek() == "=":
            at += 1
            continue
        if peek() == remainder and len(sides) > 1:
            at += 1
            left = atom()
            if left is None:
                return None
        return Line(tuple(sides), left) if at == len(items) else None


def value_of(node: Node, letters: Mapping[str, int] | None = None) -> int | None:
    """What an expression comes to, or None if any step is negative, not whole, or divides by 0."""
    if isinstance(node, int):
        return node
    if isinstance(node, str):
        return (letters or {}).get(node)
    if node[0] == "+":
        total = 0
        for sign, child in cast("tuple[tuple[str, Node], ...]", node[1]):
            part = value_of(child, letters)
            if part is None:
                return None
            total += part if sign == "+" else -part
            if total < 0:
                return None
        return total
    if node[0] == "×":
        product = 1
        for child in cast("tuple[Node, ...]", node[1]):
            part = value_of(child, letters)
            if part is None:
                return None
            product *= part
            if product > 10**12:
                return None
        return product
    a, b = (
        value_of(cast("Node", node[1]), letters),
        value_of(cast("Node", cast("tuple[object, ...]", node)[2]), letters),
    )
    return None if a is None or not b or a % b else a // b


def _signed(node: Node, sign: str) -> list[tuple[str, Node]]:
    if isinstance(node, tuple) and node[0] == "+":
        out: list[tuple[str, Node]] = []
        for inner, child in cast("tuple[tuple[str, Node], ...]", node[1]):
            out += _signed(child, "+" if inner == sign else "-")
        return out
    return [(sign, node)]


def _factors(node: Node) -> list[Node]:
    if isinstance(node, tuple) and node[0] == "×":
        return [f for child in cast("tuple[Node, ...]", node[1]) for f in _factors(child)]
    return [node]


def canon(node: Node) -> str:
    """One spelling for expressions that differ only in the order of addends or factors, or in redundant brackets.
    Nothing is worked out or multiplied through."""
    if isinstance(node, (int, str)):
        return str(node)
    if node[0] == "+":
        return "{" + " ".join(sorted(sign + canon(child) for sign, child in _signed(node, "+"))) + "}"
    if node[0] == "×":
        return "(" + "*".join(sorted(canon(f) for f in _factors(node))) + ")"
    return f"[{canon(cast('Node', node[1]))}/{canon(cast('Node', cast('tuple[object, ...]', node)[2]))}]"
