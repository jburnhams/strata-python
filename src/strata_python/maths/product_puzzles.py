# ruff: noqa: RUF001, RUF002
"""`strata.maths.product_puzzles@1` (MEP `product-puzzles`): multiplication puzzles with several right answers.

`fill` numbers blank nodes so that printed rules hold, `shapes` lays outlines on a grid of numbers, `route` draws a way
through a lattice with a given product (or says there is none). Any right answer passes: the solver below only proves at
load time that one exists, and every search in it has a fixed budget, after which the puzzle is refused."""

from __future__ import annotations

import itertools
import math
import random
from collections.abc import Mapping, Sequence
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, model_validator

from strata_python.exercises import Verdict
from strata_python.maths._picture_family import BAD, PictureFamily, as_int, as_list, as_map
from strata_python.templates.pool import PooledParams

__all__ = [
    "ProductPuzzleGenerator",
    "ProductPuzzleParams",
    "check_product_puzzle",
    "example_product_puzzle",
    "solve_fill",
    "solve_route",
]

_BUDGET = 200_000
_MAX_VALUE = 100_000
_MESSAGES = {
    "incomplete": "Fill every box.",
    "wrong_value": "Look again at what may go in that box.",
    "not_same": "These shapes should match.",
    "rule_false": "Multiply this one again.",
    "too_few": "Find some more numbers.",
    "missing_shape": "Place every shape.",
    "off_grid": "Keep the shape on the grid.",
    "overlap": "Two shapes are on top of each other.",
    "wrong_product": "This one does not make the number.",
    "wrong_numbers": "Write the numbers the shape covers.",
    "not_found": "There are more places for this shape.",
    "no_path": "There is a gap in your path.",
    "there_is_a_way": "There is a way. Keep looking.",
}

Key = tuple[Literal["s", "n"], str]


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Node(_Frozen):
    id: str = Field(pattern=r"^[a-z0-9-]{1,20}$")
    symbol: str | None = Field(default=None, max_length=16)  # equal symbols stand for equal numbers
    given: int | None = Field(default=None, ge=0, le=10_000)
    digits: tuple[str, ...] = Field(default=(), max_length=4)  # a number read from digit cells
    min: int | None = Field(default=None, ge=0, le=1000)
    max: int | None = Field(default=None, ge=0, le=1000)
    allowed: tuple[int, ...] | None = Field(default=None, max_length=30)
    x: float = Field(default=0, ge=0, le=1000)
    y: float = Field(default=0, ge=0, le=1000)


class Rule(_Frozen):
    """Terms joined left to right, × and ÷ before +, related to a value."""

    terms: tuple[str | int, ...] = Field(min_length=1, max_length=8)
    ops: tuple[Literal["×", "÷", "+"], ...] = Field(default=(), max_length=7)
    rel: Literal["=", "<", ">"] = "="
    value: str | int


class Solutions(_Frozen):
    need: int = Field(ge=1, le=10)
    distinct: bool = True
    all: tuple[int, ...] | None = Field(default=None, min_length=1, max_length=30)


class Shape(_Frozen):
    id: str = Field(pattern=r"^[A-Za-z0-9-]{1,20}$")
    cells: tuple[tuple[int, int], ...] = Field(min_length=1, max_length=8)


class ProductPuzzleParams(_Frozen):
    task: Literal["fill", "shapes", "route"]
    nodes: tuple[Node, ...] = Field(default=(), max_length=60)
    rules: tuple[Rule, ...] = Field(default=(), max_length=30)
    solutions: Solutions | None = None
    grid: tuple[tuple[int, ...], ...] = Field(default=(), max_length=12)
    shapes: tuple[Shape, ...] = Field(default=(), max_length=8)
    op: Literal["×", "+"] = "×"
    target: int | None = Field(default=None, ge=0, le=100_000)
    every: bool = False  # shapes: find every place each outline makes the target, not one place for each
    edges: tuple[tuple[str, str], ...] = Field(default=(), max_length=150)
    starts: tuple[str, ...] = Field(default=(), max_length=10)
    goals: tuple[str, ...] = Field(default=(), max_length=10)
    instruction: str | None = Field(default=None, max_length=300)

    @model_validator(mode="after")
    def _check(self) -> ProductPuzzleParams:
        ids = {n.id for n in self.nodes}
        if len(ids) != len(self.nodes):
            raise ValueError("nodes need their own ids")
        if self.task == "fill":
            self._check_fill(ids)
        elif self.task == "shapes":
            self._check_shapes()
        else:
            self._check_route(ids)
        return self

    def _check_fill(self, ids: set[str]) -> None:
        if not self.nodes or not self.rules:
            raise ValueError("fill needs nodes and rules")
        nodes = {n.id: n for n in self.nodes}
        for rule in self.rules:
            if len(rule.ops) != len(rule.terms) - 1:
                raise ValueError("a rule has one sign fewer than its terms")
            if any(isinstance(t, str) and t not in ids for t in (*rule.terms, rule.value)):
                raise ValueError("a rule names an unknown node")
        for node in self.nodes:
            if any(d not in ids or nodes[d].digits for d in node.digits):
                raise ValueError("digits name digit cells")
        self._check_symbols()
        keys = _variables(self)
        if not keys:
            raise ValueError("there is nothing to fill")
        if self.solutions is not None:
            if len(keys) != 1:
                raise ValueError("several solutions are for one box")
            found = [v for v in _domain(self, keys[0]) if not _fill_fault(self, {keys[0]: v})]
            need = len(self.solutions.all) if self.solutions.all is not None else self.solutions.need
            if len(found) < need or (self.solutions.all is not None and sorted(set(self.solutions.all)) != found):
                raise ValueError("the rules do not have those solutions")
        elif solve_fill(self) is None:
            raise ValueError("there is no solution (or too many boxes to search)")

    def _check_symbols(self) -> dict[str, int]:
        values: dict[str, int] = {}
        for node in self.nodes:
            given, symbol = node.given, node.symbol
            if given is not None and symbol is not None and values.setdefault(symbol, given) != given:
                raise ValueError("one symbol has one value")
        return values

    def _check_shapes(self) -> None:
        if not self.grid or not self.shapes or self.target is None:
            raise ValueError("shapes needs a grid, shapes and a target")
        width = len(self.grid[0])
        if not 1 <= width <= 12 or any(len(row) != width for row in self.grid):
            raise ValueError("the grid is a rectangle of at most 12 by 12")
        if any(not 0 <= v <= 1000 for row in self.grid for v in row):
            raise ValueError("grid numbers run from 0 to 1000")
        if len({s.id for s in self.shapes}) != len(self.shapes):
            raise ValueError("shapes need their own ids")
        for shape in self.shapes:
            if len(set(shape.cells)) != len(shape.cells) or any(not 0 <= v < 12 for c in shape.cells for v in c):
                raise ValueError("a shape is different cells from (0, 0)")
        if self.every:
            if any(not _occurrences(self, s) for s in self.shapes):
                raise ValueError("a shape makes the target nowhere")
        elif _place(self) is None:
            raise ValueError("the shapes cannot all be placed")

    def _check_route(self, ids: set[str]) -> None:
        if not self.edges or not self.starts or not self.goals or self.target is None:
            raise ValueError("route needs edges, starts, goals and a target")
        if any(i not in ids for i in (*self.starts, *self.goals, *(v for e in self.edges for v in e))):
            raise ValueError("unknown node in the graph")
        values = self._check_symbols()
        if any(n.given is None and (n.symbol is None or n.symbol not in values) for n in self.nodes):
            raise ValueError("every node needs a number, or a symbol that has one")
        if solve_route(self)[1] is False:
            raise ValueError("too many ways to search")


# ---------------------------------------------------------------- fill


def _key(node: Node) -> Key:
    return ("s", node.symbol) if node.symbol is not None else ("n", node.id)


def _variables(p: ProductPuzzleParams) -> list[Key]:
    fixed = {_key(n) for n in p.nodes if n.given is not None}
    keys = [_key(n) for n in p.nodes if n.given is None and not n.digits]
    return [k for k in dict.fromkeys(keys) if k not in fixed]


def _fixed(p: ProductPuzzleParams) -> dict[Key, int]:
    return {_key(n): n.given for n in p.nodes if n.given is not None}


def _node_value(nodes: Mapping[str, Node], ident: str, values: Mapping[Key, int]) -> int | None:
    node = nodes[ident]
    if not node.digits:
        return values.get(_key(node))
    digits = [values.get(_key(nodes[d])) for d in node.digits]
    if any(d is None for d in digits):
        return None
    return int("".join(str(d) for d in digits))


def _evaluate(terms: Sequence[int], ops: Sequence[str]) -> int | None:
    total, product = 0, terms[0]
    for op, term in zip(ops, terms[1:], strict=True):
        if op == "×":
            product *= term
        elif op == "÷":
            if not term or product % term:
                return None
            product //= term
        else:
            total, product = total + product, term
    return total + product


def _rule_holds(rule: Rule, nodes: Mapping[str, Node], values: Mapping[Key, int]) -> bool | None:
    """None while some number in the rule is not yet known."""
    terms = [t if isinstance(t, int) else _node_value(nodes, t, values) for t in rule.terms]
    target = rule.value if isinstance(rule.value, int) else _node_value(nodes, rule.value, values)
    if target is None or any(t is None for t in terms):
        return None
    made = _evaluate(cast("list[int]", terms), rule.ops)
    if made is None:
        return False
    return made == target if rule.rel == "=" else made < target if rule.rel == "<" else made > target


def _allowed(p: ProductPuzzleParams, key: Key, value: int) -> bool:
    for node in p.nodes:
        if _key(node) != key:
            continue
        if (node.min is not None and value < node.min) or (node.max is not None and value > node.max):
            return False
        if node.allowed is not None and value not in node.allowed:
            return False
    digit = any(n.id in other.digits for other in p.nodes for n in p.nodes if _key(n) == key)
    return not digit or 0 <= value <= 9


def _fill_fault(p: ProductPuzzleParams, filled: Mapping[Key, int]) -> str | None:
    """The first rule broken by a complete filling of the variables."""
    nodes = {n.id: n for n in p.nodes}
    values = {**_fixed(p), **filled}
    if any(not _allowed(p, k, v) for k, v in filled.items()):
        return "wrong_value"
    for node in p.nodes:
        if len(node.digits) > 1 and values.get(_key(nodes[node.digits[0]])) == 0:
            return "wrong_value"
    if any(_rule_holds(rule, nodes, values) is not True for rule in p.rules):
        return "rule_false"
    return None


def _domain(p: ProductPuzzleParams, key: Key) -> list[int]:
    """The values the solver tries: a box's own list, else up to the largest number printed or allowed."""
    mine = [n for n in p.nodes if _key(n) == key]
    listed = [v for n in mine if n.allowed is not None for v in n.allowed]
    if any(n.allowed is not None for n in mine):
        return [v for v in sorted(set(listed)) if 0 <= v <= 10_000 and _allowed(p, key, v)]
    printed = [n.given for n in p.nodes if n.given is not None]
    printed += [v for n in mine for v in (n.min, n.max) if v is not None]
    for rule in p.rules:
        printed += [t for t in (*rule.terms, rule.value) if isinstance(t, int)]
    top = min(1000, max([100, *printed]))
    return [v for v in range(top + 1) if _allowed(p, key, v)]


def solve_fill(p: ProductPuzzleParams) -> dict[Key, int] | None:
    """One filling, or None when there is none within the budget."""
    nodes = {n.id: n for n in p.nodes}
    keys = _variables(p)
    domains = {k: _domain(p, k) for k in keys}
    mentions: dict[Key, list[Rule]] = {k: [] for k in keys}
    needs: list[tuple[Rule, set[Key]]] = []
    for rule in p.rules:
        used: set[Key] = set()
        for term in (*rule.terms, rule.value):
            if isinstance(term, str):
                node = nodes[term]
                used |= {_key(nodes[d]) for d in node.digits} if node.digits else {_key(node)}
        needs.append((rule, used & set(keys)))
        for key in used & set(keys):
            mentions[key].append(rule)
    budget = _BUDGET
    values = _fixed(p)

    def fits(key: Key, value: int) -> bool:
        values[key] = value
        try:
            for rule in mentions[key]:
                if _rule_holds(rule, nodes, values) is False:
                    return False
                # A product with a known value takes only its factors.
                if rule.rel == "=" and set(rule.ops) <= {"×"}:
                    target = rule.value if isinstance(rule.value, int) else _node_value(nodes, rule.value, values)
                    if target:
                        known = [t if isinstance(t, int) else _node_value(nodes, t, values) for t in rule.terms]
                        part = math.prod(t for t in known if t is not None)
                        if not part or target % part:
                            return False
            return True
        finally:
            del values[key]

    def walk(todo: set[Key]) -> bool:
        nonlocal budget
        if not todo:
            return _fill_fault(p, {k: values[k] for k in keys}) is None
        # The box with the most rules that are only waiting for it, then in page order.
        key = max(
            (k for k in keys if k in todo),
            key=lambda k: (sum(u & todo == {k} for _, u in needs), len(mentions[k])),
        )
        for value in domains[key]:
            budget -= 1
            if budget <= 0:
                return False
            if not fits(key, value):
                continue
            values[key] = value
            if walk(todo - {key}):
                return True
            del values[key]
        return False

    if any(_rule_holds(rule, nodes, values) is False for rule in p.rules):
        return None
    return {k: values[k] for k in keys} if walk(set(keys)) else None


# ---------------------------------------------------------------- shapes


def _covered(p: ProductPuzzleParams, shape: Shape, at: tuple[int, int]) -> list[tuple[int, int]] | None:
    """The grid cells under `shape` placed at `at`, row by row, or None when it sticks out."""
    cells = sorted((at[0] + r, at[1] + c) for r, c in shape.cells)
    if any(not (0 <= r < len(p.grid) and 0 <= c < len(p.grid[0])) for r, c in cells):
        return None
    return cells


def _makes(p: ProductPuzzleParams, cells: Sequence[tuple[int, int]]) -> bool:
    numbers = [p.grid[r][c] for r, c in cells]
    return (math.prod(numbers) if p.op == "×" else sum(numbers)) == p.target


def _occurrences(p: ProductPuzzleParams, shape: Shape) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for r in range(-11, len(p.grid)):
        for c in range(-11, len(p.grid[0])):
            cells = _covered(p, shape, (r, c))
            if cells is not None and _makes(p, cells):
                out.append((r, c))
    return out


def _place(p: ProductPuzzleParams) -> dict[str, tuple[int, int]] | None:
    choices = {s.id: [(at, set(cast("list[Any]", _covered(p, s, at)))) for at in _occurrences(p, s)] for s in p.shapes}
    order = sorted(p.shapes, key=lambda s: len(choices[s.id]))
    budget = _BUDGET

    def walk(i: int, used: set[tuple[int, int]]) -> dict[str, tuple[int, int]] | None:
        nonlocal budget
        if i == len(order):
            return {}
        for at, cells in choices[order[i].id]:
            budget -= 1
            if budget <= 0:
                return None
            if cells & used:
                continue
            rest = walk(i + 1, used | cells)
            if rest is not None:
                return {order[i].id: at, **rest}
        return None

    return walk(0, set())


# ---------------------------------------------------------------- route


def _numbers(p: ProductPuzzleParams) -> dict[str, int]:
    by_symbol = {n.symbol: n.given for n in p.nodes if n.given is not None and n.symbol is not None}
    return {n.id: n.given if n.given is not None else by_symbol[n.symbol or ""] for n in p.nodes}


def _neighbours(p: ProductPuzzleParams) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {n.id: [] for n in p.nodes}
    for a, b in p.edges:
        if b not in out[a]:
            out[a].append(b)
            out[b].append(a)
    return out


def _step(target: int, product: int, value: int) -> int | None:
    """The running product after `value`, or None when the target can no longer be made. For 0 it is 1 or 0."""
    if target == 0:
        return product if value else 0
    made = product * value
    return made if value and target % made == 0 else None


def solve_route(p: ProductPuzzleParams) -> tuple[list[str] | None, bool]:
    """A way from a start to a goal with the target product, and whether the answer is certain.

    First whether any walk, going back on itself if it likes, could make the product (quick, and enough to prove
    there is none); only then the search over ways that visit no node twice, within the budget."""
    target = cast("int", p.target)
    numbers, near = _numbers(p), _neighbours(p)
    firsts = [(s, made) for s in p.starts if (made := _step(target, 1, numbers[s])) is not None]
    end = 0 if target == 0 else target

    # States from which the end can be reached by some walk.
    seen = set(firsts)
    queue = list(firsts)
    back: dict[tuple[str, int], list[tuple[str, int]]] = {}
    while queue:
        state = queue.pop()
        node, product = state
        for other in near[node]:
            made = _step(target, product, numbers[other])
            if made is None:
                continue
            back.setdefault((other, made), []).append(state)
            if (other, made) not in seen:
                seen.add((other, made))
                queue.append((other, made))
    alive = {s for s in seen if s[0] in p.goals and s[1] == end}
    queue = list(alive)
    while queue:
        for before in back.get(queue.pop(), []):
            if before not in alive:
                alive.add(before)
                queue.append(before)

    budget = _BUDGET

    def walk(path: list[str], product: int) -> list[str] | None:
        nonlocal budget
        if path[-1] in p.goals and product == end:
            return path
        for other in near[path[-1]]:
            made = _step(target, product, numbers[other])
            if made is None or other in path or (other, made) not in alive:
                continue
            budget -= 1
            if budget <= 0:
                return None
            found = walk([*path, other], made)
            if found:
                return found
        return None

    for start, made in firsts:
        if (start, made) in alive and (found := walk([start], made)):
            return found, True
    return None, budget > 0


# ---------------------------------------------------------------- judging


def _fill_answer(p: ProductPuzzleParams, response: Mapping[str, object]) -> tuple[str | None, list[str]]:
    nodes = {n.id: n for n in p.nodes}
    keys = _variables(p)
    if p.solutions is not None:
        raw = as_list(response.get("solutions"), 40)
        if raw is None or not all(as_int(v, 0, _MAX_VALUE) is not None for v in raw):
            return "invalid_value", []
        entered = cast("list[int]", raw)
        if not entered:
            return "incomplete", []
        for value in entered:
            if fault := _fill_fault(p, {keys[0]: value}):
                return fault, [str(value)]
        different = set(entered)
        if p.solutions.distinct and len(different) < len(entered):
            return "not_same", []
        if p.solutions.all is not None:
            return (None if different == set(p.solutions.all) else "too_few"), []
        return (None if len(entered) >= p.solutions.need else "too_few"), []
    given = as_map(response.get("values"), 60)
    if given is None or set(given) - set(nodes) or any(nodes[i].digits for i in given):
        return "invalid_value", []
    filled: dict[str, int] = {}
    for ident, value in given.items():
        if value is None:
            continue
        number = as_int(value, 0, _MAX_VALUE)
        if number is None:
            return "invalid_value", []
        filled[ident] = number
    if changed := [i for i, v in filled.items() if nodes[i].given not in (None, v)]:
        return "wrong_value", changed
    blank = [n.id for n in p.nodes if n.given is None and not n.digits]
    if missing := [i for i in blank if i not in filled]:
        return "incomplete", missing
    by_key: dict[Key, set[int]] = {k: {v} for k, v in _fixed(p).items()}
    for ident, value in filled.items():
        by_key.setdefault(_key(nodes[ident]), set()).add(value)
    if unequal := [n.id for n in p.nodes if len(by_key.get(_key(n), ())) > 1]:
        return "not_same", unequal
    values = {k: next(iter(v)) for k, v in by_key.items()}
    for key in keys:
        if not _allowed(p, key, values[key]):
            return "wrong_value", [n.id for n in p.nodes if _key(n) == key]
    for node in p.nodes:
        if len(node.digits) > 1 and values.get(_key(nodes[node.digits[0]])) == 0:
            return "wrong_value", [node.digits[0]]
    for rule in p.rules:
        if _rule_holds(rule, nodes, values) is not True:
            return "rule_false", [t for t in (*rule.terms, rule.value) if isinstance(t, str)]
    return None, []


def _shapes_answer(p: ProductPuzzleParams, response: Mapping[str, object]) -> tuple[str | None, list[str]]:
    placements = as_map(response.get("placements"), 8)
    if placements is None or set(placements) - {s.id for s in p.shapes}:
        return "invalid_value", []
    used: set[tuple[int, int]] = set()
    for shape in p.shapes:
        raw = placements.get(shape.id)
        if raw is None:
            return "missing_shape", [shape.id]
        placed = as_list(raw, 144) if p.every else [raw]
        if placed is None or not placed:
            return "invalid_value", []
        found: set[tuple[int, int]] = set()
        for item in placed:
            got = as_map(item, 2)
            at = None if got is None else as_list(got.get("at"), 2)
            if got is None or set(got) - {"at", "numbers"} or at is None or len(at) != 2:
                return "invalid_value", []
            r, c = as_int(at[0], -12, 12), as_int(at[1], -12, 12)
            if r is None or c is None:
                return "off_grid", [shape.id]
            cells = _covered(p, shape, (r, c))
            if cells is None:
                return "off_grid", [shape.id]
            if not p.every and used & set(cells):
                return "overlap", [shape.id]
            used |= set(cells)
            if not _makes(p, cells):
                return "wrong_product", [shape.id]
            # Colouring every place needs no numbers; a number that is typed must still be right.
            if ("numbers" in got or not p.every) and got.get("numbers") != [p.grid[a][b] for a, b in cells]:
                return "wrong_numbers", [shape.id]
            found.add((r, c))
        if p.every and found != set(_occurrences(p, shape)):
            return "not_found", [shape.id]
    return None, []


def _route_answer(p: ProductPuzzleParams, response: Mapping[str, object]) -> tuple[str | None, list[str]]:
    no_route = response.get("no_route", False)
    given = as_map(response.get("values", {}), 60)
    path = as_list(response.get("path", []), 60)
    ids = {n.id for n in p.nodes}
    if not isinstance(no_route, bool) or given is None or path is None or set(given) - ids:
        return "invalid_value", []
    if not all(isinstance(i, str) and i in ids for i in path):
        return "invalid_value", []
    if no_route:
        if path:
            return "invalid_value", []
        return ("there_is_a_way" if solve_route(p)[0] else None), []
    way = cast("list[str]", path)
    if not way:
        return "incomplete", []
    numbers = _numbers(p)
    if wrong := [i for i, v in given.items() if v is not None and as_int(v, 0, _MAX_VALUE) != numbers[i]]:
        return "wrong_value", wrong
    near = _neighbours(p)
    if (
        way[0] not in p.starts
        or way[-1] not in p.goals
        or len(set(way)) != len(way)
        or any(b not in near[a] for a, b in itertools.pairwise(way))
    ):
        return "no_path", way
    # A shape on the path must have had its number written in, unless it was printed.
    if missing := [n.id for n in p.nodes if n.id in way and n.given is None and given.get(n.id) is None]:
        return "incomplete", missing
    return (None if math.prod(numbers[i] for i in way) == p.target else "wrong_product"), []


def _answer(p: ProductPuzzleParams, response: Mapping[str, object]) -> tuple[str | None, list[str]]:
    return {"fill": _fill_answer, "shapes": _shapes_answer, "route": _route_answer}[p.task](p, response)


def check_product_puzzle(p: ProductPuzzleParams, response: Mapping[str, object]) -> Verdict:
    """Judge an untrusted response; never raises."""
    reason, _ = _answer(p, response)
    if reason == "invalid_value":
        return BAD
    return Verdict(True, 1.0) if reason is None else Verdict(False, 0.0, reason)


def product_puzzle_feedback(p: ProductPuzzleParams, response: Mapping[str, object]) -> tuple[str, list[str]] | None:
    """The sentence for the first broken thing and what to highlight; never a missing number."""
    reason, where = _answer(p, response)
    return None if reason is None else (_MESSAGES.get(reason, "Look again."), where)


def example_product_puzzle(p: ProductPuzzleParams) -> dict[str, Any]:
    if p.task == "shapes":

        def placed(shape: Shape, at: tuple[int, int]) -> dict[str, Any]:
            cells = cast("list[tuple[int, int]]", _covered(p, shape, at))
            return {"at": list(at), "numbers": [p.grid[r][c] for r, c in cells]}

        if p.every:
            return {"placements": {s.id: [placed(s, at) for at in _occurrences(p, s)] for s in p.shapes}}
        found = cast("dict[str, tuple[int, int]]", _place(p))
        return {"placements": {s.id: placed(s, found[s.id]) for s in p.shapes}}
    if p.task == "route":
        way = solve_route(p)[0]
        if way is None:
            return {"no_route": True}
        numbers = _numbers(p)
        return {"values": {n.id: numbers[n.id] for n in p.nodes if n.given is None}, "path": way}
    keys = _variables(p)
    if p.solutions is not None:
        if p.solutions.all is not None:
            return {"solutions": list(p.solutions.all)}
        fits = [v for v in _domain(p, keys[0]) if not _fill_fault(p, {keys[0]: v})]
        return {"solutions": fits[: p.solutions.need]}
    filled = {**_fixed(p), **cast("dict[Key, int]", solve_fill(p))}
    return {"values": {n.id: filled[_key(n)] for n in p.nodes if n.given is None and not n.digits}}


_PROMPTS = {
    "fill": "Fill in the missing numbers.",
    "shapes": "Put each shape where its numbers make {target}.",
    "route": "Find a way from start to finish that makes {target}.",
}


def _made(rng: random.Random) -> ProductPuzzleParams:
    """A three-row multiplication pyramid with only its top printed."""
    a, b, c = (rng.choice((1, 2, 3)) for _ in range(3))
    nodes = [Node(id="t", given=a * b * b * c, x=500, y=100)]
    nodes += [Node(id=f"m{i}", x=350 + 300 * i, y=300) for i in range(2)]
    nodes += [Node(id=f"b{i}", x=200 + 300 * i, y=500) for i in range(3)]
    pairs = (("m0", "m1", "t"), ("b0", "b1", "m0"), ("b1", "b2", "m1"))
    rules = tuple(Rule(terms=(x, y), ops=("×",), value=z) for x, y, z in pairs)
    return ProductPuzzleParams(task="fill", nodes=tuple(nodes), rules=rules)


class ProductPuzzleGeneratorParams(PooledParams, _Frozen):
    spec: ProductPuzzleParams | None = None


class ProductPuzzleGenerator(PictureFamily[ProductPuzzleParams]):
    """Native generator for `strata.maths.product_puzzles@1`."""

    ref = "strata.maths.product_puzzles"
    question_model = ProductPuzzleParams
    params_model = ProductPuzzleGeneratorParams

    def question(self, params: BaseModel, rng: random.Random) -> ProductPuzzleParams:
        return cast("ProductPuzzleGeneratorParams", params).spec or _made(rng)

    def stimulus(self, q: ProductPuzzleParams, rng: random.Random) -> dict[str, Any]:
        del rng
        out: dict[str, Any] = {
            "kind": "product_puzzles",
            "task": q.task,
            "prompt": q.instruction or _PROMPTS[q.task].format(target=q.target),
        }
        keep = {"id", "symbol", "given", "digits", "min", "max", "allowed", "x", "y"}  # restrictions are printed
        nodes = [n.model_dump(mode="json", include=keep, exclude_none=True, exclude_defaults=True) for n in q.nodes]
        if q.task == "fill":
            out |= {"nodes": nodes, "rules": [r.model_dump(mode="json") for r in q.rules]}
            if (s := q.solutions) is not None:
                need = len(set(s.all)) if s.all is not None else s.need
                out["several"] = True
                # How many are wanted, never which.
                out["solutions"] = {"need": need, "distinct": s.distinct, "all": s.all is not None}
                if not q.instruction:
                    many = "all the ways" if s.all is not None else f"{need} ways"
                    out["prompt"] += f" Find {many}."
        elif q.task == "shapes":
            out |= {
                "grid": [list(r) for r in q.grid],
                "shapes": [s.model_dump(mode="json") for s in q.shapes],
                "op": q.op,
                "target": q.target,
                "every": q.every,
            }
        else:
            out |= {
                "nodes": nodes,
                "edges": [list(e) for e in q.edges],
                "starts": list(q.starts),
                "goals": list(q.goals),
                "target": q.target,
            }
        return out

    def example(self, q: ProductPuzzleParams) -> dict[str, Any]:
        return example_product_puzzle(q)

    def judge(self, q: ProductPuzzleParams, response: Mapping[str, object]) -> Verdict:
        return check_product_puzzle(q, response)

    def traps(self, q: ProductPuzzleParams) -> list[tuple[dict[str, Any], str]]:
        if q.task == "shapes":
            return [({"placements": {}}, "missing_shape")]
        if q.task == "route":
            return [({"path": []}, "incomplete")]
        return [({"solutions": []} if q.solutions else {"values": {}}, "incomplete")]
