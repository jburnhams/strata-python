"""Inequality set generator and `Verdict` checker (`strata.maths.inequality_set@1`).

A constraint checker over named whole-number unknowns (learning-research spec `family-inequality-set`): choose or type
numbers that make every statement true (`any`), give the whole solution set (`all`), pick every true sign (`signs`) or
list every pair with a total (`pairs`). Expressions are small trees (number, name, add, sub), never evaluated strings."""

from __future__ import annotations

import itertools
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, SerializerFunctionWrapHandler, model_serializer, model_validator

from strata_python.exercises import Verdict
from strata_python.maths._common import format_text, is_strict_int
from strata_python.templates.model import (
    BuiltRound,
    EmptyModel,
    ItemFeedback,
    SampleResponses,
    Step,
    TrapResponse,
    VerificationContext,
    Wording,
)
from strata_python.templates.pool import PooledParams, drawn

__all__ = [
    "InequalityGrade",
    "InequalitySetGenerator",
    "InequalitySetParams",
    "example_response",
    "grade_inequality",
    "solve",
    "true_signs",
]

Mode = Literal["any", "all", "signs", "pairs"]
Op = Literal["<", ">", "=", "<=", ">=", "!="]
Expr = "int | str | dict[str, list[Expr]]"

_SIGNS: tuple[str, ...] = ("<", ">", "=", "<=", ">=", "!=")
_FIRST_SIGNS = ("<", ">", "=")
_MAX_ITEMS = 200
_NODE_BUDGET = 200_000  # search nodes before params are refused as too hard


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class VarSpec(_Model):
    min: int = Field(default=0, ge=0, le=100)
    max: int = Field(default=100, ge=0, le=100)
    input: Literal["type", "count", "choose"] = "type"
    parity: Literal["even", "odd"] | None = None
    coloured_equals: bool = False  # the typed count must equal the count the pupil coloured (p021/q01)

    @model_validator(mode="after")
    def _check(self) -> VarSpec:
        if self.min > self.max:
            raise ValueError("var min must be <= max.")
        return self


class Constraint(_Model):
    left: Any
    op: Op
    right: Any
    by: int | None = Field(default=None, ge=1)


class Domain(_Model):
    min: int = Field(ge=0, le=100)
    max: int = Field(ge=0, le=100)

    @model_validator(mode="after")
    def _check(self) -> Domain:
        if self.min > self.max:
            raise ValueError("domain min must be <= max.")
        return self


class Stack(_Model):
    """One value pair and how many sign boxes it has (`signs` mode)."""

    left: int = Field(ge=0, le=100)
    right: int = Field(ge=0, le=100)
    boxes: int = Field(default=1, ge=1, le=3)
    signs: tuple[str, ...] | None = Field(default=None, min_length=2, max_length=6)
    """The signs offered; all six when not said."""

    @property
    def offered(self) -> tuple[str, ...]:
        return self.signs or _SIGNS

    @model_serializer(mode="wrap")
    def _leave_out_unsaid(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        # An older release forbids fields it does not know.
        return {k: v for k, v in cast("dict[str, Any]", handler(self)).items() if v is not None}


def _names(expr: object, depth: int = 0) -> set[str]:
    """Variables named in `expr`; raises ValueError outside the grammar (depth at most 3)."""
    if is_strict_int(expr):
        return set()
    if isinstance(expr, str):
        return {expr}
    if isinstance(expr, Mapping):
        items = cast("Mapping[object, object]", expr)
        if len(items) == 1 and depth < 3:
            key, args = next(iter(items.items()))
            if key in ("add", "sub") and isinstance(args, (list, tuple)):
                seq = cast("Sequence[object]", args)
                if len(seq) == 2:
                    return _names(seq[0], depth + 1) | _names(seq[1], depth + 1)
    raise ValueError(f"expression is outside the grammar: {expr!r}")


class InequalitySetParams(PooledParams, _Model):
    """Authored statements, or none and a seeded random question (`mode` picks which kind)."""

    mode: Mode | None = None
    vars: dict[str, VarSpec] = Field(default_factory=dict)
    constraints: tuple[Constraint, ...] = Field(default=(), max_length=16)
    domain: Domain | None = None
    distinct_rows: tuple[tuple[str, ...], ...] = ()
    stacks: tuple[Stack, ...] = Field(default=(), max_length=6)
    sum_to: int | None = Field(default=None, ge=1, le=20)
    rows: int | None = Field(default=None, ge=1, le=30)
    accept: int = Field(default=1, ge=1, le=10)
    scene: Literal["statements", "balance", "ovals", "pots"] = "statements"

    @property
    def authored(self) -> bool:
        return bool(self.vars or self.constraints or self.stacks or self.sum_to is not None)

    @model_validator(mode="after")
    def _check(self) -> InequalitySetParams:
        if not self.authored:
            return self
        if self.mode is None:
            raise ValueError("mode is required when statements are given.")
        if self.mode == "signs":
            if not self.stacks:
                raise ValueError("signs needs stacks.")
            return self
        if self.mode == "pairs":
            if self.sum_to is None:
                raise ValueError("pairs needs sum_to.")
            if self.rows is not None and self.rows < self.sum_to + 1:
                raise ValueError("rows must hold all sum_to + 1 pairs.")
            return self
        if not 1 <= len(self.vars) <= 12 or not self.constraints:
            raise ValueError("needs 1 to 12 vars and 1 to 16 constraints.")
        used: set[str] = set()
        for c in self.constraints:
            names = _names(c.left) | _names(c.right)
            if names - set(self.vars):
                raise ValueError(f"unknown variable(s): {sorted(names - set(self.vars))}.")
            used |= names
            if self.mode == "all" and len(names) > 1:
                raise ValueError("all mode: each constraint may name one variable.")
        if self.mode == "all":
            if self.domain is None:
                raise ValueError("all needs a domain.")
            if set(self.vars) - used:
                raise ValueError("all mode: every variable needs a constraint.")
        if self.accept > 1 and (self.mode != "any" or len(self.vars) != 1):
            raise ValueError("accept > 1 needs mode any and exactly one variable.")
        for row in self.distinct_rows:
            if not row or set(row) - set(self.vars):
                raise ValueError("distinct_rows must name variables.")
        if solve(self) is None:
            raise ValueError("no solution inside the limits.")
        return self


# ---------------------------------------------------------------- solver


def _value(expr: object, env: Mapping[str, int]) -> int:
    if isinstance(expr, str):
        return env[expr]
    if is_strict_int(expr):
        return expr
    ((op, args),) = cast("Mapping[str, Sequence[object]]", expr).items()
    a, b = _value(args[0], env), _value(args[1], env)
    return a + b if op == "add" else a - b


def _range(expr: object, domains: Mapping[str, Sequence[int]]) -> tuple[int, int]:
    """The least and greatest value `expr` can take (an interval bound, which may be loose when a name repeats)."""
    if isinstance(expr, str):
        return domains[expr][0], domains[expr][-1]
    if is_strict_int(expr):
        return expr, expr
    ((op, args),) = cast("Mapping[str, Sequence[object]]", expr).items()
    (a, b), (c, d) = _range(args[0], domains), _range(args[1], domains)
    return (a + c, b + d) if op == "add" else (a - d, b - c)


def _holds(c: Constraint, left: int, right: int) -> bool:
    if c.by is not None and abs(left - right) != c.by:
        return False
    return {
        "<": left < right,
        ">": left > right,
        "=": left == right,
        "<=": left <= right,
        ">=": left >= right,
        "!=": left != right,
    }[c.op]


def _possible(c: Constraint, domains: Mapping[str, Sequence[int]]) -> bool:
    (a, b), (x, y) = _range(c.left, domains), _range(c.right, domains)
    lo, hi = a - y, b - x  # range of left - right
    if c.by is not None and not (lo <= c.by <= hi or lo <= -c.by <= hi):
        return False
    return {
        "<": lo < 0,
        ">": hi > 0,
        "=": lo <= 0 <= hi,
        "<=": lo <= 0,
        ">=": hi >= 0,
        "!=": not lo == hi == 0,
    }[c.op]


def _parity_ok(spec: VarSpec, value: int) -> bool:
    return spec.parity is None or (value % 2 == 0) == (spec.parity == "even")


def _initial_domains(p: InequalitySetParams) -> dict[str, list[int]]:
    out: dict[str, list[int]] = {}
    for name, spec in p.vars.items():
        out[name] = [v for v in range(spec.min, spec.max + 1) if _parity_ok(spec, v)]
    return out


def _prune(p: InequalitySetParams, domains: dict[str, list[int]]) -> bool:
    """Interval propagation to a fixed point; False when a domain empties."""
    changed = True
    while changed:
        changed = False
        for c in p.constraints:
            for name in _names(c.left) | _names(c.right):
                kept = [v for v in domains[name] if _possible(c, {**domains, name: [v]})]
                if len(kept) != len(domains[name]):
                    if not kept:
                        return False
                    domains[name] = kept
                    changed = True
    return True


def solve(p: InequalitySetParams) -> dict[str, int] | None:
    """The smallest solution in variable order (`any` and `all`), or None when there is none."""
    domains = _initial_domains(p)
    if any(not d for d in domains.values()) or not _prune(p, domains):
        return None
    # A statement naming no variable is never searched, so settle it here.
    if any(
        not _names(c.left) | _names(c.right) and not _holds(c, _value(c.left, {}), _value(c.right, {}))
        for c in p.constraints
    ):
        return None
    order = list(p.vars)
    nodes = 0

    def rows_ok(env: Mapping[str, int]) -> bool:
        seen: set[tuple[int, ...]] = set()
        for row in p.distinct_rows:
            if all(n in env for n in row):
                key = tuple(env[n] for n in row)
                if key in seen:
                    return False
                seen.add(key)
        return True

    def walk(i: int, env: dict[str, int], doms: dict[str, list[int]]) -> dict[str, int] | None:
        nonlocal nodes
        if i == len(order):
            return dict(env)
        name = order[i]
        for v in doms[name]:
            nodes += 1
            if nodes > _NODE_BUDGET:
                raise ValueError("statements are too hard to search.")
            env[name] = v
            next_doms = {**doms, name: [v]}
            if rows_ok(env) and all(_possible(c, next_doms) for c in p.constraints):
                found = walk(i + 1, env, next_doms)
                if found is not None:
                    return found
            del env[name]
        return None

    if p.mode == "all":
        return {} if all(_solution_set(p, n) for n in p.vars) else None
    found = walk(0, {}, domains)
    if found is not None and p.accept > 1 and len(_accepted_values(p)) < p.accept:
        return None
    return found


def _var_holds(p: InequalitySetParams, name: str, value: int) -> list[bool]:
    return [_holds(c, _value(c.left, {name: value}), _value(c.right, {name: value})) for c in p.constraints]


def _accepted_values(p: InequalitySetParams) -> list[int]:
    """Every value of the only variable that makes all statements true."""
    ((name, spec),) = p.vars.items()
    return [v for v in range(spec.min, spec.max + 1) if _parity_ok(spec, v) and all(_var_holds(p, name, v))]


def _solution_set(p: InequalitySetParams, name: str) -> list[int]:
    """`all` mode: the domain values that satisfy every constraint on `name`."""
    domain = cast("Domain", p.domain)
    spec = p.vars[name]
    mine = [c for c in p.constraints if name in _names(c.left) | _names(c.right)]
    return [
        v
        for v in range(domain.min, domain.max + 1)
        if spec.min <= v <= spec.max
        and _parity_ok(spec, v)
        and all(_holds(c, _value(c.left, {name: v}), _value(c.right, {name: v})) for c in mine)
    ]


def true_signs(left: int, right: int) -> list[str]:
    """Every sign that makes `left ? right` true (always three of the six)."""
    return [s for s in _SIGNS if _holds(Constraint(left=left, op=cast("Op", s), right=right), left, right)]


# ---------------------------------------------------------------- checking


@dataclass(frozen=True)
class InequalityGrade:
    """The verdict, each statement's truth, and how many values are missing or extra."""

    verdict: Verdict
    constraints: tuple[bool, ...] = ()
    missing: int = 0
    extra: int = 0


def _fail(
    reason: str, score: float = 0.0, constraints: Sequence[bool] = (), missing: int = 0, extra: int = 0
) -> InequalityGrade:
    return InequalityGrade(Verdict(False, score, reason), tuple(constraints), missing, extra)


def _grade_any(p: InequalitySetParams, response: Mapping[str, object]) -> InequalityGrade:
    raw = response.get("values")
    if not isinstance(raw, Mapping):
        return _fail("invalid_value")
    values = cast("Mapping[str, object]", raw)
    if p.accept > 1:
        return _grade_accept(p, values)
    if set(values) - set(p.vars):
        return _fail("invalid_value")
    env: dict[str, int] = {}
    for name, spec in p.vars.items():
        v = values.get(name)
        if v is None:
            return _fail("blank")  # a blank is not zero
        if not is_strict_int(v):
            return _fail("invalid_value")
        if not spec.min <= v <= spec.max:
            return _fail("out_of_range")
        env[name] = v
    truths = [_holds(c, _value(c.left, env), _value(c.right, env)) for c in p.constraints]
    score = sum(truths) / len(truths)
    if not all(truths):
        first = p.constraints[truths.index(False)]
        near = _value(first.left, env) == _value(first.right, env) and first.op in ("<", ">")
        return _fail("equal_not_allowed" if near else "false_statement", score, truths)
    for name, spec in p.vars.items():
        if not _parity_ok(spec, env[name]):
            return _fail("parity", score * 0.5, truths)
        if spec.coloured_equals:
            coloured = response.get("coloured")
            if not isinstance(coloured, Mapping):
                return _fail("colour_mismatch", score * 0.5, truths)
            done = cast("Mapping[str, object]", coloured).get(name)
            if not is_strict_int(done) or done != env[name]:
                return _fail("colour_mismatch", score * 0.5, truths)
    rows = [tuple(env[n] for n in row) for row in p.distinct_rows]
    if len(set(rows)) != len(rows):
        return _fail("repeated_row", score * 0.5, truths)
    return InequalityGrade(Verdict(True, 1.0), tuple(truths))


def _grade_accept(p: InequalitySetParams, values: Mapping[str, object]) -> InequalityGrade:
    ((name, _spec),) = p.vars.items()
    raw = values.get(name)
    if set(values) - {name} or not isinstance(raw, (list, tuple)) or len(cast("Sequence[object]", raw)) > _MAX_ITEMS:
        return _fail("invalid_value")
    seq = cast("Sequence[object]", raw)
    if any(v is None for v in seq) or len(seq) < p.accept:
        return _fail("blank")
    if len(seq) != p.accept or not all(is_strict_int(v) for v in seq):
        return _fail("invalid_value")
    nums = cast("Sequence[int]", seq)
    good = set(_accepted_values(p))
    right = len(set(nums) & good)
    if right == p.accept:
        return InequalityGrade(Verdict(True, 1.0))
    reason = "repeated_value" if len(set(nums)) != len(nums) and set(nums) <= good else "false_statement"
    return _fail(reason, right / p.accept)


def _grade_all(p: InequalitySetParams, response: Mapping[str, object]) -> InequalityGrade:
    raw = response.get("set")
    if not isinstance(raw, Mapping):
        return _fail("invalid_value")
    sets = cast("Mapping[str, object]", raw)
    if set(sets) - set(p.vars):
        return _fail("invalid_value")
    missing = extra = total = 0
    on_bound = False
    for name in p.vars:
        got_raw = sets.get(name)
        if got_raw is None:
            return _fail("blank")
        if not isinstance(got_raw, (list, tuple)) or len(cast("Sequence[object]", got_raw)) > _MAX_ITEMS:
            return _fail("invalid_value")
        items = cast("Sequence[object]", got_raw)
        if not all(is_strict_int(v) for v in items):
            return _fail("invalid_value")
        got = set(cast("Sequence[int]", items))
        want = set(_solution_set(p, name))
        missing += len(want - got)
        extra += len(got - want)
        total += len(want)
        # Only literal numbers are boundaries; the other side may be an expression, which cannot go in a set.
        sides = [c.left for c in p.constraints if c.right == name] + [c.right for c in p.constraints if c.left == name]
        on_bound = on_bound or bool((got - want) & {b for b in sides if is_strict_int(b)})
    if not missing and not extra:
        return InequalityGrade(Verdict(True, 1.0), (), 0, 0)
    score = max(0.0, (total - missing - extra) / total) if total else 0.0
    reason = "boundary_included" if on_bound else "missing_values" if missing else "extra_values"
    return _fail(reason, score, missing=missing, extra=extra)


def _grade_signs(p: InequalitySetParams, response: Mapping[str, object]) -> InequalityGrade:
    raw = response.get("signs")
    if not isinstance(raw, (list, tuple)) or len(cast("Sequence[object]", raw)) != len(p.stacks):
        return _fail("invalid_value")
    truths: list[bool] = []
    reason: str | None = None
    for stack, row in zip(p.stacks, cast("Sequence[object]", raw), strict=True):
        if not isinstance(row, (list, tuple)) or len(cast("Sequence[object]", row)) > _MAX_ITEMS:
            return _fail("invalid_value")
        signs = cast("Sequence[object]", row)
        chosen = [s for s in signs if s is not None and s != ""]
        if any(s not in _SIGNS for s in chosen):
            return _fail("invalid_value")
        good = [s for s in true_signs(stack.left, stack.right) if s in stack.offered]
        ok = True
        if len(chosen) != len(set(map(str, chosen))):
            ok, reason = False, reason or "repeated_sign"
        elif any(s not in good for s in chosen):
            ok, reason = False, reason or "wrong_sign"
        elif len(chosen) != stack.boxes:
            ok, reason = False, reason or "blank"
        truths.append(ok)
    if all(truths):
        return InequalityGrade(Verdict(True, 1.0), tuple(truths))
    return _fail(reason or "wrong_sign", sum(truths) / len(truths), truths)


def _grade_pairs(p: InequalitySetParams, response: Mapping[str, object]) -> InequalityGrade:
    total = cast("int", p.sum_to)
    raw = response.get("pairs")
    if not isinstance(raw, (list, tuple)) or len(cast("Sequence[object]", raw)) > _MAX_ITEMS:
        return _fail("invalid_value")
    given: list[tuple[int, int]] = []
    half = False
    for row in cast("Sequence[object]", raw):
        if not isinstance(row, (list, tuple)) or len(cast("Sequence[object]", row)) != 2:
            return _fail("invalid_value")
        a, b = cast("Sequence[object]", row)
        if a is None and b is None:
            continue  # an extra blank column is ignored
        if a is None or b is None:
            half = True
            continue
        if not is_strict_int(a) or not is_strict_int(b):
            return _fail("invalid_value")
        given.append((a, b))
    want = {(a, total - a) for a in range(total + 1)}
    got = set(given)
    missing, extra = len(want - got), len(got - want) + (len(given) - len(got))
    if not missing and not extra and not half:
        return InequalityGrade(Verdict(True, 1.0))
    score = len(want & got) / len(want)
    if len(want & got) == len(want) and not half:
        reason = "repeated_pair" if len(got - want) == 0 else "wrong_total"
    elif got - want:
        reason = "wrong_total"
    elif half:
        reason = "blank"
    elif want - got <= {(0, total), (total, 0)}:
        reason = "missed_zero"
    else:
        reason = "missing_pair"
    return _fail(reason, score, missing=missing, extra=extra)


def grade_inequality(p: InequalitySetParams, response: object) -> InequalityGrade:
    """Check `response` against `p`; a malformed response is a failed verdict, never an error."""
    if not isinstance(response, Mapping):
        return _fail("invalid_value")
    r = cast("Mapping[str, object]", response)
    if p.mode == "any":
        return _grade_any(p, r)
    if p.mode == "all":
        return _grade_all(p, r)
    if p.mode == "signs":
        return _grade_signs(p, r)
    return _grade_pairs(p, r)


def example_response(p: InequalitySetParams) -> dict[str, Any]:
    """The smallest correct response in variable order."""
    if p.mode == "signs":
        return {"signs": [[x for x in true_signs(s.left, s.right) if x in s.offered][: s.boxes] for s in p.stacks]}
    if p.mode == "pairs":
        total = cast("int", p.sum_to)
        return {"pairs": [[a, total - a] for a in range(total + 1)]}
    if p.mode == "all":
        return {"set": {n: _solution_set(p, n) for n in p.vars}}
    if p.accept > 1:
        return {"values": {next(iter(p.vars)): _accepted_values(p)[: p.accept]}}
    found = cast("dict[str, int]", solve(p))
    out: dict[str, Any] = {"values": found}
    coloured = {n: found[n] for n, s in p.vars.items() if s.coloured_equals}
    if coloured:
        out["coloured"] = coloured
    return out


# ---------------------------------------------------------------- generation


def _random_any(rng: random.Random) -> InequalitySetParams:
    size = rng.randint(2, 4)
    names = ["a", "b", "c", "d"][:size]
    witness = {n: rng.randint(0, 10) for n in names}
    constraints: list[Constraint] = []
    for left, right in itertools.pairwise(names):
        true = true_signs(witness[left], witness[right])
        constraints.append(
            Constraint(left=left, op=cast("Op", rng.choice([s for s in true if s != "!="])), right=right)
        )
    bound = rng.randint(0, 10)
    name = rng.choice(names)
    op = cast("Op", rng.choice([s for s in true_signs(witness[name], bound) if s != "!="]))
    constraints.append(Constraint(left=name, op=op, right=bound))
    spec = VarSpec(min=0, max=10, input="type")
    return InequalitySetParams(mode="any", vars=dict.fromkeys(names, spec), constraints=tuple(constraints))


def _random_params(mode: str | None, rng: random.Random) -> InequalitySetParams:
    mode = mode or rng.choice(("any", "all", "signs", "pairs"))
    if mode == "any":
        return _random_any(rng)
    if mode == "all":
        low = rng.randint(1, 15)
        high = rng.randint(low + 2, 20)
        shapes: list[tuple[Constraint, ...]] = [
            (Constraint(left=low, op="<", right="n"), Constraint(left="n", op="<", right=high)),
            (Constraint(left="n", op="<", right=low + 3),),
            (Constraint(left="n", op=">", right=high - 3),),
        ]
        return InequalitySetParams(
            mode="all",
            vars={"n": VarSpec(input="choose")},
            constraints=rng.choice(shapes),
            domain=Domain(min=0, max=20),
        )
    if mode == "signs":
        a = rng.randint(0, 10)
        b = a if rng.random() < 0.25 else rng.randint(0, 10)
        # Of <, > and = exactly one is true, and they are the signs a first lesson has taught.
        return InequalitySetParams(mode="signs", stacks=(Stack(left=a, right=b, boxes=1, signs=_FIRST_SIGNS),))
    return InequalitySetParams(mode="pairs", sum_to=rng.randint(3, 10))


def _stimulus(p: InequalitySetParams) -> dict[str, Any]:
    out: dict[str, Any] = {"kind": "inequality_set", "mode": p.mode, "scene": p.scene}
    if p.mode in ("any", "all"):
        out["vars"] = [
            {
                "name": n,
                "input": s.input,
                "min": s.min,
                "max": s.max,
                **({"parity": s.parity} if s.parity else {}),
                **({"coloured": True} if s.coloured_equals else {}),
            }
            for n, s in p.vars.items()
        ]
        out["constraints"] = [c.model_dump(mode="json", exclude_none=True) for c in p.constraints]
        if p.mode == "any" and p.distinct_rows:
            out["distinct_rows"] = [list(row) for row in p.distinct_rows]
    if p.mode == "all":
        domain = cast("Domain", p.domain)
        out["domain"] = {"min": domain.min, "max": domain.max}
    if p.mode == "any" and p.accept > 1:
        out["accept"] = p.accept
    if p.mode == "signs":
        out["stacks"] = [s.model_dump() for s in p.stacks]
    if p.mode == "pairs":
        total = cast("int", p.sum_to)
        out["sum_to"] = total
        out["rows"] = p.rows or total + 1
    return out


_PROMPTS = {
    "any": "Find numbers that make every statement true.",
    "all": "Choose every number that makes the statements true.",
    "signs": "Choose every sign that makes the statement true.",
    "pairs": "Find all the pairs that make the total.",
}


class InequalitySetGenerator:
    """Native generator for `strata.maths.inequality_set@1`."""

    ref = "strata.maths.inequality_set"
    version = 1

    @property
    def ParamsModel(self) -> type[BaseModel]:
        return InequalitySetParams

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
        return frozenset({"sum_to"})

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
        p = cast("InequalitySetParams", params)
        if not p.authored:
            p = _random_params(p.mode, rng).model_copy(update={"scene": p.scene})
        mode = cast("Mode", p.mode)
        fmt = {"sum_to": p.sum_to if p.sum_to is not None else ""}
        default = _PROMPTS[mode]
        if mode == "any" and p.distinct_rows:
            # Graded, so it has to be said.
            rows = " and ".join(f"({', '.join(row)})" for row in p.distinct_rows)
            default = f"{default} These must not be the same: {rows}."
        prompt = format_text(wording.prompt, default, fmt)
        say = format_text(wording.say, prompt, fmt)
        return BuiltRound(
            prompt=prompt, say=say, answer=None, stimulus=_stimulus(p), key={"params": p.model_dump(mode="json")}
        )

    def check(self, key: Mapping[str, Any], response: Mapping[str, Any]) -> Verdict:
        return grade_inequality(InequalitySetParams.model_validate(key["params"]), response).verdict

    def item_feedback(self, key: Mapping[str, Any], response: Mapping[str, Any]) -> ItemFeedback:
        """One mark per statement (or per sign stack); `all` and `pairs` never say which value is wrong."""
        grade = grade_inequality(InequalitySetParams.model_validate(key["params"]), response)
        statuses = tuple("correct" if ok else "wrong" for ok in grade.constraints)
        return ItemFeedback(statuses, ())

    def sample_responses(self, built: BuiltRound, key: Mapping[str, Any]) -> SampleResponses:
        del built
        p = InequalitySetParams.model_validate(key["params"])
        good = example_response(p)
        traps: list[TrapResponse] = []
        if p.mode == "all":
            sets = {n: v[1:] for n, v in cast("dict[str, list[int]]", good["set"]).items()}
            reason = grade_inequality(p, {"set": sets}).verdict.reason
            traps.append(TrapResponse(response={"set": sets}, misconception=cast("str", reason)))
        elif p.mode == "signs":
            wrong = [
                [next(s for s in st.offered if s not in true_signs(st.left, st.right)), *row[1:]]
                for st, row in zip(p.stacks, cast("list[list[str]]", good["signs"]), strict=True)
            ]
            traps.append(TrapResponse(response={"signs": wrong}, misconception="wrong_sign"))
        elif p.mode == "pairs":
            pairs = cast("list[list[int]]", good["pairs"])[1:]
            traps.append(TrapResponse(response={"pairs": pairs}, misconception="missed_zero"))
        else:
            name = next(iter(p.vars))
            bad = {**cast("dict[str, Any]", good["values"]), name: p.vars[name].max + 1}
            if p.accept > 1:
                bad = {name: [p.vars[name].max + 1] * p.accept}
            wrong_resp = {**good, "values": bad}
            reason = grade_inequality(p, wrong_resp).verdict.reason
            traps.append(TrapResponse(response=wrong_resp, misconception=cast("str", reason)))
        return SampleResponses(valid=(good,), invalid=({}, {next(iter(good)): "bad"}), traps=tuple(traps))

    def verify_round(self, built: BuiltRound, key: Mapping[str, Any]) -> list[str]:
        issues: list[str] = []
        p = InequalitySetParams.model_validate(key["params"])
        if not grade_inequality(p, example_response(p)).verdict.correct:
            issues.append("The example response is not accepted.")
        if {"values", "set", "signs", "pairs", "solution"} & set(built.stimulus):
            issues.append("Stimulus must not leak a solution.")
        return issues
