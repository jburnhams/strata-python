"""Rule rewrite generator and `Verdict` checker (`strata.maths.rule_rewrite@1`).

Complete a table for a two-variable rule (x + y = k, y - x = k, or a + b = c) and write the rule another way from
tiles (learning-research spec `family-rule-selection-extension`). A form is read as a linear equation and compared with
the rule up to sign, so `17 - a = b`, `b + a = 17` and `b = 17 - a` are all the same rule."""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, model_validator

from strata_python.exercises import Verdict
from strata_python.maths._common import format_text, is_strict_int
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
    "RuleRewriteGenerator",
    "RuleRewriteParams",
    "check_form",
    "check_rule_rewrite",
    "example_response",
]

_MINUS = ("\u2212", "-", "\u2013")
Side = list[tuple[int, str]]  # (+1 or -1, term)
Canonical = frozenset[tuple[str, ...]]


class Relation(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    type: Literal["sum", "diff", "triple"]
    k: int | None = Field(default=None, ge=0, le=100)

    @model_validator(mode="after")
    def _check(self) -> Relation:
        if (self.type == "triple") != (self.k is None):
            raise ValueError("sum and diff need k; triple has none.")
        return self


class RuleRewriteParams(PooledParams):
    """Authored table, or no `vars` for a seeded random rule."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    vars: tuple[str, ...] = Field(default=(), max_length=3)
    relation: Relation | None = None
    table: tuple[tuple[int | None, ...], ...] = Field(default=(), max_length=24)
    own_column: bool = False  # the older way to ask for one column of the learner's own
    own_columns: int = Field(default=0, ge=0, le=4)
    ask_k: bool = False  # the rule shows `a + b = _` and the constant must be entered
    forms: int = Field(default=2, ge=1, le=3)
    given: tuple[str, ...] | None = None

    @model_validator(mode="after")
    def _check(self) -> RuleRewriteParams:
        if not self.vars:
            if self.ask_k or self.own_columns:
                raise ValueError("ask_k and own_columns need an authored table.")
            return self
        if self.relation is None:
            raise ValueError("relation is required with vars.")
        need = 3 if self.relation.type == "triple" else 2
        if len(self.vars) != need or len(set(self.vars)) != need:
            raise ValueError(f"{self.relation.type} needs {need} different variables.")
        if any(not v or len(v) > 20 or v in ("=", "+", *_MINUS) or v.isdigit() for v in self.vars):
            raise ValueError("variables are names or symbols.")
        if not 2 <= len(self.table) <= 24:
            raise ValueError("the table has 2 to 24 columns.")
        if self.ask_k and (self.relation.k is None or self.given is not None):
            raise ValueError("ask_k needs a constant and no given rule, which would show it.")
        for column in self.table:
            if len(column) != need:
                raise ValueError("each column has one cell per variable.")
            if any(x is not None and not 0 <= x <= 200 for x in column):
                raise ValueError("table values must be 0 to 200.")
            if _complete(self.relation, column) is None:
                raise ValueError(f"column {column} cannot be completed with whole numbers that fit the rule.")
        if self.given is not None and check_form(self, list(self.given)) is not None:
            raise ValueError("given must state the rule.")
        if len(_own_examples(self)) < _owns(self):
            raise ValueError("there are not enough columns of one's own left to ask for.")
        if len(example_response(self)["forms"]) < self.forms:
            raise ValueError("there are not enough different rewrites for forms.")
        return self


def _owns(p: RuleRewriteParams) -> int:
    return p.own_columns or int(p.own_column)


def _own_examples(p: RuleRewriteParams) -> list[list[int]]:
    """Columns that fit the rule and are not printed ones."""
    relation = cast("Relation", p.relation)
    printed = (
        {tuple(cast("list[int]", _complete(relation, c))) for c in p.table} if _owns(p) > 1 else set[tuple[int, ...]]()
    )
    out: list[list[int]] = []
    for n in range(201):
        k = relation.k or 0
        column = [n, k - n] if relation.type == "sum" else [n, n + k] if relation.type == "diff" else [n, 0, n]
        if len(out) < _owns(p) and _fits(relation, column) and tuple(column) not in printed:
            out.append(column)
    return out


def _complete(relation: Relation, column: Sequence[int | None]) -> list[int] | None:
    """The column with its one blank filled from the rule; None when unsolvable or it breaks the rule."""
    blanks = [i for i, x in enumerate(column) if x is None]
    if len(blanks) > 1:
        return None
    full = list(column)
    if blanks:
        i = blanks[0]
        others = [x for x in column if x is not None]
        if relation.type == "sum":
            value = cast("int", relation.k) - others[0]
        elif relation.type == "diff":  # y - x = k
            value = others[0] + cast("int", relation.k) if i == 1 else others[0] - cast("int", relation.k)
        else:
            value = others[0] + others[1] if i == 2 else cast("int", column[2]) - others[0]
        if value < 0:
            return None
        full[i] = value
    done = [x for x in full if x is not None]
    return done if len(done) == len(full) and _fits(relation, done) else None


def _fits(relation: Relation, column: Sequence[int]) -> bool:
    if any(x < 0 for x in column):
        return False
    if relation.type == "sum":
        return column[0] + column[1] == relation.k
    if relation.type == "diff":
        return column[1] - column[0] == relation.k
    return column[0] + column[1] == column[2]


def _parse(tokens: object, variables: Sequence[str]) -> tuple[Side, Side] | None:
    """Three terms and `=`: a lone term on one side, a two-term + or - on the other."""
    if not isinstance(tokens, (list, tuple)):
        return None
    raw = cast("Sequence[object]", tokens)
    if len(raw) != 5 or not all(isinstance(t, str) and len(t) <= 20 for t in raw):
        return None
    words = cast("Sequence[str]", raw)

    def term(t: str) -> bool:
        return t in variables or (t.isascii() and t.isdigit())

    def side(part: Sequence[str]) -> Side | None:
        if len(part) == 1:
            return [(1, part[0])] if term(part[0]) else None
        if len(part) == 3 and term(part[0]) and term(part[2]) and part[1] in ("+", *_MINUS):
            return [(1, part[0]), (1 if part[1] == "+" else -1, part[2])]
        return None

    equals = [i for i, t in enumerate(words) if t == "="]
    if len(equals) != 1 or equals[0] not in (1, 3):
        return None
    left, right = side(words[: equals[0]]), side(words[equals[0] + 1 :])
    return None if left is None or right is None else (left, right)


def _vector(form: tuple[Side, Side], variables: Sequence[str]) -> tuple[int, ...]:
    """Coefficients of left - right for each variable, then the constant."""
    out = [0] * (len(variables) + 1)
    for direction, side in ((1, form[0]), (-1, form[1])):
        for sign, t in side:
            if t in variables:
                out[variables.index(t)] += direction * sign
            else:
                out[-1] += direction * sign * int(t)
    return tuple(out)


def _canonical(form: tuple[Side, Side]) -> Canonical:
    """Identity up to swapping sides and commuting `+`."""

    def word(side: Side) -> tuple[str, ...]:
        if len(side) == 1:
            return ("t", side[0][1])
        if side[1][0] > 0:
            return ("+", *sorted((side[0][1], side[1][1])))
        return ("\u2212", side[0][1], side[1][1])

    return frozenset({word(form[0]), word(form[1])})


def _target(p: RuleRewriteParams) -> tuple[int, ...]:
    relation = cast("Relation", p.relation)
    if relation.type == "sum":
        return (1, 1, -cast("int", relation.k))
    if relation.type == "diff":
        return (-1, 1, -cast("int", relation.k))
    return (1, 1, -1, 0)


def check_form(p: RuleRewriteParams, tokens: object) -> str | None:
    """None when `tokens` states the rule; else why not (`not_an_equation`, `identity`, `missing_variable`,
    `wrong_constant`, `sign_error`)."""
    form = _parse(tokens, p.vars)
    if form is None:
        return "not_an_equation"
    vector, target = _vector(form, p.vars), _target(p)
    if not any(vector):
        return "identity"
    names = [t for side in form for _, t in side if t in p.vars]
    if set(names) != set(p.vars):
        return "missing_variable"
    numbers = [t for side in form for _, t in side if t not in p.vars]
    if p.relation is not None and p.relation.k is not None and numbers != [str(p.relation.k)]:
        return "wrong_constant"
    if len(names) != len(set(names)) or vector not in (target, tuple(-x for x in target)):
        return "sign_error"
    return None


def example_response(p: RuleRewriteParams) -> dict[str, Any]:
    """Blanks in column order, a free column when asked, and `forms` different rewrites."""
    relation = cast("Relation", p.relation)
    values: list[int] = []
    for column in p.table:
        full = cast("list[int]", _complete(relation, column))
        values += [full[i] for i, x in enumerate(column) if x is None]
    x, y = p.vars[0], p.vars[1]
    k = str(relation.k)
    if relation.type == "sum":
        options = [[y, "=", k, "\u2212", x], [x, "=", k, "\u2212", y], [y, "+", x, "=", k]]
    elif relation.type == "diff":
        options = [[y, "=", x, "+", k], [x, "=", y, "\u2212", k], [y, "\u2212", x, "=", k]]
    else:
        c = p.vars[2]
        options = [[x, "=", c, "\u2212", y], [y, "=", c, "\u2212", x], [y, "+", x, "=", c], [x, "+", y, "=", c]]
    given = _parse(list(p.given), p.vars) if p.given else None
    seen: list[Canonical] = [_canonical(given)] if given else []
    forms: list[list[str]] = []
    for option in options:
        parsed = cast("tuple[Side, Side]", _parse(option, p.vars))
        if _canonical(parsed) not in seen and len(forms) < p.forms:
            seen.append(_canonical(parsed))
            forms.append(option)
    out: dict[str, Any] = {"values": values, "forms": forms}
    if _owns(p):
        columns = _own_examples(p)
        out["own"] = columns[0] if _owns(p) == 1 and columns else columns
    if p.ask_k:
        out["k"] = relation.k
    return out


def check_rule_rewrite(p: RuleRewriteParams, response: object) -> Verdict:
    """Check table blanks, the free column and every rewrite."""
    if not isinstance(response, Mapping):
        return Verdict(False, 0.0, "invalid_value")
    r = cast("Mapping[str, object]", response)
    want = cast("list[int]", example_response(p)["values"])
    values = r.get("values", [])
    forms = r.get("forms")
    if not isinstance(values, (list, tuple)) or not isinstance(forms, (list, tuple)):
        return Verdict(False, 0.0, "invalid_value")
    vals = cast("Sequence[object]", values)
    rows = cast("Sequence[object]", forms)
    if len(vals) != len(want) or len(rows) != p.forms:
        return Verdict(False, 0.0, "wrong_length")
    if any(v is not None and not is_strict_int(v) for v in vals):
        return Verdict(False, 0.0, "invalid_value")
    owns = _owns(p)
    total = len(want) + p.forms + owns + int(p.ask_k)
    good = sum(1 for got, exp in zip(vals, want, strict=True) if got == exp)
    reason: str | None = None if good == len(want) else "wrong_table"
    if owns:
        relation = cast("Relation", p.relation)
        own = r.get("own")
        cells: Sequence[object] = cast("Sequence[object]", own) if isinstance(own, (list, tuple)) else ()
        # One column of one's own may be sent bare.
        columns: Sequence[object] = (
            [cells] if owns == 1 and cells and not isinstance(cells[0], (list, tuple)) else cells
        )
        printed = {tuple(cast("list[int]", _complete(relation, c))) for c in p.table}
        fitting: set[tuple[int, ...]] = set()
        for column in columns[:owns]:
            if not isinstance(column, (list, tuple)):
                continue
            values_of = cast("Sequence[object]", column)
            if len(values_of) == len(p.vars) and all(is_strict_int(c) and 0 <= c <= 1000 for c in values_of):
                numbers = tuple(cast("Sequence[int]", values_of))
                if _fits(relation, numbers) and (owns == 1 or numbers not in printed):
                    fitting.add(numbers)
        good += len(fitting)
        if len(fitting) < owns:
            reason = reason or "own_column"
    if p.ask_k:
        if is_strict_int(r.get("k")) and r.get("k") == cast("Relation", p.relation).k:
            good += 1
        else:
            reason = reason or "wrong_constant"
    given = _parse(list(p.given), p.vars) if p.given else None
    seen: list[Canonical] = [_canonical(given)] if given else []
    for tokens in rows:
        problem = check_form(p, tokens)
        if problem is None:
            canonical = _canonical(cast("tuple[Side, Side]", _parse(tokens, p.vars)))
            if canonical in seen:
                problem = "repeated_form"
            seen.append(canonical)
        if problem is None:
            good += 1
        else:
            reason = reason or problem
    if good == total:
        return Verdict(True, 1.0)
    return Verdict(False, good / total, reason or "wrong_table")


def _random_params(rng: random.Random) -> RuleRewriteParams:
    kind: Literal["sum", "diff"] = rng.choice(("sum", "diff"))
    k = rng.randint(3, 20)
    columns: list[list[int | None]] = []
    xs = rng.sample(range(0, k + 1) if kind == "sum" else range(0, 21), min(4, k + 1))
    for x in xs:
        columns.append([x, k - x] if kind == "sum" else [x, x + k])
    for i in rng.sample(range(len(columns)), rng.randint(2, 3)):
        columns[i][rng.randrange(2)] = None
    a, b = "a", "b"
    given = (a, "+", b, "=", str(k)) if kind == "sum" else (b, "\u2212", a, "=", str(k))
    return RuleRewriteParams(
        vars=(a, b),
        relation=Relation(type=kind, k=k),
        table=tuple(tuple(c) for c in columns),
        forms=2,
        given=given,
    )


def _tiles(p: RuleRewriteParams) -> dict[str, list[str]]:
    relation = cast("Relation", p.relation)
    numbers: list[str] = []
    if relation.k is not None:
        k = relation.k
        # Where the constant is asked for, where it sits among the tiles must not give it away.
        low = max(0, k - 1 - (k % 4 if p.ask_k else 0))
        numbers = [str(n) for n in sorted({k, max(0, k - 1), k + 1, k + 2})]
        if p.ask_k:
            numbers = [str(n) for n in range(low, low + 6)]
    return {"variables": list(p.vars), "numbers": numbers, "operators": ["+", "\u2212", "="]}


class RuleRewriteGenerator:
    """Native generator for `strata.maths.rule_rewrite@1`."""

    ref = "strata.maths.rule_rewrite"
    version = 1

    @property
    def ParamsModel(self) -> type[BaseModel]:
        return RuleRewriteParams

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
        return frozenset({"forms"})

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
        p = cast("RuleRewriteParams", params)
        if not p.vars:
            p = _random_params(rng)
        fmt = {"forms": p.forms}
        # How many rewrites are wanted is said: one is otherwise a fair answer to "another way".
        again = "another way" if p.forms == 1 else "{forms} other ways"
        prompt = format_text(wording.prompt, f"Fill in the table. Write the rule {again}.", fmt)
        say = format_text(wording.say, prompt, fmt)
        return BuiltRound(
            prompt=prompt,
            say=say,
            answer=None,
            stimulus={
                "kind": "rule_rewrite",
                "vars": list(p.vars),
                "table": [list(c) for c in p.table],
                "own_column": _owns(p) > 0,
                "own_columns": _owns(p),
                "ask_k": p.ask_k,
                "forms": p.forms,
                "given": None if p.given is None else list(p.given),
                "tiles": _tiles(p),
            },
            key={"params": p.model_dump(mode="json")},
        )

    def check(self, key: Mapping[str, Any], response: Mapping[str, Any]) -> Verdict:
        return check_rule_rewrite(RuleRewriteParams.model_validate(key["params"]), response)

    def sample_responses(self, built: BuiltRound, key: Mapping[str, Any]) -> SampleResponses:
        del built
        p = RuleRewriteParams.model_validate(key["params"])
        good = example_response(p)
        forms = cast("list[list[str]]", good["forms"])
        x = p.vars[0]
        bad = {**good, "forms": [[x, "=", x, "+", "0"], *forms[1:]]}
        reason = check_rule_rewrite(p, bad).reason
        traps = (TrapResponse(response=bad, misconception=reason),) if reason else ()
        return SampleResponses(valid=(good,), invalid=({}, {"values": [], "forms": "bad"}), traps=traps)

    def verify_round(self, built: BuiltRound, key: Mapping[str, Any]) -> list[str]:
        issues: list[str] = []
        p = RuleRewriteParams.model_validate(key["params"])
        good = example_response(p)
        if len(cast("list[object]", good["forms"])) != p.forms:
            issues.append("There are not enough different rewrites for forms.")
        if not check_rule_rewrite(p, good).correct:
            issues.append("The example response is not accepted.")
        if {"values", "own", "solution"} & set(built.stimulus):
            issues.append("Stimulus must not leak the answer.")
        return issues
