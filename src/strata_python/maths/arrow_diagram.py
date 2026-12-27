"""Arrow diagram generator and `Verdict` checker (`strata.maths.arrow_diagram@1`).

Function machines and arrow diagrams with missing numbers and `[sign, number]` labels, as learning-research's
`arrow-diagram` exercise has them, plus the optional `ops` limit of spec `family-rule-selection-extension` (Year 1 uses
`+` and `-` only). Any operation that reaches the target passes. An inverse arrow is an ordinary arrow listed from its
source node."""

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
    "ArrowDiagramGenerator",
    "ArrowDiagramParams",
    "arrow_apply",
    "check_arrow_diagram",
    "example_response",
    "solve_arrow_diagram",
]

ArrowOp = Literal["+", "\u2212", "\u00d7", "\u00f7"]
_ALL_OPS: tuple[ArrowOp, ...] = ("+", "\u2212", "\u00d7", "\u00f7")
_MAX_VALUE = 1000
Arrow = tuple[int, int, "str | None", "int | None"]


def arrow_apply(value: int, op: str, n: int) -> int | None:
    """One arrow from `value`; None when it leaves the whole numbers (negative or inexact)."""
    if op == "+":
        return value + n
    if op == "\u2212":
        return value - n if value >= n else None
    if op == "\u00d7":
        return value * n
    return value // n if n and value % n == 0 else None


def _backwards(value: int, op: str, n: int) -> int | None:
    """The only number that the arrow turns into `value`, when there is exactly one."""
    if op == "+":
        return value - n if value >= n else None
    if op == "\u2212":
        return value + n
    if op == "\u00d7":
        return value // n if n and value % n == 0 else None
    return value * n if n else None


def solve_arrow_diagram(numbers: Sequence[int | None], arrows: Sequence[Arrow]) -> list[int] | None:
    """Fill the missing nodes from the known arrows, in either direction; None if it cannot or is inconsistent."""
    nodes = list(numbers)
    changed = True
    while changed:
        changed = False
        for i, j, op, n in arrows:
            if op is None or n is None:
                continue
            here, there = nodes[i], nodes[j]
            if here is not None:
                result = arrow_apply(here, op, n)
                if result is None or (there is not None and there != result):
                    return None
                if there is None:
                    nodes[j] = result
                    changed = True
            elif there is not None:
                back = _backwards(there, op, n)
                if back is None:
                    if op == "\u00d7" and n == 0 and there == 0:
                        continue  # anything times 0 is 0: another arrow has to find the source
                    return None
                nodes[i] = back
                changed = True
    if any(x is None for x in nodes):
        return None
    return cast("list[int]", nodes)


def _label_for(a: int, b: int, ops: Sequence[str]) -> list[Any] | None:
    """The label `example` offers for a blank arrow from `a` to `b` using only `ops`."""
    if a and b > a and b % a == 0 and "\u00d7" in ops and "+" not in ops:
        return ["\u00d7", b // a]
    if b >= a and "+" in ops:
        return ["+", b - a]
    if b <= a and "\u2212" in ops:
        return ["\u2212", a - b]
    if a and b % a == 0 and "\u00d7" in ops:
        return ["\u00d7", b // a]
    if b and a % b == 0 and "\u00f7" in ops:
        return ["\u00f7", a // b]
    if a == b == 0:
        for op in ("\u00d7", "\u00f7"):
            if op in ops:
                return [op, 1]
    return None


class ArrowDiagramParams(PooledParams):
    """Authored diagram, or empty `numbers` for a seeded random chain."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    numbers: tuple[int | None, ...] = Field(default=(), max_length=8)
    arrows: tuple[tuple[int, int, ArrowOp | None, int | None], ...] = Field(default=(), max_length=12)
    ops: tuple[ArrowOp, ...] = _ALL_OPS
    # Draw each arrow as a function machine the number goes through.
    machine: bool = False

    @model_validator(mode="after")
    def _check(self) -> ArrowDiagramParams:
        if not self.ops or len(set(self.ops)) != len(self.ops):
            raise ValueError("ops must be a non-empty set of signs.")
        if not self.numbers and not self.arrows:
            if not {"+", "\u2212"} & set(self.ops):
                raise ValueError("a random diagram needs + or \u2212 in ops.")
            return self
        if len(self.numbers) < 2 or not self.arrows:
            raise ValueError("a diagram needs at least two nodes and one arrow.")
        if any(x is not None and not 0 <= x <= _MAX_VALUE for x in self.numbers):
            raise ValueError("nodes must be 0 to 1000.")
        size = len(self.numbers)
        for i, j, op, n in self.arrows:
            if not (0 <= i < size and 0 <= j < size) or i == j:
                raise ValueError("an arrow must join two different nodes.")
            if (op is None) != (n is None):
                raise ValueError("an arrow's sign and number are blank together.")
            if op is not None and (op not in self.ops or not 0 <= cast("int", n) <= _MAX_VALUE):
                raise ValueError("an arrow uses a sign outside ops or a number out of range.")
        solved = solve_arrow_diagram(self.numbers, self.arrows)
        if solved is None or any(x > _MAX_VALUE for x in solved):
            raise ValueError("missing numbers cannot be inferred from the arrows.")
        for i, j, op, _ in self.arrows:
            if op is None and _label_for(solved[i], solved[j], self.ops) is None:
                raise ValueError("a blank arrow has no label within ops.")
        return self


def example_response(p: ArrowDiagramParams) -> dict[str, Any]:
    """Missing numbers in node order and a label for each blank arrow in arrow order."""
    solved = cast("list[int]", solve_arrow_diagram(p.numbers, p.arrows))
    return {
        "values": [v for v, given in zip(solved, p.numbers, strict=True) if given is None],
        "labels": [_label_for(solved[i], solved[j], p.ops) for i, j, op, _ in p.arrows if op is None],
    }


def check_arrow_diagram(p: ArrowDiagramParams, response: object) -> Verdict:
    """Missing numbers exact; each blank label any allowed sign and number that reaches the target."""
    if not isinstance(response, Mapping):
        return Verdict(False, 0.0, "invalid_value")
    r = cast("Mapping[str, object]", response)
    solved = cast("list[int]", solve_arrow_diagram(p.numbers, p.arrows))
    want = [v for v, given in zip(solved, p.numbers, strict=True) if given is None]
    blank = [(i, j) for i, j, op, _ in p.arrows if op is None]
    values, labels = r.get("values"), r.get("labels")
    if not isinstance(values, (list, tuple)) or not isinstance(labels, (list, tuple)):
        return Verdict(False, 0.0, "invalid_value")
    vals = cast("Sequence[object]", values)
    labs = cast("Sequence[object]", labels)
    if len(vals) != len(want) or len(labs) != len(blank):
        return Verdict(False, 0.0, "wrong_length")
    if any(v is not None and not (is_strict_int(v) and 0 <= v <= 10**6) for v in vals):
        return Verdict(False, 0.0, "invalid_value")
    total = len(want) + len(blank)
    good = sum(1 for got, exp in zip(vals, want, strict=True) if got == exp)
    reason: str | None = None
    if good < len(want):
        reason = "blank" if any(v is None for v in vals) else "wrong_value"
    for (i, j), label in zip(blank, labs, strict=True):
        if not isinstance(label, (list, tuple)) or len(cast("Sequence[object]", label)) != 2:
            return Verdict(False, 0.0, "invalid_value")
        op, n = cast("Sequence[object]", label)
        if op is None or n is None:
            reason = reason or "blank"
            continue
        op = (
            {"-": "\u2212", "\u2013": "\u2212", "x": "\u00d7", "*": "\u00d7", "/": "\u00f7"}.get(op, op)
            if isinstance(op, str)
            else op
        )
        if op not in _ALL_OPS or not is_strict_int(n) or not 0 <= n <= 10**6:
            return Verdict(False, 0.0, "invalid_value")
        if op not in p.ops:
            reason = reason or "op_not_allowed"
            continue
        a, b = solved[i], solved[j]
        if arrow_apply(a, cast("str", op), n) == b:
            good += 1
        elif arrow_apply(b, cast("str", op), n) == a:
            reason = reason or "reversed_arrow"
        elif n == abs(b - a):
            reason = reason or "wrong_sign"
        else:
            reason = reason or "wrong_value"
    if total and good == total:
        return Verdict(True, 1.0)
    return Verdict(False, good / total if total else 0.0, reason or "wrong_value")


def _random_params(ops: Sequence[ArrowOp], rng: random.Random) -> ArrowDiagramParams:
    signs = [o for o in ops if o in ("+", "\u2212")] or ["+", "\u2212"]
    length = rng.randint(2, 4)
    # Taking away only: start high enough for every step to take at least 1.
    numbers = [rng.randint(length - 1 if signs == ["\u2212"] else 0, 19 if signs == ["+"] else 20)]
    steps: list[tuple[ArrowOp, int]] = []
    for k in range(length - 1):
        here = numbers[-1]
        choices = [s for s in signs if (s == "+" and here < 20) or (s == "\u2212" and here > 0)]
        # Full at 20 with only adding left: the chain ends here.
        if not choices:
            break
        op = cast("ArrowOp", rng.choice(choices))
        spare = length - 2 - k if signs == ["\u2212"] else 0
        n = rng.randint(1, min(10, 20 - here if op == "+" else here - spare))
        numbers.append(here + n if op == "+" else here - n)
        steps.append((op, n))
    shown: list[int | None] = list(numbers)
    arrows: list[tuple[int, int, ArrowOp | None, int | None]] = []
    for i, (op, n) in enumerate(steps):
        # A blank label needs both ends printed, so an arrow whose source is hidden can only hide its target.
        if shown[i] is not None and rng.random() < 0.5:
            arrows.append((i, i + 1, None, None))
        else:
            arrows.append((i, i + 1, op, n))
            shown[i + 1] = None
    return ArrowDiagramParams(numbers=tuple(shown), arrows=tuple(arrows), ops=tuple(ops))


class ArrowDiagramGenerator:
    """Native generator for `strata.maths.arrow_diagram@1`."""

    ref = "strata.maths.arrow_diagram"
    version = 1

    @property
    def ParamsModel(self) -> type[BaseModel]:
        return ArrowDiagramParams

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
        p = cast("ArrowDiagramParams", params)
        if not p.numbers:
            p = _random_params(p.ops, rng).model_copy(update={"machine": p.machine})
        blank_label = any(arrow[3] is None for arrow in p.arrows)
        default = "Fill in the missing numbers and arrow labels." if blank_label else "Fill in the missing numbers."
        prompt = format_text(wording.prompt, default, {})
        say = format_text(wording.say, prompt, {})
        return BuiltRound(
            prompt=prompt,
            say=say,
            answer=None,
            stimulus={
                "kind": "arrow_diagram",
                "numbers": list(p.numbers),
                "arrows": [list(a) for a in p.arrows],
                "ops": list(p.ops),
                **({"machine": True} if p.machine else {}),
            },
            key={"params": p.model_dump(mode="json")},
        )

    def check(self, key: Mapping[str, Any], response: Mapping[str, Any]) -> Verdict:
        return check_arrow_diagram(ArrowDiagramParams.model_validate(key["params"]), response)

    def sample_responses(self, built: BuiltRound, key: Mapping[str, Any]) -> SampleResponses:
        del built
        p = ArrowDiagramParams.model_validate(key["params"])
        good = example_response(p)
        values = list(cast("list[int]", good["values"]))
        labels = [list(x) for x in cast("list[list[Any]]", good["labels"])]
        bad: dict[str, Any] = {"values": values, "labels": labels}
        if values:
            bad = {"values": [values[0] + 1, *values[1:]], "labels": labels}
        elif labels:
            bad = {"values": values, "labels": [[labels[0][0], labels[0][1] + 1], *labels[1:]]}
        traps: tuple[TrapResponse, ...] = ()
        reason = check_arrow_diagram(p, bad).reason
        if reason:
            traps = (TrapResponse(response=bad, misconception=reason),)
        return SampleResponses(valid=(good,), invalid=({}, {"values": "bad", "labels": []}), traps=traps)

    def verify_round(self, built: BuiltRound, key: Mapping[str, Any]) -> list[str]:
        issues: list[str] = []
        p = ArrowDiagramParams.model_validate(key["params"])
        if not check_arrow_diagram(p, example_response(p)).correct:
            issues.append("The example response is not accepted.")
        if {"values", "labels", "solution"} & set(built.stimulus):
            issues.append("Stimulus must not leak the answer.")
        return issues
