"""Reusable missing-slot equation generator and `Verdict` checker (`strata.maths.missing_equation@1`).

Matches the `missing-equation` exercise family: integer `+`, `-`, `*`, `/` with one missing slot, exact division,
nonzero divisor, and unique solution."""

from __future__ import annotations

import random
from collections.abc import Mapping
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

__all__ = ["MissingEquationGenerator", "MissingEquationParams", "check_missing_equation"]

Op = Literal["+", "-", "*", "/"]
Slot = Literal["left", "right", "result"]
_OP_SYMBOL: dict[str, str] = {"+": "+", "-": "−", "*": "×", "/": "÷"}  # noqa: RUF001


class MissingEquationParams(PooledParams):
    model_config = ConfigDict(extra="forbid", frozen=True)

    operations: tuple[Op, ...] = ("+", "-")
    min_value: int = Field(default=1, ge=0, le=100)
    max_value: int = Field(default=12, ge=1, le=100)
    missing_slot: Literal["result", "left", "right", "mixed"] = "mixed"
    allow_zero: bool = False
    # `max_value` bounds the two numbers worked on; this bounds every number printed, the sum or product too.
    max_result: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def _check_bounds(self) -> MissingEquationParams:
        if not self.operations:
            raise ValueError("operations must not be empty.")
        if self.min_value > self.max_value:
            raise ValueError(f"min_value ({self.min_value}) must be <= max_value ({self.max_value}).")
        if not self.allow_zero and self.min_value == 0:
            raise ValueError("min_value must be >= 1 unless allow_zero=True.")
        lo = 0 if self.allow_zero else max(1, self.min_value)
        smallest = {"+": 2 * lo, "-": 2 * lo, "*": max(1, lo) ** 2, "/": max(1, lo) ** 2}
        if self.max_result is not None and any(smallest[op] > self.max_result for op in self.operations):
            raise ValueError(f"max_result ({self.max_result}) is too small for min_value ({self.min_value}).")
        return self


def _eval_op(left: int, op: Op, right: int) -> int | None:
    if op == "+":
        return left + right
    if op == "-":
        return left - right
    if op == "*":
        return left * right
    if right == 0 or left % right != 0:
        return None
    return left // right


def _wrong_op_value(left: int, op: Op, right: int, result: int, missing: Slot) -> int | None:
    """Common inverse/opposite-operation slip when solving for the missing slot."""
    if missing == "result":
        alt: dict[Op, int | None] = {
            "+": left - right,
            "-": left + right,
            "*": left + right,
            "/": left * right,
        }
        return alt[op]
    if missing == "left":
        alt_l: dict[Op, int | None] = {
            "+": result + right,
            "-": result - right,
            "*": result * right,
            "/": result + right,
        }
        return alt_l[op]
    alt_r: dict[Op, int | None] = {
        "+": result + left,
        "-": result + left,
        "*": result * left,
        "/": result * left,
    }
    return alt_r[op]


def check_missing_equation(
    left: int,
    op: Op,
    right: int,
    result: int,
    missing: Slot,
    value: object,
) -> Verdict:
    """Substitute `value` into `missing` slot and check exact integer equality."""
    if isinstance(value, float):
        return Verdict(False, 0.0, "not_integer")
    if not is_strict_int(value):
        return Verdict(False, 0.0, "invalid_value")
    val = value
    cand_left = val if missing == "left" else left
    cand_right = val if missing == "right" else right
    cand_result = val if missing == "result" else result
    if op == "/" and cand_right == 0:
        return Verdict(False, 0.0, "invalid_value")
    computed = _eval_op(cand_left, op, cand_right)
    if computed == cand_result:
        return Verdict(True, 1.0)
    answer = {"left": left, "right": right, "result": result}[missing]
    if abs(val - answer) == 1:
        return Verdict(False, 0.0, "off_by_one")
    wrong_op = _wrong_op_value(left, op, right, result, missing)
    if wrong_op is not None and wrong_op != answer and val == wrong_op:
        return Verdict(False, 0.0, "wrong_operation")
    return Verdict(False, 0.0)


def _draw_equation(p: MissingEquationParams, rng: random.Random) -> tuple[int, Op, int, int, Slot]:
    op = rng.choice(p.operations)
    lo = 0 if p.allow_zero else max(1, p.min_value)
    hi = p.max_value
    if op == "+":
        a = rng.randint(lo, hi)
        b = rng.randint(lo, hi)
        res = a + b
    elif op == "-":
        b = rng.randint(lo, hi)
        res = rng.randint(lo, hi)
        a = b + res
    elif op == "*":
        m_lo = max(1, lo)  # keep factors nonzero so missing operand is always unique
        a = rng.randint(m_lo, hi)
        b = rng.randint(m_lo, hi)
        res = a * b
    else:
        d_lo = max(1, lo)
        b = rng.randint(d_lo, hi)
        res = rng.randint(d_lo, hi)
        a = b * res
    missing: Slot = p.missing_slot if p.missing_slot != "mixed" else rng.choice(("left", "right", "result"))
    return a, op, b, res, missing


def _sample_equation(p: MissingEquationParams, rng: random.Random) -> tuple[int, Op, int, int, Slot]:
    """One equation whose numbers are all within `max_result`, drawn again until one is (the params are checked to
    allow one)."""
    top = p.max_result
    if top is not None:  # no operand above the bound either, so most draws fit
        p = p.model_copy(update={"max_value": min(p.max_value, top)})
    while True:
        a, op, b, res, missing = _draw_equation(p, rng)
        if top is None or max(a, b, res) <= top:
            return a, op, b, res, missing


_PLACEHOLDERS = frozenset({"equation_text", "op_symbol"})


class MissingEquationGenerator:
    """Native generator for `strata.maths.missing_equation@1`."""

    ref = "strata.maths.missing_equation"
    version = 1

    @property
    def ParamsModel(self) -> type[BaseModel]:
        return MissingEquationParams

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
        return _PLACEHOLDERS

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
        p = cast("MissingEquationParams", params)
        left, op, right, result, missing = _sample_equation(p, rng)
        shown_left = None if missing == "left" else left
        shown_right = None if missing == "right" else right
        shown_result = None if missing == "result" else result
        sym = _OP_SYMBOL[op]
        l_txt = "?" if shown_left is None else str(shown_left)
        r_txt = "?" if shown_right is None else str(shown_right)
        res_txt = "?" if shown_result is None else str(shown_result)
        eq_text = f"{l_txt} {sym} {r_txt} = {res_txt}"
        answer = {"left": left, "right": right, "result": result}[missing]
        values = {"equation_text": eq_text, "op_symbol": sym}
        prompt = format_text(wording.prompt, "Find the missing number: {equation_text}", values)
        say = format_text(wording.say, prompt, values)
        return BuiltRound(
            prompt=prompt,
            say=say,
            answer=str(answer),
            stimulus={
                "kind": "missing_equation",
                "left": shown_left,
                "op": op,
                "right": shown_right,
                "result": shown_result,
                "display": eq_text,
            },
            key={
                "left": left,
                "op": op,
                "right": right,
                "result": result,
                "missing": missing,
                "answer": answer,
            },
        )

    def check(self, key: Mapping[str, Any], response: Mapping[str, Any]) -> Verdict:
        return check_missing_equation(
            int(key["left"]),
            cast("Op", key["op"]),
            int(key["right"]),
            int(key["result"]),
            cast("Slot", key["missing"]),
            response.get("value"),
        )

    def sample_responses(self, built: BuiltRound, key: Mapping[str, Any]) -> SampleResponses:
        del built
        left, right, result = int(key["left"]), int(key["right"]), int(key["result"])
        op = cast("Op", key["op"])
        missing = cast("Slot", key["missing"])
        answer = int(key["answer"])
        traps: list[TrapResponse] = [TrapResponse(response={"value": answer + 1}, misconception="off_by_one")]
        wrong_op = _wrong_op_value(left, op, right, result, missing)
        if wrong_op is not None and wrong_op != answer and abs(wrong_op - answer) != 1:
            traps.append(TrapResponse(response={"value": wrong_op}, misconception="wrong_operation"))
        return SampleResponses(
            valid=({"value": answer},),
            invalid=({"value": 1.5}, {"value": "abc"}),
            traps=tuple(traps),
        )

    def verify_round(self, built: BuiltRound, key: Mapping[str, Any]) -> list[str]:
        issues: list[str] = []
        left, right, result = int(key["left"]), int(key["right"]), int(key["result"])
        op = cast("Op", key["op"])
        if op == "/" and right == 0:
            issues.append("Division equation has zero divisor.")
        if _eval_op(left, op, right) != result:
            issues.append(f"Equation is not true: {left} {op} {right} != {result}.")
        if "answer" in built.stimulus:
            issues.append("Stimulus must not leak answer.")
        return issues
