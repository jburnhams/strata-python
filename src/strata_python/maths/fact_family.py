"""Reusable addition/subtraction fact family generator and `Verdict` checker (`strata.maths.fact_family@1`).

Given three related numbers `(a, b, a + b)`, the learner supplies the complete family of distinct addition and
subtraction equations (4 equations when `a != b`, 2 when `a == b`)."""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from typing import Any, cast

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

__all__ = ["FactFamilyGenerator", "FactFamilyParams", "check_fact_family", "expected_fact_family"]


class FactFamilyParams(PooledParams):
    model_config = ConfigDict(extra="forbid", frozen=True)

    min_part: int = Field(default=1, ge=1, le=50)
    max_part: int = Field(default=10, ge=1, le=50)
    allow_doubles: bool = True

    @model_validator(mode="after")
    def _check_bounds(self) -> FactFamilyParams:
        if self.min_part > self.max_part:
            raise ValueError(f"min_part ({self.min_part}) must be <= max_part ({self.max_part}).")
        if not self.allow_doubles and self.min_part == self.max_part:
            raise ValueError("allow_doubles=False requires min_part < max_part.")
        return self


EquationKey = tuple[int, str, int, int]


def expected_fact_family(a: int, b: int) -> frozenset[EquationKey]:
    """Return the canonical set of distinct addition and subtraction equations for `(a, b, a + b)`."""
    whole = a + b
    return frozenset(
        {
            (a, "+", b, whole),
            (b, "+", a, whole),
            (whole, "-", a, b),
            (whole, "-", b, a),
        }
    )


def _parse_equation(raw: object) -> EquationKey | None:
    if not isinstance(raw, Mapping):
        return None
    d = cast("Mapping[str, Any]", raw)
    left = d.get("left")
    op = d.get("op")
    right = d.get("right")
    result = d.get("result")
    if not (is_strict_int(left) and is_strict_int(right) and is_strict_int(result)):
        return None
    if op not in ("+", "-"):
        return None
    return (left, str(op), right, result)


def check_fact_family(a: int, b: int, equations: object) -> Verdict:
    """Check a list of `{left, op, right, result}` dicts against the full fact family for `(a, b, a + b)`."""
    if not isinstance(equations, Sequence) or isinstance(equations, (str, bytes, bytearray)):
        return Verdict(False, 0.0, "invalid_value")
    parsed: list[EquationKey] = []
    for raw in cast("Sequence[object]", equations):
        eq = _parse_equation(raw)
        if eq is None:
            return Verdict(False, 0.0, "invalid_value")
        parsed.append(eq)

    want = expected_fact_family(a, b)
    allowed_nums = {a, b, a + b}
    seen: set[EquationKey] = set()
    for eq in parsed:
        left, op, right, result = eq
        if eq in seen:
            return Verdict(False, len(seen & want) / len(want), "duplicate_equation")
        seen.add(eq)
        if not ({left, right, result} <= allowed_nums):
            return Verdict(False, len(seen & want) / len(want), "wrong_numbers")
        actual = left + right if op == "+" else left - right
        if actual != result:
            return Verdict(False, len(seen & want) / len(want), "false_equation")

    want_set = set(want)
    if seen == want_set:
        return Verdict(True, 1.0)
    if seen > want_set:
        return Verdict(False, len(want_set) / len(seen), "extra_equation")
    return Verdict(False, len(seen & want_set) / len(want_set), "incomplete")


_PLACEHOLDERS = frozenset({"a", "b", "whole", "count"})


class FactFamilyGenerator:
    """Native generator for `strata.maths.fact_family@1`."""

    ref = "strata.maths.fact_family"
    version = 1

    @property
    def ParamsModel(self) -> type[BaseModel]:
        return FactFamilyParams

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
        p = cast("FactFamilyParams", params)
        a = rng.randint(p.min_part, p.max_part)
        b = rng.randint(p.min_part, p.max_part)
        if not p.allow_doubles:
            while b == a:
                b = rng.randint(p.min_part, p.max_part)
        whole = a + b
        want = expected_fact_family(a, b)
        values = {"a": a, "b": b, "whole": whole, "count": len(want)}
        default_prompt = "Write all {count} addition and subtraction facts for {a}, {b} and {whole}."
        prompt = format_text(wording.prompt, default_prompt, values)
        say = format_text(wording.say, prompt, values)
        return BuiltRound(
            prompt=prompt,
            say=say,
            answer=f"{min(a, b)}+{max(a, b)}={whole}",
            stimulus={
                "kind": "fact_family",
                "numbers": [a, b, whole],
                "expected_count": len(want),
            },
            key={"a": a, "b": b, "whole": whole},
        )

    def check(self, key: Mapping[str, Any], response: Mapping[str, Any]) -> Verdict:
        return check_fact_family(int(key["a"]), int(key["b"]), response.get("equations"))

    def sample_responses(self, built: BuiltRound, key: Mapping[str, Any]) -> SampleResponses:
        del built
        a = int(key["a"])
        b = int(key["b"])
        w = a + b
        eqs = [
            {"left": left, "op": op, "right": right, "result": res}
            for left, op, right, res in sorted(expected_fact_family(a, b))
        ]
        dup = [*eqs[:-1], eqs[0]]
        false_eq = [{"left": a, "op": "-", "right": w, "result": b}, *eqs[1:]]
        wrong_num = [{"left": w + 1, "op": "+", "right": b, "result": w + 1 + b}, *eqs[1:]]
        return SampleResponses(
            valid=({"equations": eqs}, {"equations": list(reversed(eqs))}),
            invalid=({"equations": "bad"},),
            traps=(
                TrapResponse(response={"equations": dup}, misconception="duplicate_equation"),
                TrapResponse(response={"equations": false_eq}, misconception="false_equation"),
                TrapResponse(response={"equations": wrong_num}, misconception="wrong_numbers"),
                TrapResponse(response={"equations": eqs[:-1]}, misconception="incomplete"),
            ),
        )

    def verify_round(self, built: BuiltRound, key: Mapping[str, Any]) -> list[str]:
        issues: list[str] = []
        a, b, w = int(key["a"]), int(key["b"]), int(key["whole"])
        if a + b != w:
            issues.append(f"Fact family numbers inconsistent: {a} + {b} != {w}.")
        if "equations" in built.stimulus:
            issues.append("Stimulus must not leak equations.")
        return issues
