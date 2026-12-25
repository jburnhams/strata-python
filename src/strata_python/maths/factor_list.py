"""Reusable positive factor list generator and `Verdict` checker (`strata.maths.factor_list@1`).

Matches the `factor-list` exercise family: list every positive factor of a given integer once, in any order (including
1 and the number itself)."""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, model_validator

from strata_python.exercises import Verdict
from strata_python.maths._common import format_text, parse_int_list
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
    "FactorListGenerator",
    "FactorListParams",
    "check_factor_list",
    "positive_factors",
]


def positive_factors(number: int) -> list[int]:
    """Return all positive divisors of `number` in ascending order."""
    if number < 1:
        raise ValueError(f"Expected positive integer, got {number}.")
    small: list[int] = []
    large: list[int] = []
    for d in range(1, math.isqrt(number) + 1):
        if number % d == 0:
            small.append(d)
            other = number // d
            if other != d:
                large.append(other)
    return small + list(reversed(large))


def _is_prime(n: int) -> bool:
    return n >= 2 and all(n % d != 0 for d in range(2, math.isqrt(n) + 1))


def _candidates(min_value: int, max_value: int, kind: str) -> list[int]:
    out: list[int] = []
    for n in range(min_value, max_value + 1):
        if (
            kind == "any"
            or (kind == "prime" and _is_prime(n))
            or (kind == "composite" and n >= 4 and not _is_prime(n))
            or (kind == "square" and math.isqrt(n) ** 2 == n)
        ):
            out.append(n)
    return out


class FactorListParams(PooledParams):
    model_config = ConfigDict(extra="forbid", frozen=True)

    min_value: int = Field(default=2, ge=1, le=500)
    max_value: int = Field(default=60, ge=2, le=500)
    kind: Literal["any", "composite", "prime", "square"] = "any"

    @model_validator(mode="after")
    def _check_bounds(self) -> FactorListParams:
        if self.min_value > self.max_value:
            raise ValueError(f"min_value ({self.min_value}) must be <= max_value ({self.max_value}).")
        if not _candidates(self.min_value, self.max_value, self.kind):
            raise ValueError(f"No {self.kind!r} integers exist in [{self.min_value}, {self.max_value}].")
        return self


def check_factor_list(number: int, values: object) -> Verdict:
    """Check a complete duplicate-free list of positive factors of `number` in any order."""
    parsed = parse_int_list(values)
    if parsed is None:
        return Verdict(False, 0.0, "invalid_value")
    if any(v <= 0 for v in parsed):
        return Verdict(False, 0.0, "non_positive_factor")
    if len(set(parsed)) != len(parsed):
        return Verdict(False, 0.0, "duplicate_factor")
    expected = set(positive_factors(number))
    got = set(parsed)
    if got == expected:
        return Verdict(True, 1.0)
    score = len(got & expected) / max(len(expected), len(got)) if expected else 0.0
    if any(number % v != 0 for v in got):
        return Verdict(False, score, "non_factor")
    if 1 not in got or number not in got:
        return Verdict(False, score, "missing_endpoint")
    return Verdict(False, score, "missing_factor")


_PLACEHOLDERS = frozenset({"number"})


class FactorListGenerator:
    """Native generator for `strata.maths.factor_list@1`."""

    ref = "strata.maths.factor_list"
    version = 1

    @property
    def ParamsModel(self) -> type[BaseModel]:
        return FactorListParams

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
        p = cast("FactorListParams", params)
        number = rng.choice(_candidates(p.min_value, p.max_value, p.kind))
        factors = positive_factors(number)
        prompt = format_text(wording.prompt, "List all positive factors of {number}.", {"number": number})
        say = format_text(wording.say, prompt, {"number": number})
        return BuiltRound(
            prompt=prompt,
            say=say,
            answer=",".join(str(f) for f in factors),
            stimulus={
                "kind": "factor_list",
                "number": number,
            },
            key={
                "number": number,
                "factors": factors,
            },
        )

    def check(self, key: Mapping[str, Any], response: Mapping[str, Any]) -> Verdict:
        return check_factor_list(int(key["number"]), response.get("values"))

    def sample_responses(self, built: BuiltRound, key: Mapping[str, Any]) -> SampleResponses:
        del built
        number = int(key["number"])
        factors = list(cast("Sequence[int]", key["factors"]))
        valid: list[dict[str, Any]] = [{"values": factors}]
        if len(factors) >= 2:
            valid.append({"values": list(reversed(factors))})
        traps: list[TrapResponse] = [
            TrapResponse(response={"values": [*factors, factors[0]]}, misconception="duplicate_factor"),
        ]
        if len(factors) >= 2:
            traps.append(TrapResponse(response={"values": factors[:-1]}, misconception="missing_endpoint"))
        if len(factors) >= 3:
            traps.append(TrapResponse(response={"values": [factors[0], *factors[2:]]}, misconception="missing_factor"))
        non_factor = next(k for k in range(2, number + 2) if number % k != 0)
        traps.append(TrapResponse(response={"values": [*factors, non_factor]}, misconception="non_factor"))
        return SampleResponses(
            valid=tuple(valid),
            invalid=({"values": [0, *factors]}, {"values": "bad"}),
            traps=tuple(traps),
        )

    def verify_round(self, built: BuiltRound, key: Mapping[str, Any]) -> list[str]:
        issues: list[str] = []
        number = int(key["number"])
        factors = list(cast("Sequence[int]", key["factors"]))
        if factors != positive_factors(number):
            issues.append(f"Stored factors {factors} do not match divisors of {number}.")
        if "factors" in built.stimulus:
            issues.append("Stimulus must not leak factors.")
        return issues
