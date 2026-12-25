"""Reusable prime number interval generator and `Verdict` checker (`strata.maths.prime_list@1`).

Matches the `prime-list` exercise family: list every prime in an inclusive interval in strictly increasing order,
excluding 1."""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence
from typing import Any, cast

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
    "PrimeListGenerator",
    "PrimeListParams",
    "check_prime_list",
    "is_prime",
    "primes_in_range",
]


def is_prime(n: int) -> bool:
    """Return True iff integer `n` has exactly two positive factors."""
    return n >= 2 and all(n % d != 0 for d in range(2, math.isqrt(n) + 1))


def primes_in_range(first: int, last: int) -> list[int]:
    """Return all prime numbers in the closed interval `[first, last]` in increasing order."""
    if first > last:
        raise ValueError(f"first ({first}) must be <= last ({last}).")
    return [n for n in range(max(first, 2), last + 1) if is_prime(n)]


class PrimeListParams(PooledParams):
    model_config = ConfigDict(extra="forbid", frozen=True)

    min_first: int = Field(default=1, ge=1, le=200)
    max_first: int = Field(default=20, ge=1, le=200)
    min_width: int = Field(default=10, ge=5, le=100)
    max_width: int = Field(default=30, ge=5, le=100)
    include_one: bool = False

    @model_validator(mode="after")
    def _check_bounds(self) -> PrimeListParams:
        if self.min_first > self.max_first:
            raise ValueError(f"min_first ({self.min_first}) must be <= max_first ({self.max_first}).")
        if self.min_width > self.max_width:
            raise ValueError(f"min_width ({self.min_width}) must be <= max_width ({self.max_width}).")
        if self.include_one and (self.min_first != 1 or self.max_first != 1):
            raise ValueError("include_one=True requires min_first=1 and max_first=1.")
        return self


def check_prime_list(first: int, last: int, values: object) -> Verdict:
    """Check all primes in `[first, last]` in strictly increasing order (excluding 1)."""
    parsed = parse_int_list(values)
    if parsed is None:
        return Verdict(False, 0.0, "invalid_value")
    expected = primes_in_range(first, last)
    if parsed == expected:
        return Verdict(True, 1.0)
    exp_set = set(expected)
    got_set = set(parsed)
    score = len(got_set & exp_set) / max(len(exp_set), len(got_set)) if (exp_set or got_set) else 0.0
    if 1 in parsed:
        return Verdict(False, score, "included_one")
    if len(parsed) != len(got_set):
        return Verdict(False, score, "duplicate_prime")
    if any(v < first or v > last for v in parsed):
        return Verdict(False, score, "out_of_range")
    if any(not is_prime(v) for v in parsed):
        return Verdict(False, score, "included_composite")
    if got_set == exp_set:
        return Verdict(False, score, "not_increasing")
    return Verdict(False, score, "missing_prime")


_PLACEHOLDERS = frozenset({"first", "last"})


def _pick_prime_interval(p: PrimeListParams, rng: random.Random) -> tuple[int, int, list[int]]:
    for _ in range(100):
        cand_first = 1 if p.include_one else rng.randint(p.min_first, p.max_first)
        cand_last = cand_first + rng.randint(p.min_width, p.max_width)
        cand_primes = primes_in_range(cand_first, cand_last)
        if len(cand_primes) >= 2:
            return cand_first, cand_last, cand_primes
    raise ValueError("Unable to find an interval containing at least two primes.")


class PrimeListGenerator:
    """Native generator for `strata.maths.prime_list@1`."""

    ref = "strata.maths.prime_list"
    version = 1

    @property
    def ParamsModel(self) -> type[BaseModel]:
        return PrimeListParams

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
        p = cast("PrimeListParams", params)
        first, last, primes = _pick_prime_interval(p, rng)
        fmt = {"first": first, "last": last}
        prompt = format_text(wording.prompt, "List all prime numbers from {first} to {last} in increasing order.", fmt)
        say = format_text(wording.say, prompt, fmt)
        return BuiltRound(
            prompt=prompt,
            say=say,
            answer=",".join(str(n) for n in primes),
            stimulus={
                "kind": "prime_list",
                "first": first,
                "last": last,
            },
            key={
                "first": first,
                "last": last,
                "primes": primes,
            },
        )

    def check(self, key: Mapping[str, Any], response: Mapping[str, Any]) -> Verdict:
        return check_prime_list(int(key["first"]), int(key["last"]), response.get("values"))

    def sample_responses(self, built: BuiltRound, key: Mapping[str, Any]) -> SampleResponses:
        del built
        first = int(key["first"])
        last = int(key["last"])
        primes = list(cast("Sequence[int]", key["primes"]))
        traps: list[TrapResponse] = [
            TrapResponse(response={"values": list(reversed(primes))}, misconception="not_increasing"),
            TrapResponse(response={"values": primes[:-1]}, misconception="missing_prime"),
        ]
        if first == 1:
            traps.append(TrapResponse(response={"values": [1, *primes]}, misconception="included_one"))
        comp = next((n for n in range(max(first, 4), last + 1) if not is_prime(n)), None)
        if comp is not None:
            traps.append(TrapResponse(response={"values": sorted([*primes, comp])}, misconception="included_composite"))
        return SampleResponses(
            valid=({"values": primes},),
            invalid=({"values": "bad"}, {"values": [True]}),
            traps=tuple(traps),
        )

    def verify_round(self, built: BuiltRound, key: Mapping[str, Any]) -> list[str]:
        issues: list[str] = []
        first = int(key["first"])
        last = int(key["last"])
        primes = list(cast("Sequence[int]", key["primes"]))
        if primes != primes_in_range(first, last):
            issues.append(f"Stored primes {primes} do not match primes in [{first}, {last}].")
        if "primes" in built.stimulus:
            issues.append("Stimulus must not leak primes.")
        return issues
