"""Reusable number ordering generator and `Verdict` checker (`strata.maths.number_order@1`).

Matches the `number-order` exercise family: present a shuffled collection of integers (including optional ties and
negative numbers) and check the complete ordered sequence preserving multiplicities."""

from __future__ import annotations

import random
from collections import Counter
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

__all__ = ["NumberOrderGenerator", "NumberOrderParams", "check_number_order"]


class NumberOrderParams(PooledParams):
    model_config = ConfigDict(extra="forbid", frozen=True)

    count: int = Field(default=5, ge=2, le=10)
    min_value: int = Field(default=0, ge=-1000, le=1000)
    max_value: int = Field(default=100, ge=-1000, le=1000)
    direction: Literal["ascending", "descending", "mixed"] = "ascending"
    allow_ties: bool = True
    allow_negative: bool = False

    @model_validator(mode="after")
    def _check_bounds(self) -> NumberOrderParams:
        if self.min_value > self.max_value:
            raise ValueError(f"min_value ({self.min_value}) must be <= max_value ({self.max_value}).")
        if not self.allow_negative and self.min_value < 0:
            raise ValueError("min_value must be >= 0 unless allow_negative=True.")
        if not self.allow_ties and (self.max_value - self.min_value + 1) < self.count:
            raise ValueError("Not enough distinct integers in range when allow_ties=False.")
        return self


def check_number_order(source_values: Sequence[int], descending: bool, values: object) -> Verdict:
    """Check that `values` is `source_values` sorted in the requested direction, preserving duplicates."""
    parsed = parse_int_list(values)
    if parsed is None:
        return Verdict(False, 0.0, "invalid_value")
    if len(parsed) != len(source_values):
        if len(parsed) < len(source_values) and set(parsed) == set(source_values):
            return Verdict(False, 0.0, "lost_duplicate")
        return Verdict(False, 0.0, "wrong_length")
    if Counter(parsed) != Counter(source_values):
        return Verdict(False, 0.0, "wrong_values")
    expected = sorted(source_values, reverse=descending)
    if parsed == expected:
        return Verdict(True, 1.0)
    good = sum(1 for got, want in zip(parsed, expected, strict=True) if got == want)
    score = good / len(expected)
    if parsed == list(reversed(expected)):
        return Verdict(False, score, "reversed_order")
    if any(v < 0 for v in source_values) and parsed == sorted(source_values, key=abs, reverse=descending):
        return Verdict(False, score, "magnitude_ignores_sign")
    return Verdict(False, score, "out_of_order")


_PLACEHOLDERS = frozenset({"count", "direction"})


class NumberOrderGenerator:
    """Native generator for `strata.maths.number_order@1`."""

    ref = "strata.maths.number_order"
    version = 1

    @property
    def ParamsModel(self) -> type[BaseModel]:
        return NumberOrderParams

    @property
    def DataModel(self) -> type[BaseModel]:
        return EmptyModel

    @property
    def ExtensionsModel(self) -> type[BaseModel]:
        return EmptyModel

    @property
    def allowed_mechanics(self) -> frozenset[str]:
        return frozenset({"place_sequence", "encode_compose"})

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
        p = cast("NumberOrderParams", params)
        descending = p.direction == "descending" or (p.direction == "mixed" and rng.randrange(2) == 1)
        if p.allow_ties:
            values = [rng.randint(p.min_value, p.max_value) for _ in range(p.count)]
            if p.count >= 3 and len(set(values)) == len(values) and rng.random() < 0.25:
                values[-1] = values[0]
        else:
            values = rng.sample(range(p.min_value, p.max_value + 1), p.count)
        expected = sorted(values, reverse=descending)
        shuffled = list(values)
        if len(set(values)) > 1:
            for _ in range(20):
                rng.shuffle(shuffled)
                if shuffled != expected:
                    break
            else:
                shuffled = list(reversed(expected))
        dir_word = "greatest to least" if descending else "least to greatest"
        fmt = {"count": p.count, "direction": dir_word}
        default_prompt = (
            "Put the numbers in order from greatest to least."
            if descending
            else "Put the numbers in order from least to greatest."
        )
        prompt = format_text(wording.prompt, default_prompt, fmt)
        say = format_text(wording.say, prompt, fmt)
        return BuiltRound(
            prompt=prompt,
            say=say,
            answer=",".join(str(v) for v in expected),
            stimulus={
                "kind": "number_order",
                "values": shuffled,
                "descending": descending,
            },
            key={
                "values": shuffled,
                "descending": descending,
                "expected": expected,
            },
        )

    def check(self, key: Mapping[str, Any], response: Mapping[str, Any]) -> Verdict:
        return check_number_order(
            cast("Sequence[int]", key["values"]),
            bool(key["descending"]),
            response.get("values"),
        )

    def sample_responses(self, built: BuiltRound, key: Mapping[str, Any]) -> SampleResponses:
        del built
        values = list(cast("Sequence[int]", key["values"]))
        descending = bool(key["descending"])
        expected = list(cast("Sequence[int]", key["expected"]))
        traps: list[TrapResponse] = []
        if expected != list(reversed(expected)):
            traps.append(TrapResponse(response={"values": list(reversed(expected))}, misconception="reversed_order"))
        if any(v < 0 for v in values):
            by_abs = sorted(values, key=abs, reverse=descending)
            if by_abs != expected and by_abs != list(reversed(expected)):
                traps.append(TrapResponse(response={"values": by_abs}, misconception="magnitude_ignores_sign"))
        deduped = list(dict.fromkeys(expected))
        if len(deduped) < len(expected):
            traps.append(TrapResponse(response={"values": deduped}, misconception="lost_duplicate"))
        return SampleResponses(
            valid=({"values": expected},),
            invalid=(
                {"values": expected[:-1]} if len(deduped) == len(expected) else {"values": [99999]},
                {"values": "bad"},
            ),
            traps=tuple(traps),
        )

    def verify_round(self, built: BuiltRound, key: Mapping[str, Any]) -> list[str]:
        issues: list[str] = []
        values = list(cast("Sequence[int]", key["values"]))
        descending = bool(key["descending"])
        expected = list(cast("Sequence[int]", key["expected"]))
        if expected != sorted(values, reverse=descending):
            issues.append("Expected sequence is not correctly sorted.")
        if "expected" in built.stimulus:
            issues.append("Stimulus must not leak expected order.")
        return issues
