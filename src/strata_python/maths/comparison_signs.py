"""Reusable adjacent-number comparison generator and `Verdict` checker (`strata.maths.comparison_signs@1`).

Matches the `comparison-signs` exercise family: enter `<`, `>` or `=` in each gap between adjacent numbers."""

from __future__ import annotations

import itertools
import random
from collections.abc import Mapping, Sequence
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, model_validator

from strata_python.exercises import Verdict
from strata_python.maths._common import format_text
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

__all__ = ["ComparisonSignsGenerator", "ComparisonSignsParams", "check_comparison_signs", "expected_signs"]

Sign = Literal["<", ">", "="]
_OPPOSITE: dict[str, str] = {"<": ">", ">": "<", "=": "<"}


class ComparisonSignsParams(PooledParams):
    model_config = ConfigDict(extra="forbid", frozen=True)

    count: int = Field(default=2, ge=2, le=5)
    min_value: int = Field(default=0, ge=-1000, le=1000)
    max_value: int = Field(default=20, ge=-1000, le=1000)
    allow_equal: bool = True
    allow_negative: bool = False

    @model_validator(mode="after")
    def _check_bounds(self) -> ComparisonSignsParams:
        if self.min_value > self.max_value:
            raise ValueError(f"min_value ({self.min_value}) must be <= max_value ({self.max_value}).")
        if not self.allow_negative and self.min_value < 0:
            raise ValueError("min_value must be >= 0 unless allow_negative=True.")
        if not self.allow_equal and self.min_value == self.max_value:
            raise ValueError("allow_equal=False requires min_value < max_value.")
        return self


def expected_signs(values: Sequence[int]) -> list[Sign]:
    """Return `<`, `>` or `=` for every neighbouring pair in `values`."""
    out: list[Sign] = []
    for a, b in itertools.pairwise(values):
        out.append("<" if a < b else ">" if a > b else "=")
    return out


def check_comparison_signs(values: Sequence[int], signs: object) -> Verdict:
    """Check each adjacent `<`, `>` or `=` sign from left to right."""
    if not isinstance(signs, Sequence) or isinstance(signs, (str, bytes, bytearray)):
        return Verdict(False, 0.0, "invalid_value")
    seq = cast("Sequence[object]", signs)
    want = expected_signs(values)
    if len(seq) != len(want):
        return Verdict(False, 0.0, "wrong_length")
    parsed: list[str] = []
    for item in seq:
        if item not in ("<", ">", "="):
            return Verdict(False, 0.0, "invalid_value")
        parsed.append(str(item))
    good = sum(1 for got, exp in zip(parsed, want, strict=True) if got == exp)
    if good == len(want):
        return Verdict(True, 1.0)
    score = good / len(want)
    for got, exp in zip(parsed, want, strict=True):
        if got != exp and exp == "=":
            return Verdict(False, score, "missed_equality")
        if got != exp and _OPPOSITE[exp] == got:
            return Verdict(False, score, "reversed_sign")
    return Verdict(False, score)


_PLACEHOLDERS = frozenset({"gap_count"})


class ComparisonSignsGenerator:
    """Native generator for `strata.maths.comparison_signs@1`."""

    ref = "strata.maths.comparison_signs"
    version = 1

    @property
    def ParamsModel(self) -> type[BaseModel]:
        return ComparisonSignsParams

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

    def expected_cardinality(self, params: BaseModel, data: BaseModel, step: Step) -> int | None:
        del data, step
        p = cast("ComparisonSignsParams", params)
        if p.count == 2:
            return 3 if p.allow_equal else 2
        return None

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
        p = cast("ComparisonSignsParams", params)
        values: list[int] = []
        # Inject ties deliberately ~20% of the time when allowed so equality practice fires reliably across sweeps.
        for i in range(p.count):
            if p.allow_equal and i > 0 and rng.random() < 0.2:
                values.append(values[-1])
            else:
                v = rng.randint(p.min_value, p.max_value)
                if not p.allow_equal and i > 0:
                    while v == values[-1]:
                        v = rng.randint(p.min_value, p.max_value)
                values.append(v)
        signs = expected_signs(values)
        default_prompt = (
            "Put <, > or = between the two numbers."
            if p.count == 2
            else "Put <, > or = in each gap from left to right."
        )
        prompt = format_text(wording.prompt, default_prompt, {"gap_count": p.count - 1})
        say = format_text(wording.say, prompt, {"gap_count": p.count - 1})
        return BuiltRound(
            prompt=prompt,
            say=say,
            answer="".join(signs),
            stimulus={
                "kind": "comparison_signs",
                "values": values,
            },
            key={"values": values, "signs": signs},
        )

    def check(self, key: Mapping[str, Any], response: Mapping[str, Any]) -> Verdict:
        return check_comparison_signs(cast("Sequence[int]", key["values"]), response.get("signs"))

    def sample_responses(self, built: BuiltRound, key: Mapping[str, Any]) -> SampleResponses:
        del built
        signs = list(cast("Sequence[str]", key["signs"]))
        flipped = [_OPPOSITE[signs[0]], *signs[1:]]
        reason = "missed_equality" if signs[0] == "=" else "reversed_sign"
        return SampleResponses(
            valid=({"signs": signs},),
            invalid=({"signs": signs[:-1]}, {"signs": ["?"] * len(signs)}),
            traps=(TrapResponse(response={"signs": flipped}, misconception=reason),),
        )

    def verify_round(self, built: BuiltRound, key: Mapping[str, Any]) -> list[str]:
        issues: list[str] = []
        values = cast("Sequence[int]", key["values"])
        signs = cast("Sequence[str]", key["signs"])
        if len(signs) != len(values) - 1:
            issues.append("Expected exactly len(values) - 1 comparison signs.")
        if "signs" in built.stimulus:
            issues.append("Stimulus must not leak signs.")
        return issues
