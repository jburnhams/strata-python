"""Reusable arithmetic sequence generator and `Verdict` checker (`strata.maths.number_sequence@1`).

Matches the `number-sequence` exercise family: signed constant step in whole numbers or exact integer-scaled tenths,
entering hidden terms left-to-right."""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, model_validator

from strata_python.exercises import Verdict
from strata_python.maths._common import format_tenths, format_text, parse_int_list, parse_tenths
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

__all__ = ["NumberSequenceGenerator", "NumberSequenceParams", "check_number_sequence"]


class NumberSequenceParams(PooledParams):
    model_config = ConfigDict(extra="forbid", frozen=True)

    length: int = Field(default=5, ge=4, le=8)
    min_start: int = Field(default=0, ge=-100, le=500)
    max_start: int = Field(default=20, ge=-100, le=500)
    steps: tuple[int, ...] = (1, 2, 5)
    hidden_count: int = Field(default=1, ge=1, le=3)
    hidden_mode: Literal["end", "middle", "mixed"] = "end"
    use_tenths: bool = False

    @model_validator(mode="after")
    def _check_bounds(self) -> NumberSequenceParams:
        if self.min_start > self.max_start:
            raise ValueError(f"min_start ({self.min_start}) must be <= max_start ({self.max_start}).")
        if not self.steps or any(s == 0 for s in self.steps):
            raise ValueError("steps must be non-empty and exclude 0.")
        if self.hidden_count >= self.length - 1:
            raise ValueError("Leave at least two visible terms so the step is uniquely determined.")
        return self


def _parse_values(raw: object, *, use_tenths: bool) -> list[int] | None:
    if not use_tenths:
        return parse_int_list(raw)
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes, bytearray)):
        return None
    out: list[int] = []
    for item in cast("Sequence[object]", raw):
        parsed = parse_tenths(item)
        if parsed is None:
            return None
        out.append(parsed)
    return out


def check_number_sequence(
    expected: Sequence[int],
    step: int,
    values: object,
    *,
    use_tenths: bool = False,
) -> Verdict:
    """Compare hidden terms left-to-right; integer tenths when `use_tenths=True`."""
    parsed = _parse_values(values, use_tenths=use_tenths)
    if parsed is None:
        return Verdict(False, 0.0, "invalid_value")
    if len(parsed) != len(expected):
        return Verdict(False, 0.0, "wrong_length")
    good = sum(1 for got, exp in zip(parsed, expected, strict=True) if got == exp)
    if good == len(expected):
        return Verdict(True, 1.0)
    score = good / len(expected)
    for got, exp in zip(parsed, expected, strict=True):
        if got == exp:
            continue
        diff = got - exp
        if diff == -2 * step:
            return Verdict(False, score, "wrong_direction")
        if abs(diff) == abs(step):
            return Verdict(False, score, "off_by_step")
        if not use_tenths and abs(diff) == 1:
            return Verdict(False, score, "off_by_one")
    return Verdict(False, score)


def _pick_hidden_indices(length: int, count: int, mode: str, rng: random.Random) -> list[int]:
    if mode == "end":
        return list(range(length - count, length))
    if mode == "middle":
        pool = list(range(1, length - 1))
        return sorted(rng.sample(pool, min(count, len(pool))))
    return sorted(rng.sample(range(length), count))


_PLACEHOLDERS = frozenset({"step_text", "hidden_count"})


class NumberSequenceGenerator:
    """Native generator for `strata.maths.number_sequence@1`."""

    ref = "strata.maths.number_sequence"
    version = 1

    @property
    def ParamsModel(self) -> type[BaseModel]:
        return NumberSequenceParams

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
        p = cast("NumberSequenceParams", params)
        start = rng.randint(p.min_start, p.max_start)
        delta = rng.choice(p.steps)
        full = [start + i * delta for i in range(p.length)]
        hidden_idx = _pick_hidden_indices(p.length, p.hidden_count, p.hidden_mode, rng)
        hidden_set = set(hidden_idx)
        expected = [full[i] for i in hidden_idx]
        fmt = format_tenths if p.use_tenths else str
        shown: list[str | int | None] = [
            None if i in hidden_set else (format_tenths(v) if p.use_tenths else v) for i, v in enumerate(full)
        ]
        step_text = fmt(delta)
        values = {"step_text": step_text, "hidden_count": len(hidden_idx)}
        default_prompt = (
            "Fill in the missing number in the sequence."
            if len(hidden_idx) == 1
            else ("Fill in the missing numbers in the sequence.")
        )
        prompt = format_text(wording.prompt, default_prompt, values)
        say = format_text(wording.say, prompt, values)
        return BuiltRound(
            prompt=prompt,
            say=say,
            answer=",".join(fmt(v) for v in expected),
            stimulus={
                "kind": "number_sequence",
                "terms": shown,
                "hidden_indices": hidden_idx,
                "use_tenths": p.use_tenths,
            },
            key={
                "expected": expected,
                "step": delta,
                "hidden_indices": hidden_idx,
                "use_tenths": p.use_tenths,
            },
        )

    def check(self, key: Mapping[str, Any], response: Mapping[str, Any]) -> Verdict:
        return check_number_sequence(
            cast("Sequence[int]", key["expected"]),
            int(key["step"]),
            response.get("values"),
            use_tenths=bool(key.get("use_tenths", False)),
        )

    def sample_responses(self, built: BuiltRound, key: Mapping[str, Any]) -> SampleResponses:
        del built
        expected = list(cast("Sequence[int]", key["expected"]))
        delta = int(key["step"])
        use_tenths = bool(key.get("use_tenths", False))
        fmt: Any = format_tenths if use_tenths else int
        valid_vals = [fmt(v) for v in expected]
        wrong_dir = [fmt(expected[0] - 2 * delta), *[fmt(v) for v in expected[1:]]]
        off_step = [fmt(expected[0] + delta), *[fmt(v) for v in expected[1:]]]
        return SampleResponses(
            valid=({"values": valid_vals},),
            invalid=({"values": valid_vals[:-1]}, {"values": "bad"}),
            traps=(
                TrapResponse(response={"values": wrong_dir}, misconception="wrong_direction"),
                TrapResponse(response={"values": off_step}, misconception="off_by_step"),
            ),
        )

    def verify_round(self, built: BuiltRound, key: Mapping[str, Any]) -> list[str]:
        issues: list[str] = []
        terms = cast("list[object]", built.stimulus.get("terms", []))
        visible = sum(1 for t in terms if t is not None)
        if visible < 2:
            issues.append("Sequence needs at least 2 visible terms to determine the step.")
        if "expected" in built.stimulus:
            issues.append("Stimulus must not leak expected values.")
        return issues
