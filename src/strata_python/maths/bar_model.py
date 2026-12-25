"""Reusable bar model generator and `Verdict` checker (`strata.maths.bar_model@1`).

Matches `strata-react`'s `BarModel` shape: one whole bar over proportional parts with exactly one hidden value
(`whole` or one of `parts` set to `None`) and a relational equation line."""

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

__all__ = ["BarModelGenerator", "BarModelParams", "check_bar_model"]


class BarModelParams(PooledParams):
    model_config = ConfigDict(extra="forbid", frozen=True)

    min_whole: int = Field(default=2, ge=2, le=100)
    max_whole: int = Field(default=20, ge=2, le=100)
    parts_count: int = Field(default=2, ge=2, le=3)
    hide_mode: Literal["whole", "part", "mixed"] = "part"
    allow_zero: bool = False

    @model_validator(mode="after")
    def _check_bounds(self) -> BarModelParams:
        if self.min_whole > self.max_whole:
            raise ValueError(f"min_whole ({self.min_whole}) must be <= max_whole ({self.max_whole}).")
        if not self.allow_zero and self.min_whole < self.parts_count:
            raise ValueError(
                f"min_whole ({self.min_whole}) must be >= parts_count ({self.parts_count}) unless allow_zero=True."
            )
        return self


def check_bar_model(
    whole: int | None,
    parts: Sequence[int | None],
    value: object,
) -> Verdict:
    """Judge a single missing value in a whole-over-parts bar model."""
    if not is_strict_int(value):
        return Verdict(False, 0.0, "invalid_value")
    val = value
    if val < 0:
        return Verdict(False, 0.0, "invalid_value")
    known_parts = [p for p in parts if p is not None]
    if whole is None:
        answer = sum(known_parts)
        if val == answer:
            return Verdict(True, 1.0)
        if len(known_parts) == 2 and val == abs(known_parts[0] - known_parts[1]):
            return Verdict(False, 0.0, "wrong_operation")
        if abs(val - answer) == 1:
            return Verdict(False, 0.0, "off_by_one")
        return Verdict(False, 0.0)
    answer = whole - sum(known_parts)
    if val == answer:
        return Verdict(True, 1.0)
    if val == whole + sum(known_parts):
        return Verdict(False, 0.0, "whole_as_part")
    if abs(val - answer) == 1:
        return Verdict(False, 0.0, "off_by_one")
    return Verdict(False, 0.0)


def _split_whole(whole: int, parts_count: int, *, allow_zero: bool, rng: random.Random) -> list[int]:
    if allow_zero:
        cuts = sorted(rng.randint(0, whole) for _ in range(parts_count - 1))
        edges = [0, *cuts, whole]
        return [edges[i + 1] - edges[i] for i in range(parts_count)]
    # Positive parts: sample distinct cut points from 1..whole-1.
    cuts = sorted(rng.sample(range(1, whole), parts_count - 1))
    edges = [0, *cuts, whole]
    return [edges[i + 1] - edges[i] for i in range(parts_count)]


_PLACEHOLDERS = frozenset({"whole", "parts_count"})


class BarModelGenerator:
    """Native generator for `strata.maths.bar_model@1`."""

    ref = "strata.maths.bar_model"
    version = 1

    @property
    def ParamsModel(self) -> type[BaseModel]:
        return BarModelParams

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
        p = cast("BarModelParams", params)
        whole = rng.randint(p.min_whole, p.max_whole)
        parts = _split_whole(whole, p.parts_count, allow_zero=p.allow_zero, rng=rng)
        hide = p.hide_mode if p.hide_mode != "mixed" else rng.choice(("whole", "part"))
        shown_whole: int | None
        shown_parts: list[int | None]
        if hide == "whole":
            shown_whole = None
            shown_parts = list(parts)
            answer = whole
            default_prompt = "Find the missing whole on the bar model."
        else:
            missing_idx = rng.randrange(p.parts_count)
            shown_whole = whole
            shown_parts = [None if i == missing_idx else val for i, val in enumerate(parts)]
            answer = parts[missing_idx]
            default_prompt = "Find the missing part on the bar model."
        prompt = format_text(wording.prompt, default_prompt, {"whole": whole, "parts_count": p.parts_count})
        say = format_text(wording.say, prompt, {"whole": whole, "parts_count": p.parts_count})
        return BuiltRound(
            prompt=prompt,
            say=say,
            answer=str(answer),
            stimulus={
                "kind": "bar_model",
                "whole": shown_whole,
                "parts": shown_parts,
                "equation": True,
            },
            key={
                "whole": shown_whole,
                "parts": shown_parts,
                "answer": answer,
            },
        )

    def check(self, key: Mapping[str, Any], response: Mapping[str, Any]) -> Verdict:
        return check_bar_model(
            cast("int | None", key["whole"]),
            cast("Sequence[int | None]", key["parts"]),
            response.get("value"),
        )

    def sample_responses(self, built: BuiltRound, key: Mapping[str, Any]) -> SampleResponses:
        del built
        whole = cast("int | None", key["whole"])
        parts = cast("Sequence[int | None]", key["parts"])
        answer = int(key["answer"])
        known = [p for p in parts if p is not None]
        traps: list[TrapResponse] = [
            TrapResponse(response={"value": answer + 1}, misconception="off_by_one"),
        ]
        if whole is not None and sum(known) > 0:
            traps.append(TrapResponse(response={"value": whole + sum(known)}, misconception="whole_as_part"))
        elif whole is None and len(known) == 2 and abs(known[0] - known[1]) != answer:
            traps.append(TrapResponse(response={"value": abs(known[0] - known[1])}, misconception="wrong_operation"))
        return SampleResponses(
            valid=({"value": answer},),
            invalid=({"value": -1}, {"value": "x"}),
            traps=tuple(traps),
        )

    def verify_round(self, built: BuiltRound, key: Mapping[str, Any]) -> list[str]:
        issues: list[str] = []
        whole = cast("int | None", key["whole"])
        parts = cast("Sequence[int | None]", key["parts"])
        hidden_count = (1 if whole is None else 0) + sum(1 for p in parts if p is None)
        if hidden_count != 1:
            issues.append(f"Bar model must hide exactly 1 value, got {hidden_count}.")
        if "answer" in built.stimulus:
            issues.append("Stimulus must not leak answer.")
        return issues
