"""Reusable column addition generator and `Verdict` checker (`strata.maths.column_addition@1`).

Matches the `column-addition` exercise family and `strata-react`'s `ColumnSum` layout: digits and carries ordered
largest place first, checking exact column carries and the total digits."""

from __future__ import annotations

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
    "ColumnAdditionGenerator",
    "ColumnAdditionParams",
    "check_column_addition",
    "compute_carries",
    "sum_without_carries",
]


class ColumnAdditionParams(PooledParams):
    model_config = ConfigDict(extra="forbid", frozen=True)

    min_term: int = Field(default=10, ge=0, le=9999)
    max_term: int = Field(default=99, ge=0, le=9999)
    num_terms: int = Field(default=2, ge=2, le=4)
    require_carry: Literal["any", "always", "never"] = "any"
    check_carries: bool = True

    @model_validator(mode="after")
    def _check_bounds(self) -> ColumnAdditionParams:
        if self.min_term > self.max_term:
            raise ValueError(f"min_term ({self.min_term}) must be <= max_term ({self.max_term}).")
        if self.require_carry == "always" and self.max_term * self.num_terms < 10:
            raise ValueError("require_carry='always' needs max_term * num_terms >= 10.")
        return self


def compute_carries(terms: Sequence[int], width: int) -> list[int]:
    """Return the carry entering each column (largest place first; rightmost column is always 0)."""
    carries = [0] * width
    carry = 0
    for pos in range(width - 1, -1, -1):
        carries[pos] = carry
        place = 10 ** (width - 1 - pos)
        col_sum = carry + sum((t // place) % 10 for t in terms)
        carry = col_sum // 10
    return carries


def sum_without_carries(terms: Sequence[int], width: int) -> list[int]:
    """Compute each column sum mod 10 (the classic `missed_carry` error)."""
    digits: list[int] = []
    for pos in range(width):
        place = 10 ** (width - 1 - pos)
        digits.append(sum((t // place) % 10 for t in terms) % 10)
    return digits


def _digits_of(value: int, width: int) -> list[int]:
    return [int(ch) for ch in str(value).zfill(width)]


def check_column_addition(
    terms: Sequence[int],
    digits: object,
    *,
    carries: object = None,
    check_carries: bool = True,
) -> Verdict:
    """Check submitted total digits (and optional carries) largest place first."""
    total = sum(terms)
    width = max(len(str(total)), max(len(str(t)) for t in terms))
    expected_digits = _digits_of(total, width)
    expected_carries = compute_carries(terms, width)

    parsed_digits = parse_int_list(digits)
    if parsed_digits is None:
        return Verdict(False, 0.0, "invalid_value")
    if len(parsed_digits) != width:
        return Verdict(False, 0.0, "wrong_length")
    if any(not (0 <= d <= 9) for d in parsed_digits):
        return Verdict(False, 0.0, "invalid_value")

    digits_ok = parsed_digits == expected_digits
    carries_ok = True
    if check_carries and carries is not None:
        parsed_carries = parse_int_list(carries)
        if parsed_carries is None:
            return Verdict(False, 0.0, "invalid_value")
        if len(parsed_carries) != width:
            return Verdict(False, 0.0, "wrong_length")
        if any(c < 0 for c in parsed_carries):
            return Verdict(False, 0.0, "invalid_value")
        carries_ok = parsed_carries == expected_carries
    elif check_carries:
        return Verdict(False, 0.0, "invalid_value")

    if digits_ok and carries_ok:
        return Verdict(True, 1.0)

    good = sum(1 for got, exp in zip(parsed_digits, expected_digits, strict=True) if got == exp)
    score = good / width
    if any(c > 0 for c in expected_carries) and parsed_digits == sum_without_carries(terms, width):
        return Verdict(False, score, "missed_carry")
    submitted_val = int("".join(str(d) for d in parsed_digits))
    if abs(submitted_val - total) == 1:
        return Verdict(False, score, "off_by_one")
    if digits_ok and not carries_ok:
        return Verdict(False, 0.5, "wrong_carry")
    return Verdict(False, score)


def _sample_terms(p: ColumnAdditionParams, rng: random.Random) -> list[int]:
    for _ in range(200):
        terms = [rng.randint(p.min_term, p.max_term) for _ in range(p.num_terms)]
        total = sum(terms)
        width = max(len(str(total)), max(len(str(t)) for t in terms))
        has_carry = any(c > 0 for c in compute_carries(terms, width))
        if (
            p.require_carry == "any"
            or (p.require_carry == "always" and has_carry)
            or (p.require_carry == "never" and not has_carry)
        ):
            return terms
    raise ValueError(f"Could not sample column addition terms matching require_carry={p.require_carry!r}.")


_PLACEHOLDERS = frozenset({"terms_text", "num_terms"})


class ColumnAdditionGenerator:
    """Native generator for `strata.maths.column_addition@1`."""

    ref = "strata.maths.column_addition"
    version = 1

    @property
    def ParamsModel(self) -> type[BaseModel]:
        return ColumnAdditionParams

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
        p = cast("ColumnAdditionParams", params)
        terms = _sample_terms(p, rng)
        total = sum(terms)
        width = max(len(str(total)), max(len(str(t)) for t in terms))
        carries = compute_carries(terms, width)
        terms_text = " + ".join(str(t) for t in terms)
        default_prompt = (
            "Add the numbers in columns and enter the carries and total digits."
            if p.check_carries
            else "Add the numbers in columns and enter the total digits."
        )
        values = {"terms_text": terms_text, "num_terms": len(terms)}
        prompt = format_text(wording.prompt, default_prompt, values)
        say = format_text(wording.say, f"Add {terms_text}.", values)
        return BuiltRound(
            prompt=prompt,
            say=say,
            answer=str(total),
            stimulus={
                "kind": "column_addition",
                "terms": terms,
                "width": width,
                "check_carries": p.check_carries,
            },
            key={
                "terms": terms,
                "width": width,
                "digits": _digits_of(total, width),
                "carries": carries,
                "check_carries": p.check_carries,
            },
        )

    def check(self, key: Mapping[str, Any], response: Mapping[str, Any]) -> Verdict:
        return check_column_addition(
            cast("Sequence[int]", key["terms"]),
            response.get("digits"),
            carries=response.get("carries"),
            check_carries=bool(key.get("check_carries", True)),
        )

    def sample_responses(self, built: BuiltRound, key: Mapping[str, Any]) -> SampleResponses:
        del built
        terms = cast("Sequence[int]", key["terms"])
        width = int(key["width"])
        digits = list(cast("Sequence[int]", key["digits"]))
        carries = list(cast("Sequence[int]", key["carries"]))
        need_carries = bool(key.get("check_carries", True))
        total = sum(terms)
        valid_resp: dict[str, Any] = {"digits": digits}
        if need_carries:
            valid_resp["carries"] = carries
        off_by_one_total = total + 1 if len(str(total + 1)) == width else total - 1
        off_resp: dict[str, Any] = {"digits": _digits_of(off_by_one_total, width)}
        if need_carries:
            off_resp["carries"] = carries
        traps: list[TrapResponse] = [TrapResponse(response=off_resp, misconception="off_by_one")]
        if any(c > 0 for c in carries):
            no_carry_resp: dict[str, Any] = {"digits": sum_without_carries(terms, width)}
            if need_carries:
                no_carry_resp["carries"] = [0] * width
            traps.append(TrapResponse(response=no_carry_resp, misconception="missed_carry"))
            if need_carries:
                bad_carries = [0] * width
                traps.append(
                    TrapResponse(response={"digits": digits, "carries": bad_carries}, misconception="wrong_carry")
                )
        return SampleResponses(
            valid=(valid_resp,),
            invalid=({"digits": digits[:-1]}, {"digits": [10] * width}),
            traps=tuple(traps),
        )

    def verify_round(self, built: BuiltRound, key: Mapping[str, Any]) -> list[str]:
        issues: list[str] = []
        terms = cast("Sequence[int]", key["terms"])
        if len(terms) < 2:
            issues.append("Column addition needs at least 2 terms.")
        if "digits" in built.stimulus or "carries" in built.stimulus:
            issues.append("Stimulus must not leak answer digits or carries.")
        return issues
