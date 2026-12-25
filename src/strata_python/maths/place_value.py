"""Reusable place-value table generator and `Verdict` checker (`strata.maths.place_value@1`).

Matches the `place-value` exercise family: enter one digit per column per row from largest place to ones, with
optional blank leading zeros."""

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
    "PlaceValueGenerator",
    "PlaceValueParams",
    "check_place_value",
    "expanded_form",
    "value_to_digits",
]


class PlaceValueParams(PooledParams):
    model_config = ConfigDict(extra="forbid", frozen=True)

    width: int = Field(default=3, ge=2, le=5)
    row_count: int = Field(default=2, ge=1, le=5)
    min_value: int = Field(default=0, ge=0, le=99999)
    max_value: int | None = Field(default=None, ge=0, le=99999)
    blank_leading_zero: bool = True
    require_internal_zero: bool = False
    display_mode: Literal["numeral", "expanded", "mixed"] = "numeral"

    @model_validator(mode="after")
    def _check_bounds(self) -> PlaceValueParams:
        limit = 10**self.width - 1
        hi = limit if self.max_value is None else self.max_value
        if hi > limit:
            raise ValueError(f"max_value ({hi}) must be < 10**width ({limit + 1}).")
        if self.min_value > hi:
            raise ValueError(f"min_value ({self.min_value}) must be <= max_value ({hi}).")
        if self.require_internal_zero:
            if self.width < 3 or hi < 100:
                raise ValueError("require_internal_zero=True needs width >= 3 and max_value >= 100.")
            lo = max(self.min_value, 100)
            # Any span of 100+ integers >= 100 is guaranteed to include an internal zero.
            if hi - lo < 100 and not any("0" in str(v)[1:-1] for v in range(lo, hi + 1)):
                raise ValueError(f"No value with an internal zero exists in [{lo}, {hi}].")
        return self


def value_to_digits(value: int, width: int) -> list[int]:
    """Split a non-negative integer into `width` base-10 digits, largest place first."""
    if value < 0 or value >= 10**width:
        raise ValueError(f"value {value} out of range for width {width}.")
    return [int(ch) for ch in str(value).zfill(width)]


def expanded_form(value: int) -> str:
    """Format a non-negative integer as a sum of non-zero place values (`305 -> "300 + 5"`)."""
    if value == 0:
        return "0"
    parts: list[str] = []
    text = str(value)
    n = len(text)
    for i, ch in enumerate(text):
        if ch != "0":
            parts.append(str(int(ch) * (10 ** (n - 1 - i))))
    return " + ".join(parts)


def check_place_value(
    values: Sequence[int],
    width: int,
    rows: object,
    *,
    blank_leading_zero: bool = False,
) -> Verdict:
    """Check digit rows against `values`, recomposing each row with descending powers of ten."""
    if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes, bytearray)):
        return Verdict(False, 0.0, "invalid_value")
    row_seq = cast("Sequence[object]", rows)
    if len(row_seq) != len(values):
        return Verdict(False, 0.0, "wrong_length")
    if not values:
        return Verdict(False, 0.0, "invalid_value")
    good = 0
    reason: str | None = None
    for target, raw_row in zip(values, row_seq, strict=True):
        if not isinstance(raw_row, Sequence) or isinstance(raw_row, (str, bytes, bytearray)):
            return Verdict(False, good / len(values), "invalid_value")
        cells = cast("Sequence[object]", raw_row)
        if len(cells) != width:
            return Verdict(False, good / len(values), "wrong_width")
        exp_digits = value_to_digits(target, width)
        parsed: list[int] = []
        row_error: str | None = None
        seen_nonzero = False
        for col, cell in enumerate(cells):
            if cell is None or cell == "":
                if seen_nonzero:
                    row_error = row_error or "missing_digit"
                    parsed.append(0)
                elif blank_leading_zero and exp_digits[col] == 0:
                    parsed.append(0)
                elif not blank_leading_zero and exp_digits[col] == 0:
                    row_error = row_error or "leading_blank_disallowed"
                    parsed.append(0)
                else:
                    row_error = row_error or "wrong_value"
                    parsed.append(0)
            elif is_strict_int(cell) and 0 <= cell <= 9:
                if cell != 0:
                    seen_nonzero = True
                parsed.append(cell)
            else:
                return Verdict(False, good / len(values), "invalid_value")
        recomposed = sum(d * (10 ** (width - 1 - i)) for i, d in enumerate(parsed))
        if row_error is None and recomposed == target:
            good += 1
        elif reason is None:
            if row_error is not None:
                reason = row_error
            elif sorted(parsed) == sorted(exp_digits):
                reason = "digit_in_wrong_column"
            else:
                reason = "wrong_value"
    if good == len(values):
        return Verdict(True, 1.0)
    return Verdict(False, good / len(values), reason)


def _sample_value(p: PlaceValueParams, rng: random.Random) -> int:
    hi = 10**p.width - 1 if p.max_value is None else p.max_value
    if not p.require_internal_zero:
        return rng.randint(p.min_value, hi)
    for _ in range(100):
        v = rng.randint(max(p.min_value, 100), hi)
        if "0" in str(v)[1:-1]:
            return v
    # Deterministic fallback when the range has few internal-zero candidates (e.g. 100..109).
    candidates = [v for v in range(max(p.min_value, 100), hi + 1) if "0" in str(v)[1:-1]]
    if not candidates:
        raise ValueError("No values with an internal zero exist in the configured range.")
    return rng.choice(candidates)


_PLACEHOLDERS = frozenset({"row_count", "width"})


class PlaceValueGenerator:
    """Native generator for `strata.maths.place_value@1`."""

    ref = "strata.maths.place_value"
    version = 1

    @property
    def ParamsModel(self) -> type[BaseModel]:
        return PlaceValueParams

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
        p = cast("PlaceValueParams", params)
        values = [_sample_value(p, rng) for _ in range(p.row_count)]
        digit_rows = [value_to_digits(v, p.width) for v in values]
        headings = [10**i for i in range(p.width - 1, -1, -1)]
        prompts: list[str] = []
        for v in values:
            if p.display_mode == "expanded" or (p.display_mode == "mixed" and rng.randrange(2) == 1):
                prompts.append(expanded_form(v))
            else:
                prompts.append(str(v))
        fmt = {"row_count": p.row_count, "width": p.width}
        prompt = format_text(wording.prompt, "Write each number into the place-value columns.", fmt)
        say = format_text(wording.say, prompt, fmt)
        return BuiltRound(
            prompt=prompt,
            say=say,
            answer=";".join("".join(str(d) for d in row) for row in digit_rows),
            stimulus={
                "kind": "place_value",
                "width": p.width,
                "headings": headings,
                "prompts": prompts,
                "blank_leading_zero": p.blank_leading_zero,
            },
            key={
                "values": values,
                "width": p.width,
                "digit_rows": digit_rows,
                "blank_leading_zero": p.blank_leading_zero,
            },
        )

    def check(self, key: Mapping[str, Any], response: Mapping[str, Any]) -> Verdict:
        return check_place_value(
            cast("Sequence[int]", key["values"]),
            int(key["width"]),
            response.get("rows"),
            blank_leading_zero=bool(key.get("blank_leading_zero", False)),
        )

    def sample_responses(self, built: BuiltRound, key: Mapping[str, Any]) -> SampleResponses:
        del built
        rows = [list(r) for r in cast("Sequence[Sequence[int]]", key["digit_rows"])]
        blank_ok = bool(key.get("blank_leading_zero", False))
        valid: list[dict[str, Any]] = [{"rows": rows}]
        if blank_ok and rows[0][0] == 0:
            alt = [[None, *rows[0][1:]], *rows[1:]]
            valid.append({"rows": alt})
        wrong_val_row = [(rows[0][0] + 1) % 10, *rows[0][1:]]
        traps: list[TrapResponse] = [
            TrapResponse(response={"rows": [wrong_val_row, *rows[1:]]}, misconception="wrong_value"),
        ]
        # Only test digit_in_wrong_column when swapping produces a distinct digit sequence.
        swapped = list(reversed(rows[0]))
        if swapped != rows[0]:
            traps.append(TrapResponse(response={"rows": [swapped, *rows[1:]]}, misconception="digit_in_wrong_column"))
        if not blank_ok and rows[0][0] == 0:
            traps.append(
                TrapResponse(
                    response={"rows": [[None, *rows[0][1:]], *rows[1:]]},
                    misconception="leading_blank_disallowed",
                )
            )
        return SampleResponses(
            valid=tuple(valid),
            invalid=({"rows": rows[:-1]}, {"rows": [["x"] * int(key["width"])] * len(rows)}),
            traps=tuple(traps),
        )

    def verify_round(self, built: BuiltRound, key: Mapping[str, Any]) -> list[str]:
        issues: list[str] = []
        values = list(cast("Sequence[int]", key["values"]))
        width = int(key["width"])
        rows = cast("list[list[int]]", key["digit_rows"])
        for v, row in zip(values, rows, strict=True):
            recomposed = sum(d * (10 ** (width - 1 - i)) for i, d in enumerate(row))
            if recomposed != v:
                issues.append(f"Row {row} recomposes to {recomposed}, expected {v}.")
        if "digit_rows" in built.stimulus or "values" in built.stimulus:
            issues.append("Stimulus must not leak digit_rows or raw values.")
        return issues
