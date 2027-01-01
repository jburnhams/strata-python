"""Reusable bidirectional Roman numeral generator and `Verdict` checker (`strata.maths.roman_numerals@1`).

Matches the `roman-numerals` exercise family: convert whole numbers from 1 to 3999 between decimal and conventional
subtractive Roman numerals (case-insensitive with surrounding spaces ignored)."""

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
    "RomanNumeralsGenerator",
    "RomanNumeralsParams",
    "check_roman_numerals",
    "int_to_roman",
    "roman_to_int",
]

_ROMAN_PAIRS: tuple[tuple[int, str], ...] = (
    (1000, "M"),
    (900, "CM"),
    (500, "D"),
    (400, "CD"),
    (100, "C"),
    (90, "XC"),
    (50, "L"),
    (40, "XL"),
    (10, "X"),
    (9, "IX"),
    (5, "V"),
    (4, "IV"),
    (1, "I"),
)
_ADDITIVE_PAIRS: tuple[tuple[int, str], ...] = (
    (1000, "M"),
    (500, "D"),
    (100, "C"),
    (50, "L"),
    (10, "X"),
    (5, "V"),
    (1, "I"),
)
_SYMBOL_VALUE: dict[str, int] = {sym: val for val, sym in _ADDITIVE_PAIRS}


class RomanNumeralsParams(PooledParams):
    model_config = ConfigDict(extra="forbid", frozen=True)

    min_value: int = Field(default=1, ge=1, le=3999)
    max_value: int = Field(default=100, ge=1, le=3999)
    direction: Literal["to_roman", "from_roman", "mixed"] = "to_roman"
    min_count: int = Field(default=1, ge=1, le=6)
    max_count: int = Field(default=4, ge=1, le=6)
    require_subtractive: bool = False

    @model_validator(mode="after")
    def _check_bounds(self) -> RomanNumeralsParams:
        if self.min_value > self.max_value:
            raise ValueError(f"min_value ({self.min_value}) must be <= max_value ({self.max_value}).")
        if self.min_count > self.max_count:
            raise ValueError(f"min_count ({self.min_count}) must be <= max_count ({self.max_count}).")
        if self.require_subtractive and not any(_has_subtractive(v) for v in range(self.min_value, self.max_value + 1)):
            raise ValueError("No value in [min_value, max_value] uses a subtractive Roman numeral pair.")
        return self


def _has_subtractive(value: int) -> bool:
    rem = value
    while rem > 0:
        if rem % 10 in (4, 9):
            return True
        rem //= 10
    return False


def _int_to_additive(value: int) -> str:
    out: list[str] = []
    rem = value
    for unit, sym in _ADDITIVE_PAIRS:
        count, rem = divmod(rem, unit)
        if count:
            out.append(sym * count)
    return "".join(out)


def int_to_roman(value: int) -> str:
    """Convert an integer in `1..3999` to its canonical subtractive Roman numeral."""
    if not is_strict_int(value) or not 1 <= value <= 3999:
        raise ValueError(f"Roman numeral value must be an integer in 1..3999, got {value!r}.")
    out: list[str] = []
    rem = value
    for unit, sym in _ROMAN_PAIRS:
        count, rem = divmod(rem, unit)
        if count:
            out.append(sym * count)
    return "".join(out)


def _subtractive_eval(text: str) -> int | None:
    if not text or any(ch not in _SYMBOL_VALUE for ch in text):
        return None
    total = 0
    for i, ch in enumerate(text):
        v = _SYMBOL_VALUE[ch]
        if i + 1 < len(text) and v < _SYMBOL_VALUE[text[i + 1]]:
            total -= v
        else:
            total += v
    return total


def _additive_eval(text: str) -> int | None:
    if not text or any(ch not in _SYMBOL_VALUE for ch in text):
        return None
    return sum(_SYMBOL_VALUE[ch] for ch in text)


def roman_to_int(text: str) -> int | None:
    """Parse a canonical subtractive Roman numeral (case-insensitive, trimmed); return None otherwise."""
    clean = text.strip().upper()
    if not clean or any(ch not in _SYMBOL_VALUE for ch in clean):
        return None
    value = _subtractive_eval(clean)
    if value is None or not 1 <= value <= 3999:
        return None
    return value if int_to_roman(value) == clean else None


def check_roman_numerals(values: Sequence[int], to_roman: bool, responses: object) -> Verdict:
    """Check conversions from decimal to Roman (`to_roman=True`) or Roman to decimal (`to_roman=False`)."""
    if not isinstance(responses, Sequence) or isinstance(responses, (str, bytes, bytearray)):
        return Verdict(False, 0.0, "invalid_value")
    seq = cast("Sequence[object]", responses)
    if len(seq) != len(values):
        return Verdict(False, 0.0, "wrong_length")
    if not values:
        return Verdict(False, 0.0, "invalid_value")
    good = 0
    reason: str | None = None
    for val, got in zip(values, seq, strict=True):
        if to_roman:
            if not isinstance(got, str):
                return Verdict(False, good / len(values), "invalid_value")
            clean = got.strip().upper()
            if not clean or any(ch not in _SYMBOL_VALUE for ch in clean):
                return Verdict(False, good / len(values), "invalid_numeral")
            canonical = int_to_roman(val)
            if clean == canonical:
                good += 1
                continue
            if reason is None:
                if _has_subtractive(val) and clean == _int_to_additive(val):
                    reason = "non_subtractive"
                elif _subtractive_eval(clean) == val:
                    reason = "non_canonical"
                else:
                    reason = "wrong_value"
        else:
            if not is_strict_int(got):
                return Verdict(False, good / len(values), "invalid_value")
            if got == val:
                good += 1
                continue
            if reason is None:
                roman = int_to_roman(val)
                if _has_subtractive(val) and got == _additive_eval(roman):
                    reason = "added_subtractive_pair"
                else:
                    reason = "wrong_value"
    if good == len(values):
        return Verdict(True, 1.0)
    return Verdict(False, good / len(values), reason)


_PLACEHOLDERS = frozenset({"count", "direction"})


class RomanNumeralsGenerator:
    """Native generator for `strata.maths.roman_numerals@1`."""

    ref = "strata.maths.roman_numerals"
    version = 1

    @property
    def ParamsModel(self) -> type[BaseModel]:
        return RomanNumeralsParams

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
        p = cast("RomanNumeralsParams", params)
        to_roman = p.direction == "to_roman" or (p.direction == "mixed" and rng.randrange(2) == 0)
        count = rng.randint(p.min_count, p.max_count)
        pool = list(range(p.min_value, p.max_value + 1))
        if p.require_subtractive:
            sub_pool = [v for v in pool if _has_subtractive(v)]
            first = rng.choice(sub_pool)
            rest = [rng.choice(pool) for _ in range(count - 1)]
            values = [first, *rest]
            rng.shuffle(values)
        else:
            values = [rng.choice(pool) for _ in range(count)]
        romans = [int_to_roman(v) for v in values]
        shown: list[int | str] = list(values) if to_roman else list(romans)
        expected: list[int | str] = list(romans) if to_roman else list(values)
        dir_label = (
            "Roman numerals" if to_roman else "our numbers"
        )  # not "decimal numbers": nobody this age knows them by that
        fmt = {"count": count, "direction": dir_label}
        one = "Write this {} in {{direction}}.".format("number" if to_roman else "Roman numeral")
        prompt = format_text(wording.prompt, one if count == 1 else "Write each value in {direction}.", fmt)
        say = format_text(wording.say, prompt, fmt)
        return BuiltRound(
            prompt=prompt,
            say=say,
            answer=",".join(str(x) for x in expected),
            stimulus={
                "kind": "roman_numerals",
                "values": shown,
                "to_roman": to_roman,
            },
            key={
                "values": values,
                "to_roman": to_roman,
                "expected": expected,
            },
        )

    def check(self, key: Mapping[str, Any], response: Mapping[str, Any]) -> Verdict:
        return check_roman_numerals(
            cast("Sequence[int]", key["values"]),
            bool(key["to_roman"]),
            response.get("values"),
        )

    def sample_responses(self, built: BuiltRound, key: Mapping[str, Any]) -> SampleResponses:
        del built
        values = list(cast("Sequence[int]", key["values"]))
        to_roman = bool(key["to_roman"])
        expected = list(cast("Sequence[int | str]", key["expected"]))
        valid: list[dict[str, Any]] = [{"values": expected}]
        traps: list[TrapResponse] = []
        if to_roman:
            valid.append({"values": [f" {str(expected[0]).lower()} ", *expected[1:]]})
            sub_idx = next((i for i, v in enumerate(values) if _has_subtractive(v)), None)
            if sub_idx is not None:
                bad = list(expected)
                bad[sub_idx] = _int_to_additive(values[sub_idx])
                traps.append(TrapResponse(response={"values": bad}, misconception="non_subtractive"))
            else:
                alt = int_to_roman(values[0] + 1 if values[0] < 3999 else values[0] - 1)
                traps.append(TrapResponse(response={"values": [alt, *expected[1:]]}, misconception="wrong_value"))
            invalid: tuple[Mapping[str, Any], ...] = ({"values": expected[:-1]}, {"values": ["ABC", *expected[1:]]})
        else:
            sub_idx = next((i for i, v in enumerate(values) if _has_subtractive(v)), None)
            if sub_idx is not None:
                bad = list(expected)
                add_val = _additive_eval(int_to_roman(values[sub_idx]))
                if add_val is None:
                    raise RuntimeError(f"Failed to compute additive Roman sum for {values[sub_idx]}.")
                bad[sub_idx] = add_val
                traps.append(TrapResponse(response={"values": bad}, misconception="added_subtractive_pair"))
            else:
                traps.append(
                    TrapResponse(response={"values": [values[0] + 1, *expected[1:]]}, misconception="wrong_value")
                )
            invalid = ({"values": expected[:-1]}, {"values": ["X", *expected[1:]]})
        return SampleResponses(valid=tuple(valid), invalid=invalid, traps=tuple(traps))

    def verify_round(self, built: BuiltRound, key: Mapping[str, Any]) -> list[str]:
        issues: list[str] = []
        values = list(cast("Sequence[int]", key["values"]))
        to_roman = bool(key["to_roman"])
        expected = list(cast("Sequence[int | str]", key["expected"]))
        for v, exp in zip(values, expected, strict=True):
            if to_roman:
                if exp != int_to_roman(v) or roman_to_int(str(exp)) != v:
                    issues.append(f"Invalid Roman numeral mapping {v} -> {exp!r}.")
            elif exp != v:
                issues.append(f"Expected decimal {v}, got {exp!r}.")
        if "expected" in built.stimulus:
            issues.append("Stimulus must not leak expected conversions.")
        return issues
