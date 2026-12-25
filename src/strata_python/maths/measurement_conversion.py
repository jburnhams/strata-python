"""Reusable metric and money unit conversion generator and `Verdict` checker (`strata.maths.measurement_conversion@1`).

Matches the `measurement-conversion` exercise family: exact `Decimal` conversions across `length` (`mm`, `cm`, `m`,
`km`), `mass` (`g`, `kg`), `capacity` (`ml`, `cl`, `l`), and `money` (`p`, `£`)."""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from decimal import Decimal, InvalidOperation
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
    "UNITS",
    "MeasurementConversionGenerator",
    "MeasurementConversionParams",
    "check_measurement_conversion",
    "convert_amount",
    "format_decimal",
]

Dimension = Literal["length", "mass", "capacity", "money"]

UNITS: dict[Dimension, dict[str, Decimal]] = {
    "length": {
        "mm": Decimal(1),
        "cm": Decimal(10),
        "m": Decimal(1000),
        "km": Decimal(1_000_000),
    },
    "mass": {
        "g": Decimal(1),
        "kg": Decimal(1000),
    },
    "capacity": {
        "ml": Decimal(1),
        "cl": Decimal(10),
        "l": Decimal(1000),
    },
    "money": {
        "p": Decimal(1),
        "£": Decimal(100),
    },
}

_POWERS_OF_TEN = (Decimal(10), Decimal(100), Decimal(1000), Decimal(10_000), Decimal(100_000), Decimal(1_000_000))


class MeasurementConversionParams(PooledParams):
    model_config = ConfigDict(extra="forbid", frozen=True)

    dimensions: tuple[Dimension, ...] = ("length", "mass", "capacity", "money")
    direction: Literal["to_smaller", "to_larger", "both"] = "both"
    min_count: int = Field(default=1, ge=1, le=6)
    max_count: int = Field(default=4, ge=1, le=6)
    min_value: int = Field(default=1, ge=0, le=10000)
    max_value: int = Field(default=800, ge=1, le=10000)
    require_integer_result: bool = False
    units: tuple[str, ...] = ()  # only these units are asked about, so a ladder can start at cm and m; empty: all

    @model_validator(mode="after")
    def _check_bounds(self) -> MeasurementConversionParams:
        if not self.dimensions:
            raise ValueError("dimensions must not be empty.")
        if self.min_count > self.max_count:
            raise ValueError(f"min_count ({self.min_count}) must be <= max_count ({self.max_count}).")
        if self.min_value > self.max_value:
            raise ValueError(f"min_value ({self.min_value}) must be <= max_value ({self.max_value}).")
        if unknown := set(self.units) - {n for d in UNITS for n in UNITS[d]}:
            raise ValueError(f"Unknown units: {sorted(unknown)}.")
        if not _unit_pairs(self):
            raise ValueError(
                "No unit pair can generate values inside [min_value, max_value] with the requested settings."
            )
        return self


def _parse_nonneg_decimal(raw: object) -> Decimal | None:
    if isinstance(raw, bool):
        return None
    if is_strict_int(raw):
        return Decimal(raw) if raw >= 0 else None
    if isinstance(raw, float):
        text = str(raw)
    elif isinstance(raw, str):
        text = raw.strip()
        if not text:
            return None
    else:
        return None
    try:
        dec = Decimal(text)
    except InvalidOperation:
        return None
    if not dec.is_finite() or dec < 0:
        return None
    # Bound exponent before equality/division so crafted inputs like "1E+999999999" cannot allocate huge decimals.
    if dec != 0 and abs(dec.adjusted()) > 12:
        return None
    return dec


def format_decimal(value: Decimal) -> str:
    """Format a non-negative `Decimal` without scientific notation or trailing fractional zeros."""
    if value == value.to_integral_value():
        return str(int(value))
    text = format(value.normalize(), "f")
    return text.rstrip("0").rstrip(".") if "." in text else text


def convert_amount(dimension: Dimension, from_unit: str, to_unit: str, value: int | Decimal) -> Decimal:
    """Convert `value` from `from_unit` to `to_unit` using exact unit ratios."""
    units = UNITS[dimension]
    if from_unit not in units or to_unit not in units or from_unit == to_unit:
        raise ValueError(f"Invalid conversion {from_unit!r} -> {to_unit!r} in dimension {dimension!r}.")
    amount = Decimal(value) if is_strict_int(value) else value
    return amount * units[from_unit] / units[to_unit]


def _is_power_of_ten_off(got: Decimal, want: Decimal) -> bool:
    if got <= 0 or want <= 0 or got == want:
        return False
    high, low = (got, want) if got > want else (want, got)
    return any(low * factor == high for factor in _POWERS_OF_TEN)


def check_measurement_conversion(
    dimension: Dimension,
    from_unit: str,
    to_unit: str,
    values: Sequence[int | str],
    response_values: object,
) -> Verdict:
    """Check converted quantities exactly (numeric strings, ints, or floats accepted)."""
    if not isinstance(response_values, Sequence) or isinstance(response_values, (str, bytes, bytearray)):
        return Verdict(False, 0.0, "invalid_value")
    seq = cast("Sequence[object]", response_values)
    if len(seq) != len(values):
        return Verdict(False, 0.0, "wrong_length")
    if not values:
        return Verdict(False, 0.0, "invalid_value")
    units = UNITS[dimension]
    ratio = units[from_unit] / units[to_unit]
    good = 0
    reason: str | None = None
    for raw_src, raw_got in zip(values, seq, strict=True):
        src = _parse_nonneg_decimal(raw_src)
        got = _parse_nonneg_decimal(raw_got)
        if src is None or got is None:
            return Verdict(False, good / len(values), "invalid_value")
        want = src * ratio
        if got == want:
            good += 1
            continue
        if reason is None:
            if src != 0 and ratio != 1 and got == src / ratio:
                reason = "inverse_conversion"
            elif _is_power_of_ten_off(got, want):
                reason = "wrong_power_of_ten"
            else:
                reason = "conversion_mismatch"
    if good == len(values):
        return Verdict(True, 1.0)
    return Verdict(False, good / len(values), reason)


def _integer_multiplier_bounds(min_value: int, max_value: int, factor: int) -> tuple[int, int] | None:
    lo_q = max(1, (min_value + factor - 1) // factor)
    hi_q = max_value // factor
    return (lo_q, hi_q) if lo_q <= hi_q else None


def _unit_pairs(p: MeasurementConversionParams) -> list[tuple[Dimension, str, str]]:
    pairs: list[tuple[Dimension, str, str]] = []
    for dim in p.dimensions:
        unit_map = UNITS[dim]
        names = [n for n in unit_map if not p.units or n in p.units]
        for src in names:
            for dst in names:
                if src == dst:
                    continue
                if p.direction == "to_smaller" and unit_map[src] <= unit_map[dst]:
                    continue
                if p.direction == "to_larger" and unit_map[src] >= unit_map[dst]:
                    continue
                if p.require_integer_result and unit_map[src] < unit_map[dst]:
                    factor = int(unit_map[dst] / unit_map[src])
                    if _integer_multiplier_bounds(p.min_value, p.max_value, factor) is None:
                        continue
                pairs.append((dim, src, dst))
    return pairs


_PLACEHOLDERS = frozenset({"from_unit", "to_unit", "dimension", "count"})


class MeasurementConversionGenerator:
    """Native generator for `strata.maths.measurement_conversion@1`."""

    ref = "strata.maths.measurement_conversion"
    version = 1

    @property
    def ParamsModel(self) -> type[BaseModel]:
        return MeasurementConversionParams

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
        p = cast("MeasurementConversionParams", params)
        dimension, from_unit, to_unit = rng.choice(_unit_pairs(p))
        count = rng.randint(p.min_count, p.max_count)
        unit_map = UNITS[dimension]
        ratio = unit_map[from_unit] / unit_map[to_unit]
        if p.require_integer_result and ratio < 1:
            factor = int(unit_map[to_unit] / unit_map[from_unit])
            bounds = _integer_multiplier_bounds(p.min_value, p.max_value, factor)
            if bounds is None:
                raise RuntimeError(f"No integer multiple of {factor} fits in [{p.min_value}, {p.max_value}].")
            lo_q, hi_q = bounds
            values = [rng.randint(lo_q, hi_q) * factor for _ in range(count)]
        else:
            values = [rng.randint(p.min_value, p.max_value) for _ in range(count)]
        expected = [format_decimal(convert_amount(dimension, from_unit, to_unit, v)) for v in values]
        fmt = {"from_unit": from_unit, "to_unit": to_unit, "dimension": dimension, "count": count}
        prompt = format_text(wording.prompt, "Convert each amount from {from_unit} to {to_unit}.", fmt)
        say = format_text(wording.say, prompt, fmt)
        return BuiltRound(
            prompt=prompt,
            say=say,
            answer=",".join(expected),
            stimulus={
                "kind": "measurement_conversion",
                "dimension": dimension,
                "from_unit": from_unit,
                "to_unit": to_unit,
                "values": values,
            },
            key={
                "dimension": dimension,
                "from_unit": from_unit,
                "to_unit": to_unit,
                "values": values,
                "expected": expected,
            },
        )

    def check(self, key: Mapping[str, Any], response: Mapping[str, Any]) -> Verdict:
        return check_measurement_conversion(
            cast("Dimension", key["dimension"]),
            str(key["from_unit"]),
            str(key["to_unit"]),
            cast("Sequence[int | str]", key["values"]),
            response.get("values"),
        )

    def sample_responses(self, built: BuiltRound, key: Mapping[str, Any]) -> SampleResponses:
        del built
        dim = cast("Dimension", key["dimension"])
        src_u = str(key["from_unit"])
        dst_u = str(key["to_unit"])
        values = list(cast("Sequence[int]", key["values"]))
        expected = list(cast("Sequence[str]", key["expected"]))
        ratio = UNITS[dim][src_u] / UNITS[dim][dst_u]
        traps: list[TrapResponse] = []
        if values[0] != 0 and ratio != 1:
            inv = format_decimal(Decimal(values[0]) / ratio)
            traps.append(TrapResponse(response={"values": [inv, *expected[1:]]}, misconception="inverse_conversion"))
            scaled = format_decimal(Decimal(expected[0]) * Decimal(10))
            if scaled != inv:
                traps.append(
                    TrapResponse(response={"values": [scaled, *expected[1:]]}, misconception="wrong_power_of_ten")
                )
        return SampleResponses(
            valid=({"values": expected},),
            invalid=({"values": expected[:-1]}, {"values": ["bad", *expected[1:]]}),
            traps=tuple(traps),
        )

    def verify_round(self, built: BuiltRound, key: Mapping[str, Any]) -> list[str]:
        issues: list[str] = []
        dim = cast("Dimension", key["dimension"])
        src_u = str(key["from_unit"])
        dst_u = str(key["to_unit"])
        values = list(cast("Sequence[int]", key["values"]))
        expected = list(cast("Sequence[str]", key["expected"]))
        recomputed = [format_decimal(convert_amount(dim, src_u, dst_u, v)) for v in values]
        if expected != recomputed:
            issues.append(f"Stored expected {expected} does not match recomputed {recomputed}.")
        if "expected" in built.stimulus:
            issues.append("Stimulus must not leak expected conversions.")
        return issues
