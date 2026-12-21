"""Shared pure helpers for `strata_python.maths` exercise generators and `Verdict` checkers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from decimal import Decimal, InvalidOperation
from typing import TypeGuard, cast

from strata_python.templates.model import Text

__all__ = [
    "format_tenths",
    "format_text",
    "is_strict_int",
    "parse_int_list",
    "parse_tenths",
    "pick_text",
]


def is_strict_int(value: object) -> TypeGuard[int]:
    """Return True for `int` values excluding `bool` (which subclasses `int` in Python)."""
    return type(value) is int


def parse_int_list(raw: object) -> list[int] | None:
    """Accept a list/tuple of strict integers; return None for any malformed element."""
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes, bytearray)):
        return None
    out: list[int] = []
    for item in cast("Sequence[object]", raw):
        if not is_strict_int(item):
            return None
        out.append(item)
    return out


def format_tenths(tenths: int) -> str:
    """Render integer-scaled tenths as a canonical one-decimal string (`15 -> "1.5"`, `-3 -> "-0.3"`)."""
    sign = "-" if tenths < 0 else ""
    whole, frac = divmod(abs(tenths), 10)
    return f"{sign}{whole}.{frac}"


def parse_tenths(raw: object) -> int | None:
    """Parse a one-decimal string (or strict integer) into exact integer-scaled tenths."""
    if is_strict_int(raw):
        return raw * 10
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text:
        return None
    try:
        dec = Decimal(text)
    except InvalidOperation:
        return None
    if not dec.is_finite():
        return None
    # Bound the exponent before scaling/converting to int so crafted strings like "1E+999999999" cannot allocate huge ints.
    if dec != 0 and abs(dec.adjusted()) > 9:
        return None
    scaled = dec * 10
    if scaled != scaled.to_integral_value():
        return None
    return int(scaled)


def pick_text(text: Text, variant: str = "default") -> str:
    """Pick one string from a `Wording` `Text` value (plain string or variant dict)."""
    if isinstance(text, dict):
        if variant in text:
            return text[variant]
        return next(iter(text.values()), "")
    return text


def format_text(text: Text, default: str, values: Mapping[str, object], variant: str = "default") -> str:
    """Format a template wording string (or `default` when empty) with `values`."""
    tpl = pick_text(text, variant) or default
    return tpl.format_map(values)
