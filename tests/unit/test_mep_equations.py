"""`strata_python.equations`: parsing and canonical spelling of addition and subtraction sentences."""

# ruff: noqa: RUF001, PT018
# Real minus signs and compact compound asserts are the point here.

from __future__ import annotations

import pytest

from strata_python.equations import parse


def test_parse_and_truth() -> None:
    s = parse(["2", "+", "3", "=", "5"])
    assert s is not None and s.true and s.canonical() == "2+3=5" and not s.subtracts
    mirrored = parse([5, "=", 2, "+", 3])
    assert mirrored is not None and mirrored.canonical() == "2+3=5"
    swapped = parse([3, "+", 2, "=", 5])
    assert swapped is not None and swapped.canonical() != "2+3=5"
    minus = parse([5, "−", 2, "=", 3])
    assert minus is not None and minus.true and minus.subtracts
    false = parse([5, "-", 2, "=", 4])
    assert false is not None and not false.true


def test_symbols() -> None:
    s = parse(["box", "+", "3", "=", "8"], {"box": 5})
    assert s is not None and s.true
    assert parse(["box", "+", "3", "=", "8"]) is None


@pytest.mark.parametrize(
    "tokens",
    [
        None, "2+3=5", [], ["2", "3", "=", "5"], ["2", "+", "3"], ["2", "=", "2", "=", "2"], ["=", "2", "+", "3"],
        ["2", "+", "=", "3"], ["2", "×", "3", "=", "6"], [True, "+", 1, "=", 2], [2.0, "+", 1, "=", 3],
        [-1, "+", 1, "=", 0], ["1" * 5000, "=", "1"], [10**30, "=", 1], ["²", "=", 2], ["2"] * 100,
        [["2"], "=", "2"], [None, "=", None],
    ],
)  # fmt: skip
def test_hostile(tokens: object) -> None:
    assert parse(tokens) is None
