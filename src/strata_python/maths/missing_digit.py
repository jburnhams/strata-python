"""Reusable missing-digit column addition generator and `Verdict` checker (`strata.maths.missing_digit@1`).

Matches the `missing-digit` exercise family: hide digits in a two-addend column addition and accept every valid
completion. Supports the all-digits 0-9 challenge (`0ABC + 0DEF = GHIJ`, no leading zeroes)."""

from __future__ import annotations

import functools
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
    "MissingDigitGenerator",
    "MissingDigitParams",
    "check_missing_digit",
    "solve_missing_digit",
]

Coord = tuple[int, int]


class MissingDigitParams(PooledParams):
    model_config = ConfigDict(extra="forbid", frozen=True)

    width: int = Field(default=3, ge=2, le=5)
    min_hidden: int = Field(default=1, ge=1, le=6)
    max_hidden: int = Field(default=3, ge=1, le=6)
    hide_rows: Literal["first_addend", "addends", "mixed"] = "mixed"
    require_carry: Literal["any", "always", "never"] = "any"
    use_all_digits: bool = False

    @model_validator(mode="after")
    def _check_bounds(self) -> MissingDigitParams:
        if self.min_hidden > self.max_hidden:
            raise ValueError(f"min_hidden ({self.min_hidden}) must be <= max_hidden ({self.max_hidden}).")
        if self.use_all_digits:
            if self.width != 4:
                raise ValueError("use_all_digits=True requires width=4 (two 3-digit addends and a 4-digit sum).")
            if self.require_carry == "never":
                raise ValueError("use_all_digits=True always requires carrying; require_carry cannot be 'never'.")
            if self.hide_rows != "mixed":
                raise ValueError("use_all_digits=True hides all 10 digit slots; hide_rows must be 'mixed'.")
        return self


def _holes(addends: Sequence[Sequence[int | None]], total: Sequence[int | None]) -> list[Coord]:
    rows = [*addends, total]
    return [(r, c) for r, row in enumerate(rows) for c, digit in enumerate(row) if digit is None]


def _digits_to_int(row: Sequence[int]) -> int:
    return int("".join(str(d) for d in row))


def _has_carry(a: int, b: int) -> bool:
    carry = 0
    while a > 0 or b > 0:
        carry = (a % 10 + b % 10 + carry) // 10
        if carry:
            return True
        a //= 10
        b //= 10
    return False


def _is_valid_completion(rows: list[list[int]], holes: list[Coord], *, use_all_digits: bool) -> bool:
    if use_all_digits:
        if sorted(rows[r][c] for r, c in holes) != list(range(10)):
            return False
        if rows[0][1] == 0 or rows[1][1] == 0 or rows[2][0] == 0:
            return False
    return _digits_to_int(rows[0]) + _digits_to_int(rows[1]) == _digits_to_int(rows[2])


def solve_missing_digit(
    addends: Sequence[Sequence[int | None]],
    total: Sequence[int | None],
    *,
    use_all_digits: bool = False,
) -> list[int] | None:
    """Return one valid digit list filling all `None` holes in reading order, or None if unsolvable."""
    width = len(total)
    if len(addends) != 2 or any(len(row) != width for row in addends):
        return None
    layout: list[list[int | None]] = [list(addends[0]), list(addends[1]), list(total)]
    holes = _holes(addends, total)
    if not holes:
        return None
    rows: list[list[int]] = [[0 if d is None else d for d in row] for row in layout]
    used: set[int] = set()

    def search(col: int, carry: int) -> list[int] | None:
        if col < 0:
            if carry == 0 and _is_valid_completion(rows, holes, use_all_digits=use_all_digits):
                return [rows[r][c] for r, c in holes]
            return None

        def opts(r: int) -> Sequence[int]:
            v = layout[r][col]
            if v is not None:
                return (v,)
            if use_all_digits:
                lo = 1 if (r < 2 and col == 1) or (r == 2 and col == 0) else 0
                return [d for d in range(lo, 10) if d not in used]
            return range(10)

        for a in opts(0):
            if use_all_digits and layout[0][col] is None:
                used.add(a)
            for b in opts(1):
                if use_all_digits and layout[1][col] is None:
                    if b in used:
                        continue
                    used.add(b)
                extra, c = divmod(a + b + carry, 10)
                c_ok = (
                    (layout[2][col] == c)
                    if layout[2][col] is not None
                    else (not use_all_digits or (c not in used and not (col == 0 and c == 0)))
                )
                if c_ok:
                    if use_all_digits and layout[2][col] is None:
                        used.add(c)
                    rows[0][col], rows[1][col], rows[2][col] = a, b, c
                    found = search(col - 1, extra)
                    if found is not None:
                        return found
                    if use_all_digits and layout[2][col] is None:
                        used.remove(c)
                if use_all_digits and layout[1][col] is None:
                    used.remove(b)
            if use_all_digits and layout[0][col] is None:
                used.remove(a)
        return None

    return search(width - 1, 0)


@functools.lru_cache(maxsize=1)
def _pandigital_solutions() -> tuple[tuple[int, int, int], ...]:
    """Enumerate valid `a + b = s` using digits 0-9 once each with `a < b` (3-digit addends, 4-digit sum)."""
    out: list[tuple[int, int, int]] = []
    # Only carry into thousands place can yield 1 as the leading sum digit for two 3-digit numbers.
    s_thousands = 1
    remaining = [0, 2, 3, 4, 5, 6, 7, 8, 9]
    for a1 in remaining:
        if a1 == 0:
            continue
        for b1 in remaining:
            if b1 == 0 or b1 <= a1:
                continue
            rem2 = [d for d in remaining if d not in (a1, b1)]
            for a2 in rem2:
                for b2 in rem2:
                    if b2 == a2:
                        continue
                    rem3 = [d for d in rem2 if d not in (a2, b2)]
                    for a3 in rem3:
                        for b3 in rem3:
                            if b3 == a3:
                                continue
                            a = a1 * 100 + a2 * 10 + a3
                            b = b1 * 100 + b2 * 10 + b3
                            s = a + b
                            if s < 1000 or s >= 2000:
                                continue
                            digits = (a1, a2, a3, b1, b2, b3, s_thousands, (s // 100) % 10, (s // 10) % 10, s % 10)
                            if len(set(digits)) == 10:
                                out.append((a, b, s))
    return tuple(out)


def check_missing_digit(
    addends: Sequence[Sequence[int | None]],
    total: Sequence[int | None],
    values: object,
    *,
    use_all_digits: bool = False,
) -> Verdict:
    """Check missing digits in reading order, accepting any valid completion."""
    parsed = parse_int_list(values)
    if parsed is None:
        return Verdict(False, 0.0, "invalid_value")
    holes = _holes(addends, total)
    if len(parsed) != len(holes):
        return Verdict(False, 0.0, "wrong_length")
    if any(d < 0 or d > 9 for d in parsed):
        return Verdict(False, 0.0, "digit_out_of_range")
    rows: list[list[int]] = [[0 if d is None else d for d in row] for row in (*addends, total)]
    for (r, c), d in zip(holes, parsed, strict=True):
        rows[r][c] = d
    if use_all_digits:
        if sorted(parsed) != list(range(10)):
            return Verdict(False, 0.0, "repeated_or_missing_digit")
        if rows[0][1] == 0 or rows[1][1] == 0 or rows[2][0] == 0:
            return Verdict(False, 0.0, "leading_zero")
    a = _digits_to_int(rows[0])
    b = _digits_to_int(rows[1])
    s = _digits_to_int(rows[2])
    if a + b == s:
        return Verdict(True, 1.0)
    # Detect adding columns modulo 10 without carrying.
    if all((da + db) % 10 == ds for da, db, ds in zip(rows[0], rows[1], rows[2], strict=True)):
        return Verdict(False, 0.0, "missing_carry")
    return Verdict(False, 0.0, "sum_mismatch")


_PLACEHOLDERS = frozenset({"width", "hidden_count"})


class MissingDigitGenerator:
    """Native generator for `strata.maths.missing_digit@1`."""

    ref = "strata.maths.missing_digit"
    version = 1

    @property
    def ParamsModel(self) -> type[BaseModel]:
        return MissingDigitParams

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
        p = cast("MissingDigitParams", params)
        if p.use_all_digits:
            a, b, s = rng.choice(_pandigital_solutions())
            if rng.randrange(2):
                a, b = b, a
            addends: list[list[int | None]] = [[0, None, None, None], [0, None, None, None]]
            total: list[int | None] = [None, None, None, None]
            full_rows = [
                [int(ch) for ch in str(a).zfill(4)],
                [int(ch) for ch in str(b).zfill(4)],
                [int(ch) for ch in str(s).zfill(4)],
            ]
            holes = _holes(addends, total)
            solution = [full_rows[r][c] for r, c in holes]
        else:
            upper = 10**p.width - 1
            a, b = 1, 1
            for _ in range(500):
                cand_a = rng.randint(1, upper - 1)
                cand_b = rng.randint(1, upper - cand_a)
                has_c = _has_carry(cand_a, cand_b)
                if p.require_carry == "always" and not has_c:
                    continue
                if p.require_carry == "never" and has_c:
                    continue
                a, b = cand_a, cand_b
                break
            s = a + b
            full_rows = [
                [int(ch) for ch in str(a).zfill(p.width)],
                [int(ch) for ch in str(b).zfill(p.width)],
                [int(ch) for ch in str(s).zfill(p.width)],
            ]
            if p.hide_rows == "first_addend":
                pool = [(0, c) for c in range(p.width)]
            elif p.hide_rows == "addends":
                pool = [(r, c) for r in (0, 1) for c in range(p.width)]
            else:
                pool = [(r, c) for r in (0, 1, 2) for c in range(p.width)]
            target_h = min(rng.randint(p.min_hidden, p.max_hidden), len(pool))
            chosen = sorted(rng.sample(pool, target_h))
            addends = [[full_rows[0][c] for c in range(p.width)], [full_rows[1][c] for c in range(p.width)]]
            total = [full_rows[2][c] for c in range(p.width)]
            masked_addends: list[list[int | None]] = [list(addends[0]), list(addends[1])]
            masked_total: list[int | None] = list(total)
            for r, c in chosen:
                if r < 2:
                    masked_addends[r][c] = None
                else:
                    masked_total[c] = None
            addends = masked_addends
            total = masked_total
            holes = chosen
            solution = [full_rows[r][c] for r, c in holes]
        fmt = {"width": p.width, "hidden_count": len(holes)}
        default_prompt = (
            "Use each digit 0 to 9 once to complete the column addition (no leading zeros)."
            if p.use_all_digits
            else "Fill in the missing digits to make the column addition true."
        )
        prompt = format_text(wording.prompt, default_prompt, fmt)
        say = format_text(wording.say, prompt, fmt)
        return BuiltRound(
            prompt=prompt,
            say=say,
            answer=",".join(str(d) for d in solution),
            stimulus={
                "kind": "missing_digit",
                "addends": addends,
                "total": total,
                "use_all_digits": p.use_all_digits,
            },
            key={
                "addends": addends,
                "total": total,
                "use_all_digits": p.use_all_digits,
                "holes": [[r, c] for r, c in holes],
                "solution": solution,
            },
        )

    def check(self, key: Mapping[str, Any], response: Mapping[str, Any]) -> Verdict:
        return check_missing_digit(
            cast("Sequence[Sequence[int | None]]", key["addends"]),
            cast("Sequence[int | None]", key["total"]),
            response.get("values"),
            use_all_digits=bool(key.get("use_all_digits", False)),
        )

    def sample_responses(self, built: BuiltRound, key: Mapping[str, Any]) -> SampleResponses:
        del built
        sol = list(cast("Sequence[int]", key["solution"]))
        use_all = bool(key.get("use_all_digits", False))
        traps: list[TrapResponse] = []
        if use_all:
            dup = [sol[0], sol[0], *sol[2:]]
            traps.append(TrapResponse(response={"values": dup}, misconception="repeated_or_missing_digit"))
            # Put 0 in the first addend's hundreds slot (hole 0) to trigger leading_zero.
            zero_idx = sol.index(0)
            bad_zero = list(sol)
            bad_zero[0], bad_zero[zero_idx] = bad_zero[zero_idx], bad_zero[0]
            traps.append(TrapResponse(response={"values": bad_zero}, misconception="leading_zero"))
        else:
            addends = cast("Sequence[Sequence[int | None]]", key["addends"])
            total = cast("Sequence[int | None]", key["total"])
            holes = cast("Sequence[Sequence[int]]", key["holes"])
            wrong = [(sol[0] + 1) % 10, *sol[1:]]
            # Avoid accidentally matching the column-wise mod-10 missing_carry check; shifting by +2 guarantees mismatch.
            trial: list[list[int]] = [[0 if d is None else d for d in row] for row in (*addends, total)]
            for (r, c), d in zip(holes, wrong, strict=True):
                trial[r][c] = d
            if all((da + db) % 10 == ds for da, db, ds in zip(trial[0], trial[1], trial[2], strict=True)):
                wrong = [(sol[0] + 2) % 10, *sol[1:]]
            traps.append(TrapResponse(response={"values": wrong}, misconception="sum_mismatch"))
        return SampleResponses(
            valid=({"values": sol},),
            invalid=({"values": sol[:-1]}, {"values": [10, *sol[1:]]}),
            traps=tuple(traps),
        )

    def verify_round(self, built: BuiltRound, key: Mapping[str, Any]) -> list[str]:
        issues: list[str] = []
        addends = cast("Sequence[Sequence[int | None]]", key["addends"])
        total = cast("Sequence[int | None]", key["total"])
        use_all = bool(key.get("use_all_digits", False))
        sol = list(cast("Sequence[int]", key["solution"]))
        verdict = check_missing_digit(addends, total, sol, use_all_digits=use_all)
        if not verdict.correct:
            issues.append(f"Stored solution failed check_missing_digit: {verdict.reason}.")
        if "solution" in built.stimulus:
            issues.append("Stimulus must not leak solution.")
        return issues
