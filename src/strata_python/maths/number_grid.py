"""Reusable number grid generator and `Verdict` checker (`strata.maths.number_grid@1`).

Matches the `number-grid` exercise family: lay an arithmetic progression across rows with a stated signed step, leave
at least one given and one gap, and check missing cells in ascending row-major index order."""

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
    "NumberGridGenerator",
    "NumberGridParams",
    "build_number_grid",
    "check_number_grid",
]


class NumberGridParams(PooledParams):
    model_config = ConfigDict(extra="forbid", frozen=True)

    rows: int = Field(default=3, ge=1, le=10)
    columns: int = Field(default=5, ge=2, le=10)
    steps: tuple[int, ...] = (1, 2, 5, 10)
    min_start: int = Field(default=0, ge=-200, le=500)
    max_start: int = Field(default=50, ge=-200, le=500)
    min_hidden: int = Field(default=1, ge=1, le=50)
    max_hidden: int = Field(default=4, ge=1, le=50)
    hide_mode: Literal["scattered", "row", "column", "adjacent"] = "scattered"
    allow_negative: bool = False

    @model_validator(mode="after")
    def _check_bounds(self) -> NumberGridParams:
        total = self.rows * self.columns
        if not self.steps or any(s == 0 for s in self.steps):
            raise ValueError("steps must be non-empty non-zero integers.")
        if self.min_start > self.max_start:
            raise ValueError(f"min_start ({self.min_start}) must be <= max_start ({self.max_start}).")
        if self.min_hidden > self.max_hidden:
            raise ValueError(f"min_hidden ({self.min_hidden}) must be <= max_hidden ({self.max_hidden}).")
        if self.min_hidden >= total:
            raise ValueError(f"min_hidden ({self.min_hidden}) must leave at least one given cell (total={total}).")
        if not self.allow_negative:
            if self.min_start < 0:
                raise ValueError("min_start must be >= 0 unless allow_negative=True.")
            if not any(_valid_start_range(self.min_start, self.max_start, s, total) is not None for s in self.steps):
                raise ValueError("No step allows non-negative grid values within [min_start, max_start].")
        return self


def _valid_start_range(min_start: int, max_start: int, step: int, total: int) -> tuple[int, int] | None:
    lo = min_start
    if step < 0:
        lo = max(lo, -step * (total - 1))
    return (lo, max_start) if lo <= max_start else None


def build_number_grid(rows: int, columns: int, start: int, step: int) -> list[list[int]]:
    """Build a `rows` by `columns` arithmetic progression grid in row-major order."""
    if rows < 1 or columns < 2 or step == 0:
        raise ValueError("Grid needs rows >= 1, columns >= 2, and non-zero step.")
    return [[start + (r * columns + c) * step for c in range(columns)] for r in range(rows)]


def _pick_hidden(rows: int, columns: int, count: int, hide_mode: str, rng: random.Random) -> list[int]:
    total = rows * columns
    target = min(count, total - 1)
    if hide_mode == "row" and rows >= 1:
        r = rng.randrange(rows)
        row_indices = [r * columns + c for c in range(columns)]
        if len(row_indices) <= target:
            chosen = set(row_indices[: max(1, min(len(row_indices), total - 1))])
            extras = [i for i in range(total) if i not in chosen]
            rng.shuffle(extras)
            chosen.update(extras[: target - len(chosen)])
            return sorted(chosen)
        return sorted(rng.sample(row_indices, target))
    if hide_mode == "column":
        c = rng.randrange(columns)
        col_indices = [r * columns + c for r in range(rows)]
        if len(col_indices) <= target:
            chosen = set(col_indices[: max(1, min(len(col_indices), total - 1))])
            extras = [i for i in range(total) if i not in chosen]
            rng.shuffle(extras)
            chosen.update(extras[: target - len(chosen)])
            return sorted(chosen)
        return sorted(rng.sample(col_indices, target))
    if hide_mode == "adjacent":
        start_idx = rng.randint(0, total - target)
        return list(range(start_idx, start_idx + target))
    return sorted(rng.sample(range(total), target))


def check_number_grid(
    flat_expected: Sequence[int],
    hidden: Sequence[int],
    step: int,
    values: object,
) -> Verdict:
    """Check missing grid cells in ascending row-major index order."""
    parsed = parse_int_list(values)
    if parsed is None:
        return Verdict(False, 0.0, "invalid_value")
    if len(parsed) != len(hidden):
        return Verdict(False, 0.0, "wrong_length")
    if not hidden:
        return Verdict(False, 0.0, "invalid_value")
    good = 0
    reason: str | None = None
    for idx, got in zip(hidden, parsed, strict=True):
        want = flat_expected[idx]
        if got == want:
            good += 1
            continue
        if reason is None:
            if got == want - 2 * step:
                reason = "reversed_step"
            elif got in (want + step, want - step):
                reason = "off_by_one_step"
            elif abs(step) > 1 and idx > 0 and got == flat_expected[idx - 1] + (1 if step > 0 else -1):
                reason = "counted_by_one"
            else:
                reason = "grid_mismatch"
    if good == len(hidden):
        return Verdict(True, 1.0)
    return Verdict(False, good / len(hidden), reason)


_PLACEHOLDERS = frozenset({"rows", "columns", "step", "hidden_count"})


class NumberGridGenerator:
    """Native generator for `strata.maths.number_grid@1`."""

    ref = "strata.maths.number_grid"
    version = 1

    @property
    def ParamsModel(self) -> type[BaseModel]:
        return NumberGridParams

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
        p = cast("NumberGridParams", params)
        total = p.rows * p.columns
        valid_steps: list[tuple[int, int, int]] = []
        for s in p.steps:
            bounds = (
                (p.min_start, p.max_start)
                if p.allow_negative
                else _valid_start_range(p.min_start, p.max_start, s, total)
            )
            if bounds is not None:
                valid_steps.append((s, bounds[0], bounds[1]))
        grid_step, lo, hi = rng.choice(valid_steps)
        start = rng.randint(lo, hi)
        full = build_number_grid(p.rows, p.columns, start, grid_step)
        flat = [cell for row in full for cell in row]
        max_h = min(p.max_hidden, total - 1)
        count = rng.randint(p.min_hidden, max_h)
        hidden = _pick_hidden(p.rows, p.columns, count, p.hide_mode, rng)
        hidden_set = set(hidden)
        puzzle: list[list[int | None]] = [
            [None if (r * p.columns + c) in hidden_set else full[r][c] for c in range(p.columns)] for r in range(p.rows)
        ]
        solution = [flat[i] for i in hidden]
        step_label = f"+{grid_step}" if grid_step > 0 else str(grid_step)
        fmt = {"rows": p.rows, "columns": p.columns, "step": step_label, "hidden_count": len(hidden)}
        prompt = format_text(wording.prompt, "Complete the number grid. Each step across is {step}.", fmt)
        say = format_text(wording.say, prompt, fmt)
        return BuiltRound(
            prompt=prompt,
            say=say,
            answer=",".join(str(v) for v in solution),
            stimulus={
                "kind": "number_grid",
                "rows": puzzle,
                "hidden": hidden,
                "step": grid_step,
            },
            key={
                "rows": p.rows,
                "columns": p.columns,
                "start": start,
                "step": grid_step,
                "hidden": hidden,
                "flat_expected": flat,
                "solution": solution,
            },
        )

    def check(self, key: Mapping[str, Any], response: Mapping[str, Any]) -> Verdict:
        return check_number_grid(
            cast("Sequence[int]", key["flat_expected"]),
            cast("Sequence[int]", key["hidden"]),
            int(key["step"]),
            response.get("values"),
        )

    def sample_responses(self, built: BuiltRound, key: Mapping[str, Any]) -> SampleResponses:
        del built
        sol = list(cast("Sequence[int]", key["solution"]))
        step = int(key["step"])
        traps = [
            TrapResponse(response={"values": [sol[0] - 2 * step, *sol[1:]]}, misconception="reversed_step"),
            TrapResponse(response={"values": [sol[0] + step, *sol[1:]]}, misconception="off_by_one_step"),
        ]
        return SampleResponses(
            valid=({"values": sol},),
            invalid=({"values": sol[:-1]}, {"values": "bad"}),
            traps=tuple(traps),
        )

    def verify_round(self, built: BuiltRound, key: Mapping[str, Any]) -> list[str]:
        issues: list[str] = []
        rows = int(key["rows"])
        cols = int(key["columns"])
        start = int(key["start"])
        step = int(key["step"])
        flat = list(cast("Sequence[int]", key["flat_expected"]))
        hidden = list(cast("Sequence[int]", key["hidden"]))
        expected = [start + i * step for i in range(rows * cols)]
        if flat != expected:
            issues.append("Grid values do not match start + index * step.")
        if not hidden or len(hidden) >= rows * cols:
            issues.append("Grid must contain at least one hidden cell and at least one given cell.")
        if hidden != sorted(set(hidden)):
            issues.append("Hidden indices must be strictly ascending and unique.")
        if "solution" in built.stimulus or "flat_expected" in built.stimulus:
            issues.append("Stimulus must not leak solution.")
        return issues
