"""Reusable number pyramid generator and unique-solvability `Verdict` checker (`strata.maths.number_pyramid@1`).

Matches the `number-pyramid` exercise family: each brick equals the sum of the two bricks directly beneath it.
Cells are hidden only when iterative forward sums and inverse differences uniquely recover every brick."""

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
    "NumberPyramidGenerator",
    "NumberPyramidParams",
    "build_pyramid",
    "check_pyramid",
    "solve_pyramid",
]

Coord = tuple[int, int]


class NumberPyramidParams(PooledParams):
    model_config = ConfigDict(extra="forbid", frozen=True)

    height: int = Field(default=3, ge=2, le=6)
    min_base: int = Field(default=0, ge=-50, le=100)
    max_base: int = Field(default=10, ge=-50, le=100)
    hide_mode: Literal["upper_only", "one_child", "mixed"] = "upper_only"
    allow_negative: bool = False

    @model_validator(mode="after")
    def _check_bounds(self) -> NumberPyramidParams:
        if self.min_base > self.max_base:
            raise ValueError(f"min_base ({self.min_base}) must be <= max_base ({self.max_base}).")
        if not self.allow_negative and self.min_base < 0:
            raise ValueError("min_base must be >= 0 unless allow_negative=True.")
        return self


def build_pyramid(base: Sequence[int]) -> list[list[int]]:
    """Build rows top-to-bottom where row `r` has `r + 1` bricks and each brick sums the two below it."""
    if len(base) < 2:
        raise ValueError("a pyramid needs a base of at least 2 values")
    rows: list[list[int]] = [list(base)]
    while len(rows[0]) > 1:
        below = rows[0]
        rows.insert(0, [below[i] + below[i + 1] for i in range(len(below) - 1)])
    return rows


def solve_pyramid(puzzle: Sequence[Sequence[int | None]]) -> list[list[int]] | None:
    """Recover all bricks by repeated forward sums and inverse differences; return None if ambiguous or inconsistent."""
    height = len(puzzle)
    if height < 2:
        return None
    grid: list[list[int | None]] = [list(row) for row in puzzle]
    for r, row in enumerate(grid):
        if len(row) != r + 1:
            return None
    changed = True
    while changed:
        changed = False
        for r in range(height - 1):
            for c in range(r + 1):
                top = grid[r][c]
                left = grid[r + 1][c]
                right = grid[r + 1][c + 1]
                if top is not None and left is not None and right is not None:
                    if top != left + right:
                        return None
                elif top is None and left is not None and right is not None:
                    grid[r][c] = left + right
                    changed = True
                elif left is None and top is not None and right is not None:
                    grid[r + 1][c] = top - right
                    changed = True
                elif right is None and top is not None and left is not None:
                    grid[r + 1][c + 1] = top - left
                    changed = True
    if any(cell is None for row in grid for cell in row):
        return None
    return [[cast("int", cell) for cell in row] for row in grid]


def _pick_hidden(full: list[list[int]], hide_mode: str, rng: random.Random) -> list[Coord]:
    height = len(full)
    all_coords = [(r, c) for r in range(height) for c in range(r + 1)]
    if hide_mode == "upper_only":
        return [(r, c) for r, c in all_coords if r < height - 1]

    def solvable_without(hidden_set: set[Coord]) -> bool:
        puzzle: list[list[int | None]] = [
            [None if (r, c) in hidden_set else full[r][c] for c in range(r + 1)] for r in range(height)
        ]
        return solve_pyramid(puzzle) == full

    hidden: set[Coord] = set()
    if hide_mode == "one_child":
        # Hide one base brick plus the apex (or upper bricks) so inverse subtraction is always exercised.
        base_col = rng.randrange(height)
        hidden.add((height - 1, base_col))
        candidates = [(r, c) for r, c in all_coords if r < height - 1]
        rng.shuffle(candidates)
        for coord in candidates:
            trial = hidden | {coord}
            if len(trial) <= height and solvable_without(trial):
                hidden = trial
    else:
        # Mixed mode: start with one hidden base brick and keep adding cells while propagation stays unique.
        base_col = rng.randrange(height)
        hidden.add((height - 1, base_col))
        candidates = [coord for coord in all_coords if coord != (height - 1, base_col)]
        rng.shuffle(candidates)
        for coord in candidates:
            if solvable_without(hidden | {coord}):
                hidden.add(coord)
    return sorted(hidden)


def check_pyramid(
    puzzle: Sequence[Sequence[int | None]],
    hidden: Sequence[Coord],
    values: object,
    *,
    allow_negative: bool = False,
    submitted_grid: object = None,
) -> Verdict:
    """Check hidden brick values (in top-to-bottom, left-to-right order) against the pyramid sum invariant."""
    height = len(puzzle)
    if submitted_grid is not None:
        if not isinstance(submitted_grid, Sequence) or isinstance(submitted_grid, (str, bytes)):
            return Verdict(False, 0.0, "invalid_value")
        grid_seq = cast("Sequence[object]", submitted_grid)
        if len(grid_seq) != height:
            return Verdict(False, 0.0, "wrong_length")
        for r, row in enumerate(grid_seq):
            parsed_row = parse_int_list(row)
            if parsed_row is None:
                return Verdict(False, 0.0, "invalid_value")
            if len(parsed_row) != r + 1:
                return Verdict(False, 0.0, "wrong_length")
            for c, val in enumerate(parsed_row):
                given = puzzle[r][c]
                if given is not None and val != given:
                    return Verdict(False, 0.0, "given_changed")
    parsed = parse_int_list(values)
    if parsed is None:
        return Verdict(False, 0.0, "invalid_value")
    if len(parsed) != len(hidden):
        return Verdict(False, 0.0, "wrong_length")
    if not allow_negative and any(v < 0 for v in parsed):
        return Verdict(False, 0.0, "invalid_value")

    grid: list[list[int | None]] = [list(row) for row in puzzle]
    for (r, c), val in zip(hidden, parsed, strict=True):
        if grid[r][c] is not None:
            return Verdict(False, 0.0, "given_changed")
        grid[r][c] = val

    total_tris = 0
    good_tris = 0
    for r in range(height - 1):
        for c in range(r + 1):
            total_tris += 1
            top = grid[r][c]
            left = grid[r + 1][c]
            right = grid[r + 1][c + 1]
            if top is not None and left is not None and right is not None and top == left + right:
                good_tris += 1
    if good_tris == total_tris:
        return Verdict(True, 1.0)
    return Verdict(False, good_tris / total_tris if total_tris else 0.0, "sum_mismatch")


_DEFAULT_PROMPT = "Fill in the missing numbers. Each brick is the sum of the two bricks below it."
_DEFAULT_PLACEHOLDERS = frozenset({"height", "hidden_count"})


class NumberPyramidGenerator:
    """Native generator for `strata.maths.number_pyramid@1`."""

    ref = "strata.maths.number_pyramid"
    version = 1

    @property
    def ParamsModel(self) -> type[BaseModel]:
        return NumberPyramidParams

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
        return _DEFAULT_PLACEHOLDERS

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
        p = cast("NumberPyramidParams", params)
        base = [rng.randint(p.min_base, p.max_base) for _ in range(p.height)]
        full = build_pyramid(base)
        hidden = _pick_hidden(full, p.hide_mode, rng)
        hidden_set = set(hidden)
        puzzle: list[list[int | None]] = [
            [None if (r, c) in hidden_set else full[r][c] for c in range(r + 1)] for r in range(p.height)
        ]
        solution = [full[r][c] for r, c in hidden]
        prompt = format_text(
            wording.prompt,
            _DEFAULT_PROMPT,
            {"height": p.height, "hidden_count": len(hidden)},
        )
        say = format_text(
            wording.say,
            prompt,
            {"height": p.height, "hidden_count": len(hidden)},
        )
        return BuiltRound(
            prompt=prompt,
            say=say,
            answer=",".join(str(v) for v in solution),
            stimulus={
                "kind": "number_pyramid",
                "rows": puzzle,
                "hidden": [[r, c] for r, c in hidden],
            },
            key={
                "puzzle": puzzle,
                "hidden": [[r, c] for r, c in hidden],
                "solution": solution,
                "allow_negative": p.allow_negative,
            },
        )

    def check(self, key: Mapping[str, Any], response: Mapping[str, Any]) -> Verdict:
        puzzle = cast("list[list[int | None]]", key["puzzle"])
        hidden = [(int(pair[0]), int(pair[1])) for pair in cast("Sequence[Sequence[int]]", key["hidden"])]
        return check_pyramid(
            puzzle,
            hidden,
            response.get("values"),
            allow_negative=bool(key.get("allow_negative", False)),
            submitted_grid=response.get("grid"),
        )

    def sample_responses(self, built: BuiltRound, key: Mapping[str, Any]) -> SampleResponses:
        del built
        sol = list(cast("Sequence[int]", key["solution"]))
        wrong = [sol[0] + 1, *sol[1:]]
        traps: list[TrapResponse] = [
            TrapResponse(response={"values": wrong}, misconception="sum_mismatch"),
        ]
        # Build a given_changed trap whenever the puzzle contains at least one given brick.
        puzzle = cast("list[list[int | None]]", key["puzzle"])
        bad_grid = [[0 if cell is None else cell for cell in row] for row in puzzle]
        given_pos = next(
            ((r, c) for r, row in enumerate(puzzle) for c, cell in enumerate(row) if cell is not None),
            None,
        )
        if given_pos is not None:
            gr, gc = given_pos
            bad_grid[gr][gc] = (puzzle[gr][gc] or 0) + 1
            traps.append(TrapResponse(response={"values": sol, "grid": bad_grid}, misconception="given_changed"))
        return SampleResponses(
            valid=({"values": sol},),
            invalid=({"values": sol[:-1]}, {"values": "bad"}),
            traps=tuple(traps),
        )

    def verify_round(self, built: BuiltRound, key: Mapping[str, Any]) -> list[str]:
        issues: list[str] = []
        puzzle = cast("list[list[int | None]]", key["puzzle"])
        hidden = cast("list[list[int]]", key["hidden"])
        sol = cast("list[int]", key["solution"])
        if not hidden:
            issues.append("Pyramid has no hidden bricks.")
        solved = solve_pyramid(puzzle)
        if solved is None:
            issues.append("Pyramid is not uniquely solvable by forward sums and inverse differences.")
        else:
            recovered = [solved[r][c] for r, c in hidden]
            if recovered != sol:
                issues.append(f"Solver recovered {recovered}, expected {sol}.")
        if "solution" in built.stimulus or "key" in built.stimulus:
            issues.append("Stimulus must not leak solution.")
        return issues
