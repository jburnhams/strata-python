"""Reusable branching operation arrows generator and `Verdict` checker (`strata.maths.branching_arrows@1`).

Matches the `branching-arrows` exercise family: apply independent exact integer operations from one shared starting
value and check hidden branch results in branch order."""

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
    "BranchingArrowsGenerator",
    "BranchingArrowsParams",
    "apply_branch_op",
    "check_branching_arrows",
]

BranchOp = Literal["+", "-", "*", "/"]


class BranchingArrowsParams(PooledParams):
    model_config = ConfigDict(extra="forbid", frozen=True)

    min_start: int = Field(default=12, ge=0, le=500)
    max_start: int = Field(default=100, ge=1, le=500)
    min_branches: int = Field(default=3, ge=2, le=8)
    max_branches: int = Field(default=5, ge=2, le=8)
    operations: tuple[BranchOp, ...] = ("+", "-", "*", "/")
    max_add_sub: int = Field(default=40, ge=1, le=200)
    max_mul_div: int = Field(default=9, ge=2, le=20)
    hide_mode: Literal["all", "some", "one"] = "some"

    @model_validator(mode="after")
    def _check_bounds(self) -> BranchingArrowsParams:
        if not self.operations:
            raise ValueError("operations must not be empty.")
        if self.min_start > self.max_start:
            raise ValueError(f"min_start ({self.min_start}) must be <= max_start ({self.max_start}).")
        if self.min_branches > self.max_branches:
            raise ValueError(f"min_branches ({self.min_branches}) must be <= max_branches ({self.max_branches}).")
        if self.operations == ("/",):
            lo = max(self.min_start, 2)
            if self.max_start < 2 or not any(
                s % d == 0 for s in range(lo, self.max_start + 1) for d in range(2, self.max_mul_div + 1)
            ):
                raise ValueError(
                    f"Division-only branches require a start in [{lo}, {self.max_start}] divisible by 2..{self.max_mul_div}."
                )
        return self


def apply_branch_op(value: int, op: str, operand: int) -> int | None:
    """Apply an exact non-negative integer branch operation; return None when invalid or inexact."""
    if op == "+":
        return value + operand
    if op == "-":
        return value - operand if value >= operand else None
    if op == "*":
        return value * operand
    if op == "/":
        if operand > 0 and value % operand == 0:
            return value // operand
        return None
    raise ValueError(f"Unknown operator: {op!r}.")


def _chained_results(start: int, branches: Sequence[Mapping[str, Any]]) -> list[int] | None:
    """Simulate the common misconception of chaining arrows sequentially instead of restarting from `start`."""
    cur = start
    out: list[int] = []
    for br in branches:
        nxt = apply_branch_op(cur, str(br["op"]), int(br["operand"]))
        if nxt is None:
            return None
        cur = nxt
        out.append(cur)
    return out


def check_branching_arrows(
    start: int,
    branches: Sequence[Mapping[str, Any]],
    hidden_indices: Sequence[int],
    values: object,
) -> Verdict:
    """Check hidden branch results in branch order against independent calculations from `start`."""
    parsed = parse_int_list(values)
    if parsed is None:
        return Verdict(False, 0.0, "invalid_value")
    if len(parsed) != len(hidden_indices):
        return Verdict(False, 0.0, "wrong_length")
    if not hidden_indices:
        return Verdict(False, 0.0, "invalid_value")
    expected_all: list[int] = []
    for br in branches:
        res = apply_branch_op(start, str(br["op"]), int(br["operand"]))
        if res is None:
            return Verdict(False, 0.0, "invalid_value")
        expected_all.append(res)
    expected = [expected_all[i] for i in hidden_indices]
    if parsed == expected:
        return Verdict(True, 1.0)
    good = sum(1 for got, want in zip(parsed, expected, strict=True) if got == want)
    score = good / len(expected)
    chained = _chained_results(start, branches)
    if chained is not None and parsed == [chained[i] for i in hidden_indices]:
        return Verdict(False, score, "chained_instead_of_branched")
    return Verdict(False, score, "wrong_value")


def _every_arrow(p: BranchingArrowsParams, start: int) -> list[tuple[str, int]]:
    """All the arrows these params allow from `start`."""
    arrows: list[tuple[str, int]] = []
    if "+" in p.operations:
        arrows += [("+", n) for n in range(1, p.max_add_sub + 1)]
    if "-" in p.operations:
        arrows += [("-", n) for n in range(1, min(p.max_add_sub, start) + 1)]
    if "*" in p.operations:
        arrows += [("*", n) for n in range(2, p.max_mul_div + 1)]
    if "/" in p.operations:
        arrows += [("/", n) for n in range(2, p.max_mul_div + 1) if start % n == 0]
    return arrows


_PLACEHOLDERS = frozenset({"start", "branch_count", "hidden_count"})


class BranchingArrowsGenerator:
    """Native generator for `strata.maths.branching_arrows@1`."""

    ref = "strata.maths.branching_arrows"
    version = 1

    @property
    def ParamsModel(self) -> type[BaseModel]:
        return BranchingArrowsParams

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
        p = cast("BranchingArrowsParams", params)
        lo = p.min_start
        if p.operations == ("-",):
            lo = max(lo, 1)
            start = rng.randint(lo, p.max_start)
        elif p.operations == ("/",):
            lo = max(lo, 2)
            divisible_starts = [
                s for s in range(lo, p.max_start + 1) if any(s % d == 0 for d in range(2, p.max_mul_div + 1))
            ]
            start = rng.choice(divisible_starts)
        else:
            start = rng.randint(lo, p.max_start)
        branch_count = rng.randint(p.min_branches, p.max_branches)
        branches: list[dict[str, Any]] = []
        results: list[int] = []
        for _ in range(branch_count):
            candidates: list[tuple[str, int]] = []
            if "+" in p.operations:
                candidates.append(("+", rng.randint(1, p.max_add_sub)))
            if "-" in p.operations and start >= 1:
                candidates.append(("-", rng.randint(1, min(p.max_add_sub, start))))
            if "*" in p.operations:
                candidates.append(("*", rng.randint(2, p.max_mul_div)))
            if "/" in p.operations:
                divisors = [d for d in range(2, p.max_mul_div + 1) if start % d == 0]
                if divisors:
                    candidates.append(("/", rng.choice(divisors)))
            if not candidates:
                raise RuntimeError(f"No valid branch operation exists for start={start} and operations={p.operations}.")
            # Two arrows the same would print one's answer beside the other's gap, so one is repeated only when the
            # params and the start leave no other to draw.
            used = {(b["op"], b["operand"]) for b in branches}
            fresh = [c for c in candidates if c not in used] or [c for c in _every_arrow(p, start) if c not in used]
            op, operand = rng.choice(fresh or candidates)
            val = apply_branch_op(start, op, operand)
            if val is None:
                raise RuntimeError(f"Generated invalid branch {(op, operand)!r} for start={start}.")
            branches.append({"op": op, "operand": operand})
            results.append(val)
        if p.hide_mode == "all":
            hidden = list(range(branch_count))
        elif p.hide_mode == "one":
            hidden = [rng.randrange(branch_count)]
        else:
            hidden = sorted(rng.sample(range(branch_count), rng.randint(1, branch_count)))
        hidden_set = set(hidden)
        display_branches = [
            {"op": br["op"], "operand": br["operand"], "result": None if i in hidden_set else results[i]}
            for i, br in enumerate(branches)
        ]
        solution = [results[i] for i in hidden]
        fmt = {"start": start, "branch_count": branch_count, "hidden_count": len(hidden)}
        prompt = format_text(
            wording.prompt,
            "Every arrow starts at {start}. Fill in the missing branch results.",
            fmt,
        )
        say = format_text(wording.say, prompt, fmt)
        return BuiltRound(
            prompt=prompt,
            say=say,
            answer=",".join(str(v) for v in solution),
            stimulus={
                "kind": "branching_arrows",
                "start": start,
                "branches": display_branches,
                "hidden_indices": hidden,
            },
            key={
                "start": start,
                "branches": branches,
                "hidden_indices": hidden,
                "results": results,
                "solution": solution,
            },
        )

    def check(self, key: Mapping[str, Any], response: Mapping[str, Any]) -> Verdict:
        return check_branching_arrows(
            int(key["start"]),
            cast("Sequence[Mapping[str, Any]]", key["branches"]),
            cast("Sequence[int]", key["hidden_indices"]),
            response.get("values"),
        )

    def sample_responses(self, built: BuiltRound, key: Mapping[str, Any]) -> SampleResponses:
        del built
        start = int(key["start"])
        branches = cast("Sequence[Mapping[str, Any]]", key["branches"])
        hidden = cast("Sequence[int]", key["hidden_indices"])
        sol = list(cast("Sequence[int]", key["solution"]))
        traps: list[TrapResponse] = []
        chained = _chained_results(start, branches)
        chained_hidden = [chained[i] for i in hidden] if chained is not None else None
        if chained_hidden is not None and chained_hidden != sol:
            traps.append(TrapResponse(response={"values": chained_hidden}, misconception="chained_instead_of_branched"))
        wrong = [sol[0] + 1, *sol[1:]]
        if wrong != chained_hidden:
            traps.append(TrapResponse(response={"values": wrong}, misconception="wrong_value"))
        else:
            traps.append(TrapResponse(response={"values": [sol[0] + 2, *sol[1:]]}, misconception="wrong_value"))
        return SampleResponses(
            valid=({"values": sol},),
            invalid=({"values": sol[:-1]}, {"values": "bad"}),
            traps=tuple(traps),
        )

    def verify_round(self, built: BuiltRound, key: Mapping[str, Any]) -> list[str]:
        issues: list[str] = []
        start = int(key["start"])
        branches = cast("Sequence[Mapping[str, Any]]", key["branches"])
        hidden = list(cast("Sequence[int]", key["hidden_indices"]))
        results = list(cast("Sequence[int]", key["results"]))
        recomputed: list[int] = []
        for br in branches:
            val = apply_branch_op(start, str(br["op"]), int(br["operand"]))
            if val is None:
                issues.append(f"Branch {br} is not exact for start={start}.")
            else:
                recomputed.append(val)
        if recomputed != results:
            issues.append("Stored branch results do not match recomputed values.")
        if hidden != sorted(set(hidden)) or not hidden:
            issues.append("hidden_indices must be non-empty, unique, and sorted.")
        if "results" in built.stimulus or "solution" in built.stimulus:
            issues.append("Stimulus must not leak branch results.")
        return issues
