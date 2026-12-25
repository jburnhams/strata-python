"""Reusable operation chain generator and `Verdict` checker (`strata.maths.operation_chain@1`).

Matches the `operation-chain` exercise family: apply an ordered list of exact integer operations to a starting value;
when the start is hidden, every step is strictly reversible."""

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

__all__ = ["OperationChainGenerator", "OperationChainParams", "check_operation_chain", "run_chain"]

ChainOp = Literal["+", "-", "*", "/"]


def _reachable_chain(
    start_values: range,
    operations: tuple[ChainOp, ...],
    max_operand: int,
    steps_left: int,
) -> list[int]:
    """Return every start value in `start_values` that has at least one exact chain of length `steps_left`."""
    memo: dict[tuple[int, int], bool] = {}

    def can_finish(cur: int, left: int) -> bool:
        if left == 0:
            return True
        key = (cur, left)
        if key in memo:
            return memo[key]
        if "-" in operations and cur > 1:
            for d in range(1, min(max_operand, cur) + 1):
                if can_finish(cur - d, left - 1):
                    memo[key] = True
                    return True
        if "/" in operations:
            for d in range(2, min(max_operand, cur) + 1):
                if cur % d == 0 and can_finish(cur // d, left - 1):
                    memo[key] = True
                    return True
        memo[key] = False
        return False

    return [s for s in start_values if can_finish(s, steps_left)]


class OperationChainParams(PooledParams):
    model_config = ConfigDict(extra="forbid", frozen=True)

    chain_length: int = Field(default=2, ge=2, le=4)
    operations: tuple[ChainOp, ...] = ("+", "-")
    min_start: int = Field(default=2, ge=1, le=50)
    max_start: int = Field(default=20, ge=1, le=100)
    max_operand: int = Field(default=9, ge=2, le=20)
    hide_mode: Literal["end", "intermediates", "start", "mixed"] = "end"

    @model_validator(mode="after")
    def _check_bounds(self) -> OperationChainParams:
        if not self.operations:
            raise ValueError("operations must not be empty.")
        if self.min_start > self.max_start:
            raise ValueError(f"min_start ({self.min_start}) must be <= max_start ({self.max_start}).")
        if (
            "+" not in self.operations
            and "*" not in self.operations
            and not _reachable_chain(
                range(self.min_start, self.max_start + 1),
                self.operations,
                self.max_operand,
                self.chain_length,
            )
        ):
            raise ValueError(
                f"No valid chain of length {self.chain_length} exists for operations={self.operations} "
                f"with start in [{self.min_start}, {self.max_start}] and max_operand={self.max_operand}."
            )
        return self


def _apply(val: int, op: str, operand: int) -> int:
    if op == "+":
        return val + operand
    if op == "-":
        return val - operand
    if op == "*":
        return val * operand
    return val // operand


def _invert(val: int, op: str, operand: int) -> int:
    if op == "+":
        return val - operand
    if op == "-":
        return val + operand
    if op == "*":
        return val // operand
    return val * operand


def run_chain(start: int, ops: Sequence[tuple[str, int]]) -> list[int]:
    """Return every node value along the chain `[start, after_op0, ...]`."""
    nodes = [start]
    cur = start
    for op, operand in ops:
        cur = _apply(cur, op, operand)
        nodes.append(cur)
    return nodes


def check_operation_chain(
    expected: Sequence[int],
    ops: Sequence[tuple[str, int]],
    final_value: int | None,
    hidden_indices: Sequence[int],
    values: object,
) -> Verdict:
    """Compare submitted hidden node values in chain order."""
    parsed = parse_int_list(values)
    if parsed is None:
        return Verdict(False, 0.0, "invalid_value")
    if len(parsed) != len(expected):
        return Verdict(False, 0.0, "wrong_length")
    good = sum(1 for got, exp in zip(parsed, expected, strict=True) if got == exp)
    if good == len(expected):
        return Verdict(True, 1.0)
    score = good / len(expected)
    # Catch the forward-instead-of-inverse trap when the starting node is hidden.
    if 0 in hidden_indices and final_value is not None:
        forward_mistake = run_chain(final_value, ops)[-1]
        if parsed[hidden_indices.index(0)] == forward_mistake and forward_mistake != expected[0]:
            return Verdict(False, score, "order_error")
    for got, exp in zip(parsed, expected, strict=True):
        if got != exp and abs(got - exp) == 1:
            return Verdict(False, score, "off_by_one")
    return Verdict(False, score)


def _sample_chain(p: OperationChainParams, rng: random.Random) -> tuple[list[int], list[tuple[ChainOp, int]]]:
    starts = (
        list(range(p.min_start, p.max_start + 1))
        if ("+" in p.operations or "*" in p.operations)
        else _reachable_chain(range(p.min_start, p.max_start + 1), p.operations, p.max_operand, p.chain_length)
    )
    for _ in range(200):
        cur = rng.choice(starts)
        nodes = [cur]
        ops: list[tuple[ChainOp, int]] = []
        ok = True
        for _ in range(p.chain_length):
            divisors = [d for d in range(2, min(p.max_operand, cur) + 1) if cur % d == 0]
            allowed_ops: list[ChainOp] = []
            for cand in p.operations:
                if cand == "-" and cur <= 1:
                    continue
                if cand == "/" and not divisors:
                    continue
                allowed_ops.append(cand)
            if not allowed_ops:
                ok = False
                break
            op = rng.choice(allowed_ops)
            if op == "+":
                operand = rng.randint(1, p.max_operand)
                nxt = cur + operand
            elif op == "-":
                operand = rng.randint(1, min(p.max_operand, cur))
                nxt = cur - operand
            elif op == "*":
                operand = rng.randint(2, min(p.max_operand, 6))
                nxt = cur * operand
            else:
                operand = rng.choice(divisors)
                nxt = cur // operand
            ops.append((op, operand))
            nodes.append(nxt)
            cur = nxt
        if ok:
            return nodes, ops
    raise ValueError("Could not sample a valid non-negative integer operation chain.")


_PLACEHOLDERS = frozenset({"chain_length"})


class OperationChainGenerator:
    """Native generator for `strata.maths.operation_chain@1`."""

    ref = "strata.maths.operation_chain"
    version = 1

    @property
    def ParamsModel(self) -> type[BaseModel]:
        return OperationChainParams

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
        p = cast("OperationChainParams", params)
        nodes, ops = _sample_chain(p, rng)
        last = len(nodes) - 1
        mode = p.hide_mode if p.hide_mode != "mixed" else rng.choice(("end", "intermediates", "start"))
        if mode == "end":
            hidden_idx = [last]
            default_prompt = "Follow the arrows to find the final number."
        elif mode == "start":
            hidden_idx = [0]
            default_prompt = "Work backwards along the arrows to find the starting number."
        else:
            hidden_idx = list(range(1, len(nodes)))
            default_prompt = "Fill in every missing number along the arrows."
        hidden_set = set(hidden_idx)
        shown_nodes: list[int | None] = [None if i in hidden_set else val for i, val in enumerate(nodes)]
        expected = [nodes[i] for i in hidden_idx]
        values = {"chain_length": p.chain_length}
        prompt = format_text(wording.prompt, default_prompt, values)
        say = format_text(wording.say, prompt, values)
        return BuiltRound(
            prompt=prompt,
            say=say,
            answer=",".join(str(v) for v in expected),
            stimulus={
                "kind": "operation_chain",
                "nodes": shown_nodes,
                "operations": [[op, operand] for op, operand in ops],
                "hidden_indices": hidden_idx,
            },
            key={
                "expected": expected,
                "operations": [[op, operand] for op, operand in ops],
                "hidden_indices": hidden_idx,
                "final_value": nodes[-1] if last not in hidden_set else None,
            },
        )

    def check(self, key: Mapping[str, Any], response: Mapping[str, Any]) -> Verdict:
        ops = [(str(pair[0]), int(pair[1])) for pair in cast("Sequence[Sequence[Any]]", key["operations"])]
        hidden = [int(i) for i in cast("Sequence[int]", key["hidden_indices"])]
        raw_final = key.get("final_value")
        return check_operation_chain(
            cast("Sequence[int]", key["expected"]),
            ops,
            None if raw_final is None else int(raw_final),
            hidden,
            response.get("values"),
        )

    def sample_responses(self, built: BuiltRound, key: Mapping[str, Any]) -> SampleResponses:
        del built
        expected = list(cast("Sequence[int]", key["expected"]))
        ops = [(str(pair[0]), int(pair[1])) for pair in cast("Sequence[Sequence[Any]]", key["operations"])]
        hidden = [int(i) for i in cast("Sequence[int]", key["hidden_indices"])]
        raw_final = key.get("final_value")
        forward_val = run_chain(int(raw_final), ops)[-1] if 0 in hidden and raw_final is not None else None
        off_val = expected[0] + 1 if expected[0] + 1 != forward_val else expected[0] - 1
        traps: list[TrapResponse] = [
            TrapResponse(response={"values": [off_val, *expected[1:]]}, misconception="off_by_one")
        ]
        if forward_val is not None and forward_val != expected[0] and abs(forward_val - expected[0]) != 1:
            traps.append(TrapResponse(response={"values": [forward_val, *expected[1:]]}, misconception="order_error"))
        return SampleResponses(
            valid=({"values": expected},),
            invalid=({"values": expected[:-1]}, {"values": "bad"}),
            traps=tuple(traps),
        )

    def verify_round(self, built: BuiltRound, key: Mapping[str, Any]) -> list[str]:
        issues: list[str] = []
        ops = [(str(pair[0]), int(pair[1])) for pair in cast("Sequence[Sequence[Any]]", key["operations"])]
        hidden = [int(i) for i in cast("Sequence[int]", key["hidden_indices"])]
        expected = cast("list[int]", key["expected"])
        raw_final = key.get("final_value")
        if 0 in hidden and raw_final is not None:
            cur = int(raw_final)
            for op, operand in reversed(ops):
                cur = _invert(cur, op, operand)
            if cur != expected[0]:
                issues.append(f"Reverse propagation recovered {cur}, expected {expected[0]}.")
        if "expected" in built.stimulus:
            issues.append("Stimulus must not leak expected values.")
        return issues
