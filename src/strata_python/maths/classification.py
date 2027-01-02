"""Reusable two-group number classification generator and `Verdict` checker (`strata.maths.classification@1`).

Matches the `classification` exercise family: partition distinct whole numbers into matching and complementary groups
according to one explicit predicate (order within groups is immaterial)."""

from __future__ import annotations

import itertools
import math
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
    "ClassificationGenerator",
    "ClassificationParams",
    "check_classification",
    "describe_predicate",
    "eval_predicate",
]

PredicateKind = Literal[
    "even", "odd", "two_digit", "contains_digit", "lt", "le", "gt", "ge", "multiple_of", "factor_of", "prime"
]  # fmt: skip
# Small numbers with at least four factors, so there is more to find than 1 and the number.
_FACTORED = (6, 8, 10, 12, 14, 15, 16, 18, 20, 24)


class ClassificationParams(PooledParams):
    model_config = ConfigDict(extra="forbid", frozen=True)

    # A first round asks where one number goes, then two (one for each box). Sorting a pile comes after that.
    count: int = Field(default=8, ge=1, le=16)
    min_value: int = Field(default=0, ge=0, le=999)
    max_value: int = Field(default=100, ge=1, le=999)
    predicates: tuple[PredicateKind, ...] = ("even", "odd", "multiple_of", "lt", "contains_digit")
    require_both_nonempty: bool = True

    @model_validator(mode="after")
    def _check_bounds(self) -> ClassificationParams:
        if not self.predicates:
            raise ValueError("predicates must not be empty.")
        if self.min_value > self.max_value:
            raise ValueError(f"min_value ({self.min_value}) must be <= max_value ({self.max_value}).")
        if self.max_value - self.min_value + 1 < self.count:
            raise ValueError("Not enough distinct values in range for count.")
        for op in self.predicates:
            if not _candidate_predicates_for_op(op, self.min_value, self.max_value):
                raise ValueError(f"Predicate {op!r} has nothing to ask on [{self.min_value}, {self.max_value}].")
        if self.require_both_nonempty and self.count < 2:
            raise ValueError("One number fills one box: for count 1 set require_both_nonempty to false.")
        if self.require_both_nonempty:
            universe = range(self.min_value, self.max_value + 1)
            for op in self.predicates:
                if not _feasible_predicates_for_op(op, self.min_value, self.max_value, universe):
                    raise ValueError(
                        f"Predicate {op!r} cannot produce both non-empty groups on [{self.min_value}, {self.max_value}]."
                    )
        return self


def eval_predicate(value: int, predicate: Mapping[str, Any]) -> bool:
    """Evaluate one structured predicate dict (`{"op": ..., "value": ...}`) against `value`."""
    op = str(predicate["op"])
    arg = predicate.get("value")
    if op == "even":
        return value % 2 == 0
    if op == "odd":
        return value % 2 == 1
    if op == "two_digit":
        return 10 <= value <= 99
    if op == "contains_digit":
        return str(int(cast("int", arg))) in str(abs(value))
    if op == "lt":
        return value < int(cast("int", arg))
    if op == "le":
        return value <= int(cast("int", arg))
    if op == "gt":
        return value > int(cast("int", arg))
    if op == "ge":
        return value >= int(cast("int", arg))
    if op == "multiple_of":
        divisor = int(cast("int", arg))
        if divisor <= 0:
            raise ValueError("multiple_of divisor must be positive.")
        return value % divisor == 0
    if op == "factor_of":
        number = int(cast("int", arg))
        if number <= 0:
            raise ValueError("factor_of number must be positive.")
        return value > 0 and number % value == 0
    if op == "prime":
        return value >= 2 and all(value % d for d in range(2, math.isqrt(value) + 1))
    raise ValueError(f"Unknown predicate op: {op!r}.")


def describe_predicate(predicate: Mapping[str, Any]) -> str:
    """Render a concise learner-facing label for a classification predicate: one word where one will do, since the boxes
    it names hold numbers in plain sight and a new reader has to read it."""
    op = str(predicate["op"])
    arg = predicate.get("value")
    labels = {
        "even": "even",
        "odd": "odd",
        "two_digit": "two-digit numbers",
        "contains_digit": f"numbers containing the digit {arg}",
        "lt": f"numbers less than {arg}",
        "le": f"numbers less than or equal to {arg}",
        "gt": f"numbers greater than {arg}",
        "ge": f"numbers greater than or equal to {arg}",
        "multiple_of": f"multiples of {arg}",
        "factor_of": f"factors of {arg}",
        "prime": "prime",
    }
    if op not in labels:
        raise ValueError(f"Unknown predicate op: {op!r}.")
    return labels[op]


def describe_complement(predicate: Mapping[str, Any]) -> str:
    """The other group in words a learner would say: "numbers 33 or more", not "not numbers less than 33"."""
    op = str(predicate["op"])
    arg = predicate.get("value")
    labels = {
        "even": "odd",
        "odd": "even",
        "two_digit": "numbers without two digits",
        "contains_digit": f"numbers without the digit {arg}",
        "lt": f"numbers {arg} or more",
        "le": f"numbers greater than {arg}",
        "gt": f"numbers {arg} or less",
        "ge": f"numbers less than {arg}",
        "multiple_of": f"numbers that are not multiples of {arg}",
        "factor_of": f"not factors of {arg}",
        "prime": "not prime",
    }
    if op not in labels:
        raise ValueError(f"Unknown predicate op: {op!r}.")
    return labels[op]


def _candidate_predicates_for_op(op: PredicateKind, min_value: int, max_value: int) -> list[dict[str, Any]]:
    if op in ("even", "odd", "two_digit", "prime"):
        return [{"op": op}]
    if op == "contains_digit":
        return [{"op": op, "value": d} for d in range(1, 10)]
    if op == "multiple_of":
        return [{"op": op, "value": d} for d in (2, 3, 4, 5, 10)]
    if op == "factor_of":
        # A number past the range would leave its own largest factor unasked.
        return [{"op": op, "value": n} for n in _FACTORED if n <= max_value]
    lo = min_value + 1 if op in ("lt", "ge") else min_value
    hi = max_value - 1 if op in ("le", "gt") else max_value
    if lo > hi:
        lo, hi = min_value, max_value
    return [{"op": op, "value": t} for t in range(lo, hi + 1)]


def _feasible_predicates_for_op(
    op: PredicateKind, min_value: int, max_value: int, universe: Sequence[int]
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for pred in _candidate_predicates_for_op(op, min_value, max_value):
        has_in = any(eval_predicate(v, pred) for v in universe)
        has_out = any(not eval_predicate(v, pred) for v in universe)
        if has_in and has_out:
            out.append(pred)
    return out


def _choose_predicate(p: ClassificationParams, rng: random.Random) -> dict[str, Any]:
    universe = range(p.min_value, p.max_value + 1)
    op = rng.choice(p.predicates)
    options = (
        _feasible_predicates_for_op(op, p.min_value, p.max_value, universe)
        if p.require_both_nonempty
        else _candidate_predicates_for_op(op, p.min_value, p.max_value)
    )
    return rng.choice(options)


def _every_predicate_for_op(
    op: PredicateKind, min_value: int, max_value: int, universe: Sequence[int]
) -> list[dict[str, Any]]:
    del universe
    return _candidate_predicates_for_op(op, min_value, max_value)


def _least(p: ClassificationParams, in_range: int, out_of_range: int) -> int:
    """Two in each box where the range has them: a box for one number is no sorting, and the last is left over. Two or
    three numbers are too few for that, and put one in a box on purpose."""
    return min(2, p.count // 2, in_range, out_of_range)


def _matching_sizes(p: ClassificationParams, in_range: int, out_of_range: int) -> range:
    """How many numbers can be in the matching box, of `in_range` that fit it and `out_of_range` that do not."""
    least = _least(p, in_range, out_of_range) if p.require_both_nonempty else 0
    return range(max(least, p.count - out_of_range), min(p.count - least, in_range) + 1)


def check_classification(
    source_values: Sequence[int],
    predicate: Mapping[str, Any],
    matching: object,
    complement: object,
) -> Verdict:
    """Check a two-group partition of distinct `source_values` (order inside groups ignored)."""
    m_list = parse_int_list(matching)
    c_list = parse_int_list(complement)
    if m_list is None or c_list is None:
        return Verdict(False, 0.0, "invalid_value")
    combined = [*m_list, *c_list]
    if len(combined) != len(set(combined)):
        return Verdict(False, 0.0, "duplicate_item")
    source_set = set(source_values)
    combined_set = set(combined)
    if source_set - combined_set:
        return Verdict(False, 0.0, "missing_item")
    if combined_set - source_set:
        return Verdict(False, 0.0, "extra_item")

    exp_match = {v for v in source_values if eval_predicate(v, predicate)}
    exp_comp = source_set - exp_match
    got_match = set(m_list)
    got_comp = set(c_list)
    if got_match == exp_match and got_comp == exp_comp:
        return Verdict(True, 1.0)
    if got_match == exp_comp and got_comp == exp_match:
        return Verdict(False, 0.0, "swapped_groups")
    correct_count = len(got_match & exp_match) + len(got_comp & exp_comp)
    return Verdict(False, correct_count / len(source_values), "wrong_group")


_PLACEHOLDERS = frozenset({"count", "rule", "other"})


class ClassificationGenerator:
    """Native generator for `strata.maths.classification@1`."""

    ref = "strata.maths.classification"
    version = 1

    @property
    def ParamsModel(self) -> type[BaseModel]:
        return ClassificationParams

    @property
    def DataModel(self) -> type[BaseModel]:
        return EmptyModel

    @property
    def ExtensionsModel(self) -> type[BaseModel]:
        return EmptyModel

    @property
    def allowed_mechanics(self) -> frozenset[str]:
        return frozenset({"place_sort", "encode_compose"})

    @property
    def allowed_scoring(self) -> frozenset[str]:
        return frozenset({"verifier_check"})

    def placeholders(self, params: BaseModel, data: BaseModel) -> frozenset[str]:
        del params, data
        return _PLACEHOLDERS

    def expected_cardinality(self, params: BaseModel, data: BaseModel, step: Step) -> int | None:
        """How many different answers there are, when fewer than three: a sort of two numbers to five has two evens."""
        del data, step
        p = cast("ClassificationParams", params)
        universe = range(p.min_value, p.max_value + 1)
        answers: set[tuple[int, ...]] = set()
        for op in p.predicates:
            ask = _feasible_predicates_for_op if p.require_both_nonempty else _every_predicate_for_op
            for predicate in ask(op, p.min_value, p.max_value, universe):
                in_set = [v for v in universe if eval_predicate(v, predicate)]
                for size in _matching_sizes(p, len(in_set), len(universe) - len(in_set)):
                    answers.update(itertools.islice(itertools.combinations(in_set, size), 3))
                    if len(answers) >= 3:
                        return None
        return len(answers)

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
        p = cast("ClassificationParams", params)
        universe = list(range(p.min_value, p.max_value + 1))
        predicate = _choose_predicate(p, rng)
        values: list[int] = []
        matching: list[int] = []
        complement: list[int] = []
        if p.require_both_nonempty:
            in_set = [v for v in universe if eval_predicate(v, predicate)]
            out_set = [v for v in universe if not eval_predicate(v, predicate)]
            least = _least(p, len(in_set), len(out_set))
            pick_in = min(rng.randint(least, p.count - least), len(in_set))
            pick_out = p.count - pick_in
            if pick_out > len(out_set):
                pick_out = len(out_set)
                pick_in = p.count - pick_out
            values = rng.sample(in_set, pick_in) + rng.sample(out_set, pick_out)
            rng.shuffle(values)
        else:
            values = rng.sample(universe, p.count)
        matching = [v for v in values if eval_predicate(v, predicate)]
        complement = [v for v in values if not eval_predicate(v, predicate)]
        rule = describe_predicate(predicate)
        other = describe_complement(predicate)
        fmt = {"count": p.count, "rule": rule, "other": other}
        default = (
            "Put the number in {rule} or {other}." if p.count == 1 else "Sort the numbers into {rule} and {other}."
        )
        prompt = format_text(wording.prompt, default, fmt)
        say = format_text(wording.say, prompt, fmt)
        return BuiltRound(
            prompt=prompt,
            say=say,
            answer=",".join(str(v) for v in sorted(matching)),
            stimulus={
                "kind": "classification",
                "values": values,
                "predicate": predicate,
                "matching_label": rule,
                "complement_label": other,
            },
            key={
                "values": values,
                "predicate": predicate,
                "matching": matching,
                "complement": complement,
            },
        )

    def check(self, key: Mapping[str, Any], response: Mapping[str, Any]) -> Verdict:
        return check_classification(
            cast("Sequence[int]", key["values"]),
            cast("Mapping[str, Any]", key["predicate"]),
            response.get("matching"),
            response.get("complement"),
        )

    def sample_responses(self, built: BuiltRound, key: Mapping[str, Any]) -> SampleResponses:
        del built
        matching = list(cast("Sequence[int]", key["matching"]))
        complement = list(cast("Sequence[int]", key["complement"]))
        valid: list[dict[str, Any]] = [{"matching": matching, "complement": complement}]
        if len(matching) >= 2:
            valid.append({"matching": list(reversed(matching)), "complement": complement})
        traps: list[TrapResponse] = []
        if matching != complement:
            traps.append(
                TrapResponse(response={"matching": complement, "complement": matching}, misconception="swapped_groups")
            )
        if matching and complement:
            traps.append(
                TrapResponse(
                    response={"matching": [*matching, matching[0]], "complement": complement},
                    misconception="duplicate_item",
                )
            )
            traps.append(
                TrapResponse(
                    response={"matching": matching[:-1], "complement": complement},
                    misconception="missing_item",
                )
            )
        return SampleResponses(
            valid=tuple(valid),
            invalid=({"matching": "bad", "complement": []},),
            traps=tuple(traps),
        )

    def verify_round(self, built: BuiltRound, key: Mapping[str, Any]) -> list[str]:
        issues: list[str] = []
        values = list(cast("Sequence[int]", key["values"]))
        matching = list(cast("Sequence[int]", key["matching"]))
        complement = list(cast("Sequence[int]", key["complement"]))
        if len(values) != len(set(values)):
            issues.append("Source values must be distinct.")
        if set(matching) | set(complement) != set(values) or set(matching) & set(complement):
            issues.append("Expected groups must partition source values.")
        if "matching" in built.stimulus or "complement" in built.stimulus:
            issues.append("Stimulus must not leak group assignments.")
        return issues
