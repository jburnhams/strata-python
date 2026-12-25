"""Open-answer questions as a family (`strata.maths.rubric_marker@1`) over `strata_python.rubric`.

    RubricMarkerParams(rubric=RubricParams(...))          # an authored question, choice order shuffled
    RubricMarkerParams(bank="make_total")                 # a generated constraint question from the bank

Nothing is invented for authored prompts. The bank varies the constants of a few constraint questions and rejects any
instance with fewer solutions than the rows asked for (brute force). The `explain` judge is injected
(`RubricMarkerGenerator(judge=strata_models_judge("myapp"))`); without one an explanation is `answered`.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Mapping
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict, model_validator

from strata_python.exercises import Verdict
from strata_python.maths._common import format_text
from strata_python.maths._picture_family import literal
from strata_python.rubric import Judge, RubricParams, example_rows, mark, stimulus, to_verdict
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

__all__ = ["BANK", "RubricMarkerGenerator", "RubricMarkerParams"]

Bank = Literal["make_total", "odd_pair", "bigger_than"]


def _slot(name: str, top: int, rows: int) -> dict[str, Any]:
    return {"id": name, "type": "int", "max": top, "rows": rows}


def _make_total(rng: random.Random) -> dict[str, Any]:
    total, rows = rng.randint(6, 20), rng.randint(2, 4)
    return {
        "prompt": f"Write {rows} different ways to make {total} by adding two numbers.",
        "slots": [_slot("a", total, rows), _slot("b", total, rows)],
        "constraints": [{"relation": ["a", "+", "b", "=", total]}, {"distinct": ["a", "b"], "unordered": True}],
    }


def _odd_pair(rng: random.Random) -> dict[str, Any]:
    total = 2 * rng.randint(3, 10)
    return {
        "prompt": f"Write two odd numbers that add up to {total}.",
        "slots": [_slot("a", total, 1), _slot("b", total, 1)],
        "constraints": [{"relation": ["a", "+", "b", "=", total]}, {"parity": ["a", "b"], "is": "odd"}],
    }


def _bigger_than(rng: random.Random) -> dict[str, Any]:
    low = rng.randint(2, 12)
    return {
        "prompt": f"Write a number that makes this true: __ > {low}.",
        "slots": [_slot("a", 30, 1)],
        "constraints": [{"relation": ["a", ">", low]}],
    }


BANK: dict[str, Callable[[random.Random], dict[str, Any]]] = {
    "make_total": _make_total,
    "odd_pair": _odd_pair,
    "bigger_than": _bigger_than,
}


class RubricMarkerParams(PooledParams):
    model_config = ConfigDict(extra="forbid", frozen=True)

    rubric: RubricParams | None = None
    bank: Bank | None = None

    @model_validator(mode="after")
    def _one(self) -> RubricMarkerParams:
        if (self.rubric is None) == (self.bank is None):
            raise ValueError("give exactly one of rubric or bank.")
        r = self.rubric
        searchable = (
            r is not None
            and r.mode == "constraint"
            and not any("family" in c for c in r.constraints)
            and (not any(s.type == "word" for s in r.slots) or any("members" in c for c in r.constraints))
            and r.input != "drawing"
        )
        if searchable and r is not None and example_rows(r) is None:
            raise ValueError("this constraint question has no solution for the rows it asks for.")
        return self


def _neutral(p: RubricParams) -> tuple[dict[str, Any], ...]:
    """A response that must come back unmarked, for the questions that no sample can be sure to get right."""
    if p.input == "drawing":
        return ()
    if p.mode == "completion":
        return ({"done": True, "by": "adult"},)
    if p.mode == "explain":
        # Speech heard too faintly is never sent to the judge, so this holds with or without one.
        return ({"input": "speech", "text": "because", "confidence": 0.0},)
    if p.mode not in ("open", "private") and not (p.mode == "accept" and not p.accept):
        return ()
    if p.input == "choice":
        return ({"input": "choice", "selected": [p.choices[0]]},)
    if p.input == "slots":
        return ({"input": "slots", "rows": [{s.id: 1 for s in p.slots}]},)
    return ({"input": p.input, "text": "a thought"},)


class RubricMarkerGenerator:
    """Native generator for `strata.maths.rubric_marker@1`."""

    ref = "strata.maths.rubric_marker"
    version = 1

    def __init__(self, judge: Judge | None = None) -> None:
        self.judge = judge

    @property
    def ParamsModel(self) -> type[BaseModel]:
        return RubricMarkerParams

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
        return frozenset()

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
        p = cast("RubricMarkerParams", params)
        rubric = p.rubric
        if rubric is None:
            build = BANK[cast("str", p.bank)]
            for _ in range(50):
                rubric = RubricParams.model_validate({"mode": "constraint", "input": "slots", **build(rng)})
                if example_rows(rubric) is not None:
                    break
        assert rubric is not None and (p.rubric is not None or example_rows(rubric) is not None)  # noqa: S101, PT018
        prompt = format_text(wording.prompt, literal(rubric.prompt), {})
        choices = rng.sample(rubric.choices, len(rubric.choices))
        return BuiltRound(
            prompt=prompt,
            say=format_text(wording.say, literal(prompt), {}),
            answer=None,
            stimulus=stimulus(rubric, choices),
            key={"params": rubric.model_dump(mode="json", by_alias=True)},
        )

    def check(self, key: Mapping[str, Any], response: Mapping[str, Any]) -> Verdict:
        return to_verdict(mark(RubricParams.model_validate(key["params"]), response, judge=self.judge))

    def sample_responses(self, built: BuiltRound, key: Mapping[str, Any]) -> SampleResponses:
        del built
        p = RubricParams.model_validate(key["params"])
        valid: list[dict[str, Any]] = []
        traps: list[TrapResponse] = []
        unsearchable = any("family" in c for c in p.constraints) or any(s.type == "word" for s in p.slots)
        known = bool(p.solution) or any("members" in c for c in p.constraints)
        if p.mode == "constraint" and p.input != "drawing" and (known or not unsearchable):
            rows = example_rows(p)
            if rows is not None:
                valid.append({"input": "slots", "rows": rows})
                blank: dict[str, Any] = {"input": "slots", "rows": []}
                reason = self.check(key, blank).reason
                traps.append(TrapResponse(response=blank, misconception=cast("str", reason)))
        elif p.mode == "exact":
            valid.append({"input": p.input, "text": p.forms[0], "confidence": 1.0})
        elif p.mode == "accept" and p.accept:
            needed = 1 if p.need == "any" else len(p.accept) if p.need == "all" else p.need.min
            values = [a.value for a in p.accept[:needed]]
            if p.input == "choice":
                forms = [{f.lower() for f in (a.value, *a.synonyms)} for a in p.accept[:needed]]
                picked = [next((c for c in p.choices if c.lower() in f), None) for f in forms]
                if len(values) == needed and None not in picked:
                    valid.append({"input": "choice", "selected": picked})
            elif p.input in ("number", "text", "speech") and len(values) == needed:
                valid.append({"input": p.input, "text": ", ".join(values), "confidence": 1.0})
        neutral = _neutral(p)
        return SampleResponses(
            valid=tuple(valid),
            invalid=({}, {"rows": "bad", "text": 1.5, "selected": "x"}),
            traps=tuple(traps),
            neutral=neutral,
        )

    def verify_round(self, built: BuiltRound, key: Mapping[str, Any]) -> list[str]:
        issues: list[str] = []
        p = RubricParams.model_validate(key["params"])
        hidden = {"accept", "constraints", "rubric", "reject", "forms", "solution"} & set(built.stimulus)
        if hidden:
            issues.append(f"Stimulus leaks {sorted(hidden)}.")
        for sample in self.sample_responses(built, key).valid:
            if not to_verdict(mark(p, sample)).correct:
                issues.append("The example answer is not accepted.")
        return issues
