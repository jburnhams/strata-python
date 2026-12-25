"""Shared shell for the picture-question MEP generators (comparison-count, measure-compare, shape-attributes,
position-ordinal): each states a question as a params model, works the key out from it, and judges a response.

The key holds the stated question, so a check recomputes the answer instead of trusting a stored one."""

from __future__ import annotations

import abc
import random
from collections.abc import Mapping, Sequence
from typing import Any, ClassVar, TypeVar, cast

from pydantic import BaseModel, ValidationError

from strata_python.exercises import Verdict
from strata_python.maths._common import format_text, is_strict_int, say_fractions
from strata_python.templates.model import (
    BuiltRound,
    EmptyModel,
    SampleResponses,
    Step,
    TrapResponse,
    VerificationContext,
    Wording,
)
from strata_python.templates.pool import drawn

__all__ = ["BAD", "PictureFamily", "as_int", "as_list", "as_map", "distinct_strings", "literal", "string_pairs"]

BAD = Verdict(False, 0.0, "invalid_value")
MAX_ITEMS = 200
Q = TypeVar("Q", bound=BaseModel)


def literal(text: str) -> str:
    """Already-rendered text as a `format_text` default: labels and authored instructions may hold braces."""
    return text.replace("{", "{{").replace("}", "}}")


def as_int(value: object, low: int = 0, high: int = 100_000) -> int | None:
    """An exact integer in range; bools, floats and words are refused."""
    return value if is_strict_int(value) and low <= value <= high else None


def as_list(value: object, limit: int = MAX_ITEMS) -> list[object] | None:
    if not isinstance(value, list):
        return None
    items = cast("list[object]", value)
    return items if len(items) <= limit else None


def as_map(value: object, limit: int = MAX_ITEMS) -> dict[str, object] | None:
    if not isinstance(value, Mapping):
        return None
    m = cast("Mapping[object, object]", value)
    if len(m) > limit or not all(isinstance(k, str) for k in m):
        return None
    return dict(cast("Mapping[str, object]", m))


def distinct_strings(value: object, known: Sequence[str]) -> list[str] | None:
    """A list of known ids without repeats."""
    items = as_list(value)
    if items is None or not all(isinstance(i, str) and i in known for i in items):
        return None
    found = cast("list[str]", items)
    return found if len(set(found)) == len(found) else None


def string_pairs(value: object, first: Sequence[str], second: Sequence[str]) -> list[tuple[str, str]] | None:
    """A list of two-element lists of known ids."""
    items = as_list(value)
    if items is None:
        return None
    out: list[tuple[str, str]] = []
    for item in items:
        pair = as_list(item, 2)
        if pair is None or len(pair) != 2:
            return None
        a, b = pair
        if not (isinstance(a, str) and isinstance(b, str) and a in first and b in second):
            return None
        out.append((a, b))
    return out


class PictureFamily[Q: BaseModel](abc.ABC):
    """A generator over a question model `Q`; subclasses write the question, its drawing, answer and judge."""

    ref: str
    version = 1
    question_model: type[Q]
    params_model: type[BaseModel]
    # A family that has gained fields since a release leaves defaults out of its key: an older release forbids fields
    # it does not know, and can then still mark what it could before.
    lean_key: ClassVar[bool] = False

    @property
    def ParamsModel(self) -> type[BaseModel]:
        return self.params_model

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

    # ------------------------------------------------------------ per family

    @abc.abstractmethod
    def question(self, params: BaseModel, rng: random.Random) -> Q:
        """The stated question, or one made up from the generator's params."""

    @abc.abstractmethod
    def stimulus(self, q: Q, rng: random.Random) -> dict[str, Any]:
        """What the browser draws, with `prompt`; never the answer."""

    def drawn(self, q: Q, rng: random.Random) -> tuple[dict[str, Any], dict[str, Any]]:
        """The stimulus, and anything the drawing settled that the key must remember."""
        return self.stimulus(q, rng), {}

    @abc.abstractmethod
    def example(self, q: Q) -> dict[str, Any]:
        """A correct response."""

    @abc.abstractmethod
    def judge(self, q: Q, response: Mapping[str, object]) -> Verdict:
        """Judge an untrusted response; never raises."""

    @abc.abstractmethod
    def traps(self, q: Q) -> list[tuple[dict[str, Any], str]]:
        """Wrong responses and the reason each must be given."""

    # ------------------------------------------------------------ protocol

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
        q = self.question(params, rng)
        stimulus, kept = self.drawn(q, rng)
        own = cast("str", stimulus["prompt"])
        prompt = format_text(wording.prompt, literal(own), {})
        stimulus["prompt"] = prompt
        stimulus["instruction"] = prompt
        return BuiltRound(
            prompt=prompt,
            say=format_text(wording.say, literal(say_fractions(prompt) if prompt == own else prompt), {}),
            answer=None,
            stimulus=stimulus,
            key={"question": q.model_dump(mode="json", by_alias=True, exclude_defaults=self.lean_key), **kept},
        )

    def check(self, key: Mapping[str, Any], response: Mapping[str, Any]) -> Verdict:
        q = self.question_model.model_validate(key["question"])
        answer = as_map(response)
        return BAD if answer is None else self.judge(q, answer)

    def sample_responses(self, built: BuiltRound, key: Mapping[str, Any]) -> SampleResponses:
        del built
        q = self.question_model.model_validate(key["question"])
        return SampleResponses(
            valid=(self.example(q),),
            invalid=({}, {"n": True, "ids": "x", "answer": "x", "pairs": [[1]], "count": 1.5}),
            traps=tuple(TrapResponse(response=r, misconception=m) for r, m in self.traps(q)),
        )

    def verify_round(self, built: BuiltRound, key: Mapping[str, Any]) -> list[str]:
        try:
            q = self.question_model.model_validate(key["question"])
        except (ValidationError, KeyError) as error:
            return [f"The key does not hold a valid question: {error}"]
        issues: list[str] = []
        if not self.judge(q, self.example(q)).correct:
            issues.append("The example response is not accepted.")
        if {"answer", "key", "solution"} & set(built.stimulus) - ({"answer"} if self.stimulus_names_answer else set()):
            issues.append("Stimulus must not leak the answer.")
        return issues

    # True when the stimulus's `answer` names the shape of the response (not its value).
    stimulus_names_answer = False
