"""Sequence rule generator and `Verdict` checker (`strata.maths.sequence_rule@1`).

The thin family for what `number_sequence`, the arrow diagram and affine sequences miss (learning-research spec
`family-sequence-rule`): asking for the step, alternating steps, counting terms between two values, a chain that runs
until it cannot go on, and open continuations. Labelling arrows is `arrow_diagram`; rewriting a rule is
`rule_rewrite`. Ops are written `+`, `-` and `x`; a response may also use `-`, `x` or `*`."""

from __future__ import annotations

import itertools
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, model_validator

from strata_python.exercises import Verdict
from strata_python.maths._common import format_text, is_strict_int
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
    "SequenceGrade",
    "SequenceRuleGenerator",
    "SequenceRuleParams",
    "apply_step",
    "continuation_kinds",
    "example_response",
    "grade_sequence",
]

SequenceMode = Literal["terms", "alternate", "between", "until", "open"]
StepOp = Literal["+", "\u2212", "\u00d7"]

_LIMIT = 1000
_EXTRA_TERMS = 10
_MAX_ITEMS = 40
_ALIASES = {"-": "\u2212", "\u2013": "\u2212", "x": "\u00d7", "*": "\u00d7"}


class RuleStep(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    op: StepOp
    n: int = Field(ge=0, le=1000)

    @model_validator(mode="after")
    def _check(self) -> RuleStep:
        if self.op == "\u00d7" and self.n != 2:
            raise ValueError("\u00d7 only doubles (n = 2).")
        return self


def apply_step(value: int, op: str, n: int) -> int:
    """`value` after one step."""
    if op == "+":
        return value + n
    if op == "\u2212":
        return value - n
    return value * n


def _terms(start: int, rule: Sequence[RuleStep], count: int) -> list[int]:
    """The first `count` terms, applying the rule cyclically."""
    out = [start]
    for i in range(count - 1):
        step = rule[i % len(rule)]
        out.append(apply_step(out[-1], step.op, step.n))
    return out


class SequenceRuleParams(PooledParams):
    """An authored rule, or none and a seeded random question."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    mode: SequenceMode | None = None
    start: int = Field(default=0, ge=0, le=_LIMIT)
    rule: tuple[RuleStep, ...] = Field(default=(), max_length=2)
    shown: int = Field(default=4, ge=1, le=10)
    ask: int = Field(default=2, ge=1, le=10)
    ask_step: bool = False
    low: int | None = Field(default=None, ge=0, le=_LIMIT)
    high: int | None = Field(default=None, ge=0, le=_LIMIT)
    min: int = Field(default=0, ge=0, le=_LIMIT)
    display: Literal["list", "arrows", "sentences"] = "list"
    sequences: int = Field(default=3, ge=1, le=3)

    @model_validator(mode="after")
    def _check(self) -> SequenceRuleParams:
        if not self.rule:
            return self
        if self.mode is None:
            raise ValueError("mode is required when a rule is given.")
        if self.mode == "until":
            if any(s.op != "\u2212" or s.n < 1 for s in self.rule):
                raise ValueError("until needs steps that take away.")
            if self.start < self.min or not self.until_terms():
                raise ValueError("until needs at least one step before min.")
            if len(self.until_terms()) > _MAX_ITEMS:
                raise ValueError(f"until can take at most {_MAX_ITEMS} steps to answer.")
            return self
        if self.mode == "between":
            if self.low is None or self.high is None or not self.low < self.high:
                raise ValueError("between needs low < high.")
            ops = {s.op for s in self.rule}
            if not (ops <= {"+", "\u00d7"} or ops == {"\u2212"}) or any(
                s.op != "\u00d7" and s.n < 1 for s in self.rule
            ):
                raise ValueError("between needs a rule that keeps going one way.")
            self.between_count()
            return self
        if self.mode == "alternate" and (len(self.rule) != 2 or self.shown < 3):
            raise ValueError("alternate needs 2 steps and at least 3 shown terms.")
        if self.display == "sentences":
            if self.mode != "terms" or len(self.rule) != 1 or self.rule[0].op != "\u2212":
                raise ValueError("sentences need one take-away step.")
            if self.start - (self.rule[0].n + self.shown + self.ask - 1) < 0:
                raise ValueError("sentences run below 0.")
            return self
        total = self.shown + (self.ask if self.mode == "terms" else 0)
        if any(not 0 <= v <= _LIMIT for v in _terms(self.start, self.rule, total)):
            raise ValueError("terms must stay between 0 and 1000.")
        if self.ask_step and (len(self.rule) != 1 or self.shown < 2):
            raise ValueError("ask_step needs one step and two shown terms.")
        if self.mode == "open" and len(_open_examples(self.shown_terms())) < self.sequences:
            raise ValueError("these shown terms cannot be carried on in that many different ways.")
        return self

    def until_terms(self) -> list[int]:
        out: list[int] = []
        here = self.start
        for i in itertools.count():
            step = self.rule[i % len(self.rule)]
            here -= step.n
            if here < self.min:
                break
            out.append(here)
        return out

    def between_count(self) -> int:
        """How many terms lie strictly between `low` and `high`."""
        low, high = cast("int", self.low), cast("int", self.high)
        here, count = self.start, 0
        down = self.rule[0].op == "\u2212"
        # A value may repeat for one step (0 doubled) and still move on; the same value at the same step is stuck.
        seen: set[tuple[int, int]] = set()
        for i in range(2 * _LIMIT + 2):
            if low < here < high:
                count += 1
            if (down and here <= low) or (not down and here >= high):
                return count
            phase = i % len(self.rule)
            if (here, phase) in seen:
                break
            seen.add((here, phase))
            here = apply_step(here, self.rule[phase].op, self.rule[phase].n)
        raise ValueError("the rule never passes the ends.")

    def shown_terms(self) -> list[int]:
        return _terms(self.start, self.rule, self.shown)

    def sentence_answers(self, count: int) -> list[int]:
        """Answers for subtrahends following the shown ones: start - (n + i), stopping at 0."""
        first = self.rule[0].n + self.shown
        return [self.start - k for k in range(first, first + count) if self.start - k >= 0]

    def next_terms(self, count: int) -> list[int]:
        """The terms after the shown ones, stopping before any below 0 or above 1000."""
        if self.display == "sentences":
            return self.sentence_answers(count)
        rest = _terms(self.start, self.rule, self.shown + count)[self.shown :]
        return list(itertools.takewhile(lambda v: 0 <= v <= _LIMIT, rest))


# ---------------------------------------------------------------- open continuations


def continuation_kinds(seq: Sequence[int], prefix: Sequence[int]) -> set[str]:
    """Which recognised rules `seq` follows, given it starts with `prefix`: `doubling`, `growing` (differences
    d, d+1, d+2, …) or `repeat` (the prefix over again)."""
    out: set[str] = set()
    if len(seq) < len(prefix) + 2 or list(seq[: len(prefix)]) != list(prefix):
        return out
    if all(b == 2 * a for a, b in itertools.pairwise(seq)) and seq[0] != 0:
        out.add("doubling")
    diffs = [b - a for a, b in itertools.pairwise(seq)]
    if all(b - a == 1 for a, b in itertools.pairwise(diffs)):
        out.add("growing")
    if all(v == prefix[i % len(prefix)] for i, v in enumerate(seq)):
        out.add("repeat")
    return out


def _open_examples(prefix: Sequence[int]) -> list[list[int]]:
    """One continuation of `prefix` for each recognised rule that fits it."""
    last = prefix[-1]
    d = last - prefix[-2] if len(prefix) > 1 else 1
    tries = {
        "doubling": [*prefix, last * 2, last * 4],
        "growing": [*prefix, last + d + 1, last + 2 * d + 3],
        "repeat": [*prefix] * (2 if len(prefix) > 1 else 3),
    }
    return [seq for kind, seq in tries.items() if kind in continuation_kinds(seq, prefix)]


# ---------------------------------------------------------------- checking


@dataclass(frozen=True)
class SequenceGrade:
    """The verdict; `status` is `review` when an open continuation needs a person or the rubric marker."""

    verdict: Verdict
    status: Literal["correct", "wrong", "review"]


def _done(verdict: Verdict) -> SequenceGrade:
    return SequenceGrade(verdict, "correct" if verdict.correct else "wrong")


def _no(reason: str, score: float = 0.0) -> SequenceGrade:
    return _done(Verdict(False, score, reason))


_RIGHT = Verdict(True, 1.0)


def _ints(raw: object) -> list[int] | None:
    if not isinstance(raw, (list, tuple)):
        return None
    items = list(cast("Sequence[object]", raw))
    if len(items) > _MAX_ITEMS:
        return None
    while items and items[-1] is None:  # a board's still-empty last boxes are not answers
        items.pop()
    if not all(is_strict_int(v) for v in items):
        return None
    return cast("list[int]", items)


def _label(raw: object) -> tuple[str, int] | None:
    if not isinstance(raw, (list, tuple)):
        return None
    pair = cast("Sequence[object]", raw)
    if len(pair) != 2 or not isinstance(pair[0], str):
        return None
    op = _ALIASES.get(pair[0], pair[0])
    n = pair[1]
    if op not in ("+", "\u2212", "\u00d7") or not is_strict_int(n) or not 0 <= n <= _LIMIT:
        return None
    return op, n


def _same_step(op: str, n: int, want: RuleStep) -> bool:
    return (op, n) == (want.op, want.n) or (n == want.n == 0 and {op, want.op} <= {"+", "\u2212"})


def _grade_terms(p: SequenceRuleParams, response: Mapping[str, object]) -> SequenceGrade:
    values = _ints(response.get("terms"))
    if values is None:
        return _no("invalid_value")
    sentences = p.display == "sentences"
    want = p.next_terms(p.ask + _EXTRA_TERMS)
    if len(values) < min(p.ask, len(want)):
        return _no("missing", sum(a == b for a, b in zip(values, want, strict=False)) / p.ask)
    if len(values) > len(want):
        return _no("too_many")
    wrong = [i for i, (a, b) in enumerate(zip(values, want, strict=False)) if a != b]
    score = (len(values) - len(wrong)) / max(len(values), 1)
    step_reason: str | None = None
    if p.ask_step:
        label = _label(response.get("step"))
        if label is None:
            step_reason = "missing_step"
        else:
            shown = p.shown_terms()
            if (label == ("\u00d7", 0)) or not all(apply_step(a, *label) == b for a, b in itertools.pairwise(shown)):
                step_reason = "wrong_step"
    if wrong:
        first = wrong[0]
        shown = p.shown_terms()
        prev = values[first - 1] if first else shown[-1]
        rule = p.rule[0]
        reason = None
        simple = not sentences and len(p.rule) == 1
        doubled = simple and rule.op == "\u00d7" and len(shown) > 1
        if doubled and values[first] - prev == shown[-1] - shown[-2]:
            reason = "added_instead_of_doubled"
        opposite = "\u2212" if rule.op == "+" else "+"
        if simple and rule.op != "\u00d7" and values[first] == apply_step(prev, opposite, rule.n):
            reason = "wrong_direction"
        if reason is None and abs(values[first] - want[first]) == 1:
            reason = "off_by_one"
        return _no(reason or "wrong_term", score)
    if step_reason:
        return _no(step_reason, 0.5)
    return _done(_RIGHT)


def _grade_alternate(p: SequenceRuleParams, response: Mapping[str, object]) -> SequenceGrade:
    raw = response.get("labels")
    if not isinstance(raw, (list, tuple)) or len(cast("Sequence[object]", raw)) > _MAX_ITEMS:
        return _no("invalid_value")
    labels = [_label(item) for item in cast("Sequence[object]", raw)]
    if len(labels) != len(p.rule) or any(x is None for x in labels):
        return _no("invalid_value")
    good = [_same_step(*cast("tuple[str, int]", got), want) for got, want in zip(labels, p.rule, strict=True)]
    if all(good):
        return _done(_RIGHT)
    swapped = all(_same_step(*cast("tuple[str, int]", g), w) for g, w in zip(labels, p.rule[::-1], strict=True))
    return _no("swapped" if swapped else "wrong_step", sum(good) / len(good))


def _grade_between(p: SequenceRuleParams, response: Mapping[str, object]) -> SequenceGrade:
    count = response.get("count")
    if not is_strict_int(count):
        return _no("invalid_value")
    want = p.between_count()
    if count == want:
        return _done(_RIGHT)
    ends = [v for v in (p.low, p.high) if v is not None and _on_sequence(p, v)]
    if ends and count - want in (1, len(ends)):
        return _no("included_ends")
    return _no("off_by_one" if abs(count - want) == 1 else "wrong_count")


def _on_sequence(p: SequenceRuleParams, value: int) -> bool:
    here = p.start
    for i in range(_LIMIT + 1):
        if here == value:
            return True
        step = p.rule[i % len(p.rule)]
        here = apply_step(here, step.op, step.n)
        if here > _LIMIT or here < 0:
            return False
    return False


def _grade_until(p: SequenceRuleParams, response: Mapping[str, object]) -> SequenceGrade:
    values = _ints(response.get("terms"))
    if values is None:
        return _no("invalid_value")
    want = p.until_terms()
    if values == want:
        return _done(_RIGHT)
    good = sum(a == b for a, b in zip(values, want, strict=False))
    score = good / max(len(values), len(want))
    if values == want[: len(values)]:
        return _no("stopped_early", score)
    if values[: len(want)] == want:
        return _no("past_min", score)
    return _no("wrong_term", score)


def _grade_open(p: SequenceRuleParams, response: Mapping[str, object]) -> SequenceGrade:
    raw = response.get("sequences")
    if not isinstance(raw, (list, tuple)):
        return _no("invalid_value")
    rows = cast("Sequence[object]", raw)
    if len(rows) != p.sequences:
        return _no("missing" if len(rows) < p.sequences else "invalid_value")
    seqs = [_ints(row) for row in rows]
    if any(s is None for s in seqs):
        return _no("invalid_value")
    done = cast("list[list[int]]", seqs)
    prefix = p.shown_terms()
    if any(s[: len(prefix)] != prefix for s in done):
        return _no("wrong_prefix")
    if any(len(s) < len(prefix) + 2 for s in done):
        return _no("too_short")
    if len({tuple(s) for s in done}) != len(done):
        return _no("same_rule")
    kinds = [continuation_kinds(s, prefix) for s in done]
    if any(not k for k in kinds):
        return SequenceGrade(Verdict(False, sum(bool(k) for k in kinds) / len(kinds), "review"), "review")
    # Each sequence must get a rule of its own.
    for choice in itertools.product(*kinds):
        if len(set(choice)) == len(choice):
            return _done(_RIGHT)
    return _no("same_rule", 0.5)


def grade_sequence(p: SequenceRuleParams, response: object) -> SequenceGrade:
    """Check `response` against `p`; a malformed response is a failed verdict, never an error."""
    if not isinstance(response, Mapping):
        return _no("invalid_value")
    r = cast("Mapping[str, object]", response)
    check = {
        "terms": _grade_terms,
        "alternate": _grade_alternate,
        "between": _grade_between,
        "until": _grade_until,
        "open": _grade_open,
    }[cast("str", p.mode)]
    return check(p, r)


def example_response(p: SequenceRuleParams) -> dict[str, Any]:
    """A correct response."""
    if p.mode == "terms":
        out: dict[str, Any] = {"terms": p.next_terms(p.ask)}
        if p.ask_step:
            out["step"] = [p.rule[0].op, p.rule[0].n]
        return out
    if p.mode == "alternate":
        return {"labels": [[s.op, s.n] for s in p.rule]}
    if p.mode == "between":
        return {"count": p.between_count()}
    if p.mode == "until":
        return {"terms": p.until_terms()}
    return {"sequences": _open_examples(p.shown_terms())[: p.sequences]}


# ---------------------------------------------------------------- generation


def _make(**kwargs: Any) -> SequenceRuleParams:
    return SequenceRuleParams.model_validate(kwargs)


def _random_params(mode: str | None, rng: random.Random) -> SequenceRuleParams:
    mode = mode or rng.choice(("terms", "terms", "terms", "alternate"))
    shown, ask = rng.randint(3, 5), rng.randint(2, 3)
    if mode == "open":
        return _make(mode="open", start=1, rule=[{"op": "\u00d7", "n": 2}], shown=3)
    if mode == "between":
        even = rng.randrange(2)
        low = rng.randrange(0, 30, 2) + even
        high = low + rng.randrange(6, 20, 2)
        return _make(mode="between", start=even, rule=[{"op": "+", "n": 2}], low=low, high=high, shown=3)
    if mode == "until":
        n = rng.randint(2, 5)
        start = rng.randint(2 * n + 1, 30)
        return _make(mode="until", start=start, rule=[{"op": "\u2212", "n": n}], shown=1)
    if mode == "alternate":
        up, down = rng.randint(2, 6), rng.randint(1, 3)
        steps = [{"op": "+", "n": up}, {"op": "\u2212", "n": down}]
        if rng.random() < 0.5:
            steps.reverse()
        return _make(mode="alternate", start=rng.randint(10, 40), rule=steps, shown=rng.randint(4, 6))
    delta = rng.choice((1, 2, 3, 5, 10, -1, -2, -5, 0))  # 0 stands for doubling
    if delta == 0:
        shown = min(shown, 4)  # keeps 2**(shown + ask - 1) under 100
    total = shown + ask
    if delta == 0:
        step: dict[str, Any] = {"op": "\u00d7", "n": 2}
        start = rng.randint(1, max(1, 100 // 2 ** (total - 1)))
    else:
        step = {"op": "+" if delta > 0 else "\u2212", "n": abs(delta)}
        span = abs(delta) * (total - 1)
        start = rng.randint(0, 100 - span) if delta > 0 else rng.randint(span, 100)
    return _make(mode="terms", start=start, rule=[step], shown=shown, ask=ask, ask_step=rng.random() < 0.3)


def _stimulus(p: SequenceRuleParams) -> dict[str, Any]:
    out: dict[str, Any] = {"kind": "sequence_rule", "mode": p.mode, "display": p.display}
    if p.display == "sentences":
        n = p.rule[0].n
        out["sentences"] = [[p.start, n + i, p.start - n - i] for i in range(p.shown)]
        out["ask"] = p.ask
        out["start"] = p.start
        out["next_subtrahend"] = n + p.shown
        return out
    out["terms"] = [p.start] if p.mode == "until" else p.shown_terms()
    if p.mode == "terms":
        out["ask"] = p.ask
        out["ask_step"] = p.ask_step
    if p.mode == "between":
        out["low"], out["high"] = p.low, p.high
    if p.mode == "until":
        out["min"] = p.min
    if p.mode == "open":
        out["sequences"] = p.sequences
    return out


def _prompt(p: SequenceRuleParams) -> str:
    if p.mode == "alternate":
        return "Two steps take turns. Say what each one does."
    if p.mode == "between":
        return f"Count the numbers in this pattern between {p.low} and {p.high}, not counting {p.low} or {p.high}."
    if p.mode == "until":
        step = " then ".join(str(s.n) for s in p.rule)
        if p.min:
            return f"Keep taking away {step} until the next number would be less than {p.min}."
        return f"Keep taking away {step} until you cannot go on."
    if p.mode == "open":
        return f"Continue the pattern in {p.sequences} different ways."
    if p.display == "sentences":
        return "Carry on the take-away pattern."
    return "Carry on the pattern." + (" Then write the step." if p.ask_step else "")


class SequenceRuleGenerator:
    """Native generator for `strata.maths.sequence_rule@1`."""

    ref = "strata.maths.sequence_rule"
    version = 1

    @property
    def ParamsModel(self) -> type[BaseModel]:
        return SequenceRuleParams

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
        return frozenset({"ask"})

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
        p = cast("SequenceRuleParams", params)
        if not p.rule:
            p = _random_params(p.mode, rng)
        fmt = {"ask": p.ask}
        prompt = format_text(wording.prompt, _prompt(p), fmt)
        say = format_text(wording.say, prompt, fmt)
        return BuiltRound(
            prompt=prompt, say=say, answer=None, stimulus=_stimulus(p), key={"params": p.model_dump(mode="json")}
        )

    def check(self, key: Mapping[str, Any], response: Mapping[str, Any]) -> Verdict:
        return grade_sequence(SequenceRuleParams.model_validate(key["params"]), response).verdict

    def sample_responses(self, built: BuiltRound, key: Mapping[str, Any]) -> SampleResponses:
        del built
        p = SequenceRuleParams.model_validate(key["params"])
        good = example_response(p)
        bad: dict[str, Any]
        if p.mode in ("terms", "until"):
            values = list(cast("list[int]", good["terms"]))
            bad = {**good, "terms": [values[0] + 1, *values[1:]]}
        elif p.mode == "alternate":
            bad = {"labels": [[s.op, s.n + 1] for s in p.rule]}
        elif p.mode == "between":
            bad = {"count": cast("int", good["count"]) + 7}
        else:
            bad = {"sequences": [cast("list[list[int]]", good["sequences"])[0]] * p.sequences}
        reason = grade_sequence(p, bad).verdict.reason
        traps = (TrapResponse(response=bad, misconception=reason),) if reason else ()
        return SampleResponses(valid=(good,), invalid=({}, {next(iter(good)): "bad"}), traps=traps)

    def verify_round(self, built: BuiltRound, key: Mapping[str, Any]) -> list[str]:
        issues: list[str] = []
        p = SequenceRuleParams.model_validate(key["params"])
        verdict = grade_sequence(p, example_response(p)).verdict
        if not verdict.correct:
            issues.append(f"The example response is not accepted ({verdict.reason}).")
        if {"rule", "step", "answers", "count"} & set(built.stimulus):
            issues.append("Stimulus must not leak the rule or answer.")
        return issues
