"""`strata.maths.sequence_rule@1`: the spec's examples, acceptance checks and edge cases."""

from __future__ import annotations

import json
import random
from typing import Any

import pytest
from pydantic import ValidationError

from strata_python.maths.sequence_rule import (
    SequenceRuleGenerator,
    SequenceRuleParams,
    continuation_kinds,
    example_response,
    grade_sequence,
)
from strata_python.templates.model import BuiltRound, EmptyModel, Step, VerificationContext, Wording

GEN = SequenceRuleGenerator()
DOUBLE = [{"op": "\u00d7", "n": 2}]


def _params(**kw: Any) -> SequenceRuleParams:
    return SequenceRuleParams.model_validate(kw)


def _build(p: SequenceRuleParams, seed: int = 0) -> BuiltRound:
    step = Step(label="x", scaffolding="independent")
    return GEN.generate(VerificationContext(), p, EmptyModel(), Wording(), step, random.Random(seed))  # noqa: S311


def _reason(p: SequenceRuleParams, response: object) -> str | None:
    verdict = grade_sequence(p, response).verdict
    assert verdict.correct or verdict.reason
    return None if verdict.correct else verdict.reason


@pytest.mark.parametrize("mode", [None, "terms", "alternate", "between", "until", "open"])
def test_seed_sweep(mode: str | None) -> None:
    p = _params(mode=mode)
    for seed in range(500):
        built = _build(p, seed)
        assert GEN.verify_round(built, built.key) == []
        samples = GEN.sample_responses(built, built.key)
        assert all(GEN.check(built.key, r).correct for r in samples.valid), (seed, built.stimulus)
        assert not any(GEN.check(built.key, r).correct for r in samples.invalid)
        for trap in samples.traps:
            assert not GEN.check(built.key, trap.response).correct
        assert "rule" not in built.stimulus
        assert all(0 <= t <= 100 for t in built.stimulus.get("terms", []))
        assert all(0 <= t <= 100 for t in samples.valid[0].get("terms", []))
        if seed < 20:
            assert _build(p, seed) == built
            json.dumps(built.stimulus)


def test_worked_example_doubling() -> None:
    p = _params(mode="terms", start=1, rule=DOUBLE, shown=4, ask=2, ask_step=True)
    assert _build(p).stimulus["terms"] == [1, 2, 4, 8]
    assert _reason(p, {"terms": [16, 32], "step": ["\u00d7", 2]}) is None
    assert _reason(p, {"terms": [16, 32], "step": ["x", 2]}) is None
    assert _reason(p, {"terms": [12, 16], "step": ["\u00d7", 2]}) == "added_instead_of_doubled"
    assert _reason(p, {"terms": [16, 32], "step": ["+", 8]}) == "wrong_step"
    assert _reason(p, {"terms": [16, 32]}) == "missing_step"


def test_worked_example_until() -> None:
    p = _params(mode="until", start=7, rule=[{"op": "\u2212", "n": 2}], shown=1)
    assert _reason(p, {"terms": [5, 3, 1]}) is None
    assert _reason(p, {"terms": [5, 3]}) == "stopped_early"
    assert _reason(p, {"terms": [5, 3, 1, -1]}) == "past_min"
    assert _reason(p, {"terms": [6, 3, 1]}) == "wrong_term"
    assert _reason(p, {"terms": []}) == "stopped_early"


def test_terms_extra_and_missing() -> None:
    p = _params(mode="terms", start=20, rule=[{"op": "\u2212", "n": 5}], shown=2, ask=2)
    assert _reason(p, {"terms": [10, 5]}) is None
    assert _reason(p, {"terms": [10, 5, 0]}) is None
    assert _reason(p, {"terms": [10, 5, 0, -5]}) == "too_many"  # nothing below 0
    assert _reason(p, {"terms": [10]}) == "missing"
    assert _reason(p, {"terms": [10, 5, 1]}) is not None
    assert _reason(p, {"terms": [20, 5]}) == "wrong_direction"


def test_trailing_empty_boxes_are_not_answers() -> None:
    p = _params(mode="terms", start=1, rule=DOUBLE, shown=4, ask=2)
    assert _reason(p, {"terms": [16, 32, None, None]}) is None
    assert _reason(p, {"terms": [16, None]}) == "missing"
    assert _reason(p, {"terms": [None, 32]}) == "invalid_value"


def test_sentences_count_down() -> None:
    p = _params(mode="terms", start=11, rule=[{"op": "\u2212", "n": 2}], shown=1, ask=3, display="sentences")
    stim = _build(p).stimulus
    assert stim["sentences"] == [[11, 2, 9]]
    assert stim["next_subtrahend"] == 3
    assert _reason(p, {"terms": [8, 7, 6]}) is None
    assert _reason(p, {"terms": [8, 7, 6, 5, 4, 3, 2, 1, 0]}) is None
    assert _reason(p, {"terms": [8, 7]}) == "missing"


def test_alternate_labels() -> None:
    rule = [{"op": "+", "n": 3}, {"op": "\u2212", "n": 1}]
    p = _params(mode="alternate", start=10, rule=rule, shown=4)
    assert _reason(p, {"labels": [["+", 3], ["-", 1]]}) is None
    assert _reason(p, {"labels": [["\u2212", 1], ["+", 3]]}) == "swapped"
    assert _reason(p, {"labels": [["+", 3]]}) == "invalid_value"


def test_between_evens() -> None:
    p = _params(mode="between", start=0, rule=[{"op": "+", "n": 2}], low=8, high=18)
    assert _reason(p, {"count": 4}) is None
    assert _reason(p, {"count": 6}) == "included_ends"
    assert _reason(p, {"count": 3}) == "off_by_one"
    assert _reason(p, {"count": True}) == "invalid_value"


def test_open_three_different_rules() -> None:
    p = _params(mode="open", start=1, rule=DOUBLE, shown=3)
    three = [[1, 2, 4, 8, 16], [1, 2, 4, 7, 11], [1, 2, 4, 1, 2, 4]]
    assert _reason(p, {"sequences": three}) is None
    assert _reason(p, {"sequences": [three[0]] * 3}) == "same_rule"
    assert _reason(p, {"sequences": [three[0], [1, 2, 4, 8, 16, 32], three[1]]}) == "same_rule"
    odd = grade_sequence(p, {"sequences": [three[0], three[1], [1, 2, 4, 5, 9]]})
    assert (odd.status, odd.verdict.correct) == ("review", False)
    assert _reason(p, {"sequences": [three[0], three[1], [1, 2, 4, 8]]}) == "too_short"
    assert _reason(p, {"sequences": [three[0], three[1], [2, 4, 8, 16, 32]]}) == "wrong_prefix"
    assert _reason(p, {"sequences": three[:2]}) == "missing"
    assert continuation_kinds([1, 2, 4, 7, 11], [1, 2, 4]) == {"growing"}


@pytest.mark.parametrize("mode", ["terms", "alternate", "between", "until", "open"])
def test_hostile_responses(mode: str) -> None:
    built = _build(_params(mode=mode), 2)
    key = next(iter(GEN.sample_responses(built, built.key).valid[0]))
    bads: tuple[object, ...] = (None, "x", [True], [1.5], [float("nan")], [[1]], [[["+"], 1]], [["+", 10**99]], {})
    for bad in (*bads, list(range(5000))):
        assert not GEN.check(built.key, {key: bad}).correct
    assert not grade_sequence(SequenceRuleParams.model_validate(built.key["params"]), None).verdict.correct


@pytest.mark.parametrize(
    "kw",
    [
        {"mode": "terms", "start": 3, "rule": [{"op": "\u2212", "n": 5}]},
        {"mode": "terms", "start": 3, "rule": [{"op": "\u00d7", "n": 3}]},
        {"mode": "until", "start": 1, "rule": [{"op": "\u2212", "n": 2}]},
        {"mode": "until", "start": 9, "rule": [{"op": "+", "n": 2}]},
        {"mode": "between", "start": 0, "rule": [{"op": "\u00d7", "n": 2}], "low": 1, "high": 9},
        {"mode": "between", "start": 0, "rule": [{"op": "+", "n": 0}], "low": 1, "high": 9},
        {"mode": "alternate", "start": 5, "rule": [{"op": "+", "n": 1}]},
        {"start": 1, "rule": DOUBLE},
    ],
)
def test_invalid_params(kw: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        SequenceRuleParams.model_validate(kw)


def test_open_example_gives_three_sequences() -> None:
    p = _params(mode="open", start=1, rule=DOUBLE, shown=3)
    assert len(example_response(p)["sequences"]) == 3
