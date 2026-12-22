"""The settable clock (`strata_python.clock`) and its `manipulatives` variant."""

# ruff: noqa: S311
from __future__ import annotations

import random
from typing import Any

import pytest
from pydantic import ValidationError

from strata_python.clock import ClockSpec, example_response, grade, stimulus
from strata_python.maths.manipulatives import ManipulativesGenerator, ManipulativesParams
from strata_python.templates.model import EmptyModel, Step, VerificationContext, Wording

NINE = ClockSpec.model_validate({"target": {"hour": 9, "minute": 0}})


def _set(hour: object, minute: object = 0, kind: str = "set") -> dict[str, Any]:
    return {"hour": hour, "minute": minute, "events": [{"t": 1, "input": "touch", "type": kind}]}


def test_worked_example() -> None:
    assert grade(NINE, _set(9)).correct
    assert grade(NINE, _set(21)).correct
    assert grade(NINE, _set(1)).reason == "wrong_hour"
    assert grade(NINE, _set(12, 45)).reason == "hands_swapped"
    assert grade(NINE, _set(9, 15)).reason == "invalid_value"
    assert grade(NINE, {"hour": 12, "minute": 0, "events": []}).reason == "empty"
    assert grade(NINE, {}).reason == "empty"
    assert grade(NINE, _set(12)).reason == "wrong_hour"  # moved and put back


@pytest.mark.parametrize("bad", [_set("9"), _set(True), _set(24), _set(9, 60), {"hour": 9, "minute": 0, "events": 3}])
def test_malformed(bad: dict[str, Any]) -> None:
    assert grade(NINE, bad).reason == "invalid_value"


def test_target_equal_to_the_start_needs_done() -> None:
    noon = ClockSpec.model_validate({"target": {"hour": 12}})
    assert grade(noon, {"hour": 12, "minute": 0, "events": []}).reason == "empty"
    assert grade(noon, _set(12, kind="done")).correct
    assert grade(noon, example_response(noon)).correct


def test_hour_hand_only() -> None:
    spec = ClockSpec.model_validate({"target": {"hour": 6}, "hands": "hour"})
    assert grade(spec, _set(6)).correct
    assert grade(spec, _set(12, 30)).reason == "invalid_value"


def test_stimulus_hides_the_target() -> None:
    shown = stimulus(NINE)
    assert shown["clock"] == {"numerals": [12, 3, 6, 9], "hour": 12, "minute": 0}
    assert "target" not in shown
    assert "9" not in shown["prompt"]


@pytest.mark.parametrize(
    "bad",
    [
        {"target": {"hour": 0}},
        {"target": {"hour": 9, "minute": 30}},
        {"target": {"hour": 9}, "step_minutes": 30},
        {"target": {"hour": 9}, "prompt": "x" * 201},
    ],
)
def test_bad_specs(bad: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        ClockSpec.model_validate(bad)


def test_generator_variant() -> None:
    gen = ManipulativesGenerator()
    for seed in range(50):
        for params in (
            ManipulativesParams(variant="clock"),
            ManipulativesParams(variant="clock", clock=NINE),
        ):
            built = gen.generate(
                VerificationContext(), params, EmptyModel(), Wording(), Step(label="s", scaffolding="independent"),
                random.Random(seed),
            )  # fmt: skip
            assert gen.verify_round(built, built.key) == []
            samples = gen.sample_responses(built, built.key)
            assert all(gen.check(built.key, r).correct for r in samples.valid)
            assert not any(gen.check(built.key, r).correct for r in samples.invalid)
            for trap in samples.traps:
                assert gen.check(built.key, trap.response).reason == trap.misconception
    with pytest.raises(ValidationError):
        ManipulativesParams(variant="top_up", clock=NINE)
