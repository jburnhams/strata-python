"""`strata.maths.part_whole@1`: the spec's examples and acceptance checks."""

# ruff: noqa: PT018
# Compact compound asserts are the point here.

# ruff: noqa: S311
from __future__ import annotations

import itertools
import random
from typing import Any

import pytest
from pydantic import ValidationError

from strata_python.maths.part_whole import (
    PartWholeGenerator,
    PartWholeGeneratorParams,
    PartWholeParams,
    accepts,
    check_part_whole,
    example,
    fact_keys,
    feedback,
    is_impossible,
    row_solutions,
)
from strata_python.templates.model import EmptyModel, Step, VerificationContext, Wording

GEN = PartWholeGenerator()
MODES = ("facts", "share", "triple", "tens-units", "equal-strips", "complement", "bridge")


STEP = Step(label="s", scaffolding="independent")


def P(**kw: Any) -> PartWholeParams:
    return PartWholeParams.model_validate(kw)


def facts(*rows: str) -> dict[str, Any]:
    return {"facts": [[int(t) if t.isdigit() else t for t in row.split()] for row in rows]}


def test_worked_facts() -> None:
    p = P(mode="facts", whole=5, parts=[2, 3], required_facts=4)
    assert accepts(p, facts("2 + 3 = 5", "3 + 2 = 5", "5 - 2 = 3", "5 - 3 = 2"))
    v = check_part_whole(p, facts("2 + 3 = 5", "3 + 2 = 5", "5 = 2 + 3", "5 - 2 = 3"))
    assert not v.correct and v.reason == "repeat" and v.score == 0.75
    assert check_part_whole(p, facts("2 + 3 = 6")).reason == "false_equation"
    assert check_part_whole(p, facts("1 + 4 = 5")).reason == "wrong_numbers"
    assert feedback(p, facts("1 + 4 = 5")) == [("wrong", "Use only 2, 3 and 5")]
    assert feedback(p, facts("2 + 3 = 5", "5 = 2 + 3"))[1] == ("wrong", "You have written that one already")


def test_facts_with_equal_parts_is_capped_and_three_of_four() -> None:
    double = P(mode="facts", whole=4, parts=[2, 2], required_facts=4)
    assert len(fact_keys(2, 2)) == 2
    assert accepts(double, facts("2 + 2 = 4", "4 - 2 = 2"))
    three = P(mode="facts", whole=9, parts=[4, 5], required_facts=3)
    assert accepts(three, facts("9 = 4 + 5", "5 + 4 = 9", "9 - 5 = 4"))
    assert not accepts(three, facts("9 = 4 + 5", "5 + 4 = 9"))


def test_worked_share() -> None:
    p = P(mode="share", whole=2, parts=[None, None], rows=[{"whole": 2, "parts": [None, None]}])
    for good in ([1, 1], [0, 2], [2, 0]):
        assert accepts(p, {"rows": [good]})
    v = check_part_whole(p, {"rows": [[2, 1]]})
    assert not v.correct and v.reason == "wrong_total"
    assert feedback(p, {"rows": [[2, 1]]}) == [("wrong", "2 and 1 make 3, we need 2")]


@pytest.mark.parametrize(
    "extra",
    [
        {"whole": 14, "parts": [None, None], "constraints": {"difference": {"a": 0, "b": 1, "n": 2}}},
        {"whole": 16, "parts": [None, None, None], "constraints": {"parity": ["even", "even", "even"]}},
        {"whole": 12, "parts": [None, None, None], "constraints": {"equal": [[0, 1]], "min_part": 1}},
        {"whole": 9, "parts": [4, None, None], "constraints": {"max_part": 4}},
        {"whole": 10, "parts": [None, None], "constraints": {"fixed": {0: 7}}},
    ],
)
def test_share_agrees_with_brute_force(extra: dict[str, Any]) -> None:
    mode = "triple" if len(extra["parts"]) == 3 else "share"
    p = P(mode=mode, **extra)
    n = len(extra["parts"])
    solutions = set(row_solutions(p, p.all_rows()[0]))
    for combo in itertools.product(range(extra["whole"] + 1), repeat=n):
        assert accepts(p, {"rows": [list(combo)]}) == (combo in solutions)
    assert solutions


def test_impossible() -> None:
    p = P(mode="share", whole=15, parts=[None, None], constraints={"equal": [[0, 1]]}, allow_impossible=True)
    assert is_impossible(p)
    assert example(p) == {"impossible": True}
    assert accepts(p, {"impossible": True})
    assert not accepts(p, {"rows": [[8, 7]]})
    possible = P(mode="share", whole=10, parts=[None, None], allow_impossible=True)
    assert check_part_whole(possible, {"impossible": True}).reason == "is_possible"
    refused = P(mode="share", whole=15, parts=[None, None], constraints={"equal": [[0, 1]]})
    assert check_part_whole(refused, {"impossible": True}).reason == "invalid_value"
    assert not accepts(p, {"impossible": "yes"})


def test_distinct_rows() -> None:
    row = {"whole": 2, "parts": [None, None]}
    p = P(mode="share", rows=[row] * 3, distinct=True)
    assert accepts(p, {"rows": [[0, 2], [1, 1], [2, 0]]})
    assert check_part_whole(p, {"rows": [[0, 2], [1, 1], [1, 1]]}).reason == "repeat"
    assert len(example(p)["rows"]) == 3
    too_many = P(mode="share", rows=[row] * 4, distinct=True, allow_impossible=True)
    assert is_impossible(too_many)


def test_tens_units() -> None:
    two = P(mode="tens-units", whole=2, parts=[None, None])
    assert accepts(two, {"rows": [[2]]}) and accepts(two, {"rows": [[0, 2]]})
    twenty = P(mode="tens-units", whole=20, parts=[None, None])
    for good in ([20, 0], [20], [10, 10]):
        assert accepts(twenty, {"rows": [good]})
    p = P(mode="tens-units", whole=47, parts=[None, None])
    assert accepts(p, {"rows": [[40, 7]]})
    assert check_part_whole(p, {"rows": [[30, 17]]}).reason == "not_tens_and_units"
    assert check_part_whole(p, {"rows": [[7, 40]]}).reason == "not_tens_and_units"


def test_strips_complement_bridge() -> None:
    strips = P(mode="equal-strips", rows=[{"whole": 10, "parts": [None, None]}, {"whole": 20, "parts": [None] * 20}])
    assert accepts(strips, {"rows": [[5, 5], [1] * 20]})
    assert check_part_whole(strips, {"rows": [[6, 4], [1] * 20]}).reason == "unequal_parts"
    comp = P(mode="complement", whole=7, parts=[3, None])
    assert accepts(comp, {"rows": [[3, 4]]})
    assert check_part_whole(comp, {"rows": [[2, 5]]}).reason == "given_changed"
    up = P(mode="bridge", start=8, change=5)
    assert accepts(up, {"rows": [[2, 3]]})
    assert check_part_whole(up, {"rows": [[3, 2]]}).reason == "not_to_ten"
    assert check_part_whole(up, {"rows": [[2, 4]]}).reason == "wrong_total"
    down = P(mode="bridge", start=13, change=-5)
    assert accepts(down, {"rows": [[3, 2]]})


@pytest.mark.parametrize(
    "bad",
    [
        {"mode": "facts", "whole": 5, "parts": [2, 2]},
        {"mode": "share", "whole": 3, "parts": [4, None]},
        {"mode": "share", "whole": 3, "parts": [None] * 5},
        {"mode": "triple", "whole": 3, "parts": [None, None]},
        {"mode": "equal-strips", "rows": [{"whole": 10, "parts": [None] * 3}]},
        {"mode": "complement", "whole": 3, "parts": [None, None]},
        {"mode": "bridge", "start": 3, "change": 2},
        {"mode": "bridge", "start": 10, "change": 2},
        {"mode": "share"},
    ],
)
def test_invalid_params(bad: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        P(**bad)


@pytest.mark.parametrize(
    "response",
    [
        None, [], {}, {"rows": 1}, {"rows": [1]}, {"rows": [[True, 1]]}, {"rows": [[1.0, 1.0]]},
        {"rows": [[float("nan"), 1]]}, {"rows": [[-1, 3]]}, {"rows": [[10**30, 1]]}, {"rows": [[1, 1]] * 1000},
    ],
)  # fmt: skip
def test_hostile(response: object) -> None:
    assert accepts(P(mode="share", whole=2, parts=[None, None]), response) is False
    assert accepts(P(mode="facts", whole=2, parts=[1, 1]), response) is False


@pytest.mark.parametrize("mode", MODES)
def test_seed_sweep(mode: str) -> None:
    params = PartWholeGeneratorParams.model_validate({"mode": mode})
    step = Step(label="s", scaffolding="independent")
    for seed in range(1000):
        built = GEN.generate(VerificationContext(), params, EmptyModel(), Wording(), step, random.Random(seed))
        item = PartWholeParams.model_validate(built.key["item"])
        assert accepts(item, example(item)), seed
        if seed < 100:
            assert GEN.verify_round(built, built.key) == []
            samples = GEN.sample_responses(built, built.key)
            assert all(GEN.check(built.key, v).correct for v in samples.valid)
            assert not any(GEN.check(built.key, v).correct for v in samples.invalid)
            for trap in samples.traps:
                assert GEN.check(built.key, trap.response).reason == trap.misconception
            again = GEN.generate(VerificationContext(), params, EmptyModel(), Wording(), step, random.Random(seed))
            assert again.stimulus == built.stimulus


@pytest.mark.parametrize(
    "constraints", [{"equal": [[-3, 0]]}, {"fixed": {"2": 1}}, {"difference": {"a": 0, "b": 5, "n": 0}}]
)
def test_constraint_indexes_must_be_in_the_row(constraints: dict[str, object]) -> None:
    with pytest.raises(ValueError, match="does not have"):
        PartWholeParams.model_validate({"mode": "share", "whole": 5, "parts": [None, None], "constraints": constraints})


def test_twelve_distinct_rows_with_eleven_answers_is_quick() -> None:
    p = PartWholeParams.model_validate(
        {
            "mode": "share",
            "rows": [{"whole": 10, "parts": [None, None]}] * 12,
            "distinct": True,
            "allow_impossible": True,
        }
    )
    assert is_impossible(p)


def test_enforced_conditions_are_shown() -> None:
    gen = PartWholeGenerator()
    item = PartWholeParams.model_validate(
        {"mode": "share", "whole": 8, "parts": [None, None], "constraints": {"min_part": 1, "parity": ["odd", None]}}
    )
    built = gen.generate(
        VerificationContext(), PartWholeGeneratorParams(item=item), EmptyModel(), Wording(), STEP, random.Random(1)
    )
    assert "at least 1" in built.prompt
    assert "first part must be odd" in built.prompt


@pytest.mark.parametrize("mode", ["facts", "equal-strips", "complement", "bridge", "any"])
def test_max_whole_holds_in_every_mode(mode: str) -> None:
    gen = PartWholeGenerator()
    top = 11 if mode == "bridge" else 10
    params = PartWholeGeneratorParams(mode=mode, max_whole=top)  # type: ignore[arg-type]
    for seed in range(60):
        built = gen.generate(VerificationContext(), params, EmptyModel(), Wording(), STEP, random.Random(seed))
        item = built.key["item"]
        wholes = [item["whole"], *(r["whole"] for r in item["rows"])]
        if item["mode"] == "bridge":
            wholes = [item["start"] + item["change"]]
        assert max(wholes) <= top


def test_bridge_cannot_fit_under_ten() -> None:
    with pytest.raises(ValueError, match="at least 11"):
        PartWholeGeneratorParams(mode="bridge", max_whole=10)
