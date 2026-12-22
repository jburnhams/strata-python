from __future__ import annotations

import random
from typing import Any

import pytest
from pydantic import ValidationError

from strata_python.maths.growing_pattern import (
    GrowingPatternGenerator,
    GrowingPatternParams,
    check_growing,
    example_growing,
    first_failing_pair,
)

MODES = ["runs", "differences", "attributes", "one_change", "rule", "free", "explicit", "shade"]


def q(**kw: Any) -> GrowingPatternParams:
    return GrowingPatternParams.model_validate(kw)


@pytest.mark.parametrize("mode", MODES)
def test_examples_pass_and_one_changed_place_fails(mode: str) -> None:
    gen = GrowingPatternGenerator()
    for seed in range(100):
        made = gen.question(gen.params_model.model_validate({"mode": mode}), random.Random(seed))  # noqa: S311
        good = example_growing(made)
        assert check_growing(made, good).correct, (seed, made, good)
        for response, reason in gen.traps(made):
            assert check_growing(made, response).reason == reason, (seed, made)
        stimulus = gen.stimulus(made, random.Random(seed))  # noqa: S311
        assert not {"runs", "diff", "attributes"} & set(stimulus)
        if "rows" in good:
            changed = {**good, "rows": [["zz", *good["rows"][0][1:]], *good["rows"][1:]]}
            assert not check_growing(made, changed).correct, (seed, made)


def test_sticks_and_circles_must_grow() -> None:
    sticks = q(
        mode="runs",
        rows=[
            {
                "runs": [{"item": "|", "start": 1, "step": 2}, {"item": "0", "start": 2, "step": 0}],
                "shown": 3,
                "ask": 12,
            }
        ],
    )
    assert check_growing(sticks, {"rows": [list("|||00|||||00")]}).correct
    assert not check_growing(sticks, {"rows": [list("|00|00|00|00")]}).correct


def test_differences_are_marked_apart_from_the_terms() -> None:
    doubles = q(mode="differences", start=1, diff={"first": 1, "times": 2}, shown=5, ask=4, ask_diffs=True)
    gaps = ["1", "2", "4", "8", "16", "32", "64", "128"]
    terms = ["32", "64", "128", "256"]
    assert check_growing(doubles, {"rows": [terms], "diffs": [gaps]}).correct
    off = check_growing(doubles, {"rows": [terms], "diffs": [["1", *gaps[:-1]]]})
    assert (off.correct, off.reason) == (False, "wrong_difference")
    assert check_growing(doubles, {"rows": [terms]}).reason == "incomplete"


def test_any_rule_that_fits_passes() -> None:
    doubling = q(mode="rule", terms=[1, 2, 4], length=6)
    rising = {"rows": [["7", "11", "16"]], "rules": [[["+", n] for n in range(1, 7)]]}
    assert check_growing(doubling, rising).correct
    assert check_growing(doubling, {"rows": [["8", "16", "32"]], "rules": [[["\u00d7", 2]]]}).correct
    assert check_growing(doubling, {**rising, "rules": [[["+", 1]]]}).reason == "rule_does_not_fit"


def test_two_different_ways_and_no_rule_entry() -> None:
    twice = q(mode="rule", terms=[1, 2, 3], length=5, sequences=2, rule_entry="none")
    assert check_growing(twice, {"rows": [["4", "5"], ["4", "5"]]}).reason == "repeated_sequence"
    assert check_growing(twice, {"rows": [["4", "5"], ["2", "1"]]}).correct
    assert check_growing(twice, {"rows": [["4", "5"], ["90", "7"]]}).reason == "review"


def test_one_change_names_the_first_bad_pair() -> None:
    bank = [{"id": f"{s}-{c}", "shape": s, "colour": c} for s in ("circle", "square") for c in ("red", "blue")]
    row = q(mode="one_change", bank=bank, length=4)
    bad = ["circle-red", "circle-blue", "square-red", "square-blue"]
    assert check_growing(row, {"rows": [bad]}).reason == "two_changes"
    assert first_failing_pair(row, bad) == 1
    with pytest.raises(ValidationError, match="this long"):
        q(mode="one_change", bank=[bank[0], bank[3]], length=4)


def test_a_pattern_of_ones_own_is_never_simply_wrong() -> None:
    free = q(mode="free", tokens=["5", "0"], count_of="5", ask=6)
    odd = {"rows": [["5", "0", "0", "5", "5", "5"]], "count": 4}
    assert check_growing(free, odd).reason == "review"
    assert check_growing(free, {**odd, "count": 1}).reason == "wrong_count"
    assert check_growing(free, {"rows": [["9"] * 6]}).reason == "invalid_value"


def test_a_row_that_makes_nothing_and_a_single_term_are_refused() -> None:
    with pytest.raises(ValidationError, match="more than is shown"):
        q(mode="runs", rows=[{"runs": [{"item": "|", "start": 0, "step": 0}], "shown": 1, "ask": 1}])
    with pytest.raises(ValidationError, match="two or more"):
        q(mode="rule", terms=[5], length=6)
