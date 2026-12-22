"""Word-problem stories: acting a story out after a wrong answer, and sharing rules with more than one answer."""

from __future__ import annotations

import random

import pytest

from strata_python.maths.word_problem_story import (
    StoryParams,
    _make,  # pyright: ignore[reportPrivateUsage]
    _split_columns,  # pyright: ignore[reportPrivateUsage]
    act_out,
    example,
)

TAKE = StoryParams.model_validate(
    {
        "kind": "take",
        "text": ["There are eight ducks.", "Three ducks fly away.", "How many are left?"],
        "quantities": {"a": 8, "b": 3},
        "steps": [{"id": "s1", "op": "-", "args": ["a", "b"]}],
        "unit": "ducks",
    }
)


def test_a_wrong_operation_replays_the_change() -> None:
    assert act_out(TAKE, {"steps": {"s1": {"answer": 11}}}) == {
        "unit": "ducks",
        "acts": [{"sentence": 1, "start": 8, "add": 0, "take": 3, "total": 5}],
        "replay": 1,
    }
    slip = act_out(TAKE, {"steps": {"s1": {"answer": 6}}})
    assert slip is not None
    assert slip["replay"] is None


def test_right_answers_and_sums_are_not_acted() -> None:
    assert act_out(TAKE, example(TAKE)) is None
    share = StoryParams.model_validate(
        {"kind": "split", "text": ["Share 4."], "split": {"total": 4, "fields": ["a", "b"]}}
    )
    assert act_out(share, {}) is None


def test_missing_part_counts_on() -> None:
    p = StoryParams.model_validate(
        {
            "kind": "missing",
            "text": ["Three ducks.", "More swim up.", "Now there are seven."],
            "quantities": {"a": 7, "b": 3},
            "steps": [{"id": "s1", "op": "-", "args": ["a", "b"]}],
        }
    )
    got = act_out(p, "nonsense")
    assert got is not None
    assert got["acts"] == [{"sentence": 1, "start": 3, "add": 4, "take": 0, "total": 7}]


@pytest.mark.parametrize("level", ["reception", "y1"])
def test_every_generated_split_rule_has_two_solutions(level: str) -> None:
    for seed in range(200):
        p = _make("split", "reception" if level == "reception" else "y1", random.Random(seed))  # noqa: S311
        assert p.split is not None
        assert len(_split_columns(p.split, 2)) == 2
