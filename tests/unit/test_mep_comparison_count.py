"""`strata.maths.comparison_count@1`: worked examples, the spec's acceptance checks, hostile input and a seed sweep."""

# ruff: noqa: S311
from __future__ import annotations

import json
import random
import re
from typing import Any, get_args

import pytest
from pydantic import ValidationError

from strata_python.maths.comparison_count import (
    SIGNS,
    ComparisonCountGenerator,
    ComparisonCountGeneratorParams,
    ComparisonCountParams,
    Op,
    check_comparison_count,
    example_comparison_count,
    generate_comparison_count,
)
from strata_python.templates.model import EmptyModel, Step, VerificationContext, Wording

GEN = ComparisonCountGenerator()


def P(items: list[tuple[str, int]], **ask: Any) -> ComparisonCountParams:
    return ComparisonCountParams.model_validate(
        {"items": [{"id": i, "label": i, "count": c} for i, c in items], "ask": ask}
    )


def build(seed: int, **params: Any) -> Any:
    return GEN.generate(
        VerificationContext(),
        ComparisonCountGeneratorParams.model_validate(params),
        EmptyModel(),
        Wording(),
        Step(label="s", scaffolding="independent"),
        random.Random(seed),
    )


def test_worked_example_compare() -> None:
    q = P([("apples", 5), ("snails", 3)], op="compare", ids=[["apples"], ["snails"]], direction="more")
    assert check_comparison_count(q, {"side": "a", "difference": 2}).correct
    wrong = check_comparison_count(q, {"side": "a", "difference": 5})
    assert (wrong.correct, wrong.score, wrong.reason) == (False, 0.5, "gave_larger_count")
    swapped = check_comparison_count(q, {"side": "b", "difference": 2})
    assert (swapped.correct, swapped.reason) == (False, "wrong_side")


def test_worked_example_signs() -> None:
    q = P([("g1", 3), ("g2", 5)], op="signs", ids=["g1", "g2"], signs=list(SIGNS))
    empty: dict[str, Any] = {"signs": [[]]}
    assert check_comparison_count(q, {"signs": [["<", "≠"]]}).correct
    assert check_comparison_count(q, {"signs": [["<"]]}).correct
    assert check_comparison_count(q, {"signs": [["<", "≥"]]}).reason == "false_sign"
    assert check_comparison_count(q, empty).reason == "empty_box"
    assert not check_comparison_count(q, {"signs": [["<", "<"]]}).correct
    strict = q.model_copy(update={"require_all": True})
    assert check_comparison_count(strict, {"signs": [["<"]]}).reason == "missing_sign"
    assert check_comparison_count(strict, {"signs": [["<", "≤", "≠"]]}).correct


def test_tie_accepts_only_same() -> None:
    q = P([("a", 4), ("b", 4)], op="compare", ids=[["a"], ["b"]], direction="fewer")
    assert example_comparison_count(q) == {"side": "same", "difference": 0}
    assert check_comparison_count(q, {"side": "same"}).correct
    assert not check_comparison_count(q, {"side": "a", "difference": 0}).correct


def test_fewer_and_sides_of_several_items_without_difference() -> None:
    q = P([("a", 1), ("b", 2), ("c", 9)], op="compare", ids=[["a", "b"], ["c"]], direction="fewer", difference=False)
    assert example_comparison_count(q) == {"side": "a"}
    assert check_comparison_count(q, {"side": "a"}).correct


def test_zero_counts_extremes_ties_and_empty_relative() -> None:
    q = P([("a", 0), ("b", 0), ("c", 2)], op="extreme", direction="least")
    assert check_comparison_count(q, {"ids": ["b", "a"]}).correct
    assert check_comparison_count(q, {"ids": ["a"]}).reason == "missing"
    assert not check_comparison_count(q, {"ids": ["a", "a", "b"]}).correct
    none = P([("a", 2), ("b", 5)], op="relative", ref="b", direction="more")
    assert example_comparison_count(none) == {"ids": []}
    assert check_comparison_count(none, {"ids": []}).correct
    assert check_comparison_count(none, {"ids": ["a"]}).reason == "extra"


def test_count_where_total_and_possible() -> None:
    items = [
        {"id": "r", "label": "red balls", "count": 3, "attributes": {"colour": "red"}},
        {"id": "w", "label": "plain balls", "count": 1, "attributes": {"colour": "none"}},
    ]
    count = ComparisonCountParams.model_validate({"items": items, "ask": {"op": "count", "where": {"colour": "red"}}})
    assert example_comparison_count(count) == {"n": 3}
    possible = ComparisonCountParams.model_validate(
        {"items": items, "ask": {"op": "possible", "where": {"colour": "none"}, "target": 2}}
    )
    assert check_comparison_count(possible, {"possible": False}).correct
    assert not check_comparison_count(possible, {"possible": 0}).correct
    total = P([("a", 3), ("b", 2)], op="total", target=8)
    assert check_comparison_count(total, {"n": 3}).correct
    assert check_comparison_count(total, {"n": 5}).reason == "gave_the_part"


def test_make_more_and_fewer() -> None:
    fewer = P([("a", 5)], op="make", target=5, direction="fewer")
    assert all(check_comparison_count(fewer, {"n": n}).correct for n in range(5))
    assert check_comparison_count(fewer, {"n": 5}).reason == "not_strict"
    more = P([("a", 5)], op="make", target=19, direction="more")
    assert check_comparison_count(more, {"n": 20}).correct
    assert not check_comparison_count(more, {"n": 21}).correct
    for bad in ({"target": 0, "direction": "fewer"}, {"target": 20, "direction": "more"}):
        with pytest.raises(ValidationError):
            P([("a", 5)], op="make", **bad)


def test_match_accepts_chains_in_any_order() -> None:
    q = P([("a", 2), ("b", 3), ("c", 2), ("d", 2)], op="match")
    assert check_comparison_count(q, {"pairs": [["d", "a"], ["c", "d"]]}).correct
    assert check_comparison_count(q, {"pairs": [["a", "c"]]}).reason == "unconnected"
    assert check_comparison_count(q, {"pairs": [["a", "b"]]}).reason == "unequal_pair"
    assert check_comparison_count(q, {"pairs": [["a", "a"]]}).reason == "invalid_value"


def test_lengths_and_counts_as_stated_by_l034_and_l053() -> None:
    lengths = ComparisonCountParams.model_validate(
        {
            "items": [
                {"id": "brown", "label": "brown", "magnitude": {"length": 80}},
                {"id": "red", "label": "red", "magnitude": {"length": 40}},
            ],
            "ask": {"op": "extreme", "dimension": "length", "direction": "most"},
        }
    )
    assert check_comparison_count(lengths, {"ids": ["brown"]}).correct
    more = P([("a", 5), ("b", 4)], op="compare", ids=[["a"], ["b"]], direction="more")
    assert check_comparison_count(more, {"side": "a", "difference": 1}).correct


@pytest.mark.parametrize(
    "bad",
    [
        {"op": "compare", "ids": ["a", "b"]},
        {"op": "count", "ids": ["zz"]},
        {"op": "extreme"},
        {"op": "relative", "direction": "more"},
        {"op": "possible"},
        {"op": "match"},
        {"op": "total", "target": 1},
        {"op": "signs", "ids": ["a"]},
    ],
)
def test_bad_params(bad: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        P([("a", 2), ("b", 3)], **bad)


@pytest.mark.parametrize("junk", [True, 6.0, "6", None, float("nan"), 10**30, [6], {"n": 6}, -1])
def test_hostile_values_never_raise(junk: object) -> None:
    for op in get_args(Op):
        q = generate_comparison_count(random.Random(3), op)
        key = {"question": q.model_dump(mode="json")}
        response: dict[str, Any] = dict.fromkeys(("n", "side", "difference", "ids", "possible", "signs", "pairs"), junk)
        # A bool is a real answer to "can they be?".
        if not (op == "possible" and isinstance(junk, bool)):
            assert not GEN.check(key, response).correct


@pytest.mark.parametrize("op", get_args(Op))
def test_seed_sweep(op: Op) -> None:
    for seed in range(150):
        built = build(seed, op=op)
        assert GEN.verify_round(built, built.key) == []
        samples = GEN.sample_responses(built, built.key)
        for good in samples.valid:
            assert GEN.check(built.key, good).correct
        for trap in samples.traps:
            verdict = GEN.check(built.key, trap.response)
            assert (verdict.correct, verdict.reason) == (False, trap.misconception)
        for bad in samples.invalid:
            assert not GEN.check(built.key, bad).correct
        assert build(seed, op=op) == built
        json.dumps(built.stimulus)
        # No count is printed: the only numbers in words are a target the question states.
        target = built.key["question"]["ask"]["target"]
        assert set(re.findall(r"\d+", built.prompt)) <= {str(target)}


def test_require_all_is_told_to_the_learner() -> None:
    from strata_python.maths.comparison_count import ComparisonCountGenerator, ComparisonCountParams

    items = [{"id": i, "label": i, "count": n} for i, n in (("a", 3), ("b", 5))]
    for every, words in ((True, "Put every true sign"), (False, "Put a true sign")):
        q = ComparisonCountParams.model_validate(
            {"items": items, "ask": {"op": "signs", "signs": ["<", ">", "="]}, "require_all": every}
        )
        stimulus = ComparisonCountGenerator().stimulus(q, random.Random(1))
        assert stimulus["prompt"].startswith(words)
        assert stimulus["require_all"] is every


@pytest.mark.parametrize("seed", range(30))
def test_easy_options_shape_the_random_question(seed: int) -> None:
    q = generate_comparison_count(random.Random(seed), "count", groups=2, max_count=5, ask_one=True)
    assert len(q.items) == 2
    assert all(1 <= (i.count or 0) <= 5 for i in q.items)
    (one,) = q.ask.ids
    assert GEN.stimulus(q, random.Random(seed))["prompt"] == f"How many {one}s are there?"
    assert example_comparison_count(q) == {"n": q.item(str(one)).count}
    c = generate_comparison_count(random.Random(seed), "compare", max_count=5, difference=False)
    assert set(example_comparison_count(c)) == {"side"}
    assert all((i.count or 0) <= 5 for i in c.items)
    e = generate_comparison_count(random.Random(seed), "extreme", dimension="count")
    assert e.ask.dimension == "count"


def test_generator_params_reach_the_question() -> None:
    params = ComparisonCountGeneratorParams(op="count", groups=2, max_count=3, ask_one=True)
    q = GEN.question(params, random.Random(1))
    assert len(q.items) == 2
    assert len(q.ask.ids) == 1


@pytest.mark.parametrize("op", ["extreme", "relative"])
def test_a_fixed_length_dimension_gives_every_item_a_length(op: Op) -> None:
    q = generate_comparison_count(random.Random(3), op, dimension="length")
    assert q.ask.dimension == "length"
    assert all(i.magnitude and i.magnitude.length for i in q.items)
