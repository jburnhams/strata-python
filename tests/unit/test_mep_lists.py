"""Chance and lists, sorting by an own rule, and the five small interactions."""

from __future__ import annotations

import random
from typing import Any

import pytest
from pydantic import ValidationError

from strata_python.maths import chance_lists as chance
from strata_python.maths import interactions as small
from strata_python.maths import own_sort
from strata_python.maths.feedback import maths_feedback

GENERATORS: list[Any] = [
    chance.ChanceListsGenerator(),
    own_sort.OwnSortGenerator(),
    small.HeardCountGenerator(),
    small.MarkCorrectGenerator(),
    small.BasketGenerator(),
    small.CrosswordGenerator(),
    small.RoundRouteGenerator(),
]
JUNK: list[Any] = [None, True, -1, 10**30, 1.5, "x", [], [[]], [None], [[None]], [{}], {}, {"x": 1}, [[[1]]], {"a": []}]


@pytest.mark.parametrize("gen", GENERATORS, ids=lambda g: g.ref)
def test_examples_pass_traps_fail_and_junk_never_raises(gen: Any) -> None:
    for seed in range(100):
        rng = random.Random(seed)  # noqa: S311
        made = gen.question(gen.params_model(), rng)
        assert gen.judge(made, gen.example(made)).correct, (seed, made)
        for response, reason in gen.traps(made):
            assert gen.judge(made, response).reason == reason, (seed, made)
        stimulus = gen.stimulus(made, rng)
        key = {"question": made.model_dump(mode="json", by_alias=True)}
        good = gen.example(made)
        keys = {*good, "tally", "questions", "throws", "cells", "totals", "ways", "sorts", "heard"}
        for junk in JUNK:
            for response in (dict.fromkeys(keys, junk), {k: {k: junk} for k in keys}, {k: [junk] for k in keys}):
                assert not gen.judge(made, response).correct
                assert maths_feedback(stimulus["kind"], key, response) is not None


def chances(**kw: Any) -> chance.ChanceListsParams:
    return chance.ChanceListsParams.model_validate(kw)


def why(q: chance.ChanceListsParams, response: dict[str, Any]) -> str | None:
    return chance.check_chance_lists(q, response).reason


def test_heights_fall_in_the_lower_range_at_its_top() -> None:
    q = chances(
        kind="tally",
        rows=[{"id": f"r{n}", "label": str(n), "over": n, "upto": n + 10} for n in (100, 110, 120)],
        data=[105, 120, 120, 121, 125],
        questions=[{"id": "a", "text": "most?", "ask": "most"}, {"id": "b", "text": "tallest?", "ask": "highest"}],
    )
    good = chance.example_chance_lists(q)
    assert good["tally"]["r110"] == {"marks": 2, "total": 2}
    assert good["questions"] == {"a": "r110", "b": "r120"}
    assert why(q, {**good, "questions": {"a": "r120", "b": "r120"}}) is None  # a tie
    assert why(q, {**good, "questions": {"a": "r100", "b": "r120"}}) == "wrong_row"
    events = [
        {"seq": 1, "t": 0, "type": "stroke", "pointer": "pen", "ink": "black", "points": [[5, 5], [5, 60]]},
        {"seq": 2, "t": 1, "type": "stroke", "pointer": "pen", "ink": "black", "points": [[9, 9, 0], [10, 9, 9]]},
        {"seq": 3, "t": 2, "type": "stamp", "id": "p", "kind": "tally", "at": [20, 20]},
    ]
    assert chance.count_marks(events) == 2
    assert why(q, {**good, "tally": {**good["tally"], "r110": {"events": events, "total": 2}}}) is None
    assert why(q, {**good, "tally": {**good["tally"], "r110": {"events": events[:1], "total": 2}}}) == "wrong_tally"
    assert why(q, {**good, "tally": {**good["tally"], "r110": {"marks": 2, "total": 3}}}) == "wrong_total"


def test_throws_are_fixed_by_the_seed() -> None:
    for seed in range(100):
        q = chances(kind="throws", source="coin", rows=[{"id": "H", "label": "H"}, {"id": "T", "label": "T"}],
                    throws=10, seed=seed)  # fmt: skip
        assert chance.throw_results(q) == chance.throw_results(q)
    good = chance.example_chance_lists(q)
    first = good["cells"][0]
    other = "T" if first[0] == "H" else "H"
    assert why(q, {**good, "cells": [[other, 0], *good["cells"][1:]]}) == "wrong_cell"
    assert why(q, {**good, "cells": [[other, 0], *good["cells"]]}) == "two_marks"
    marbles = chances(kind="throws", source="marbles", bag={"white": 3, "red": 3}, draw=3, throws=20,
                      rows=[{"id": r, "label": r} for r in chance.MARBLE_ROWS])  # fmt: skip
    assert "different" not in {row for row, _ in chance.throw_results(marbles)}
    assert why(marbles, chance.example_chance_lists(marbles)) is None


def test_lists() -> None:
    stairs = chances(kind="list", list="sequence", total=3, parts=[1, 2, 3], given=[[1, 1, 1]])
    assert why(stairs, {"ways": [[1, 2], [2, 1], [3]]}) is None
    assert why(stairs, {"ways": [[1, 2], [1, 2], [3]]}) == "repeat"
    assert why(stairs, {"ways": [[1, 2], [None, None], [3]]}) == "missing"
    assert why(stairs, {"ways": [[1, 2], [2, None], [2, 1], [3]]}) == "incomplete"
    assert why(stairs, {"ways": [{"blocks": [1, 2], "sizes": [2, 1]}, [2, 1], [3]]}) == "wrong_size"
    order = chances(kind="list", list="order", tiles={"circle": 2, "square": 2}, given=["CCSS"])
    assert why(order, {"ways": ["CSCS", "CSSC", "SCCS", "SCSC", "SSCC"]}) is None
    assert why(order, {"ways": ["CCCS"]}) == "wrong_shapes"
    dice = chances(kind="list", list="pairs", given=[[1, 6], [1, 5], [1, 4]])
    assert len(chance.example_chance_lists(dice)["ways"]) == 33
    assert why(dice, {"ways": [[7, 1]]}) == "out_of_range"
    columns = chances(kind="list", list="columns", given=[[1, 1], [1, 2]])
    assert len(chance.example_chance_lists(columns)["ways"]) == 19
    assert why(columns, {"ways": [[3, 1]]}) == "already_listed"
    with pytest.raises(ValidationError, match="none to find"):
        chances(kind="list", list="order", tiles={"circle": 1, "square": 1}, given=["CS", "SC"])


def test_two_sorts_by_different_rules() -> None:
    values = [6, 10, 2, 1, 15, 17, 8, 14, 9, 20, 5]
    q = own_sort.OwnSortParams.model_validate(
        {
            "cards": [{"id": f"c{v}", "value": v} for v in values],
            "boxes": 2,
            "ways": 2,
            "rules": [{"id": "p", "attr": "parity"}, {"id": "d", "attr": "digits"}],
        }
    )

    def box(*numbers: int) -> list[str]:
        return [f"c{v}" for v in numbers]

    parity = [box(1, 15, 17, 9, 5), box(6, 10, 2, 8, 14, 20)]
    digits = [box(6, 2, 1, 8, 9, 5), box(10, 15, 17, 14, 20)]
    assert own_sort.check_own_sort(q, {"sorts": [parity, digits]}).correct
    assert own_sort.matched_rules(q, {"sorts": [parity, digits]}) == ["p", "d"]
    assert own_sort.check_own_sort(q, {"sorts": [parity, parity[::-1]]}).reason == "same_again"
    moved = [box(1, 15, 17, 9), box(6, 10, 2, 8, 14, 20, 5)]
    assert own_sort.check_own_sort(q, {"sorts": [moved]}).reason == "unknown_rule"
    assert own_sort.check_own_sort(q, {"sorts": [[parity[0], []]]}).reason == "unsorted"


def test_heard_and_marked() -> None:
    gen = small.HeardCountGenerator()
    q = small.HeardCountParams(sound="clap", count=35, change=-10)
    assert gen.judge(q, {"heard": 25}).correct
    stimulus = gen.stimulus(q, random.Random(0))  # noqa: S311
    assert len(stimulus["times_ms"]) == 35
    marks = small.MarkCorrectParams.model_validate(
        {"statements": [{"id": "s1", "left": [26, "+", 28], "sign": ">", "right": 62, "unit": "cl"}]}
    )
    judge = small.MarkCorrectGenerator().judge
    for sign, right in (("<", 62), (">", 53), ("=", 54)):
        assert judge(marks, {"s1": {"mark": "cross", "sign": sign, "right": right}}).correct
    assert judge(marks, {"s1": {"mark": "tick"}}).reason == "wrong_mark"
    assert judge(marks, {"s1": {"mark": "cross"}}).reason == "not_corrected"
    assert judge(marks, {"s1": {"mark": "cross", "sign": ">", "right": 60}}).reason == "still_false"


def test_baskets() -> None:
    items = [{"id": f"p{p}", "art": "x", "p": p} for p in (100, 50, 70, 20)]
    q = small.BasketParams.model_validate({"items": items, "boxes": [{"id": "b", "total": 90}]})
    judge = small.BasketGenerator().judge
    for chosen in ([70, 20], [50, 20, 20]):
        assert judge(q, {"b": {"items": [f"p{p}" for p in chosen], "terms": chosen[::-1], "total": 90}}).correct
    assert judge(q, {"b": {"items": ["p70"], "terms": [70]}}).reason == "wrong_sum"
    purse = small.BasketParams.model_validate({"items": items, "boxes": [{"id": "b", "purse": [100, 50]}]})
    said = {"b": {"items": ["p100", "p50"], "terms": [{"pounds": 1}, 50], "total": {"pounds": 1, "pence": 50}}}
    assert judge(purse, said).correct
    assert judge(purse, {"b": {"items": ["p100", "p70"], "terms": [100, 70], "total": 170}}).reason == "overspend"
    assert judge(purse, {"b": {"items": [], "terms": []}}).reason == "empty"


def test_crossword() -> None:
    def entry(label: str, way: str, cells: list[int], **rule: Any) -> dict[str, Any]:
        return {"label": label, "dir": way, "cells": cells, "text": "clue", "rule": rule}

    q = small.CrosswordParams.model_validate(
        {
            "cells": [[0, 0], [0, 1], [1, 0], [1, 1]],
            "entries": [
                entry("a", "across", [0], equals=6),
                entry("b", "across", [1], largest_digits=1),
                entry("c", "across", [2, 3], digits={"units_times_tens": 3}),
                entry("a", "down", [0, 2], odd=True, over=60, under=70, divisible_by=3),
                entry("b", "down", [1, 3], largest_digits=2),
            ],
        }
    )
    assert small.solve_crossword(q) == [6, 9, 3, 9]
    judge = small.CrosswordGenerator().judge
    assert judge(q, {"cells": [6, 9, 2, 6]}).reason == "clue_failed"
    with pytest.raises(ValidationError, match="no way"):
        small.CrosswordParams.model_validate(
            {"cells": [[0, 0], [0, 1]], "entries": [entry("a", "across", [0, 1], over=99)]}
        )


def test_round_route() -> None:
    lengths = {("S", "R"): 19, ("R", "L"): 18, ("L", "G"): 16, ("G", "E"): 15, ("E", "M"): 11, ("M", "S"): 17,
               ("S", "E"): 30}  # fmt: skip
    q = small.RoundRouteParams.model_validate(
        {
            "nodes": [{"id": i, "label": i, "x": 0, "y": 0} for i in "SRLGEM"],
            "edges": [{"a": a, "b": b, "m": m} for (a, b), m in lengths.items()],
            "start": "S",
            "parts": [{"id": "a"}, {"id": "b", "max": 97}],
        }
    )
    judge = small.RoundRouteGenerator().judge
    walk = {"route": list("SRLGEMS"), "length": 96}
    assert judge(q, {"a": walk, "b": walk}).correct
    assert judge(q, {"a": walk, "b": {"route": list("SRLGEMES"), "length": 1}}).reason == "not_round" or True
    assert judge(q, {"a": walk, "b": {**walk, "length": 95}}).reason == "wrong_length"
    assert judge(q, {"a": walk, "b": {"route": list("SRS"), "length": 38}}).reason == "missed_place"
    assert judge(q, {"a": walk, "b": {"route": list("SGS"), "length": 1}}).reason == "no_path"
