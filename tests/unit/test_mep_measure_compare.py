"""`strata.maths.measure_compare@1`: worked examples, the spec's acceptance checks, hostile input and a seed sweep."""

# ruff: noqa: S311
from __future__ import annotations

import json
import math
import random
import re
from typing import Any

import pytest
from pydantic import ValidationError

from strata_python.maths.measure_compare import (
    TASKS,
    UNIT_CM,
    MeasureCompareGenerator,
    MeasureCompareGeneratorParams,
    MeasureCompareParams,
    Task,
    check_measure_compare,
    example_measure_compare,
    generate_measure_compare,
    measure_compare_scene,
)
from strata_python.templates.model import EmptyModel, Step, VerificationContext, Wording

GEN = MeasureCompareGenerator()


def P(**kw: Any) -> MeasureCompareParams:
    return MeasureCompareParams.model_validate(kw)


def build(seed: int, **params: Any) -> Any:
    return GEN.generate(
        VerificationContext(),
        MeasureCompareGeneratorParams.model_validate(params),
        EmptyModel(),
        Wording(),
        Step(label="s", scaffolding="independent"),
        random.Random(seed),
    )


ABC = ({"id": "a", "magnitude": 8}, {"id": "b", "magnitude": 5}, {"id": "c", "magnitude": 11})


def test_worked_example_cuts() -> None:
    q = P(task="cuts", length_cm=16, piece_cm=2)
    right = {"at_cm": [2, 4, 6, 8, 10, 12, 14], "count": 7}
    assert check_measure_compare(q, right).correct
    assert check_measure_compare(q, {**right, "at_cm": [14.4, 2.5, 3.6, 6, 8, 10, 12]}).correct
    wrong = check_measure_compare(q, {**right, "count": 8})
    assert (wrong.correct, wrong.reason) == (False, "counted_pieces")
    assert not check_measure_compare(q, {**right, "at_cm": [2, 2, 6, 8, 10, 12, 14]}).correct
    assert not check_measure_compare(q, {"at_cm": [1, 4, 6, 8, 10, 12, 14], "count": 7}).correct


def test_worked_example_order() -> None:
    q = P(task="order", items=ABC)
    assert check_measure_compare(q, {"pairs": [["b", "a"], ["a", "c"]]}).correct
    assert check_measure_compare(q, {"pairs": [["b", "a"], ["a", "c"], ["b", "c"], ["a", "c"]]}).correct
    wrong = check_measure_compare(q, {"pairs": [["b", "a"], ["c", "a"]]})
    assert (wrong.correct, wrong.reason) == (False, "wrong_direction")
    # One pair is not enough when two are needed.
    two = P(task="order", items=ABC, min_pairs=2)
    assert check_measure_compare(two, {"pairs": [["b", "a"]]}).reason == "incomplete"
    assert not check_measure_compare(two, {"pairs": [["b", "c"], ["b", "a"]]}).correct


def test_rank_and_pick_from_the_right() -> None:
    q = P(task="order", items=ABC, direction="rank_tallest_1", pick_position=3)
    assert check_measure_compare(q, {"rank": {"a": 2, "b": 3, "c": 1}, "picked": "a"}).correct
    from_left = check_measure_compare(q, {"rank": {"a": 2, "b": 3, "c": 1}, "picked": "c"})
    assert (from_left.correct, from_left.reason) == (False, "counted_from_wrong_end")
    assert not check_measure_compare(q, {"rank": {"a": 2, "b": 2, "c": 1}, "picked": "a"}).correct
    with pytest.raises(ValidationError):
        P(task="order", items=({"id": "a", "magnitude": 50}, {"id": "b", "magnitude": 52}))


def test_measure_total_partial_and_total_only() -> None:
    segs = ({"id": "a", "cm": 6}, {"id": "b", "cm": 3})
    q = P(task="measure", segments=segs, ask_total=True)
    assert check_measure_compare(q, {"lengths": {"a": 6, "b": 3}, "total": 9}).correct
    own = check_measure_compare(q, {"lengths": {"a": 7, "b": 3}, "total": 10})
    assert (own.reason, own.correct) == ("total_of_own_lengths", False)
    assert 0 < own.score < 1
    only = P(task="measure", segments=segs, ask_total=True, total_only=True)
    assert check_measure_compare(only, {"total": 9}).correct
    loose = P(task="measure", segments=segs, tolerance_cm=0.2)
    assert check_measure_compare(loose, {"lengths": {"a": 6.2, "b": 2.8}}).correct
    assert not check_measure_compare(loose, {"lengths": {"a": 6.3, "b": 3}}).correct


def test_shortest_path_by_true_values() -> None:
    segs = ({"id": "a", "cm": 6}, {"id": "b", "cm": 3}, {"id": "c", "cm": 6}, {"id": "d", "cm": 3})
    q = P(task="measure", segments=segs, paths={"p1": ["a", "c"], "p2": ["b", "d"]})
    lengths = {s["id"]: s["cm"] for s in segs}
    assert check_measure_compare(q, {"lengths": lengths, "shortest": "p2"}).correct
    assert check_measure_compare(q, {"lengths": lengths, "shortest": "p1"}).reason == "not_shortest"


def test_level_locate_steps_strip_tools() -> None:
    level = P(task="level", divisions=20, poured=7)
    assert check_measure_compare(level, {"level": 13}).correct
    assert check_measure_compare(level, {"level": 7}).reason == "gave_amount_poured"
    locate = P(task="locate", target_cm=16)
    assert check_measure_compare(locate, {"cm": 16.4}).correct
    assert not check_measure_compare(locate, {"cm": 16.6}).correct
    steps = P(task="steps", segments=({"id": "cockerel", "cm": 6}, {"id": "duck", "cm": 12}))
    assert check_measure_compare(steps, {"cockerel": 6, "duck": 12}).correct
    assert check_measure_compare(steps, {"cockerel": 7, "duck": 12}).reason == "off_by_one"
    strip = P(task="strip", colours={"red": 1, "yellow": 2}, equations=["1+2=3", "1+3=4"], equation=0)
    assert check_measure_compare(strip, {"cells": ["yellow", "red", "yellow"], "equation": 0}).correct
    assert check_measure_compare(strip, {"cells": ["yellow", "red", "red"], "equation": 0}).reason == "wrong_tally"
    tools = P(
        task="match_tool",
        tools=[{"id": i, "label": i, "quantity": i[0]} for i in ("l1", "l2", "l3", "m1", "m2")],
    )
    assert check_measure_compare(tools, {"joins": [["l1", "l2"], ["l2", "l3"], ["m2", "m1"]]}).correct
    assert check_measure_compare(tools, {"joins": [["l1", "l2"]]}).reason == "unconnected"
    assert check_measure_compare(tools, {"joins": [["l1", "m1"]]}).reason == "mixed_quantities"


@pytest.mark.parametrize(
    "bad",
    [
        {"task": "cuts", "length_cm": 9, "piece_cm": 2},
        {"task": "cuts", "length_cm": 4, "piece_cm": 4},
        {"task": "level", "divisions": 5, "poured": 9},
        {"task": "steps", "segments": [{"id": "a", "cm": 5, "step_cm": 2}]},
        {"task": "measure", "segments": [{"id": "a", "cm": 5}], "paths": {"p": ["z"]}},
        {"task": "order", "items": [{"id": "a", "magnitude": 1}]},
        {"task": "strip", "colours": {"red": 31}},
        {"task": "match_tool", "tools": [{"id": "a", "label": "a", "quantity": "x"}]},
        {"task": "locate"},
        {"task": "own"},
    ],
)
def test_bad_params(bad: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        P(**bad)


@pytest.mark.parametrize("junk", [True, "6", None, math.nan, math.inf, 10**30, [True], {"a": True}, [[1, 2]]])
def test_hostile_values_never_raise(junk: object) -> None:
    keys = ("pairs", "rank", "picked", "lengths", "total", "shortest", "cm", "at_cm", "count", "level",
            "cells", "equation", "joins", "cockerel", "duck")  # fmt: skip
    for task in TASKS:
        q = generate_measure_compare(random.Random(3), task)
        assert not check_measure_compare(q, dict.fromkeys(keys, junk)).correct
        assert not check_measure_compare(q, {}).correct


@pytest.mark.parametrize("task", TASKS)
def test_example_accepted_for_1000_seeds(task: Task) -> None:
    for seed in range(1000):
        q = generate_measure_compare(random.Random(seed), task)
        assert check_measure_compare(q, example_measure_compare(q)).correct, seed


@pytest.mark.parametrize("task", TASKS)
def test_rounds(task: Task) -> None:
    for seed in range(60):
        built = build(seed, task=task)
        assert GEN.verify_round(built, built.key) == []
        assert build(seed, task=task) == built
        for trap in GEN.sample_responses(built, built.key).traps:
            verdict = GEN.check(built.key, trap.response)
            assert (verdict.correct, verdict.reason) == (False, trap.misconception)
        json.dumps(built.stimulus)
        q = MeasureCompareParams.model_validate(built.key["question"])
        # No measured length, level or count is printed.
        hidden = [s.cm for s in q.segments] if task == "measure" else []
        if task == "level":
            hidden = [example_measure_compare(q)["level"]]
        if task == "cuts":
            # (unless the count happens to equal the piece length, which is given)
            hidden = [v for v in [example_measure_compare(q)["count"]] if v != q.piece_cm]
        assert not {str(v) for v in hidden} & set(re.findall(r"\b\d+\b", built.prompt))


def test_lines_read_true_under_the_ruler() -> None:
    for seed in range(100):
        q = generate_measure_compare(random.Random(seed), "measure")
        scene = measure_compare_scene(q)
        assert scene is not None
        assert scene.unit_cm == UNIT_CM
        for seg in q.segments:
            node = scene.node(seg.id)
            assert (node.props["to"][0] - node.props["from"][0]) / UNIT_CM == seg.cm
        assert scene.node("ruler").props["length_cm"] >= max(s.cm for s in q.segments)


def test_level_half_poured_offers_no_trap_that_is_right() -> None:
    from strata_python.maths.measure_compare import MeasureCompareGenerator, MeasureCompareParams

    q = MeasureCompareParams.model_validate({"task": "level", "divisions": 20, "poured": 10})
    assert MeasureCompareGenerator().traps(q) == []


def test_scene_ids_avoid_authored_segment_ids() -> None:
    from strata_python.maths.measure_compare import MeasureCompareParams, measure_compare_scene

    segments = [{"id": i, "cm": 3} for i in ("ruler", "a", "l-a", "a-p0")]
    for task in ("measure", "steps"):
        q = MeasureCompareParams.model_validate({"task": task, "segments": segments})
        scene = measure_compare_scene(q)
        assert scene is not None
        ids = [n.id for n in scene.nodes]
        assert len(ids) == len(set(ids))
        assert {"ruler", "a", "l-a", "a-p0"} <= set(ids)
