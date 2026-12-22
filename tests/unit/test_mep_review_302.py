"""One test per point raised in review of the MEP gap fixes."""

from __future__ import annotations

import itertools
import math
import random
from typing import Any

import pytest
from pydantic import ValidationError

from strata_python import manipulatives, rubric, rubric_drawing
from strata_python.games import rules
from strata_python.maths import arrow_diagram as arrows
from strata_python.maths import comparison_count as cc
from strata_python.maths import measure_compare as mc
from strata_python.maths import part_whole as pw
from strata_python.maths import path_count as paths
from strata_python.maths import pattern_continue as pc
from strata_python.maths import word_problem_story as ws
from strata_python.maths.feedback import maths_feedback
from strata_python.templates.model import EmptyModel, Step, VerificationContext, Wording


def _heights(**extra: Any) -> dict[str, Any]:
    items = [{"id": "small", "magnitude": 30}, {"id": "big", "magnitude": 60}, {"id": "new", "magnitude": 90}]
    return {"task": "order", "attribute": "height", "items": items, "draw_item": "new", "taller_than": "small", **extra}


def _drawn(height: int) -> list[list[list[int]]]:
    return [[[50, 100], [50, 100 - height]]]


def test_the_drawing_must_be_the_tallest_of_all() -> None:
    q = mc.MeasureCompareParams.model_validate(_heights())
    response = mc.example_measure_compare(q) | {"drawing": _drawn(45)}
    assert mc.check_measure_compare(q, response).reason == "not_taller"
    assert mc.check_measure_compare(q, response | {"drawing": _drawn(70)}).correct
    items = [{"id": "small", "magnitude": 30}, {"id": "new", "magnitude": 60}, {"id": "big", "magnitude": 90}]
    with pytest.raises(ValidationError, match="tallest"):
        mc.MeasureCompareParams.model_validate(_heights(items=items))


@pytest.mark.parametrize(
    ("direction", "asked"),
    [
        ("shorter_to_longer", "draw arrows from smallest to biggest"),
        ("longer_to_shorter", "draw arrows from biggest to smallest"),
        ("rank_tallest_1", "number them: 1 for the biggest"),
    ],
)
def test_the_prompt_asks_for_the_drawing_and_the_direction(direction: str, asked: str) -> None:
    q = mc.MeasureCompareParams.model_validate(_heights(direction=direction))
    prompt = mc._prompt(q)  # pyright: ignore[reportPrivateUsage]
    assert prompt.startswith("Finish the last one")
    assert asked in prompt


@pytest.mark.parametrize("seed", range(8))
def test_the_one_to_draw_is_shown_last(seed: int) -> None:
    gen = mc.MeasureCompareGenerator()
    params = mc.MeasureCompareGeneratorParams(spec=mc.MeasureCompareParams.model_validate(_heights()))
    assert gen.question(params, random.Random(seed)).items[-1].id == "new"  # noqa: S311


def test_every_route_needs_a_map() -> None:
    nodes, edges = paths._grid(3, 3)  # pyright: ignore[reportPrivateUsage]
    data: dict[str, Any] = {"task": "all-routes", "nodes": nodes, "edges": edges, "monotone": True}
    data |= {"starts": ["n0_0"], "goals": ["n3_3"]}
    with pytest.raises(ValidationError, match="grids"):
        paths.PathCountParams.model_validate(data)
    assert paths.PathCountParams.model_validate(data | {"grids": 20}).grids == 20


def test_far_fewest_and_most_answers_are_found() -> None:
    slots = [{"id": i, "min": 0, "max": 100, "rows": 2} for i in ("x", "y")]
    p = rubric.RubricParams.model_validate(
        {"prompt": "Q", "mode": "constraint", "input": "slots", "slots": slots, "constraints": [{"extremes": ["x"]}]}
    )
    found = rubric.example_rows(p)
    assert found is not None
    assert rubric.mark(p, {"rows": found}).status == "correct"


def _zigzag(n: int) -> list[tuple[float, float]]:
    return [(100.0 * (i % 2), 0.0) for i in range(n)]


def test_a_huge_drawing_is_read_quickly() -> None:
    # 5000 points back and forth once meant some 160 billion distances.
    lines = [_zigzag(5000)]
    assert rubric_drawing.is_symmetrical(lines, "vertical")
    assert rubric_drawing.shape_names(lines) == []


def test_shapes_do_not_depend_on_where_they_are_drawn() -> None:
    corners = [(0.0, 0.0), (80.0, 0.0), (80.0, 80.0), (0.0, 80.0), (0.0, 0.0)]
    for dx in (-5000.0, 0.0, 9000.0):
        lines = [[(x + dx, y), (u + dx, v)] for (x, y), (u, v) in itertools.pairwise(corners)]
        assert rubric_drawing.shape_names(lines) == [{"square", "rectangle"}]


def test_an_open_column_split_is_the_same_split_whatever_its_total() -> None:
    rows = [{"whole": 7, "parts": [3, 4]}, {"whole": None, "parts": [3, 4]}]
    p = pw.PartWholeParams.model_validate({"mode": "share", "rows": rows, "distinct": True})
    assert pw.check_part_whole(p, {"rows": [[3, 4], [3, 4, 7]]}).reason == "repeat"
    assert not pw._first_solutions(p)  # pyright: ignore[reportPrivateUsage]
    free = [{"whole": 7, "parts": [3, 4]}, {"whole": None, "parts": [None, None]}]
    q = pw.PartWholeParams.model_validate({"mode": "share", "rows": free, "distinct": True})
    assert pw.accepts(q, pw.example(q))


def test_malformed_arrows_are_marked_not_raised() -> None:
    q = mc.MeasureCompareParams.model_validate(_heights())
    for pairs in (1, [None], [[["x"], ["y"]]]):
        said = maths_feedback("measure_compare", {"question": q.model_dump(mode="json")}, {"pairs": pairs}, 1)
        assert said is not None


def test_paint_cannot_make_more_of_a_preset_kind_and_solve_can_paint_one_away() -> None:
    spec = manipulatives.ManipulativesSpec.model_validate(
        {
            "items": [{"kind": k} for k in ("egg", "duck", "red")],
            "zones": [{"id": "z", "preset": {"egg": 2, "duck": 2}, "paint": ["red"]}],
            "rules": [{"count": {"zone": "z", "kind": "egg", "eq": 0}}],
        }
    )
    assert not manipulatives.grade(spec, {"zones": {"z": {"egg": 4}}}).verdict.correct
    solved = manipulatives.solve(spec)
    assert solved is not None
    assert solved.zones["z"].get("red", 0) >= 2


def test_every_zone_a_failed_rule_names_is_marked() -> None:
    zones = manipulatives._zones_of  # pyright: ignore[reportPrivateUsage]
    assert zones({"relation": {"a": {"zone": "x"}, "b": {"zone": "y"}, "op": "="}}) == {"x", "y"}
    assert zones({"any_of": [{"count": {"zone": "x", "eq": 1}}, {"count": {"zone": "y", "eq": 1}}]}) == {"x", "y"}


def test_no_steps_thrown_is_not_an_overshoot() -> None:
    hedgehog = rules.Hedgehog()
    table = hedgehog.setup(["p1"])
    assert hedgehog.walks(table, "p1", [0]) == []
    turtles = rules.Turtles()
    assert turtles.walks(turtles.setup(["p1"]), "p1", [1]) == []
    difference = rules.Difference()
    assert difference.walks(difference.setup(["p1"]), "p1", [3, 3]) == []


def test_the_recounted_path_has_as_many_steps_as_the_throw() -> None:
    dog = rules.Dog()
    table = dog.setup(["p1"])
    table.at["p1"] = "d4"
    walks = dog.walks(table, "p1", [6])
    assert walks
    assert all(len(w["spaces"]) == 6 for w in walks)


def test_a_replayed_sentence_and_a_missing_part() -> None:
    story: dict[str, Any] = {
        "kind": "missing",
        "text": ["There are 10.", "3 are red.", "2 are blue."],
        "steps": [{"id": "s", "op": "-", "args": [10, 3, 2]}],
    }
    p = ws.StoryParams.model_validate(story)
    told = ws.act_out(p, {"steps": {"s": {"answer": 1}}})
    assert told is not None
    assert (told["acts"][0]["start"], told["acts"][0]["add"]) == (5, 5)
    with pytest.raises(ValidationError, match="sentence"):
        ws.StoryParams.model_validate(story | {"steps": [story["steps"][0] | {"sentence": 3}]})
    chain = {
        "kind": "steps",
        "text": ["Start with 3.", "None come.", "1 goes."],
        "steps": [{"id": "a", "op": "+", "args": [3, 0]}, {"id": "b", "op": "-", "args": ["a", 1]}],
    }
    said = ws.act_out(ws.StoryParams.model_validate(chain), {"steps": {"a": {"answer": 3}, "b": {"answer": 0}}})
    assert said is not None
    assert said["replay"] is None


def test_a_machine_stays_a_machine_when_made_up() -> None:
    p = arrows._random_params(("+",), random.Random(0))  # noqa: S311  # pyright: ignore[reportPrivateUsage]
    assert not p.machine
    built = arrows.ArrowDiagramGenerator().generate(
        VerificationContext(),
        arrows.ArrowDiagramParams(machine=True),
        EmptyModel(),
        Wording(),
        Step(label="s", scaffolding="independent"),
        random.Random(0),  # noqa: S311
    )
    assert built.stimulus["machine"] is True


def test_shapes_are_named_when_they_are_what_differs() -> None:
    words = pc._words  # pyright: ignore[reportPrivateUsage]
    item = pc.PatternItem(token="circle", shape="circle", colour="red")
    assert words(item, "choose") == "red circle"
    assert words(item, "colour") == "red"


def test_choosing_a_group_needs_a_group_that_answers() -> None:
    def make(counts: tuple[int, int]) -> cc.ComparisonCountParams:
        items = [{"id": i, "label": i, "count": n} for i, n in zip(("a", "b"), counts, strict=True)]
        ask = {"op": "make", "direction": "more", "target": 5, "ids": ["a", "b"]}
        return cc.ComparisonCountParams.model_validate({"items": items, "ask": ask})

    gen = cc.ComparisonCountGenerator()
    none = make((1, 2))
    assert gen.stimulus(none, random.Random(0))["choose"] is False  # noqa: S311
    assert cc.check_comparison_count(none, {"n": 6}).correct
    one = make((1, 8))
    assert gen.stimulus(one, random.Random(0))["choose"] is True  # noqa: S311
    assert cc.example_comparison_count(one) == {"n": 8}
    assert not cc.check_comparison_count(one, {"n": 6}).correct


def test_first_letters_read_the_word_as_typed() -> None:
    p = rubric.RubricParams.model_validate(
        {
            "prompt": "Q",
            "mode": "constraint",
            "input": "slots",
            "slots": [{"id": "w", "type": "word"}],
            "constraints": [{"initial": ["w"], "is": "t", "words": ["two"]}],
        }
    )
    assert rubric.mark(p, {"rows": [{"w": "Two"}]}).status == "correct"
    b = p.model_copy(update={"constraints": ({"initial": ["w"], "is": "b", "words": ["berries"]},)})
    assert rubric.mark(b, {"rows": [{"w": "berries"}]}).status == "correct"


@pytest.mark.parametrize("least", [0, "2", 1.5])
def test_a_shape_minimum_is_a_positive_whole_number(least: object) -> None:
    with pytest.raises(ValidationError, match="min"):
        rubric.RubricParams.model_validate(
            {
                "prompt": "Q",
                "mode": "constraint",
                "input": "drawing",
                "constraints": [{"shape": "square", "min": least}],
            }
        )


@pytest.mark.parametrize("mode", ["open", "private"])
def test_an_unscored_drawing_is_answered(mode: str) -> None:
    p = rubric.RubricParams.model_validate({"prompt": "Draw anything.", "mode": mode, "input": "drawing"})
    line = [[math.pi, 1.0], [9.0, 9.0]]
    assert rubric.mark(p, {"strokes": [line]}).status == "answered"
    assert rubric.mark(p, {"strokes": []}).status == "incorrect"
    with pytest.raises(ValidationError, match="drawing"):
        rubric.RubricParams.model_validate(
            {"prompt": "Q", "mode": "accept", "input": "drawing", "accept": [{"value": "x"}]}
        )


def test_a_board_that_breaks_its_own_rules_is_told_why() -> None:
    spec = manipulatives.ManipulativesSpec.model_validate(
        {"items": [{"kind": "egg"}], "zones": [{"id": "z", "preset": {"egg": 2}}]}
    )
    assert manipulatives.feedback(spec, {"zones": {"z": {}}})["item_messages"] == [
        "Leave the things that were there at the start."
    ]
