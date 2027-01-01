"""The bounds and wording that Flashtap authoring runs asked of the maths generators."""

from __future__ import annotations

import importlib
import math
import random
from itertools import pairwise
from typing import Any

import pytest
from pydantic import ValidationError

from strata_python.templates import Step, Wording


def _rounds(
    module: str, name: str, params: dict[str, Any], seeds: int = 100, wording: Wording | None = None
) -> list[Any]:
    generator = getattr(importlib.import_module(f"strata_python.maths.{module}"), name)()
    p = generator.ParamsModel.model_validate(params)
    step = Step.model_construct(id="s", choices=None, params={}, level=0)
    return [
        generator.generate(None, p, generator.DataModel(), wording or Wording(), step, random.Random(s))  # noqa: S311
        for s in range(seeds)
    ]


def test_tally_rounds_have_one_largest_row() -> None:
    for built in _rounds("chance_lists", "ChanceListsGenerator", {"kind": "tally"}, 300):
        question = built.key["question"]
        counts = sorted(sum(r["over"] < v <= r["upto"] for v in question["data"]) for r in question["rows"])
        assert counts[-1] > counts[-2]


@pytest.mark.parametrize(
    ("predicate", "other"),
    [("even", "odd"), ("lt", "or more"), ("contains_digit", "numbers without the digit"), ("ge", "less than")],
)
def test_classification_names_the_other_group(predicate: str, other: str) -> None:
    (built,) = _rounds("classification", "ClassificationGenerator", {"predicates": [predicate]}, 1)
    assert other in built.stimulus["complement_label"]
    assert built.prompt.endswith(f"and {built.stimulus['complement_label']}.")


@pytest.mark.parametrize(("predicate", "other"), [("even", "odd"), ("odd", "even")])
def test_odd_and_even_are_one_word_each(predicate: str, other: str) -> None:
    (built,) = _rounds("classification", "ClassificationGenerator", {"predicates": [predicate]}, 1)
    assert built.stimulus["complement_label"] == other
    assert built.prompt == f"Sort the numbers into {predicate} and {other}."


@pytest.mark.parametrize(("roads", "ways"), [("far", 2), ("near", 2), ("three", 3)])
@pytest.mark.parametrize("want", ["shortest", "longest"])
def test_a_picture_map_has_one_plain_answer(roads: str, ways: int, want: str) -> None:
    from strata_python.maths.path_count import PathCountParams, extreme_routes, route_length

    params: dict[str, Any] = {
        "walks": [{"who": "dog", "to": "bone"}],
        "scenery": ["tree", "pond", "house"],
        "roads": roads,
        "want": want,
    }
    answers: set[str] = set()
    for built in _rounds("path_count", "PathCountGenerator", params, 40):
        p = PathCountParams.model_validate(built.key["params"])
        lengths = sorted(route_length(p, r.path) or 0 for r in p.routes)
        assert len(lengths) == ways
        assert all(b >= 1.4 * a for a, b in pairwise(lengths))
        right = extreme_routes(p)
        assert len(right) == 1
        answers.update(right)
        assert built.prompt.startswith("The dog is going to the bone. Which way is ")
        assert [n["picture"] for n in built.stimulus["nodes"] if "picture" in n] == ["dog", "bone"]
        spots = [(s["x"], s["y"]) for s in built.stimulus["scenery"]]
        assert len(spots) == 3
        # A picture beside the roads never stands on one.
        for a, b in [(e.a, e.b) for e in p.edges]:
            assert min(math.dist(s, q) for s in spots for q in _along(p, a, b)) > 0.08
    assert len(answers) == ways  # the answer is not always the same road


def test_the_shortest_of_three_roads_is_not_always_the_middle_one() -> None:
    from strata_python.maths.path_count import PathCountParams, extreme_routes

    params = {"walks": [{"who": "dog", "to": "bone"}], "roads": "three"}
    middle = 0
    for built in _rounds("path_count", "PathCountGenerator", params, 100):
        p = PathCountParams.model_validate(built.key["params"])
        # Each road's height where it crosses the middle of the map.
        heights = {
            r.id: min((q for a, b in pairwise(r.path) for q in _along(p, a, b)), key=lambda q: abs(q[0] - 0.5))[1]
            for r in p.routes
        }
        middle += sorted(heights, key=heights.__getitem__)[1] == extreme_routes(p)[0]
    assert 30 < middle < 70


def _along(p: Any, a: str, b: str) -> list[tuple[float, float]]:
    at = {n.id: (n.x, n.y) for n in p.nodes}
    (edge,) = [e for e in p.edges if (e.a, e.b) == (a, b)]
    line = [at[a], *edge.points, at[b]]
    return [
        (x1 + (x2 - x1) * t / 20, y1 + (y2 - y1) * t / 20) for (x1, y1), (x2, y2) in pairwise(line) for t in range(21)
    ]


def test_a_map_of_two_roads_says_it_has_two_answers() -> None:
    """The verifier asks for three different answers unless told there are fewer, so no step of two roads could be saved."""
    from strata_python.maths.path_count import PathCountGenerator, PathCountGeneratorParams

    gen, step = PathCountGenerator(), Step(label="s", scaffolding="independent")
    walks = [{"who": "dog", "to": "bone"}]
    for params, answers in (({"walks": walks}, 2), ({"walks": walks, "roads": "three"}, 3), ({}, None)):
        assert (
            gen.expected_cardinality(PathCountGeneratorParams.model_validate(params), gen.DataModel(), step) == answers
        )


def test_walks_take_no_other_map() -> None:
    with pytest.raises(ValidationError, match="leave out question"):
        _rounds("path_count", "PathCountGenerator", {"walks": [{"who": "a", "to": "b"}], "task": "reach"}, 1)
    with pytest.raises(ValidationError, match="are for walks"):
        _rounds("path_count", "PathCountGenerator", {"roads": "near"}, 1)
    for name in ("", "x" * 41):
        with pytest.raises(ValidationError, match="scenery"):
            _rounds("path_count", "PathCountGenerator", {"walks": [{"who": "a", "to": "b"}], "scenery": [name]}, 0)


def test_conversion_units_can_be_limited() -> None:
    for built in _rounds("measurement_conversion", "MeasurementConversionGenerator", {"units": ["cm", "m"]}, 40):
        assert built.prompt in ("Convert each amount from cm to m.", "Convert each amount from m to cm.")
    with pytest.raises(ValidationError, match="Unknown units"):
        _rounds("measurement_conversion", "MeasurementConversionGenerator", {"units": ["yard"]}, 1)


def test_missing_equation_max_result_bounds_every_number() -> None:
    params = {"operations": ["+", "-", "*", "/"], "max_value": 12, "max_result": 12}
    for built in _rounds("missing_equation", "MissingEquationGenerator", params, 300):
        shown = [built.stimulus[k] for k in ("left", "right", "result")]
        assert max([*(n for n in shown if n is not None), int(built.answer)]) <= 12
    with pytest.raises(ValidationError, match="too small"):
        _rounds("missing_equation", "MissingEquationGenerator", {"min_value": 9, "max_result": 10}, 1)


def test_branching_arrows_are_all_different() -> None:
    params = {"operations": ["*"], "max_mul_div": 9, "min_branches": 5, "max_branches": 5}
    for built in _rounds("branching_arrows", "BranchingArrowsGenerator", params):
        arrows = [(b["op"], b["operand"]) for b in built.stimulus["branches"]]
        assert len(set(arrows)) == len(arrows)


def test_fractions_are_spoken_in_words() -> None:
    (built,) = _rounds("fraction_shading", "FractionShadingGenerator", {"denominators": [4]}, 1)
    assert "/4" in built.prompt
    assert "/4" not in built.say
    assert "quarter" in built.say
    wording = Wording(prompt="Shade {numerator} of {denominator}.")
    (built,) = _rounds("fraction_shading", "FractionShadingGenerator", {"denominators": [4]}, 1, wording)
    assert built.say == built.prompt


def test_crossword_digits_can_be_limited() -> None:
    for built in _rounds("interactions", "CrosswordGenerator", {"digit_max": 3}, 30):
        digits = "".join(str(e["rule"]["equals"]) for e in built.key["question"]["entries"])
        assert set(digits) <= {"1", "2", "3"}


def test_grid_work_drawn_questions_can_be_bounded() -> None:
    path = {"task": "path", "moves_max": 3, "diagonals": False}
    for built in _rounds("grid_work", "GridWorkGenerator", path):
        steps = built.stimulus["steps"]
        assert len(steps) <= 3
        assert set(steps) <= {"N", "E", "S", "W"}
    for built in _rounds("grid_work", "GridWorkGenerator", {"task": "pieces", "pieces": 2}, 10):
        assert len(built.stimulus["pieces"]) == 2
    for built in _rounds("grid_work", "GridWorkGenerator", {"task": "find", "digit_max": 2}, 10):
        assert set("".join(built.stimulus["grid"])) <= {"1", "2"}
    with pytest.raises(ValidationError, match="need task"):
        _rounds("grid_work", "GridWorkGenerator", {"task": "find", "pieces": 2}, 1)
    with pytest.raises(ValidationError, match="above"):
        _rounds("grid_work", "GridWorkGenerator", {"task": "path", "moves_min": 9, "moves_max": 2}, 1)


def test_picture_generators_read_fractions_in_words() -> None:
    (built,) = _rounds("grid_work", "GridWorkGenerator", {"task": "shade"}, 1)
    assert "1/" in built.prompt
    assert "/" not in built.say


def test_an_empty_prompt_variant_still_reads_fractions_in_words() -> None:
    wording = Wording(prompt={"default": ""})
    (built,) = _rounds("grid_work", "GridWorkGenerator", {"task": "shade"}, 1, wording)
    assert "/" not in built.say


def test_branching_arrows_repeat_only_when_nothing_else_is_left() -> None:
    params = {"operations": ["*"], "max_mul_div": 3, "min_branches": 4, "max_branches": 4}
    for built in _rounds("branching_arrows", "BranchingArrowsGenerator", params, 20):
        assert {b["operand"] for b in built.stimulus["branches"]} == {2, 3}


def test_roman_numerals_say_our_numbers() -> None:
    def asked(n: int, direction: str) -> set[str]:
        params = {"min_count": n, "max_count": n, "direction": direction}
        return {b.prompt for b in _rounds("roman_numerals", "RomanNumeralsGenerator", params, 5)}

    assert asked(1, "from_roman") == {"Write this Roman numeral in our numbers."}
    assert asked(1, "to_roman") == {"Write this number in Roman numerals."}
    assert asked(3, "from_roman") == {"Write each value in our numbers."}
