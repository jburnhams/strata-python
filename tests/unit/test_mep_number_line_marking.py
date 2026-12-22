"""`strata.maths.number_line_marking@1`: the spec's worked examples, acceptance checks and edge cases."""

from __future__ import annotations

import json
import random
from typing import Any, cast

import pytest
from pydantic import ValidationError

from strata_python.maths import maths_feedback
from strata_python.maths.number_line_marking import (
    NumberLineMarkingGenerator,
    NumberLineMarkingParams,
    example_response,
    grade_number_line,
)
from strata_python.rubric import RubricParams, mark
from strata_python.templates.model import BuiltRound, EmptyModel, Step, VerificationContext, Wording

GEN = NumberLineMarkingGenerator()


def _params(**kw: Any) -> NumberLineMarkingParams:
    return NumberLineMarkingParams.model_validate(kw)


def _build(p: NumberLineMarkingParams, seed: int = 0) -> BuiltRound:
    step = Step(label="x", scaffolding="independent")
    return GEN.generate(VerificationContext(), p, EmptyModel(), Wording(), step, random.Random(seed))  # noqa: S311


def _ok(p: NumberLineMarkingParams, response: object) -> bool:
    return grade_number_line(p, response).verdict.correct


@pytest.mark.parametrize("task", ["mark", "label", "colour", "join-point", "jumps"])
def test_seed_sweep(task: str) -> None:
    p = _params(task=task)
    for seed in range(1000):
        built = _build(p, seed)
        assert GEN.verify_round(built, built.key) == []
        samples = GEN.sample_responses(built, built.key)
        assert all(GEN.check(built.key, r).correct for r in samples.valid), (seed, built.stimulus)
        assert not any(GEN.check(built.key, r).correct for r in samples.invalid)
        for trap in samples.traps:
            verdict = GEN.check(built.key, trap.response)
            assert not verdict.correct
            assert verdict.reason == trap.misconception
        if seed < 20:
            assert _build(p, seed) == built
            json.dumps(built.stimulus)


def test_worked_example_mark() -> None:
    p = _params(task="mark", lines=[{"start": 0, "end": 20, "step": 1, "targets": [8, 14]}])
    assert _ok(p, {"marks": [[14, 8]]})
    assert _ok(p, {"marks": [[14, 8, 8, 14]]})  # repeats ignored
    wrong = grade_number_line(p, {"marks": [[8]]})
    assert wrong.verdict.reason == "missing_point"
    assert wrong.items == (False,)


def test_worked_example_jumps_to_end() -> None:
    p = _params(task="jumps", lines=[{"start": 0, "end": 20}], jumps=[{"from": 0, "size": 7, "count": "to-end"}])
    assert _ok(p, {"jumps": [[[0, 7], [7, 14]]]})
    assert _ok(p, {"jumps": [[[7, 14], [0, 7]]]})  # drawing order ignored
    assert _ok(p, {"jumps": [[[0, 7], [7, 14]]], "landing": [14]})
    assert not _ok(p, {"jumps": [[[0, 7], [7, 14]]], "landing": [15]})
    assert not _ok(p, {"jumps": [[[0, 7], [7, 14], [14, 20]]]})
    assert not _ok(p, {"jumps": [[[0, 7], [7, 14], [7, 14]]]})


def test_optional_and_max_marks() -> None:
    line = {"start": 0, "end": 10, "targets": [7, 5, 3, 1], "optional": [9]}
    p = _params(task="mark", lines=[{**line, "max_marks": 4}])
    assert _ok(p, {"marks": [[1, 3, 5, 7]]})
    assert grade_number_line(p, {"marks": [[1, 3, 5, 7, 9]]}).verdict.reason == "too_many"
    assert _ok(_params(task="mark", lines=[line]), {"marks": [[1, 3, 5, 7, 9]]})


def test_several_lines_are_graded_per_line() -> None:
    lines = [{"start": 0, "end": 5, "targets": [1]}, {"start": 0, "end": 5, "targets": [2]}]
    grade = grade_number_line(_params(task="mark", lines=lines), {"marks": [[1], [3]]})
    assert grade.items == (True, False)
    assert grade.verdict.score == 0.5
    assert grade.verdict.reason == "off_by_one"


def test_label_spare_box() -> None:
    p = _params(task="label", lines=[{"start": 0, "end": 7, "labels": [0], "spare": True}])
    filled = [None, 1, 2, 3, 4, 5, 6, 7]
    assert _ok(p, {"labels": [[*filled, None]]})
    assert _ok(p, {"labels": [[*filled, 8]]})
    assert not _ok(p, {"labels": [[*filled, 9]]})
    assert not _ok(p, {"labels": [[None, None, 2, 3, 4, 5, 6, 7, None]]})
    assert not _ok(p, {"labels": [[1, *filled[1:], None]]})  # printed 0 contradicted
    assert not _ok(p, {"labels": [filled]})


def test_colour_ignores_uncoloured_ticks() -> None:
    p = _params(
        task="colour",
        lines=[{"start": 0, "end": 4}],
        colours={"green": [0, 2], "red": [1, 3]},
        palette=["green", "red", "blue"],
    )
    good = {"0": "green", "2": "green", "1": "red", "3": "red"}
    assert _ok(p, {"colours": [good]})
    assert _ok(p, {"colours": [{**good, "4": "blue"}]})
    assert grade_number_line(p, {"colours": [{**good, "1": "green"}]}).verdict.reason == "wrong_colour"


def test_join_point_shared_zero_and_identical_labels() -> None:
    cards = [
        {"id": "a", "label": "empty", "value": 0},
        {"id": "b", "label": "2+1", "value": 3},
        {"id": "c", "label": "1+2", "value": 3},
        {"id": "d", "label": "dom", "value": 4},
        {"id": "e", "label": "dom", "value": 5},
    ]
    p = _params(task="join-point", lines=[{"start": 0, "end": 10}], cards=cards)
    good = [{"card": i, "value": v} for i, v in (("a", 0), ("b", 3), ("c", 3), ("d", 5), ("e", 4))]
    assert _ok(p, {"joins": good})  # identical labels are interchangeable
    assert not _ok(p, {"joins": [*good[:3], {"card": "d", "value": 4}, {"card": "e", "value": 4}]})
    assert grade_number_line(p, {"joins": good[1:]}).verdict.reason == "unjoined"
    assert not _ok(p, {"joins": [*good, good[0]]})  # joined twice


def test_join_line_unjoined_cards() -> None:
    cards = [{"id": "a", "label": "x", "line": "L1"}, {"id": "b", "label": "y"}]
    p = _params(task="join-line", lines=[{"start": 0, "end": 5}], cards=cards)
    assert _ok(p, {"joins": [{"card": "a", "line": "L1"}]})
    bad = grade_number_line(p, {"joins": [{"card": "a", "line": "L1"}, {"card": "b", "line": "L1"}]})
    assert bad.verdict.reason == "extra_join"


def test_pupil_value_must_equal_typed_result() -> None:
    cards = [{"id": "a", "label": "mine", "pupil": True}]
    p = _params(task="join-point", lines=[{"start": 0, "end": 10}], cards=cards)
    response = {"joins": [{"card": "a", "value": 4}], "results": {"a": 4}}
    assert _ok(p, response)
    assert not _ok(p, {**response, "results": {"a": 5}})
    assert not _ok(p, {"joins": response["joins"]})
    assert not grade_number_line(p, response, validator=lambda _card, value: value > 5).verdict.correct


@pytest.mark.parametrize(
    "response",
    [
        None,
        3,
        "x",
        {},
        {"marks": None},
        {"marks": [[True]]},
        {"marks": [[8.0, 14]]},
        {"marks": [[8], [14]]},
        {"marks": [["8", "14"]]},
        {"marks": [[10**100]]},
        {"marks": [[float("nan")]]},
        {"marks": [list(range(10000))]},
    ],
)
def test_hostile_responses(response: object) -> None:
    p = _params(task="mark", lines=[{"start": 0, "end": 20, "targets": [8, 14]}])
    assert not _ok(p, response)


@pytest.mark.parametrize("task", ["label", "colour", "join-point", "jumps"])
def test_hostile_shapes_per_task(task: str) -> None:
    built = _build(_params(task=task), 3)
    key = next(iter(GEN.sample_responses(built, built.key).valid[0]))
    for bad in cast("list[object]", json.loads('[1, "s", [1], [[1]], [[{}]], [{"card": []}], {"a": 1}]')):
        assert not GEN.check(built.key, {key: bad}).correct


@pytest.mark.parametrize(
    "kw",
    [
        {"task": "mark", "lines": [{"start": 0, "end": 10, "targets": [11]}]},
        {"task": "mark", "lines": [{"start": 0, "end": 10, "step": 3, "targets": [3]}]},
        {"task": "mark", "lines": [{"start": 5, "end": 5, "targets": [5]}]},
        {"task": "mark", "lines": [{"start": 0, "end": 31, "targets": [3]}]},
        {"task": "colour", "lines": [{"start": 0, "end": 5}], "colours": {"a": [1], "b": [1]}, "palette": ["a", "b"]},
        {"task": "colour", "lines": [{"start": 0, "end": 5}], "colours": {"a": [1], "b": [2]}, "palette": ["a"]},
        {"task": "jumps", "lines": [{"start": 0, "end": 5}], "jumps": [{"from": 0, "size": 0, "count": 1}]},
        {"task": "jumps", "lines": [{"start": 0, "end": 5}], "jumps": [{"from": 0, "size": 3, "count": 3}]},
        {"task": "show"},
        {"lines": [{"start": 0, "end": 5}]},
    ],
)
def test_invalid_params(kw: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        NumberLineMarkingParams.model_validate(kw)


def test_show_is_stimulus_only_and_stimulus_hides_answers() -> None:
    p = _params(task="show", lines=[{"start": 0, "end": 10}], jumps=[{"from": 10, "size": -5, "count": 2}])
    built = _build(p)
    assert built.stimulus["arcs"] == [[[10, 5], [5, 0]]]
    assert GEN.check(built.key, {}).correct
    marked = _params(task="mark", lines=[{"start": 0, "end": 10, "targets": [2], "max_marks": 1}])
    assert not {"targets", "optional", "max_marks"} & set(_build(marked).stimulus["lines"][0])
    assert example_response(marked) == {"marks": [[2]]}


# ------------------------------------------------- number-line-drawing


def _chain(*sizes: int, start: int = 7, **kw: Any) -> NumberLineMarkingParams:
    return _params(task="jumps", lines=[{"start": 0, "end": 20}], jumps=[{"from": start, "sizes": sizes, **kw}])


def _reason(p: NumberLineMarkingParams, response: object) -> str | None:
    return grade_number_line(p, response).verdict.reason


def _sound(p: NumberLineMarkingParams) -> None:
    built = _build(p)
    assert GEN.verify_round(built, built.key) == []
    samples = GEN.sample_responses(built, built.key)
    assert all(GEN.check(built.key, r).correct for r in samples.valid)
    assert not any(GEN.check(built.key, r).correct for r in samples.invalid)
    for trap in samples.traps:
        assert GEN.check(built.key, trap.response).reason == trap.misconception
    json.dumps(built.stimulus)


def test_chain_of_unequal_jumps() -> None:
    p = _chain(3, 2)
    _sound(p)
    assert _ok(p, {"jumps": [[[7, 10], [10, 12]]]})
    for wrong in ([[7, 12]], [[10, 12], [7, 10]], [[7, 9], [9, 12]], [[7, 10], [10, 13]], [[7, 10]]):
        assert _reason(p, {"jumps": [wrong]}) == "wrong_jumps", wrong
    assert _reason(p, {"jumps": [[]]}) == "missing_jumps"
    stimulus = _build(p).stimulus
    assert stimulus["starts"] == [7]
    assert "sizes" not in json.dumps(stimulus)


def test_chain_back_and_alternative_orders() -> None:
    assert _ok(_chain(10, -5), {"jumps": [[[7, 17], [17, 12]]]})
    either = _chain(3, 2, alternatives=[[2, 3]])
    assert _ok(either, {"jumps": [[[7, 9], [9, 12]]]})
    assert _ok(either, {"jumps": [[[7, 10], [10, 12]]], "landing": [12]})
    # The same hop made twice is two hops.
    there_and_back = _chain(2, -2, 2)
    assert _ok(there_and_back, {"jumps": [[[7, 9], [9, 7], [7, 9]]]})
    assert not _ok(there_and_back, {"jumps": [[[7, 9], [9, 7]]]})


def test_show_and_join_line_arcs() -> None:
    show = _params(task="show", lines=[{"start": 0, "end": 10}], jumps=[{"from": 0, "sizes": [2, 6]}])
    assert _build(show).stimulus["arcs"] == [[[0, 2], [2, 8]]]
    lines = [{"start": 0, "end": 10}, {"start": 0, "end": 10}]
    cards = [{"id": "a", "label": "4 + 4 = 8", "line": "L1"}, {"id": "b", "label": "7 + 1 = 8"}]
    joined = _params(task="join-line", lines=lines, cards=cards, jumps=[{"from": 0, "sizes": [4, 4]}, None])
    _sound(joined)
    assert _build(joined).stimulus["arcs"] == [[[0, 4], [4, 8]], []]
    assert "arcs" not in _build(_params(task="join-line", lines=lines, cards=cards)).stimulus


def test_label_only_the_asked_ticks() -> None:
    line = {
        "start": 0,
        "end": 20,
        "labels": [0, 5],
        "ask": [3, 8, 10, 15, 20],
        "pictures": [{"at": 3, "asset": "duck"}],
    }
    p = _params(task="label", lines=[line])
    _sound(p)
    good = {"3": 3, "8": 8, "10": 10, "15": 15, "20": 20}
    assert _ok(p, {"labels": [good]})
    assert _reason(p, {"labels": [{**good, "8": None}]}) == "blank"
    assert _reason(p, {"labels": [{k: v for k, v in good.items() if k != "8"}]}) == "blank"
    assert _reason(p, {"labels": [{**good, "8": 9}]}) == "off_by_one"
    assert _reason(p, {"labels": [{**good, "8": 2}]}) == "wrong_number"
    for bad in ({**good, "4": 4}, {**good, "8": "8"}, [3, 8]):
        assert _reason(p, {"labels": [bad]}) == "invalid_value"
    shown = _build(p).stimulus["lines"][0]
    assert shown["ask"] == [3, 8, 10, 15, 20]
    assert shown["pictures"] == [{"at": 3, "asset": "duck"}]


def test_join_pairs() -> None:
    pairs = [[0, 10], [1, 9], [2, 8], [3, 7], [4, 6]]
    p = _params(
        task="join-pairs", lines=[{"start": 0, "end": 10, "labels": list(range(11))}], pairs=pairs, optional=[5]
    )
    _sound(p)
    assert _ok(p, {"joins": [[b, a] for a, b in reversed(pairs)]})
    assert _ok(p, {"joins": [*pairs, [5, 5]]})
    assert _reason(p, {"joins": pairs[1:]}) == "missing_point"
    assert _reason(p, {"joins": [*pairs, [4, 4]]}) == "wrong_pair"
    for bad in ([[1]], [[1, "9"]], 3, None):
        assert _reason(p, {"joins": bad}) == "invalid_value"
    assert "pairs" not in _build(p).stimulus


def test_steps() -> None:
    p = _params(task="steps", distance=12, step_lengths={"cockerel": 2, "duck": 1})
    _sound(p)
    answers = {"cockerel": 6, "duck": 12}
    assert _ok(p, {"steps": {"cockerel": 1}, "answers": answers})  # laid steps are working
    assert _reason(p, {"answers": {**answers, "duck": 11}}) == "off_by_one"
    assert _reason(p, {"answers": {**answers, "duck": 6}}) == "wrong_number"
    assert _reason(p, {"answers": {"cockerel": 6}}) == "blank"
    for bad in ({"steps": answers}, {"answers": {**answers, "hen": 1}}, {"answers": {**answers, "duck": True}}):
        assert _reason(p, bad) == "invalid_value"
    stimulus = _build(p).stimulus
    assert stimulus["places"] == [0, 12]
    assert stimulus["walkers"] == [{"name": "cockerel", "length": 2}, {"name": "duck", "length": 1}]


@pytest.mark.parametrize(
    "kw",
    [
        {"task": "label", "lines": [{"start": 0, "end": 5, "ask": [6]}]},
        {"task": "label", "lines": [{"start": 0, "end": 5, "labels": [1], "ask": [1]}]},
        {"task": "label", "lines": [{"start": 0, "end": 5, "ask": [1], "spare": True}]},
        {"task": "mark", "lines": [{"start": 0, "end": 5, "targets": [1], "ask": [2]}]},
        {"task": "label", "lines": [{"start": 0, "end": 5, "pictures": [{"at": 9, "asset": "duck"}]}]},
        {"task": "join-pairs", "lines": [{"start": 0, "end": 5}]},
        {"task": "join-pairs", "lines": [{"start": 0, "end": 5}], "pairs": [[1, 6]]},
        {"task": "join-pairs", "lines": [{"start": 0, "end": 5}], "pairs": [[1, 4], [4, 1]]},
        {"task": "join-pairs"},
        {"task": "steps", "distance": 12, "step_lengths": {"a": 5}},
        {"task": "steps", "distance": 31, "step_lengths": {"a": 1}},
        {"task": "steps"},
        {"task": "jumps", "lines": [{"start": 0, "end": 5}], "jumps": [None]},
        {"task": "jumps", "lines": [{"start": 0, "end": 5}], "jumps": [{"from": 0, "sizes": [6]}]},
        {"task": "jumps", "lines": [{"start": 0, "end": 5}], "jumps": [{"from": 0, "sizes": [1, 0]}]},
        {"task": "jumps", "lines": [{"start": 0, "end": 5}], "jumps": [{"from": 0, "sizes": [1], "size": 1}]},
        {
            "task": "jumps",
            "lines": [{"start": 0, "end": 5}],
            "jumps": [{"from": 0, "sizes": [1], "alternatives": [[2]]}],
        },
    ],
)
def test_invalid_drawing_params(kw: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        NumberLineMarkingParams.model_validate(kw)


def test_equation_slots_take_only_the_pictured_numbers() -> None:
    def marked(constraints: list[dict[str, Any]], **row: int) -> str:
        slots = [{"id": i, "max": 20} for i in row]
        r = RubricParams.model_validate(
            {"prompt": "Write it.", "mode": "constraint", "input": "slots", "slots": slots, "constraints": constraints}
        )
        return mark(r, {"input": "slots", "rows": [row]}).status

    printed = [{"relation": ["a", "+", "b", "=", "c"]}, {"uses": ["a", "b"], "is": [[2, 6]]}]
    assert marked(printed, a=2, b=6, c=8) == marked(printed, a=6, b=2, c=8) == "correct"
    assert marked(printed, a=1, b=7, c=8) != "correct"
    either = [{"relation": ["a", "+", "b", "=", "c"]}, {"uses": ["a", "b"], "is": [[3, 9], [10, 2]]}]
    assert marked(either, a=9, b=3, c=12) == "correct"
    assert marked(either, a=6, b=6, c=12) != "correct"
    with pytest.raises(ValidationError):
        marked([{"uses": ["a"], "is": [[1, 2]]}], a=1)


def test_drawing_feedback() -> None:
    steps = _params(task="steps", distance=4, step_lengths={"a": 2})
    chain = _chain(3, 2)
    asked = _params(task="label", lines=[{"start": 0, "end": 5, "ask": [4, 2]}])
    for p, response in ((steps, {"answers": {"a": 1}}), (chain, {"jumps": [[]]}), (asked, {"labels": [{}]})):
        found = maths_feedback("number_line_marking", _build(p).key, response, 2)
        assert found is not None
        assert ("demo" in found) is (p is not steps)
