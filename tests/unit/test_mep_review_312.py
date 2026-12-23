"""Cases found in review of the guess, routes, building and calendar work."""

# ruff: noqa: S311
from __future__ import annotations

import calendar
import random
from typing import Any

import pytest
from pydantic import ValidationError

from strata_python import building
from strata_python.games import guess
from strata_python.maths.calendar_days import (
    CalendarDaysGenerator,
    CalendarDaysGeneratorParams,
    CalendarDaysParams,
    check_calendar,
)
from strata_python.maths.manipulatives import ManipulativesGenerator, ManipulativesParams
from strata_python.maths.number_line_marking import NumberLineMarkingGenerator
from strata_python.maths.path_count import (
    PathCountGenerator,
    PathCountGeneratorParams,
    PathCountParams,
    all_routes,
    check_path_count,
)
from strata_python.templates.model import (
    EmptyModel,
    GeneratorRegistry,
    RoundTemplate,
    Step,
    VerificationContext,
    Wording,
)
from strata_python.templates.verify import verify_template


def _build(gen: Any, params: Any, seed: int = 1) -> Any:
    return gen.generate(
        VerificationContext(), params, EmptyModel(), Wording(), Step(label="s", scaffolding="independent"),
        random.Random(seed),
    )  # fmt: skip


def _slot(name: str, y: float) -> dict[str, Any]:
    return {"id": name, "x1": 0, "y1": y, "x2": 100, "y2": y}


def test_slots_closer_than_the_tolerance_still_copy_exactly() -> None:
    build = building.RodBuild.model_validate(
        {"slots": [_slot("a", 0), _slot("b", 1)], "goal": [{"slot": "a", "colour": "red"}, {"slot": "b", "colour": "blue"}],
         "colours": ["red", "blue"]}
    )  # fmt: skip
    assert building.grade_rods(build, building.example_rods(build)).correct
    swapped = {"sticks": [{"slot": "a", "colour": "blue"}, {"slot": "b", "colour": "red"}]}
    assert building.grade_rods(build, swapped).correct  # within the tolerance they are the same two places
    both_red = {"sticks": [{"slot": "a", "colour": "red"}, {"slot": "b", "colour": "red"}]}
    assert building.grade_rods(build, both_red).reason == "wrong_colour"


def test_a_log_missing_its_start_is_not_replayed() -> None:
    grid = building.Grid(cols=1, rows=1)
    drop: dict[str, Any] = {"action": "drop", "target": {"cell": [0, 0]}}
    for log in ([{**drop, "seq": 7}], [drop] * 501):
        with pytest.raises(ValueError, match="not complete"):
            building.replay_cubes(grid, log)
        with pytest.raises(ValueError, match="not complete"):
            building.replay_rods(log)
    assert building.replay_cubes(grid, [{**drop, "seq": 1}]) == [[1]]


def test_a_box_may_be_called_answer() -> None:
    build = building.RodBuild.model_validate(
        {
            "slots": [_slot("a", 0)],
            "goal": [{"slot": "a"}],
            "counts": [{"id": "answer", "label": "answer", "answer": 1}],
        }
    )
    gen = ManipulativesGenerator()
    built = _build(gen, ManipulativesParams(variant="rods", rods=build))
    assert gen.verify_round(built, built.key) == []


def test_endless_marking_leaves_room_to_finish() -> None:
    p = guess.GuessParams(domain="number", range=(0, 8), questions=("lt",), secret=3)
    game = guess.new_game(p)
    game.act({"type": "ask", "value": ["lt", 5]})
    for _ in range(1100):
        game.act({"type": "mark", "value": [8]})
    game.act({"type": "guess", "value": [3]})
    assert game.solved
    assert guess.check_game(p, game.response()).correct


def test_weekday_count_ignores_the_process_first_weekday() -> None:
    p = CalendarDaysParams.model_validate({"op": "weekday_count", "year": 2018, "n": 1, "weekday": "Monday"})
    before = calendar.firstweekday()
    calendar.setfirstweekday(calendar.SUNDAY)
    try:
        assert check_calendar(p, {"answer": 5}).correct
    finally:
        calendar.setfirstweekday(before)


@pytest.mark.parametrize(
    "params",
    [
        {"op": "weekday_of", "date": "2018-06-03", "year": 2020, "show": "year"},
        {"op": "read_date", "date": "2018-06-03", "year": 2020, "show": "month"},
        {"op": "today", "today": "2018-06-03", "year": 2020, "show": "month"},
    ],
)
def test_a_calendar_of_another_year_is_refused(params: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        CalendarDaysParams.model_validate(params)
    assert CalendarDaysParams.model_validate({**params, "year": 2018})


def test_an_unmarked_month_view_names_its_month() -> None:
    p = CalendarDaysParams.model_validate({"op": "weekday_of", "date": "2018-06-03", "show": "month"})
    built = _build(CalendarDaysGenerator(), CalendarDaysGeneratorParams(question=p))
    assert built.stimulus["calendar"] == {"view": "month", "year": 2018, "marks": [], "month": 6}


def test_keys_leave_out_what_older_releases_do_not_know() -> None:
    cases: list[tuple[Any, Any, set[str]]] = [
        (CalendarDaysGenerator(), {"op": "weekday_nth"}, {"device_date", "weekday"}),
        (PathCountGenerator(), {"task": "extreme"}, {"min_routes", "draw_roads", "colours", "background"}),
        (NumberLineMarkingGenerator(), {"task": "mark"}, {"pairs", "distance", "step_lengths", "optional"}),
        (NumberLineMarkingGenerator(), {"task": "jumps"}, {"pairs", "distance", "step_lengths", "optional"}),
    ]
    for gen, params, new in cases:
        built = _build(gen, gen.ParamsModel.model_validate(params))
        assert not new & set(built.key["params"])
        assert all(not {"ask", "pictures", "snap"} & set(line) for line in built.key["params"].get("lines", []))
        assert all("given" not in jump for jump in built.key["params"].get("jumps", []))
        assert gen.verify_round(built, built.key) == []


def _directed(starts: list[str], **kw: Any) -> dict[str, Any]:
    names = ["s", "a", "g1", "g2"]
    return {
        "task": "sum-route", "starts": starts, "goals": ["g1", "g2"], "target_sum": 2,
        "nodes": [{"id": n, "x": i / 4, "y": 0, "value": 1 if n in ("s", "g1") else 0} for i, n in enumerate(names)],
        "edges": [{"a": a, "b": b, "directed": True} for a, b in (("s", "g1"), ("s", "a"), ("a", "g1"), ("g1", "g2"))],
        **kw,
    }  # fmt: skip


def test_a_sum_route_stops_at_the_first_goal() -> None:
    p = PathCountParams.model_validate(_directed(["s"], min_routes=2))
    assert check_path_count(p, {"paths": [["s", "g1"], ["s", "a", "g1"]]}).correct
    assert check_path_count(p, {"paths": [["s", "g1"], ["s", "g1", "g2"]]}).reason == "wrong_end"


def test_a_start_listed_twice_does_not_make_two_routes() -> None:
    assert len(all_routes(PathCountParams.model_validate(_directed(["s", "s"])))) == 2
    one = {**_directed(["s", "s"], min_routes=2), "edges": [{"a": "s", "b": "g1"}]}
    with pytest.raises(ValidationError):
        PathCountParams.model_validate(one)


def test_exits_example_survives_a_maze_that_exhausts_the_route_search() -> None:
    # A clique off the only road to the goal: a depth-first search wanders it for longer than its budget.
    clique = [f"a{i:02}" for i in range(12)]
    edges = [("s", "h"), ("h", "z"), ("t", "y")] + [("h", c) for c in clique]
    edges += [(c, d) for i, c in enumerate(clique) for d in clique[i + 1 :]]
    p = PathCountParams.model_validate(
        {"task": "exits", "starts": ["s", "t"], "goals": ["z", "y"],
         "nodes": [{"id": n, "x": 0.5, "y": 0.5} for n in ("s", "t", "h", "z", "y", *clique)],
         "edges": [{"a": a, "b": b} for a, b in edges]}
    )  # fmt: skip
    gen = PathCountGenerator()
    built = _build(gen, PathCountGeneratorParams(question=p))
    assert gen.verify_round(built, built.key) == []


def test_a_device_date_template_cannot_be_published() -> None:
    registry = GeneratorRegistry()
    registry.register(CalendarDaysGenerator())
    spec = RoundTemplate.model_validate(
        {
            "schema_version": 1,
            "id": "today",
            "role": "practice",
            "title": "Today",
            "description": "What is the date today?",
            "icon": {"picture": "abacus"},
            "area": "maths",
            "curriculum": {"skills": [{"skill": "maths.number.add_sub.calculate", "role": "primary"}]},
            "mechanics": {
                "stimulus": {"stage": "today", "prompt_modality": "spoken_and_text"},
                "interaction": "encode_compose",
                "scoring": "verifier_check",
                "option_renderer": None,
            },
            "inputs": {"items": {"source": "procedural"}},
            "generator": {
                "ref": "strata.maths.calendar_days",
                "version": 1,
                "params": {"question": {"op": "today", "today": "device"}},
                "data": {},
            },
            "steps": [{"label": "one", "scaffolding": "independent"}],
            "wording": {},
        }
    )
    for mode, refused in (("draft", False), ("publish", True)):
        report = verify_template(spec, registry, VerificationContext(), mode=mode, seeds=3)
        assert ("SWEEP_NEEDS_TODAY" in {i.code for i in report.issues}) is refused, report.issues
