"""MEP board-games (`guess`), routes-and-mazes and stick-and-build marking."""

# ruff: noqa: S311
from __future__ import annotations

import random
from typing import Any

import pytest
from pydantic import ValidationError

from strata_python import building
from strata_python.games import guess
from strata_python.games.engine import GameParams, example, replay
from strata_python.manipulatives import grade
from strata_python.maths.game_engine import GameEngineGenerator, GameEngineParams
from strata_python.maths.manipulatives import ManipulativesGenerator, ManipulativesParams, matchstick_board
from strata_python.maths.path_count import (
    PathCountGenerator,
    PathCountGeneratorParams,
    PathCountParams,
    all_routes,
    check_path_count,
    exits,
)
from strata_python.templates.model import EmptyModel, Step, VerificationContext, Wording

_NUMBER = ("odd", "even", "lt", "gt", "eq", "digits")


def _build(gen: Any, params: Any, seed: int = 1) -> Any:
    return gen.generate(
        VerificationContext(), params, EmptyModel(), Wording(), Step(label="s", scaffolding="independent"),
        random.Random(seed),
    )  # fmt: skip


def _verified(gen: Any, params: Any, seed: int = 1) -> Any:
    built = _build(gen, params, seed)
    assert gen.verify_round(built, built.key) == []
    samples = gen.sample_responses(built, built.key)
    for good in samples.valid:
        assert gen.check(built.key, good).correct
    for bad in samples.invalid:
        assert not gen.check(built.key, bad).correct
    for trap in samples.traps:
        assert gen.check(built.key, trap.response).reason == trap.misconception
    return built


# ---------------------------------------------------------------- guess


def _guess(**kw: Any) -> guess.GuessParams:
    return guess.GuessParams.model_validate({"domain": "number", "range": (0, 8), "questions": _NUMBER, **kw})


def _ask(*value: Any) -> dict[str, Any]:
    return {"type": "ask", "value": list(value)}


def _say(value: Any, kind: str = "guess") -> dict[str, Any]:
    return {"type": kind, "value": [value]}


def test_guess_worked_example_and_events_without_answers() -> None:
    p = _guess(secret=3, seed=7)
    sent = [_ask("odd"), _ask("lt", 5), _say(1), _say(3)]
    game = guess.replay(p, sent)
    assert [e["answer"] for e in game.events] == [True, True, False, True]
    response = {"rules": "guess", "seed": 7, "events": sent, "finished": True}
    assert guess.check_game(p, response).correct
    assert guess.check_game(p, game.response()).correct
    assert guess.check_game(p, {**response, "events": [_say(3)]}).reason == "unscored"
    assert guess.check_game(p, {**response, "events": sent[:2]}).reason == "unfinished"
    assert guess.check_game(p, {**response, "seed": 8}).reason == "wrong_game"
    assert guess.check_game(p, {**response, "events": [{**sent[0], "answer": False}, *sent[1:]]}).reason == "tampered"
    assert guess.check_game(p, {**response, "events": [*sent, _ask("odd")]}).reason == "tampered"
    assert guess.check_game(p, {**response, "events": "x"}).reason == "invalid_value"


def test_guess_marks_illegal_actions_turn_limit_and_hidden_secret() -> None:
    p = _guess(secret=3, turn_limit=6)
    game = guess.new_game(p)
    assert "secret" not in game.view()
    game.act({"type": "mark", "value": [3, 4]})
    game.act({"type": "mark", "value": [4]})  # the smaller set undoes the cross on the secret
    assert game.view()["crossed"] == [4]
    for bad in (
        _ask("lt", 99), _ask("colour", "red"), _ask("odd", 1), _say(9), {"type": "mark", "value": [4, 4]},
        _say(True),
    ):  # fmt: skip
        game.act(bad)
    assert [e["type"] for e in game.events[2:]] == ["illegal"] * 6
    assert game.turns == 0
    game.act(_say(1))
    game.act(_say(1))
    assert game.events[-1]["type"] == "illegal"
    for _ in range(5):
        game.act(_ask("odd"))
    assert game.over
    assert not game.solved
    assert game.view()["secret"] == 3
    assert guess.check_game(p, game.response()).reason == "unscored"
    assert guess.replay(p, game.events).events == game.events
    quitter = guess.play(p, [], {"type": "quit"})
    assert guess.check_game(p, quitter.response()).reason == "unscored"


def test_guess_predicates_answer_for_every_candidate() -> None:
    p = _guess(range=(0, 20))
    wants: dict[str, Any] = {
        "odd": lambda c, v: c % 2 == 1, "even": lambda c, v: c % 2 == 0, "lt": lambda c, v: c < v,
        "gt": lambda c, v: c > v, "eq": lambda c, v: c == v, "digits": lambda c, v: len(str(c)) == v,
    }  # fmt: skip
    for secret in p.candidates():
        game = guess.new_game(p.model_copy(update={"secret": secret, "turn_limit": 30}))
        for question, want in wants.items():
            args = () if question in ("odd", "even") else (2 if question == "digits" else 15,)
            game.act(_ask(question, *args))
            assert game.events[-1]["answer"] is want(secret, args[0] if args else None)


_LOGIC = [
    {"id": f"{s}-{c}-{z}", "shape": s, "colour": c, "size": z}
    for s in ("square", "circle", "triangle")
    for c in ("red", "blue")
    for z in ("big", "small")
]


@pytest.mark.parametrize(
    "params",
    [
        _guess(),
        _guess(range=(10, 20)),
        guess.GuessParams.model_validate(
            {"domain": "shape", "shapes": _LOGIC, "questions": ["shape", "colour", "size", "is"]}
        ),
    ],
)
def test_guess_example_finds_every_secret(params: guess.GuessParams) -> None:
    for seed in range(200):
        p = params.model_copy(update={"seed": seed})
        response = guess.example(p)
        assert guess.check_game(p, response).correct
        assert response == guess.example(p)


@pytest.mark.parametrize(
    "bad",
    [
        {"range": (0, 99), "questions": ["eq"], "turn_limit": 30},
        {"range": (0, 8), "turn_limit": 3},
        {"range": (0, 8), "questions": ["digits"]},
        {"range": (8, 0)},
        {"secret": 9},
        {"questions": ["colour"]},
        {"domain": "shape", "range": None, "shapes": _LOGIC[:3], "questions": ["is"]},
        {"domain": "shape", "range": None, "shapes": [*_LOGIC[:4], {**_LOGIC[0], "id": "x"}], "questions": ["is"]},
    ],
)
def test_guess_params_are_checked(bad: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        _guess(**bad)


def test_guess_rounds_from_the_generator() -> None:
    gen = GameEngineGenerator()
    for params in (
        GameEngineParams(rules="guess"),
        GameEngineParams(game=_guess(seed=4)),
        GameEngineParams.model_validate({"game": {"rules": "guess", "domain": "shape", "shapes": _LOGIC,
                                                  "questions": ["colour", "shape", "size"]}}),
    ):  # fmt: skip
        built = _verified(gen, params)
        assert "secret" not in str(built.stimulus)
        assert built.key["params"]["secret"] is not None


@pytest.mark.parametrize(
    ("rules", "variant"),
    [
        ("baskets", None), ("hedgehog", None), ("snails", None), ("turtles", None), ("dog", None),
        ("dog", "plus_one"), ("birds", None), ("grid", None), ("difference", None), ("mice", None), ("kittens", None),
    ],
)  # fmt: skip
def test_reception_bindings_load_and_replay(rules: str, variant: str | None) -> None:
    params = GameEngineParams.model_validate({"game": {"rules": rules, "variant": variant}})
    game = params.game
    assert isinstance(game, GameParams)
    assert replay(game, example(game)["events"]).over


# ---------------------------------------------------------------- routes


def _p006() -> dict[str, Any]:
    values = {"s": 0, "a": 0, "b": 1, "c": 1, "m": 0, "d": 1, "e": 2, "f": 0, "g": 0}
    at = {"s": (0, 1), "a": (1, 0), "b": (1, 1), "c": (1, 2), "m": (2, 1), "d": (3, 0), "e": (3, 1), "f": (3, 2),
          "g": (4, 1)}  # fmt: skip
    pairs = ["sa", "sb", "sc", "am", "bm", "cm", "md", "me", "mf", "dg", "eg", "fg"]
    return {
        "task": "sum-route", "target_sum": 2, "min_routes": 2, "starts": ["s"], "goals": ["g"],
        "nodes": [{"id": k, "x": at[k][0] / 4, "y": at[k][1] / 2, "value": v} for k, v in values.items()],
        "edges": [{"a": a, "b": b, "directed": True} for a, b in pairs],
    }  # fmt: skip


def test_sum_route_asks_for_different_ways() -> None:
    p = PathCountParams.model_validate(_p006())
    three = all_routes(p)
    assert sorted("".join(r) for r in three) == ["sameg", "sbmdg", "scmdg"]
    assert check_path_count(p, {"paths": three[:2]}).correct
    assert check_path_count(p, {"paths": three}).correct
    one = check_path_count(p, {"paths": [three[0], []]})
    assert (one.reason, one.score) == ("too_few", 0.5)
    assert check_path_count(p, {"paths": [three[0], three[0]]}).reason == "duplicate_route"
    assert check_path_count(p, {"paths": [three[0], list("sbmeg")]}).reason == "wrong_sum"
    assert check_path_count(p, {"paths": []}).reason == "no_route"
    assert check_path_count(p, {}).reason == "invalid_value"
    built = _verified(PathCountGenerator(), PathCountGeneratorParams(question=p))
    assert built.stimulus["min_routes"] == 2
    with pytest.raises(ValidationError):
        PathCountParams.model_validate({**_p006(), "min_routes": 4})


def _woven(**kw: Any) -> dict[str, Any]:
    return {
        "task": "exits", "starts": ["squirrel", "snail"], "goals": ["apple", "tree"],
        "nodes": [{"id": "squirrel", "x": 0, "y": 0}, {"id": "snail", "x": 0, "y": 1},
                  {"id": "apple", "x": 1, "y": 1}, {"id": "tree", "x": 1, "y": 0}],
        "edges": [{"a": "squirrel", "b": "apple", "points": [[0.5, 0.5]]},
                  {"a": "snail", "b": "tree", "points": [[0.5, 0.5]]}],
        **kw,
    }  # fmt: skip


def test_exits_of_a_woven_maze() -> None:
    p = PathCountParams.model_validate(_woven(background="art/maze-1", draw_roads=False, colours=["red", "blue"]))
    assert exits(p) == {"squirrel": ["apple"], "snail": ["tree"]}  # a crossing never switches paths
    right = {"squirrel": "apple", "snail": "tree"}
    assert check_path_count(p, {"exits": right}).correct
    assert check_path_count(p, {"exits": right, "paths": [["squirrel", "apple"], ["snail"]]}).correct
    half = check_path_count(p, {"exits": {"squirrel": "apple", "snail": "apple"}})
    assert (half.reason, half.score) == ("wrong_exit", 0.5)
    assert check_path_count(p, {"exits": {"squirrel": "apple"}}).reason == "incomplete"
    assert check_path_count(p, {"exits": {}}).reason == "empty"
    assert check_path_count(p, {"exits": right, "paths": [["squirrel", "tree"]]}).reason == "gap"
    assert check_path_count(p, {"exits": {"squirrel": "moon"}}).reason == "invalid_value"
    built = _verified(PathCountGenerator(), PathCountGeneratorParams(question=p))
    assert (built.stimulus["background"], built.stimulus["draw_roads"]) == ("art/maze-1", False)
    assert 'exits": ' not in str(built.stimulus)
    for seed in range(30):
        _verified(PathCountGenerator(), PathCountGeneratorParams(task="exits"), seed)


@pytest.mark.parametrize(
    "bad",
    [
        {"edges": [{"a": "squirrel", "b": "apple"}, {"a": "squirrel", "b": "tree"}]},
        {"edges": [{"a": "squirrel", "b": "apple"}, {"a": "snail", "b": "apple"}]},
        {"starts": ["squirrel"]},
        {"colours": ["red"]},
        {"min_routes": 2},
    ],
)
def test_bad_mazes_are_refused(bad: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        PathCountParams.model_validate({**_woven(), **bad})


# ---------------------------------------------------------------- sticks


@pytest.mark.parametrize(
    ("shown", "printed"),
    [
        (".XI+I=X.", ("IX.+I=X.", ".X.+I=XI")),
        ("VI-IV=IX", ("V.+IV=IX",)),
        ("X-IV.=IV", ("X-.VI=IV",)),
        ("VI+.VI=X", ("VI+IV.=X",)),
        ("XVII+.V=XX", ("XVI.+IV=XX",)),
        ("IX+IX.=XX", ("IX+.XI=XX",)),
    ],
)
def test_printed_stick_answers_are_one_move_away(shown: str, printed: tuple[str, ...]) -> None:
    board = matchstick_board(shown)
    assert board.sticks is not None
    have = set(board.sticks.preset)
    passing: list[set[str]] = []
    for out in sorted(have):
        for new in (s.id for s in board.sticks.slots if s.id not in have):
            state = have - {out} | {new}
            if grade(board, {"sticks": sorted(state)}).verdict.correct:
                passing.append(state)
    for solution in printed:
        other = matchstick_board(solution).sticks
        assert other is not None
        assert set(other.preset) in passing, solution


def _lattice() -> list[dict[str, Any]]:
    across = [{"id": f"h-{r}-{c}", "x1": c, "y1": r, "x2": c + 1, "y2": r} for r in range(3) for c in range(2)]
    down = [{"id": f"v-{r}-{c}", "x1": c, "y1": r, "x2": c, "y2": r + 1} for r in range(2) for c in range(3)]
    return [*across, *down]


_SQUARE = ("h-0-0", "h-1-0", "v-0-0", "v-0-1")
_RIGHT_ONE = ("h-0-1", "h-1-1", "v-0-1", "v-0-2")


def _rods(colours: bool = False, **kw: Any) -> building.RodBuild:
    goal = [{"slot": s, **({"colour": "blue" if s.startswith("h") else "red"} if colours else {})} for s in _SQUARE]
    return building.RodBuild.model_validate(
        {"slots": _lattice(), "goal": goal, "colours": ["blue", "red"] if colours else [], **kw}
    )


def _sticks(slots: tuple[str, ...], colour: str | None = None) -> list[dict[str, str]]:
    return [{"slot": s, **({"colour": colour} if colour else {})} for s in slots]


def test_shape_build_matches_after_a_shift_only() -> None:
    build = _rods(counts=[{"id": "rods", "label": "Rods", "answer": 4}])
    four = {"rods": 4}
    assert building.grade_rods(build, {"sticks": _sticks(_SQUARE), "inputs": four}).correct
    assert building.grade_rods(build, {"sticks": _sticks(_RIGHT_ONE), "inputs": four}).correct
    exact = _rods(match="exact")
    assert building.grade_rods(exact, {"sticks": _sticks(_RIGHT_ONE)}).reason == "missing_rods"
    short = building.grade_rods(build, {"sticks": _sticks(_SQUARE[:3]), "inputs": four})
    assert (short.reason, short.score) == ("missing_rods", 0.5)
    assert building.grade_rods(build, {"sticks": _sticks((*_SQUARE, "h-2-0")), "inputs": four}).reason == "extra_rods"
    assert building.grade_rods(build, {"sticks": _sticks(_SQUARE)}).reason == "wrong_count"
    assert building.grade_rods(build, {}).reason == "empty"
    for bad in ([*_sticks(_SQUARE), {"slot": "h-0-0"}], [{"slot": "nowhere"}], ["h-0-0"]):
        assert building.grade_rods(build, {"sticks": bad}).reason == "invalid_value"
    assert building.grade_rods(build, {"inputs": {"rods": True}}).reason == "invalid_value"


def test_shape_build_colours_follow_the_shift() -> None:
    build = _rods(colours=True)
    moved = [{"slot": s, "colour": "blue" if s.startswith("h") else "red"} for s in _RIGHT_ONE]
    assert building.grade_rods(build, {"sticks": moved}).correct
    assert building.grade_rods(build, {"sticks": _sticks(_SQUARE, "red")}).reason == "wrong_colour"
    assert building.grade_rods(build, {"sticks": _sticks(_SQUARE)}).reason == "invalid_value"
    drop = [
        {"action": "drop", "target": {"stick": r["slot"]}, "colour": r["colour"], "from": "tray"}
        for r in building.example_rods(build)["sticks"]
    ]
    log = [*drop, {"action": "remove", "target": {"stick": "h-0-0"}}, {"action": "undo"}]
    assert building.grade_rods(build, building.replay_rods(log)).correct


def test_rod_rounds_show_the_model_only_to_copy() -> None:
    for shown in (True, False):
        build = _rods(show_model=shown, counts=[{"id": "n", "label": "Squares", "answer": 1}])
        built = _verified(ManipulativesGenerator(), ManipulativesParams(variant="rods", rods=build))
        assert ("model" in built.stimulus) is shown
    with pytest.raises(ValidationError):
        ManipulativesParams(variant="rods")
    with pytest.raises(ValidationError):
        _rods(colours=True, goal=[{"slot": "h-0-0"}])


# ---------------------------------------------------------------- cubes


def _cubes(task: str = "from_top_view", heights: Any = ((1, 2, 1),), **kw: Any) -> building.CubeBuild:
    grid = {"rows": len(heights), "cols": len(heights[0])}
    return building.CubeBuild.model_validate({"task": task, "grid": grid, "heights": heights, **kw})


def test_cube_marking() -> None:
    top = _cubes()
    assert building.grade_cubes(top, {"heights": [[1, 2, 1]], "total": 4}).correct
    assert building.grade_cubes(top, {"heights": [[0, 0, 0], [1, 2, 1]]}).correct
    assert building.grade_cubes(top, {"heights": [[2, 1, 1]]}).reason == "wrong_shape"
    assert building.grade_cubes(top, {"heights": [[1], [2], [1]]}).reason == "wrong_shape"
    assert building.grade_cubes(_cubes("copy"), {"heights": [[1], [2], [1]]}).correct
    assert building.grade_cubes(top, {"heights": [[0]]}).reason == "empty"
    assert building.grade_cubes(top, {"heights": [[1], [1, 1]]}).reason == "invalid_value"
    count = _cubes("count")
    assert building.grade_cubes(count, {"total": 4}).correct
    assert building.grade_cubes(count, {"total": 3}).reason == "wrong_count"
    assert building.grade_cubes(count, {}).reason == "empty"
    five = _cubes("any_with_total", ((1, 1, 1), (1, 1, 1)), total=5)
    assert building.grade_cubes(five, {"heights": [[4, 1, 0]]}).correct
    assert building.grade_cubes(five, {"heights": [[4, 0, 1]]}).reason == "not_joined"
    assert building.grade_cubes(five, {"heights": [[4, 0, 0]]}).reason == "wrong_count"


@pytest.mark.parametrize(
    "build",
    [
        _cubes("copy", ((2, 1), (1, 0))),
        _cubes("count", ((2, 2, 1), (1, 1, 1))),
        _cubes(),
        _cubes("any_with_total", ((1, 0), (0, 0)), total=13),
    ],
)
def test_cube_rounds(build: building.CubeBuild) -> None:
    built = _verified(ManipulativesGenerator(), ManipulativesParams(variant="cubes", cubes=build))
    if build.task == "count":
        assert set(built.stimulus) == {"kind", "mode", "task", "grid", "picture"}
    events = [
        {"action": "drop", "target": {"cell": [0, 0]}},
        {"action": "drop", "target": {"cell": [0, 0]}},
        {"action": "remove", "target": {"cell": [0, 0]}},
        {"action": "drop", "target": {"cell": [9, 9]}},
    ]
    assert building.replay_cubes(build.grid, events)[0][0] == 1
    assert building.replay_cubes(build.grid, [*events, {"action": "reset"}, {"action": "undo"}])[0][0] == 1


def test_a_column_out_of_sight_is_refused() -> None:
    with pytest.raises(ValidationError):
        _cubes("count", ((1, 0), (0, 3)))
    assert _cubes("from_top_view", ((1, 0), (0, 3)))
