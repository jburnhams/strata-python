"""The games engine and `strata.maths.game_engine@1`: every rule set, replay, tampering and 1000 games each."""

# ruff: noqa: S311
from __future__ import annotations

import random
from typing import Any, cast, get_args

import pytest
from pydantic import ValidationError

from strata_python.games.engine import (
    Game,
    GameParams,
    RulesName,
    check_game,
    example,
    legal_moves,
    play,
    replay,
)
from strata_python.games.rules import RULESETS
from strata_python.maths.game_engine import GameEngineGenerator, GameEngineParams
from strata_python.templates.model import EmptyModel, Step, VerificationContext, Wording

RULES = get_args(RulesName)
FOUR = tuple({"id": f"p{i}", "colour": "red", "control": "pupil" if i == 1 else "computer"} for i in range(1, 5))


def _game(rules: str, **kw: Any) -> Game:
    return Game(GameParams.model_validate({"rules": rules, **kw}))


def _set(game: Game, drawn: list[int], **at: str) -> None:
    game.drawn = drawn
    game.table.at.update(at)


def _targets(game: Game) -> set[str]:
    return {m.to for m in legal_moves(game)}


def test_worked_example_hedgehog() -> None:
    game = _game("hedgehog")
    _set(game, [2], p1="p1:3")
    assert _targets(game) == {"p1:5"}
    game.act({"type": "move", "to": "p1:5"})
    assert game.winners == ["p1"]
    assert game.over

    game = _game("hedgehog")
    _set(game, [3], p1="p1:3")
    assert legal_moves(game) == []
    game.act({"type": "move", "to": "p1:5"})
    assert game.events[-1]["type"] == "illegal"
    assert game.table.at["p1"] == "p1:3"
    game.act({"type": "pass"})
    assert any(e["type"] == "pass" for e in game.events)


def test_hedgehog_remove_and_zero_card() -> None:
    game = _game("hedgehog", variant="remove")
    assert game.table.at["p1"] == "p1:5"
    _set(game, [3], p1="p1:2")
    assert legal_moves(game) == []
    _set(game, [2], p1="p1:2")
    assert _targets(game) == {"p1:0"}
    _set(game, [0])
    assert legal_moves(game) == []


def test_worked_example_turtles_and_bump() -> None:
    game = _game("turtles")
    _set(game, [4], p1="r2", p2="r5")
    assert _targets(game) == {"r5"}
    game.act({"type": "move", "to": "r6"})
    assert game.events[-1]["type"] == "illegal"
    game.act({"type": "move", "to": "r5"})
    bump = next(e for e in game.events if e["type"] == "effect")
    assert (bump["value"], bump["to"]) == ("bump", "r8")


def test_exact_finish_and_no_move() -> None:
    game = _game("turtles")
    _set(game, [5], p1="r14")
    assert legal_moves(game) == []
    _set(game, [3], p1="r14")
    assert _targets(game) == {"home:p1"}
    for rules, at, good, bad in [
        ("difference", "t17", [5, 3], [6, 1]),
        ("dog", "d17", [2], [3]),
        ("mice", "m28", [2, 6], [3, 6]),
    ]:
        game = _game(rules)
        _set(game, good, p1=at)
        assert game.table.goals["p1"] in _targets(game)
        _set(game, bad, p1=at)
        assert legal_moves(game) == []
    game = _game("difference")
    _set(game, [4, 4])
    assert legal_moves(game) == []


def test_bumps_and_misses() -> None:
    diff = _game("difference")
    _set(diff, [6, 3], p2="t3")
    diff.act({"type": "move", "to": "t3"})
    assert any(e.get("value") == "bump" and e["to"] == "t0" for e in diff.events)

    dog = _game("dog")
    _set(dog, [3], p2="d3")
    dog.act({"type": "move", "to": "d3"})
    assert any(e["type"] == "effect" and e["value"] == "miss" and e["player"] == "p1" for e in dog.events)

    plus = _game("dog", variant="plus_one")
    _set(plus, [2], p2="d3")
    plus.act({"type": "move", "to": "d3"})
    assert any(e.get("value") == "bump" and e["to"] == "d0" for e in plus.events)


def test_dog_offers_both_routes() -> None:
    dog = _game("dog")
    _set(dog, [2], p1="d3")
    assert _targets(dog) == {"d5", "k0"}


def test_birds_trailing_foot_and_push() -> None:
    birds = _game("birds")
    _set(birds, [3])
    assert [m.piece for m in legal_moves(birds)] == ["p1:L"]
    start = birds.table.routes["p1"]
    _set(birds, [2], **{"p1:L": start[4], "p1:R": start[1], "p2:L": start[3]})
    assert [m.piece for m in legal_moves(birds)] == ["p1:R"]
    birds.act({"type": "move", "to": start[3]})
    assert any(e.get("value") == "push" for e in birds.events)


def test_grid_parity_and_occupied() -> None:
    grid = _game("grid")
    _set(grid, [1])
    assert _targets(grid) == {"c2_6", "c4_6"}
    _set(grid, [2], p2="c3_4")
    assert _targets(grid) == set()
    _set(grid, [6], p2="c0_0")
    assert _targets(grid) == {"c3_0"}


def test_kittens_fence_and_six() -> None:
    cats = _game("kittens")
    _set(cats, [1], p1="c2_3")
    assert "c3_3" not in _targets(cats)
    assert "c1_3" in _targets(cats)
    _set(cats, [6], p1="c0_6")
    assert _targets(cats) == {"c6_6", "c0_0"}


def test_mice_arrows_and_occupied() -> None:
    mice = _game("mice")
    _set(mice, [4, 1], p2="m9")
    mice.act({"type": "move", "to": "m4"})
    assert [e["value"] for e in mice.events if e["type"] == "effect"][:2] == ["arrow", "further"]


def test_baskets_and_snails_need_the_right_number() -> None:
    baskets = _game("baskets")
    _set(baskets, [3])
    assert _targets(baskets) == {"b9"}
    baskets.act({"type": "move", "to": "b9"})
    _set(baskets, [3])
    assert legal_moves(baskets) == [] or baskets.player.id != "p1"
    snails = _game("snails")
    _set(snails, [5])
    assert _targets(snails) == {"s8"}


def test_custom_board() -> None:
    spaces = [{"id": f"a{i}", "x": i / 10, "y": 0.5, "next": [f"a{i + 1}"] if i < 9 else []} for i in range(10)]
    board = {"spaces": spaces, "starts": {"p1": "a0", "p2": "a0"}, "goal": "a9"}
    game = _game("difference", board=board)
    assert check_game(game.params, example(game.params)).correct
    loop = [dict(s) for s in spaces]
    loop[5]["next"] = ["a0"]
    with pytest.raises(ValidationError):
        _game("difference", board={**board, "spaces": loop})
    with pytest.raises(ValidationError):
        _game("turtles", board=board)


@pytest.mark.parametrize(
    "bad",
    [
        {"rules": "hedgehog", "variant": "plus_one"},
        {"rules": "hedgehog", "players": [FOUR[1], FOUR[2]]},
        {"rules": "hedgehog", "players": [FOUR[0], FOUR[0]]},
        {"rules": "dog", "deck": {1: 2}},
        {"rules": "hedgehog", "deck": {}},
        {"rules": "dog", "dice": 2},
        {"rules": "dog", "turn_limit": 9},
    ],
)
def test_bad_params(bad: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        GameParams.model_validate(bad)


@pytest.mark.parametrize("rules", RULES)
def test_replay_is_identical(rules: str) -> None:
    params = GameParams.model_validate({"rules": rules, "seed": 7, "players": FOUR})
    first = example(params)
    assert example(params) == first
    assert replay(params, first["events"]).response() == first


def test_tampering_is_rejected() -> None:
    params = GameParams(rules="hedgehog", seed=7)
    good = example(params)
    assert check_game(params, good).correct
    events = [dict(e) for e in good["events"]]
    drawn = next(e for e in events if e["type"] == "draw" and e["player"] == "p1")
    drawn["value"] = [(drawn["value"][0] + 1) % 4]
    assert check_game(params, {**good, "events": events}).reason == "tampered"
    computer = [dict(e) for e in good["events"]]
    computer.pop(next(i for i, e in enumerate(computer) if e["player"] == "p2"))
    assert check_game(params, {**good, "events": computer}).reason == "tampered"
    assert check_game(params, {**good, "seed": 8}).reason == "wrong_game"
    assert check_game(params, {**good, "seed": True}).reason == "wrong_game"


BAD_LOGS: list[list[Any]] = [
    [1],
    [None],
    [{"type": "draw", "player": []}],
    [{}] * 9999,
    [{"type": "move", "player": "p1", "to": 10**30}],
]


@pytest.mark.parametrize("events", BAD_LOGS)
def test_hostile_logs(events: list[object]) -> None:
    params = GameParams(rules="turtles", seed=1)
    v = check_game(params, {"rules": "turtles", "seed": 1, "events": events})
    assert not v.correct


def test_illegal_first_action_lowers_the_score() -> None:
    params = GameParams(rules="turtles", seed=3)
    game = Game(params)
    game.act({"type": "draw"})
    game.act({"type": "move", "to": "nowhere"})
    while not game.over:
        game.act(game.choose())
    v = check_game(params, game.response())
    assert v.reason == "illegal_move"
    assert 0 < v.score < 1


def test_pass_when_a_move_exists_is_illegal() -> None:
    game = _game("difference")
    _set(game, [6, 1])
    game.act({"type": "pass"})
    assert game.events[-1]["type"] == "illegal"


def test_quit_and_unfinished() -> None:
    params = GameParams(rules="mice", seed=2)
    assert check_game(params, example(params, quit_after=2)).reason == "unscored"
    assert check_game(params, example(params, quit_after=8)).correct
    game = play(params, [], {"type": "draw"})
    assert check_game(params, game.response()).reason == "unscored"
    for _ in range(4):
        game.act(game.choose())
    assert check_game(params, game.response()).reason == "unfinished"


def test_hints_off_names_no_target() -> None:
    game = _game("turtles", hints=False)
    game.act({"type": "draw"})
    view = game.view()
    assert view["legal"] == []
    assert view["can_move"] is None


@pytest.mark.parametrize("rules", RULES)
def test_thousand_computer_games_end_legally(rules: str) -> None:
    players = FOUR[:2]
    limited = 0
    for seed in range(1000):
        params = GameParams.model_validate({"rules": rules, "seed": seed, "players": players, "turn_limit": 200})
        game = Game(params)
        while not game.over:
            game.act(game.choose())
        assert not any(e["type"] == "illegal" for e in game.events)
        assert all(at in game.table.spaces for at in game.table.at.values())
        limited += not game.winners
    # Every game ends inside the limit or says so; most must really finish.
    assert limited < 100


def test_generator_sweep() -> None:
    gen = GameEngineGenerator()
    for seed in range(60):
        args = (VerificationContext(), GameEngineParams(), EmptyModel(), Wording())
        step = Step(label="s", scaffolding="independent")
        built = gen.generate(*args, step, random.Random(seed))
        assert gen.generate(*args, step, random.Random(seed)) == built
        assert gen.verify_round(built, built.key) == []
        samples = gen.sample_responses(built, built.key)
        for ok in samples.valid:
            v = gen.check(built.key, ok)
            assert v.correct or v.reason == "unscored"
        for bad in samples.invalid:
            assert not gen.check(built.key, bad).correct
        for trap in samples.traps:
            assert gen.check(built.key, trap.response).reason == trap.misconception


def test_every_rule_set_is_named() -> None:
    assert set(RULESETS) == set(RULES)


def test_recount_names_each_space_after_a_refused_move() -> None:
    game = Game(GameParams(rules="turtles", seed=3))
    game.act({"type": "draw"})
    while not game.legal():
        game.act({"type": "pass"})
        game.act({"type": "draw"})
    assert game.view()["recount"] is None
    game.act({"type": "move", "to": "nowhere", "input": "pen", "t": 40})
    assert game.events[-1]["input"] == "pen"
    assert game.events[-1]["t"] == 40
    recount = game.view()["recount"]
    assert recount["tries"] == 1
    path = recount["paths"][0]
    assert path["spaces"][-1] == game.legal()[0].to
    assert len(path["spaces"]) == cast("list[int]", game.drawn)[0] - 1
    game.act({"type": "move", "to": game.legal()[0].to, "input": "nose"})
    assert [e["input"] for e in game.events if e["type"] == "move" and e["input"] != "auto"][-1] == "touch"


@pytest.mark.parametrize("rules", RULES)
def test_walks_follow_every_legal_move(rules: str) -> None:
    for seed in range(20):
        game = Game(GameParams.model_validate({"rules": rules, "seed": seed}))
        for _ in range(12):
            if game.over:
                break
            if game.phase == "move":
                for walk in game.rules.walks(game.table, game.player.id, cast("list[int]", game.drawn)):
                    assert all(s in game.table.spaces for s in walk["spaces"])
                    if not walk["short"]:
                        assert walk["spaces"]
            game.act(game.choose())


def test_authored_board_flag() -> None:
    assert Game(GameParams(rules="mice", seed=1)).view()["authored"] is True


def test_a_game_cut_off_before_three_turns_is_unscored() -> None:
    last = tuple({**p, "control": "pupil" if p["id"] == "p4" else "computer"} for p in FOUR)
    params = GameParams.model_validate(
        {"rules": "turtles", "seed": 2, "turn_limit": 10, "players": last, "deck": {1: 5}}
    )
    game = Game(params)
    while not game.over:
        game.act(game.choose())
    assert not game.winners
    assert [e["player"] for e in game.events if e["type"] == "draw"].count("p4") == 2  # turns 4 and 8 of 10
    assert check_game(params, game.response()).reason == "unscored"
