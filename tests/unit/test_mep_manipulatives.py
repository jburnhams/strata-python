"""The manipulatives rule checker and `strata.maths.manipulatives@1` (MEP spec `manipulatives.md`)."""

from __future__ import annotations

import random
from typing import Any

import pytest

from strata_python.manipulatives import (
    MAX_EVENTS,
    ManipulativesSpec,
    evaluate_statement,
    grade,
    parse_sticks,
    replay,
    solve,
    stimulus,
)
from strata_python.maths.manipulatives import (
    PUZZLES,
    ManipulativesGenerator,
    ManipulativesParams,
    matchstick_board,
)
from strata_python.templates.model import EmptyModel, Step, VerificationContext, Wording


def spec_of(**kw: Any) -> ManipulativesSpec:
    kw.setdefault("items", [{"kind": "counter"}])
    kw.setdefault("zones", [{"id": "a"}, {"id": "b"}])
    return ManipulativesSpec.model_validate(kw)


def zones(**z: int) -> dict[str, Any]:
    return {"zones": {k: {"counter": v} for k, v in z.items()}}


def test_worked_example_top_up() -> None:
    spec = ManipulativesSpec.model_validate(
        {
            "items": [{"kind": "square", "supply": 20}],
            "zones": [{"id": "z", "preset": {"square": 6}}],
            "rules": [{"count": {"zone": "z", "eq": 16}}],
        }
    )
    assert grade(spec, {"zones": {"z": {"square": 16}}}).verdict.correct
    wrong = grade(spec, {"zones": {"z": {"square": 10}}}).verdict
    assert (wrong.correct, wrong.reason) == (False, "count")
    assert grade(spec, {"zones": {"z": {"square": 3}}}).verdict.reason == "preset_removed"
    assert grade(spec, {"zones": {"z": {}}}).verdict.reason == "preset_removed"


def test_worked_example_swapped_names() -> None:
    spec = ManipulativesSpec.model_validate(
        {
            "items": [{"kind": "doll", "supply": 7}],
            "zones": [{"id": "z1"}, {"id": "z2"}],
            "rules": [{"count": {"zone": "z1", "eq": 2}}, {"count": {"zone": "z2", "eq": 5}}],
        }
    )
    assert grade(spec, {"zones": {"z1": {"doll": 2}, "z2": {"doll": 5}}}).verdict.correct
    wrong = grade(spec, {"zones": {"z1": {"doll": 5}, "z2": {"doll": 2}}})
    assert wrong.verdict.reason == "swapped"
    assert [r.passed for r in wrong.rules] == [False, False]
    assert "must have 2. It has 5" in wrong.rules[0].message


# (rule, extra spec, passing state, failing state, reason)
RULE_CASES: list[tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], str]] = [
    ({"count": {"zone": "a", "min": 2, "max": 3}}, {}, zones(a=3), zones(a=4), "count"),
    ({"count": {"zone": "a", "kind": "counter", "min": 1}}, {}, zones(a=1), zones(), "count"),
    ({"total": {"zones": ["a", "b"], "value": 5}}, {}, zones(a=2, b=3), zones(a=2, b=2), "total"),
    ({"relation": {"a": "a", "op": "<", "b": "b"}}, {}, zones(a=0, b=1), zones(a=1, b=1), "relation"),
    ({"relation": {"a": "a", "op": ">=", "b": 2}}, {}, zones(a=2), zones(a=1), "relation"),
    ({"relation": {"a": "a", "op": "<=", "b": {"zone": "b"}}}, {}, zones(a=1, b=1), zones(a=2), "relation"),
    ({"relation": {"a": "b", "op": "=", "b": "a", "offset": 2}}, {}, zones(a=1, b=3), zones(a=1, b=2), "relation"),
    ({"distinct": {"zones": ["a", "b"]}}, {}, zones(a=1, b=2), zones(a=2, b=2), "not_distinct"),
    ({"strict_min": {"zone": "a"}}, {}, zones(a=1, b=2), zones(a=2, b=2), "not_fewest"),
    ({"strict_max": {"zone": "a", "among": ["b"]}}, {}, zones(a=3, b=2), zones(a=2, b=2), "not_most"),
    ({"parity": {"zone": "a", "is": "even"}}, {}, zones(a=0), zones(a=3), "parity"),
    (
        {"any_of": [{"count": {"zone": "a", "eq": 1}}, {"count": {"zone": "a", "eq": 3}}]},
        {},
        zones(a=3),
        zones(a=2),
        "rule",
    ),
    (
        {"equals_input": {"zone": "a", "input": "n"}},
        {"inputs": ["n"]},
        {**zones(a=2), "inputs": {"n": 2}},
        {**zones(a=2), "inputs": {"n": 3}},
        "input",
    ),
]


@pytest.mark.parametrize(("rule", "extra", "good", "bad", "reason"), RULE_CASES)
def test_every_rule_type_passes_and_fails(
    rule: dict[str, Any], extra: dict[str, Any], good: dict[str, Any], bad: dict[str, Any], reason: str
) -> None:
    spec = spec_of(rules=[rule], **extra)
    assert grade(spec, good).verdict.correct
    verdict = grade(spec, bad).verdict
    assert not verdict.correct
    assert verdict.reason in (reason, "swapped")


def test_combination_p012_six_distinct_meals() -> None:
    kinds = ["fish", "sausage", "chips", "ice", "cake", "fruit"]
    ids = [f"t{i}" for i in range(6)]
    spec = ManipulativesSpec.model_validate(
        {
            "items": [{"kind": k} for k in kinds],
            "zones": [{"id": i} for i in ids],
            "rules": [
                {
                    "combination": {
                        "zones": ids,
                        "choose_from": [["fish", "sausage"], ["chips"], ["ice", "cake", "fruit"]],
                    }
                }
            ],
        }
    )
    meals = [{main: 1, "chips": 1, pud: 1} for main in ("fish", "sausage") for pud in ("ice", "cake", "fruit")]
    assert grade(spec, {"zones": dict(zip(ids, meals, strict=True))}).verdict.correct
    repeated = [*meals[:5], meals[0]]
    assert grade(spec, {"zones": dict(zip(ids, repeated, strict=True))}).verdict.reason == "combination"
    two_puds = [{**meals[0], "cake": 1}, *meals[1:]]
    assert not grade(spec, {"zones": dict(zip(ids, two_puds, strict=True))}).verdict.correct


def test_p105_five_children_13p() -> None:
    ids = ["z1", "z2", "c", "d", "e"]
    spec = ManipulativesSpec.model_validate(
        {
            "items": [{"kind": f"p{v}", "value": v} for v in (1, 2, 5, 10)],
            "zones": [{"id": i} for i in ids],
            "rules": [
                *({"total": {"zones": [i], "value": 13}} for i in ids),
                {"distinct": {"zones": ids}},
                {"strict_min": {"zone": "z1"}},
                {"strict_max": {"zone": "z2"}},
            ],
        }
    )
    coins = {
        "z1": {"p10": 1, "p2": 1, "p1": 1},
        "z2": {"p1": 13},
        "c": {"p5": 2, "p2": 1, "p1": 1},
        "d": {"p5": 1, "p2": 4},
        "e": {"p10": 1, "p1": 3},
    }
    assert grade(spec, {"zones": coins}).verdict.correct
    assert grade(spec, {"zones": {**coins, "c": coins["e"]}}).verdict.reason == "not_distinct"


def test_p112_colour_a_set_and_p109_columns() -> None:
    eggs = ManipulativesSpec.model_validate(
        {
            "items": [{"kind": f"egg-{c}", "colour": c} for c in ("yellow", "blue", "red")],
            "zones": [{"id": "z", "capacity": 17}],
            "rules": [
                {
                    "relation": {
                        "a": {"zone": "z", "kind": "egg-yellow"},
                        "op": "=",
                        "b": {"zone": "z", "kind": "egg-blue"},
                    }
                },
                *({"parity": {"zone": "z", "kind": f"egg-{c}", "is": "odd"}} for c in ("yellow", "blue", "red")),
                {"total": {"zones": ["z"], "value": 17}},
            ],
        }
    )
    assert grade(eggs, {"zones": {"z": {"egg-yellow": 5, "egg-blue": 5, "egg-red": 7}}}).verdict.correct
    assert not grade(eggs, {"zones": {"z": {"egg-yellow": 4, "egg-blue": 4, "egg-red": 9}}}).verdict.correct
    over = grade(eggs, {"zones": {"z": {"egg-yellow": 7, "egg-blue": 7, "egg-red": 7}}}).verdict
    assert over.reason == "over_capacity"

    columns = spec_of(
        zones=[{"id": "a"}, {"id": "b"}, {"id": "c"}],
        rules=[
            {"relation": {"a": "b", "op": "=", "b": "a", "offset": 2}},
            {"total": {"zones": ["a", "b", "c"], "value": 16}},
        ],
    )
    for j in range(8):
        assert grade(columns, zones(a=j, b=j + 2, c=14 - 2 * j)).verdict.correct


def test_locked_zones_and_supply() -> None:
    spec = spec_of(
        items=[{"kind": "counter", "supply": 3}],
        zones=[{"id": "a", "preset": {"counter": 1}, "locked": True}, {"id": "b"}],
    )
    assert grade(spec, zones(a=1, b=3)).verdict.correct  # no rules: physical checks only
    assert grade(spec, zones(a=2)).verdict.reason == "preset_removed"
    assert grade(spec, zones(a=1, b=4)).verdict.reason == "over_supply"


HOSTILE: list[dict[str, Any]] = [
    {"zones": "x"},
    {"zones": []},
    {"zones": {"a": 3}},
    {"zones": {"q": {}}},
    {"zones": {"a": {"other": 1}}},
    {"zones": {"a": {"counter": True}}},
    {"zones": {"a": {"counter": float("nan")}}},
    {"zones": {"a": {"counter": -1}}},
    {"zones": {"a": {"counter": 10**30}}},
    {"zones": {str(i): {} for i in range(100)}},
    {"sticks": "s1"},
    {"sticks": ["nope"]},
    {"sticks": list(range(1000))},
    {"inputs": {"ghost": 1}},
    {"inputs": [1]},
]


@pytest.mark.parametrize("response", HOSTILE)
def test_hostile_responses_never_raise(response: dict[str, Any]) -> None:
    verdict = grade(spec_of(rules=[{"count": {"zone": "a", "eq": 1}}]), response).verdict
    assert not verdict.correct
    assert verdict.reason in ("invalid_value", "unknown_zone", "count")


BAD_SPECS: list[dict[str, Any]] = [
    {"zones": [{"id": "a", "preset": {"nope": 1}}]},
    {"zones": [{"id": "a"}, {"id": "a"}]},
    {"zones": []},
    {"rules": [{"count": {"zone": "zz", "eq": 1}}]},
    {"rules": [{"count": {"zone": "a"}}]},
    {"rules": [{"frobnicate": {}}]},
    {"rules": [{"moves": {"eq": 1}}]},
    {"rules": [{"relation": {"a": "a", "op": "!=", "b": 1}}]},
    {"rules": [{"equals_input": {"zone": "a", "input": "n"}}]},
    {"rules": [{"any_of": []}]},
    {"items": [{"kind": "counter", "supply": 31}]},
]


@pytest.mark.parametrize("bad", BAD_SPECS)
def test_authoring_errors_are_rejected(bad: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match=r"\w"):
        spec_of(**bad)


@pytest.mark.parametrize(
    ("statement", "truth"),
    [
        ("X+I=XI", True),
        ("V-II=III", True),
        ("IV+I=V", True),
        ("7+7=14", True),
        ("14=7+7", True),
        ("II+I=II", False),
        ("7=7=7", True),
        ("X+=I", None),
        ("III", None),
        ("07=7", None),
        ("", None),
    ],
)
def test_statements(statement: str, truth: bool | None) -> None:
    assert evaluate_statement(statement) is truth


@pytest.mark.parametrize(("shown", "solved"), PUZZLES)
def test_authored_puzzles_are_false_and_one_move_from_true(shown: str, solved: str) -> None:
    board, answer = matchstick_board(shown).sticks, matchstick_board(solved).sticks
    assert board
    assert answer
    assert evaluate_statement(shown.replace(".", "")) is False
    assert evaluate_statement(solved.replace(".", "")) is True
    assert len(set(board.preset) - set(answer.preset)) == 1
    assert len(set(answer.preset) - set(board.preset)) == 1
    assert parse_sticks(board, board.preset) == shown.replace(".", "")


def test_stick_grading() -> None:
    shown, solved = PUZZLES[0]
    spec = matchstick_board(shown)
    answer = matchstick_board(solved).sticks
    assert spec.sticks
    assert answer
    good = grade(spec, {"sticks": list(answer.preset)})
    assert good.verdict.correct
    assert good.statement == "V+I=VI"
    assert grade(spec, {"sticks": list(spec.sticks.preset)}).verdict.reason == "moves"
    # one stick moved to a place that spells nothing
    moved = [s for s in spec.sticks.preset if s != spec.sticks.preset[0]]
    spare = next(s.id for s in spec.sticks.slots if s.id not in spec.sticks.preset and s.id.startswith("p6-"))
    assert grade(spec, {"sticks": [*moved, spare]}).verdict.reason in ("unparsable", "false_statement")
    # a stick taken away entirely is not a move
    assert grade(spec, {"sticks": moved}).verdict.reason == "moves"


def test_presets_cannot_leave_without_a_moves_rule() -> None:
    board = matchstick_board("I=I").sticks
    assert board
    spec = ManipulativesSpec.model_validate({"sticks": board.model_dump(), "rules": []})
    assert grade(spec, {"sticks": []}).verdict.reason == "preset_removed"


def test_stimulus_hides_rules() -> None:
    out = stimulus(matchstick_board(PUZZLES[0][0]))
    assert set(out) == {"kind", "items", "zones", "inputs", "sticks"}
    assert set(out["sticks"]) == {"slots", "preset"}


# A log in the shape strata-react's ManipulativesBoard emits (action, item, from, target).
EVENTS: list[dict[str, Any]] = [
    {
        "seq": 1,
        "t_ms": 10,
        "pointer": "mouse",
        "action": "drop",
        "item": "counter-1",
        "from": "tray",
        "target": {"zone": "a"},
    },
    {
        "seq": 2,
        "t_ms": 20,
        "pointer": "mouse",
        "action": "drop",
        "item": "counter-2",
        "from": "tray",
        "target": {"zone": "a"},
    },
    {
        "seq": 3,
        "t_ms": 30,
        "pointer": "touch",
        "action": "drop",
        "item": "counter",
        "from": "a",
        "target": {"zone": "b"},
    },
    {"seq": 4, "t_ms": 40, "pointer": "key", "action": "remove", "item": "counter", "target": {"zone": "a"}},
    {"seq": 5, "t_ms": 50, "pointer": "mouse", "action": "undo"},
]


def test_replay_equals_response() -> None:
    spec = spec_of()
    state = replay(spec, EVENTS)
    assert state.zones == {"a": {"counter": 1}, "b": {"counter": 1}}
    assert replay(spec, [*EVENTS, {"action": "reset"}]).zones == {"a": {}, "b": {}}
    assert replay(spec, [*EVENTS, {"action": "reset"}, {"action": "undo"}]).zones == state.zones


def test_replay_ignores_noise_and_caps() -> None:
    spec = spec_of(inputs=["n"])
    noise: list[dict[str, Any]] = [
        {"action": "pick"},
        {"action": "undo"},
        {"action": "drop", "item": "counter", "from": "tray", "target": "x"},
        {"action": "input", "target": {"input": "n"}, "value": 4},
    ]
    assert replay(spec, noise).inputs == {"n": 4}
    add = {"action": "drop", "item": "counter-1", "from": "tray", "target": {"zone": "a"}}
    assert replay(spec, [add] * (MAX_EVENTS + 5)).zones["a"]["counter"] == MAX_EVENTS


def test_replay_sticks_and_colour() -> None:
    spec = matchstick_board("I=I")
    assert spec.sticks
    first = spec.sticks.preset[0]
    spare = next(s.id for s in spec.sticks.slots if s.id not in spec.sticks.preset)
    moved = replay(spec, [{"action": "drop", "item": "stick", "from": first, "target": {"stick": spare}}])
    assert first not in moved.sticks
    assert spare in moved.sticks
    eggs = spec_of(items=[{"kind": "egg-red"}, {"kind": "egg-blue"}])
    state = replay(
        eggs,
        [
            {"action": "colour", "item": "egg-red", "target": {"zone": "a"}},
            {"action": "colour", "item": "egg-blue", "replaces": "egg-red", "target": {"zone": "a"}},
        ],
    )
    assert state.zones["a"] == {"egg-blue": 1}


def test_solve() -> None:
    spec = spec_of(rules=[{"total": {"zones": ["a", "b"], "value": 4}}, {"strict_max": {"zone": "b"}}])
    found = solve(spec)
    assert found
    assert sum(found.zones["b"].values()) > sum(found.zones["a"].values())
    assert solve(spec_of(rules=[{"count": {"zone": "a", "eq": 2}}, {"count": {"zone": "a", "eq": 3}}])) is None
    assert solve(spec, budget=1) is None


def test_authored_params() -> None:
    board = {"items": [{"kind": "counter"}], "zones": [{"id": "a"}], "rules": [{"count": {"zone": "a", "eq": 2}}]}
    ManipulativesParams(variant="authored", spec=board)
    ManipulativesParams(variant="authored", spec=board, witness=zones(a=2))
    with pytest.raises(ValueError, match=r"\w"):
        ManipulativesParams(variant="authored", spec=board, witness=zones(a=1))
    with pytest.raises(ValueError, match=r"\w"):
        ManipulativesParams(variant="authored")
    with pytest.raises(ValueError, match=r"\w"):
        ManipulativesParams(variant="top_up", spec=board)


def _build(params: ManipulativesParams, seed: int) -> Any:
    return ManipulativesGenerator().generate(
        VerificationContext(),
        params,
        EmptyModel(),
        Wording(),
        Step(label="s", scaffolding="independent"),
        random.Random(seed),  # noqa: S311
    )


@pytest.mark.parametrize("variant", ["top_up", "open", "share", "sticks"])
def test_generator_sweep(variant: str) -> None:
    gen = ManipulativesGenerator()
    params = ManipulativesParams.model_validate({"variant": variant})
    seen: set[str] = set()
    for seed in range(150):
        built = _build(params, seed)
        assert gen.verify_round(built, built.key) == []
        samples = gen.sample_responses(built, built.key)
        assert all(gen.check(built.key, r).correct for r in samples.valid)
        assert not any(gen.check(built.key, r).correct for r in samples.invalid)
        for trap in samples.traps:
            assert gen.check(built.key, trap.response).reason == trap.misconception
        again = _build(params, seed)
        assert (again.stimulus, again.key, again.prompt) == (built.stimulus, built.key, built.prompt)
        assert "rules" not in built.stimulus
        assert "witness" not in built.stimulus
        seen.add(str(built.stimulus))
    assert len(seen) > 4


def test_authored_generation() -> None:
    board = {"items": [{"kind": "counter"}], "zones": [{"id": "a"}], "rules": [{"count": {"zone": "a", "eq": 2}}]}
    built = _build(ManipulativesParams(variant="authored", spec=board), 1)
    assert ManipulativesGenerator().verify_round(built, built.key) == []
    assert built.stimulus["kind"] == "manipulatives"


@pytest.mark.parametrize(
    "rule",
    [
        {"count": {"zone": "a", "min": "2"}},
        {"count": {"zone": "a", "max": 2.0}},
        {"count": {"zone": "a", "eq": True}},
        {"relation": {"a": "a", "op": "=", "b": 1, "offset": "1"}},
    ],
)
def test_rule_numbers_must_be_whole(rule: dict[str, object]) -> None:
    with pytest.raises(ValueError, match="whole numbers"):
        ManipulativesSpec.model_validate({"items": [{"kind": "cube"}], "zones": [{"id": "a"}], "rules": [rule]})


def test_replay_keeps_an_authored_kind_that_looks_like_an_instance() -> None:
    spec = ManipulativesSpec.model_validate({"items": [{"kind": "egg-1"}, {"kind": "cube"}], "zones": [{"id": "a"}]})
    events = [
        {"action": "drop", "item": "egg-1", "from": "tray", "target": {"zone": "a"}},
        {"action": "drop", "item": "cube-3", "from": "tray", "target": {"zone": "a"}},
    ]
    assert replay(spec, events).zones["a"] == {"egg-1": 1, "cube": 1}
