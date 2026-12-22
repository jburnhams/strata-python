"""`strata.maths.coin_model@1`: the spec's examples and acceptance checks."""

# ruff: noqa: PT018
# Compact compound asserts are the point here.

# ruff: noqa: S311
from __future__ import annotations

import random
from typing import Any

import pytest
from pydantic import ValidationError

from strata_python.maths.coin_model import (
    CoinModelGenerator,
    CoinModelGeneratorParams,
    CoinModelParams,
    accepts,
    build_stimulus,
    check_coin_model,
    example,
    feedback,
    find_subset,
)
from strata_python.templates.model import EmptyModel, Step, VerificationContext, Wording

GEN = CoinModelGenerator()
TASKS = ("group", "pair", "match", "add", "move", "split", "share", "left")


STEP = Step(label="s", scaffolding="independent")


def P(**kw: Any) -> CoinModelParams:
    return CoinModelParams.model_validate(kw)


def coins(*values: int, prefix: str = "c") -> list[dict[str, Any]]:
    return [{"id": f"{prefix}{i + 1}", "p": v} for i, v in enumerate(values)]


def test_worked_move() -> None:
    p = P(
        task="move",
        paid=13,
        coins=[{"id": "a", "p": 10}, {"id": "b", "p": 2}, {"id": "c", "p": 2}, {"id": "d", "p": 1}],
    )
    assert accepts(p, {"after": ["b"]}) and accepts(p, {"after": ["c"]})
    assert check_coin_model(p, {"after": ["a", "b", "d"]}).reason == "paid_amount"
    for bad in ({"after": ["b", "b"]}, {"after": ["zz"]}, {"after": "b"}, {}):
        assert not accepts(p, bad)


def test_worked_group() -> None:
    p = P(task="group", target=5, min_groups=2, coins=coins(2, 2, 1, 5, 2))
    assert accepts(p, {"groups": [["c1", "c2", "c3"], ["c4"]]})
    assert accepts(p, {"groups": [["c4"], ["c3", "c2", "c1"]]})
    assert accepts(p, {"groups": [[], ["c4"], ["c3", "c2", "c1"], []]})  # unused boxes are not groups
    assert check_coin_model(p, {"groups": [["c1", "c2", "c3"], ["c3", "c5"]]}).reason == "coin_used_twice"
    short = check_coin_model(p, {"groups": [["c4"]]})
    assert short.reason == "too_few_groups" and short.score == 0.5
    assert check_coin_model(p, {"groups": [["c1"], ["c4"]]}).reason == "wrong_total"


def test_group_excludes_the_worked_group() -> None:
    p = P(task="group", target=5, min_groups=1, coins=coins(5, 5), worked=["c1"])
    assert check_coin_model(p, {"groups": [["c1"]]}).reason == "used_example_coin"
    assert accepts(p, {"groups": [["c2"]]})


def test_pair() -> None:
    p = P(
        task="pair",
        target=10,
        holders=[
            {"id": "h1", "coins": ["c1"]},
            {"id": "h2", "coins": ["c2"]},
            {"id": "h3", "coins": ["c3"]},
            {"id": "h4", "coins": ["c4"]},
        ],
        coins=coins(5, 5, 5, 2),
    )
    totals = {"h1": 5, "h2": 5, "h3": 5, "h4": 2}
    assert accepts(p, {"totals": totals, "pairs": [["h1", "h2"]]})
    assert accepts(p, {"totals": totals, "pairs": [["h3", "h2"]]})
    assert check_coin_model(p, {"totals": totals, "pairs": []}).reason == "missed_pair"
    assert check_coin_model(p, {"totals": totals, "pairs": [["h1", "h4"]]}).reason == "wrong_pair"
    assert check_coin_model(p, {"totals": {**totals, "h4": 3}, "pairs": [["h1", "h2"]]}).reason == "wrong_total"
    bad = check_coin_model(p, {"totals": totals, "pairs": [["h1", "h2"], ["h2", "h3"]]})
    assert bad.reason == "not_disjoint_pairs"
    assert not accepts(p, {"totals": {"h9": 1}, "pairs": []})
    assert not accepts(p, {"totals": {**totals, "h4": True}, "pairs": [["h1", "h2"]]})


def test_match() -> None:
    p = P(
        task="match",
        coins=coins(5, 2, 2, 1),
        holders=[
            {"id": "coins5", "coins": ["c1"]},
            {"id": "coins4", "coins": ["c2", "c3"]},
            {"id": "bar", "value": 5, "label": "a bar"},
            {"id": "sum", "value": 1, "label": "a sum"},
        ],
    )
    assert accepts(p, {"groups": [["coins5", "bar"]]})
    assert accepts(p, {"groups": [["coins4"], ["bar", "coins5"], ["sum"]]})
    assert check_coin_model(p, {"groups": [["coins5", "coins4"]]}).reason == "unequal_match"
    assert check_coin_model(p, {"groups": []}).reason == "incomplete_match"


def test_add() -> None:
    p = P(task="add", coins=coins(2, 1), rows=[{"id": "r1", "coins": ["c1", "c2"], "target": 5}])
    assert accepts(p, {"added": {"r1": [1, 1]}})
    assert check_coin_model(p, {"added": {"r1": [2]}}).reason == "coin_not_allowed"
    assert check_coin_model(p, {"added": {"r1": [1]}}).reason == "too_little"
    assert check_coin_model(p, {"added": {"r1": [1, 1, 1]}}).reason == "too_much"
    bads: tuple[dict[str, Any], ...] = (
        {"added": {"zz": []}},
        {"added": {"r1": [True]}},
        {"added": {"r1": [3]}},
        {"added": []},
    )
    for bad in bads:
        assert not accepts(p, bad)


def test_split() -> None:
    p = P(task="split", coins=coins(10, 2, 2))
    assert accepts(p, {"piles": [["c1"], ["c2", "c3"]], "entered": [10, 4]})
    assert accepts(p, {"piles": [["c1", "c2", "c3"], []], "entered": [14, 0]})
    assert check_coin_model(p, {"piles": [["c1"], ["c2"]], "entered": [10, 2]}).reason == "coins_left_over"
    assert check_coin_model(p, {"piles": [["c1"], ["c2", "c3"]], "entered": [10, 2]}).reason == "wrong_total"
    fixed = P(task="split", coins=coins(10, 2, 2), rows=[{"id": "r1", "target": 2}, {"id": "r2", "target": 12}])
    assert accepts(fixed, {"piles": [["c3"], ["c1", "c2"]], "entered": [2, 12]})
    assert check_coin_model(fixed, {"piles": [["c1"], ["c2", "c3"]], "entered": [10, 4]}).reason == "wrong_split"


def share(**kw: Any) -> CoinModelParams:
    return P(
        task="share",
        target=6,
        people=["person-1", "person-2"],
        items=[{"id": f"s{n}", "p": n, "unlimited": True} for n in (1, 2, 3)],
        **kw,
    )


def test_share() -> None:
    p = share(fewest="person-1", most="person-2")
    assert accepts(p, {"shares": {"person-1": ["s3", "s3"], "person-2": ["s1"] * 6}})
    assert (
        check_coin_model(p, {"shares": {"person-1": ["s3", "s3"], "person-2": ["s3", "s3"]}}).reason
        == "same_combination"
    )
    assert check_coin_model(p, {"shares": {"person-1": ["s1"] * 6, "person-2": ["s3", "s3"]}}).reason == "not_fewest"
    assert check_coin_model(p, {"shares": {"person-1": ["s3"], "person-2": ["s2"] * 3}}).reason == "wrong_total"
    limited = P(
        task="share",
        target=3,
        people=["person-1", "person-2"],
        items=[{"id": "a", "p": 3}, {"id": "b", "p": 2}, {"id": "c", "p": 1}],
    )
    assert check_coin_model(limited, {"shares": {"person-1": ["a"], "person-2": ["a"]}}).reason == "item_used_twice"
    assert accepts(limited, {"shares": {"person-1": ["a"], "person-2": ["b", "c"]}})
    assert not accepts(p, {"shares": {"person-3": []}})


def test_left_zero_and_empty_tray() -> None:
    p = P(task="left", paid=12, coins=coins(10, 2))
    assert accepts(p, {"amount": 0}) and accepts(p, {"after": []})
    assert check_coin_model(p, {"amount": 12}).reason == "paid_amount"
    assert not accepts(p, {"amount": True})
    assert not accepts(p, {"amount": 10**30})


@pytest.mark.parametrize(
    "bad",
    [
        {"task": "group", "coins": []},
        {"task": "move", "paid": 2, "coins": [{"id": "a", "p": 2}]},
        {"task": "move", "paid": 1, "coins": [{"id": "a", "p": 5}]},
        {"task": "left", "coins": []},
        {"task": "add"},
        {"task": "add", "addable": [5], "rows": [{"id": "r", "target": 3}]},
        {"task": "pair", "target": 10, "holders": [{"id": "h"}]},
        {"task": "share", "target": 7, "people": ["a", "b"], "items": [{"id": "x", "p": 5}]},
        {"task": "share", "target": 100, "people": ["a", "b"], "items": [{"id": "x", "p": 5, "unlimited": True}]},
        {"task": "split", "coins": [{"id": "a", "p": 3}]},
        {"task": "group", "target": 5, "coins": [{"id": "a", "p": 1}, {"id": "a", "p": 1}]},
        {"task": "group", "target": 5, "holders": [{"id": "h", "coins": ["nope"]}]},
    ],
)
def test_invalid_params(bad: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        P(**bad)


@pytest.mark.parametrize("response", [None, 1, [], {}, {"groups": [[1]]}, {"groups": [["c1"]] * 1000}])
def test_hostile(response: object) -> None:
    for task in ("group", "split"):
        p = P(task=task, target=5, coins=coins(5))
        assert accepts(p, response) is False


def test_find_subset() -> None:
    assert find_subset([5, 2, 2], 4) == [1, 2]
    assert find_subset([5], 3) is None
    assert find_subset([], 0) == []
    assert find_subset([1], -1) is None


@pytest.mark.parametrize("task", TASKS)
def test_seed_sweep(task: str) -> None:
    params = CoinModelGeneratorParams.model_validate({"task": task})
    step = Step(label="s", scaffolding="independent")
    for seed in range(1000):
        built = GEN.generate(VerificationContext(), params, EmptyModel(), Wording(), step, random.Random(seed))
        item = CoinModelParams.model_validate(built.key["item"])
        assert accepts(item, example(item)), seed
        if seed < 100:
            assert GEN.verify_round(built, built.key) == []
            samples = GEN.sample_responses(built, built.key)
            assert all(GEN.check(built.key, v).correct for v in samples.valid)
            assert not any(GEN.check(built.key, v).correct for v in samples.invalid)
            for trap in samples.traps:
                assert GEN.check(built.key, trap.response).reason == trap.misconception
            again = GEN.generate(VerificationContext(), params, EmptyModel(), Wording(), step, random.Random(seed))
            assert again.stimulus == built.stimulus
            assert "total" not in built.prompt.lower() or task == "pair"


def test_feedback_shows_the_running_total_and_the_broken_rule() -> None:
    p = P(task="group", target=5, min_groups=2, coins=coins(2, 2, 1, 5, 2))
    assert feedback(p, {"groups": [["c4"], [], ["c5", "c1"]]}) == [
        ("correct", ""),
        (None, ""),
        ("wrong", "This group makes 4p, we need 5p"),
    ]
    shared = share()
    assert feedback(shared, {"shares": {"person-1": ["s3", "s3"], "person-2": ["s3", "s3"]}}) == [
        ("wrong", "Give each person different things")
    ]
    assert feedback(p, None) == []


def test_dead_end_share_search_is_quick() -> None:
    from strata_python.maths.coin_model import _combinations  # pyright: ignore[reportPrivateUsage]

    p = P(task="group", target=49, coins=coins(5), items=[{"id": f"s{i}", "p": 2} for i in range(30)])
    assert list(_combinations(p.model_copy(update={"target": 49}))) == []


def test_split_targets_and_value_only_holders_are_drawn() -> None:
    split = P(task="split", coins=coins(10, 2, 2), rows=[{"id": "x", "target": 2}, {"id": "y", "target": 12}])
    stimulus = build_stimulus(split)
    assert [r["target"] for r in stimulus["rows"]] == [2, 12]
    assert "2p and the second 12p" in stimulus["instruction"]
    match = P(task="match", coins=coins(5), holders=[{"id": "a", "coins": ["c1"]}, {"id": "bar", "value": 5}])
    assert build_stimulus(match)["holders"][1]["value"] == 5
    with pytest.raises(ValidationError):
        P(task="match", coins=coins(5), holders=[{"id": "a", "coins": ["c1"], "value": 2}, {"id": "b", "value": 1}])


@pytest.mark.parametrize(
    "item",
    [
        {"task": "match", "holders": [{"id": "a", "value": 1}, {"id": "b", "value": 2}]},
        {"task": "add", "coins": coins(5), "rows": [{"id": "r", "coins": ["c1"], "target": 5}]},
        {"task": "split"},
    ],
)
def test_no_trap_that_is_right(item: dict[str, Any]) -> None:
    key = {"item": P(**item).model_dump(mode="json")}
    for trap in GEN.sample_responses(None, key).traps:  # type: ignore[arg-type]
        assert not GEN.check(key, trap.response).correct


def test_braces_in_an_authored_instruction() -> None:
    p = CoinModelGeneratorParams(item=P(task="left", coins=coins(5, 5), paid=5, instruction="Count {coin} coins"))
    built = GEN.generate(VerificationContext(), p, EmptyModel(), Wording(), STEP, random.Random(1))
    assert built.prompt == built.say == "Count {coin} coins"
