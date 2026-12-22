"""`strata.maths.position_ordinal@1`: worked examples, every op's ends and empty answers, mirroring, event replay and a
seed sweep."""

# ruff: noqa: S311
from __future__ import annotations

import json
import math
import random
from typing import Any

import pytest
from pydantic import ValidationError

from strata_python.maths.position_ordinal import (
    OPS,
    Op,
    PositionOrdinalGenerator,
    PositionOrdinalGeneratorParams,
    PositionOrdinalParams,
    check_position_ordinal,
    example_position_ordinal,
    generate_position_ordinal,
    mirrored,
    replay_order,
)
from strata_python.templates.model import EmptyModel, Step, VerificationContext, Wording

GEN = PositionOrdinalGenerator()
QUEUE = [{"id": n, "name": n, "col": i} for i, n in enumerate(("ann", "ben", "mum", "dad"))]


def P(items: list[dict[str, Any]] | None = None, /, *, layout: str = "line", **kw: Any) -> PositionOrdinalParams:
    ask = {k: kw.pop(k) for k in list(kw) if k not in ("frame", "front", "also_accept")}
    front = kw.pop("front", "left")
    return PositionOrdinalParams.model_validate(
        {"layout": layout, "items": items or QUEUE, "front": front, "ask": ask, **kw}
    )


def answer(q: PositionOrdinalParams) -> Any:
    return example_position_ordinal(q)["answer"]


def ok(q: PositionOrdinalParams, value: dict[str, Any]) -> bool:
    return check_position_ordinal(q, {"answer": value, "events": []}).correct


def reason(q: PositionOrdinalParams, value: dict[str, Any]) -> str | None:
    return check_position_ordinal(q, {"answer": value}).reason


def build(seed: int, **params: Any) -> Any:
    return GEN.generate(
        VerificationContext(),
        PositionOrdinalGeneratorParams.model_validate(params),
        EmptyModel(),
        Wording(),
        Step(label="s", scaffolding="independent"),
        random.Random(seed),
    )


def test_worked_example_nth_from_the_back() -> None:
    q = P(op="nth", **{"from": "back"}, n=2, answer="one")
    assert ok(q, {"ids": ["mum"]})
    assert reason(q, {"ids": ["ben"]}) == "counted_from_wrong_end"


def test_worked_example_between_excludes_the_ends() -> None:
    q = P(op="between", ref=["ann", "mum"])
    assert ok(q, {"ids": ["ben"]})
    assert reason(q, {"ids": ["ann", "ben", "mum"]}) == "included_ends"
    assert answer(P(op="between", ref=["ann", "ben"])) == {"ids": []}
    assert answer(P(op="between", ref=["dad", "ann"], answer="count")) == {"n": 2}


def test_line_ends_and_empty_answers() -> None:
    assert answer(P(op="beside", ref="ann")) == {"ids": ["ben"]}
    assert answer(P(op="beside", ref="mum")) == {"ids": ["ben", "dad"]}
    assert answer(P(op="ahead", ref="ann")) == {"ids": []}
    assert answer(P(op="behind", ref="ann")) == {"ids": ["ben", "mum", "dad"]}
    assert answer(P(op="behind", ref="dad", answer="count")) == {"n": 0}
    assert answer(P(op="ahead", ref="ann", front="right")) == {"ids": ["dad", "mum", "ben"]}
    assert answer(P(op="ordinal_of", ref="ann", **{"from": "right"})) == {"n": 4}
    assert answer(P(op="nth", n=4, **{"from": "left"})) == {"ids": ["dad"]}
    assert answer(P(op="relative", ref="ann", direction="left")) == {"ids": []}
    assert answer(P(op="relative", ref="ann", direction="above")) == {"ids": []}
    assert answer(P(op="relative", ref="ann", direction="right")) == {"ids": ["ben"]}
    assert answer(P(op="relative", ref="ann", direction="right", all=True)) == {"ids": ["ben", "mum", "dad"]}


def test_filter_counts_only_tagged_items() -> None:
    items = [{**p, "tags": ["animal"] if p["id"] in ("ben", "dad") else []} for p in QUEUE]
    assert answer(P(items, op="nth", n=2, filter="animal", **{"from": "left"})) == {"ids": ["dad"]}
    assert answer(P(items, op="behind", ref="ann", filter="animal", answer="count")) == {"n": 2}
    with pytest.raises(ValidationError):
        P(items, op="nth", n=3, filter="animal", **{"from": "left"})


def test_subject_frame_mirrors_a_figure_facing_the_learner() -> None:
    items = [{**p, "facing": "front"} for p in QUEUE]
    viewer = P(items, op="relative", ref="mum", direction="left")
    own = P(items, op="relative", ref="mum", direction="left", frame="subject")
    assert answer(viewer) == {"ids": ["ben"]}
    assert answer(own) == {"ids": ["dad"]}
    assert reason(own, {"ids": ["ben"]}) == "mirrored"
    side = P(items, op="relative", ref=["ann", "mum"], answer="side", frame="subject")
    assert answer(side) == {"side": "right"}
    assert reason(side, {"side": "left"}) == "mirrored"


def test_seats_use_each_sitters_own_left() -> None:
    # Listed clockwise from the top: top, right, bottom, left.
    seats = [{"id": n, "name": n, "col": i} for i, n in enumerate(("north", "east", "south", "west"))]
    left = P(seats, layout="seats", op="relative", ref="south", direction="left")
    assert answer(left) == {"ids": ["west"]}
    assert answer(P(seats, layout="seats", op="relative", ref="south", direction="right")) == {"ids": ["east"]}
    assert answer(P(seats, layout="seats", op="beside", ref="north")) == {"ids": ["east", "west"]}


def test_region_and_facing() -> None:
    scene = [
        {"id": "car", "kind": "car", "col": 0, "region": "top-left"},
        {"id": "duck", "kind": "duck", "col": 1, "region": "bottom-right", "facing": "left"},
    ]
    assert answer(P(scene, layout="scene", op="region", ref="car")) == {"side": "top-left"}
    assert answer(P(scene, layout="scene", op="region", ref="middle-centre")) == {"ids": []}
    assert answer(P(scene, layout="scene", op="facing", direction="right", answer="count")) == {"n": 0}
    assert answer(P(scene, layout="scene", op="facing", direction="left")) == {"ids": ["duck"]}


def test_order_lets_equal_keys_swap_and_names_reversal() -> None:
    cards = [{"id": c, "col": i, "key": k} for i, (c, k) in enumerate((("b", 2), ("a", 1), ("c", 2), ("d", 3)))]
    q = P(cards, layout="cards", op="order")
    assert ok(q, {"order": ["a", "b", "c", "d"]})
    assert ok(q, {"order": ["a", "c", "b", "d"]})
    assert reason(q, {"order": ["d", "c", "b", "a"]}) == "reversed"
    assert reason(q, {"order": ["a", "b"]}) == "wrong_length"
    assert not ok(q, {"order": ["a", "a", "c", "d"]})


def test_p122_two_colours_do_not_clash() -> None:
    row = [{"id": f"b{i}", "kind": "ball", "col": i} for i in range(20)]
    picks = [{"colour": "red", "n": 10, "from": "left"}, {"colour": "blue", "every": 5, "from": "right"}]
    q = P(row, op="pick_by_position", picks=picks)
    want = answer(q)["colours"]
    assert want["red"] == ["b9"]
    assert want["blue"] == ["b15", "b10", "b5", "b0"]
    assert not set(want["red"]) & set(want["blue"])
    assert ok(q, {"colours": want})
    assert not ok(q, {"colours": {"red": want["red"], "blue": want["blue"][:-1]}})
    picks[0]["from"] = "right"
    with pytest.raises(ValidationError):
        P(row, op="pick_by_position", picks=picks)


def test_also_accept() -> None:
    q = P(op="beside", ref="mum", also_accept=[{"ids": ["ben"]}])
    assert ok(q, {"ids": ["ben"]})
    assert not ok(q, {"ids": ["dad"]})


@pytest.mark.parametrize("name", ["first", "3rd", "Last one", "2"])
def test_names_must_not_give_the_ordinal_away(name: str) -> None:
    with pytest.raises(ValidationError):
        P([{"id": "a", "name": name, "col": 0}, {"id": "b", "col": 1}], op="beside", ref="a")


@pytest.mark.parametrize(
    "bad",
    [
        {"op": "nth", "n": 1},
        {"op": "nth", "n": 9, "from": "left"},
        {"op": "between", "ref": ["ann"]},
        {"op": "beside"},
        {"op": "facing", "direction": "left"},
        {"op": "order"},
        {"op": "relative", "ref": "ann"},
        {"op": "pick_by_position", "from": "left"},
    ],
)
def test_bad_params(bad: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        P(**bad)


def test_front_is_needed_for_ahead() -> None:
    with pytest.raises(ValidationError):
        P(op="ahead", ref="ann", front=None)


@pytest.mark.parametrize("op", ["nth", "ordinal_of", "between", "beside", "ahead", "behind", "relative", "facing"])
def test_mirroring_the_scene_and_the_question_gives_the_mirrored_answer(op: Op) -> None:
    for seed in range(60):
        q = generate_position_ordinal(random.Random(seed), op)
        a, b = answer(q), answer(mirrored(q))
        if "ids" in a:
            assert set(a["ids"]) == set(b["ids"]), (seed, q)
        else:
            assert a == b, (seed, q)
        assert mirrored(mirrored(q)) == q


def test_replay_orders_from_events() -> None:
    log = [
        {"type": "place", "item": "a", "slot": 0},
        {"type": "place", "item": "b", "slot": 1},
        {"type": "place", "item": "c", "slot": 0},
        {"type": "place", "item": "b", "slot": 0},
        {"type": "undo"},
        {"type": "place", "item": "a", "slot": 2},
        {"type": "swap", "item": "a", "slot": 1},
    ]
    assert replay_order(log, 3) == ["c", "a", "b"]
    assert replay_order([*log, {"type": "deselect", "item": "c"}], 3) == [None, "a", "b"]
    assert replay_order("junk", 2) == [None, None]
    assert replay_order([{"type": "place", "item": 3, "slot": True}, 5, {"type": "undo"}], 2) == [None, None]


@pytest.mark.parametrize("junk", [True, "2", None, math.nan, 10**30, [True], {"a": True}, ["zz"]])
def test_hostile_values_never_raise(junk: object) -> None:
    for op in OPS:
        q = generate_position_ordinal(random.Random(1), op)
        inner = dict.fromkeys(("ids", "n", "side", "order", "colours"), junk)
        assert not check_position_ordinal(q, {"answer": inner}).correct
        assert not check_position_ordinal(q, {"answer": junk}).correct
        assert not check_position_ordinal(q, {}).correct


@pytest.mark.parametrize("op", OPS)
def test_seed_sweep(op: Op) -> None:
    for seed in range(120):
        built = build(seed, op=op)
        assert GEN.verify_round(built, built.key) == []
        assert build(seed, op=op) == built
        samples = GEN.sample_responses(built, built.key)
        assert GEN.check(built.key, samples.valid[0]).correct
        for trap in samples.traps:
            verdict = GEN.check(built.key, trap.response)
            assert (verdict.correct, verdict.reason) == (False, trap.misconception)
        text = json.dumps(built.stimulus)
        assert '"key"' not in text
        if op == "order":
            cards = built.stimulus["items"]
            assert [c["col"] for c in cards] == list(range(len(cards)))


def _queue(ask: dict[str, Any], **tags: list[str]) -> PositionOrdinalParams:
    items = [{"id": i, "col": c, "key": 1, "tags": tags.get(i, [])} for c, i in enumerate("abcd")]
    return PositionOrdinalParams.model_validate({"layout": "line", "items": items, "ask": ask})


def test_how_many_counts_every_match_not_only_the_nearest() -> None:
    q = _queue({"op": "relative", "ref": "a", "direction": "right", "answer": "count"})
    assert answer(q) == {"n": 3}
    assert answer(_queue({"op": "relative", "ref": "a", "direction": "right"})) == {"ids": ["b"]}


def test_order_needs_the_counted_items_and_states_its_rule_and_filter() -> None:
    q = _queue({"op": "order", "filter": "red", "criterion": "shortest to tallest"}, a=["red"])
    assert ok(q, {"order": ["a"]})
    assert not ok(q, {"order": ["b"]})
    stimulus = PositionOrdinalGenerator().stimulus(q, random.Random(1))
    assert stimulus["prompt"] == "Put the cards in order: shortest to tallest. Count only the red ones."
    assert {i["id"]: i["tags"] for i in stimulus["items"]}["a"] == ["red"]


def test_generated_order_says_what_to_order_by() -> None:
    for seed in range(12):
        built = build(seed, op="order")
        assert built.prompt.startswith("Put the cards in order: ")
