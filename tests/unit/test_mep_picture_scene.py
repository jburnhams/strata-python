"""picture-scene: the spec's acceptance checks and worked examples, and hostile input."""

from __future__ import annotations

import json
import math
from typing import Any

import pytest
from pydantic import ValidationError

from strata_python.scene import (
    Scene,
    answer_leaks,
    balance_pans,
    bbox,
    build,
    check_alt,
    from_groups,
    hit,
    hit_size,
    layout_problems,
    overlap_fraction,
    replay,
    scene_stimulus,
)

EVERY_TYPE: list[dict[str, Any]] = [
    {"id": "object", "type": "object", "props": {"kind": "apple", "state": "broken", "colour": "red"}},
    {"id": "shape", "type": "shape", "props": {"form": "polygon", "points": [[0, 0], [10, 0], [0, 6]]}},
    {"id": "coin", "type": "coin", "props": {"pence": 50}},
    {"id": "die", "type": "die", "props": {"value": 6}},
    {"id": "domino", "type": "domino", "props": {"left": 0, "right": 6}},
    {"id": "container", "type": "container", "props": {"shape": "jar", "label": "Jar"}},
    {"id": "label", "type": "label", "props": {"text": "Shelf"}},
    {"id": "line", "type": "line", "props": {"from": [10, 10], "to": [90, 90], "arrow": True, "dashed": True}},
    {"id": "point", "type": "point", "size": 12},
    {"id": "grid", "type": "grid", "props": {"cols": 3, "rows": 2, "cells": [["1", None, "#"], [None, "2", None]]}},
    {"id": "strip", "type": "strip", "props": {"cells": 5, "fills": ["red", None]}},
    {"id": "ruler", "type": "ruler", "props": {"length_cm": 10}},
    {"id": "bottle", "type": "bottle", "props": {"divisions": 10, "level": 3}},
    {"id": "balance", "type": "balance", "props": {"tilt": "level"}},
    {"id": "clock", "type": "clock", "props": {"hour": 3, "minute": 45}},
    {"id": "numberline", "type": "numberline", "props": {"min": 0, "max": 20, "step": 1, "labelled": [0, 10, 20]}},
    {"id": "calendar", "type": "calendar", "props": {"year": 2018}},
    {"id": "cubes", "type": "cubes", "props": {"heights": [[2, 1], [0, 3]]}},
]


def scene(*nodes: dict[str, Any], **extra: Any) -> Scene:
    return Scene.model_validate({"nodes": list(nodes), **extra})


def apple(node_id: str, at: tuple[float, float], **extra: Any) -> dict[str, Any]:
    return {"id": node_id, "type": "object", "at": at, "props": {"kind": "apple"}, **extra}


@pytest.mark.parametrize("node", EVERY_TYPE, ids=[n["type"] for n in EVERY_TYPE])
def test_every_node_type_is_placed_inside_the_view(node: dict[str, Any]) -> None:
    built = build({"unit_cm": 40, "nodes": [node]}, 1)
    assert layout_problems(built) == []
    assert hit(built, built.nodes[0].at) == node["id"]


def test_same_spec_and_seed_give_byte_identical_nodes() -> None:
    spec = {
        "layout": "scatter",
        "nodes": [{"id": f"o{i}", "type": "object", "props": {"kind": "any", "colour": "any"}} for i in range(12)],
    }
    assert json.dumps(build(spec, 5).to_dict()) == json.dumps(build(spec, 5).to_dict())
    assert build(spec, 5).to_dict() != build(spec, 6).to_dict()
    kinds = {n.props["kind"] for n in build(spec, 5).nodes}
    assert len(kinds) == 1
    assert "any" not in kinds


@pytest.mark.parametrize("layout", ["row", "grid", "scatter"])
def test_counted_items_never_overlap_over_ten_percent(layout: str) -> None:
    for seed in range(40):
        n = 1 + seed % 30
        built = build(
            {
                "layout": layout,
                "nodes": [{"id": f"o{i}", "type": "object", "props": {"kind": "ball"}} for i in range(n)],
            },
            seed,
        )
        assert layout_problems(built) == [], (layout, seed)


def test_scatter_keeps_a_gap_and_falls_back_to_a_grid_when_full() -> None:
    nodes = [{"id": f"o{i}", "type": "object", "size": 80, "props": {"kind": "ball"}} for i in range(6)]
    built = build({"layout": "scatter", "nodes": nodes}, 3)
    for i, a in enumerate(built.nodes):
        for b in built.nodes[i + 1 :]:
            assert max(abs(a.at[0] - b.at[0]), abs(a.at[1] - b.at[1])) >= 80 * 1.15 - 0.2
    crowded = build(
        {"viewBox": [300, 300], "layout": "scatter", "nodes": [dict(n, id=f"c{i}") for i, n in enumerate(nodes * 3)]}, 3
    )
    assert layout_problems(crowded) == []
    assert len({n.at[0] for n in crowded.nodes}) <= 6  # columns: the grid


def test_hit_at_every_centre_including_rotated_shapes() -> None:
    nodes: list[dict[str, Any]] = []
    forms = [
        {"form": "semicircle"},
        {"form": "ellipse"},
        {"form": "polygon", "points": [[0, 0], [1, 0], [1, 1], [0, 1]]},
        {"form": "circle"},
    ]
    for i, form in enumerate(forms * 2):
        nodes.append({"id": f"s{i}", "type": "shape", "rotate": 45 * i, "flip": i % 2 == 0, "size": 100, "props": form})
    built = build({"layout": "grid", "nodes": nodes}, 0)
    for node in built.nodes:
        assert hit(built, node.at) == node.id
    assert hit(built, (1, 1)) is None


def test_hit_prefers_top_art_then_nearest_centre_then_contents() -> None:
    s = scene(apple("under", (100, 100)), apple("over", (110, 100)))
    assert hit(s, (105, 100)) == "over"
    s = scene(apple("a", (100, 100), size=20), apple("b", (140, 100), size=20))
    assert hit(s, (118, 100)) == "a"  # both expanded areas, nearer centre
    assert hit(s, (122, 100)) == "b"
    box = {"id": "box", "type": "container", "at": (500, 300), "size": 400, "props": {"shape": "box"}}
    s = scene(apple("inside", (500, 300), size=20, **{"in": "box"}), box)
    assert hit(s, (525, 300)) == "inside"  # expanded area of the contents beats the container's art
    assert hit(s, (600, 300)) == "box"
    assert hit(s, (math.nan, 1)) is None


def test_tap_targets_are_at_least_44_px_at_768_wide() -> None:
    assert hit_size(1000) == pytest.approx(57.29, abs=0.01)
    s = scene({"id": "p", "type": "point", "at": (100, 100), "size": 10})
    assert hit(s, (128, 100)) == "p"
    assert hit(s, (130, 100)) is None


def test_bbox_follows_rotation_and_line_ends() -> None:
    s = scene(
        {"id": "d", "type": "domino", "at": (100, 100), "size": 80, "rotate": 90, "props": {"left": 1, "right": 2}},
        {"id": "l", "type": "line", "at": (0, 0), "props": {"from": "d", "to": [200, 40]}},
    )
    assert bbox(s, "d") == pytest.approx((80, 60, 120, 140))
    assert bbox(s, "l") == (100, 40, 200, 100)
    assert overlap_fraction((0, 0, 10, 10), (5, 0, 25, 10)) == 0.5
    with pytest.raises(KeyError):
        bbox(s, "zz")


def coins_spec() -> dict[str, Any]:
    """Worked example 1 (p097/q05): 14 pennies to share between two boxes."""
    boxes = [
        {
            "id": f"box-{side}",
            "type": "container",
            "at": [x, 500],
            "size": 420,
            "interactive": "drop",
            "props": {"shape": "box"},
        }
        for side, x in (("l", 250), ("r", 750))
    ]
    coins = [
        {
            "id": f"c{i}",
            "type": "coin",
            "at": [80 + 130 * (i % 7), 80 + 100 * (i // 7)],
            "size": 70,
            "interactive": "drag",
            "props": {"pence": 1},
        }
        for i in range(14)
    ]
    return {"nodes": boxes + coins}


def drag(node: str, to: list[float], drop: str | None = None) -> dict[str, Any]:
    return {"t": 1, "type": "drag", "node": node, "to": to, "drop": drop, "pointer": "touch"}


def test_split_coins_worked_example() -> None:
    s = build(coins_spec(), 0)
    events = [drag(f"c{i}", [100 + 50 * (i % 7), 450] if i < 7 else [600 + 50 * (i % 7), 450]) for i in range(14)]
    state = replay(s, events)
    assert [v["in"] for v in state.values()].count("box-l") == 7
    assert [v["in"] for v in state.values()].count("box-r") == 7
    # Wrong use: released between the boxes. It belongs to neither pile, whatever the event claims.
    state = replay(s, [*events, drag("c0", [500, 500], "box-l")])
    assert state["c0"] == {"at": [500, 500], "in": None}
    assert [v["in"] for v in state.values()].count("box-l") == 6


def test_replay_is_repeatable_clamps_and_ignores_rubbish() -> None:
    s = build(coins_spec(), 0)
    events: list[object] = [
        {"type": "tap", "node": "c1"},
        drag("c1", [-50, 9000]),
        drag("box-l", [10, 10]),  # not draggable
        drag("nope", [10, 10]),
        drag("c2", [float("nan"), 1]),
        drag("c2", [True, 1]),
        drag("c2", [1e99, 1]),
        {"type": "drag", "node": 4},
        "drag",
        None,
    ]
    state = replay(s, events)
    assert state == {"c1": {"at": [35, 665], "in": None}}
    assert replay(s, json.loads(json.dumps(list(events[:2])))) == state
    assert replay(s, {"events": 1}) == {}
    assert replay(s, [drag("c1", [1, 1])] * 20_000)["c1"]["at"] == [35, 35]


def test_replay_turns_a_ruler() -> None:
    s = scene(
        {"id": "r", "type": "ruler", "at": (300, 300), "interactive": "drag", "props": {"length_cm": 10}}, unit_cm=40
    )
    assert bbox(s, "r") == pytest.approx((100, 276, 500, 324))
    state = replay(s, [{"type": "rotate", "node": "r", "rotate": 450}])
    assert state["r"] == {"at": [300, 300], "in": None, "rotate": 90}


def balance_scene(tilt: str = "left") -> Scene:
    """Worked example 2 (p032/q03): four apples in the left pan, a covered box in the right."""
    nodes: list[dict[str, Any]] = [
        {"id": "scales", "type": "balance", "at": [500, 350], "size": 700, "props": {"tilt": tilt}},
        {"id": "pan-l", "type": "container", "in": "scales", "props": {"shape": "tray"}},
        {"id": "pan-r", "type": "container", "in": "scales", "props": {"shape": "tray"}},
        *({"id": f"a{i}", "type": "object", "in": "pan-l", "size": 50, "props": {"kind": "apple"}} for i in range(4)),
        {"id": "covered", "type": "object", "in": "pan-r", "size": 60, "props": {"kind": "box"}},
    ]
    return build({"nodes": nodes}, 2)


def test_balance_worked_example() -> None:
    s = balance_scene()
    left, right = balance_pans(s.node("scales"))
    assert left[1] > right[1]  # the heavier pan is lower
    assert s.node("pan-l").at[1] > s.node("pan-r").at[1]
    assert [n.id for n in s.nodes if n.in_ == "pan-r"] == ["covered"]  # no hidden apples drawn
    assert layout_problems(s) == []
    other_left, other_right = balance_pans(balance_scene("right").node("scales"))
    assert other_left[1] < other_right[1]
    assert check_alt(s, "A balance with apples in one pan and a box in the other", [4]) == []
    assert check_alt(s, "A balance weighing a box against four apples", [4])
    with pytest.raises(ValueError, match="pans"):
        balance_pans(s.node("covered"))


def test_no_text_holds_the_answer() -> None:
    assert answer_leaks(["There are 7 coins"], [7]) == ["7"]
    assert answer_leaks(["Seven coins"], [7]) == ["7"]
    assert answer_leaks(["17 coins at 7.5 each, twenty-seven"], [7]) == []
    assert answer_leaks(["twenty seven ducks"], [27]) == ["27"]
    assert answer_leaks(["a red box"], ["Red", None, True]) == ["Red"]
    s = scene({"id": "l", "type": "label", "at": (100, 100), "props": {"text": "12"}})
    assert check_alt(s, "A sign", [12]) == ["the answer 12 is written in the scene's words"]
    assert check_alt(s, "  ", []) == ["alt text is empty"]
    with pytest.raises(ValueError, match="answer"):
        scene_stimulus(s, "Count", "A sign", answers=[12])
    assert scene_stimulus(s, "Count", "A sign", answers=[3])["scene"]["nodes"][0]["id"] == "l"
    bad = scene(apple("a", (10, 10)), apple("b", (10, 10)))
    with pytest.raises(ValueError, match="overlap"):
        scene_stimulus(bad, "Count", "Fruit")


def test_scene_count_groups_render_with_exactly_their_counts() -> None:
    s = from_groups([{"kind": "Boat", "items": 12}, {"kind": "car", "items": 0}, {"kind": "Boat", "items": 20}])
    assert len(s.nodes) == 32
    assert sum(n.id.startswith("g1-boat-") for n in s.nodes) == 12
    assert layout_problems(s) == []
    assert s.nodes[0].at == (68, 68)
    assert s.nodes[10].at == (68, 164)
    assert from_groups([{"kind": "car", "items": 0}]).nodes == ()
    full = from_groups([{"kind": f"k{i}", "items": 20} for i in range(8)])
    assert len(full.nodes) == 160
    assert layout_problems(full) == []


@pytest.mark.parametrize(
    "groups",
    [[], [{"kind": "", "items": 1}], [{"kind": "a", "items": True}], [{"kind": "a", "items": 21}], [{"items": 1}]],
)
def test_bad_groups_are_refused(groups: list[dict[str, Any]]) -> None:
    with pytest.raises(ValueError, match="group"):
        from_groups(groups)


@pytest.mark.parametrize(
    "node",
    [
        {"type": "coin", "props": {"pence": 3}},
        {"type": "die", "props": {"value": 0}},
        {"type": "die", "props": {"value": True}},
        {"type": "domino", "props": {"left": 7, "right": 0}},
        {"type": "shape", "props": {"form": "polygon"}},
        {"type": "shape", "props": {"form": "circle", "points": [[0, 0], [1, 0], [1, 1]]}},
        {"type": "shape", "props": {"form": "polygon", "points": [[0, 0], [1, 0], [2, 0]]}},
        {"type": "label", "props": {"text": "x" * 41}},
        {"type": "bottle", "props": {"divisions": 4, "level": 5}},
        {"type": "clock", "props": {"hour": 13, "minute": 0}},
        {"type": "clock", "props": {"hour": 1, "minute": 10}},
        {"type": "ruler", "props": {"length_cm": 31}},
        {"type": "ruler", "props": {"length_cm": 5}},  # no unit_cm
        {"type": "numberline", "props": {"min": 5, "max": 5, "step": 1, "labelled": []}},
        {"type": "numberline", "props": {"min": 0, "max": 10, "step": 1, "labelled": [11]}},
        {"type": "cubes", "props": {"heights": [[0]]}},
        {"type": "cubes", "props": {"heights": [[1], [1, 2]]}},
        {"type": "cubes", "props": {"heights": [[7]]}},
        {"type": "grid", "props": {"cols": 2, "rows": 1, "cells": [["a"]]}},
        {"type": "strip", "props": {"cells": 1, "fills": ["red", "red"]}},
        {"type": "line", "props": {"from": [0], "to": [1, 1]}},
        {"type": "line", "props": {"from": "ghost", "to": [1, 1]}},
        {"type": "object", "props": {"kind": "a", "extra": 1}},
        {"type": "object", "props": {"kind": "a"}, "size": 0},
        {"type": "object", "props": {"kind": "a"}, "rotate": 360},
        {"type": "object", "props": {"kind": "a"}, "at": [math.inf, 0]},
        {"type": "object", "props": {"kind": "a"}, "in": "ghost"},
        {"type": "object", "props": {"kind": "a"}, "in": "n"},
        {"type": "teapot", "props": {}},
    ],
)
def test_bad_nodes_are_refused(node: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        scene({"id": "n", "at": [100, 100], **node})


def test_bad_scenes_and_specs_are_refused() -> None:
    with pytest.raises(ValidationError, match="unique"):
        scene(apple("a", (1, 1)), apple("a", (2, 2)))
    with pytest.raises(ValidationError):
        scene(apple("A b", (1, 1)))
    with pytest.raises(ValidationError, match="only be in"):
        scene(apple("a", (1, 1)), apple("b", (2, 2), **{"in": "a"}))
    with pytest.raises(ValidationError):
        scene(*(apple(f"a{i}", (1, 1)) for i in range(201)))
    node = {"id": "a", "type": "object", "props": {"kind": "a"}}
    specs: list[dict[str, Any]] = [
        {"nodes": []},
        {"nodes": [1]},
        {"nodes": [node], "layout": "spiral"},
        {"nodes": [node], "layout": "free"},
        {"nodes": [node], "colour": 1},
        {"nodes": [{**node, "in": "ghost"}]},
    ]
    for spec in specs:
        with pytest.raises(ValueError, match=r"."):
            build(spec, 0)


def test_counted_things_in_different_holders_may_not_hide_each_other() -> None:
    nodes = [{"id": c, "type": "container", "at": [500, 350], "props": {"shape": "box"}} for c in ("p", "q")]
    nodes += [
        {"id": f"o{c}", "type": "object", "at": [500, 350], "in": c, "props": {"kind": "car"}} for c in ("p", "q")
    ]
    assert any("overlap" in p for p in layout_problems(Scene.model_validate({"nodes": nodes})))


def test_a_container_cannot_be_dropped_into_what_it_holds() -> None:
    box = {"type": "container", "at": [500, 350], "props": {"shape": "box"}}
    scene = Scene.model_validate(
        {"nodes": [{**box, "id": "a", "interactive": "drag"}, {**box, "id": "b", "in": "a", "interactive": "drop"}]}
    )
    drag = {"type": "drag", "node": "a", "to": [500, 350]}
    assert replay(scene, [drag, drag])["a"]["in"] is None


def test_scatter_shrinks_a_thing_too_big_for_the_view() -> None:
    spec = {"layout": "scatter", "nodes": [{"id": "a", "type": "object", "size": 1000, "props": {"kind": "car"}}]}
    assert not layout_problems(build(spec, 1))
