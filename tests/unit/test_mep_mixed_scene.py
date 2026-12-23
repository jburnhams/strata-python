"""Mixed scenes in `comparison_count` (MEP mixed-scene spec): counts come from the objects and the stimulus sorts
nothing."""

# ruff: noqa: S311
# Seeded on purpose: a round is repeatable.

from __future__ import annotations

import json
import random
from typing import Any

import pytest
from pydantic import ValidationError

from strata_python import scene
from strata_python.maths import maths_feedback
from strata_python.maths._mixed_scene import _one_cluster, group_items, mixed_picture
from strata_python.maths.comparison_count import (
    ComparisonCountGenerator,
    ComparisonCountParams,
    check_comparison_count,
    example_comparison_count,
)


def thing(ident: str, kind: str, size: str = "medium", **attributes: str) -> dict[str, Any]:
    return {"id": ident, "kind": kind, "size": size, "attributes": attributes}


GARDEN = [
    *[thing(f"r{i}", "flower", colour="red") for i in range(3)],
    *[thing(f"y{i}", "flower", colour="yellow") for i in range(2)],
    *[thing(f"t{i}", "tree") for i in range(4)],
    thing("d1", "duck", "large", **{"class": "animal"}),
    thing("d2", "duck", "small", **{"class": "animal"}),
    thing("f1", "fish", **{"class": "animal", "facing": "left"}),
]


def question(objects: list[dict[str, Any]] = GARDEN, **extra: Any) -> ComparisonCountParams:
    base: dict[str, Any] = {"objects": objects, "prompt": "How many red flowers?", "ask": {"op": "count"}}
    return ComparisonCountParams.model_validate(base | extra)


@pytest.mark.parametrize(
    ("where", "n"),
    [
        ({"kind": "flower", "colour": "red"}, 3),
        ({"class": "animal"}, 3),
        ({"kind": "duck", "size": "small"}, 1),
        ({}, 12),
    ],
)
def test_the_answer_is_counted_from_the_objects(where: dict[str, str], n: int) -> None:
    q = question(ask={"op": "count", "where": where})
    assert example_comparison_count(q) == {"n": n}
    assert check_comparison_count(q, {"n": n, "marks": ["o1"]}).correct
    assert not check_comparison_count(q, {"n": n + 1}).correct
    assert ComparisonCountParams.model_validate(q.model_dump()) == q


def test_groups_are_compared_and_the_most_found() -> None:
    q = question(ask={"op": "compare", "ids": [["flower"], ["tree"]], "direction": "more"})
    assert example_comparison_count(q) == {"side": "a", "difference": 1}
    by_colour = question(
        GARDEN[:5], by="colour", ask={"op": "extreme", "direction": "most"}, prompt="Which colour is there most of?"
    )
    assert example_comparison_count(by_colour) == {"ids": ["red"]}


@pytest.mark.parametrize("layout", ["scatter", "row"])
def test_the_picture_holds_no_answer_and_nothing_hides(layout: str) -> None:
    q = question(layout=layout, ask={"op": "count", "where": {"colour": "red"}}, mark=True)
    stimulus = ComparisonCountGenerator().stimulus(q, random.Random(3))
    assert stimulus == ComparisonCountGenerator().stimulus(q, random.Random(3))
    assert (stimulus["scene"], stimulus["ids"], stimulus["groups"], stimulus["mark"]) == ([], [], [], True)
    assert "where" not in stimulus
    assert "class" not in json.dumps(stimulus)
    laid = scene.Scene.model_validate(stimulus["picture"])
    assert scene.layout_problems(laid) == []
    boxes = [scene.bbox(laid, n.id) for n in laid.nodes]
    assert all(scene.overlap_fraction(a, b) == 0 for i, a in enumerate(boxes) for b in boxes[i + 1 :])
    assert all(scene.hit(laid, n.at) == n.id for n in laid.nodes)


def test_a_scattered_kind_is_not_left_in_one_clump_and_sizes_differ() -> None:
    q = question(mark=True)
    for seed in range(20):
        picture = ComparisonCountGenerator().stimulus(q, random.Random(seed))["picture"]
        nodes = picture["nodes"]
        ducks = sorted(n["size"] for n in nodes if n["props"].get("kind") == "duck")
        assert ducks[-1] >= ducks[0] * 1.6
        assert any(n.get("flip") for n in nodes)
        points = [tuple(n["at"]) for n in nodes]
        for kind in ("duck", "tree", "flower"):
            member = [n["props"].get("kind") == kind for n in nodes]
            if 2 <= sum(member) <= len(nodes) // 2:
                assert not _one_cluster(points, member), (seed, kind)


def test_a_row_keeps_its_order_and_places_may_be_stated() -> None:
    q = question(GARDEN[:5], layout="row")
    nodes = ComparisonCountGenerator().stimulus(q, random.Random(0))["picture"]["nodes"]
    assert [n["props"]["colour"] for n in nodes] == ["red"] * 3 + ["yellow"] * 2
    assert [n["at"][0] for n in nodes] == sorted(n["at"][0] for n in nodes)
    placed = [thing("a", "square") | {"at": [200, 200]}, thing("b", "triangle") | {"at": [600, 200]}]
    free = ComparisonCountGenerator().stimulus(question(placed, layout="free"), random.Random(0))["picture"]
    assert [(n["type"], n["at"]) for n in free["nodes"]] == [("shape", [200.0, 200.0]), ("shape", [600.0, 200.0])]


@pytest.mark.parametrize(
    "change",
    [
        {"prompt": None},
        {"ask": {"op": "signs"}},
        {"ask": {"op": "count", "where": {"mood": "happy"}}},
        {"ask": {"op": "count", "where": {"kind": "car"}}},
        {"by": "colour"},
    ],
)
def test_what_cannot_be_drawn_or_asked_is_refused(change: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        question(**change)


def test_objects_that_would_overlap_are_refused() -> None:
    q = question([thing("a", "duck") | {"at": [200, 200]}, thing("b", "duck") | {"at": [210, 200]}], layout="free")
    with pytest.raises(ValueError, match="overlap"):
        ComparisonCountGenerator().stimulus(q, random.Random(0))


def test_a_large_thing_stays_larger_in_a_full_row_and_facing_is_left_or_right() -> None:
    ducks = [thing(f"d{i}", "duck") for i in range(9)] + [thing("big", "duck", "large")]
    q = question(ducks, layout="row", ask={"op": "count", "where": {"facing": "right", "size": "large"}})
    assert example_comparison_count(q) == {"n": 1}
    sizes = [n["size"] for n in ComparisonCountGenerator().stimulus(q, random.Random(1))["picture"]["nodes"]]
    assert sizes[-1] > sizes[0]
    with pytest.raises(ValidationError):
        question([thing("u", "fish", facing="up")])


def test_free_text_values_make_ids_and_a_free_layout_needs_places() -> None:
    q = question([thing("a", "duck", **{"class": "Sea animal"}), thing("b", "tree", **{"class": "plant"})])
    assert [g["id"] for g in group_items(q.objects, "class", {})] == ["sea-animal", "plant"]
    with pytest.raises(ValueError, match="free layout"):
        mixed_picture(q.objects, "free", random.Random(0))
    assert {n["interactive"] for n in mixed_picture(q.objects, "row", random.Random(0), mark=False)[0]["nodes"]} == {
        "none"
    }


def test_a_named_picture_and_what_a_person_is_doing_are_drawn() -> None:
    objects = [
        thing("p1", "person", doing="drinking"),
        thing("p2", "person", doing="reading"),
        thing("d1", "dog") | {"art": "golden-retriever", "attributes": {"doing": "digging"}},
    ]
    q = question(objects, layout="row", ask={"op": "count", "where": {"doing": "drinking"}})
    assert example_comparison_count(q) == {"n": 1}
    nodes = ComparisonCountGenerator().stimulus(q, random.Random(0))["picture"]["nodes"]
    assert [n["props"].get("doing") for n in nodes] == ["drinking", "reading", "digging"]
    assert nodes[2]["props"]["art"] == "golden-retriever"
    assert scene.Scene.model_validate({"viewBox": [1000, 700], "nodes": nodes})
    for bad in (thing("p", "person", doing="flying"), thing("p", "duck", doing="reading")):
        with pytest.raises(ValidationError):
            question([bad, thing("x", "tree")])


def test_a_miss_marks_the_taps_and_names_nothing_until_right() -> None:
    q = question(ask={"op": "count", "where": {"kind": "flower", "colour": "red"}}, mark=True, layout="scatter")
    stimulus, kept = ComparisonCountGenerator().drawn(q, random.Random(3))
    key = {"question": q.model_dump(mode="json"), **kept}
    # Expected from what is drawn, not from the key that feedback itself reads.
    drawn = stimulus["picture"]["nodes"]
    red = [n["id"] for n in drawn if n["props"].get("kind") == "flower" and n["props"].get("colour") == "red"]
    other = next(n["id"] for n in drawn if n["props"].get("kind") == "tree")
    first = maths_feedback("comparison_count", key, {"n": 9, "marks": [red[0], other]}, 1)
    assert first is not None
    assert first["item_statuses"] == ["correct", "wrong"]
    assert first["highlight"] == []
    assert "demo" not in first
    second = maths_feedback("comparison_count", key, {"n": 1, "marks": [red[0]]}, 2)
    assert second is not None
    assert second["demo"] == {"node": red[1]}
    done = maths_feedback("comparison_count", key, {"n": 3}, 1)
    assert done is not None
    assert done["highlight"] == red
    assert "item_statuses" not in done
    junk = maths_feedback("comparison_count", key, {"n": 1, "marks": ["o99", {}]}, 1)
    assert junk is not None
    assert "item_statuses" not in junk
    assert (
        maths_feedback(
            "comparison_count",
            {"question": {"items": [{"id": "a", "label": "a", "count": 1}], "ask": {"op": "count"}}},
            {},
        )
        is None
    )


@pytest.mark.parametrize("doing", ["", "digging up the garden bed"])
def test_doing_must_fit_the_drawn_node_even_with_art(doing: str) -> None:
    objects = [thing("d", "dog", doing=doing) | {"art": "dog-digging"}, thing("x", "tree")]
    with pytest.raises(ValidationError, match="1 to 20"):
        question(objects)


@pytest.mark.parametrize("mark", [True, False])
def test_the_hint_fits_what_the_learner_can_do(mark: bool) -> None:
    q = question(ask={"op": "count", "where": {"kind": "duck"}}, mark=mark, layout="row")
    stimulus, kept = ComparisonCountGenerator().drawn(q, random.Random(0))
    key = {"question": q.model_dump(mode="json"), **kept}
    ducks = [n["id"] for n in stimulus["picture"]["nodes"] if n["props"].get("kind") == "duck"]
    silent = maths_feedback("comparison_count", key, {"n": 9}, 2)
    tapped = maths_feedback("comparison_count", key, {"n": 9, "marks": ducks}, 2)
    assert silent is not None
    assert tapped is not None
    assert ("Touch" in silent["message"]) is mark
    assert "touched each one you need" not in tapped["message"]
    assert ("demo" in silent) is mark
    assert ("item_statuses" in tapped) is mark
