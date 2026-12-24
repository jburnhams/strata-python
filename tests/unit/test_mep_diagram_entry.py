"""`strata.maths.diagram_entry@1`: the spec's acceptance checks, one screen per group of MEP records."""

from __future__ import annotations

import json
import random
from typing import Any

import pytest
from pydantic import ValidationError

from strata_python.maths import maths_feedback
from strata_python.maths.diagram_entry import (
    DiagramEntryGenerator,
    DiagramEntryParams,
    check_diagram_entry,
    diagram_entry_parts,
    example_diagram_entry,
)
from strata_python.templates.model import Step


def screen(layout: str, **more: Any) -> DiagramEntryParams:
    return DiagramEntryParams.model_validate({"prompt": "Fill in.", "layout": layout, **more})


def row(answers: dict[str, dict[str, Any]], **more: Any) -> DiagramEntryParams:
    return screen("table", table={"cells": [[{"id": i} for i in answers]]}, answers=answers, **more)


def scene(answers: dict[str, dict[str, Any]], **more: Any) -> DiagramEntryParams:
    given = more.pop("given", {})
    boxes = [{"id": i} for i in answers] + [{"id": i, "given": v} for i, v in given.items()]
    return screen("scene", boxes=boxes, answers=answers, **more)


def right(q: DiagramEntryParams, values: dict[str, Any] | None = None, **more: Any) -> bool:
    response = {**example_diagram_entry(q), **more}
    if values:
        response["values"] = {**response["values"], **values}
    return check_diagram_entry(q, response).correct


def ints(**values: Any) -> dict[str, dict[str, Any]]:
    return {k: {"value": str(v)} for k, v in values.items()}


def test_table_cells_by_value_with_fraction_and_dash() -> None:
    q = row(
        {"a": {"value": "12"}, "b": {"value": "8"}, "c": {"type": "fraction", "value": "3/8"}, "d": {"type": "dash"}}
    )
    assert right(q)
    assert right(q, {"c": {"num": "6", "den": "16"}})
    assert not right(q, {"a": "8", "b": "12"})
    assert not right(q, {"d": "0"})
    assert right(q, {"d": "–"})  # noqa: RUF001
    assert not right(q, {"c": "2/8"})
    assert check_diagram_entry(q, {"values": {"a": "12"}}).score == 0.25
    assert check_diagram_entry(q, {"values": {}}).reason == "empty"


def test_stimulus_holds_no_answer_or_link_and_a_dash_looks_like_a_number() -> None:
    q = row(
        {"a": {"value": "4177"}, "b": {"type": "dash"}, "c": {"type": "set", "value": ["205", "210"]}},
        links=[{"relation": "sum", "boxes": ["a"], "total": "4177"}],
    )
    built = DiagramEntryGenerator().stimulus(q, random.Random(0))  # noqa: S311
    said = json.dumps(built)
    assert not any(t in said for t in ("4177", "205", "210", "sum", "dash", "links", "answers"))
    cells = built["table"]["cells"][0]
    assert cells[0] == {"id": "a", "input": "number"}
    assert cells[1] == {"id": "b", "input": "number"}


def test_magic_square_links_across_and_down() -> None:
    cells = [[{"id": "a"}, {"id": "b"}], [{"id": "c"}, "1"]]
    links = [
        {"relation": "sum", "boxes": ["a", "b"], "total": "5"},
        {"relation": "sum", "boxes": ["a", "c"], "total": "6"},
    ]
    answers = {k: {**v, "free": True} for k, v in ints(a=2, b=3, c=4).items()}
    q = screen("table", table={"cells": cells}, answers=answers, links=links)
    assert right(q)
    assert right(q, {"a": "1", "b": "4", "c": "5"})
    assert not right(q, {"a": "1", "b": "4"})  # true across, false down
    assert not right(q, {"c": ""})


def test_digit_columns() -> None:
    q = row({k: {"type": "digit", "value": v} for k, v in zip("HTUth", ["4", "0", "5", "3", ""], strict=True)})
    assert right(q)
    assert right(q, {"h": "0"})
    assert not right(q, {"T": ""})
    assert not right(q, {"h": "7"})
    assert not right(q, {"U": "3", "t": "5"})
    assert not right(q, {"H": "40"})
    assert check_diagram_entry(q, {"values": {}}).score == 0


def test_set_column_omission_repeat_and_stray() -> None:
    q = row({"r0": {"type": "set", "value": ["200", "205", "210"]}})
    assert right(q, {"r0": ["210", "200", "205", ""]})
    for bad in (["200", "205"], ["200", "205", "210", "210"], ["200", "205", "211"], [], "200"):
        assert not right(q, {"r0": bad})


def test_words_by_position() -> None:
    q = scene(
        {
            "nw": {"type": "word", "value": "north-west", "accept": ["NW"]},
            "ne": {"type": "word", "value": "north-east", "accept": ["NE"]},
        }
    )
    assert right(q, {"nw": "nw", "ne": "North East"})
    assert not right(q, {"nw": "NE"})


def test_halving_arrows_with_free_values() -> None:
    free = {"type": "int", "free": True}
    q = scene(
        {"a": {**free, "value": "2"}, "b": {**free, "value": "4"}},
        links=[
            {"relation": "times", "boxes": ["a", "b"], "factor": "2"},
            {"relation": "distinct", "boxes": ["a", "b"], "values": ["2", "4"]},
        ],
        draw_arrows=[["a", "b"]],
    )
    assert right(q)
    assert not right(q, {"a": "3", "b": "6"})
    assert not right(q, arrows=[])
    assert not right(q, arrows=[["a", "b"], ["b", "a"]])


def test_relation_picture_swappable_nodes_and_missing_arrows() -> None:
    given = ["1", "2", "3", "6", "9", "18"]
    boxes = ["one", "two", "three", "six", "nine", "top"]
    answers = {k: {"value": v, "free": True} for k, v in zip(boxes, given, strict=True)}
    q = scene(
        answers,
        links=[
            {"relation": "distinct", "boxes": boxes, "values": given},
            *({"relation": "multiple", "boxes": ["one", b]} for b in boxes[1:]),
            {"relation": "multiple", "boxes": ["two", "six"]},
            {"relation": "multiple", "boxes": ["three", "six"]},
            {"relation": "multiple", "boxes": ["three", "nine"]},
            {"relation": "multiple", "boxes": ["six", "top"]},
            {"relation": "multiple", "boxes": ["nine", "top"]},
        ],
        arrow_rule={"relation": "multiple", "boxes": boxes},
        edges=[{"from": "one", "to": "two"}],
    )
    assert right(q)
    assert not right(q, {"two": "3", "three": "2"})  # 9 would not be a multiple of 2
    assert not right(q, {"nine": "6"})
    assert not right(q, arrows=example_diagram_entry(q)["arrows"][1:])


def test_factor_tree_either_order_and_split() -> None:
    tree = [{"node": "n", "value": 60}, {"node": "a", "parent": "n"}, {"node": "b", "parent": "n", "value": 10}]
    q = screen(
        "tree",
        tree=[*tree, {"node": "c", "parent": "b"}, {"node": "d", "parent": "b"}],
        answers=ints(a=6, c=2, d=5),
        primes=True,
        split=True,
    )
    assert example_diagram_entry(q)["splits"] == {"a": ["2", "3"]}
    assert right(q)
    assert right(q, {"c": "5", "d": "2"}, splits={"a": ["3", "2"]})
    assert not right(q, splits={})  # a composite leaf
    assert not right(q, {"c": "1", "d": "10"})
    assert not right(q, {"d": "3"})
    assert not right(q, splits={"a": ["1", "6"]})
    assert check_diagram_entry(q, {"values": {}, "splits": {"n": ["2", "30"]}}).reason == "invalid_value"
    assert check_diagram_entry(q, {"values": {}, "splits": {"zz": ["2", "3"]}}).reason == "invalid_value"
    built = DiagramEntryGenerator().stimulus(q, random.Random(0))  # noqa: S311
    assert built["tree"][1] == {"node": "a", "parent": "n", "input": "number"}


def test_fraction_frames_alternative_sets_and_chains() -> None:
    q = row(
        {k: {"value": v, "free": True} for k, v in zip("abcd", ["1", "2", "2", "1"], strict=True)},
        links=[{"relation": "any_of", "boxes": list("abcd"), "sets": [["1", "2", "2", "1"], ["2", "1", "1", "2"]]}],
    )
    assert right(q, {"a": "2", "b": "1", "c": "1", "d": "2"})
    assert not right(q, {"a": "2", "b": "1"})
    chains = row(
        {k: {"value": v, "free": True} for k, v in zip("abcd", ["1", "2", "1", "3"], strict=True)},
        links=[{"relation": "any_order", "groups": [["a", "b"], ["c", "d"]]}],
    )
    assert right(chains, {"a": "1", "b": "3", "c": "1", "d": "2"})
    assert not right(chains, {"a": "1", "b": "2", "c": "1", "d": "2"})
    exact = row({"x": {"type": "fraction", "value": "2/24", "exact": True}})
    assert not right(exact, {"x": "1/12"})
    loose = row({"x": {"type": "fraction", "value": "1/12"}})
    assert right(loose, {"x": "2/24"})
    assert not right(loose, {"x": "1+90"})


def test_signs_and_operations() -> None:
    q = scene(
        {
            "a": {"value": "450", "free": True},
            "s": {"type": "sign", "value": ">", "free": True},
            "op": {"type": "op", "value": "÷3"},
            "one": {"type": "op", "value": "×1", "accept": ["÷1"]},  # noqa: RUF001
        },
        given={"b": "400"},
        links=[{"relation": "compare", "boxes": ["a", "s", "b"]}, {"relation": "sum", "boxes": ["a"], "total": "450"}],
    )
    assert right(q)
    assert right(q, {"op": "/ 3", "one": "÷1"})
    assert not right(q, {"s": "<"})
    for bad in ("×3", "3", "+3"):  # noqa: RUF001
        assert not right(q, {"op": bad})


def test_pair_making_a_total_and_choice_and_marks() -> None:
    q = DiagramEntryGenerator().question(
        DiagramEntryGenerator.params_model.model_validate({"layout": "scene"}),
        random.Random(1),  # noqa: S311
    )
    total = int(q.links[0].total or "0")
    assert right(q, {"a": "0", "b": str(total)})
    assert not right(q, {"a": "8", "b": str(total - 7)})
    chosen = row(
        {"k": {"type": "choice", "value": "rotation"}, "n": {"type": "decimal", "value": "1.5"}},
        choices=["rotation", "enlargement"],
    )
    assert right(chosen)
    assert not right(chosen, {"k": "enlargement"})
    marked = screen("scene", marks=[{"id": "level", "min": 0, "max": 20, "step": 1, "value": 10}])
    assert right(marked, marks={"level": 10.5})
    assert not right(marked, marks={"level": 11})
    assert not right(marked, marks={"level": True})
    assert "value" not in DiagramEntryGenerator().stimulus(marked, random.Random(0))["marks"][0]  # noqa: S311


@pytest.mark.parametrize(
    "response",
    [
        {"values": "x"},
        {"values": {"zz": "1"}},
        {"values": {"a": "1"}, "other": 1},
        {"values": {}, "marks": {"q": 1}},
        {"values": {}, "arrows": [["a", "a"]]},
        {"values": {}, "splits": {"a": ["1", "2"]}},
        {"values": {"a": 5}},
        {"values": {"a": {"num": []}}},
        {"values": {"a": "9" * 500}},
    ],
)
def test_malformed_is_not_accepted(response: dict[str, Any]) -> None:
    assert not check_diagram_entry(row(ints(a=1)), response).correct


@pytest.mark.parametrize(
    "spec",
    [
        {"layout": "table", "answers": ints(a=1)},
        {"layout": "scene", "boxes": [{"id": "a"}], "answers": {}},
        {"layout": "scene", "boxes": [{"id": "a"}], "answers": {"a": {"value": "x"}}},
        {"layout": "scene", "boxes": [{"id": "a"}], "answers": {"a": {"value": "1", "free": True}}},
        {"layout": "scene", "boxes": [{"id": "a"}], "answers": {"a": {"type": "choice", "value": "x"}}},
        {
            "layout": "scene",
            "boxes": [{"id": "a"}],
            "answers": ints(a=1),
            "links": [{"relation": "sum", "boxes": ["a"], "total": "2"}],
        },
        {"layout": "tree", "tree": [{"node": "n", "value": 6}, {"node": "a", "parent": "n"}], "answers": ints(a=2)},
    ],
)
def test_bad_screens_are_refused(spec: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        DiagramEntryParams.model_validate({"prompt": "p", **spec})


def test_feedback_marks_the_wrong_box_without_its_value() -> None:
    q = row(ints(a=4177, b=2))
    key = {"question": q.model_dump(mode="json", by_alias=True)}
    said = maths_feedback("diagram_entry", key, {"values": {"a": "1", "b": "2"}})
    assert said is not None
    assert said["highlight"] == ["a"]
    assert said["item_statuses"] == ["wrong", "correct"]
    assert "4177" not in json.dumps(said)
    assert diagram_entry_parts(q, {"values": []}) is None


_BOX: dict[str, Any] = {"layout": "scene", "boxes": [{"id": "a"}, {"id": "b"}], "answers": ints(a=1, b=2)}
_TREE: dict[str, Any] = {"layout": "tree", "tree": [{"node": "n", "value": 6}, {"node": "a", "parent": "n"}]}


_BAD: list[dict[str, Any]] = [
    {**_BOX, "answers": {"a": {"type": "dash", "value": "0"}, "b": {"value": "2"}}},
    {**_BOX, "answers": {"a": {"type": "set", "value": "1"}, "b": {"value": "2"}}},
    {**_BOX, "answers": {"a": {"type": "word"}, "b": {"value": "2"}}},
    {**_BOX, "answers": {"a": {"type": "op", "value": "+1", "free": True}, "b": {"value": "2"}}},
    {**_BOX, "links": [{"relation": "greater", "boxes": ["a"]}]},
    {**_BOX, "links": [{"relation": "compare", "boxes": ["a", "b"]}]},
    {**_BOX, "links": [{"relation": "distinct"}]},
    {**_BOX, "links": [{"relation": "sum", "boxes": ["a"]}]},
    {**_BOX, "links": [{"relation": "times", "boxes": ["a", "b"]}]},
    {**_BOX, "links": [{"relation": "any_of", "boxes": ["a", "b"], "sets": [["1"]]}]},
    {**_BOX, "links": [{"relation": "any_order", "groups": [["a"]]}]},
    {**_BOX, "links": [{"relation": "times", "boxes": ["a", "b"], "factor": "two"}]},
    {**_BOX, "links": [{"relation": "equal", "boxes": ["zz"]}]},
    {**_BOX, "links": [{"relation": "any_of", "boxes": ["a", "b"], "sets": [["1", "2"], ["oops", "2"]]}]},
    {**_BOX, "links": [{"relation": "any_of", "boxes": ["a", "2"], "sets": [["1", "2"]]}]},
    {"layout": "scene", "boxes": [{"id": "10"}], "answers": {"10": {"value": "1"}}},
    {"layout": "scene", "boxes": [{"id": "-a"}], "answers": {"-a": {"value": "1"}}},
    {**_BOX, "links": [{"relation": "distinct", "boxes": ["a", "2x"]}]},
    {**_BOX, "arrow_rule": {"relation": "times", "boxes": ["a", "b"]}},
    {**_BOX, "boxes": [{"id": "a"}, {"id": "a"}]},
    {**_BOX, "answers": ints(a=1)},
    {**_BOX, "layout": "table"},
    {**_BOX, "layout": "tree"},
    {"layout": "scene"},
    {"layout": "scene", "marks": [{"id": "m", "min": 0, "max": 1, "step": 1, "value": 2}]},
    {"layout": "table", "table": {"cells": [["1"], ["1", "2"]]}},
    {"layout": "table", "table": {"cells": [["1"]], "cols": [{}, {}]}},
    {"layout": "table", "table": {"cells": [["1"]], "rows": [{}, {}]}},
    {"layout": "table", "table": {"cells": [[{}]]}},
    {"layout": "table", "table": {"cells": [[{"id": f"c{n}"} for n in range(24)]] * 4}},
    {"layout": "scene", "boxes": [{"id": f"c{n}"} for n in range(31)]},
    {**_TREE, "answers": ints(a=2)},
    {**_TREE, "tree": [{"node": "a", "parent": "n"}, {"node": "n", "value": 6}], "answers": ints(a=2)},
    {
        **_TREE,
        "tree": [*_TREE["tree"], {"node": "b", "parent": "n"}],
        "answers": {"a": {"type": "decimal", "value": "2"}, "b": {"value": "3"}},
    },
]


@pytest.mark.parametrize("spec", _BAD)
def test_more_bad_screens_are_refused(spec: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        DiagramEntryParams.model_validate({"prompt": "p", **spec})


def test_hostile_and_unusual_answers() -> None:
    q = scene(ints(a=1))
    deep: Any = "1"
    for _ in range(100_000):
        deep = [deep]
    assert not right(q, {"a": deep})
    assert not right(q, {"a": "1.5"})
    assert right(q, {"a": "1.0"})
    marked = screen("scene", marks=[{"id": "m", "min": 0, "max": 20, "step": 1, "value": 10}])
    assert not right(marked, marks={"m": 10**400})
    literal = scene(ints(a=1), links=[{"relation": "distinct", "boxes": ["a", "2"]}])
    assert right(literal)


def test_tree_links_and_written_forms() -> None:
    tree = [{"node": "n", "value": 6}, {"node": "a", "parent": "n"}, {"node": "b", "parent": "n"}]
    q = screen("tree", tree=tree, answers=ints(a=2, b=3), links=[{"relation": "less", "boxes": ["a", "b"]}])
    assert right(q)
    assert not right(q, {"a": "3", "b": "2"})
    written = screen(
        "tree",
        tree=tree,
        answers=ints(a="2.0", b=3),
        primes=True,
        split=True,
    )
    assert right(written)
    with pytest.raises(ValidationError):
        screen("tree", tree=tree, answers=ints(a=0, b=1), primes=True, split=True)


def test_arrow_rule_counts_every_true_arrow() -> None:
    boxes = ["a", "b", "c"]
    answers = {k: {**v, "free": True} for k, v in ints(a=1, b=2, c=8).items()}
    q = scene(
        answers,
        links=[{"relation": "sum", "boxes": boxes, "total": "11"}],
        arrow_rule={"relation": "multiple", "boxes": boxes},
    )
    assert right(q)
    assert not right(q, arrows=[["a", "b"], ["a", "c"]])
    assert right(q, {"a": "2", "b": "4", "c": "5"}, arrows=[["a", "b"]])
    parts = diagram_entry_parts(q, {"values": {}})
    assert parts is not None
    assert ("arrow:missing0", "incomplete") in parts


def test_relations_and_printed_boxes() -> None:
    free = {k: {**v, "free": True} for k, v in ints(a=2, b=3).items()}
    given = {"g": "6", "word": "north"}
    for link, good, bad in (
        ({"relation": "product", "boxes": ["a", "b"], "total": "g"}, {}, {"a": "4"}),
        ({"relation": "greater", "boxes": ["b", "a"]}, {"b": "9"}, {"b": "1"}),
        ({"relation": "less", "boxes": ["a", "b"]}, {"a": "1"}, {"a": "9"}),
        ({"relation": "equal", "boxes": ["a", "b", "3"]}, None, {"a": "2"}),
    ):
        answers = free if good is not None else {k: {**v, "value": "3"} for k, v in free.items()}
        q = scene(answers, given=given, links=[link])
        assert right(q, good or {})
        assert not right(q, bad)
        assert not right(q, {"a": "x"})


def test_more_inputs_in_the_stimulus() -> None:
    q = screen(
        "table",
        table={
            "cols": [{"label": "n"}, {"art": {"picture": "etch:1", "alt": "A leaf"}}],
            "rows": [{}],
            "cells": [[{"id": "w"}, None]],
        },
        boxes=[{"id": "s", "label": "Sign", "at": [1, 2], "w": 3}, {"id": "c"}, {"id": "l"}],
        art={"picture": "etch:2", "alt": "A net"},
        size=[10, 10],
        words=["north", "south"],
        choices=["yes", "no"],
        answers={
            "w": {"type": "word", "value": "north"},
            "s": {"type": "sign", "value": "<"},
            "c": {"type": "choice", "value": "yes"},
            "l": {"type": "set", "value": ["ab", "cd"]},
        },
    )
    assert right(q, {"l": ["CD", "a b"]})
    built = DiagramEntryGenerator().stimulus(q, random.Random(0))  # noqa: S311
    assert built["table"]["cells"][0][0]["options"] == ["north", "south"]
    assert [b.get("options", [])[:1] for b in built["boxes"]] == [["+"], ["yes"], []]
    assert built["art"]["alt"] == "A net"
    for bad in ({"w": " "}, {"w": "-"}, {"s": "?"}, {"c": "-"}, {"l": [1]}):
        assert not right(q, bad)


@pytest.mark.parametrize("layout", ["table", "scene", "tree"])
def test_made_screens_verify(layout: str) -> None:
    generator = DiagramEntryGenerator()
    params = generator.params_model.model_validate({"layout": layout})
    q = generator.question(params, random.Random(0))  # noqa: S311
    for seed in range(30):
        q = generator.question(params, random.Random(seed))  # noqa: S311
        assert right(q)
    key = {"question": q.model_dump(mode="json", by_alias=True)}
    assert right(DiagramEntryParams.model_validate(key["question"]))
    assert generator.expected_cardinality(params, params, Step(label="s", scaffolding="supported")) is None
    said = maths_feedback("diagram_entry", key, example_diagram_entry(q))
    assert said is not None
    assert said["message"] == "Well done."
    assert len(said["items"]) == len(said["item_statuses"])
    bad = maths_feedback("diagram_entry", key, {"other": 1})
    assert bad is not None
    assert bad["message"] == "Try again."
