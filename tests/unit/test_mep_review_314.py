"""Regression tests for the review of the new-spec marking."""

# ruff: noqa: RUF001, S311

from __future__ import annotations

import random
from typing import Any

import pytest
from pydantic import ValidationError

from strata_python import pen_canvas as pc
from strata_python.maths import _marks as marks
from strata_python.maths import _symmetry as symmetry
from strata_python.maths import _times_composer as times
from strata_python.maths import chance_lists as chance
from strata_python.maths import interactions as small
from strata_python.maths import product_puzzles as products
from strata_python.maths.arrange_pieces import ArrangePiecesGenerator, ArrangePiecesParams, check_arrange_pieces
from strata_python.maths.draw_cut import DrawCutGenerator, DrawCutParams, check_draw_cut
from strata_python.maths.equation_from_picture import EquationFromPictureGenerator
from strata_python.maths.feedback import maths_feedback
from strata_python.maths.mirror_fold import (
    MirrorFoldGenerator,
    MirrorFoldParams,
    check_mirror_fold,
)
from strata_python.maths.number_line_marking import NumberLineMarkingParams, grade_number_line
from strata_python.maths.ruler import RulerGenerator, RulerParams
from strata_python.templates.model import EmptyModel, Step, VerificationContext, Wording


def _stimulus(gen: Any, q: Any) -> dict[str, Any]:
    return gen.stimulus(q, random.Random(0))


def test_a_palm_is_known_by_a_pen_stroke_that_was_erased() -> None:
    def stroke(seq: int, pointer: str, y: int) -> dict[str, Any]:
        points = [[100, y, 0], [300, y, 500]]
        return {"seq": seq, "t": 1000, "type": "stroke", "pointer": pointer, "ink": "black", "points": points}

    pen, palm = stroke(1, "pen", 100), stroke(2, "touch", 400)
    for gone in ({"type": "erase", "targets": [1]}, {"type": "undo", "target": 1}):
        assert marks.read_log({"events": [pen, palm, {"seq": 3, **gone}]}).strokes == []


def test_a_lone_design_box_claims_its_pen_mirror_line() -> None:
    q = MirrorFoldParams.model_validate(
        {"task": "design", "grid": {"cols": 2, "rows": 2, "boxes": 1}, "cells": 4, "draw_axis": True}
    )
    cells = [[c, r] for c in range(2) for r in range(2)]
    events: list[dict[str, Any]] = [{"type": "fill", "item": "g1", "ink": "red", "cell": c} for c in cells]
    events.append(marks.stroke_event([(350, 50), (350, 650)]))
    assert check_mirror_fold(q, marks.log_response(events)).correct


@pytest.mark.parametrize(
    "spec",
    [
        {"grid": {"cols": 2, "rows": 2}, "cells": 1},
        {"grid": {"cols": 2, "rows": 2}, "cells": 4, "inks": ["red", "blue"], "designs": {"need": 2}},
    ],
)
def test_small_grids_have_designs(spec: dict[str, Any]) -> None:
    q = MirrorFoldParams.model_validate({"task": "design", **spec})
    assert check_mirror_fold(q, symmetry.example(q)).correct


def test_a_second_axis_of_no_length_is_refused() -> None:
    item = {"id": "a", "axis": [[500, 0], [500, 700]], "second_axis": [[500, 350], [500, 350]]}
    with pytest.raises(ValidationError):
        MirrorFoldParams.model_validate({"task": "half", "items": [{**item, "given": [[[100, 100], [200, 100]]]}]})


def test_several_designs_are_asked_for_on_the_page() -> None:
    q = MirrorFoldParams.model_validate(
        {"task": "design", "grid": {"cols": 4, "rows": 4, "boxes": 4}, "designs": {"need": 2}}
    )
    shown = _stimulus(MirrorFoldGenerator(), q)
    assert shown["need"] == 2
    assert "2 different" in shown["prompt"]


def test_an_unlisted_tile_ink_is_wrong() -> None:
    q = ArrangePiecesParams.model_validate({"task": "tile", "floor": {"cols": 5, "rows": 3}})
    good = ArrangePiecesGenerator().example(q)
    inks = dict(zip(q.boxes.values(), ("black", "white", "pink"), strict=False))
    tiles = [{**t, "ink": inks[t["ink"]]} for t in good["tiles"]]
    assert not check_arrange_pieces(q, {"tiles": tiles, "inputs": dict.fromkeys(q.boxes, 0)}).correct


def test_a_cut_that_snaps_to_one_corner_is_incomplete() -> None:
    q = DrawCutParams.model_validate(
        {"task": "cut", "items": [{"id": "a", "outline": [[100, 100], [400, 100], [400, 300], [100, 300]]}],
         "cut": {"lines": 1, "want": {"parts": 2, "equal": True}}}
    )  # fmt: skip
    events = [{"type": "segment", "item": "a", "a": [100, 100], "b": [110, 100]}]
    assert check_draw_cut(q, marks.log_response(events)).reason == "incomplete"


def _edges(**more: Any) -> DrawCutParams:
    ring = [(200, 200), (500, 200), (500, 400), (200, 400)]
    edges = [{"id": f"e{n}", "shape": "a", "class": "straight", "path": [ring[n], ring[(n + 1) % 4]]} for n in range(4)]
    rule = {"by_class": {"straight": "red", "curved": "blue"}}
    return DrawCutParams.model_validate({"task": "edges", "edges": edges, "rule": rule, **more})


def test_one_stroke_round_a_shape_covers_every_edge() -> None:
    ring = [(200, 200), (500, 200), (500, 400), (200, 400), (200, 200)]
    assert check_draw_cut(_edges(), marks.log_response([marks.stroke_event(ring, "red")])).correct


def test_the_colours_an_edge_rule_asks_for_are_offered() -> None:
    assert _stimulus(DrawCutGenerator(), _edges())["inks"] == ["black", "red", "blue"]


def test_the_ink_a_ruler_asks_for_is_offered() -> None:
    q = RulerParams.model_validate(
        {
            "task": "ink_part",
            "lines": [{"id": "a", "a": [100, 100], "b": [500, 100]}],
            "fraction": {"n": 1, "d": 2},
            "ink": "violet",
        }
    )
    assert "violet" in _stimulus(RulerGenerator(), q)["inks"]


def test_highest_and_lowest_go_by_value_not_row_order() -> None:
    q = chance.ChanceListsParams.model_validate(
        {
            "kind": "tally",
            "rows": [
                {"id": "high", "label": "11-20", "over": 10, "upto": 20},
                {"id": "low", "label": "1-10", "over": 0, "upto": 10},
            ],
            "data": [15, 15, 5, 5, 5],
            "questions": [{"id": "h", "ask": "highest", "text": "Highest?"}],
        }
    )
    good = chance.example_chance_lists(q)
    assert good["questions"] == {"h": "high"}
    assert chance.check_chance_lists(q, good).correct


def test_every_order_of_the_largest_list_fits_in_a_response() -> None:
    q = chance.ChanceListsParams.model_validate(
        {"kind": "list", "listing": "order", "tiles": {"circle": 4, "square": 4}}
    )
    good = chance.example_chance_lists(q)
    assert len(good["ways"]) == 70
    assert chance.check_chance_lists(q, good).correct
    assert maths_feedback("chance_lists", {"question": q.model_dump(mode="json", by_alias=True)}, {"ways": None}) != (
        maths_feedback("chance_lists", {"question": q.model_dump(mode="json", by_alias=True)}, good)
    )


def test_a_response_with_an_unknown_part_is_not_praised() -> None:
    q = small.BasketParams.model_validate(
        {"items": [{"id": "x", "art": "apple", "p": 3}], "boxes": [{"id": "b", "total": 6}]}
    )
    good = small.BasketGenerator().example(q)
    bad = {**good, "nonsense": 1}
    assert not small.BasketGenerator().judge(q, bad).correct
    said = maths_feedback("basket_additions", {"question": q.model_dump(mode="json", by_alias=True)}, bad)
    praised = maths_feedback("basket_additions", {"question": q.model_dump(mode="json", by_alias=True)}, good)
    assert said is not None
    assert praised is not None
    assert said["message"] != praised["message"]


def test_derived_letters_are_worked_out_in_any_order() -> None:
    rule = times.Rule.model_validate(
        {"vars": ["a", "b", "c"], "equations": [["a", "b+1"], ["b", "c+1"]], "domain": {"c": [1, 2]}}
    )
    assert [t["a"] for t in times._tuples(rule)] == [3, 4]


def test_thrown_away_sums_are_charged_to_the_search(monkeypatch: pytest.MonkeyPatch) -> None:
    tried = 0
    real = times.parse_line

    def counting(*args: Any, **kw: Any) -> Any:
        nonlocal tried
        tried += 1
        return real(*args, **kw)

    monkeypatch.setattr(times, "parse_line", counting)
    monkeypatch.setattr(times, "_BUDGET", 500)
    pools = (tuple(range(1000, 800, -1)), tuple(range(799, 600, -1)))
    o = times.Open.model_validate({"pools": pools, "ops": ["÷"], "value": 1})
    times._open_example(o, 1)
    assert tried <= 510


def test_a_division_as_a_later_factor_keeps_its_brackets() -> None:
    line = times.parse_line(["4", "×", "(", "6", "÷", "3", ")", "=", "8"])
    assert line is not None
    written = times._written(line.sides[0])
    again = times.parse_line([*written, "=", "8"])
    assert again is not None
    assert times.canon(again.sides[0]) == times.canon(line.sides[0])


def test_a_gap_may_need_two_tiles() -> None:
    p = times.TimesParams.model_validate(
        {"task": "signs", "template": ["_", "2", "+", "3", ")", "×", "4", ")", "+", "1", "=", "21"], "gap_tiles": ["("]}
    )
    filled = times._fill_template(p, p.template, set(), set())
    assert filled[:2] == ["(", "("]


@pytest.mark.parametrize(
    "spec",
    [
        {"nodes": [{"id": "n"}], "rules": [{"terms": ["n", 0], "ops": ["×"], "value": 1}],
         "solutions": {"need": 1, "all": []}},
        {"nodes": [{"id": "a", "symbol": "x", "given": 2}, {"id": "b", "symbol": "x", "given": 3}, {"id": "n"}],
         "rules": [{"terms": ["a", "n"], "ops": ["×"], "value": 6}]},
    ],
)  # fmt: skip
def test_impossible_fills_are_refused(spec: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        products.ProductPuzzleParams.model_validate({"task": "fill", **spec})


def test_a_listed_value_past_the_printed_numbers_is_searched() -> None:
    q = products.ProductPuzzleParams.model_validate(
        {"task": "fill", "nodes": [{"id": "n", "allowed": [200]}], "rules": [{"terms": ["n"], "rel": ">", "value": 0}]}
    )
    assert products.solve_fill(q) == {("n", "n"): 200}


def test_restrictions_and_the_number_of_answers_are_shown() -> None:
    def shown(need: int) -> dict[str, Any]:
        q = products.ProductPuzzleParams.model_validate(
            {
                "task": "fill",
                "nodes": [{"id": "n", "min": 2}],
                "rules": [{"terms": ["n", 0], "ops": ["×"], "value": 0}],
                "solutions": {"need": need},
            }
        )
        return _stimulus(products.ProductPuzzleGenerator(), q)

    assert shown(3)["nodes"][0]["min"] == 2
    assert shown(3)["solutions"] == {"need": 3, "distinct": True, "all": False}
    assert shown(3) != shown(7)


def test_more_targets_than_a_response_holds_are_refused() -> None:
    line = {"start": 0, "end": 200, "step": 10, "snap": 1, "labels": [0, 200], "targets": list(range(201))}
    with pytest.raises(ValidationError):
        NumberLineMarkingParams.model_validate({"task": "mark", "lines": [line]})


def _landings(**jump: Any) -> NumberLineMarkingParams:
    return NumberLineMarkingParams.model_validate(
        {
            "task": "jumps",
            "lines": [{"start": 0, "end": 5, "step": 1, "ask": "landings"}],
            "jumps": [{"from": 0, "sizes": [3, 2], "alternatives": [[2, 3]], **jump}],
        }
    )


def test_labels_and_short_chains_follow_the_order_drawn() -> None:
    p = _landings()
    good = {"jumps": [[[0, 2], [2, 5]]], "labels": [{"2": 2, "5": 5}]}
    assert grade_number_line(p, good).verdict.correct
    short = {"jumps": [[[0, 2]]], "labels": [{"2": 2}]}
    assert grade_number_line(p, short).verdict.reason == "short"


def test_every_order_starts_with_the_printed_arcs() -> None:
    with pytest.raises(ValidationError):
        _landings(given=1)


def _sheet(shapes: list[dict[str, Any]], tasks: list[dict[str, Any]], **more: Any) -> pc.CanvasParams:
    return pc.CanvasParams.model_validate(
        {"scene": {"objects": shapes}, "tools": ["pen", "fill", "stamp"], "stamp": {"kind": "2p"},
         "inks": ["black", "red", "green"], "tasks": tasks, **more}
    )  # fmt: skip


def _things(n: int, **more: Any) -> list[dict[str, Any]]:
    return [
        {"id": f"o{i}", "kind": "ball", "shape": [[x - 12, 88], [x + 12, 88], [x + 12, 112], [x - 12, 112]], **more}
        for i in range(n)
        for x in [100 + 90 * i]
    ]


def _group(ids: list[int], name: str = "g", **more: Any) -> dict[str, Any]:
    return {"id": name, "type": "group", "targets": [f"o{i}" for i in ids], **more}


def test_a_printed_loop_goes_round_its_own_things_only() -> None:
    with pytest.raises(ValidationError):
        _sheet(_things(4), [_group([0, 1, 2, 3], size=2, given=[{"ids": ["o0", "o2"]}])])


def test_each_exchange_task_counts_its_own_coins() -> None:
    p = _sheet(
        _things(8),
        [_group([0, 1], "a", size=2, exchange="2p"), _group([6, 7], "b", size=2, exchange="2p")],
    )
    good = pc.solve(p)
    assert all(t.reason is None for t in pc.interpret(p, good).tasks)
    stamps = [e for e in good["events"] if e["type"] == "stamp"]
    one_short = {**good, "events": [e for e in good["events"] if e != stamps[0]]}
    assert [t.reason is None for t in pc.interpret(p, one_short).tasks] == [False, True]


def test_printed_and_coloured_groups_of_an_ink_mix() -> None:
    shapes = _things(4)
    colour = {"id": "c", "type": "colour", "targets": [o["id"] for o in shapes], "rule": "any"}
    group = _group([0, 1, 2, 3], mix={"red": 1, "green": 1}, given=[{"ids": ["o0", "o1"]}])
    p = _sheet(shapes, [group, colour])
    good = pc.solve(p)
    assert pc.interpret(p, good).tasks[0].reason is None
    fills = [{**e, "ink": "red"} if e.get("object") in ("o0", "o1") else e for e in good["events"]]
    assert pc.interpret(p, {**good, "events": fills}).tasks[0].reason == "wrong_group"


def test_printed_fills_are_grouped_by_the_solver() -> None:
    shapes = _things(2)
    shapes[0]["fill"], shapes[1]["fill"] = "red", "green"
    p = _sheet(shapes, [_group([0, 1], mix={"red": 1, "green": 1})])
    assert pc.interpret(p, pc.solve(p)).tasks[0].reason is None


def test_a_mix_with_no_group_to_make_is_not_done() -> None:
    p = _sheet(_things(5), [_group(list(range(5)), mix={"red": 1, "green": 4})])
    points = [[100, 300], [200, 300]]
    scrawl = {"seq": 1, "t": 0, "type": "stroke", "pointer": "pen", "ink": "black", "points": points}
    assert pc.interpret(p, {"kind": "canvas", "version": 1, "events": [scrawl]}).tasks[0].reason is not None


def test_a_frame_round_the_picture_does_not_turn_loops_into_colouring() -> None:
    shapes = _things(2)
    frame = {"id": "frame", "kind": "decor", "shape": [[0, 0], [900, 0], [900, 600], [0, 600]]}
    colour = {"id": "c", "type": "colour", "targets": ["o0", "o1"], "rule": "any"}
    p = _sheet([*shapes, frame], [colour, _group([0, 1], size=2)])
    assert pc.interpret(p, pc.solve(p)).tasks[1].reason is None


def test_new_key_defaults_are_left_out() -> None:
    gen = MirrorFoldGenerator()
    for task in ("half", "dots", "strip"):
        built = gen.generate(
            VerificationContext(), gen.ParamsModel.model_validate({"task": task}), EmptyModel(), Wording(),
            Step(label="s", scaffolding="independent"), random.Random(1),
        )  # fmt: skip
        assert not {"designs", "cells", "regions", "draw_axis"} & set(built.key["question"])
        assert all(not {"fills", "second_axis"} & set(i) for i in built.key["question"].get("items", []))
        assert gen.verify_round(built, built.key) == []


def test_given_loop_coins_of_two_tasks_have_their_own_ids() -> None:
    p = _sheet(
        _things(8),
        [
            _group([0, 1, 2, 3], "a", size=2, exchange="2p", given=[{"ids": ["o0", "o1"]}]),
            _group([4, 5, 6, 7], "b", size=2, exchange="2p", given=[{"ids": ["o6", "o7"]}]),
        ],
    )
    assert all(t.reason is None for t in pc.interpret(p, pc.solve(p)).tasks)


def test_a_sheet_with_coins_has_no_picking_task() -> None:
    pick = {"id": "s", "type": "select", "targets": ["o2"]}
    with pytest.raises(ValidationError, match="coins"):
        _sheet(_things(3), [_group([0, 1], size=2, exchange="2p"), pick])


def test_nothing_is_no_trap_where_nothing_is_asked() -> None:
    gen = EquationFromPictureGenerator()
    spec = {"structures": [{"kind": "equal", "groups": 2, "each": 5}], "require": {}}
    built = gen.generate(
        VerificationContext(), gen.ParamsModel.model_validate({"times": spec}), EmptyModel(), Wording(),
        Step(label="s", scaffolding="independent"), random.Random(1),
    )  # fmt: skip
    assert gen.sample_responses(built, built.key).traps == ()
