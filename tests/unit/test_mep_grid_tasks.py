"""`grid_work` beyond digit grids and arrows: splits, drawn figures and copies, plotted points, lines, shading and
typed moves, mostly on the questions of the MEP grid-and-shapes spec."""

# ruff: noqa: S311
# Seeded on purpose: a round is repeatable.

from __future__ import annotations

import json
import random
from typing import Any

import pytest
from pydantic import ValidationError

from strata_python.maths._grid_marks import SplitSpec, split_parts
from strata_python.maths.grid_work import GridWorkGenerator, GridWorkParams, check_grid_work, example_grid_work
from strata_python.maths.value_entry import Art


def ask(task: str, spec: dict[str, Any] | None = None, **extra: Any) -> GridWorkParams:
    base: dict[str, Any] = {"task": task}
    if spec is not None:
        base |= {task: spec, "instruction": "Do it."}
    return GridWorkParams.model_validate(base | extra)


def ring(*points: tuple[float, float]) -> list[list[list[float]]]:
    return [[list(a), list(b)] for a, b in zip(points, [*points[1:], points[0]], strict=True)]


def box(x: int, y: int, w: int, h: int) -> list[list[list[float]]]:
    return ring((x, y), (x + w, y), (x + w, y + h), (x, y + h))


def figures(*items: dict[str, Any]) -> dict[str, Any]:
    return {"figures": list(items)}


LATTICE = {"cols": 24, "rows": 16}


def test_sums_and_products_over_typed_numbers_with_turns_and_colours() -> None:
    q = ask(
        "find",
        grid=[[400, 290, 350], [310, 260, 510], [None, 270, 930]],
        templates=[
            {"id": "s", "cells": [[0, 0], [1, 0]], "rule": {"sum": 690}, "colour": "red"},
            {"id": "p", "cells": [[0, 0], [1, 0]], "rule": {"product": 80600}, "colour": "blue"},
        ],
        orient="rotate",
        write="cells",
        colour=True,
    )
    good = example_grid_work(q)
    assert check_grid_work(q, good).correct
    first = good["placements"][0]
    for change, reason in (
        ({"colour": "blue"}, "wrong_colour"),
        ({"written": first["written"][::-1]}, "wrong_numbers"),
        ({"at": [0, 2]}, "outside_grid"),
    ):
        assert check_grid_work(q, {"placements": [first | change]}).reason == reason
    flat = ask("find", grid=["12", "34"], templates=[{"id": "a", "cells": [[0, 0], [1, 0]]}], total=3)
    turned = {"placements": [{"template": "a", "at": [0, 0], "turn": 1}]}
    assert check_grid_work(flat, turned).reason == "wrong_shape"
    with pytest.raises(ValidationError):
        ask("find", grid=["12"], templates=[{"id": "a", "cells": [[0, 0]], "rule": {}}])


def test_a_grid_splits_into_equal_connected_parts() -> None:
    q = ask(
        "split",
        {"grid": [[1, 3], [3, 1]], "parts": 2, "total": 4, "congruent": True},
        witness={"parts": [[[0, 0], [1, 0]], [[0, 1], [1, 1]]]},
    )
    assert check_grid_work(q, {"parts": [[[0, 0], [0, 1]], [[1, 0], [1, 1]]]}).correct
    for parts, reason in (
        ([[[0, 0], [1, 1]], [[1, 0], [0, 1]]], "not_one_shape"),
        ([[[0, 0], [1, 0]], [[1, 0], [1, 1]]], "overlap"),
        ([[[0, 0], [1, 0]], [[0, 1]]], "left_over"),
        ([[[0, 0], [1, 0], [0, 1], [1, 1]]], "wrong_parts"),
        ([[[0, 0]], [[1, 0], [0, 1], [1, 1]]], "wrong_total"),
    ):
        assert check_grid_work(q, {"parts": parts}).reason == reason
    assert "witness" not in json.dumps(GridWorkGenerator().stimulus(q, random.Random(1)))
    with pytest.raises(ValidationError):
        ask("split", {"grid": [[1, 2]], "parts": 2, "total": 9}, witness={"parts": []})


def measured(measure: dict[str, Any], witness: list[Any], **spec: Any) -> GridWorkParams:
    item = {"id": "a", "measure": measure} | spec.pop("item", {})
    figure = {"item": "a", "segments": witness}
    return ask("draw", {"lattice": LATTICE, "items": [item]} | spec, witness=figures(figure))


def judge(q: GridWorkParams, segments: list[Any], **extra: Any) -> str | None:
    return check_grid_work(q, figures({"item": "a", "segments": segments, **extra})).reason


def test_any_figure_with_the_stated_measures_passes() -> None:
    ell = ring((0, 0), (4, 0), (4, 1), (2, 1), (2, 3), (0, 3))
    q = measured({"area": 8, "perimeter": 14}, ell)
    assert judge(q, ell) is None
    assert judge(q, box(3, 3, 4, 2)) == "wrong_perimeter"
    assert judge(q, box(3, 3, 5, 2)) == "wrong_area"
    assert judge(q, ell[:-1]) == "open"
    least = measured({"area": 9, "perimeter_is": "min"}, box(0, 0, 3, 3))
    assert judge(least, box(5, 5, 3, 3)) is None
    assert judge(least, box(0, 0, 9, 1)) == "wrong_perimeter"
    table = measured({"class": "rectangle", "w": 4, "h": 2}, box(0, 0, 4, 2))
    assert judge(table, box(1, 1, 2, 4)) == "wrong_size"
    either = measured({"size": [3, 2]}, box(0, 0, 3, 2))
    assert judge(either, box(1, 1, 2, 3)) is None
    triangle = measured({"sides": 3, "right_angles": 1}, ring((0, 0), (3, 0), (0, 4)))
    assert judge(triangle, box(0, 0, 1, 1)) == "wrong_sides"


def test_isometric_and_half_unit_lattices() -> None:
    lattice = {"kind": "triangles", "cols": 10, "rows": 10}
    tri = ring((0, 0), (3, 0), (0, 3))
    q = measured({"perimeter": 9, "area": 9, "sides": 3}, tri, lattice=lattice)
    assert judge(q, ring((3, 3), (6, 3), (3, 6))) is None
    half = measured(
        {"perimeter": 3}, ring((0, 0), (1, 0), (1, 0.5), (0, 0.5)), lattice={"cols": 4, "rows": 4, "half": True}
    )
    assert judge(half, box(2, 2, 1, 1)) == "wrong_perimeter"


def test_a_line_is_marked_into_lengths() -> None:
    cut = [[[0, 0], [3, 0]], [[3, 0], [6, 0]], [[6, 0], [8, 0]]]
    q = measured({"open": {"segments": 3, "total": 8, "equal": 2}}, cut)
    assert judge(q, cut) is None
    assert judge(q, [[[0, 0], [4, 0]], [[4, 0], [8, 0]]]) == "wrong_parts"
    assert judge(q, [[[0, 0], [1, 0]], [[1, 0], [3, 0]], [[3, 0], [8, 0]]]) == "unequal"
    assert judge(q, [[[0, 0], [3, 0]], [[3, 0], [3, 3]], [[3, 3], [5, 3]]]) == "not_straight"


def test_cells_complete_a_whole_from_a_part_and_tile_it() -> None:
    domino = {"cells": [[0, 0], [1, 0]], "count": 3}
    item = {"id": "a", "given": {"cells": [[0, 0], [1, 0]]}, "measure": {"area": 6, "tile": domino}}
    spec = {"lattice": LATTICE, "items": [item], "use": "cells"}
    q = ask("draw", spec, witness=figures({"item": "a", "cells": [[2, 0], [3, 0], [4, 0], [5, 0]]}))

    def said(cells: list[list[int]]) -> str | None:
        return check_grid_work(q, figures({"item": "a", "cells": cells})).reason

    assert said([[0, 1], [1, 1], [0, 2], [1, 2]]) is None
    assert said([[2, 0], [3, 0], [4, 0]]) == "wrong_area"
    assert said([[2, 0], [3, 0], [5, 0], [6, 0]]) == "not_one_shape"
    assert said([[2, 0], [3, 0], [1, 1], [3, 1]]) == "not_tiled"
    assert said([]) == "empty"
    assert "area" not in json.dumps(GridWorkGenerator().stimulus(q, random.Random(1)))


def test_different_figures_boxes_and_printed_shapes() -> None:
    items = [
        {"id": k, "measure": {"class": "rectangle", "perimeter": 12}, "writes": [{"id": "s", "of": "area"}]}
        for k in "ab"
    ]

    def figure(k: str, w: int, h: int, x: int, area: int) -> dict[str, Any]:
        return {"item": k, "segments": box(x, 0, w, h), "writes": {"s": area}}

    witness = figures(figure("a", 5, 1, 0, 5), figure("b", 4, 2, 8, 8))
    q = ask("draw", {"lattice": LATTICE, "items": items, "distinct": 2, "exclude": [box(0, 0, 3, 3)]}, witness=witness)
    assert check_grid_work(q, witness).correct
    turned = figures(figure("a", 5, 1, 0, 5), figure("b", 1, 5, 8, 5))
    assert check_grid_work(q, turned).reason == "repeated"
    printed = figures(figure("a", 3, 3, 0, 9), figure("b", 4, 2, 8, 8))
    assert check_grid_work(q, printed).reason == "printed_shape"
    assert check_grid_work(q, figures(figure("a", 5, 1, 0, 6), figure("b", 4, 2, 8, 8))).reason == "wrong_number"


def test_every_rectangle_of_a_printed_figure() -> None:
    printed = [*box(0, 0, 4, 2), [[2, 0], [2, 2]]]
    items = [{"id": k, "context": printed, "measure": {"class": "rectangle", "on_context": True}} for k in "abc"]
    found = [box(0, 0, 2, 2), box(2, 0, 2, 2), box(0, 0, 4, 2)]
    witness = figures(*({"item": k, "segments": s} for k, s in zip("abc", found, strict=True)))
    q = ask("draw", {"lattice": LATTICE, "items": items, "distinct": 3, "distinct_by": "place"}, witness=witness)
    again = figures(*({"item": k, "segments": s} for k, s in zip("abc", [found[0], found[0], found[2]], strict=True)))
    assert check_grid_work(q, again).reason == "repeated"
    off = figures({"item": "a", "segments": box(0, 0, 3, 2)})
    assert check_grid_work(q, off).reason == "off_lines"


def test_copies_are_enlarged_anywhere_but_not_turned() -> None:
    shape = [[[0, 0], [2, 0]], [[0, 0], [0, 1]]]
    q = ask("draw", {"lattice": LATTICE, "items": [{"id": "a", "original": shape, "scale": ["2", "3"]}]})
    good = [[[5, 4], [7, 4]], [[7, 4], [9, 4]], [[5, 4], [5, 7]]]
    assert judge(q, good) is None
    for wrong in (shape, [[[0, 0], [4, 0]], [[0, 0], [0, 2]]], [[[0, 0], [0, 4]], [[0, 0], [3, 0]]], good[1:]):
        assert judge(q, wrong) == "wrong_shape"
    shown = GridWorkGenerator().stimulus(q, random.Random(1))
    assert shown["items"][0]["original"]
    assert "scale" not in json.dumps(shown)
    view = {"lattice": LATTICE, "items": [{"id": "a", "target": box(0, 0, 2, 3), "exact": True}]}
    assert judge(ask("draw", view), box(1, 0, 2, 3)) == "wrong_shape"


def test_a_shape_is_cut_into_rectangles_and_triangles_with_areas() -> None:
    item = {"id": "a", "cuts": True, "given": {"segments": ring((0, 0), (4, 0), (4, 2), (6, 4), (0, 4))}}
    cut = [[[0, 2], [4, 2]]]

    def answer(segments: list[Any], *areas: tuple[float, float, int]) -> dict[str, Any]:
        notes = [{"at": [x, y], "value": v} for x, y, v in areas]
        return figures({"item": "a", "segments": segments, "areas": notes})

    whole = [[[0, 2], [4, 2]], [[4, 2], [4, 4]]]
    good = answer(whole, (1, 1, 8), (1, 3, 8), (4.5, 3.5, 2))
    q = ask("draw", {"lattice": LATTICE, "items": [item]}, witness=good)
    assert check_grid_work(q, good).correct
    for bad, reason in (
        (answer(cut, (1, 1, 8), (1, 3, 10)), "wrong_shape"),
        (answer(whole, (1, 1, 8), (1, 3, 8)), "missing_area"),
        (answer(whole, (1, 1, 8), (1, 3, 9), (4.5, 3.5, 2)), "wrong_area"),
        (answer([[[0, 2], [2, 2]]], (1, 1, 8)), "incomplete"),
        (answer([], (1, 1, 8)), "empty"),
        (answer([[[4, 0], [6, 4]]]), "outside"),
    ):
        assert check_grid_work(q, bad).reason == reason


def test_points_are_joined_reflected_and_filled() -> None:
    q = ask(
        "plot",
        {
            "lattice": LATTICE,
            "points": [[2, 1], [4, 1], [3, 3]],
            "join": ring((2, 1), (4, 1), (3, 3)),
            "mirror": [[6, 0], [6, 1]],
            "fills": [{"colour": "red", "polygon": [[2, 1], [4, 1], [3, 3]]}],
        },
    )
    good = example_grid_work(q)
    assert check_grid_work(q, good).correct
    assert [10, 1] in good["points"]
    assert check_grid_work(q, good | {"points": good["points"][:-1]}).reason == "missing_points"
    assert check_grid_work(q, good | {"points": [*good["points"], [0, 0]]}).reason == "extra_points"
    assert check_grid_work(q, good | {"segments": good["segments"][:-1]}).reason == "wrong_lines"
    assert check_grid_work(q, good | {"fills": [{"at": [3, 2], "colour": "blue"}]}).reason == "wrong_colour"
    stimulus = GridWorkGenerator().stimulus(q, random.Random(1))
    assert not {"points", "join", "fills", "locus"} & set(stimulus)
    assert "[10, 1]" not in json.dumps(stimulus)


@pytest.mark.parametrize(
    ("locus", "count"),
    [
        ({"from": [5, 5], "distance": 1}, 4),
        ({"from": [2, 2], "end": [5, 2], "distance": 1}, 10),
        ({"from": [0, 2], "end": [1, 2], "line": True, "distance": 2}, 18),
    ],
)
def test_loci_are_the_grid_points_at_the_distance(locus: dict[str, Any], count: int) -> None:
    q = ask("plot", {"lattice": {"cols": 8, "rows": 8}, "locus": locus})
    assert len(example_grid_work(q)["points"]) == count


def test_lines_are_marked_drawn_and_joined() -> None:
    e = {"id": "e", "a": [0, 0], "b": [10, 0]}
    drawn = {
        "mode": "draw",
        "lattice": LATTICE,
        "shown": [e],
        "labels": ["f", "g"],
        "relations": [
            {"a": "f", "b": "e", "kind": "parallel", "distance": 2},
            {"a": "g", "b": "e", "kind": "perpendicular"},
        ],
    }
    good = {"segments": [{"label": "f", "a": [1, 2], "b": [6, 2]}, {"label": "g", "a": [8, 1], "b": [8, 5]}]}
    q = ask("lines", drawn, witness=good)
    assert check_grid_work(q, good).correct
    far = {"segments": [{"label": "f", "a": [1, 3], "b": [6, 3]}, good["segments"][1]]}
    assert check_grid_work(q, far).reason == "wrong_distance"
    slant = {"segments": [good["segments"][0], {"label": "g", "a": [8, 1], "b": [9, 5]}]}
    assert check_grid_work(q, slant).reason == "not_perpendicular"

    dots = [[0, 0], [4, 0], [1, 2], [3, 2], [0, 2], [4, 2]]
    join = {
        "mode": "join",
        "lattice": LATTICE,
        "dots": dots,
        "quads": [{"id": "a", "parallel": 1, "perpendicular": True}],
    }
    trapezium = {"quads": {"a": [[0, 0], [4, 0], [3, 2], [0, 2]]}}
    q = ask("lines", join, witness=trapezium)
    for points, reason in (
        ([[0, 0], [4, 0], [3, 2], [1, 2]], "no_right_angle"),
        ([[0, 0], [4, 0], [4, 2], [0, 2]], "wrong_parallel"),
        ([[0, 0], [3, 2], [4, 0], [0, 2]], "not_quadrilateral"),
    ):
        assert check_grid_work(q, {"quads": {"a": points}}).reason == reason

    mark = ask("lines", {"mode": "mark", "lattice": LATTICE, "shown": [e, {"id": "f", "a": [0, 1], "b": [3, 1]}]})
    assert check_grid_work(mark, {"parallel": [["f", "e"]]}).correct
    assert check_grid_work(mark, {"parallel": [], "perpendicular": [["e", "f"]]}).correct is False


def test_a_share_is_shaded_in_any_pieces() -> None:
    outline = [[0, 0], [500, 0], [500, 200], [0, 200]]

    def piece(x: float, w: float, y: float = 0, h: float = 200) -> dict[str, Any]:
        return {"shaded": [{"item": "a", "polygons": [[[x, y], [x + w, y], [x + w, y + h], [x, y + h]]]}]}

    q = ask("shade", {"items": [{"id": "a", "outline": outline, "share": "3/5"}]}, witness=piece(0, 300))
    assert check_grid_work(q, piece(200, 300)).correct
    assert check_grid_work(q, piece(0, 500, 0, 120)).correct
    assert check_grid_work(q, piece(0, 200)).reason == "wrong_share"
    assert check_grid_work(q, piece(300, 300)).reason == "outside"
    assert check_grid_work(q, {"shaded": []}).reason == "empty"
    assert "3/5" not in json.dumps(GridWorkGenerator().stimulus(q, random.Random(1)))


def test_own_diagrams_of_a_sum_and_a_difference() -> None:
    units = [[[0, 0], [1, 0], [2, 0], [3, 0]], [[0, 2], [1, 2], [2, 2], [3, 2]]]
    fills = {"0": [[0, 0], [1, 0], [2, 0]], "1": [[0, 2], [1, 2], [2, 2]]}
    good = {"units": units, "fills": fills}
    q = ask("terms", {"lattice": LATTICE, "terms": ["3/4", "3/4"]}, witness=good)
    assert check_grid_work(q, good | {"units": [units[0], units[1][:3]]}).reason == "unequal_units"
    assert check_grid_work(q, good | {"fills": {"0": fills["0"], "1": fills["1"][:2]}}).reason == "wrong_count"
    taken = {"units": units[:1], "fills": {"0": fills["0"]}, "crossed": [[0, 0]]}
    d = ask("terms", {"lattice": LATTICE, "terms": ["3/4", "1/4"], "subtract": True}, witness=taken)
    assert check_grid_work(d, taken | {"crossed": []}).reason == "not_crossed"


def test_moves_are_typed_for_a_shown_shape_or_an_own_drawing() -> None:
    q = ask("path", steps=["E", "E", "N"], start=[0, 3], write=True, boxes=[{"id": "p", "answer": "6"}])
    good = example_grid_work(q)
    assert good["moves"] == [{"way": "E", "n": 2}, {"way": "N", "n": 1}]
    split = [{"way": "R", "n": 1}, {"way": "r", "n": 1}, {"way": "U", "n": 1}]
    assert check_grid_work(q, {"moves": split, "values": {"p": "6"}}).correct
    assert check_grid_work(q, good | {"values": {"p": 7}}).reason == "wrong_number"
    assert check_grid_work(q, good | {"moves": [{"way": "W", "n": 2}]}).reason == "wrong_step"
    shown = GridWorkGenerator().stimulus(q, random.Random(1))
    assert shown["shape"]
    assert "steps" not in shown
    assert "start" not in shown
    own = ask("path", write=True, own=True)
    good = example_grid_work(own)
    assert check_grid_work(own, good).correct
    assert check_grid_work(own, good | {"moves": good["moves"][:-1]}).reason == "too_few"
    straight = {"points": [[0, 0], [2, 0]], "moves": [{"way": "R", "n": 2}]}
    assert check_grid_work(own, straight).reason == "too_few"


def test_labelled_squares_are_typed_either_way_round_with_choices() -> None:
    q = ask(
        "pieces",
        cols=2,
        rows=2,
        col_labels=["1", "2"],
        row_labels=["a", "b"],
        pieces=[{"id": "p", "art": "ear", "answer": "B1"}],
        choices=[{"id": "c", "options": ["yes", "no"], "answer": ["no"]}],
    )
    for typed in ("2a", "a2", "A 2"):
        assert check_grid_work(q, {"pieces": {"p": typed}, "values": {"c": "no"}}).correct
    assert check_grid_work(q, {"pieces": {"p": "1a"}, "values": {"c": "no"}}).reason == "wrong_place"
    assert check_grid_work(q, {"pieces": {"p": "2a"}, "values": {"c": "yes"}}).reason == "wrong_choice"


@pytest.mark.parametrize("task", ["split", "draw", "plot", "lines", "shade", "terms"])
def test_made_questions_are_answerable_and_hostile_input_is_refused(task: str) -> None:
    gen = GridWorkGenerator()
    hostile: list[Any] = [None, True, 1.5, "x", [None], [[1]], [{"item": "a", "segments": [[[1e999, 0], [0, 0]]]}], {}]
    for seed in range(5):
        q = gen.question(gen.params_model.model_validate({"task": task}), random.Random(seed))
        assert gen.judge(q, gen.example(q)).correct
        for key in ("parts", "figures", "points", "segments", "fills", "parallel", "shaded", "units", "crossed"):
            for value in hostile:
                assert not gen.judge(q, {key: value}).correct


def test_a_lattice_figure_is_art_for_value_entry() -> None:
    figure = {"lattice": {"cols": 4, "rows": 4}, "polygons": [{"points": [[0, 0], [2, 0], [2, 2]], "fill": "grey"}]}
    shown = Art.model_validate({"figure": figure, "alt": "A shape on squared paper"}).shown()
    assert shown["figure"]["polygons"][0]["fill"] == "grey"
    with pytest.raises(ValidationError):
        Art.model_validate({"figure": figure, "picture": "x", "alt": "both"})


def test_an_extreme_perimeter_needs_its_area_and_no_right_angles_is_a_property() -> None:
    with pytest.raises(ValidationError, match="needs an `area`"):
        measured({"perimeter_is": "min"}, box(0, 0, 3, 3))
    holed = [(c, r) for c in range(3) for r in range(3) if (c, r) != (1, 1)]
    item = {"id": "a", "measure": {"area": 8, "right_angles": 0}}
    spec = {"lattice": LATTICE, "items": [item], "use": "either"}
    q = ask("draw", spec, witness=figures({"item": "a", "segments": ring((0, 0), (4, 0), (6, 2), (2, 2))}))
    assert check_grid_work(q, figures({"item": "a", "cells": [list(c) for c in holed]})).reason == "crossing"


def test_a_cut_across_a_notch_is_outside() -> None:
    notched = ring((0, 0), (14, 0), (14, 4), (4, 4), (4, 1), (2, 1), (2, 4), (0, 4))
    item = {"id": "a", "cuts": True, "given": {"segments": notched}}
    areas = [{"at": [7, 0.5], "value": 0}]
    spec = {"lattice": LATTICE, "items": [item]}
    witness = figures(
        {
            "item": "a",
            "segments": [[[2, 0], [2, 1]], [[4, 0], [4, 1]]],
            "areas": [{"at": [1, 2], "value": 8}, {"at": [3, 0], "value": 2}, {"at": [8, 2], "value": 40}],
        }
    )
    q = ask("draw", spec, witness=witness)
    across = figures({"item": "a", "segments": [[[0, 2], [14, 2]]], "areas": areas})
    assert check_grid_work(q, across).reason == "outside"


def test_a_locus_on_half_dots_includes_them() -> None:
    q = ask("plot", {"lattice": {"cols": 4, "rows": 4, "half": True}, "locus": {"from": [2, 2], "distance": 2.5}})
    assert [0.5, 0] in example_grid_work(q)["points"]


def test_the_odd_part_out_is_the_one_named() -> None:
    grid = {"grid": [[1] * 7], "parts": 3, "congruent": True}
    spec3 = SplitSpec.model_validate(grid)
    first_odd = [[[0, 0]], [[1, 0], [2, 0], [3, 0]], [[4, 0], [5, 0], [6, 0]]]
    assert split_parts(spec3, {"parts": first_odd}) == [("part1", "wrong_shape"), ("part2", None), ("part3", None)]
