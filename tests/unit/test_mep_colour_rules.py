"""Colouring by rule (MEP spec colour-rules): several rules at once, matching and different groups, counts between
regions, "cross out any 12"."""

from __future__ import annotations

from typing import Any

import pytest

from strata_python import pen_canvas as surface


def square(k: int) -> list[list[float]]:
    x, y = 20 + (k % 8) * 120, 20 + (k // 8) * 120
    return [[x, y], [x + 80, y], [x + 80, y + 80], [x, y + 80]]


def things(n: int, **extra: Any) -> list[dict[str, Any]]:
    return [{"id": f"o{i}", "kind": "square", "shape": square(i), **extra} for i in range(n)]


def params(task: dict[str, Any], n: int = 12, regions: list[dict[str, Any]] | None = None) -> surface.CanvasParams:
    return surface.CanvasParams.model_validate(
        {
            "scene": {"objects": things(n), "regions": regions or []},
            "tools": ["pen", "fill"],
            "inks": ["red", "blue", "green", "yellow"],
            "tasks": [task],
        }
    )


def fills(colours: dict[str, str]) -> dict[str, Any]:
    events = [{"seq": i + 1, "t": i, "type": "fill", "object": o, "ink": c} for i, (o, c) in enumerate(colours.items())]
    return {"kind": "canvas", "version": 1, "events": events}


def paint(*inks: str) -> dict[str, Any]:
    return fills({f"o{i}": ink for i, ink in enumerate(inks) if ink})


def reason(p: surface.CanvasParams, response: dict[str, Any]) -> str | None:
    return surface.interpret(p, response).tasks[0].reason


def colour(rule: Any, n: int = 12, **extra: Any) -> surface.CanvasParams:
    return params({"id": "t", "type": "colour", "targets": [f"o{i}" for i in range(n)], "rule": rule, **extra}, n)


def solved(p: surface.CanvasParams) -> bool:
    return surface.accepts(p, surface.solve(p))


def test_houses_roofs_and_walls_each_have_their_own_comparison() -> None:
    roofs, walls = [f"o{i}" for i in range(6)], [f"o{i}" for i in range(6, 12)]
    p = colour(
        [
            {"compare": ["red", ">", "blue"], "among": roofs, "total": 6},
            {"compare": ["green", "<=", "yellow"], "among": walls, "total": 6},
        ]
    )
    assert surface.accepts(p, paint(*["red"] * 4, *["blue"] * 2, *["green"] * 3, *["yellow"] * 3))
    assert reason(p, paint(*["red"] * 4, *["blue"] * 2, *["green"] * 4, *["yellow"] * 2)) == "wrong_comparison"
    assert reason(p, paint(*["red"] * 4, "blue", "", *["green"] * 3, *["yellow"] * 3)) == "wrong_count"
    assert solved(p)


def test_same_animals_same_colour_in_any_colours() -> None:
    rule: dict[str, Any] = {"same": [["o0", "o1"], ["o2", "o3"]]}
    p = colour(rule, 4)
    assert surface.accepts(p, paint("red", "red", "red", "red"))
    assert surface.accepts(p, paint("blue", "blue", "green", "green"))
    assert reason(p, paint("blue", "red", "green", "green")) == "not_same"
    different = colour(rule | {"differ": True}, 4)
    assert reason(different, paint("red", "red", "red", "red")) == "not_same"
    assert surface.accepts(different, paint("red", "red", "blue", "blue"))
    assert solved(p)
    assert solved(different)


@pytest.mark.parametrize("unordered", [False, True])
def test_bracelets_all_different(unordered: bool) -> None:
    units = [["o0", "o1"], ["o2", "o3"], ["o4", "o5"]]
    p = colour({"distinct": {"units": units, "inks": ["red", "blue"], "unordered": unordered}}, 6)
    assert solved(p)
    assert surface.accepts(p, paint("red", "red", "blue", "blue", "red", "blue"))
    assert reason(p, paint("red", "red", "red", "red", "red", "blue")) == "not_distinct"
    assert reason(p, paint("red", "red", "blue", "blue", "red", "")) == "not_distinct"
    swapped = paint("red", "red", "blue", "red", "red", "blue")
    assert surface.accepts(p, swapped) is not unordered


def test_too_few_ways_is_refused() -> None:
    with pytest.raises(ValueError, match="not enough"):
        colour({"distinct": {"units": [["o0"], ["o1"], ["o2"]], "inks": ["red", "blue"]}}, 3)


def test_a_pair_of_gloves_each() -> None:
    p = colour({"perGroup": {"groups": [["o0", "o1"], ["o2", "o3"]], "each": {"green": 1, "red": 1}}}, 4)
    assert surface.accepts(p, paint("green", "red", "red", "green"))
    assert reason(p, paint("green", "green", "red", "red")) == "wrong_count"
    one = colour({"perGroup": {"groups": [["o0", "o1"], ["o2", "o3"]], "oneOf": ["green", "red"]}}, 4)
    assert surface.accepts(one, paint("green", "green", "red", "red"))
    assert not surface.accepts(one, paint("green", "red", "red", "red"))
    assert solved(p)
    assert solved(one)


def test_a_range_of_counts_optional_shapes_and_a_blank_answer() -> None:
    p = colour({"countRange": {"red": {"min": 0, "max": 2}}}, 4, allowBlank=True, optional=["o3"])
    assert surface.accepts(p, paint())
    assert surface.accepts(p, paint("red", "red", "", "blue"))  # o3 is optional, whatever its colour
    assert reason(p, paint("red", "red", "red")) == "wrong_count"
    assert reason(p, paint("blue")) == "wrong_ink"
    assert surface.stimulus(p)["allow_blank"] is True
    strict = colour({"counts": {"red": 0}}, 4)
    assert reason(strict, paint()) == "empty"


def test_labels_are_printed_and_the_stimulus_holds_no_rule() -> None:
    p = surface.CanvasParams.model_validate(
        {
            "scene": {"objects": [{**things(1)[0], "label": "7 + 5", "labelFrom": "box1"}]},
            "tools": ["fill"],
            "inks": ["red"],
            "tasks": [{"id": "t", "type": "colour", "targets": ["o0"], "rule": {"ids": {"o0": "red"}}}],
        }
    )
    stimulus = surface.stimulus(p)
    assert stimulus["scene"]["objects"][0]["label"] == "7 + 5"
    assert stimulus["scene"]["objects"][0]["labelFrom"] == "box1"
    assert "rule" not in repr(stimulus)


def test_cross_out_any_twelve() -> None:
    p = params({"id": "t", "type": "select", "targets": [f"o{i}" for i in range(16)], "count": 12, "mark": "cross"}, 16)

    def cross(n: int) -> dict[str, Any]:
        events = []
        for i in range(n):
            points = surface.mark_path([tuple(q) for q in square(15 - i)], "cross")
            drawn = [[x, y, k * 10] for k, (x, y) in enumerate(points)]
            events.append(
                {"seq": i + 1, "t": i * 3000, "type": "stroke", "pointer": "pen", "ink": "red", "points": drawn}
            )
        return {"kind": "canvas", "version": 1, "events": events}

    assert surface.stimulus(p)["tap_crosses"] is True
    assert surface.accepts(p, cross(12))
    assert reason(p, cross(11)) == "too_few"
    assert reason(p, cross(13)) == "too_many"
    assert solved(p)


def test_dots_that_compare_two_boxes() -> None:
    regions = [
        {"id": "left", "polygon": [[0, 300], [400, 300], [400, 600], [0, 600]]},
        {"id": "right", "polygon": [[500, 300], [900, 300], [900, 600], [500, 600]]},
    ]
    task = {"id": "t", "type": "place", "region": "left", "relate": [{"a": "left", "op": "<", "b": "right", "diff": 2}]}
    p = params(task, 1, regions)

    def dots(left: int, right: int) -> dict[str, Any]:
        at = [(50 + 60 * i, 400) for i in range(left)] + [(550 + 60 * i, 400) for i in range(right)]
        events = [
            {
                "seq": i + 1,
                "t": i * 3000,
                "type": "stroke",
                "pointer": "pen",
                "ink": "red",
                "points": [[x, y, 0], [x + 10, y, 10]],
            }
            for i, (x, y) in enumerate(at)
        ]
        return {"kind": "canvas", "version": 1, "events": events}

    assert surface.accepts(p, dots(1, 3))
    assert surface.accepts(p, dots(0, 2))
    assert reason(p, dots(3, 1)) == "wrong_comparison"
    assert reason(p, dots(1, 4)) == "wrong_comparison"
    assert reason(p, dots(0, 0)) == "empty"
    assert solved(p)


def test_a_point_that_needs_two_colours() -> None:
    regions = [{"id": "point", "polygon": [[0, 300], [400, 300], [400, 600], [0, 600]]}]
    p = params(
        {"id": "t", "type": "place", "region": "point", "inkAt": {"point": {"inks": ["red", "blue"], "all": True}}},
        1,
        regions,
    )
    assert solved(p)
    one = surface.solve(p)
    one["events"] = one["events"][:1]
    assert reason(p, one) == "wrong_ink"


def test_a_range_needing_more_than_there_is_is_refused() -> None:
    with pytest.raises(ValueError, match="count_range needs"):
        colour({"countRange": {"red": {"min": 5, "max": 6}}}, 4)


def test_a_target_outside_every_group_is_left_blank() -> None:
    p = colour({"same": [["o0", "o1"]]}, 3)
    assert surface.accepts(p, paint("red", "red"))
    assert reason(p, paint("red", "red", "blue")) == "coloured_extra"
    ignore = colour({"same": [["o0", "o1"]]}, 3, others="ignore")
    assert surface.accepts(ignore, paint("red", "red", "blue"))


def test_relations_across_many_regions_are_solved() -> None:
    regions = [
        {"id": f"r{i}", "polygon": [[i * 140, 300], [i * 140 + 120, 300], [i * 140 + 120, 600], [i * 140, 600]]}
        for i in range(7)
    ]
    relate = [{"a": f"r{i}", "op": "<", "b": f"r{i + 1}"} for i in range(6)]
    p = params({"id": "t", "type": "place", "region": "r0", "relate": relate}, 1, regions)
    assert solved(p)
