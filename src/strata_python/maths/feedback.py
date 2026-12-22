"""What to say and show once a picture question has been marked wrong (the MEP specs' "Feedback" sections).

`maths_feedback(kind, key, response, attempt)` gives `{message, item_statuses, highlight, demo}`, which a strata-react
board reads from its verdict: `item_statuses` marks which line, card, pair or side is right (never its value), and from
the second miss `demo` holds one correct item for the board to animate. The first miss never carries an answer. `key`
is the built round's stored key."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, cast

from strata_python import pen_canvas as surface
from strata_python.maths import measure_compare as measure
from strata_python.maths import number_line_marking as numbers
from strata_python.maths import path_count as paths
from strata_python.maths import shape_attributes as shapes

__all__ = ["maths_feedback"]

Feedback = dict[str, Any]
_RIGHT = "Well done."


def _out(
    message: str, items: list[bool] | None = None, highlight: list[str] | None = None, demo: object = None
) -> Feedback:
    out: Feedback = {"message": message, "highlight": highlight or []}
    if items is not None:
        out["item_statuses"] = ["correct" if ok else "wrong" for ok in items]
    if demo is not None:
        out["demo"] = demo
    return out


def _map(value: object) -> Mapping[str, object]:
    return cast("Mapping[str, object]", value) if isinstance(value, Mapping) else {}


def _number_line(p: numbers.NumberLineMarkingParams, response: object, attempt: int) -> Feedback:
    grade = numbers.grade_number_line(p, response)
    if grade.verdict.correct:
        return _out(_RIGHT, list(grade.items))
    message = {
        "mark": "Count the steps from 0.",
        "label": "Count on from the number you know.",
        "colour": "Which numbers go with each colour?",
        "join-point": "Work out each card, then count along the line.",
        "join-line": "Check each card against every line.",
        "jumps": "Each jump must be the same size.",
        "join-pairs": "Count along from one number of each pair.",
        "steps": "Count the steps one at a time.",
    }.get(cast("str", p.task), "Look again.")
    if p.task == "colour" and {"green", "red"} <= set(p.colours):
        message = "Which numbers are even?"
    if p.task == "jumps" and any(j is not None and j.sizes for j in p.jumps):
        message = "Make each jump in turn, starting where the last one landed."
    demo: dict[str, Any] | None = None
    wrong = next((i for i, ok in enumerate(grade.items) if not ok), None)
    # A pair or a walker is the whole answer to its part, so neither is demonstrated.
    if attempt >= 2 and wrong is not None and p.task not in ("join-pairs", "steps"):
        good = numbers.example_response(p)
        if p.task == "mark":
            demo = {"line": wrong, "marks": good["marks"][wrong][:1]}
        elif p.task == "label":
            line = p.lines[wrong]
            hidden = min(line.ask) if line.ask else next((t for t in line.ticks if t not in line.labels), line.end)
            demo = {"line": wrong, "labels": {str(hidden): hidden}}
        elif p.task == "colour":
            row = cast("dict[str, str]", good["colours"][wrong])
            demo = {"line": wrong, "colours": dict(list(row.items())[:1])}
        elif p.task == "jumps":
            demo = {"line": wrong, "jumps": good["jumps"][wrong]}
        else:
            card = p.cards[wrong]
            join = next((j for j in good["joins"] if j["card"] == card.id), None)
            if join is not None:
                line_index = next(
                    (
                        i
                        for i, line in enumerate(p.lines)
                        if join.get("line") == p.line_id(i) or join.get("value") in line.ticks
                    ),
                    0,
                )
                demo = {"line": line_index, "join": join}
    return _out(message, list(grade.items), demo=demo)


def _measure(q: measure.MeasureCompareParams, response: Mapping[str, object], attempt: int) -> Feedback:
    del attempt  # the board's demonstration is drawn from the question; no value is ever sent
    verdict = measure.check_measure_compare(q, response)
    if verdict.correct:
        return _out(_RIGHT)
    items: list[bool] | None = None
    if q.task == "order" and q.direction != "rank_tallest_1":
        size = {i.id: i.magnitude for i in q.items}
        down = q.direction == "longer_to_shorter"
        raw = response.get("pairs")

        def arrow(pair: object) -> bool:
            ends = cast("list[object]", pair) if isinstance(pair, list) else []
            if len(ends) != 2:
                return False
            a, b = ends
            if not isinstance(a, str) or not isinstance(b, str) or a not in size or b not in size or a == b:
                return False
            return (size[a] > size[b]) == down

        items = [arrow(p) for p in cast("list[object]", raw)] if isinstance(raw, list) else []
    elif q.task == "measure" and not q.total_only:
        got = _map(response.get("lengths"))
        items = [
            isinstance(v := got.get(s.id), (int, float)) and abs(v - s.cm) <= q.tolerance + 1e-9 for s in q.segments
        ]
    message = {
        "order": "Line two up from one end and look again.",
        "measure": "Put 0 at the start of the line.",
        "locate": "Start at 0 and count along.",
        "cuts": "Count along one piece at a time. Count the cuts, not the pieces.",
        "strip": "Count the cells one at a time.",
        "match_tool": "Which of these tells you how long, heavy or hot?",
        "level": "Count the marks one at a time.",
        "steps": "Count the steps one at a time.",
    }[q.task]
    if verdict.reason in ("not_taller", "not_drawn"):
        message = "Make your drawing taller."
    return _out(message, items)


def _shapes(q: shapes.ShapeAttributesParams, response: Mapping[str, object]) -> Feedback:
    verdict = shapes.check_shape_attributes(q, response)
    if verdict.correct:
        return _out(_RIGHT)
    message = {
        "count_sides": "Trace each side with a finger and count. Mark the corner you started on.",
        "colour_by_class": "Trace each side with a finger and count.",
        "count_sticks": "Count the sticks in each picture one at a time.",
        "mirror": "Fold the picture along the line. Do the two halves cover each other?",
        "symmetry": "Fold along your line. Do the two halves cover each other?",
        "match_name": "Count the sides and look at the corners.",
        "differs": "Look at the shape, the way round and the size.",
        "layer_count": "Count only the cubes touching the floor.",
        "construct": "Look at what was asked for, one part at a time.",
    }[q.task]
    return _out(message)


def _path(p: paths.PathCountParams, response: Mapping[str, object], attempt: int) -> Feedback:
    verdict = paths.check_path_count(p, response)
    if verdict.correct:
        return _out(_RIGHT)
    message = {
        "extreme": "Pull both ways straight and put them side by side.",
        "compare": "Pull both ways straight and put them side by side.",
        "reach": "Follow each road with your finger.",
        "crossings": "Walk the way and count each crossing.",
        "rank": "Walk to each place and count how far.",
        "all-routes": "Try turning in a different place each time.",
        "sum-route": "Walk your way and add each number.",
        "exits": "Follow one path with your finger. Go straight on where paths cross.",
    }[p.task]
    if verdict.reason == "duplicate_route":
        message = "You drew that one already."
    demo: dict[str, Any] | None = None
    if attempt >= 2 and p.task in ("crossings", "sum-route"):
        demo = {"path": paths.all_routes(p, limit=1)[0]}
    return _out(message, demo=demo)


def maths_feedback(kind: str, key: Mapping[str, Any], response: object, attempt: int = 1) -> Feedback | None:
    """Feedback for a marked round of `kind` (`stimulus["kind"]`), or None for a kind that has none of its own."""
    answer = _map(response)
    if kind == "number_line_marking":
        return _number_line(numbers.NumberLineMarkingParams.model_validate(key["params"]), response, attempt)
    if kind == "measure_compare":
        return _measure(measure.MeasureCompareParams.model_validate(key["question"]), answer, attempt)
    if kind == "shape_attributes":
        return _shapes(shapes.ShapeAttributesParams.model_validate(key["question"]), answer)
    if kind == "path_count":
        return _path(paths.PathCountParams.model_validate(key["params"]), answer, attempt)
    if kind == "pen_canvas":
        found = surface.feedback(surface.CanvasParams.model_validate(key["canvas"]), response)
        return _out(found["message"], highlight=found["highlight"])
    return None
