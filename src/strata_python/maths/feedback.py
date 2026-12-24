"""What to say and show once a picture question has been marked wrong (the MEP specs' "Feedback" sections).

`maths_feedback(kind, key, response, attempt)` gives `{message, item_statuses, highlight, demo}`, which a strata-react
board reads from its verdict: `item_statuses` marks which line, card, pair or side is right (never its value), and from
the second miss `demo` holds one correct item for the board to animate. The first miss never carries an answer. `key`
is the built round's stored key."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any, cast

from strata_python import pen_canvas as surface
from strata_python.exercises import Verdict
from strata_python.maths import arrange_pieces as arrange
from strata_python.maths import chance_lists as chance
from strata_python.maths import comparison_count as comparing
from strata_python.maths import diagram_entry as diagrams
from strata_python.maths import draw_cut as cutting
from strata_python.maths import interactions as small
from strata_python.maths import measure_compare as measure
from strata_python.maths import mirror_fold as mirror
from strata_python.maths import number_line_marking as numbers
from strata_python.maths import own_sort
from strata_python.maths import path_count as paths
from strata_python.maths import product_puzzles as products
from strata_python.maths import ruler as rulers
from strata_python.maths import shape_attributes as shapes
from strata_python.maths import spoken_answer as spoken
from strata_python.maths import value_entry as values
from strata_python.maths._mixed_scene import picked
from strata_python.maths._parts import Part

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
            hidden = min(line.asked) if line.asked else next((t for t in line.ticks if t not in line.labels), line.end)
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
                        if join.get("line") == p.line_id(i) or join.get("value") in line.positions
                    ),
                    0,
                )
                demo = {"line": line_index, "join": join}
    return _out(message, list(grade.items), demo=demo)


def _mixed_scene(
    q: comparing.ComparisonCountParams, nodes: list[str], response: Mapping[str, object], attempt: int
) -> Feedback:
    """Marks the things the learner tapped. The things to count are only named once the answer is right, and from the
    second miss one of them."""
    ids = [i for side in q.sides() for i in side] if q.ask.op == "compare" else list(q.flat_ids())
    wanted = dict(zip((o.id for o in q.objects), picked(q.objects, q.by, q.ask.where or {}, ids), strict=True))
    right = {f"o{n + 1}": wanted[ident] for n, ident in enumerate(nodes)}
    given = response.get("marks")
    raw = cast("list[object]", given) if isinstance(given, list) else []
    marks = [m for m in raw if isinstance(m, str) and m in right]
    # A list that does not line up with what was sent marks nothing.
    aligned = q.mark and marks and len(marks) == len(raw) == len(set(marks))
    statuses = [right[m] for m in marks] if aligned else None
    counted = [node for node, ok in right.items() if ok]
    if comparing.check_comparison_count(q, response).correct:
        return _out(_RIGHT, statuses, highlight=counted)
    one = next((node for node in counted if node not in marks), None)
    if not q.mark:
        message = "Look at the picture again and count carefully."
    elif statuses is None:
        message = "Touch each one as you count it."
    elif not all(statuses):
        message = "Look at each one you touched. Is it what was asked about?"
    elif one:
        message = "Look again. Have you touched each one you need?"
    else:
        message = "Count the ones you touched again, then check your answer."
    return _out(message, statuses, demo={"node": one} if q.mark and attempt >= 2 and one else None)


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


# What each reason is told: the specs' sentences. None of them says a length, a count or where anything goes.
_DRAWING = {
    "ruler": {
        "wrong_length": "Check where the 0 on your ruler is.",
        "wrong_difference": "Take your estimate from your measurement.",
        "unequal": "Are your parts the same size?",
        "wrong_parts": "Count the parts.",
        "not_straight": "Draw your line along the edge of the ruler.",
        "wrong_fraction": "How many equal parts is the line in? Colour that many.",
        "wrong_ink": "Check which colour to use.",
        "wrong_distance": "Measure how far apart they are.",
        "same_as_other": "Find a different way to put them.",
        "wrong_sentence": "Add all the sides.",
        "wrong_value": "Work this one out again.",
        "wrong_unit": "Check the unit.",
        "missing_unit": "What is it measured in?",
        "not_parallel": "Parallel lines stay the same distance apart all the way.",
        "wrong_gap": "Measure how far apart your lines are.",
        "wrong_direction": "Check which way to go.",
        "wrong_written": "Measure your line again and check what you wrote.",
        "open": "Join up your points.",
    },
    "draw_cut": {
        "open": "Your shape is not closed yet.",
        "crossing": "Lines must not cross.",
        "wrong_sides": "Count the sides.",
        "not_rectangle": "Check the corners and the sides.",
        "wrong_size": "Count the squares along each side.",
        "wrong_area": "Count the squares inside.",
        "repeated": "You have drawn this one already.",
        "moved_given": "Use the lines that are there.",
        "incomplete": "Cut right across the shape.",
        "not_straight": "Make each cut a straight line.",
        "too_many_cuts": "Use fewer cuts.",
        "wrong_parts": "Count the pieces.",
        "unequal": "Are these pieces the same size?",
        "wrong_shape": "Count the sides of each piece.",
        "wrong_shade": "Check which piece to colour.",
        "missing_edge": "Is there a side you have not coloured?",
        "wrong_ink": "Is this side straight or curved?",
        "same_ink_unequal": "Are sides of one colour the same length?",
        "split_equal": "Which sides are the same length?",
    },
    "arrange_pieces": {
        "not_joined": "These two do not touch along a whole side.",
        "repeated": "You made that shape already.",
        "gap": "There is still a space.",
        "overlap": "The pieces must not lie on top of each other.",
        "wrong_shape": "Is your big shape the same shape as the small one?",
        "ear_missing": "This rabbit needs another ear.",
        "wrong_sizes": "Count how many sizes of tile you used.",
        "wrong_ink": "One colour for each size.",
        "wrong_count": "Count your tiles of each colour.",
    },
    "mirror_fold": {
        "false_axis": "Fold it along that line in your head: do the colours match?",
        "missing_axis": "Is there another way to fold it?",
        "repeated": "You made this one already.",
        "not_symmetric": "Fold it in your head: do the colours match?",
        "no_axis": "Draw the mirror line.",
        "wrong_count": "Count again.",
        "wrong_piece": "Choose a piece that looks the same.",
        "not_mirrored": "Turn the piece over, as a mirror would.",
        "wrong_colour": "Check the colours on the other side.",
    },
}


def _drawing(kind: str, parts: list[Part] | None) -> Feedback:
    if parts is None:
        return _out("Try again.")
    failed = [(name, reason) for name, reason in parts if reason is not None]
    if not failed:
        return _out(_RIGHT, [True] * len(parts))
    reason = next((r for _, r in failed if r != "empty"), "empty")
    message = _DRAWING[kind].get(reason, "Look at this one again.")
    return _out(message, [r is None for _, r in parts], highlight=[name for name, _ in failed])


# No sentence says how many a list holds or what a value or unit should be.
_VALUES = {
    "not_a_value": "Write just the answer, with nothing else in the box.",
    "wrong_value": "Work this one out again.",
    "wrong_form": "Read how the question asks you to write it.",
    "missing_unit": "What is it measured in?",
    "wrong_unit": "Check the unit.",
    "incomplete": "There is more to do.",
    "extra": "One does not fit.",
}


def _value_entry(q: values.ValueEntryParams, response: Mapping[str, object]) -> Feedback:
    parts = values.value_entry_parts(q, response)
    if parts is None:
        return _out("Try again.")
    failed = [(name, reason) for name, reason in parts if reason is not None]
    if not failed:
        return _out(_RIGHT, [True] * len(parts))
    name, reason = failed[0]
    message = _VALUES[reason]
    if reason == "incomplete" and any(i.id == name and i.kind == "set" for i in q.items):
        message = "Some are missing."
    typed = response.get("items")
    rows = cast("list[object]", typed) if isinstance(typed, list) else []
    entry: Mapping[str, object] = next((e for e in map(_map, rows) if e.get("id") == name), _map(None))
    if reason == "not_a_value" and any(i.id == name and i.kind in ("number", "fraction", "quantity") for i in q.items):
        said = str(entry.get("text", entry.get("value", "")))
        if re.search(r"[0-9],[0-9]{3}(?![0-9])", said):
            message = "Leave out the commas."
        elif re.search(r"[0-9],[0-9]", said):
            message = "Use a point for a decimal, not a comma."
    return _out(message, [r is None for _, r in parts], highlight=[n for n, _ in failed])


def _diagram_entry(q: diagrams.DiagramEntryParams, response: Mapping[str, object]) -> Feedback:
    parts = diagrams.diagram_entry_parts(q, response)
    if parts is None:
        return _out("Try again.")
    failed = [name for name, reason in parts if reason is not None]
    if not failed:
        return _out(_RIGHT, [True] * len(parts))
    out = _out("Check this one.", [r is None for _, r in parts], highlight=failed)
    # Which box each status is: parts skip some boxes and add the pupil's own.
    out["items"] = [name for name, _ in parts]
    return out


_SMALL: dict[str, str] = {
    "wrong_number": "Listen again.",
    "wrong_mark": "Work out the left side again. Is that one true?",
    "not_corrected": "Change the sign or the number to put it right.",
    "still_false": "It is still not true.",
    "wrong_sum": "These cost more or less than the box says.",
    "overspend": "These cost more than the purse holds.",
    "addition_mismatch": "Your addition doesn't match your pictures.",
    "empty": "Have a go at every one.",
    "incomplete": "Fill every square.",
    "not_round": "Begin and end at the start.",
    "no_path": "There is no path between two of those places.",
    "missed_place": "You have not been to every place.",
    "wrong_length": "Add up the paths you walked again.",
    "too_long": "That walk is too long. Find a shorter one.",
}


def _interaction(kind: str, question: Mapping[str, object], response: Mapping[str, object]) -> Feedback:
    """The small interactions name the fault and which part has it, never the number asked for."""
    if kind == "heard_count":
        heard = small.HeardCountGenerator().judge(small.HeardCountParams.model_validate(question), response)
        return _out(_RIGHT if heard.correct else "Listen again.")
    if kind == "number_crossword":
        grid = small.CrosswordParams.model_validate(question)
        failed = small.CrosswordGenerator().failed(grid, response)
        if isinstance(failed, str):
            return _out(_SMALL.get(failed, "Look again."))
        if not failed:
            return _out(_RIGHT)
        first = failed[0]
        return _out(
            f"Look at the clue for {first.label} {first.dir}.", highlight=[f"{e.label} {e.dir}" for e in failed]
        )
    ids: list[str]
    faults: list[str | None]
    judged: Verdict
    if kind == "mark_correct":
        marked = small.MarkCorrectParams.model_validate(question)
        ids, faults = [s.id for s in marked.statements], small.MarkCorrectGenerator().faults(marked, response)
        judged = small.MarkCorrectGenerator().judge(marked, response)
    elif kind == "basket_additions":
        baskets = small.BasketParams.model_validate(question)
        ids, faults = [b.id for b in baskets.boxes], small.BasketGenerator().faults(baskets, response)
        judged = small.BasketGenerator().judge(baskets, response)
    else:
        route = small.RoundRouteParams.model_validate(question)
        ids, faults = [p.id for p in route.parts], small.RoundRouteGenerator().faults(route, response)
        judged = small.RoundRouteGenerator().judge(route, response)
    wrong = next((f for f in faults if f), None)
    if wrong is None:
        # A response the judge refuses as a whole (an unknown part, say) has no faulty part to name.
        return _out(_RIGHT if judged.correct else "Look again.")
    return _out(
        _SMALL.get(wrong, "Look again."),
        [f is None for f in faults],
        [i for i, f in zip(ids, faults, strict=True) if f],
    )


def _spoken(p: spoken.SpokenAnswerParams, answer: Mapping[str, object]) -> Feedback:
    """Each turn's status and hint. An `explain` turn is left out: only the judge that marked it knows its status."""
    every = spoken.mark_turns(p, answer)
    marks = [m for t, m in zip(p.turns, every, strict=True) if t.rubric.mode != "explain" or m.reason]
    wrong = next((m for m in marks if m.status in ("incorrect", "partial", "unsure")), None)
    if wrong:
        message = wrong.feedback
    elif any(t.closed and m.status == "unscored" for t, m in zip(p.turns, every, strict=True)):
        message = "There is another question to answer."
    else:
        message = _RIGHT if spoken.spoken_verdict(p, every).correct else "Thank you."
    out = _out(message)
    out["turns"] = [{"id": m.id, "status": m.status, "reason": m.reason, "feedback": m.feedback} for m in marks]
    return out


def maths_feedback(kind: str, key: Mapping[str, Any], response: object, attempt: int = 1) -> Feedback | None:
    """Feedback for a marked round of `kind` (`stimulus["kind"]`), or None for a kind that has none of its own."""
    answer = _map(response)
    if kind == "spoken_answer":
        return _spoken(spoken.SpokenAnswerParams.model_validate(key["params"]), answer)
    if kind == "value_entry":
        return _value_entry(values.ValueEntryParams.model_validate(key["question"]), answer)
    if kind == "diagram_entry":
        return _diagram_entry(diagrams.DiagramEntryParams.model_validate(key["question"]), answer)
    if kind == "ruler":
        return _drawing(kind, rulers.ruler_parts(rulers.RulerParams.model_validate(key["question"]), answer))
    if kind == "draw_cut":
        return _drawing(kind, cutting.draw_cut_parts(cutting.DrawCutParams.model_validate(key["question"]), answer))
    if kind == "arrange_pieces":
        q = arrange.ArrangePiecesParams.model_validate(key["question"])
        return _drawing(kind, arrange.arrange_pieces_parts(q, answer))
    if kind == "mirror_fold":
        found_parts = mirror.mirror_fold_parts(mirror.MirrorFoldParams.model_validate(key["question"]), answer)
        return None if found_parts is None else _drawing(kind, found_parts)
    if kind == "number_line_marking":
        return _number_line(numbers.NumberLineMarkingParams.model_validate(key["params"]), response, attempt)
    if kind == "comparison_count":
        counting = comparing.ComparisonCountParams.model_validate(key["question"])
        if not counting.objects or "nodes" not in key:
            return None
        return _mixed_scene(counting, cast("list[str]", key["nodes"]), answer, attempt)
    if kind == "measure_compare":
        return _measure(measure.MeasureCompareParams.model_validate(key["question"]), answer, attempt)
    if kind == "shape_attributes":
        return _shapes(shapes.ShapeAttributesParams.model_validate(key["question"]), answer)
    if kind == "path_count":
        return _path(paths.PathCountParams.model_validate(key["params"]), answer, attempt)
    if kind in ("heard_count", "mark_correct", "basket_additions", "number_crossword", "round_route"):
        return _interaction(kind, _map(key["question"]), answer)
    if kind == "chance_lists":
        found_chance = chance.chance_lists_feedback(chance.ChanceListsParams.model_validate(key["question"]), answer)
        return _out(_RIGHT) if found_chance is None else _out(found_chance[0], highlight=found_chance[1])
    if kind == "product_puzzles":
        puzzle = products.ProductPuzzleParams.model_validate(key["question"])
        broken = products.product_puzzle_feedback(puzzle, answer)
        return _out(_RIGHT) if broken is None else _out(broken[0], highlight=broken[1])
    if kind == "own_sort":
        message = own_sort.own_sort_feedback(own_sort.OwnSortParams.model_validate(key["question"]), answer)
        return _out(message or _RIGHT)
    if kind == "pen_canvas":
        found = surface.feedback(surface.CanvasParams.model_validate(key["canvas"]), response)
        return _out(found["message"], highlight=found["highlight"])
    return None
