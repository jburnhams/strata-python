"""`strata.maths.ruler@1` (MEP ruler spec): estimate and measure lines, measure sides and write the perimeter, draw a
line of a given length and tick its parts, ink a share of a line, and place things a distance apart. Authored questions
also measure a figure and convert it, draw several stated lines and mark points (`_ruler_measure`).

Lengths are scene centimetres (`units_per_cm`). The true lengths are worked out here and never sent to the browser."""

from __future__ import annotations

import itertools
import math
import random
import re
from collections.abc import Mapping, Sequence
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, model_validator

from strata_python.exercises import Verdict
from strata_python.maths import _marks as marks
from strata_python.maths import _ruler_measure as measuring
from strata_python.maths._geometry import Point, segment_distance
from strata_python.maths._parts import Part, verdict
from strata_python.maths._picture_family import BAD, PictureFamily
from strata_python.maths._ruler_measure import Box, DrawLine, Figure, GivenPoint, Mark, Measure
from strata_python.templates.pool import PooledParams

__all__ = ["RulerGenerator", "RulerParams", "check_ruler", "example_ruler", "ruler_parts"]

Task = Literal["estimate_measure", "perimeter", "draw", "ink_part", "place", "measure", "mark"]
Ink = Literal["red", "blue", "green", "yellow", "brown", "black", "pink", "violet"]
_NEAR = 0.3  # centimetres: a tick on a line, a join, a bend
_ROW = 150.0  # between the rows of a place task


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class Line(_Frozen):
    id: str = Field(pattern=r"^[a-z0-9-]{1,20}$")
    a: Point
    b: Point


class Shape(_Frozen):
    id: str = Field(pattern=r"^[a-z0-9-]{1,20}$")
    w: int = Field(ge=1, le=15)
    h: int = Field(ge=1, le=15)
    at: Point  # top left, before turning about it
    turn: float = Field(default=0, ge=-180, le=180)
    boxes: tuple[Literal[1, 2, 3, 4], ...] = Field(default=(), max_length=4)  # sides with a box; none given: all


class Link(_Frozen):
    object: str = Field(pattern=r"^[a-z0-9-]{1,20}$")
    start: str = Field(alias="from", pattern=r"^[a-z0-9-]{1,20}$")
    cm: int = Field(ge=1, le=20)


class Place(_Frozen):
    lines: int = Field(default=2, ge=1, le=4)
    origin: Point
    chain: tuple[Link, ...] = Field(min_length=1, max_length=4)
    ask: tuple[Literal["nearest", "furthest"], ...] = Field(default=(), max_length=2)
    name: str = Field(default="Ant", max_length=20)  # what stands at the origin; `from` uses it in lower case


class Fraction_(_Frozen):
    n: int = Field(ge=1, le=10)
    d: int = Field(ge=1, le=10)


class RulerParams(_Frozen):
    """One stated question."""

    task: Task
    units_per_cm: float = Field(default=50.0, ge=20, le=100)
    lines: tuple[Line, ...] = Field(default=(), max_length=6)
    shapes: tuple[Shape, ...] = Field(default=(), max_length=4)
    length_cm: int | None = Field(default=None, ge=1, le=20)
    segment_cm: int | None = Field(default=None, ge=1, le=10)
    parts: int | None = Field(default=None, ge=2, le=10)
    part_box: bool | None = None  # default: a task with `parts` asks for the length of one
    fraction: Fraction_ | None = None
    ink: Ink | None = None
    place: Place | None = None
    tolerance_cm: float = Field(default=0.5, gt=0, le=1)
    prompt: str | None = Field(default=None, min_length=1, max_length=600)  # replaces the task's own words
    figure: Figure = Figure()
    measures: tuple[Measure, ...] = Field(default=(), max_length=40)
    boxes: tuple[Box, ...] = Field(default=(), max_length=80)
    draw: tuple[DrawLine, ...] = Field(default=(), max_length=4)
    distinct: bool = False  # the `draw` lines all differ
    points: tuple[GivenPoint, ...] = Field(default=(), max_length=12)
    marks: tuple[Mark, ...] = Field(default=(), max_length=12)
    join: tuple[tuple[str, str], ...] = Field(default=(), max_length=12)

    def _authored(self) -> None:
        for group in (self.measures, self.boxes, self.draw, (*self.points, *self.marks), self.figure.paths):
            if len({x.id for x in group}) != len(group):
                raise ValueError("ids are used once")
        if self.prompt is None:
            raise ValueError("an authored question says what to do")
        measuring.check_boxes(self.boxes, self.measures, self.units_per_cm)
        if self.task == "measure" and not self.boxes:
            raise ValueError("measure needs boxes")
        for n, line in enumerate(self.draw):
            if line.of is not None and line.of not in [x.id for x in self.draw[:n]]:
                raise ValueError("a line is drawn from an earlier line")
            if line.parallel_mm is not None and (line.parts or line.ticks_mm or line.fills or line.written):
                raise ValueError("a parallel pair takes no ticks, fills or written length")
        if self.task == "mark":
            known = {p.id for p in self.points}
            paths = {p.id for p in self.figure.paths}
            if not self.marks or not self.points:
                raise ValueError("mark needs points and marks")
            for m in self.marks:
                if m.start not in known or (m.along and m.along not in paths) or not (m.label or m.along):
                    raise ValueError("a mark starts at a known point, and is stamped or on a path")
                known.add(m.id)
            if any(a not in known or b not in known for a, b in self.join):
                raise ValueError("join known points")

    @model_validator(mode="after")
    def _check(self) -> RulerParams:
        ids = [x.id for x in (*self.lines, *self.shapes)]
        if len(ids) != len(set(ids)):
            raise ValueError("lines and shapes need their own ids")
        if self.task in ("estimate_measure", "ink_part"):
            if not self.lines or any(_cm(self, x) < 1 or not _on_sheet((x.a, x.b)) for x in self.lines):
                raise ValueError("lines are at least 1 cm and on the sheet")
            if self.task == "ink_part" and (
                self.fraction is None or self.ink is None or self.fraction.n > self.fraction.d
            ):
                raise ValueError("ink_part needs a fraction of at most 1 and an ink")
        elif self.task == "perimeter":
            if not self.shapes or any(not _on_sheet(_outline(self, s)) for s in self.shapes):
                raise ValueError("perimeter needs shapes on the sheet")
        elif self.task in ("measure", "mark") or (self.task == "draw" and self.draw):
            self._authored()
        elif self.task == "draw":
            if self.length_cm is None or self.length_cm * self.units_per_cm > 960:
                raise ValueError("draw needs a length that fits the sheet")
            if self.parts is not None and self.segment_cm is not None:
                raise ValueError("give parts or segment_cm, not both")
            if self.segment_cm is not None and self.length_cm % self.segment_cm:
                raise ValueError("segment_cm divides the length")
            if self.parts is not None and self.length_cm / self.parts < 1:
                raise ValueError("a part is at least 1 cm")
        else:
            p = self.place
            if p is None:
                raise ValueError("place needs a place")
            known = {p.name.lower()}
            for link in p.chain:
                if link.start not in known or link.object in known:
                    raise ValueError("each thing is placed from the origin or an earlier thing")
                known.add(link.object)
            reach = sum(x.cm for x in p.chain) * self.units_per_cm
            rows = p.origin[1] + _ROW * (p.lines - 1)
            if not (reach <= p.origin[0] <= 1000 - reach and p.origin[1] >= 0 and rows <= 700):
                raise ValueError("the things leave the sheet")
            if p.lines > len({_signs(x) for x in itertools.product((-1, 1), repeat=len(p.chain))}):
                raise ValueError("there are not that many different arrangements")
        if not check_ruler(self, example_ruler(self)).correct:
            raise ValueError("this question cannot be answered as stated")
        return self


def _signs(x: Sequence[int]) -> tuple[int, ...]:
    return tuple(x)


def _cm(q: RulerParams, line: Line) -> float:
    return round(math.dist(line.a, line.b) / q.units_per_cm, 1)


def _on_sheet(points: Sequence[Point]) -> bool:
    return all(0 <= x <= 1000 and 0 <= y <= 700 for x, y in points)


def _outline(q: RulerParams, s: Shape) -> list[Point]:
    c, n = math.cos(math.radians(s.turn)), math.sin(math.radians(s.turn))
    w, h = s.w * q.units_per_cm, s.h * q.units_per_cm
    return [
        (round(s.at[0] + x * c - y * n, 1), round(s.at[1] + x * n + y * c, 1))
        for x, y in ((0.0, 0.0), (w, 0.0), (w, h), (0.0, h))
    ]


def _box(log: marks.Log, key: str, want: float, tolerance: float, wrong: str) -> Part:
    raw = log.inputs.get(key)
    if raw is None or raw == "":
        return (key, "empty")
    value = marks.number(raw, 0, 1000)
    return (key, None if value is not None and abs(value - want) <= tolerance + 1e-9 else wrong)


def _estimate_measure(q: RulerParams, log: marks.Log) -> list[Part]:
    estimates: dict[str, float] = {}
    for event in log.of("estimate"):
        line, value = event.get("line"), marks.number(event.get("value"), 0, 100)
        if isinstance(line, str) and value is not None:
            estimates.setdefault(line, value)  # the first is the locked one
    locked = all(x.id in estimates for x in q.lines)
    parts: list[Part] = []
    for x in q.lines:
        true = _cm(q, x)
        if not locked:  # the ruler stays hidden until every estimate is in
            parts += [(f"len.{x.id}", "empty"), (f"diff.{x.id}", "empty")]
            continue
        parts.append(_box(log, f"len.{x.id}", true, q.tolerance_cm, "wrong_length"))
        parts.append(_box(log, f"diff.{x.id}", abs(estimates[x.id] - true), 0, "wrong_difference"))
    return parts


_SENTENCE = re.compile(r"\d{1,4}([+x]\d{1,4}){0,11}=\d{1,4}", re.ASCII)


def _sentence(shape: Shape, raw: object) -> str | None:
    if raw is None or raw == "":
        return "empty"
    if not isinstance(raw, str) or len(raw) > 100:
        return "wrong_sentence"
    text = re.sub(r"cm|\s", "", raw.lower()).replace("\u00d7", "x").replace("*", "x")
    if not _SENTENCE.fullmatch(text):
        return "wrong_sentence"
    left, right = text.split("=")
    w, h = shape.w, shape.h
    if int(right) != 2 * (w + h):
        return "wrong_sentence"
    terms = [[int(n) for n in t.split("x")] for t in left.split("+")]
    plain = sorted(t[0] for t in terms if len(t) == 1)
    products = [sorted(t) for t in terms if len(t) > 1]
    if not products:
        return None if plain == sorted((w, h, w, h)) else "wrong_sentence"
    if plain:
        return "wrong_sentence"
    if w == h and products == [sorted((4, w))]:
        return None
    return None if sorted(products) == sorted([sorted((2, w)), sorted((2, h))]) else "wrong_sentence"


def _perimeter(q: RulerParams, log: marks.Log) -> list[Part]:
    parts: list[Part] = []
    for s in q.shapes:
        for n, side in enumerate((s.w, s.h, s.w, s.h), 1):
            if not s.boxes or n in s.boxes:
                parts.append(_box(log, f"len.{s.id}.{n}", side, q.tolerance_cm, "wrong_length"))
        parts.append((f"sum.{s.id}", _sentence(s, log.inputs.get(f"sum.{s.id}"))))
    return parts


def _segments(log: marks.Log) -> list[list[Point]] | None:
    paths = [list(s.points) for s in log.strokes]
    for event in log.of("segment"):
        a, b = marks.point(event.get("a")), marks.point(event.get("b"))
        if a is None or b is None:
            return None
        paths.append([a, b])
    return paths if len(paths) <= 40 else None


def _draw(q: RulerParams, log: marks.Log) -> list[Part] | None:
    paths = _segments(log)
    if paths is None:
        return None
    ticks: list[Point] = []
    for event in log.of("tick")[:100]:
        at = marks.point(event.get("at"))
        if at is None:
            return None
        ticks.append(at)
    near = _NEAR * q.units_per_cm
    count = q.parts or ((q.length_cm or 0) // q.segment_cm if q.segment_cm else 0)
    wants_box = q.parts is not None if q.part_box is None else q.part_box and count > 0
    share = (q.length_cm or 0) / count if count else 0.0
    box = [_box(log, "part", share, 0, "wrong_parts")] if wants_box else []
    rest: list[Part] = [("ticks", "empty")] if count else []
    paths = [p for p in paths if sum(math.dist(a, b) for a, b in itertools.pairwise(p)) > near]
    if not paths:
        return [("line", "empty"), *rest, *box]
    if measuring.chains(paths, near) > 1:
        return [("line", "wrong_length"), *rest, *box]
    ends = measuring.straight_line(paths, near)
    if ends is None:
        return [("line", "not_straight"), *rest, *box]
    first, last = ends
    length = math.dist(first, last)
    wrong = abs(length / q.units_per_cm - (q.length_cm or 0)) > q.tolerance_cm + 0.02
    parts: list[Part] = [("line", "wrong_length" if wrong else None)]
    if count:
        ux, uy = (last[0] - first[0]) / length, (last[1] - first[1]) / length
        along: list[float] = []
        for a in sorted(
            (t[0] - first[0]) * ux + (t[1] - first[1]) * uy for t in ticks if segment_distance(t, first, last) <= near
        ):
            if near < a < length - near and (not along or a - along[-1] > near):
                along.append(a)
        reason = None
        if len(along) != count - 1:
            reason = "wrong_parts"
        else:
            gaps = [(b - a) / q.units_per_cm for a, b in itertools.pairwise([0.0, *along, length])]
            if any(abs(g - share) > q.tolerance_cm + 0.02 for g in gaps):
                reason = "unequal"
        parts.append(("ticks", reason))
    return parts + box


def _ink_part(q: RulerParams, log: marks.Log) -> list[Part]:
    near = _NEAR * q.units_per_cm
    fraction = cast("Fraction_", q.fraction)
    parts: list[Part] = []
    for x in q.lines:
        right = measuring.covered(x.a, x.b, [s for s in log.strokes if s.ink == q.ink], near) / q.units_per_cm
        other = measuring.covered(x.a, x.b, [s for s in log.strokes if s.ink != q.ink], near) / q.units_per_cm
        reason = None
        if other > q.tolerance_cm:
            reason = "wrong_ink"
        elif not right:
            reason = "empty"
        elif abs(right - _cm(q, x) * fraction.n / fraction.d) > q.tolerance_cm + 0.02:
            reason = "wrong_fraction"
        parts.append((x.id, reason))
    return parts


def _extremes(p: Place) -> dict[str, float]:
    ends: list[float] = []
    for signs in itertools.product((-1, 1), repeat=len(p.chain)):
        at = {p.name.lower(): 0}
        for link, sign in zip(p.chain, signs, strict=True):
            at[link.object] = at[link.start] + sign * link.cm
        ends.append(abs(at[p.chain[-1].object]))
    return {"nearest": min(ends), "furthest": max(ends)}


def _place(q: RulerParams, log: marks.Log) -> list[Part] | None:
    p = cast("Place", q.place)
    placed: dict[tuple[str, str], float] = {}
    for event in log.of("place"):
        thing, line, at = event.get("object"), event.get("line"), marks.point(event.get("at"))
        if not isinstance(thing, str) or not isinstance(line, str) or at is None:
            return None
        placed[(line, thing)] = at[0]  # moved again: the last place counts
    parts: list[Part] = []
    seen: set[tuple[int, ...]] = set()
    for n in range(p.lines):
        line = f"l{n + 1}"
        at = {p.name.lower(): p.origin[0]} | {
            x.object: placed[(line, x.object)] for x in p.chain if (line, x.object) in placed
        }
        if len(at) <= len(p.chain):
            parts.append((line, "empty"))
            continue
        steps = [(at[x.object] - at[x.start]) / q.units_per_cm for x in p.chain]
        if any(abs(abs(s) - x.cm) > q.tolerance_cm + 0.02 for s, x in zip(steps, p.chain, strict=True)):
            parts.append((line, "wrong_distance"))
            continue
        signs = tuple(1 if s > 0 else -1 for s in steps)
        parts.append((line, "same_as_other" if signs in seen else None))
        seen.add(signs)
    ends = _extremes(p)
    return parts + [_box(log, k, ends[k], q.tolerance_cm, "wrong_distance") for k in p.ask]


def ruler_parts(q: RulerParams, response: Mapping[str, object]) -> list[Part] | None:
    """Each line, shape or box with why it is wrong; None for a response that cannot be read."""
    try:
        log = marks.read_log(response)
    except marks.InkError:
        return None
    if q.task == "measure":
        return measuring.measure_parts(q.boxes, q.measures, q.units_per_cm, log)
    if q.task == "mark":
        extra = measuring.measure_parts(q.boxes, q.measures, q.units_per_cm, log)
        found = measuring.mark_parts(q.marks, q.points, q.figure, q.join, q.units_per_cm, q.tolerance_cm, log)
        return None if found is None else found + extra
    if q.draw:
        drawn = measuring.draw_parts(q.draw, q.distinct, q.units_per_cm, q.tolerance_cm, log)
        return None if drawn is None else drawn + measuring.measure_parts(q.boxes, q.measures, q.units_per_cm, log)
    judge = {
        "estimate_measure": _estimate_measure,
        "perimeter": _perimeter,
        "draw": _draw,
        "ink_part": _ink_part,
        "place": _place,
    }[q.task]
    return judge(q, log)


def check_ruler(q: RulerParams, response: Mapping[str, object]) -> Verdict:
    """Judge an untrusted response; never raises."""
    parts = ruler_parts(q, response)
    return BAD if parts is None else verdict(parts)


def example_ruler(q: RulerParams) -> dict[str, Any]:
    """A correct response."""
    events: list[dict[str, Any]] = []
    inputs: dict[str, Any] = {}
    if q.task in ("measure", "mark") or q.draw:
        events, inputs = measuring.measure_example(q.boxes, q.measures, q.units_per_cm)
        if q.task == "mark":
            events += measuring.mark_example(q.marks, q.points, q.figure, q.join, q.units_per_cm)
        elif q.draw:
            more, written = measuring.draw_example(q.draw, q.units_per_cm)
            events, inputs = events + more, inputs | written
    elif q.task == "estimate_measure":
        for x in q.lines:
            true = _cm(q, x)
            events.append({"type": "estimate", "line": x.id, "value": math.floor(true) + 1})
            inputs |= {f"len.{x.id}": true, f"diff.{x.id}": abs(math.floor(true) + 1 - true)}
    elif q.task == "perimeter":
        for s in q.shapes:
            sides = enumerate((s.w, s.h, s.w, s.h), 1)
            inputs |= {f"len.{s.id}.{n}": v for n, v in sides if not s.boxes or n in s.boxes}
            inputs[f"sum.{s.id}"] = f"{s.w}+{s.h}+{s.w}+{s.h}={2 * (s.w + s.h)}"
    elif q.task == "draw":
        length = (q.length_cm or 0) * q.units_per_cm
        events.append({"type": "segment", "a": [20, 350], "b": [20 + length, 350]})
        count = q.parts or ((q.length_cm or 0) // q.segment_cm if q.segment_cm else 0)
        events += [{"type": "tick", "at": [20 + length * k / count, 350]} for k in range(1, count)]
        if count:
            inputs["part"] = (q.length_cm or 0) / count
    elif q.task == "ink_part":
        share = cast("Fraction_", q.fraction)
        for x in q.lines:
            t = share.n / share.d
            end = (x.a[0] + (x.b[0] - x.a[0]) * t, x.a[1] + (x.b[1] - x.a[1]) * t)
            events.append(marks.stroke_event([x.a, end], cast("str", q.ink)))
    else:
        p = cast("Place", q.place)
        for n, signs in enumerate(itertools.islice(itertools.product((1, -1), repeat=len(p.chain)), p.lines)):
            at = {p.name.lower(): p.origin[0]}
            for link, sign in zip(p.chain, signs, strict=True):
                at[link.object] = at[link.start] + sign * link.cm * q.units_per_cm
                here = [at[link.object], p.origin[1] + _ROW * n]
                events.append({"type": "place", "object": link.object, "line": f"l{n + 1}", "at": here})
        inputs |= {k: _extremes(p)[k] for k in p.ask}
    return marks.log_response(events, inputs)


def _prompt(q: RulerParams) -> str:
    if q.prompt:
        return q.prompt
    if q.task == "estimate_measure":
        return "Estimate each line. Then measure it and find the difference."
    if q.task == "perimeter":
        return "Measure the sides. Write how far it is all the way round."
    if q.task == "draw":
        more = f" Mark it into {q.parts} equal parts." if q.parts else ""
        more = f" Mark every {q.segment_cm} cm." if q.segment_cm else more
        return f"Draw a line {q.length_cm} cm long.{more}"
    if q.task == "ink_part":
        share = cast("Fraction_", q.fraction)
        return f"Colour {share.n}/{share.d} of each line {q.ink}."
    p = cast("Place", q.place)
    said = " ".join(
        f"The {x.object} is {x.cm} cm from {'the ' if x.start != p.name.lower() else ''}"
        f"{p.name if x.start == p.name.lower() else x.start}."
        for x in p.chain
    )
    return f"{said} Show where they could be" + (f" in {p.lines} different ways." if p.lines > 1 else ".")


def _authored_stimulus(q: RulerParams) -> dict[str, Any]:
    """What an authored question shows: the figure and the boxes, never a measure, a length or a target."""
    out: dict[str, Any] = {}
    figure = q.figure.model_dump(mode="json", exclude_none=True, exclude_defaults=True)
    if figure:
        out["figure"] = figure
    if q.boxes:
        hidden = {"id", "label", "at", "estimate", "choices", "type_unit"}
        shown: list[dict[str, Any]] = []
        for box in q.boxes:
            one = box.model_dump(mode="json", include=hidden, exclude_defaults=True)
            unit = None if box.accept or box.type_unit else measuring.box_unit(box, q.measures)
            shown.append(one | ({"unit": unit} if unit else {}))
        out["boxes"] = shown
        if any(b.estimate for b in q.boxes):
            out["ruler_after"] = "estimates"
    if q.draw:
        out["lines_to_draw"] = [
            {"id": x.id, "zone": list(zone)}
            | ({"label": x.label} if x.label else {})
            | ({"printed": x.printed.model_dump(mode="json")} if x.printed else {})
            | ({"written": x.written} if x.written else {})
            | ({"ticks": True} if x.parts or x.ticks_mm else {})
            for x, zone in zip(q.draw, measuring.zones(q.draw), strict=True)
        ]
    if q.points:
        out["points"] = [p.model_dump(mode="json", exclude_none=True) for p in q.points]
    if q.marks:
        out["marks"] = [{"id": m.id} | ({"label": m.label} if m.label else {}) for m in q.marks]
    if q.join:
        out["join"] = True
    return out


def _made(rng: random.Random, task: str | None) -> RulerParams:
    task = task or rng.choice(("estimate_measure", "perimeter", "draw", "ink_part", "place"))
    lines = [{"id": i, "a": [100, y], "b": [100 + 50 * rng.randint(2, 12), y]} for i, y in (("a", 200), ("b", 320))]
    spec: dict[str, Any] = {"task": task}
    if task == "estimate_measure":
        spec["lines"] = lines
    elif task == "perimeter":
        spec["shapes"] = [{"id": "a", "w": rng.randint(2, 6), "h": rng.randint(1, 4), "at": [150, 150]}]
    elif task == "measure":
        end = [100 + 50 * rng.randint(2, 12), 200]
        spec |= {
            "prompt": "Measure the line.",
            "figure": {"paths": [{"id": "a", "points": [[100, 200], end]}]},
            "measures": [{"id": "a", "points": [[100, 200], end]}],
            "boxes": [{"id": "a"}],
        }
    elif task == "mark":
        mm = 10 * rng.randint(2, 8)
        spec |= {
            "prompt": f"Put a flag {mm // 10} cm to the right of the dot.",
            "points": [{"id": "dot", "at": [200, 300]}],
            "marks": [{"id": "flag", "from": "dot", "mm": mm, "direction": "right", "label": "flag"}],
        }
    elif task == "draw":
        parts = rng.choice((2, 3, 4))
        spec |= {"length_cm": parts * rng.randint(2, 3), "parts": parts}
    elif task == "ink_part":
        spec |= {"lines": lines, "fraction": {"n": 1, "d": 2}, "ink": "red"}
    else:
        chain = [{"object": "flower", "from": "ant", "cm": 4}, {"object": "grass", "from": "flower", "cm": 2}]
        spec["place"] = {"lines": 2, "origin": [500, 200], "chain": chain, "ask": ["nearest", "furthest"]}
    return RulerParams.model_validate(spec)


class RulerGeneratorParams(PooledParams, _Frozen):
    task: Task | None = None
    spec: RulerParams | None = None


class RulerGenerator(PictureFamily[RulerParams]):
    """Native generator for `strata.maths.ruler@1`."""

    ref = "strata.maths.ruler"
    question_model = RulerParams
    params_model = RulerGeneratorParams
    lean_key = True  # an older release forbids fields it does not know

    def question(self, params: BaseModel, rng: random.Random) -> RulerParams:
        p = cast("RulerGeneratorParams", params)
        return p.spec or _made(rng, p.task)

    def stimulus(self, q: RulerParams, rng: random.Random) -> dict[str, Any]:
        del rng
        out: dict[str, Any] = {"kind": "ruler", "task": q.task, "prompt": _prompt(q), "units_per_cm": q.units_per_cm}
        if q.lines:
            out["lines"] = [x.model_dump(mode="json") for x in q.lines]
        if q.shapes:
            out["shapes"] = [
                {"id": s.id, "outline": [list(p) for p in _outline(q, s)]}
                | ({"boxes": list(s.boxes)} if s.boxes else {})
                for s in q.shapes
            ]
        if q.task == "estimate_measure":
            out["ruler_after"] = "estimates"
        if q.task in ("measure", "mark") or q.draw:
            out |= _authored_stimulus(q)
        elif q.task == "draw":
            out["part_box"] = "part" in {k for k, _ in ruler_parts(q, example_ruler(q)) or []}
        if q.ink:
            out["ink"] = q.ink
        colouring = q.task == "ink_part" or any(x.fills for x in q.draw)
        inks = ["black", "red", "blue", "green"] if colouring else ["black"]
        out["inks"] = list(
            dict.fromkeys([*inks, *([q.ink] if q.ink else []), *(f.ink for x in q.draw for f in x.fills)])
        )  # the ink asked for is offered
        if q.task == "place":
            p = cast("Place", q.place)
            out |= {
                "origin": list(p.origin),
                "name": p.name,
                "rows": [{"id": f"l{n + 1}", "y": p.origin[1] + _ROW * n} for n in range(p.lines)],
                "objects": [x.object for x in p.chain],
                "ask": list(p.ask),
            }
        return out

    def example(self, q: RulerParams) -> dict[str, Any]:
        return example_ruler(q)

    def judge(self, q: RulerParams, response: Mapping[str, object]) -> Verdict:
        return check_ruler(q, response)

    def traps(self, q: RulerParams) -> list[tuple[dict[str, Any], str]]:
        if q.task == "draw" and not q.draw:
            long = ((q.length_cm or 0) + 1.5) * q.units_per_cm
            if 20 + long <= 1100:
                line = {"type": "segment", "a": [20, 350], "b": [20 + long, 350]}
                return [(marks.log_response([line]), "wrong_length")]
        return []
