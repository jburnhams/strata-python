"""`strata.maths.measure_compare@1`: order, measure, place, cut, colour, match tools, read a level and count steps
(MEP family:measure-compare spec).

Lengths are screen units (a "cm" is `UNIT_CM` scene units), never physical size, and every answer comes from the
stated question. The `own` task (a real room, the learner's own age) has no key and is marked by rubric-marker, so it is
not a task here."""

from __future__ import annotations

import itertools
import random
from collections import Counter
from collections.abc import Mapping
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, model_validator

from strata_python.exercises import Verdict
from strata_python.maths._picture_family import (
    BAD,
    PictureFamily,
    as_int,
    as_list,
    as_map,
    string_pairs,
)
from strata_python.scene import Scene
from strata_python.templates.pool import PooledParams

__all__ = [
    "UNIT_CM",
    "MeasureCompareGenerator",
    "MeasureCompareGeneratorParams",
    "MeasureCompareParams",
    "check_measure_compare",
    "example_measure_compare",
    "generate_measure_compare",
    "measure_compare_scene",
]

Task = Literal["order", "measure", "locate", "cuts", "strip", "match_tool", "level", "steps"]
TASKS: tuple[Task, ...] = ("order", "measure", "locate", "cuts", "strip", "match_tool", "level", "steps")
UNIT_CM = 40
_ID = r"^[a-z0-9-]+$"
_TOOLS = (
    ("tape", "length of a room", "tape measure"),
    ("scales", "weight of an apple", "scales"),
    ("jug", "water in a bottle", "measuring jug"),
    ("clock", "time to run a race", "stopwatch"),
    ("ruler", "length of a pencil", "ruler"),
    ("thermo", "how hot the soup is", "thermometer"),
)


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class Item(_Model):
    id: str = Field(pattern=_ID, max_length=40)
    magnitude: int = Field(ge=1, le=100)
    kind: str | None = Field(default=None, max_length=40)


class Segment(_Model):
    id: str = Field(pattern=_ID, max_length=20)
    cm: int = Field(ge=1, le=20)
    step_cm: int | None = Field(default=None, ge=1, le=20)


class Tool(_Model):
    id: str = Field(pattern=_ID, max_length=40)
    label: str = Field(min_length=1, max_length=40)
    quantity: str = Field(min_length=1, max_length=40)


class MeasureCompareParams(BaseModel):
    """One stated question."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    task: Task
    items: tuple[Item, ...] = Field(default=(), max_length=8)
    attribute: Literal["length", "height", "mass", "capacity", "time"] = "length"
    direction: Literal["shorter_to_longer", "longer_to_shorter", "rank_tallest_1"] = "shorter_to_longer"
    min_pairs: int | None = Field(default=None, ge=1, le=28)
    segments: tuple[Segment, ...] = Field(default=(), max_length=8)
    ask_total: bool = False
    total_only: bool = False
    paths: dict[str, tuple[str, ...]] = Field(default_factory=dict, max_length=6)
    target_cm: int | None = Field(default=None, ge=1, le=30)
    length_cm: int | None = Field(default=None, ge=2, le=30)
    piece_cm: int | None = Field(default=None, ge=1, le=15)
    divisions: int | None = Field(default=None, ge=2, le=40)
    poured: int | None = Field(default=None, ge=0, le=40)
    step_cm: int = Field(default=1, ge=1, le=20)
    colours: dict[str, int] = Field(default_factory=dict, max_length=6)
    equations: tuple[str, ...] = Field(default=(), max_length=6)
    equation: int | None = Field(default=None, ge=0, le=5)
    tools: tuple[Tool, ...] = Field(default=(), max_length=12)
    tolerance_cm: float | None = Field(default=None, ge=0, le=2, allow_inf_nan=False)
    pick_position: int | None = Field(default=None, ge=1, le=8)
    # order, heights: an item the pupil draws first (p009/q02 "complete the tree"), taller than `taller_than`.
    draw_item: str | None = None
    taller_than: str | None = None

    @property
    def tolerance(self) -> float:
        """The stated tolerance, else 0 for typed lengths and half a cm for a placed mark."""
        if self.tolerance_cm is not None:
            return self.tolerance_cm
        return 0.5 if self.task in ("locate", "cuts") else 0.0

    def seg(self, seg_id: str) -> Segment:
        return next(s for s in self.segments if s.id == seg_id)

    def steps_of(self, seg: Segment) -> int:
        return seg.cm // (seg.step_cm or self.step_cm)

    def by_size(self) -> list[str]:
        """Item ids in the order the direction asks."""
        down = self.direction != "shorter_to_longer"
        return [i.id for i in sorted(self.items, key=lambda i: i.magnitude, reverse=down)]

    @model_validator(mode="after")
    def _check(self) -> MeasureCompareParams:
        for name, ids in (
            ("item", [i.id for i in self.items]),
            ("segment", [s.id for s in self.segments]),
            ("tool", [t.id for t in self.tools]),
        ):
            if len(set(ids)) != len(ids):
                raise ValueError(f"{name} ids must be unique")
        task = self.task
        if (self.draw_item is None) != (self.taller_than is None):
            raise ValueError("draw_item and taller_than go together")
        if self.draw_item is not None:
            sizes_by_id = {i.id: i.magnitude for i in self.items}
            if task != "order" or self.attribute != "height":
                raise ValueError("only an order of heights has a drawing")
            if self.draw_item not in sizes_by_id or self.taller_than not in sizes_by_id:
                raise ValueError("draw_item and taller_than name items")
            # The order is keyed on the authored sizes, so the drawn item has to be the tallest of all of them, not
            # only taller than the one the prompt names.
            if any(i.magnitude >= sizes_by_id[self.draw_item] for i in self.items if i.id != self.draw_item):
                raise ValueError("the drawn item must be the tallest")
        if task == "order":
            if len(self.items) < 2:
                raise ValueError("order needs 2 to 8 items")
            sizes = sorted(i.magnitude for i in self.items)
            least = sizes[-1] / 10
            if any(b - a < least or a == b for a, b in itertools.pairwise(sizes)):
                raise ValueError("order items must differ by at least a tenth of the largest")
            if self.pick_position is not None and self.pick_position > len(self.items):
                raise ValueError("pick_position is past the end")
        elif task in ("measure", "steps"):
            if not self.segments:
                raise ValueError(f"{task} needs segments")
            if task == "steps" and any(s.cm % (s.step_cm or self.step_cm) for s in self.segments):
                raise ValueError("each segment must be a whole number of steps")
            known = {s.id for s in self.segments}
            if any(not p or not set(p) <= known for p in self.paths.values()):
                raise ValueError("paths are lists of segment ids")
            if self.paths:
                totals = sorted(self.path_total(p) for p in self.paths)
                if len(totals) < 2 or totals[0] == totals[1]:
                    raise ValueError("there must be one shortest path")
            if self.total_only and not self.ask_total:
                raise ValueError("total_only needs ask_total")
        elif task == "locate":
            if self.target_cm is None:
                raise ValueError("locate needs target_cm")
        elif task == "cuts":
            if self.length_cm is None or self.piece_cm is None:
                raise ValueError("cuts needs length_cm and piece_cm")
            if self.length_cm % self.piece_cm or self.length_cm == self.piece_cm:
                raise ValueError("piece_cm must divide length_cm into at least two pieces")
        elif task == "level":
            if self.divisions is None or self.poured is None or self.poured > self.divisions:
                raise ValueError("level needs poured from 0 to divisions")
        elif task == "strip":
            cells = sum(self.colours.values())
            if not self.colours or any(v < 1 for v in self.colours.values()) or cells > 30:
                raise ValueError("strip needs colour counts summing to at most 30")
            if len(self.equations) < 2 or self.equation is None or self.equation >= len(self.equations):
                raise ValueError("strip needs equations to choose from and the right one's index")
        else:
            counts = Counter(t.quantity for t in self.tools)
            if not any(v > 1 for v in counts.values()):
                raise ValueError("match_tool needs a quantity with two items")
        return self

    def path_total(self, path: str) -> int:
        return sum(self.seg(s).cm for s in self.paths[path])

    def groups(self) -> list[list[str]]:
        found: dict[str, list[str]] = {}
        for t in self.tools:
            found.setdefault(t.quantity, []).append(t.id)
        return list(found.values())


def ink_height(value: object) -> float | None:
    """The height of the box round a drawing given as strokes of `[x, y]` points in a 0 to 100 box, or None if it is
    not one."""
    strokes = as_list(value, 40)
    if strokes is None:
        return None
    ys: list[float] = []
    for stroke in strokes:
        points = as_list(stroke, 2000)
        if points is None:
            return None
        for point in points:
            pair = as_list(point, 2)
            if pair is None or len(pair) != 2:
                return None
            x, y = _number(pair[0]), _number(pair[1])
            if x is None or y is None or not -1 <= x <= 101 or not -1 <= y <= 101:
                return None
            ys.append(y)
        if len(ys) > 4000:
            return None
    return max(ys) - min(ys) if ys else 0.0


def example_measure_compare(q: MeasureCompareParams) -> dict[str, Any]:
    """The canonical correct response; for `order`, the shortest chain."""
    match q.task:
        case "order":
            ids = q.by_size()
            picked = {} if q.pick_position is None else {"picked": [i.id for i in q.items][-q.pick_position]}
            if q.draw_item is not None:
                tall = next(i.magnitude for i in q.items if i.id == q.draw_item)
                picked = picked | {"drawing": [[[50, 100], [50, 100 - tall]]]}
            if q.direction == "rank_tallest_1":
                return {"rank": {i: n + 1 for n, i in enumerate(ids)}} | picked
            return {"pairs": [[a, b] for a, b in itertools.pairwise(ids)]} | picked
        case "measure":
            out: dict[str, Any] = {"lengths": {s.id: s.cm for s in q.segments}}
            if q.ask_total:
                total = sum(s.cm for s in q.segments)
                out = {"total": total} if q.total_only else out | {"total": total}
            if q.paths:
                out["shortest"] = min(q.paths, key=q.path_total)
            return out
        case "locate":
            return {"cm": q.target_cm}
        case "cuts":
            piece, length = cast("int", q.piece_cm), cast("int", q.length_cm)
            return {"at_cm": list(range(piece, length, piece)), "count": length // piece - 1}
        case "level":
            return {"level": cast("int", q.divisions) - cast("int", q.poured)}
        case "steps":
            return {s.id: q.steps_of(s) for s in q.segments}
        case "strip":
            return {"cells": [c for c, n in q.colours.items() for _ in range(n)], "equation": q.equation}
        case "match_tool":
            return {"joins": [[g[i], g[i + 1]] for g in q.groups() for i in range(len(g) - 1)]}


def _number(value: object) -> float | None:
    """A finite length the pupil could type or place; bools and strings are refused."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not -1000 <= value <= 1000:
        return None
    return float(value)


def _order(q: MeasureCompareParams, response: Mapping[str, object]) -> Verdict:
    if q.draw_item is not None:
        height = ink_height(response.get("drawing"))
        if height is None:
            return BAD
        reference = max(i.magnitude for i in q.items if i.id != q.draw_item)
        if height <= reference:
            return Verdict(False, 0.0, "not_taller" if height else "not_drawn")
    ids = [i.id for i in q.items]
    size = {i.id: i.magnitude for i in q.items}
    order_ok: bool
    score: float
    reason: str | None = None
    if q.direction == "rank_tallest_1":
        rank = as_map(response.get("rank"), 8)
        if rank is None or set(rank) != set(ids) or any(as_int(v, 1, len(ids)) is None for v in rank.values()):
            return BAD
        want = cast("dict[str, int]", example_measure_compare(q)["rank"])
        hits = sum(rank[i] == want[i] for i in ids)
        order_ok, score = hits == len(ids), hits / len(ids)
        if not order_ok:
            reversed_ = all(rank[i] == len(ids) + 1 - want[i] for i in ids)
            reason = "reversed" if reversed_ else "wrong_order"
    else:
        pairs = string_pairs(response.get("pairs"), ids, ids)
        if pairs is None or any(a == b for a, b in pairs):
            return BAD
        found = set(pairs)
        down = q.direction == "longer_to_shorter"
        wrong = {(a, b) for a, b in found if (size[a] > size[b]) != down}
        chain = q.by_size()
        linked = sum((a, b) in found for a, b in itertools.pairwise(chain))
        enough = len(found - wrong) >= (q.min_pairs or len(ids) - 1)
        order_ok = not wrong and enough and linked == len(ids) - 1
        score = linked / (len(ids) - 1) if not wrong else max(0.0, (linked - len(wrong)) / (len(ids) - 1))
        if not order_ok:
            reason = "wrong_direction" if wrong else "incomplete"
    if q.pick_position is None:
        return Verdict(order_ok, 1.0 if order_ok else score, reason)
    picked = response.get("picked")
    if picked not in ids:
        return BAD
    pick_ok = picked == ids[-q.pick_position]
    if order_ok and pick_ok:
        return Verdict(True, 1.0)
    from_left = picked == ids[q.pick_position - 1]
    return Verdict(False, (score + pick_ok) / 2, reason or ("counted_from_wrong_end" if from_left else "wrong_pick"))


def _measure(q: MeasureCompareParams, response: Mapping[str, object]) -> Verdict:
    truth = sum(s.cm for s in q.segments)
    total = as_int(response.get("total"), 0, 1000) if q.ask_total else None
    if q.ask_total and total is None:
        return BAD
    if q.total_only:
        return Verdict(True, 1.0) if total == truth else Verdict(False, 0.0, "wrong_total")
    lengths = as_map(response.get("lengths"), 8)
    if lengths is None or set(lengths) != {s.id for s in q.segments}:
        return BAD
    given = {k: _number(v) for k, v in lengths.items()}
    if any(v is None for v in given.values()):
        return BAD
    values = cast("dict[str, float]", given)
    right = [abs(values[s.id] - s.cm) <= q.tolerance + 1e-9 for s in q.segments]
    marks = list(right)
    reason: str | None = None
    if not all(right):
        reason = "off_by_one" if all(abs(values[s.id] - s.cm) <= 1 for s in q.segments) else "wrong_length"
    if q.ask_total:
        marks.append(total == truth)
        if total != truth and total == sum(values.values()):
            reason = "total_of_own_lengths"
        elif total != truth:
            reason = reason or "wrong_total"
    if q.paths:
        shortest = response.get("shortest")
        if not isinstance(shortest, str) or shortest not in q.paths:
            return BAD
        marks.append(shortest == min(q.paths, key=q.path_total))
        if not marks[-1]:
            reason = reason or "not_shortest"
    return Verdict(True, 1.0) if all(marks) else Verdict(False, sum(marks) / len(marks), reason)


def check_measure_compare(q: MeasureCompareParams, response: Mapping[str, object]) -> Verdict:
    """Judge an untrusted response."""
    ok = Verdict(True, 1.0)
    match q.task:
        case "order":
            return _order(q, response)
        case "measure":
            return _measure(q, response)
        case "locate":
            cm = _number(response.get("cm"))
            if cm is None:
                return BAD
            target = cast("int", q.target_cm)
            if abs(cm - target) <= q.tolerance + 1e-9:
                return ok
            return Verdict(False, 0.0, "off_by_one" if abs(cm - target) <= 1 + q.tolerance else "wrong_value")
        case "cuts":
            raw = as_list(response.get("at_cm"), 40)
            count = as_int(response.get("count"), 0, 40)
            if raw is None or count is None:
                return BAD
            marks = [_number(v) for v in raw]
            if any(v is None for v in marks):
                return BAD
            piece, length = cast("int", q.piece_cm), cast("int", q.length_cm)
            need = length // piece - 1
            hits = [round(v / piece) for v in cast("list[float]", marks)]
            on = [
                1 <= k <= need and abs(v - k * piece) <= q.tolerance + 1e-9
                for k, v in zip(hits, cast("list[float]", marks), strict=True)
            ]
            placed = all(on) and len(set(hits)) == len(hits) == need
            if placed and count == need:
                return ok
            reason = "counted_pieces" if count == need + 1 else "wrong_count" if count != need else "wrong_cuts"
            return Verdict(False, (placed + (count == need)) / 2, reason)
        case "level":
            level = as_int(response.get("level"), 0, 40)
            if level is None:
                return BAD
            if level == cast("int", q.divisions) - cast("int", q.poured):
                return ok
            return Verdict(False, 0.0, "gave_amount_poured" if level == q.poured else "wrong_value")
        case "steps":
            if set(response) != {s.id for s in q.segments}:
                return BAD
            counts = {k: as_int(v, 0, 1000) for k, v in response.items()}
            if any(v is None for v in counts.values()):
                return BAD
            hits = sum(counts[s.id] == q.steps_of(s) for s in q.segments)
            if hits == len(q.segments):
                return ok
            near = all(abs(cast("int", counts[s.id]) - q.steps_of(s)) <= 1 for s in q.segments)
            return Verdict(False, hits / len(q.segments), "off_by_one" if near else "wrong_value")
        case "strip":
            cells = as_list(response.get("cells"), 30)
            equation = as_int(response.get("equation"), 0, len(q.equations) - 1)
            if cells is None or equation is None or not all(isinstance(c, str) and c in q.colours for c in cells):
                return BAD
            colours_ok = Counter(cast("list[str]", cells)) == Counter(q.colours)
            if colours_ok and equation == q.equation:
                return ok
            reason = "wrong_equation" if colours_ok else "wrong_tally"
            return Verdict(False, (colours_ok + (equation == q.equation)) / 2, reason)
        case "match_tool":
            names = [t.id for t in q.tools]
            joins = string_pairs(response.get("joins"), names, names)
            if joins is None or any(a == b for a, b in joins):
                return BAD
            of = {t.id: t.quantity for t in q.tools}
            if any(of[a] != of[b] for a, b in joins):
                return Verdict(False, 0.0, "mixed_quantities")
            root = {i: i for i in names}

            def find(i: str) -> str:
                while root[i] != i:
                    i = root[i]
                return i

            for a, b in joins:
                root[find(a)] = find(b)
            groups = [g for g in q.groups() if len(g) > 1]
            done = sum(len({find(i) for i in g}) == 1 for g in groups)
            return ok if done == len(groups) else Verdict(False, done / len(groups), "unconnected")


def measure_compare_scene(q: MeasureCompareParams) -> Scene | None:
    """The picture for the tasks that have one. Lines are exactly `cm * UNIT_CM` long, so a ruler reads them true at
    any drawn width."""
    nodes: list[dict[str, Any]] = []
    # Segment ids are authored and name their lines, so every other node takes an id none of them has.
    taken = {s.id for s in q.segments}

    def spare(name: str) -> str:
        while name in taken:
            name = f"{name[:38]}-x"
        taken.add(name)
        return name

    if q.task in ("measure", "steps"):
        for n, seg in enumerate(q.segments):
            y, x0 = 70 + 66 * n, 110
            x1 = x0 + seg.cm * UNIT_CM
            nodes.append(
                {"id": spare(f"l-{seg.id}"), "type": "label", "at": (50, y), "size": 80, "props": {"text": seg.id}}
            )
            nodes.append(
                {"id": seg.id, "type": "line", "at": ((x0 + x1) / 2, y), "props": {"from": [x0, y], "to": [x1, y]}}
            )
            if q.task == "steps":
                step = (seg.step_cm or q.step_cm) * UNIT_CM
                for k in range(q.steps_of(seg) + 1):
                    nodes.append({"id": spare(f"{seg.id}-p{k}"), "type": "point", "at": (x0 + k * step, y), "size": 14})
        if q.task == "measure":
            length = min(30, max(s.cm for s in q.segments) + 2)
            nodes.append(
                {
                    "id": spare("ruler"),
                    "type": "ruler",
                    "at": (110 + length * UNIT_CM / 2, 640),
                    "interactive": "drag",
                    "props": {"length_cm": length},
                }
            )
    elif q.task == "level":
        divisions = cast("int", q.divisions)
        nodes.append(
            {
                "id": "bottle",
                "type": "bottle",
                "at": (500, 350),
                "size": 600,
                "props": {"divisions": divisions, "level": divisions},
            }
        )
    else:
        return None
    width = 1000 if q.task == "level" else 140 + 30 * UNIT_CM
    return Scene.model_validate({"viewBox": (width, 700), "unit_cm": UNIT_CM, "nodes": nodes})


def generate_measure_compare(rng: random.Random, task: Task | None = None) -> MeasureCompareParams:
    """Make up a question: distinct magnitudes a tenth apart, sides of 2 to 8 cm."""
    task = task or rng.choice(TASKS)
    data: dict[str, Any] = {"task": task}
    if task == "order":
        n = rng.randint(3, 4)
        sizes = rng.sample(range(20, 101, 12), n)
        data |= {
            "items": [{"id": f"i{k + 1}", "magnitude": m} for k, m in enumerate(sizes)],
            "attribute": rng.choice(("length", "height", "capacity")),
            "direction": rng.choice(("shorter_to_longer", "longer_to_shorter", "rank_tallest_1")),
        }
        if data["attribute"] != "height" and data["direction"] == "rank_tallest_1":
            data["attribute"] = "height"
    elif task == "measure":
        data |= {
            "segments": [{"id": c, "cm": rng.randint(2, 8)} for c in "abcd"[: rng.randint(2, 4)]],
            "ask_total": rng.random() < 0.5,
        }
    elif task == "locate":
        data["target_cm"] = rng.randint(1, 20)
    elif task == "cuts":
        piece = rng.randint(2, 4)
        data |= {"piece_cm": piece, "length_cm": piece * rng.randint(4, min(8, 30 // piece))}
    elif task == "level":
        data |= {"divisions": 20, "poured": rng.choice([p for p in range(2, 19) if p != 10])}
    elif task == "steps":
        data["segments"] = [
            {"id": name, "cm": rng.randint(3, 10) * 2, "step_cm": step} for name, step in (("cockerel", 2), ("duck", 1))
        ]
    elif task == "strip":
        a, b = rng.randint(2, 9), rng.randint(2, 9)
        total = a + b
        equations = [f"{a} + {b} = {total}", f"{a} + {b} = {total + 1}", f"{total} - {a} = {b + 1}"]
        order = rng.sample(range(3), 3)
        data |= {
            "colours": {"yellow": a, "red": b},
            "equations": [equations[i] for i in order],
            "equation": order.index(0),
        }
    else:
        picked = rng.sample(_TOOLS, 3)
        rows = [{"id": f"{k}-use", "label": use, "quantity": k} for k, use, _ in picked]
        rows += [{"id": f"{k}-tool", "label": tool, "quantity": k} for k, _, tool in picked]
        rng.shuffle(rows)
        data["tools"] = rows
    return MeasureCompareParams.model_validate(data)


def _prompt(q: MeasureCompareParams) -> str:
    match q.task:
        case "order":
            if q.direction == "rank_tallest_1":
                text = "Number them: 1 for the biggest."
            else:
                way = "smallest to biggest" if q.direction == "shorter_to_longer" else "biggest to smallest"
                text = f"Draw arrows from {way}."
            if q.draw_item is not None:
                then = text[0].lower() + text[1:]
                text = f"Finish the last one so it is the tallest. Then {then}"
            return text if q.pick_position is None else f"{text} Then pick number {q.pick_position} from the right."
        case "measure":
            if q.total_only:
                return "Measure the sides. How long are they altogether?"
            extra = " Then add them up." if q.ask_total else ""
            extra += " Which way is shortest?" if q.paths else ""
            return "Put 0 at the start of each line and measure it." + extra
        case "locate":
            return f"Mark {q.target_cm} cm on the ruler."
        case "cuts":
            return f"Cut it into pieces {q.piece_cm} cm long. Mark each cut. How many cuts are there?"
        case "level":
            return f"The bottle is full to the top mark. {q.poured} marks are poured out. Where is the water now?"
        case "steps":
            return "How many steps does each one take?"
        case "strip":
            wanted = " and ".join(f"{n} {c}" for c, n in q.colours.items())
            return f"Colour {wanted}. Then pick the number sentence that matches."
        case "match_tool":
            return "Join each thing to what you would use to measure it."


class MeasureCompareGeneratorParams(PooledParams):
    model_config = ConfigDict(extra="forbid", frozen=True)

    task: Task | None = None
    spec: MeasureCompareParams | None = None


class MeasureCompareGenerator(PictureFamily[MeasureCompareParams]):
    """Native generator for `strata.maths.measure_compare@1`."""

    ref = "strata.maths.measure_compare"
    question_model = MeasureCompareParams
    params_model = MeasureCompareGeneratorParams

    def question(self, params: BaseModel, rng: random.Random) -> MeasureCompareParams:
        p = cast("MeasureCompareGeneratorParams", params)
        q = p.spec or generate_measure_compare(rng, p.task)
        if q.task == "order":
            # Shown order is part of the question ("third from the right"), so it is fixed here and keyed.
            items = list(q.items)
            rng.shuffle(items)
            items.sort(key=lambda i: i.id == q.draw_item)  # the prompt calls the one to draw "the last one"
            q = q.model_copy(update={"items": tuple(items)})
        return q

    def stimulus(self, q: MeasureCompareParams, rng: random.Random) -> dict[str, Any]:
        scene = measure_compare_scene(q)
        colours = list(q.colours)
        rng.shuffle(colours)
        return {
            "kind": "measure_compare",
            "task": q.task,
            "prompt": _prompt(q),
            "attribute": q.attribute,
            "direction": q.direction,
            # The one to be drawn has no size: the learner makes it.
            "items": [
                {"id": i.id, "magnitude": None if i.id == q.draw_item else i.magnitude, "kind": i.kind} for i in q.items
            ],
            "draw": None if q.draw_item is None else {"id": q.draw_item, "taller_than": q.taller_than},
            "pick": q.pick_position is not None,
            "scene": None if scene is None else scene.to_dict(),
            "segments": [s.id for s in q.segments],
            "ask_total": q.ask_total,
            "total_only": q.total_only,
            "paths": {k: list(v) for k, v in q.paths.items()},
            # A ruler to mark or a strip to cut: whole cm from 0.
            "ruler_cm": min(30, (q.target_cm or 0) + 5) if q.task == "locate" else q.length_cm,
            "divisions": q.divisions,
            "cells": sum(q.colours.values()),
            "colours": colours,
            "equations": list(q.equations),
            "tools": [{"id": t.id, "label": t.label} for t in q.tools],
        }

    def example(self, q: MeasureCompareParams) -> dict[str, Any]:
        return example_measure_compare(q)

    def judge(self, q: MeasureCompareParams, response: Mapping[str, object]) -> Verdict:
        return check_measure_compare(q, response)

    def traps(self, q: MeasureCompareParams) -> list[tuple[dict[str, Any], str]]:
        want = example_measure_compare(q)
        match q.task:
            case "cuts":
                return [({**want, "count": want["count"] + 1}, "counted_pieces")]
            case "level":
                # Half poured out leaves half: the amount poured is then the right answer, not a trap.
                return [] if q.poured == want["level"] else [({"level": q.poured}, "gave_amount_poured")]
            case "order":
                if q.direction == "rank_tallest_1":
                    n = len(q.items)
                    return [({**want, "rank": {k: n + 1 - v for k, v in want["rank"].items()}}, "reversed")]
                return [({**want, "pairs": [[b, a] for a, b in want["pairs"]]}, "wrong_direction")]
            case _:
                return []
