"""Pen-canvas engine: replay a recorded pen/tap event log over a printed scene, read it into facts and score tasks.

The React `PenCanvas` draws and records; only this module judges (the answer key never reaches the browser). A response
is `{"kind":"canvas","version":1,"events":[...],"submittedAt":ms}` in scene units (the scene is 1000 by 700), so the
same events give the same result on any screen. Pure standard library and pydantic, no clock, no randomness in scoring.

    result = interpret(params, response)   # per-task status, reason, facts, ids to highlight
    accepts(params, response)              # every task passes

Choices made where the spec was silent (component spec pen-canvas):
- An `erase` event `{type: "erase", targets: [seq, ...]}` records the eraser; `undo {target}` removes that event
  (so undoing an erase brings the marks back). Undo of an undo is not an event a client makes and is rejected.
- A stroke under 8 units is a deliberate dot (kept) if it lasted under 500 ms, else it is noise (a resting hand).
- A finger stroke overlapping a pen stroke, or starting within 2 s after one, is a palm and leaves no mark (the
  component already refuses it; this covers a client that does not).
- Route: the line may be drawn from either end.
- `copies` of a trace are read from scene regions named `<task id>-copy<k>`, k from 1.
- A blank sheet is `empty`, which is not a pass, for free tasks too; they still never report `ok: False`.
- How forgiving the marking is comes from `Tolerances`, set for a sheet and overridden by a task: what is one tally
  stick is not what is one cross, and the right numbers are only found by trying them on real children's strokes.
  `noise_length`, `tap_ms` and `palm_ms` decide what is on the sheet at all, so only the sheet may set them.
"""

from __future__ import annotations

import itertools
import json
import math
import random
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Annotated, Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, model_validator

__all__ = [
    "AnyInk",
    "BridgeTask",
    "CanvasParams",
    "CanvasResult",
    "ClustersTask",
    "ColourTask",
    "ContainersTask",
    "CopyCell",
    "CopyTask",
    "CopyrowTask",
    "Distinct",
    "GroupGiven",
    "GroupTask",
    "InkAt",
    "InkError",
    "InkRange",
    "JoinCombos",
    "JoinOrder",
    "JoinPair",
    "JoinRelations",
    "JoinTask",
    "LineNode",
    "LinesumTask",
    "PerGroup",
    "PlaceTask",
    "PointsTask",
    "PortionTask",
    "Relation",
    "Relative",
    "RouteTask",
    "Scene",
    "SceneObject",
    "SceneRegion",
    "SelectTask",
    "ShadeTask",
    "ShapeNeed",
    "ShapeNet",
    "ShapeRelation",
    "ShapesTask",
    "SignCheck",
    "State",
    "Stroke",
    "TaskResult",
    "Tolerances",
    "TraceTask",
    "UnitCounts",
    "WriteTask",
    "accepts",
    "digit_paths",
    "feedback",
    "generate",
    "interpret",
    "replay",
    "resample",
    "solve",
    "stimulus",
]

SIZE = (1000, 700)
INKS = (
    "red", "blue", "green", "yellow", "brown", "black", "pink", "violet",
    "orange", "white", "stripes", "spots", "triangles",  # white is a colour of its own; the last three are patterns
)  # fmt: skip
TOOLS = ("pen", "fill", "stamp", "eraser")

MAX_EVENTS = 2000
MAX_POINTS = 40_000
MAX_BYTES = 1_000_000
MAX_TRAVEL = 200_000.0  # total drawn length, so hostile zigzags cannot make scoring slow

TAP_MOVE = 12.0
DECOR = frozenset({"guide", "decor"})

Point = tuple[float, float]


# --------------------------------------------------------------------------------------------------- parameters


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True, allow_inf_nan=False)


Ident = Annotated[str, Field(min_length=1, max_length=64)]
XY = tuple[float, float]


class Tolerances(_Model):
    """How forgiving the marking is, lengths in scene units. A field left as None is inherited: a task's from the
    sheet's, the sheet's from `_DEFAULTS`.

    Two strokes are one mark when they are within `merge_distance`, the later starts within `merge_ms` of the
    earlier's end, their directions differ by at most `merge_angle` degrees (90: any) and at least `merge_overlap`
    of the shorter lies along the other. So "only a line gone over again is one mark, however late" is
    `merge_angle=25, merge_overlap=0.6, merge_ms=1e12`."""

    noise_length: float | None = Field(default=None, ge=0, le=100)  # shorter and slow is a resting hand
    tap_ms: float | None = Field(default=None, ge=0, le=1e6)  # shorter than noise_length and quicker is a dot
    palm_ms: float | None = Field(default=None, ge=0, le=1e6)  # touch this soon after the pen is a palm
    merge_distance: float | None = Field(default=None, gt=0, le=60)
    merge_ms: float | None = Field(default=None, ge=0, le=1e12)
    merge_angle: float | None = Field(default=None, ge=0, le=90)
    merge_overlap: float | None = Field(default=None, ge=0, le=1)
    brush_radius: float | None = Field(default=None, gt=0, le=40)  # how far colouring reaches from the line
    fill_share: float | None = Field(default=None, gt=0, le=1)  # of a shape inked for it to count as coloured
    overpaint: bool | None = None  # a later colour replaces an earlier one, instead of the larger share winning
    join_pad: float | None = Field(default=None, ge=0, le=200)  # how far off an object a line may start or end
    select_pad: float | None = Field(default=None, ge=0, le=200)  # how far off an object a tick or cross may sit
    underline_below: float | None = Field(default=None, ge=0, le=300)
    ring_gap: float | None = Field(default=None, gt=0, le=1)  # a ring's ends, as a share of its drawn length
    ring_join: float | None = Field(default=None, ge=0, le=200)  # strokes this close end to end make one ring
    precision: float | None = Field(default=None, ge=0, le=1)  # of a trace's ink on the line
    copy_shape: float | None = Field(default=None, ge=0, le=1)  # how unlike the template a copy may be
    route_outside: float | None = Field(default=None, ge=0, le=1)  # of a route outside its corridor
    cell_shape: float | None = Field(default=None, ge=0, le=1)  # how unlike its token a copied cell may be


@dataclass(frozen=True)
class _Limits:
    noise_length: float = 8.0
    tap_ms: float = 500
    palm_ms: float = 2000
    merge_distance: float = 15.0
    merge_ms: float = 800
    merge_angle: float = 90
    merge_overlap: float = 0
    brush_radius: float = 10.0
    fill_share: float = 0.25
    overpaint: bool = False
    join_pad: float = 30.0
    select_pad: float = 20.0
    underline_below: float = 60.0
    ring_gap: float = 0.25
    ring_join: float = 0
    precision: float = 0.7
    copy_shape: float = 0.2
    route_outside: float = 0.03
    cell_shape: float = 0.21


_DEFAULTS = _Limits()
_SHEET_ONLY = ("noise_length", "tap_ms", "palm_ms")


def _limits(*layers: Tolerances | None) -> _Limits:
    values: dict[str, Any] = {}
    for layer in layers:
        if layer is not None:
            values |= layer.model_dump(exclude_none=True)
    return replace(_DEFAULTS, **values)


def _brushed(params: CanvasParams, task: ColourTask | ShadeTask) -> _Limits:
    """A task's limits where ink covers area: a `brush_radius` nobody set is half the crayon the sheet shows."""
    limits = _limits(params.tolerances, task.tolerances)
    chosen = any(t is not None and t.brush_radius is not None for t in (params.tolerances, task.tolerances))
    return limits if chosen or params.line_width is None else replace(limits, brush_radius=params.line_width / 2)


class _Task(_Model):
    tolerances: Tolerances | None = None

    @model_validator(mode="after")
    def _sheet_only(self) -> _Task:
        if self.tolerances and any(getattr(self.tolerances, name) is not None for name in _SHEET_ONLY):
            raise ValueError(f"only the sheet may set {', '.join(_SHEET_ONLY)}")
        return self


class SceneObject(_Model):
    """A printed thing: a closed polygon, or a polyline when `line` is true."""

    id: Ident
    kind: Ident
    shape: list[XY] = Field(min_length=1, max_length=200)
    line: bool = False
    group: str | None = None
    fill: str | None = None
    label: str | None = Field(default=None, max_length=120)  # printed on the object: a sum, a letter, a word
    label_from: Ident | None = Field(default=None, alias="labelFrom")  # shows what the pupil typed in that box
    art: str | None = Field(default=None, max_length=64)  # a picture id the player draws inside the shape
    hidden: bool = False  # no outline is drawn (a word in a passage, a side of a solid); it can still be picked
    priority: int = Field(default=0, ge=0, le=9)  # where hit areas overlap the higher wins: vertex, edge, face


class SceneRegion(_Model):
    id: Ident
    polygon: list[XY] = Field(min_length=3, max_length=200)
    hidden: bool = False  # the player draws no outline: showing it would give the place away


class Scene(_Model):
    size: tuple[int, int] = SIZE
    objects: list[SceneObject] = Field(min_length=1, max_length=200)
    regions: list[SceneRegion] = Field(default_factory=list[SceneRegion], max_length=50)

    @model_validator(mode="after")
    def _check(self) -> Scene:
        if self.size != SIZE:
            raise ValueError("scene.size must be [1000, 700]")
        ids = [o.id for o in self.objects] + [r.id for r in self.regions]
        if len(ids) != len(set(ids)):
            raise ValueError("scene ids must be unique")
        return self


Ink = Literal[
    "red", "blue", "green", "yellow", "brown", "black", "pink", "violet",
    "orange", "white", "stripes", "spots", "triangles",
]  # fmt: skip


class InkRange(_Model):
    min: int = Field(ge=0, le=200)
    max: int = Field(ge=0, le=200)

    @model_validator(mode="after")
    def _order(self) -> InkRange:
        if self.min > self.max:
            raise ValueError("count min must be <= max")
        return self


Group = Annotated[list[Ident], Field(min_length=1, max_length=50)]


class Distinct(_Model):
    """Every unit (object ids in position order) fully coloured, no two alike; `need` units where the book has spares."""

    units: list[Group] = Field(min_length=2, max_length=50)
    inks: list[Ink] = Field(min_length=1, max_length=8)
    unordered: bool = False  # red then white is the same as white then red
    need: int | None = Field(default=None, ge=1, le=50)
    rotations: bool = False  # a turned copy (a windmill) is the same colouring
    # The colourings allowed, each one ink or None (blank) per position; units may then be partly coloured.
    sets: list[list[Ink | None]] | None = Field(default=None, min_length=1, max_length=50)

    @model_validator(mode="after")
    def _enough(self) -> Distinct:
        if len({len(u) for u in self.units}) != 1:
            raise ValueError("every unit of distinct has the same number of objects")
        n, k = len(self.inks), len(self.units[0])
        ways = math.comb(n + k - 1, k) if self.unordered else n**k
        if self.sets is not None:
            if any(len(x) != k for x in self.sets):
                raise ValueError("each of distinct's sets has one entry for each position")
            ways = len(self.sets)
        if (self.need or len(self.units)) > min(ways, len(self.units)):
            raise ValueError("there are not enough different ways, or units, to colour")
        return self


class PerGroup(_Model):
    """Each group holds exactly `each` of each ink and nothing else, or is wholly one ink out of `one_of`."""

    groups: list[Group] = Field(min_length=1, max_length=50)
    each: dict[Ink, int] | None = None
    one_of: list[Ink] | None = Field(default=None, alias="oneOf", min_length=1, max_length=8)

    @model_validator(mode="after")
    def _one(self) -> PerGroup:
        if (self.each is None) == (self.one_of is None):
            raise ValueError("per_group has exactly one of each or one_of")
        if self.each is not None:
            if any(n < 0 for n in self.each.values()):
                raise ValueError("counts must not be negative")
            if any(sum(self.each.values()) > len(g) for g in self.groups):
                raise ValueError("counts need more targets than there are")
        return self


class UnitCounts(_Model):
    """Each unit (a grid) has one of the listed numbers of parts coloured, the numbers used once each, in any order."""

    units: list[Group] = Field(min_length=1, max_length=20)
    counts: list[Annotated[int, Field(ge=0, le=200)]] = Field(min_length=1, max_length=20)

    @model_validator(mode="after")
    def _match(self) -> UnitCounts:
        if len(self.units) != len(self.counts):
            raise ValueError("unit_counts has one number for each unit")
        if any(n > len(u) for n, u in zip(sorted(self.counts), sorted(self.units, key=len), strict=True)):
            raise ValueError("counts need more targets than there are")
        return self


class AnyInk(_Model):
    """This many coloured, all in one ink of the pupil's choice other than those in `not`."""

    count: int = Field(ge=1, le=200)
    not_: list[Ink] = Field(default_factory=list[Ink], alias="not", max_length=13)


class ColourRule(_Model):
    ids: dict[str, Ink] | None = None
    counts: dict[Ink, int] | None = None
    compare: tuple[Ink, Literal[">", "<", "=", "<=", ">="], Ink] | None = None
    total: int | None = Field(default=None, ge=1, le=200)
    count_range: dict[Ink, InkRange] | None = Field(default=None, alias="countRange")
    same: list[Group] | None = Field(default=None, min_length=1, max_length=50)  # one colour within each group
    differ: bool = False  # and, with `same`, a different colour for each group
    distinct: Distinct | None = None
    per_group: PerGroup | None = Field(default=None, alias="perGroup")
    among: list[Ident] | None = Field(default=None, min_length=1, max_length=200)  # which targets are counted
    parity: dict[Ink, Literal["even", "odd"]] | None = Field(default=None, min_length=1, max_length=8)
    unit_counts: UnitCounts | None = Field(default=None, alias="unitCounts")
    any_ink: AnyInk | None = Field(default=None, alias="anyInk")

    @model_validator(mode="after")
    def _one(self) -> ColourRule:
        kinds = (self.ids, self.counts, self.compare, self.count_range, self.same, self.distinct, self.per_group)
        if sum(x is not None for x in (*kinds, self.parity, self.unit_counts, self.any_ink)) != 1:
            raise ValueError(
                "a colour rule has exactly one of ids, counts, compare, count_range, same, distinct, per_group, "
                "parity, unit_counts or any_ink"
            )
        if self.total is not None and self.compare is None:
            raise ValueError("total goes with compare")
        if self.differ and self.same is None:
            raise ValueError("differ goes with same")
        if self.counts is not None and any(n < 0 for n in self.counts.values()):
            raise ValueError("counts must not be negative")
        if self.compare is not None and self.compare[0] == self.compare[2]:
            raise ValueError("compare needs two different inks")
        return self

    def inks(self) -> set[str]:
        """The inks the rule names."""
        if self.ids is not None:
            return set(self.ids.values())
        if self.counts is not None:
            return set(self.counts)
        if self.count_range is not None:
            return set(self.count_range)
        if self.compare is not None:
            return {self.compare[0], self.compare[2]}
        if self.distinct is not None:
            return set(self.distinct.inks)
        if self.per_group is not None:
            return set(self.per_group.each or self.per_group.one_of or [])
        if self.parity is not None:
            return set(self.parity)
        return set()

    def covers(self, targets: Sequence[str]) -> set[str]:
        """The targets the rule has a say about: all of them for a count or comparison with no `among`."""
        return self.ids_used() or set(targets)

    def ids_used(self) -> set[str]:
        groups = self.same or (self.distinct.units if self.distinct else None)
        groups = groups or (self.unit_counts.units if self.unit_counts else None)
        groups = groups or (self.per_group.groups if self.per_group else [])
        return {*(self.ids or {}), *(self.among or []), *(i for g in groups for i in g)}


class ColourTask(_Task):
    id: Ident
    type: Literal["colour"] = "colour"
    targets: list[Ident] = Field(min_length=1, max_length=200)
    rule: ColourRule | Annotated[list[ColourRule], Field(min_length=1, max_length=8)] | Literal["any"] = "any"
    others: Literal["blank", "ignore"] = "blank"
    optional: list[Ident] = Field(default_factory=list[Ident], max_length=200)  # coloured or blank, either is right
    allow_blank: bool = Field(default=False, alias="allowBlank")  # nothing coloured can be the answer
    pen_lines: bool = Field(default=False, alias="penLines")  # going over a printed line in pen colours it

    def rules(self) -> list[ColourRule]:
        return [] if self.rule == "any" else [self.rule] if isinstance(self.rule, ColourRule) else self.rule


class CountRange(_Model):
    min: int = Field(ge=1, le=30)
    max: int = Field(ge=1, le=30)

    @model_validator(mode="after")
    def _order(self) -> CountRange:
        if self.min > self.max:
            raise ValueError("count min must be <= max")
        return self


class Relation(_Model):
    """How many are in one region (or a number) against another, and by how many."""

    a: Ident | Annotated[int, Field(ge=0, le=30)]
    op: Literal[">", "<", "=", "<=", ">="]
    b: Ident | Annotated[int, Field(ge=0, le=30)]
    diff: int | None = Field(default=None, ge=0, le=30)


class InkAt(_Model):
    """The colours of the marks in a region: all of these, or only ones from among these."""

    inks: list[Ink] = Field(min_length=1, max_length=8)
    all: bool = False


class Relative(_Model):
    than: int = Field(ge=0, le=30)
    is_: Literal["more", "fewer"] = Field(alias="is")


class SignCheck(_Model):
    """A sign box beside a drawing: `total` against `weight` times the number drawn (6 kg against 5 kg balls)."""

    total: int = Field(ge=0, le=1000)
    weight: int = Field(default=1, ge=1, le=1000)


class PlaceTask(_Task):
    id: Ident
    type: Literal["place"] = "place"
    region: Ident
    count: Annotated[int, Field(ge=0, le=30)] | CountRange | None = None
    ink: Ink | None = None
    mark: Literal["mark", "stroke"] = "mark"
    also: list[Annotated[int, Field(ge=0, le=30)]] = Field(default_factory=list[int], max_length=10)  # also right
    relate: list[Relation] = Field(default_factory=list["Relation"], max_length=12)  # between regions' counts
    ink_at: dict[Ident, InkAt] = Field(default_factory=dict[str, "InkAt"], alias="inkAt", max_length=20)
    allow_blank: bool = Field(default=False, alias="allowBlank")
    relative: Relative | None = None  # strictly more or fewer than a number, in place of `count`
    offer_none: bool = Field(default=False, alias="offerNone")  # a None button: nothing as a deliberate answer
    axis: Literal["flat", "upright"] | None = None  # which way each mark lies (sticks)
    sign: SignCheck | None = None

    @model_validator(mode="after")
    def _one(self) -> PlaceTask:
        if self.count == 0 and not self.offer_none:
            raise ValueError("a count of 0 needs offer_none")
        if self.relative is not None and self.count is not None:
            raise ValueError("a place task has one of count or relative")
        if self.relative and self.relative.is_ == "fewer" and self.relative.than < (1 if self.allow_blank else 2):
            raise ValueError("nothing could be drawn that is fewer than that")
        return self


class SelectTask(_Task):
    id: Ident
    type: Literal["select"] = "select"
    targets: list[Ident] = Field(min_length=1, max_length=200)
    correct: list[Ident] | None = None
    count: Annotated[int, Field(ge=0, le=30)] | InkRange | None = None  # any this many, in place of `correct`
    mark: Literal["ring", "tick", "cross", "underline", "any"] = "any"
    marks: dict[Ident, Literal["tick", "cross"]] | None = None  # which each needs, told apart by shape
    inks: dict[Ident, Ink] = Field(default_factory=dict[str, Ink], max_length=200)  # the colour to mark it with
    any_of: list[Group] | None = Field(default=None, alias="anyOf", min_length=1, max_length=20)  # any one set
    optional: list[Ident] = Field(default_factory=list[Ident], max_length=200)  # picked or not, either is right
    subset_of: Group | None = Field(default=None, alias="subsetOf")  # any `min` or more of these and nothing else
    min: int = Field(default=1, ge=1, le=50)


class JoinPair(_Model):
    a: Ident
    b: Ident
    ink: Ink | None = None  # the colour this line or arrow must be


class JoinOrder(_Model):
    """Arrows derived from a ranking: from each lower rank to each higher, none between equals."""

    rank: dict[Ident, int] = Field(min_length=2, max_length=20)
    require: Literal["all", "cover"] = "all"  # every such arrow, or at least those between neighbouring ranks
    given: list[tuple[Ident, Ident]] = Field(default_factory=list[tuple[str, str]], max_length=100)  # printed


class JoinRelations(_Model):
    """A colour for each relation between two sizes ("red for not more than"): every pair it holds for is joined."""

    sizes: dict[Ident, int] = Field(min_length=2, max_length=10)
    inks: dict[Ink, Literal[">", "<", "=", "<=", ">="]] = Field(min_length=1, max_length=4)


class JoinCombos(_Model):
    """Different choices of one card from each slot (a meal: main, side, pudding)."""

    slots: list[Group] = Field(min_length=2, max_length=5)
    distinct: int = Field(ge=1, le=20)

    @model_validator(mode="after")
    def _enough(self) -> JoinCombos:
        cards = [i for slot in self.slots for i in slot]
        if len(cards) != len(set(cards)):
            raise ValueError("a card is in one slot")
        if self.distinct > math.prod(len(slot) for slot in self.slots):
            raise ValueError("there are not that many different choices")
        return self


class JoinTask(_Task):
    """Lines between `left` and `right`, or, with `sets` and the other rules, between any cards."""

    id: Ident
    type: Literal["join"] = "join"
    left: list[Ident] = Field(default_factory=list[Ident], max_length=50)
    right: list[Ident] = Field(default_factory=list[Ident], max_length=50)
    sets: list[Group] | None = Field(default=None, min_length=1, max_length=20)
    pairs: list[tuple[Ident, Ident] | JoinPair] | None = None
    by: Literal["group", "kind", "fill"] | None = None
    one_to_one: bool = Field(default=False, alias="oneToOne")
    groups: list[Group] | None = Field(default=None, min_length=1, max_length=20)  # each ends up connected
    directed: bool = False  # an arrow, from where the line starts to where it ends
    order: JoinOrder | None = None
    relations: JoinRelations | None = None
    combos: JoinCombos | None = None
    open: bool = False  # any line between two different sets counts; never wrong
    required: list[tuple[Ident, Ident]] | None = None  # left and right: all of these, and only `optional` besides
    optional: list[tuple[Ident, Ident]] = Field(default_factory=list[tuple[str, str]], max_length=200)
    values: dict[Ident, int] | None = None  # with `total`: any pair of cards adding up to it
    total: int | None = Field(default=None, ge=0, le=10000)
    cover: Literal["left", "both"] = "left"  # who must end up with a line
    per_target: dict[Ident, Annotated[int, Field(ge=0, le=50)]] | Literal["equal"] | None = Field(
        default=None, alias="perTarget"
    )
    printed: dict[Ident, Annotated[int, Field(ge=0, le=50)]] = Field(default_factory=dict[str, int])  # lines there

    @property
    def plain(self) -> bool:
        """The original two-sided join."""
        return bool(self.left)

    def cards(self) -> list[str]:
        if self.plain:
            return [*self.left, *self.right]
        found = [i for g in [*(self.sets or []), *(self.groups or [])] for i in g]
        found += [*(self.order.rank if self.order else []), *(self.relations.sizes if self.relations else [])]
        found += [i for slot in (self.combos.slots if self.combos else []) for i in slot]
        found += [i for a, b, _ in self.wanted() for i in (a, b)]
        return list(dict.fromkeys(found))

    def wanted(self) -> list[tuple[str, str, str | None]]:
        return [(p.a, p.b, p.ink) if isinstance(p, JoinPair) else (*p, None) for p in self.pairs or []]

    @model_validator(mode="after")
    def _check(self) -> JoinTask:
        modes = (
            self.pairs is not None,
            self.by is not None,
            self.groups is not None,
            self.order is not None,
            self.relations is not None,
            self.combos is not None,
            self.open,
            self.required is not None,
            self.total is not None,
        )
        if sum(modes) != 1:
            raise ValueError(
                "a join needs exactly one of pairs, by, groups, order, relations, combos, open, required or total"
            )
        if self.pairs is not None and not self.pairs:
            raise ValueError("pairs must not be empty")
        if self.plain or self.right:
            if not self.left or not self.right or self.sets is not None:
                raise ValueError("a join has left and right, or else sets")
            if set(self.left) & set(self.right):
                raise ValueError("an object cannot be on both sides of a join")
            if all(x is None for x in (self.pairs, self.by, self.required, self.total)) or self.directed:
                raise ValueError("left and right go with pairs, by, required or total, and no arrows")
            named = [*(self.required or []), *self.optional]
            if any(a not in self.left or b not in self.right for a, b in named):
                raise ValueError("required and optional pairs must name a left and a right id")
            if self.total is not None and (self.values is None or not set(self.cards()) <= set(self.values)):
                raise ValueError("total needs the value of every card")
            if isinstance(self.per_target, dict) and not set(self.per_target) <= set(self.cards()):
                raise ValueError("per_target names cards of the join")
            if any(a not in self.left or b not in self.right or ink for a, b, ink in self.wanted()):
                raise ValueError("pairs must name a left and a right id")
        else:
            if self.by is not None or self.one_to_one:
                raise ValueError("by and oneToOne go with left and right")
            extra = (self.required, self.total, self.per_target, self.optional or None, self.printed or None)
            if any(x is not None for x in extra) or self.cover != "left":
                raise ValueError("required, optional, total, cover, per_target and printed go with left and right")
            if self.open and (self.sets is None or len(self.sets) < 2):
                raise ValueError("an open join needs at least two sets")
            if any(len(g) < 2 for g in self.groups or []):
                raise ValueError("a group has at least two cards")
            if (self.order or self.relations) and not self.directed:
                raise ValueError("order and relations are arrows: set directed")
            if self.sets is not None and self.pairs is not None:
                cards = {i for g in self.sets for i in g}
                if any(a not in cards or b not in cards or a == b for a, b, _ in self.wanted()):
                    raise ValueError("pairs must name two cards of the sets")
        if self.order is not None and any(i not in self.order.rank for pair in self.order.given for i in pair):
            raise ValueError("given arrows join ranked cards")
        return self


class LineNode(_Model):
    id: Ident  # a scene object
    symbol: str | None = Field(default=None, max_length=16)  # equal symbols stand for equal numbers
    given: int | None = Field(default=None, ge=0, le=15000)


class LinesumTask(_Task):
    """Number each node so that every line adds up to the total; any solution passes."""

    id: Ident
    type: Literal["linesum"] = "linesum"
    nodes: list[LineNode] = Field(min_length=2, max_length=20)
    lines: list[Group] = Field(min_length=1, max_length=20)
    total: int = Field(ge=0, le=15000)
    min: int = Field(default=1, ge=0, le=15000)
    values: list[int] | None = None  # the numbers to use, each as often as it is listed
    repeat: dict[int, Annotated[int, Field(ge=1, le=20)]] | None = None  # the numbers allowed and how often each
    same_symbol: bool = Field(default=True, alias="sameSymbol")
    print_total: bool = Field(default=True, alias="printTotal")  # the book says the total

    @model_validator(mode="after")
    def _check(self) -> LinesumTask:
        ids = [n.id for n in self.nodes]
        if len(ids) != len(set(ids)) or not {i for line in self.lines for i in line} <= set(ids):
            raise ValueError("lines join the nodes, each named once")
        if self.values is not None and len(self.values) != sum(n.given is None for n in self.nodes):
            raise ValueError("values has one number for each empty node")
        if self.repeat is not None and self.values is not None:
            raise ValueError("a line sum has values or repeat, not both")
        return self


class TraceTask(_Task):
    id: Ident
    type: Literal["trace"] = "trace"
    paths: list[Annotated[list[XY], Field(min_length=2, max_length=500)]] = Field(
        default_factory=list[list[XY]], max_length=20
    )
    tolerance: float = Field(default=30.0, gt=0, le=200)
    coverage: float = Field(default=0.8, gt=0, le=1)
    copies: int = Field(default=0, ge=0, le=20)
    ordered: bool = False
    check_copies: bool = True
    each_path: bool = Field(default=False, alias="eachPath")  # coverage is asked of every path, not of them all
    optional: list[Annotated[list[XY], Field(min_length=2, max_length=500)]] = Field(
        default_factory=list[list[XY]], max_length=20
    )  # a doubtful line: drawn or left out, either is right
    ink: Ink | None = None
    path_inks: list[Ink | None] | None = Field(default=None, alias="pathInks")  # one for each path
    any_of: list[Annotated[list[list[XY]], Field(min_length=1, max_length=20)]] | None = Field(
        default=None, alias="anyOf", min_length=1, max_length=20
    )  # whole sets of paths, any one of which is right (the two ways to finish an E)

    @model_validator(mode="after")
    def _sets(self) -> TraceTask:
        if self.any_of is not None:
            if self.paths or self.copies or self.path_inks is not None:
                raise ValueError("any_of stands alone, without paths, copies or path_inks")
            if any(len(p) < 2 or len(p) > 500 for paths in self.any_of for p in paths):
                raise ValueError("a path has 2 to 500 points")
        if self.path_inks is not None and len(self.path_inks) != len(self.paths):
            raise ValueError("path_inks has one entry for each path")
        return self


class ShadeTask(_Task):
    """Colouring in by hand: scribble the targets full without going over their edges.

    `coverage` is the share of the targets' area that must be inked, `inside` the share of everything inked that must
    lie in a target or within `edge` of one. The marking's brush is half the sheet's `line_width` unless `brush_radius` is set."""

    id: Ident
    type: Literal["shade"] = "shade"
    targets: list[Ident] = Field(min_length=1, max_length=20)
    ink: Ink | None = None
    coverage: float = Field(default=0.7, gt=0, le=1)
    inside: float = Field(default=0.85, gt=0, le=1)
    edge: float = Field(default=8.0, ge=0, le=100)


class RouteTask(_Task):
    id: Ident
    type: Literal["route"] = "route"
    corridor: list[XY] = Field(min_length=3, max_length=200)
    start: Ident
    end: Ident
    ink: Ink | None = None


class CopyCell(_Model):
    id: Ident
    region: Ident
    token: str = Field(max_length=10)  # a template of `digit_paths`
    traced: bool = False  # printed in grey, to be gone over


class CopyrowTask(_Task):
    """A row of signs and digits to copy or continue, one to a cell."""

    id: Ident
    type: Literal["copyrow"] = "copyrow"
    cells: list[CopyCell] = Field(min_length=1, max_length=30)
    check: Literal["shape", "done"] = "shape"
    ordered: bool = False  # traced cells start and run as printed


class WriteTask(_Task):
    """Words or a number sentence written on a ruled region. The player reads them (a `read` event); a reading that
    matches is right, and anything else is only `done`, because a reader that has not been tried on children must
    never call their writing wrong."""

    id: Ident
    type: Literal["write"] = "write"
    region: Ident
    accept: list[Annotated[str, Field(min_length=1, max_length=60)]] = Field(min_length=1, max_length=20)
    repeat_min: int = Field(default=1, ge=1, le=6)

    def reads(self) -> Literal["numbers", "letters"] | None:
        """What the player's reader can be asked for: it has digits or letters, no signs and no mixture."""
        kept = "".join(self.accept).replace(" ", "")
        return "numbers" if kept.isdigit() else "letters" if kept.isascii() and kept.isalpha() else None


ShapeName = Literal["square", "rectangle", "triangle", "circle", "pentagon", "hexagon", "quadrilateral"]
Span = tuple[Annotated[float, Field(ge=0, le=1000)], Annotated[float, Field(ge=0, le=1000)]]


class ShapeNeed(_Model):
    shape: ShapeName
    count: CountRange
    ink: Ink | None = None
    fill: Literal["filled", "outline"] | None = None
    fill_ink: Ink | None = Field(default=None, alias="fillInk")
    width: Span | None = None  # [least, most] in scene units
    height: Span | None = None

    @property
    def detailed(self) -> bool:
        return any(x is not None for x in (self.ink, self.fill, self.fill_ink, self.width, self.height))


class ShapeRelation(_Model):
    """One need's shapes against another's, by their places in `need`."""

    a: int = Field(ge=0, le=5)
    is_: Literal["inside", "above"] = Field(alias="is")
    b: int = Field(ge=0, le=5)


class ShapeNet(_Model):
    """Counters drawn so that the number of `plus` shapes less the number of `minus` shapes is `value`."""

    plus: ShapeName = "circle"
    minus: ShapeName = "square"
    value: int = Field(ge=-30, le=30)


class ShapesTask(_Task):
    """Simple shapes to draw: each asked for by number, extra strokes allowed."""

    id: Ident
    type: Literal["shapes"] = "shapes"
    region: Ident
    need: list[ShapeNeed] = Field(default_factory=list[ShapeNeed], max_length=6)
    net: ShapeNet | None = None
    order: list[Ink | ShapeName] | None = Field(default=None, min_length=2, max_length=8)  # left to right, repeating
    relations: list[ShapeRelation] = Field(default_factory=list[ShapeRelation], max_length=12)

    @model_validator(mode="after")
    def _check(self) -> ShapesTask:
        if bool(self.need) == (self.net is not None):
            raise ValueError("a shapes task has need or net")
        if any(r.a >= len(self.need) or r.b >= len(self.need) or r.a == r.b for r in self.relations):
            raise ValueError("relations join two different needs")
        if self.order and len({x in INKS for x in self.order}) != 1:
            raise ValueError("an order is all inks or all shapes")
        return self


class PointsTask(_Task):
    """Marks at unprinted places and nowhere else: lattice dots, a square in each right angle, or, with `cards`,
    a line from each card to its height on a scale. Every mark on the sheet counts."""

    id: Ident
    type: Literal["points"] = "points"
    points: list[XY] = Field(min_length=1, max_length=50)
    tolerance: float = Field(default=25.0, gt=0, le=100)
    mark: Literal["dot", "corner"] = "dot"
    cards: list[Ident] | None = None  # one for each point: the line starts there and ends at the point

    @model_validator(mode="after")
    def _match(self) -> PointsTask:
        if self.cards is not None and len(self.cards) != len(self.points):
            raise ValueError("cards has one for each point")
        return self


class ContainersTask(_Task):
    """A rule over what is drawn or stamped in several places at once; any layout that meets it passes."""

    id: Ident
    type: Literal["containers"] = "containers"
    regions: list[Ident] = Field(min_length=2, max_length=20)
    sum: int | None = Field(default=None, ge=1, le=200)
    parity: Literal["even", "odd"] | None = None  # of each place's number
    different: bool = False  # no two places hold the same number
    allowed: list[Annotated[int, Field(ge=0, le=30)]] | None = Field(default=None, min_length=1, max_length=20)
    filled: Annotated[int, Field(ge=1, le=20)] | None = None  # this many places are not empty

    @model_validator(mode="after")
    def _some(self) -> ContainersTask:
        if len(set(self.regions)) != len(self.regions):
            raise ValueError("regions must not repeat")
        if self.filled is not None and self.filled > len(self.regions):
            raise ValueError("filled is more than the regions")
        if self.sum is None and not (self.parity or self.different or self.allowed or self.filled):
            raise ValueError("a containers task needs a rule")
        return self


class ClustersTask(_Task):
    """Groups of own pictures in one undivided box (3 + 2), told apart by the gap between them."""

    id: Ident
    type: Literal["clusters"] = "clusters"
    region: Ident
    sizes: list[Annotated[int, Field(ge=1, le=20)]] = Field(min_length=2, max_length=4)


class CopyTask(_Task):
    """Copy printed shapes, or columns of dots, into blank space without tracing them."""

    id: Ident
    type: Literal["copy"] = "copy"
    model: list[Ident] = Field(min_length=1, max_length=100)
    area: Ident
    ink: Literal["match", "any"] = "any"  # match: each stroke in the fill colour of the part it copies
    dots: bool = False  # the model is columns of dots: the number in each column is what counts
    scale: Annotated[float, Field(gt=0, le=4)] | None = None  # the size asked for; None: any size
    tolerance: float = Field(default=0.08, gt=0, le=0.25)  # as a share of the copy's longer side


class PortionTask(_Task):
    """Colour part of an unmarked strip or line: any stretch of the right length."""

    id: Ident
    type: Literal["portion"] = "portion"
    target: Ident
    fraction: float | None = Field(default=None, gt=0, le=1)
    length: float | None = Field(default=None, gt=0, le=1000)  # scene units, in place of `fraction`
    tolerance: float = Field(default=25.0, gt=0, le=100)  # scene units either way
    ink: Ink | None = None

    @model_validator(mode="after")
    def _one(self) -> PortionTask:
        if (self.fraction is None) == (self.length is None):
            raise ValueError("a portion has one of fraction or length")
        return self


class BridgeTask(_Task):
    """One straight line from one printed line to another, at right angles to them: anywhere along them."""

    id: Ident
    type: Literal["bridge"] = "bridge"
    lines: tuple[Ident, Ident]
    angle: float = Field(default=10.0, gt=0, le=30)  # degrees off square


class GroupGiven(_Model):
    """A loop the page prints: drawn already and locked. `coin` says its coin is printed too."""

    ids: list[Ident] = Field(min_length=1, max_length=20)
    coin: bool = False


class GroupTask(_Task):
    """Loops drawn round groups of a stated size or mix (MEP `ring-groups`); any choice of which things go together
    passes, and there must be as many loops as can be made."""

    id: Ident
    type: Literal["group"] = "group"
    targets: list[Ident] = Field(min_length=2, max_length=100)
    size: int | None = Field(default=None, ge=2, le=20)
    mix: dict[str, Annotated[int, Field(ge=1, le=20)]] | None = Field(default=None, min_length=1, max_length=8)
    per_kind: bool = False
    exchange: Ident | None = None  # the stamp kind: one coin beside each loop
    given: list[GroupGiven] = Field(default_factory=list[GroupGiven], max_length=20)

    @model_validator(mode="after")
    def _one(self) -> GroupTask:
        if (self.size is None) == (self.mix is None):
            raise ValueError("a group task has one of size or mix")
        if self.per_kind and self.size is None:
            raise ValueError("per_kind goes with size")
        if len(set(self.targets)) != len(self.targets):
            raise ValueError("targets must not repeat")
        return self


Task = Annotated[
    ColourTask
    | PlaceTask
    | SelectTask
    | JoinTask
    | TraceTask
    | RouteTask
    | ShadeTask
    | LinesumTask
    | CopyrowTask
    | WriteTask
    | ShapesTask
    | GroupTask
    | PointsTask
    | ContainersTask
    | ClustersTask
    | CopyTask
    | PortionTask
    | BridgeTask,
    Field(discriminator="type"),
]


class Stamp(_Model):
    kind: Ident


class CanvasParams(_Model):
    scene: Scene
    tools: list[Literal["pen", "fill", "stamp", "eraser"]] = Field(min_length=1, max_length=4)
    inks: list[Ink] = Field(min_length=1, max_length=13)
    tasks: list[Task] = Field(min_length=1, max_length=8)
    stamp: Stamp | None = None
    instruction: str = Field(default="", max_length=500)
    line_width: float | None = Field(default=None, gt=0, le=80)  # the pencil's, when not the component's own
    tolerances: Tolerances | None = None

    @model_validator(mode="after")
    def _refs(self) -> CanvasParams:
        if len(set(self.tools)) != len(self.tools) or len(set(self.inks)) != len(self.inks):
            raise ValueError("tools and inks must not repeat")
        if (self.stamp is not None) != ("stamp" in self.tools):
            raise ValueError("stamp is given exactly when the stamp tool is")
        if len({t.id for t in self.tasks}) != len(self.tasks):
            raise ValueError("task ids must be unique")
        # A kept choice or a typed number does not say which task it answers.
        if sum(isinstance(t, JoinTask) and t.combos is not None for t in self.tasks) > 1:
            raise ValueError("a sheet has one task of choices")
        nodes = [n.id for t in self.tasks if isinstance(t, LinesumTask) for n in t.nodes]
        if len(nodes) != len(set(nodes)):
            raise ValueError("line-sum diagrams do not share nodes")
        objects = {o.id for o in self.scene.objects}
        regions = {r.id for r in self.scene.regions}
        for task in self.tasks:
            used: list[str] = []
            if isinstance(task, ColourTask):
                used = [*task.targets]
                if not set(task.optional) <= set(task.targets):
                    raise ValueError("optional ids must be targets")
                for rule in task.rules():
                    if not rule.ids_used() <= set(task.targets):
                        raise ValueError("a rule's ids must be targets")
                    if rule.counts is not None and sum(rule.counts.values()) > len(rule.among or task.targets):
                        raise ValueError("counts need more targets than there are")
                    least = sum(r.min for r in (rule.count_range or {}).values())
                    if least > len(rule.among or task.targets):
                        raise ValueError("count_range needs more targets than there are")
                    if rule.total is not None and rule.total > len(rule.among or task.targets):
                        raise ValueError("total is more than the targets")
                    if not rule.inks() <= set(self.inks):
                        raise ValueError("the rule uses an ink that is not offered")
            elif isinstance(task, PlaceTask):
                if task.region not in regions:
                    raise ValueError(f"unknown region {task.region!r}")
                named = [e for r in task.relate for e in (r.a, r.b) if isinstance(e, str)]
                if missing := [i for i in [*named, *task.ink_at] if i not in regions]:
                    raise ValueError(f"unknown regions {missing}")
                if not {i for at in task.ink_at.values() for i in at.inks} <= set(self.inks):
                    raise ValueError("the rule uses an ink that is not offered")
            elif isinstance(task, ShadeTask):
                used = [*task.targets]
                if task.ink is not None and task.ink not in self.inks:
                    raise ValueError("the rule uses an ink that is not offered")
                if any(o.id in used and (o.line or len(o.shape) < 3) for o in self.scene.objects):
                    raise ValueError("only closed shapes can be coloured in")
            elif isinstance(task, SelectTask):
                used = [*task.targets]
                _check_select(task, self.inks)
                if task.correct is not None and not (task.correct and set(task.correct) <= set(task.targets)):
                    raise ValueError("correct must be a non-empty subset of targets")
                if task.count is not None:
                    if task.correct is not None:
                        raise ValueError("a select has one of correct or count")
                    most = task.count if isinstance(task.count, int) else task.count.max
                    if most > len(task.targets):
                        raise ValueError("count is more than the targets")
            elif isinstance(task, JoinTask):
                used = task.cards()
                if not {ink for *_, ink in task.wanted() if ink} | set(
                    task.relations.inks if task.relations else []
                ) <= set(self.inks):
                    raise ValueError("the rule uses an ink that is not offered")
            elif isinstance(task, LinesumTask):
                used = [n.id for n in task.nodes]
            elif isinstance(task, CopyrowTask):
                if len({c.id for c in task.cells}) != len(task.cells):
                    raise ValueError("cell ids must be unique")
                # A stroke goes to one cell, so the second of two on one region could never be filled.
                if len({c.region for c in task.cells}) != len(task.cells):
                    raise ValueError("each cell has its own region")
                if missing := [c.region for c in task.cells if c.region not in regions]:
                    raise ValueError(f"unknown regions {missing}")
                if missing := [c.token for c in task.cells if c.token not in _DIGITS]:
                    raise ValueError(f"no template for {missing}")
            elif isinstance(task, WriteTask | ShapesTask | ClustersTask):
                if task.region not in regions:
                    raise ValueError(f"unknown region {task.region!r}")
            elif isinstance(task, ContainersTask):
                if missing := [i for i in task.regions if i not in regions]:
                    raise ValueError(f"unknown regions {missing}")
            elif isinstance(task, CopyTask):
                if task.area not in regions:
                    raise ValueError(f"unknown region {task.area!r}")
                used = [*task.model]
            elif isinstance(task, PortionTask):
                used = [task.target]
            elif isinstance(task, BridgeTask):
                used = [*task.lines]
                if any(o.id in used and (not o.line or len(o.shape) < 2) for o in self.scene.objects):
                    raise ValueError("a bridge joins two printed lines")
            elif isinstance(task, PointsTask):
                used = list(task.cards or [])
            elif isinstance(task, TraceTask):
                for k in range(1, task.copies + 1):
                    if f"{task.id}-copy{k}" not in regions:
                        raise ValueError(f"missing freehand cell region {task.id}-copy{k}")
            elif isinstance(task, GroupTask):
                used = [*task.targets]
                _check_group(self, task)
            else:
                used = [task.start, task.end]
            unknown = [i for i in used if i not in objects]
            if unknown:
                raise ValueError(f"unknown object ids {unknown}")
        return self


def _check_select(task: SelectTask, offered: Sequence[str]) -> None:
    rules = (task.correct, task.count, task.marks, task.any_of, task.subset_of)
    if sum(x is not None for x in rules) > 1:
        raise ValueError("a select has one of correct, count, marks, any_of or subset_of")
    named = {*(task.marks or {}), *task.inks, *task.optional, *(task.subset_of or [])}
    named.update(i for group in task.any_of or [] for i in group)
    if not named <= set(task.targets):
        raise ValueError("a select's ids must be targets")
    if task.marks is not None and not task.marks:
        raise ValueError("marks must not be empty")
    if not set(task.inks.values()) <= set(offered):
        raise ValueError("the rule uses an ink that is not offered")
    if task.subset_of is not None and task.min > len(task.subset_of):
        raise ValueError("min is more than subset_of holds")


def _ink_of_kind(params: CanvasParams, ident: str) -> str:
    return next(o.kind for o in params.scene.objects if o.id == ident)


def _check_group(params: CanvasParams, task: GroupTask) -> None:
    kinds = {o.id: o.kind for o in params.scene.objects}
    if not set(task.targets) <= set(kinds):
        return  # reported as unknown ids
    if task.exchange is not None and (params.stamp is None or params.stamp.kind != task.exchange):
        raise ValueError("exchange needs the stamp tool with that kind")
    # A coin stamped for one task would also count as a thing placed or picked for another.
    if task.exchange is not None and any(isinstance(t, PlaceTask | SelectTask) for t in params.tasks):
        raise ValueError("a sheet with coins has no placing or picking task")
    seen: set[str] = set()
    for loop in task.given:
        ids = set(loop.ids)
        if len(ids) != len(loop.ids) or ids & seen or not ids <= set(task.targets):
            raise ValueError("given loops hold different targets")
        seen |= ids
        objects = {o.id: o for o in params.scene.objects}
        outline = _given_loop(objects, loop.ids)
        if any(_inside(_centre(objects[i].shape), outline) for i in set(task.targets) - ids):
            raise ValueError("a printed loop goes round its own group and nothing else")
        if task.size is not None:
            if len(ids) != task.size or (task.per_kind and len({kinds[i] for i in ids}) != 1):
                raise ValueError("a given loop holds exactly one group")
        else:
            mix = task.mix or {}
            by_kind = Counter(kinds[i] for i in ids)
            # A mix by colour cannot be checked before anything is coloured: only its size is.
            if len(ids) != sum(mix.values()) or (not set(mix) <= set(INKS) and dict(by_kind) != mix):
                raise ValueError("a given loop holds exactly one group")
    if task.mix is not None:
        inks = [key for key in task.mix if key in INKS]
        if inks and len(inks) != len(task.mix):
            raise ValueError("a mix is all inks or all kinds")
        if inks and not set(inks) <= set(params.inks):
            raise ValueError("the rule uses an ink that is not offered")
    # With a mix of inks the colouring comes first, so only the numbers of things can be checked here.
    if task.mix is not None and set(task.mix) <= set(INKS):
        most = len(task.targets) // sum(task.mix.values())
    else:
        most = _most_loops(task, Counter(kinds[i] for i in task.targets))
    if most <= len(task.given):
        raise ValueError("there is no loop left to draw")


def _most_loops(task: GroupTask, have: Mapping[str, int]) -> int:
    """How many loops there can be, from how many things there are of each kind (or ink, for a mix of inks)."""
    if task.mix is not None:
        return min(have.get(key, 0) // n for key, n in task.mix.items())
    size = cast("int", task.size)
    return sum(n // size for n in have.values()) if task.per_kind else sum(have.values()) // size


def _given_loop(objects: Mapping[str, SceneObject], ids: Sequence[str]) -> list[Point]:
    """The outline a printed loop is drawn with: a box round its things."""
    x0, y0, x1, y1 = _box([p for i in ids for p in objects[i].shape])
    return [(x0 - 8, y0 - 8), (x1 + 8, y0 - 8), (x1 + 8, y1 + 8), (x0 - 8, y1 + 8)]


def _shown(task: Task) -> dict[str, Any]:
    """What the board must know to take a task's answer: never which answer is right."""
    out: dict[str, Any] = {"id": task.id, "type": task.type}
    if isinstance(task, JoinTask):
        if task.directed:
            out["directed"] = True
        if task.order and task.order.given:
            out["given"] = [list(pair) for pair in task.order.given]
        if task.combos:
            out["slots"] = [list(slot) for slot in task.combos.slots]
    elif isinstance(task, CopyrowTask):
        out["cells"] = [{"id": c.id, "region": c.region, "token": c.token, "traced": c.traced} for c in task.cells]
    elif isinstance(task, WriteTask):
        out["region"] = task.region
        if reads := task.reads():
            out["reads"] = reads
    elif isinstance(task, ShapesTask | ClustersTask):
        out["region"] = task.region
    elif isinstance(task, PlaceTask):
        # Offered on every sheet of such a round, so neither says what is right.
        if task.offer_none:
            out["none"] = True
        if task.sign:
            out["sign"] = True
    elif isinstance(task, GroupTask):
        out["targets"] = list(task.targets)
    elif isinstance(task, LinesumTask):
        out["nodes"] = [n.model_dump(exclude_none=True) for n in task.nodes]
        out["lines"] = [list(line) for line in task.lines]
        if task.print_total:
            out["total"] = task.total
    return out


def stimulus(params: CanvasParams) -> dict[str, Any]:
    """What the browser is given: the printed scene and task names, never an answer, rule, pair, count or group."""
    scene = {
        "size": list(SIZE),
        "objects": [
            {
                "id": o.id,
                "kind": o.kind,
                "shape": [list(p) for p in o.shape],
                **({"line": True} if o.line else {}),
                **({"fill": o.fill} if o.fill else {}),
                **({"label": o.label} if o.label else {}),
                **({"labelFrom": o.label_from} if o.label_from else {}),
                **({"art": o.art} if o.art else {}),
                **({"hidden": True} if o.hidden else {}),
                **({"priority": o.priority} if o.priority else {}),
            }
            for o in params.scene.objects
        ],
        "regions": [
            {"id": r.id, "polygon": [list(p) for p in r.polygon], **({"hidden": True} if r.hidden else {})}
            for r in params.scene.regions
        ],
    }
    out: dict[str, Any] = {
        "kind": "pen_canvas",
        "scene": scene,
        "tools": list(params.tools),
        "inks": list(params.inks),
        "instruction": params.instruction,
        "tasks": [_shown(t) for t in params.tasks],
    }
    # A cell to go over carries its grey lines; the player needs no templates of its own for them.
    regions = {r.id: r.polygon for r in params.scene.regions}
    by_id = {o.id: o for o in params.scene.objects}
    for shown, task in zip(out["tasks"], params.tasks, strict=True):
        if isinstance(task, GroupTask) and task.given:
            shown["given"] = [
                {"loop": [list(p) for p in _given_loop(by_id, g.ids)], "coin": g.coin} for g in task.given
            ]
        if isinstance(task, CopyrowTask):
            for cell, c in zip(shown["cells"], task.cells, strict=True):
                if c.traced:
                    cell["paths"] = [[list(p) for p in path] for path in _in_cell(c.token, regions[c.region])]
    if params.stamp:
        out["stamp"] = {"kind": params.stamp.kind}
    if params.line_width is not None:
        out["line_width"] = params.line_width
    # Only says that Done may be pressed on a blank sheet, never that blank is right: any sheet of such a round says it.
    if any(isinstance(t, ColourTask | PlaceTask) and t.allow_blank for t in params.tasks):
        out["allow_blank"] = True
    # A tap crosses a thing out: the mark is in the instruction already, so this gives nothing away.
    if any(isinstance(t, SelectTask) and t.mark == "cross" and t.count is not None for t in params.tasks):
        out["tap_crosses"] = True
    return out


# --------------------------------------------------------------------------------------------------- events


class InkError(ValueError):
    """A response that cannot be read; `reason` is a fixed word."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class Stroke:
    seq: int
    t: float
    pointer: str
    ink: str
    points: tuple[Point, ...]
    duration: float
    length: float

    @property
    def end(self) -> float:
        return self.t + self.duration


@dataclass(frozen=True)
class Placed:
    seq: int
    id: str
    kind: str
    at: Point
    ink: str | None


@dataclass
class State:
    """What is on the sheet after undo, erase and clear."""

    strokes: list[Stroke] = field(default_factory=list[Stroke])
    fills: dict[str, str] = field(default_factory=dict[str, str])
    stamps: list[Placed] = field(default_factory=list[Placed])
    values: dict[str, int] = field(default_factory=dict[str, int])
    combos: list[tuple[str, ...]] = field(default_factory=list[tuple[str, ...]])
    reads: dict[str, tuple[str, frozenset[int]]] = field(default_factory=dict[str, "tuple[str, frozenset[int]]"])
    nones: set[str] = field(default_factory=set[str])  # tasks the None button answers
    signs: dict[str, str] = field(default_factory=dict[str, str])


def _number(value: object, low: float, high: float) -> float:
    if type(value) is not int and type(value) is not float:
        raise InkError("invalid_value")
    try:
        number = float(value)
    except OverflowError:
        raise InkError("invalid_value") from None
    if not math.isfinite(number) or not low <= number <= high:
        raise InkError("invalid_value")
    return number


def _whole(value: object) -> int:
    if type(value) is not int or not 0 <= value <= 10**9:
        raise InkError("invalid_value")
    return value


def _word(value: object) -> str:
    if type(value) is not str or not 0 < len(value) <= 64:
        raise InkError("invalid_value")
    return value


def _xy(value: object) -> Point:
    if not isinstance(value, (list, tuple)):
        raise InkError("invalid_value")
    pair = cast("Sequence[object]", value)
    if len(pair) < 2:
        raise InkError("invalid_value")
    return (_number(pair[0], -100, SIZE[0] + 100), _number(pair[1], -100, SIZE[1] + 100))


def replay(params: CanvasParams, response: object) -> State:
    """Read the event log into the state of the sheet; raise `InkError` for anything malformed or oversized."""
    if not isinstance(response, Mapping):
        raise InkError("invalid_value")
    body = cast("Mapping[str, object]", response)
    if body.get("kind") != "canvas" or type(body.get("version")) is not int or body.get("version") != 1:
        raise InkError("invalid_value")
    raw = body.get("events")
    if not isinstance(raw, list):
        raise InkError("invalid_value")
    events = cast("list[object]", raw)
    if len(events) > MAX_EVENTS:
        raise InkError("too_large")

    limits = _limits(params.tolerances)
    objects = {o.id for o in params.scene.objects}
    parsed: list[tuple[int, str, object]] = []
    seqs: set[int] = set()
    stamp_ids: set[str] = set()
    pen: list[tuple[float, float]] = []
    points_total = 0
    travel = 0.0
    size = 0
    for item in events:
        if not isinstance(item, Mapping):
            raise InkError("invalid_value")
        event = cast("Mapping[str, object]", item)
        seq = _whole(event.get("seq"))
        if seq in seqs:
            raise InkError("invalid_value")
        seqs.add(seq)
        t = _number(event.get("t", 0), 0, 1e12)
        kind = event.get("type")
        data: object = None
        if kind == "stroke":
            pointer = event.get("pointer")
            if pointer not in ("pen", "touch", "mouse"):
                raise InkError("invalid_value")
            ink = _word(event.get("ink"))
            if ink not in params.inks:
                raise InkError("invalid_value")
            pts = event.get("points")
            if not isinstance(pts, list) or not pts:
                raise InkError("invalid_value")
            pts = cast("list[object]", pts)
            points_total += len(pts)
            if points_total > MAX_POINTS:
                raise InkError("too_large")
            path: list[Point] = []
            duration = 0.0
            for p in pts:
                path.append(_xy(p))
                quad = cast("Sequence[object]", p)
                if len(quad) > 2:
                    duration = max(duration, _number(quad[2], 0, 1e9))
                if len(quad) > 3:
                    _number(quad[3], 0, 1)
                size += 8 * len(quad)
            length = _length(path)
            travel += length
            if travel > MAX_TRAVEL:
                raise InkError("too_large")
            data = Stroke(seq, t, cast("str", pointer), ink, tuple(path), duration, length)
            if pointer == "pen":
                pen.append((t, t + duration))
        elif kind == "value":
            node = _word(event.get("node"))
            if node not in {n.id for t in params.tasks if isinstance(t, LinesumTask) for n in t.nodes}:
                raise InkError("invalid_value")
            value = event.get("value")
            data = (node, None if value is None else _whole(value))
            size += 24
        elif kind == "combo":
            chosen = event.get("ids")
            if not isinstance(chosen, list) or not 0 < len(cast("list[object]", chosen)) <= 5:
                raise InkError("invalid_value")
            data = tuple(_word(i) for i in cast("list[object]", chosen))
            if not set(data) <= objects:
                raise InkError("invalid_value")
            size += 16 * len(data)
        elif kind == "read":
            task_id = _word(event.get("task"))
            if task_id not in {t.id for t in params.tasks if isinstance(t, WriteTask)}:
                raise InkError("invalid_value")
            text, of = event.get("text"), event.get("strokes")
            if type(text) is not str or len(text) > 200 or not isinstance(of, list):
                raise InkError("invalid_value")
            of = cast("list[object]", of)
            if len(of) > MAX_EVENTS:
                raise InkError("too_large")
            data = (task_id, text, frozenset(_whole(x) for x in of))
            size += len(text) + 8 * len(of)
        elif kind == "none":
            data = _word(event.get("task"))
            if data not in {t.id for t in params.tasks if isinstance(t, PlaceTask) and t.offer_none}:
                raise InkError("invalid_value")
        elif kind == "sign":
            task_id, value = _word(event.get("task")), event.get("value")
            if task_id not in {t.id for t in params.tasks if isinstance(t, PlaceTask) and t.sign}:
                raise InkError("invalid_value")
            if value not in ("<", ">", "="):
                raise InkError("invalid_value")
            data = (task_id, value)
        elif kind == "fill":
            target = _word(event.get("object"))
            ink = _word(event.get("ink"))
            if target not in objects or ink not in params.inks:
                raise InkError("invalid_value")
            data = (target, ink)
        elif kind == "stamp":
            ident = _word(event.get("id"))
            if params.stamp is None or event.get("kind") != params.stamp.kind:
                raise InkError("invalid_value")
            if ident in stamp_ids:
                raise InkError("invalid_value")
            stamp_ids.add(ident)
            ink_raw = event.get("ink")
            data = Placed(
                seq, ident, _word(event.get("kind")), _xy(event.get("at")), None if ink_raw is None else _word(ink_raw)
            )
        elif kind == "unstamp":
            data = _word(event.get("id"))
        elif kind == "erase":
            targets = event.get("targets")
            if not isinstance(targets, list) or len(cast("list[object]", targets)) > MAX_EVENTS:
                raise InkError("invalid_value")
            data = [_whole(x) for x in cast("list[object]", targets)]
            size += 8 * len(data)
        elif kind == "undo":
            data = _whole(event.get("target"))
        elif kind != "clear":
            raise InkError("unknown_event")
        size += 60
        parsed.append((seq, cast("str", kind), data))
    if size > MAX_BYTES or len(json.dumps([e[1] for e in parsed])) > MAX_BYTES:
        raise InkError("too_large")

    parsed.sort(key=lambda e: e[0])
    kinds = {seq: kind for seq, kind, _ in parsed}
    undone: set[int] = set()
    for _, kind, data in parsed:
        if kind == "undo":
            target = cast("int", data)
            if kinds.get(target) == "undo":
                raise InkError("invalid_value")
            undone.add(target)

    live: dict[int, tuple[str, object]] = {}
    for seq, kind, data in parsed:
        if kind == "undo" or seq in undone:
            continue
        if kind == "clear":
            live.clear()
        elif kind == "erase":
            for target in cast("list[int]", data):
                live.pop(target, None)
        elif kind == "unstamp":
            for key, (k, d) in list(live.items()):
                if k == "stamp" and cast("Placed", d).id == data:
                    del live[key]
        else:
            live[seq] = (kind, data)

    state = State()
    for kind, data in live.values():
        if kind == "value":
            node, value = cast("tuple[str, int | None]", data)
            if value is None:
                state.values.pop(node, None)
            else:
                state.values[node] = value
        elif kind == "combo":
            state.combos.append(cast("tuple[str, ...]", data))
        elif kind == "none":
            state.nones.add(cast("str", data))
        elif kind == "sign":
            task_id, value = cast("tuple[str, str]", data)
            state.signs[task_id] = value
        elif kind == "read":
            task_id, text, of = cast("tuple[str, str, frozenset[int]]", data)
            state.reads[task_id] = (text, of)
    for kind, data in live.values():
        if kind == "stroke":
            stroke = cast("Stroke", data)
            if stroke.pointer == "touch" and any(
                stroke.t <= end + limits.palm_ms and stroke.end >= start for start, end in pen
            ):
                continue
            if stroke.length < limits.noise_length and stroke.duration >= limits.tap_ms:
                continue
            state.strokes.append(stroke)
        elif kind == "fill":
            target, ink = cast("tuple[str, str]", data)
            if state.fills.get(target) == ink:
                del state.fills[target]
            else:
                state.fills[target] = ink
        elif kind == "stamp":
            state.stamps.append(cast("Placed", data))
    return state


# --------------------------------------------------------------------------------------------------- geometry


def _length(path: Sequence[Point]) -> float:
    return sum(math.dist(a, b) for a, b in itertools.pairwise(path))


def resample(path: Sequence[Point], step: float) -> list[Point]:
    """The polyline with points no further apart than `step`."""
    out = [path[0]]
    for a, b in itertools.pairwise(path):
        d = math.dist(a, b)
        n = max(1, math.ceil(d / step))
        out.extend((a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n) for k in range(1, n + 1))
    return out


def _inside(p: Point, poly: Sequence[Point]) -> bool:
    x, y = p
    inside = False
    for (x1, y1), (x2, y2) in zip(poly, [*poly[1:], poly[0]], strict=True):
        if (y1 > y) != (y2 > y) and x < x1 + (x2 - x1) * (y - y1) / (y2 - y1):
            inside = not inside
    return inside


def _segment(p: Point, a: Point, b: Point) -> float:
    dx, dy = b[0] - a[0], b[1] - a[1]
    norm = dx * dx + dy * dy
    t = 0.0 if not norm else max(0.0, min(1.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / norm))
    return math.hypot(p[0] - a[0] - t * dx, p[1] - a[1] - t * dy)


def _distance(p: Point, obj: SceneObject) -> float:
    """0 inside a closed object, else the distance to its edge."""
    shape = obj.shape
    if len(shape) == 1:
        return math.dist(p, shape[0])
    if not obj.line and len(shape) >= 3 and _inside(p, shape):
        return 0.0
    ends = shape[1:] if obj.line else [*shape[1:], shape[0]]
    return min(_segment(p, a, b) for a, b in zip(shape, ends, strict=False))


def _box(points: Sequence[Point]) -> tuple[float, float, float, float]:
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return min(xs), min(ys), max(xs), max(ys)


def _centre(points: Sequence[Point]) -> Point:
    x0, y0, x1, y1 = _box(points)
    return (x0 + x1) / 2, (y0 + y1) / 2


def _mean(points: Sequence[Point]) -> Point:
    return sum(p[0] for p in points) / len(points), sum(p[1] for p in points) / len(points)


def _share_in(stroke: Stroke, poly: Sequence[Point]) -> float:
    pts = resample(stroke.points, 5)
    return sum(_inside(p, poly) for p in pts) / len(pts)


def _near(obj_ids: Iterable[str], p: Point, objects: Mapping[str, SceneObject], pad: float) -> str | None:
    """The object within `pad` of `p`, nearest edge first then nearest centre."""
    best: tuple[int, float, float, str] | None = None
    for ident in obj_ids:
        obj = objects[ident]
        d = _distance(p, obj)
        if d <= pad:
            cand = (-obj.priority, d, math.dist(p, _centre(obj.shape)), ident)
            best = min(best, cand) if best else cand
    return best[3] if best else None


class _Cloud:
    """Points bucketed for "is anything within r of p" queries."""

    def __init__(self, points: Iterable[Point], r: float) -> None:
        self.r = r
        self.cells: dict[tuple[int, int], list[Point]] = {}
        for p in points:
            self.cells.setdefault((int(p[0] // r), int(p[1] // r)), []).append(p)

    def near(self, p: Point) -> bool:
        cx, cy = int(p[0] // self.r), int(p[1] // self.r)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for q in self.cells.get((cx + dx, cy + dy), ()):
                    if math.dist(p, q) <= self.r:
                        return True
        return False


def _axis(points: Sequence[Point]) -> float:
    """The angle of the line's main axis, 0 to 180 degrees, whichever end it was drawn from."""
    mx, my = _mean(points)
    sxx = sum((x - mx) ** 2 for x, _ in points)
    syy = sum((y - my) ** 2 for _, y in points)
    sxy = sum((x - mx) * (y - my) for x, y in points)
    return math.degrees(0.5 * math.atan2(2 * sxy, sxx - syy)) % 180


def _marks(strokes: Sequence[Stroke], limits: _Limits, merge: bool = True) -> list[list[Stroke]]:
    """Group strokes into marks: same ink, and close enough in place, time and direction (see `Tolerances`)."""
    ordered = sorted(strokes, key=lambda s: (s.t, s.seq))
    if not merge:
        return [[s] for s in ordered]
    parent = list(range(len(ordered)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    near = limits.merge_distance
    sampled = [resample(s.points, 5) for s in ordered]
    axes = [_axis(points) for points in sampled] if limits.merge_angle < 90 else []

    def alike(i: int, j: int) -> bool:
        if axes and min(abs(axes[i] - axes[j]), 180 - abs(axes[i] - axes[j])) > limits.merge_angle:
            return False
        if not limits.merge_overlap:
            return True
        short, long = sorted((i, j), key=lambda k: ordered[k].length)
        cloud = _Cloud(sampled[long], near)
        return sum(cloud.near(p) for p in sampled[short]) / len(sampled[short]) >= limits.merge_overlap

    cells: dict[tuple[int, int], dict[int, list[Point]]] = {}
    for i, stroke in enumerate(ordered):
        unlike: set[int] = set()
        for p in sampled[i]:
            cx, cy = int(p[0] // near), int(p[1] // near)
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for j, others in cells.get((cx + dx, cy + dy), {}).items():
                        other = ordered[j]
                        if j in unlike or other.ink != stroke.ink or find(i) == find(j):
                            continue
                        if stroke.t - other.end > limits.merge_ms:
                            continue
                        if any(math.dist(p, q) < near for q in others):
                            if alike(i, j):
                                parent[find(i)] = find(j)
                            else:
                                unlike.add(j)
        for p in sampled[i]:
            cell = (int(p[0] // near), int(p[1] // near))
            cells.setdefault(cell, {}).setdefault(i, []).append(p)
    groups: dict[int, list[Stroke]] = {}
    for i, stroke in enumerate(ordered):
        groups.setdefault(find(i), []).append(stroke)
    return list(groups.values())


def _covered_cells(strokes: Sequence[Stroke], limits: _Limits) -> dict[str, set[tuple[int, int]]]:
    """For each ink, the 5-unit cells a brush of `brush_radius` along its strokes reaches."""
    out: dict[str, set[tuple[int, int]]] = {}
    radius = limits.brush_radius
    reach = int(radius // 5) + 1
    disc: set[tuple[int, int]] = set()
    for stroke in strokes:
        cells = out.setdefault(stroke.ink, set())
        painted: set[tuple[int, int]] = set()
        for x, y in resample(stroke.points, 5):
            cx, cy = int(x // 5), int(y // 5)
            key = (cx, cy)
            if not limits.overpaint and key in disc and key in cells:
                continue
            disc.add(key)
            for i in range(cx - reach, cx + reach + 1):
                for j in range(cy - reach, cy + reach + 1):
                    if math.hypot(i * 5 + 2.5 - x, j * 5 + 2.5 - y) <= radius:
                        painted.add((i, j))
        cells |= painted
        if limits.overpaint:
            for ink, under in out.items():
                if ink != stroke.ink:
                    under -= painted
    return out


def _polygon_cells(poly: Sequence[Point]) -> list[tuple[int, int]]:
    """The 5-unit cells whose centre is in the polygon, by scanline."""
    _, y0, _, y1 = _box(poly)
    edges = list(zip(poly, [*poly[1:], poly[0]], strict=True))
    out: list[tuple[int, int]] = []
    for j in range(max(-20, int(y0 // 5)), min(SIZE[1] // 5 + 20, int(y1 // 5) + 1)):
        y = j * 5 + 2.5
        xs = sorted(a[0] + (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1]) for a, b in edges if (a[1] > y) != (b[1] > y))
        for left, right in zip(xs[::2], xs[1::2], strict=False):
            first = max(-20, math.ceil((left - 2.5) / 5))
            last = min(SIZE[0] // 5 + 20, math.floor((right - 2.5) / 5))
            out.extend((i, j) for i in range(first, last + 1))
    return out


# --------------------------------------------------------------------------------------------------- scoring


@dataclass
class TaskResult:
    """One task's outcome. `ok` is None when there is no rule to check (never marked wrong)."""

    id: str
    type: str
    ok: bool | None
    status: Literal["correct", "wrong", "done", "empty"]
    reason: str | None = None
    facts: dict[str, Any] = field(default_factory=dict[str, Any])
    highlight: list[str] = field(default_factory=list[str])
    score: float = 0.0  # 1 when passed, else how near: the share of the task that is right

    @property
    def passed(self) -> bool:
        return self.status in ("correct", "done")


def _overlap(found: set[Any], wanted: set[Any]) -> float:
    return len(found & wanted) / len(found | wanted) if found | wanted else 1.0


def _free(task: PlaceTask | SelectTask | ColourTask | TraceTask, done: bool, facts: dict[str, Any]) -> TaskResult:
    status: Literal["done", "empty"] = "done" if done else "empty"
    return TaskResult(task.id, task.type, None, status, None if done else "empty", facts, score=float(done))


def _judged(
    task: Task,
    reason: str | None,
    facts: dict[str, Any],
    highlight: Sequence[str] = (),
    score: float = 0.0,
) -> TaskResult:
    status: Literal["correct", "wrong", "empty"] = (
        "correct" if reason is None else "empty" if reason == "empty" else "wrong"
    )
    score = 1.0 if reason is None else 0.0 if reason == "empty" else score
    return TaskResult(task.id, task.type, reason is None, status, reason, facts, list(highlight), round(score, 3))


def _ink_on(obj: SceneObject, state: State, cover: Mapping[str, set[tuple[int, int]]], limits: _Limits) -> str | None:
    """The colour a thing has been given, if any: a fill, or enough of it scribbled over."""
    if obj.id in state.fills:
        return state.fills[obj.id]
    if obj.line or len(obj.shape) < 3 or not cover:
        return None
    cells = _polygon_cells(obj.shape)
    if not cells:
        return None
    share, ink = max((sum(c in cells_of for c in cells) / len(cells), ink) for ink, cells_of in cover.items())
    return ink if share >= limits.fill_share else None


def _split_colouring(params: CanvasParams, state: State) -> tuple[list[Stroke], list[Stroke]]:
    """On a sheet that is both coloured and looped, a stroke that stays by one thing is colouring and any other is
    part of a loop. With no colouring task every stroke may be a loop."""
    if not any(isinstance(t, ColourTask) for t in params.tasks):
        return state.strokes, state.strokes
    coloured = {i for t in params.tasks if isinstance(t, ColourTask) for i in t.targets}
    # A frame or guide round the whole picture would otherwise make every loop look like colouring.
    boxes = [_box(o.shape) for o in params.scene.objects if o.kind not in DECOR or o.id in coloured]
    within: list[Stroke] = []
    beyond: list[Stroke] = []
    for stroke in state.strokes:
        a, b, c, d = _box(stroke.points)
        near = any(x0 - 20 <= a and y0 - 20 <= b and c <= x1 + 20 and d <= y1 + 20 for x0, y0, x1, y1 in boxes)
        (within if near else beyond).append(stroke)
    return within, beyond


_COIN_REACH = 100.0  # a coin further than this from a loop is not beside it


def _loops(
    params: CanvasParams, task: GroupTask, state: State
) -> tuple[list[frozenset[str]], list[list[Point]], list[Stroke]]:
    """What each loop holds (the printed ones first), their outlines, and the strokes that close no loop."""
    objects = {o.id: o for o in params.scene.objects}
    limits = _limits(params.tolerances, task.tolerances)
    if not any(t is not None and t.ring_join is not None for t in (params.tolerances, task.tolerances)):
        limits = replace(limits, ring_join=40)
    strokes = _join_rings(_split_colouring(params, state)[1], limits)
    centres = {i: _centre(objects[i].shape) for i in task.targets}
    loops: list[frozenset[str]] = [frozenset(g.ids) for g in task.given]
    outlines = [_given_loop(objects, g.ids) for g in task.given]
    opened: list[Stroke] = []
    for stroke in strokes:
        if not _is_ring(stroke, limits):
            opened.append(stroke)
            continue
        held = frozenset(i for i, at in centres.items() if _inside(at, stroke.points))
        # A loop round nothing is ignored, and going over a loop again does not make a second one.
        if held and held not in loops:
            loops.append(held)
            outlines.append(list(stroke.points))
    return loops, outlines, opened


def _group(params: CanvasParams, task: GroupTask, state: State) -> TaskResult:
    objects = {o.id: o for o in params.scene.objects}
    limits = _limits(params.tolerances, task.tolerances)
    if not any(t is not None and t.ring_join is not None for t in (params.tolerances, task.tolerances)):
        limits = replace(limits, ring_join=40)
    printed = [frozenset(g.ids) for g in task.given]
    loops, outlines, opened = _loops(params, task, state)
    mine = loops[len(printed) :]
    facts: dict[str, Any] = {"loops": len(loops)}
    if task.mix is not None and set(task.mix) <= set(INKS):
        colour = next((t for t in params.tasks if isinstance(t, ColourTask)), None)
        inked = _limits(params.tolerances) if colour is None else _brushed(params, colour)
        # With no colouring task there is nothing to tell a scribble from a loop, so only fills give a colour.
        within = [] if colour is None else _split_colouring(params, state)[0]
        cover = _covered_cells(within, inked)
        classes = {i: _ink_on(objects[i], state, cover, inked) or objects[i].fill or "" for i in task.targets}
    else:
        classes = {i: objects[i].kind for i in task.targets}

    def fits(held: frozenset[str]) -> bool:
        if task.mix is not None:
            return dict(Counter(classes[i] for i in held)) == task.mix
        return len(held) == task.size and (not task.per_kind or len({classes[i] for i in held}) == 1)

    if task.mix is not None and set(task.mix) <= set(INKS):
        # Every loop the sheet allows once coloured, not only as many as happen to have been coloured for.
        fixed = Counter(objects[i].fill or "" for i in task.targets)
        most = min(
            len(task.targets) // sum(task.mix.values()), *((fixed[k] + fixed[""]) // n for k, n in task.mix.items())
        )
    else:
        most = _most_loops(task, Counter(classes[i] for i in task.targets))
    coins = [s.at for s in state.stamps if s.kind == task.exchange] if task.exchange else []
    if not mine and not opened and not coins:
        return _judged(task, "empty", facts, task.targets)
    wanted = max(most, 1)
    good = sum(fits(held) for held in mine)
    score = min(0.99, max(0.0, good / max(wanted - len(printed), 1)))
    for held in loops:  # printed ones too: a mix of inks is only known once they are coloured
        if not fits(held):
            return _judged(task, "wrong_group", facts, sorted(held), score)
    tally = Counter(i for held in loops for i in held)
    if twice := sorted(i for i, n in tally.items() if n > 1):
        return _judged(task, "shared", facts, twice, score)
    if len(loops) < most:
        crossing = [
            i for i in task.targets if any(_distance(p, objects[i]) == 0 for s in opened for p in resample(s.points, 5))
        ]
        if crossing:
            return _judged(task, "open_loop", facts, crossing, score)
        return _judged(task, "more_groups", facts, sorted(set(task.targets) - set(tally)), score)
    if task.exchange:
        need = [k for k in range(len(loops)) if not (k < len(printed) and task.given[k].coin)]
        others = [
            outline
            for other in params.tasks
            if isinstance(other, GroupTask) and other.id != task.id and other.exchange == task.exchange
            for outline in _loops(params, other, state)[1]
            if outline not in outlines
        ]
        if not _coins_match(coins, outlines, need, others):
            return _judged(task, "wrong_coins", facts, sorted({i for k in need for i in loops[k]}), score)
    return _judged(task, None, facts)


def _coins_match(
    coins: Sequence[Point], outlines: Sequence[Sequence[Point]], need: Sequence[int], others: Sequence[Sequence[Point]]
) -> bool:
    """One coin for each loop that needs one, each nearer its own loop than any other. A coin nearer a loop of
    another exchange task (`others`) is that task's."""

    def away(at: Point, poly: Sequence[Point]) -> tuple[float, float]:
        """How far outside the loop, then how far from its middle to settle a coin inside two."""
        edge = 0.0
        if not _inside(at, poly):
            edge = min(_segment(at, a, b) for a, b in zip(poly, [*poly[1:], poly[0]], strict=True))
        return edge, math.dist(at, _centre(poly))

    owners: list[int] = []
    for at in coins:
        ranked = sorted((away(at, poly), k) for k, poly in enumerate(outlines))
        if others and ranked and min(away(at, poly) for poly in others) < ranked[0][0]:
            continue
        if not ranked or ranked[0][0][0] > _COIN_REACH:
            return False
        if len(ranked) > 1 and ranked[0][0][0] == ranked[1][0][0]:
            return False
        owners.append(ranked[0][1])
    return sorted(owners) == sorted(need)


def _line_ink(obj: SceneObject, strokes: Sequence[Stroke], limits: _Limits) -> str | None:
    """The pen colour a printed line has been gone over in: one that runs along most of it."""
    reach = max(limits.brush_radius, 14.0)
    along = resample(obj.shape, 5)
    best: tuple[float, str] | None = None
    for ink in {s.ink for s in strokes}:
        cloud = _Cloud((p for s in strokes if s.ink == ink for p in resample(s.points, 3)), reach)
        share = sum(cloud.near(p) for p in along) / len(along)
        if share >= 0.7:
            best = max(best, (share, ink)) if best else (share, ink)
    return best[1] if best else None


def _colour(params: CanvasParams, task: ColourTask, state: State) -> TaskResult:
    objects = {o.id: o for o in params.scene.objects}
    limits = _brushed(params, task)
    cover = _covered_cells(state.strokes, limits)

    def ink_of(ident: str) -> str | None:
        obj = objects[ident]
        if task.pen_lines and obj.line and ident not in state.fills:
            return _line_ink(obj, state.strokes, limits)
        return _ink_on(obj, state, cover, limits)

    scored = [i for i in task.targets if i not in task.optional]
    colours = {i: ink for i in scored if (ink := ink_of(i))}
    rules = task.rules()
    if not rules:
        return _free(task, bool(colours), {"colours": colours})
    counts: dict[str, int] = {}
    for ink in colours.values():
        counts[ink] = counts.get(ink, 0) + 1
    extras: list[str] = []
    if task.others == "blank":
        extras = [
            o.id for o in params.scene.objects if o.id not in task.targets and o.kind not in DECOR and ink_of(o.id)
        ]
    facts: dict[str, Any] = {"colours": colours, "counts": counts, "extras": extras}
    blank = not colours and not extras
    if blank and not task.allow_blank:
        return _judged(task, "empty", facts, task.targets)
    verdicts = [_rule(rule, colours, scored) for rule in rules]
    failed = next((v for v in verdicts if v.reason), None)
    reason, wrong = (failed.reason, failed.wrong) if failed else (None, [])
    if failed and failed.ink:
        facts["ink"] = failed.ink
    # A colour no rule asks for is wrong, unless a rule is about which things match rather than which colour.
    if all(rule.ids is not None for rule in rules):
        named = {i for rule in rules for i in rule.ids or {}}
        if task.others == "blank":
            extras = [*extras, *(i for i in colours if i not in named)]
    elif task.others == "blank" and all(rule.inks() for rule in rules):
        inks = set[str]().union(*(rule.inks() for rule in rules))
        other = [i for i, c in colours.items() if c not in inks]
        if other and reason is None:
            reason, wrong = "wrong_ink", other
    # A target no rule is about (outside every group and `among`) is one to leave blank.
    if task.others == "blank" and not all(rule.ids is not None for rule in rules):
        covered = set[str]().union(*(rule.covers(scored) for rule in rules))
        extras = [*extras, *(i for i in colours if i not in covered)]
        facts["extras"] = extras
    if extras and reason is None:
        reason, wrong = "coloured_extra", extras
    share = sum(v.share for v in verdicts) / len(verdicts)
    if blank and reason:
        return _judged(task, "empty", facts, task.targets)
    return _judged(task, reason, facts, wrong or (task.targets if reason else []), min(share, 0.99))


@dataclass(frozen=True)
class _Verdict:
    reason: str | None
    share: float  # how much of this rule is right
    wrong: list[str] = field(default_factory=list[str])
    ink: str | None = None


def _rule(rule: ColourRule, colours: Mapping[str, str], targets: Sequence[str]) -> _Verdict:
    """One rule against the colours on the targets."""
    if rule.ids is not None:
        missed = [i for i, ink in rule.ids.items() if colours.get(i) != ink]
        stray = set(colours) - set(rule.ids)
        share = (len(rule.ids) - len(missed)) / max(len(rule.ids) + len(stray), 1)
        if not missed:
            return _Verdict(None, share)
        reason = "wrong_ink" if missed[-1] in colours else "not_coloured"
        return _Verdict(reason, share, missed, rule.ids[missed[0]])
    among = list(rule.among or targets)
    here = {i: colours[i] for i in among if i in colours}
    have: dict[str, int] = {}
    for ink in here.values():
        have[ink] = have.get(ink, 0) + 1
    if rule.parity is not None:
        odd = [ink for ink, p in rule.parity.items() if not have.get(ink) or (have[ink] % 2 == 0) != (p == "even")]
        if not odd:
            return _Verdict(None, 1.0)
        share = 1 - len(odd) / len(rule.parity)
        return _Verdict("wrong_count", share, [i for i, c in here.items() if c in odd], odd[0])
    if rule.any_ink is not None:
        a = rule.any_ink
        barred = [i for i, c in here.items() if c in a.not_]
        share = min(len(here), a.count) / max(len(here), a.count)
        if barred or len(set(here.values())) > 1:
            return _Verdict("wrong_ink", share, barred or list(here))
        return _Verdict(None if len(here) == a.count else "wrong_count", share, [] if len(here) == a.count else [*here])
    if rule.unit_counts is not None:
        left = list(rule.unit_counts.counts)
        off_units: list[str] = []
        for unit in rule.unit_counts.units:
            n = sum(i in colours for i in unit)
            if n in left:
                left.remove(n)
            else:
                off_units += unit
        share = 1 - len(left) / len(rule.unit_counts.counts)
        return _Verdict("wrong_count" if left else None, share, off_units)
    if rule.counts is not None:
        off = [ink for ink, n in rule.counts.items() if have.get(ink, 0) != n]
        total = sum(rule.counts.values())
        right = sum(min(n, have.get(ink, 0)) for ink, n in rule.counts.items())
        share = right / max(total, len(here), 1) if off or len(here) != total else 1.0
        if not off:
            return _Verdict(None, share)
        return _Verdict("wrong_count", share, [i for i, c in here.items() if c in off], off[0])
    if rule.count_range is not None:
        off = [ink for ink, r in rule.count_range.items() if not r.min <= have.get(ink, 0) <= r.max]
        share = 1 - len(off) / len(rule.count_range)
        if not off:
            return _Verdict(None, share)
        return _Verdict("wrong_count", share, [i for i, c in here.items() if c in off], off[0])
    if rule.compare is not None:
        a, op, b = rule.compare
        x, y = have.get(a, 0), have.get(b, 0)
        total = x + y if rule.total is None else rule.total
        share = min(total, x + y) / max(total, len(here), 1)
        reason = None
        if not _compares(x, op, y):
            reason = "wrong_comparison"
        elif x + y != total:
            reason = "wrong_count"
        return _Verdict(reason, share, list(here) if reason else [], a if reason else None)
    if rule.same is not None:
        bad = [g for g in rule.same if any(i not in colours for i in g) or len({colours[i] for i in g}) != 1]
        if rule.differ:
            used = [colours.get(g[0]) for g in rule.same]
            bad += [g for g, ink in zip(rule.same, used, strict=True) if g not in bad and used.count(ink) > 1]
        share = 1 - len(bad) / len(rule.same)
        return _Verdict("not_same" if bad else None, share, [i for g in bad for i in g])
    if rule.distinct is not None:
        d = rule.distinct
        need = d.need or len(d.units)
        seen: dict[tuple[str, ...], list[str]] = {}
        partial: list[str] = []
        repeated: list[str] = []
        for unit in d.units:
            inks = tuple(colours.get(i, "") for i in unit)
            if not any(inks):
                continue
            if d.sets is not None:
                if inks not in {tuple(x or "" for x in pattern) for pattern in d.sets}:
                    partial += unit
                    continue
            elif not all(inks) or not set(inks) <= set(d.inks):
                partial += unit
                continue
            key = tuple(sorted(inks)) if d.unordered else inks
            if d.rotations:
                key = min(key[i:] + key[:i] for i in range(len(key)))
            if key in seen:
                repeated += [*seen[key], *unit]
            seen[key] = unit
        share = min(len(seen), need) / need
        if repeated or partial or len(seen) < need:
            wrong = repeated or partial or [i for u in d.units for i in u if i not in colours]
            return _Verdict("not_distinct", share, list(dict.fromkeys(wrong)))
        return _Verdict(None, share)
    p = cast("PerGroup", rule.per_group)
    bad: list[list[str]] = []
    for group in p.groups:
        inks = [colours.get(i) for i in group]
        if p.each is not None:
            got = {ink: inks.count(ink) for ink in {*inks, *p.each} if ink}
            ok = got == dict(p.each)
        else:
            ok = len(set(inks)) == 1 and inks[0] in (p.one_of or [])
        if not ok:
            bad.append(group)
    share = 1 - len(bad) / len(p.groups)
    return _Verdict("wrong_count" if bad else None, share, [i for g in bad for i in g])


def _compares(x: int, op: str, y: int) -> bool:
    return {">": x > y, "<": x < y, "=": x == y, "<=": x <= y, ">=": x >= y}[op]


def _in_region(
    params: CanvasParams, task: PlaceTask, state: State, ident: str
) -> tuple[list[list[Stroke]], list[Placed]]:
    """The marks and stamps in one region."""
    region = next(r for r in params.scene.regions if r.id == ident).polygon
    strokes = [s for s in state.strokes if _share_in(s, region) > 0.5]
    marks = _marks(strokes, _limits(params.tolerances, task.tolerances), merge=task.mark == "mark")
    return marks, [s for s in state.stamps if _inside(s.at, region)]


def _place(params: CanvasParams, task: PlaceTask, state: State) -> TaskResult:
    marks, stamps = _in_region(params, task, state, task.region)
    n = len(marks) + len(stamps)
    facts: dict[str, Any] = {"count": n, "strokes": len(marks), "stamps": len(stamps)}
    nothing = task.id in state.nones
    if task.offer_none:
        facts["none"] = nothing
    ruled = task.count is not None or task.relative or task.relate or task.ink_at or task.sign or task.axis
    if not ruled:
        return _free(task, n > 0 or nothing, facts)
    reason: str | None = None
    wrong: list[str] = []
    share = 1.0
    if task.count is not None:
        low, high = (task.count, task.count) if isinstance(task.count, int) else (task.count.min, task.count.max)
        counted = n in task.also  # an accepted count is still held to the ink
        if n == 0 and not counted and not nothing:
            reason = "empty"
        elif not counted and n < low:
            reason = "too_few"
        elif not counted and n > high:
            reason = "too_many"
        near = min([min(max(n, low), high), *task.also], key=lambda wanted: abs(n - wanted))
        share = max(0.0, 1 - abs(n - near) / max(near, 1))
    if (
        reason is None
        and task.ink
        and (any(s.ink != task.ink for m in marks for s in m) or any(s.ink not in (None, task.ink) for s in stamps))
    ):
        reason = "wrong_ink"
        facts["ink"] = task.ink
    if reason is None and task.axis:
        want = 0 if task.axis == "flat" else 90
        for mark in marks:
            turn = _axis([p for s in mark for p in resample(s.points, 5)])
            if min(abs(turn - want), 180 - abs(turn - want)) > 30:
                reason = "wrong_way"
        if n == 0 and task.count is None and not nothing:
            reason = "empty"
    if reason is None and task.sign:
        written = state.signs.get(task.id)
        facts["sign"] = written
        x, y = task.sign.total, task.sign.weight * n
        if (n == 0 and not nothing) or written is None:
            reason = "empty" if n == 0 and not nothing else "no_sign"
        elif not _compares(x, written, y):
            reason = "wrong_sign"
    if reason:
        wrong = [task.region]

    if relative := task.relative:
        if n == 0 and not nothing and not (task.allow_blank and relative.is_ == "fewer" and relative.than > 0):
            reason = "empty"
        elif relative.is_ == "more" and n <= relative.than:
            reason = "too_few"
        elif relative.is_ == "fewer" and n >= relative.than:
            reason = "too_many"
        share = 0.0
        if reason:
            wrong = [task.region]

    used = {e for r in task.relate for e in (r.a, r.b) if isinstance(e, str)} | set(task.ink_at)
    found = {i: _in_region(params, task, state, i) for i in used}
    counts = {i: len(m) + len(t) for i, (m, t) in found.items()}
    if task.relate or task.ink_at:
        facts["regions"] = counts
        if not any(counts.values()) and n == 0 and not nothing and not task.allow_blank:
            return _judged(task, "empty", facts, sorted(used))
    for r in task.relate:
        x, y = (e if isinstance(e, int) else counts[e] for e in (r.a, r.b))
        if not _compares(x, r.op, y) or (r.diff is not None and abs(x - y) != r.diff):
            reason = reason or "wrong_comparison"
            wrong += [e for e in (r.a, r.b) if isinstance(e, str)]
    for ident, at in task.ink_at.items():
        here_marks, here_stamps = found[ident]
        inks = {s.ink for m in here_marks for s in m} | {s.ink for s in here_stamps if s.ink}
        if not (set(at.inks) <= inks if at.all else inks <= set(at.inks)):
            reason = reason or "wrong_ink"
            wrong.append(ident)
    return _judged(task, reason, facts, list(dict.fromkeys(wrong)), min(share, 0.99))


def _is_ring(stroke: Stroke, limits: _Limits) -> bool:
    return (
        len(stroke.points) >= 3
        and stroke.length >= limits.noise_length
        and math.dist(stroke.points[0], stroke.points[-1]) < limits.ring_gap * stroke.length
    )


def _join_rings(strokes: Sequence[Stroke], limits: _Limits) -> list[Stroke]:
    """A ring drawn in pieces, put back together: strokes of one ink that meet end to end (within `ring_join`) and
    come round to close become one stroke. Strokes that do not are left as they were."""
    if not limits.ring_join:
        return list(strokes)
    rest = sorted((s for s in strokes if not _is_ring(s, limits)), key=lambda s: (s.t, s.seq))
    out = [s for s in strokes if _is_ring(s, limits)]
    while rest:
        first = rest.pop(0)
        chain, used = first, [first]
        while not _is_ring(chain, limits):
            for k, other in enumerate(rest):
                if other.ink != chain.ink:
                    continue
                if math.dist(chain.points[-1], other.points[0]) <= limits.ring_join:
                    points = chain.points + other.points
                elif math.dist(chain.points[-1], other.points[-1]) <= limits.ring_join:
                    points = chain.points + other.points[::-1]
                else:
                    continue
                end = max(chain.end, other.end)
                chain = replace(chain, points=points, length=_length(points), duration=end - chain.t)
                used.append(rest.pop(k))
                break
            else:
                break
        if _is_ring(chain, limits):
            out.append(chain)
        else:
            out.append(first)
            rest = sorted([*used[1:], *rest], key=lambda s: (s.t, s.seq))
    return out


def _below(p: Point, obj: SceneObject, limits: _Limits) -> bool:
    x0, _, x1, y1 = _box(obj.shape)
    pad = limits.select_pad
    return x0 - pad <= p[0] <= x1 + pad and y1 - 5 <= p[1] <= y1 + limits.underline_below


def _crossing(a: Point, b: Point, c: Point, d: Point) -> bool:
    """Segments ab and cd cross away from their ends."""
    rx, ry, sx, sy = b[0] - a[0], b[1] - a[1], d[0] - c[0], d[1] - c[1]
    det = rx * sy - ry * sx
    if not det:
        return False
    t = ((c[0] - a[0]) * sy - (c[1] - a[1]) * sx) / det
    u = ((c[0] - a[0]) * ry - (c[1] - a[1]) * rx) / det
    return 0.1 <= t <= 0.9 and 0.1 <= u <= 0.9


def _corners(line: Sequence[Point], close: float) -> list[Point]:
    """The polyline's corners, once wobbles smaller than `close` are smoothed away."""
    if len(line) < 3:
        return list(line)
    at = max(range(1, len(line) - 1), key=lambda i: _segment(line[i], line[0], line[-1]))
    if _segment(line[at], line[0], line[-1]) <= close:
        return [line[0], line[-1]]
    return _corners(line[: at + 1], close)[:-1] + _corners(line[at:], close)


def _tick_or_cross(mark: Sequence[Stroke]) -> Literal["tick", "cross"] | None:
    """Which of the two a mark is, or None when it is neither clearly enough to say."""
    x0, y0, x1, y1 = _box([p for s in mark for p in s.points])
    size = max(x1 - x0, y1 - y0)
    if not size:
        return None
    lines = [_corners(resample(s.points, 4), 0.15 * size) for s in sorted(mark, key=lambda s: s.seq)]
    if len(lines) == 2 and all(len(line) == 2 for line in lines):
        (a, b), (c, d) = lines
        turn = abs(math.atan2(b[1] - a[1], b[0] - a[0]) - math.atan2(d[1] - c[1], d[0] - c[0])) % math.pi
        if _crossing(a, b, c, d) and min(turn, math.pi - turn) > math.radians(35):
            return "cross"
        # A tick in two strokes: they meet at their lower ends.
        low = [max(line, key=lambda p: p[1]) for line in lines]
        if math.dist(low[0], low[1]) <= 0.25 * size:
            lines = [[min(lines[0], key=lambda p: p[1]), low[0], min(lines[1], key=lambda p: p[1])]]
    if len(lines) != 1:
        return None
    line = lines[0]
    if len(line) == 4 and _crossing(line[0], line[1], line[2], line[3]):
        return "cross"
    if len(line) != 3:
        return None
    left, low, right = (line[0], line[1], line[2]) if line[0][0] <= line[2][0] else (line[2], line[1], line[0])
    if not (left[0] < low[0] < right[0] and low[1] > left[1] and low[1] > right[1]):
        return None
    return "tick" if math.dist(low, right) >= 1.2 * math.dist(low, left) and right[1] < left[1] else None


def _marked(params: CanvasParams, task: SelectTask, state: State) -> TaskResult:
    """Ticks and crosses: each target needs its own, and the rest stay blank."""
    objects = {o.id: o for o in params.scene.objects}
    limits = _limits(params.tolerances, task.tolerances)
    on: dict[str, list[Stroke]] = {}
    for mark in _marks(state.strokes, limits):
        if sum(s.length for s in mark) < limits.noise_length:
            continue
        centre = _centre([p for s in mark for p in s.points])
        if hit := _near(task.targets, centre, objects, limits.select_pad):
            on.setdefault(hit, []).extend(mark)
    read = {i: _tick_or_cross(strokes) for i, strokes in on.items()}
    facts: dict[str, Any] = {"marks": dict(read)}
    want = cast("dict[str, str]", task.marks)
    if not on:
        return _judged(task, "empty", facts, task.targets)
    if unclear := sorted(i for i, shape in read.items() if shape is None):
        # Never wrong on a shape that cannot be read: ask for it again.
        return TaskResult(task.id, task.type, None, "empty", "unclear", facts, unclear)
    wrong = sorted(i for i in read if read[i] != want.get(i))
    if not wrong:
        wrong = sorted(i for i in on if i in task.inks and any(s.ink != task.inks[i] for s in on[i]))
        reason = "wrong_ink" if wrong else None
    else:
        reason = "wrong_choice"
    if reason is None and (wrong := sorted(set(want) - set(read))):
        reason = "missing"
    right = sum(read.get(i) == shape for i, shape in want.items())
    return _judged(task, reason, facts, wrong, min(right / max(len(want), len(read)), 0.99))


def _select(params: CanvasParams, task: SelectTask, state: State) -> TaskResult:
    if task.marks is not None:
        return _marked(params, task, state)
    objects = {o.id: o for o in params.scene.objects}
    selected: set[str] = set()
    used_inks: dict[str, set[str]] = {}
    ambiguous = 0
    limits = _limits(params.tolerances, task.tolerances)
    strokes = _join_rings(state.strokes, limits) if task.mark in ("ring", "any") else state.strokes
    for mark in _marks(strokes, limits):
        if task.mark in ("ring", "any"):
            rings = [s for s in mark if _is_ring(s, limits)]
            enclosed = {i for s in rings for i in task.targets if _inside(_centre(objects[i].shape), list(s.points))}
            if len(enclosed) == 1:
                selected |= enclosed
                used_inks.setdefault(next(iter(enclosed)), set()).update(s.ink for s in mark)
                continue
            if len(enclosed) > 1:
                ambiguous += 1
                continue
            if task.mark == "ring":
                continue
        if task.mark != "any" and sum(s.length for s in mark) < limits.noise_length:
            continue
        centroid = _mean([p for s in mark for p in resample(s.points, 5)])
        hit: str | None = None
        if task.mark == "underline":
            hit = next((i for i in task.targets if _below(centroid, objects[i], limits)), None)
        else:
            hit = _near(task.targets, centroid, objects, limits.select_pad)
            if hit is None and task.mark == "any":
                hit = next((i for i in task.targets if _below(centroid, objects[i], limits)), None)
        if hit:
            selected.add(hit)
            used_inks.setdefault(hit, set()).update(s.ink for s in mark)
    if task.mark == "any":
        for i in task.targets:
            if i in state.fills:
                used_inks.setdefault(i, set()).add(state.fills[i])
        selected |= {i for i in task.targets if i in state.fills}
        selected |= {i for s in state.stamps if (i := _near(task.targets, s.at, objects, limits.select_pad))}
    facts: dict[str, Any] = {"selected": sorted(selected), "ambiguous": ambiguous}
    miscoloured = sorted(i for i, ink in task.inks.items() if i in selected and used_inks.get(i, set()) - {ink})
    if miscoloured:
        return _judged(task, "wrong_ink", facts, miscoloured)
    selected -= set(task.optional)
    if task.any_of is not None or task.subset_of is not None:
        if not selected:
            return _judged(task, "ambiguous" if ambiguous else "empty", facts, task.targets)
        if task.subset_of is not None:
            extra = selected - set(task.subset_of)
            reason = "extra" if extra else "missing" if len(selected) < task.min else None
            return _judged(task, reason, facts, sorted(extra), min(len(selected - extra) / task.min, 0.99))
        sets = [set(g) - set(task.optional) for g in task.any_of or []]
        if selected in sets:
            return _judged(task, None, facts)
        near = max(sets, key=lambda g: _overlap(selected, g))
        extra = selected - near
        reason = "wrong_choice" if extra and near - selected else "extra" if extra else "missing"
        return _judged(task, reason, facts, sorted(extra), min(_overlap(selected, near), 0.99))
    if task.count is not None:
        low, high = (task.count, task.count) if isinstance(task.count, int) else (task.count.min, task.count.max)
        n = len(selected)
        if low <= n <= high and (n or not ambiguous):
            return _judged(task, None, facts)
        if not selected:
            return _judged(task, "ambiguous" if ambiguous else "empty", facts, task.targets)
        reason = "too_few" if n < low else "too_many"
        return _judged(task, reason, facts, sorted(selected), max(0.0, min(n, high) / max(n, low, 1)))
    if task.correct is None:
        return _free(task, bool(selected) or ambiguous > 0, facts)
    want = set(task.correct)
    if selected == want:
        return _judged(task, None, facts)
    if not selected:
        return _judged(task, "ambiguous" if ambiguous else "empty", facts, task.targets)
    extra = selected - want
    reason = "wrong_choice" if extra and want - selected else "extra" if extra else "missing"
    return _judged(task, reason, facts, sorted(extra), _overlap(selected, want))


def _join(params: CanvasParams, task: JoinTask, state: State) -> TaskResult:
    if task.combos:
        return _combos(task, state)
    if not task.plain:
        return _links(params, task, state)
    objects = {o.id: o for o in params.scene.objects}
    limits = _limits(params.tolerances, task.tolerances)
    ends = [*task.left, *task.right]
    wanted = [(a, b) for a, b, _ in task.wanted()]
    made: list[tuple[str, str]] = []
    bad: list[str] = []
    for stroke in sorted(state.strokes, key=lambda s: s.seq):
        if stroke.length < limits.noise_length:
            continue
        a = _near(ends, stroke.points[0], objects, limits.join_pad)
        b = _near(ends, stroke.points[-1], objects, limits.join_pad)
        if a is None or b is None or a == b:
            continue
        if a in task.right and b in task.left:
            a, b = b, a
        if a not in task.left or b not in task.right:
            bad += [a, b]
            continue
        if (a, b) not in made:
            made.append((a, b))
        if task.pairs is not None:
            fits = (a, b) in wanted
        elif task.required is not None:
            fits = (a, b) in task.required or (a, b) in task.optional
        elif task.total is not None:
            values = cast("dict[str, int]", task.values)
            fits = values[a] + values[b] == task.total
        else:
            value = getattr(objects[a], cast("str", task.by))
            fits = value is not None and value == getattr(objects[b], cast("str", task.by))
        if not fits:
            bad += [a, b]
    facts: dict[str, Any] = {"pairs": [list(p) for p in made]}
    reason: str | None = None
    used = [i for pair in made for i in pair]
    reused = sorted({i for i in used if used.count(i) > 1})
    if bad:
        reason = "mismatch"
    elif not made:
        reason, bad = "empty", list(task.left)
    elif task.one_to_one and reused:
        reason, bad = "reused", reused
    else:
        reason, bad = _complete(task, made)
    if task.pairs is not None:
        share = _overlap(set(made), set(wanted))
    elif task.required is not None:
        share = _overlap(set(made) - set(task.optional), set(task.required))
    elif task.total is not None:
        values = cast("dict[str, int]", task.values)
        good = sum(values[a] + values[b] == task.total for a, b in made)
        share = good / max(len(made), min(len(task.left), len(task.right)), 1)
    else:
        by = cast("str", task.by)
        good = sum(
            getattr(objects[a], by) is not None and getattr(objects[a], by) == getattr(objects[b], by) for a, b in made
        )
        share = good / max(len(made), min(len(task.left), len(task.right)), 1)
    return _judged(task, reason, facts, sorted(set(bad)), min(share, 0.99))


def _complete(task: JoinTask, made: Sequence[tuple[str, str]]) -> tuple[str | None, list[str]]:
    """Whether the lines of a two-sided join, none of them wrong, are all there."""
    joined = {i for pair in made for i in pair}
    if task.required is not None:
        short = [i for pair in task.required if pair not in made for i in pair]
        if short:
            return "missing", short
    if isinstance(task.per_target, dict):
        have = Counter(i for pair in made for i in pair)
        have.update(task.printed)
        if over := [i for i, n in task.per_target.items() if have[i] > n]:
            return "too_many", over
        if under := [i for i, n in task.per_target.items() if have[i] < n]:
            return "missing", under
    elif task.required is None:
        need = min(len(task.left), len(task.right))
        complete = len(made) >= need if task.one_to_one else set(task.left) <= joined
        if not complete:
            return "missing", [i for i in task.left if i not in joined]
    if task.per_target == "equal":
        have = Counter(b for _, b in made)
        totals = {i: have[i] + task.printed.get(i, 0) for i in task.right}
        if len(set(totals.values())) > 1:
            return "unequal", list(task.right)
    if task.cover == "both" and (left_out := [i for i in [*task.left, *task.right] if i not in joined]):
        return "missing", left_out
    return None, []


def _combos(task: JoinTask, state: State) -> TaskResult:
    combos = cast("JoinCombos", task.combos)
    good: list[frozenset[str]] = []
    reason: str | None = None
    wrong: list[str] = []
    for chosen in state.combos:
        one_each = len(chosen) == len(combos.slots) and all(
            sum(i in slot for i in chosen) == 1 for slot in combos.slots
        )
        if not one_each:
            reason, wrong = reason or "mismatch", list(chosen)
        elif frozenset(chosen) in good:
            reason, wrong = reason or "reused", list(chosen)
        else:
            good.append(frozenset(chosen))
    facts: dict[str, Any] = {"combos": [list(c) for c in state.combos], "distinct": len(good)}
    if not state.combos:
        reason = "empty"
    elif reason is None and len(good) < combos.distinct:
        reason = "missing"
    return _judged(task, reason, facts, wrong, min(len(good) / combos.distinct, 0.99))


def _connected(group: Sequence[str], lines: Iterable[tuple[str, str]]) -> bool:
    reached = {group[0]}
    lines = list(lines)
    while grown := {y for a, b in lines for x, y in ((a, b), (b, a)) if x in reached and y not in reached}:
        reached |= grown
    return set(group) <= reached


def _links(params: CanvasParams, task: JoinTask, state: State) -> TaskResult:
    """Lines or arrows among cards: authored pairs, groups, an ordering, coloured relations or anything at all."""
    objects = {o.id: o for o in params.scene.objects}
    limits = _limits(params.tolerances, task.tolerances)
    cards = task.cards()
    made: list[tuple[str, str, str]] = []
    for stroke in sorted(state.strokes, key=lambda s: s.seq):
        if stroke.length < limits.noise_length:
            continue
        a = _near(cards, stroke.points[0], objects, limits.join_pad)
        b = _near(cards, stroke.points[-1], objects, limits.join_pad)
        if a is not None and b is not None and a != b:
            made.append((a, b, stroke.ink))
    either = not task.directed
    lines = {(a, b) for a, b, _ in made}
    facts: dict[str, Any] = {"pairs": [[a, b] for a, b, _ in made]}
    if task.open:
        sets = {i: k for k, group in enumerate(task.sets or []) for i in group}
        done = any(sets[a] != sets[b] for a, b in lines)
        status: Literal["done", "empty"] = "done" if done else "empty"
        return TaskResult(task.id, task.type, None, status, None if done else "empty", facts, score=float(done))
    if not made and not (task.order and task.order.given):
        return _judged(task, "empty", facts, cards)

    bad: list[str] = []
    reason: str | None = None

    def fail(why: str, *ids: str) -> None:
        nonlocal reason
        reason = reason or why
        bad.extend(ids)

    right = 0
    need = 0
    if task.pairs is not None:
        wanted = task.wanted()
        found: set[int] = set()
        for a, b, ink in made:
            here = [k for k, (x, y, _) in enumerate(wanted) if (x, y) == (a, b) or (either and (y, x) == (a, b))]
            fits = [k for k in here if wanted[k][2] in (None, ink)]
            if fits:
                found.update(fits)
            elif here:
                fail("wrong_ink", a, b)
            else:
                fail("wrong_direction" if any((x, y) == (b, a) for x, y, _ in wanted) else "mismatch", a, b)
        right, need = len(found), len(wanted)
        for k, (a, b, _) in enumerate(wanted):
            if k not in found:
                fail("missing", a, b)
    elif task.groups is not None:
        group = {i: k for k, g in enumerate(task.groups) for i in g}
        for a, b in lines:
            if group.get(a) is None or group.get(a) != group.get(b):
                fail("mismatch", a, b)
        for g in task.groups:
            need += 1
            if _connected(g, lines):
                right += 1
            else:
                fail("missing", *g)
    elif task.order is not None:
        rank = task.order.rank
        drawn = lines | set(task.order.given)
        for a, b in lines:
            if a not in rank or b not in rank or rank[a] == rank[b]:
                fail("mismatch", a, b)
            elif rank[a] > rank[b]:
                fail("wrong_direction", a, b)
        levels = sorted(set(rank.values()))
        above = dict(itertools.pairwise(levels))
        for a in rank:
            for b in rank:
                due = rank[a] < rank[b] if task.order.require == "all" else above.get(rank[a]) == rank[b]
                if due:
                    need += 1
                    if (a, b) in drawn:
                        right += 1
                    else:
                        fail("missing", a, b)
        if not lines and reason:
            reason = "empty"
    else:
        relations = cast("JoinRelations", task.relations)
        sizes = relations.sizes
        for a, b, ink in made:
            op = relations.inks.get(cast("Any", ink))
            if a not in sizes or b not in sizes or op is None or not _compares(sizes[a], op, sizes[b]):
                fail("mismatch", a, b)
        for a, b in itertools.permutations(sizes, 2):
            accepted = {ink for ink, op in relations.inks.items() if _compares(sizes[a], op, sizes[b])}
            if accepted:
                need += 1
                if any((x, y) == (a, b) and ink in accepted for x, y, ink in made):
                    right += 1
                else:
                    fail("missing", a, b)
    share = right / max(need, len(lines), 1)
    return _judged(task, reason, facts, sorted(set(bad)), min(share, 0.99))


def _linesum(task: LinesumTask, state: State) -> TaskResult:
    values = {n.id: n.given if n.given is not None else state.values.get(n.id) for n in task.nodes}
    typed = [state.values[n.id] for n in task.nodes if n.given is None and n.id in state.values]
    facts: dict[str, Any] = {"values": {i: v for i, v in values.items() if v is not None}}
    changed = [n.id for n in task.nodes if n.given is not None and state.values.get(n.id, n.given) != n.given]
    sums = [
        all(values[i] is not None for i in line) and sum(cast("int", values[i]) for i in line) == task.total
        for line in task.lines
    ]
    share = sum(sums) / len(sums)
    if not typed:
        return _judged(task, "empty", facts, [n.id for n in task.nodes if n.given is None])
    reason: str | None = None
    wrong: list[str] = []
    if changed:
        reason, wrong = "mismatch", changed
    elif blank := [i for i, v in values.items() if v is None]:
        reason, wrong = "missing", blank
    elif low := [n.id for n in task.nodes if n.given is None and cast("int", values[n.id]) < task.min]:
        reason, wrong = "too_small", low
    elif task.same_symbol and (
        uneven := [
            n.id for n in task.nodes if n.symbol and len({values[m.id] for m in task.nodes if m.symbol == n.symbol}) > 1
        ]
    ):
        reason, wrong = "not_same", uneven
    elif not all(sums):
        reason = "wrong_sum"
        wrong = list(dict.fromkeys(i for line, ok in zip(task.lines, sums, strict=True) if not ok for i in line))
    elif task.values is not None and sorted(typed) != sorted(task.values):
        reason, wrong = "wrong_values", [n.id for n in task.nodes if n.given is None]
    elif task.repeat is not None and any(n > task.repeat.get(v, 0) for v, n in Counter(typed).items()):
        reason, wrong = "too_often", [n.id for n in task.nodes if n.given is None]
    return _judged(task, reason, facts, wrong, min(share, 0.99))


def _arc(path: Sequence[Point], p: Point) -> float:
    """How far along the path the nearest point to `p` is."""
    best, at, run = math.inf, 0.0, 0.0
    for a, b in itertools.pairwise(path):
        d = math.dist(a, b)
        near = _segment(p, a, b)
        if near < best:
            t = (
                0.0
                if not d
                else max(0.0, min(1.0, ((p[0] - a[0]) * (b[0] - a[0]) + (p[1] - a[1]) * (b[1] - a[1])) / d / d))
            )
            best, at = near, run + t * d
        run += d
    return at


def _direction(path: Sequence[Point], stroke: Stroke) -> float:
    """Signed progress of the stroke along the path (positive is the reference direction)."""
    total = _length(path)
    closed = math.dist(path[0], path[-1]) < 10
    progress = 0.0
    last = _arc(path, stroke.points[0])
    for p in resample(stroke.points, 10)[1:]:
        at = _arc(path, p)
        step = at - last
        if closed and total:
            step = (step + total / 2) % total - total / 2
        progress += step
        last = at
    return progress


def _unit(points: Sequence[Point]) -> list[Point]:
    x0, y0, x1, y1 = _box(points)
    scale = max(x1 - x0, y1 - y0) or 1.0
    return [((x - (x0 + x1) / 2) / scale + 0.5, (y - (y0 + y1) / 2) / scale + 0.5) for x, y in points]


def _shape_distance(drawn: Sequence[Stroke], paths: Sequence[Sequence[Point]]) -> float:
    """Mean distance both ways between the drawing and the template, each scaled to the unit box."""

    def sample(lines: Sequence[Sequence[Point]]) -> list[Point]:
        total = sum(_length(line) for line in lines)
        step = max(total / 120, 1.0)
        return [p for line in lines for p in resample(line, step)]

    a = _unit(sample([s.points for s in drawn]))
    b = _unit(sample(paths))
    one = sum(min(math.dist(p, q) for q in b) for p in a) / len(a)
    two = sum(min(math.dist(p, q) for q in a) for p in b) / len(b)
    return (one + two) / 2


def _trace(params: CanvasParams, task: TraceTask, state: State) -> TaskResult:
    if task.any_of is not None:
        results = [
            _trace(params, task.model_copy(update={"paths": paths, "any_of": None}), state) for paths in task.any_of
        ]
        return max(results, key=lambda r: (r.passed, r.score))
    regions = {r.id: r.polygon for r in params.scene.regions}
    cells = [regions[f"{task.id}-copy{k}"] for k in range(1, task.copies + 1)]
    free_cells = [
        regions[f"{t.id}-copy{k}"] for t in params.tasks if isinstance(t, TraceTask) for k in range(1, t.copies + 1)
    ]
    limits = _limits(params.tolerances, task.tolerances)
    real = [s for s in state.strokes if s.length >= limits.noise_length]
    if not task.paths:
        done = bool(real) or bool(state.stamps)
        return _free(task, done, {"strokes": len(real)})

    others = [t for t in params.tasks if isinstance(t, TraceTask) and t.id != task.id and t.paths]
    everything = [p for path in [*task.paths, *task.optional] for p in path]
    x0, y0, x1, y1 = _box(everything)
    area = [(x0 - 100, y0 - 100), (x1 + 100, y0 - 100), (x1 + 100, y1 + 100), (x0 - 100, y1 + 100)]

    def off(stroke: Stroke, t: TraceTask) -> float:
        cloud = [p for path in [*t.paths, *t.optional] for p in resample(path, 15)]
        pts = resample(stroke.points, 15)
        return sum(min(math.dist(p, q) for q in cloud) for p in pts) / len(pts)

    drawn = [
        s
        for s in real
        if _share_in(s, area) > 0.5
        and not any(_share_in(s, c) > 0.5 for c in free_cells)
        and not any(off(s, o) < off(s, task) for o in others)
    ]
    facts: dict[str, Any] = {"strokes": len(drawn)}
    reason: str | None = None
    if not drawn:
        reason = "empty"
    else:
        tol = task.tolerance
        ink = _Cloud((p for s in drawn for p in resample(s.points, 3)), tol)
        reference = [p for path in task.paths for p in resample(path, 5)]
        coverage = sum(ink.near(p) for p in reference) / len(reference)
        allowed = [*task.paths, *task.optional]
        guide = _Cloud((p for path in allowed for p in resample(path, 3)), tol)
        points = [p for s in drawn for p in resample(s.points, 5)]
        precision = sum(guide.near(p) for p in points) / len(points)
        # How closely: the mean distance of the ink from the line, which tells a wobble inside the tolerance apart.
        fine = [p for path in allowed for p in resample(path, 3)]
        step = max(len(points) // 400, 1)
        offset = sum(min(math.dist(p, q) for q in fine) for p in points[::step]) / len(points[::step])
        facts |= {"coverage": round(coverage, 3), "precision": round(precision, 3), "offset": round(offset, 1)}
        if task.each_path or task.path_inks:
            shares = [sum(ink.near(p) for p in r) / len(r) for r in (resample(path, 5) for path in task.paths)]
            coverage = min(shares)
            facts["coverage"] = round(coverage, 3)
        if coverage < task.coverage:
            reason = "incomplete"
        elif precision < limits.precision:
            reason = "off_line"
        elif task.ordered:
            for stroke in drawn:
                path = min(
                    task.paths,
                    key=lambda line: (
                        sum(
                            min(_segment(p, a, b) for a, b in itertools.pairwise(line))
                            for p in resample(stroke.points, 15)
                        )
                        / len(resample(stroke.points, 15))
                    ),
                )
                if math.dist(stroke.points[0], path[0]) > 2 * tol:
                    reason = "wrong_start"
                elif _direction(path, stroke) <= 0:
                    reason = "wrong_direction"
                if reason:
                    break
    if reason is None and (task.ink or task.path_inks):
        wanted = task.path_inks or [task.ink] * len(task.paths)
        for path, colour in zip(task.paths, wanted, strict=True):
            if colour is None:
                continue
            along = resample(path, 5)
            own = _Cloud((p for s in drawn if s.ink == colour for p in resample(s.points, 3)), task.tolerance)
            if sum(own.near(p) for p in along) / len(along) < task.coverage:
                reason, facts["ink"] = "wrong_ink", colour
    if task.copies:
        distances: list[float | None] = []
        for cell in cells:
            inside = [s for s in real if _share_in(s, cell) > 0.5]
            distances.append(_shape_distance(inside, task.paths) if inside else None)
        facts["copies"] = [None if d is None else round(d, 3) for d in distances]
        if all(d is None for d in distances) and reason == "empty":
            pass
        elif any(d is None for d in distances):
            reason = reason or "copy_missing"
        elif task.check_copies and any(d is not None and d > limits.copy_shape for d in distances):
            reason = reason or "copy_shape"
    share = min(float(facts.get("coverage", 0)), float(facts.get("precision", 0)))
    return _judged(task, reason, facts, [task.id] if reason else [], min(share, 0.99))


def _route(params: CanvasParams, task: RouteTask, state: State) -> TaskResult:
    objects = {o.id: o for o in params.scene.objects}
    limits = _limits(params.tolerances, task.tolerances)
    pad = limits.join_pad
    strokes = sorted(
        (s for s in state.strokes if s.length >= limits.noise_length and (task.ink is None or s.ink == task.ink)),
        key=lambda s: (s.t, s.seq),
    )
    chains: list[list[Point]] = []
    for stroke in strokes:
        if chains and math.dist(chains[-1][-1], stroke.points[0]) <= limits.merge_distance:
            chains[-1].extend(stroke.points)
        else:
            chains.append(list(stroke.points))
    start, end = objects[task.start], objects[task.end]

    def joins(chain: Sequence[Point]) -> bool:
        a, b = chain[0], chain[-1]
        return any(_distance(p, start) <= pad and _distance(q, end) <= pad for p, q in ((a, b), (b, a)))

    best: float | None = None
    for chain in chains:
        if not joins(chain):
            continue
        points = resample(chain, 3)
        outside = sum(
            not _inside(p, task.corridor) and _distance(p, start) > pad and _distance(p, end) > pad for p in points
        ) / len(points)
        best = outside if best is None else min(best, outside)
    facts: dict[str, Any] = {"lines": len(chains), "outside": None if best is None else round(best, 3)}
    reason = (
        "empty"
        if not chains
        else "not_connected"
        if best is None
        else "left_path"
        if best > limits.route_outside
        else None
    )
    share = 0.0 if best is None else 1 - best
    return _judged(task, reason, facts, [task.start, task.end] if reason else [], min(share, 0.99))


def _shade(params: CanvasParams, task: ShadeTask, state: State) -> TaskResult:
    limits = _brushed(params, task)
    by_ink = _covered_cells(state.strokes, limits)
    painted = {cell for cells in by_ink.values() for cell in cells}
    targets = [o for o in params.scene.objects if o.id in task.targets]
    area = {c for o in targets for c in _polygon_cells(o.shape)}
    strayed = [
        c for c in painted - area if all(_distance((c[0] * 5 + 2.5, c[1] * 5 + 2.5), o) > task.edge for o in targets)
    ]
    coverage = len(painted & area) / len(area) if area else 0.0
    inside = 1 - len(strayed) / len(painted) if painted else 0.0
    facts: dict[str, Any] = {"coverage": round(coverage, 3), "inside": round(inside, 3)}
    reason = (
        "empty"
        if not painted
        else "wrong_ink"
        if task.ink and len(by_ink.get(task.ink, set())) < 0.9 * len(painted)
        else "outside"
        if inside < task.inside
        else "unfinished"
        if coverage < task.coverage
        else None
    )
    if reason == "wrong_ink":
        facts["ink"] = task.ink
    share = min(coverage, inside)
    return _judged(task, reason, facts, task.targets if reason else [], min(share, 0.99))


def _template_box(region: Sequence[Point]) -> tuple[float, float, float]:
    """Where a token sits in its cell: the top left and height of its square box."""
    x0, y0, x1, y1 = _box(region)
    size = 0.8 * min(x1 - x0, y1 - y0)
    return (x0 + x1 - size) / 2, (y0 + y1 - size) / 2, size


def _in_cell(token: str, region: Sequence[Point]) -> list[list[Point]]:
    return digit_paths(token, *_template_box(region))


# Signs that a single line would otherwise pass for: the shape measure sees `equals` as barely unlike `minus`.
_STROKES = {"plus": 2, "equals": 2}


def _cell_reason(
    params: CanvasParams, task: CopyrowTask, cell: CopyCell, drawn: list[Stroke], limits: _Limits
) -> str | None:
    if not drawn:
        return "copy_missing"
    if task.check == "done":
        return None
    region = next(r.polygon for r in params.scene.regions if r.id == cell.region)
    paths = _in_cell(cell.token, region)
    if len(drawn) < _STROKES.get(cell.token, 1):
        return "copy_shape"
    if not cell.traced:
        return "copy_shape" if _cell_distance(drawn, paths) > limits.cell_shape else None
    tol = 0.15 * _template_box(region)[2]
    ink = _Cloud((p for s in drawn for p in resample(s.points, 3)), tol)
    guide = _Cloud((p for path in paths for p in resample(path, 3)), tol)
    reference = [p for path in paths for p in resample(path, 5)]
    points = [p for s in drawn for p in resample(s.points, 5)]
    if sum(ink.near(p) for p in reference) / len(reference) < 0.8:
        return "incomplete"
    if sum(guide.near(p) for p in points) / len(points) < 0.7:
        return "off_line"
    if task.ordered:
        for stroke in drawn:
            samples = resample(stroke.points, 15)
            path = min(
                paths,
                key=lambda line: sum(min(_segment(p, a, b) for a, b in itertools.pairwise(line)) for p in samples),
            )
            if math.dist(stroke.points[0], path[0]) > 2 * tol:
                return "wrong_start"
            if _direction(path, stroke) <= 0:
                return "wrong_direction"
    return None


def _tilted(lines: Sequence[Sequence[Point]]) -> list[tuple[float, float, float, float]]:
    """Points of the lines in the unit box, each with the way the line runs there (either direction alike)."""
    step = max(sum(_length(line) for line in lines) / 120, 1.0)
    points: list[Point] = []
    runs: list[float] = []
    for line in lines:
        along = resample(line, step)
        for i, p in enumerate(along):
            a, b = along[max(i - 2, 0)], along[min(i + 2, len(along) - 1)]
            points.append(p)
            runs.append(2 * math.atan2(b[1] - a[1], b[0] - a[0]))
    return [(x, y, 0.2 * math.cos(r), 0.2 * math.sin(r)) for (x, y), r in zip(_unit(points), runs, strict=True)]


def _cell_distance(drawn: Sequence[Stroke], paths: Sequence[Sequence[Point]]) -> float:
    """How unlike a token the writing is, for telling one digit from another: `_shape_distance` passes a mirrored 2
    or a 5 for a 3, so here the way the line runs counts too, and only the worst-matched third of each side."""

    def one(a: list[tuple[float, float, float, float]], b: list[tuple[float, float, float, float]]) -> float:
        worst = sorted(min(math.dist(p, q) for q in b) for p in a)[int(len(a) * 0.7) :]
        return sum(worst) / len(worst)

    a, b = _tilted([s.points for s in drawn]), _tilted(paths)
    return (one(a, b) + one(b, a)) / 2


def _copyrow(params: CanvasParams, task: CopyrowTask, state: State) -> TaskResult:
    limits = _limits(params.tolerances, task.tolerances)
    regions = {r.id: r.polygon for r in params.scene.regions}
    cells: dict[str, list[Stroke]] = {c.id: [] for c in task.cells}
    for stroke in state.strokes:
        # A stroke belongs to the cell holding most of it.
        share, cell = max(((_share_in(stroke, regions[c.region]), c.id) for c in task.cells), key=lambda x: x[0])
        if share > 0.5:
            cells[cell].append(stroke)
    if not any(cells.values()):
        return _judged(task, "empty", {"cells": {}}, [task.id])
    wrong = {
        c.id: reason for c in task.cells if (reason := _cell_reason(params, task, c, cells[c.id], limits)) is not None
    }
    reason = next(iter(wrong.values()), None)
    share = 1 - len(wrong) / len(task.cells)
    return _judged(task, reason, {"cells": wrong}, [c.region for c in task.cells if c.id in wrong], min(share, 0.99))


def _write(params: CanvasParams, task: WriteTask, state: State) -> TaskResult:
    region = next(r.polygon for r in params.scene.regions if r.id == task.region)
    there = frozenset(s.seq for s in state.strokes if _share_in(s, region) > 0.5)
    if not there:
        return _judged(task, "empty", {}, [task.region])
    text, of = state.reads.get(task.id, ("", frozenset[int]()))
    # A reading of other ink (more was drawn, or some rubbed out) says nothing about what is there now.
    if of != there:
        text = ""
    plain = re.sub(r"[\s,.]", "", text.lower())
    wanted = sorted({re.sub(r"[\s,.]", "", a.lower()) for a in task.accept}, key=len, reverse=True)
    pattern = "|".join(map(re.escape, wanted))
    found = len(re.findall(pattern, plain)) if re.fullmatch(f"(?:{pattern})+", plain) else 0
    facts: dict[str, Any] = {"read": text}
    if task.reads() and found >= task.repeat_min:
        return _judged(task, None, facts)
    return TaskResult(task.id, task.type, None, "done", None, facts, score=1.0)


def _shape_of(stroke: Stroke, fine: bool = False) -> str | None:
    """What a closed outline is, from the corners left when it is simplified, or how round it is. `fine` smooths
    less, to tell five and six sides from a circle: asked only where such a shape is wanted."""
    x0, y0, x1, y1 = _box(stroke.points)
    loop = list(stroke.points)
    if math.dist(loop[0], loop[-1]) >= 0.25 * _length(loop):
        return None
    centre = _mean(resample(loop, 5))
    radii = [math.dist(centre, p) for p in resample(loop, 5)]
    mean = sum(radii) / len(radii)
    round_ = math.sqrt(sum((r - mean) ** 2 for r in radii) / len(radii)) / (mean or 1)
    far = max(range(len(loop)), key=lambda i: math.dist(loop[0], loop[i]))
    close = (0.05 if fine else 0.09) * max(x1 - x0, y1 - y0)

    def simplify(line: list[Point]) -> list[Point]:
        if len(line) < 3:
            return line
        at = max(range(1, len(line) - 1), key=lambda i: _segment(line[i], line[0], line[-1]))
        if _segment(line[at], line[0], line[-1]) <= close:
            return [line[0], line[-1]]
        return simplify(line[: at + 1])[:-1] + simplify(line[at:])

    corners = simplify(loop[: far + 1])[:-1] + simplify([*loop[far:], loop[0]])[:-1]

    def turn(i: int) -> float:
        a, b, c = corners[i - 1], corners[i], corners[(i + 1) % len(corners)]
        before, after = math.atan2(b[1] - a[1], b[0] - a[0]), math.atan2(c[1] - b[1], c[0] - b[0])
        return abs((after - before + math.pi) % (2 * math.pi) - math.pi)

    # Where the pen started is not a corner unless the line turns there; nor is a wobble.
    while len(corners) > 2 and turn(flattest := min(range(len(corners)), key=turn)) < 0.6:
        del corners[flattest]
    if len(corners) == 3:
        return "triangle"
    if len(corners) == 4:
        square = [abs(turn(i) - math.pi / 2) < 0.35 for i in range(4)]
        if fine and not all(square):
            return "quadrilateral"
        sides = [math.dist(corners[i], corners[(i + 1) % 4]) for i in range(4)]
        a, b = sides[0] + sides[2], sides[1] + sides[3]
        return "square" if min(a, b) / (max(a, b) or 1) >= 0.8 else "rectangle"
    if fine and len(corners) in (5, 6):
        return "pentagon" if len(corners) == 5 else "hexagon"
    return "circle" if len(corners) > 4 and round_ < 0.15 else None


def _shapes(params: CanvasParams, task: ShapesTask, state: State) -> TaskResult:
    # Looser than a ring round a thing: a child's corners seldom meet. The sheet's or task's own values still win.
    limits = _limits(Tolerances(ring_gap=0.25, ring_join=40.0), params.tolerances, task.tolerances)
    region = next(r.polygon for r in params.scene.regions if r.id == task.region)
    there = [s for s in state.strokes if _share_in(s, region) > 0.5]
    if not there:
        return _judged(task, "empty", {}, [task.region])
    wanted = {n.shape for n in task.need} | ({task.net.plus, task.net.minus} if task.net else set[str]())
    fine = bool(wanted & {"pentagon", "hexagon", "quadrilateral"})
    rings = _join_rings(there, limits)
    found = Counter(filter(None, (_shape_of(s, fine) for s in rings)))
    if task.net or task.order or task.relations or any(n.detailed or n.shape == "quadrilateral" for n in task.need):
        return _detailed_shapes(params, task, [(k, s) for s in rings if (k := _shape_of(s, fine))], there)
    facts: dict[str, Any] = {"shapes": dict(found)}
    left = Counter(found)
    reason: str | None = None
    # Squares are asked for first: any over also count as the rectangles they are.
    for need in sorted(task.need, key=lambda n: n.shape == "rectangle"):
        have = left[need.shape] + (left["square"] if need.shape == "rectangle" else 0)
        if have < need.count.min:
            reason = reason or "shape_missing"
        elif have > need.count.max:
            reason = reason or "too_many"
        used = min(have, need.count.min)
        if need.shape == "rectangle":
            from_rectangles = min(used, left["rectangle"])
            left["rectangle"] -= from_rectangles
            left["square"] -= used - from_rectangles
        else:
            left[need.shape] -= used
    met = sum(min(found[n.shape], n.count.min) for n in task.need) / (sum(n.count.min for n in task.need) or 1)
    return _judged(task, reason, facts, [task.region] if reason else [], min(met, 0.99))


def _is_a(found: str, wanted: str) -> bool:
    if wanted == "rectangle":
        return found in ("rectangle", "square")
    if wanted == "quadrilateral":
        return found in ("rectangle", "square", "quadrilateral")
    return found == wanted


def _filled(shape: Stroke, strokes: Sequence[Stroke], limits: _Limits) -> tuple[float, str | None]:
    """How much of a drawn outline is scribbled over by other strokes inside it, and mostly in which ink."""
    inner = [s for s in strokes if s.seq != shape.seq and _share_in(s, shape.points) > 0.8]
    cells = _polygon_cells(shape.points)
    if not inner or not cells:
        return 0.0, None
    cover = _covered_cells(inner, limits)
    painted = set[tuple[int, int]]().union(*cover.values())
    ink = max(cover, key=lambda k: len(cover[k]))
    return sum(c in painted for c in cells) / len(cells), ink


def _fits(need: ShapeNeed, kind: str, stroke: Stroke, strokes: Sequence[Stroke], limits: _Limits) -> bool:
    if not _is_a(kind, need.shape) or (need.ink and stroke.ink != need.ink):
        return False
    x0, y0, x1, y1 = _box(stroke.points)
    for span, size in ((need.width, x1 - x0), (need.height, y1 - y0)):
        if span and not span[0] <= size <= span[1]:
            return False
    if need.fill or need.fill_ink:
        share, ink = _filled(stroke, strokes, limits)
        if need.fill == "outline":
            return share < 0.2
        if share < 0.5 or (need.fill_ink and ink != need.fill_ink):
            return False
    return True


def _detailed_shapes(
    params: CanvasParams, task: ShapesTask, found: list[tuple[str, Stroke]], there: list[Stroke]
) -> TaskResult:
    limits = _limits(params.tolerances, task.tolerances)
    facts: dict[str, Any] = {"shapes": dict(Counter(k for k, _ in found))}
    if task.net:
        value = sum(_is_a(k, task.net.plus) for k, _ in found) - sum(_is_a(k, task.net.minus) for k, _ in found)
        facts["net"] = value
        reason = "shape_missing" if not found else None if value == task.net.value else "wrong_count"
        return _judged(task, reason, facts, [task.region] if reason else [])
    given: list[list[Stroke]] = [[] for _ in task.need]
    # The most particular needs choose first, so a plain one does not take a shape another must have.
    order = sorted(range(len(task.need)), key=lambda i: (not task.need[i].detailed, task.need[i].shape == "rectangle"))
    left = list(found)
    for i in order:
        need = task.need[i]
        for item in list(left):
            if len(given[i]) < need.count.max and _fits(need, item[0], item[1], there, limits):
                given[i].append(item[1])
                left.remove(item)
    reason: str | None = None
    if any(len(g) < n.count.min for g, n in zip(given, task.need, strict=True)):
        reason = "shape_missing"
    elif any(_is_a(kind, n.shape) for kind, _ in left for n in task.need):
        reason = "too_many"
    if reason is None and task.order:
        row = sorted(found, key=lambda x: _centre(x[1].points)[0])
        seen = [s.ink if task.order[0] in INKS else k for k, s in row]
        cycle = len(task.order)
        if not any(all(x == task.order[(i + at) % cycle] for i, x in enumerate(seen)) for at in range(cycle)):
            reason = "wrong_order"
    if reason is None:
        for r in task.relations:
            for a in given[r.a]:
                centre = _centre(a.points)
                if r.is_ == "inside":
                    ok = any(_inside(centre, b.points) for b in given[r.b])
                else:
                    ok = any(centre[1] < _box(b.points)[1] + 10 for b in given[r.b])
                if not ok:
                    reason = "wrong_place"
    met = sum(min(len(g), n.count.min) for g, n in zip(given, task.need, strict=True))
    share = met / (sum(n.count.min for n in task.need) or 1)
    return _judged(task, reason, facts, [task.region] if reason else [], min(share, 0.99))


def _points(params: CanvasParams, task: PointsTask, state: State) -> TaskResult:
    objects = {o.id: o for o in params.scene.objects}
    limits = _limits(params.tolerances, task.tolerances)
    tol = task.tolerance
    got: set[int] = set()
    extra = 0
    if task.cards is not None:
        for stroke in state.strokes:
            if stroke.length < limits.noise_length:
                continue
            ends = (stroke.points[0], stroke.points[-1])
            for k, (card, point) in enumerate(zip(task.cards, task.points, strict=True)):
                if any(
                    _distance(a, objects[card]) <= limits.join_pad and math.dist(b, point) <= tol
                    for a, b in (ends, ends[::-1])
                ):
                    got.add(k)
                    break
            else:
                extra += 1
        marked = bool(got or extra)
    else:
        centres: list[tuple[Point, float]] = [(s.at, 0.0) for s in state.stamps]
        for mark in _marks(state.strokes, limits):
            x0, y0, x1, y1 = _box([p for s in mark for p in s.points])
            centres.append((((x0 + x1) / 2, (y0 + y1) / 2), max(x1 - x0, y1 - y0)))
        largest = 2 * tol if task.mark == "dot" else 3 * tol
        pairs = sorted(
            (math.dist(at, point), i, k)
            for i, (at, size) in enumerate(centres)
            if size <= largest
            for k, point in enumerate(task.points)
            if math.dist(at, point) <= tol
        )
        used: set[int] = set()
        for _, i, k in pairs:
            if i not in used and k not in got:
                used.add(i)
                got.add(k)
        extra = len(centres) - len(used)
        marked = bool(centres)
    facts: dict[str, Any] = {"found": len(got), "extra": extra}
    if not marked:
        return _judged(task, "empty", facts)
    reason = "extra" if extra else "missing" if len(got) < len(task.points) else None
    return _judged(task, reason, facts, [task.id] if reason else [], min(len(got) / (len(task.points) + extra), 0.99))


def _containers(params: CanvasParams, task: ContainersTask, state: State) -> TaskResult:
    counts: list[int] = []
    for ident in task.regions:
        region = next(r for r in params.scene.regions if r.id == ident).polygon
        strokes = [s for s in state.strokes if _share_in(s, region) > 0.5]
        marks = _marks(strokes, _limits(params.tolerances, task.tolerances))
        counts.append(len(marks) + sum(_inside(s.at, region) for s in state.stamps))
    facts: dict[str, Any] = {"regions": dict(zip(task.regions, counts, strict=True))}
    if not any(counts):
        return _judged(task, "empty", facts, task.regions)
    wrong: list[str] = []
    reason: str | None = None
    if task.parity:
        wrong = [i for i, n in zip(task.regions, counts, strict=True) if (n % 2 == 0) != (task.parity == "even")]
        reason = "wrong_count" if wrong else None
    if task.allowed is not None and reason is None:
        wrong = [i for i, n in zip(task.regions, counts, strict=True) if n not in task.allowed]
        reason = "wrong_count" if wrong else None
    if task.different and reason is None:
        wrong = [i for i, n in zip(task.regions, counts, strict=True) if counts.count(n) > 1]
        reason = "not_distinct" if wrong else None
    if task.filled is not None and reason is None and (full := sum(map(bool, counts))) != task.filled:
        wrong = [i for i, n in zip(task.regions, counts, strict=True) if n]
        reason = "too_few" if full < task.filled else "too_many"
    if task.sum is not None and reason is None and sum(counts) != task.sum:
        wrong, reason = list(task.regions), "too_few" if sum(counts) < task.sum else "too_many"
    return _judged(task, reason, facts, wrong)


def _clusters(params: CanvasParams, task: ClustersTask, state: State) -> TaskResult:
    region = next(r for r in params.scene.regions if r.id == task.region).polygon
    strokes = [s for s in state.strokes if _share_in(s, region) > 0.5]
    marks = _marks(strokes, _limits(params.tolerances, task.tolerances))
    dense = [[p for s in m for p in resample(s.points, 8)][:300] for m in marks]
    facts: dict[str, Any] = {"count": len(marks)}
    if not marks:
        return _judged(task, "empty", facts, [task.region])
    total = sum(task.sizes)
    if len(marks) != total:
        reason = "too_few" if len(marks) < total else "too_many"
        return _judged(task, reason, facts, [task.region], min(len(marks), total) / max(len(marks), total) * 0.9)
    # Single linkage: join the nearest marks first, and stop when as many heaps are left as are asked for.
    gaps = sorted(
        (min(math.dist(p, q) for p in dense[i] for q in dense[j]), i, j)
        for i, j in itertools.combinations(range(min(len(dense), 80)), 2)
    )
    heap = list(range(len(dense)))
    heaps, widest, between = len(dense), 0.0, math.inf
    for gap, i, j in gaps:
        if heap[i] == heap[j]:
            continue
        if heaps == len(task.sizes):
            between = gap
            break
        old, new = heap[j], heap[i]
        heap = [new if h == old else h for h in heap]
        heaps, widest = heaps - 1, gap
    sizes = sorted(Counter(heap).values())
    facts["heaps"] = sizes
    if between < 1.5 * widest:
        # Spread out too evenly to say where one group ends: not wrong.
        return TaskResult(task.id, task.type, None, "done", None, facts, score=1.0)
    reason = None if sizes == sorted(task.sizes) else "wrong_group"
    return _judged(task, reason, facts, [task.region] if reason else [])


def _columns(centres: Sequence[Point], width: float) -> list[list[int]]:
    """The dots standing in each column, left to right, as places in `centres`."""
    out: list[list[int]] = []
    last = -math.inf
    for i in sorted(range(len(centres)), key=lambda k: centres[k]):
        x = centres[i][0]
        if x - last > width:
            out.append([])
        out[-1].append(i)
        last = x
    return out


def _copy(params: CanvasParams, task: CopyTask, state: State) -> TaskResult:
    objects = {o.id: o for o in params.scene.objects}
    limits = _limits(params.tolerances, task.tolerances)
    area = next(r for r in params.scene.regions if r.id == task.area).polygon
    areas = [
        next(r for r in params.scene.regions if r.id == t.area).polygon for t in params.tasks if isinstance(t, CopyTask)
    ]
    mine = [s for s in state.strokes if _share_in(s, area) > 0.5]
    # Marks outside every copy area (on the model, say) are strays; a sheet with other tasks has its own to judge.
    alone = all(isinstance(t, CopyTask) for t in params.tasks)
    stray = [s for s in state.strokes if alone and not any(_share_in(s, a) > 0.5 for a in areas)]
    facts: dict[str, Any] = {"strokes": len(mine), "stray": len(stray)}
    if not mine:
        return _judged(task, "empty", facts, [task.area])
    model = [objects[i] for i in task.model]
    if stray:
        return _judged(task, "extra", facts, [task.area])
    if task.dots:
        marks = _marks(mine, limits)
        drawn = [_centre([p for s in m for p in s.points]) for m in marks]
        printed = [_centre(o.shape) for o in model]
        xs = sorted({round(x) for x, _ in printed})
        apart = min((b - a for a, b in itertools.pairwise(xs) if b - a > 5), default=60)
        want = _columns(printed, apart / 2)
        # The copy may be bigger or smaller: its own spread says how far apart its columns are.
        x0, _, x1, _ = _box(drawn)
        px0, _, px1, _ = _box(printed)
        wide = (x1 - x0) / ((px1 - px0) or 1) if len(want) > 1 else 1.0
        columns = _columns(drawn, max(apart * wide / 2, 15))
        got = [len(column) for column in columns]
        facts |= {"columns": got}
        if got != [len(column) for column in want]:
            return _judged(task, "wrong_count", facts, [task.area])
        if task.ink == "match":
            # Column by column: each may be printed in its own colour. A part with no ink colour takes any.
            for theirs, mine_ in zip(want, columns, strict=True):
                fills = Counter(model[i].fill for i in theirs)
                used = Counter(marks[i][0].ink for i in mine_)
                if all(f in INKS for f in fills) and used != fills:
                    return _judged(task, "wrong_ink", facts, [task.area])
        return _judged(task, None, facts)
    paths = [list(o.shape) if o.line else [*o.shape, o.shape[0]] for o in model]
    mx0, my0, mx1, my1 = _box([p for line in paths for p in line])
    dx0, dy0, dx1, dy1 = _box([p for s in mine for p in s.points])
    size = max(mx1 - mx0, my1 - my0) or 1.0
    factor = task.scale or max(dx1 - dx0, dy1 - dy0) / size or 1.0
    shift = ((dx0 + dx1) / 2 - (mx0 + mx1) / 2 * factor, (dy0 + dy1) / 2 - (my0 + my1) / 2 * factor)
    moved = [[(x * factor + shift[0], y * factor + shift[1]) for x, y in line] for line in paths]
    tol = max(task.tolerance * size * factor, 6.0)
    ink = _Cloud((p for s in mine for p in resample(s.points, 3)), tol)
    guide = _Cloud((p for line in moved for p in resample(line, 3)), tol)
    reference = [p for line in moved for p in resample(line, 5)]
    points = [p for s in mine for p in resample(s.points, 5)]
    coverage = sum(ink.near(p) for p in reference) / len(reference)
    precision = sum(guide.near(p) for p in points) / len(points)
    facts |= {"coverage": round(coverage, 3), "precision": round(precision, 3)}
    share = min(coverage, precision)
    if share < 0.7:
        return _judged(task, "copy_shape", facts, [task.area], min(share, 0.99))
    if task.ink == "match":
        for obj, line in zip(model, moved, strict=True):
            near = _Cloud(resample(line, 3), tol)
            used = Counter(s.ink for s in mine for p in resample(s.points, 5) if near.near(p))
            if obj.fill in INKS and used and used.most_common(1)[0][0] != obj.fill:
                return _judged(task, "wrong_ink", facts, [obj.id])
    if share < 0.85:
        # Neither clearly a copy nor clearly not.
        return TaskResult(task.id, task.type, None, "done", None, facts, score=1.0)
    return _judged(task, None, facts)


def _portion(params: CanvasParams, task: PortionTask, state: State) -> TaskResult:
    obj = next(o for o in params.scene.objects if o.id == task.target)
    x0, y0, x1, y1 = _box(obj.shape)
    across = x1 - x0 >= y1 - y0
    long = (x1 - x0) if across else (y1 - y0)
    pad = 15.0
    near = [p for s in state.strokes for p in resample(s.points, 3) if _distance(p, obj) <= pad]
    total = sum(len(resample(s.points, 3)) for s in state.strokes)
    facts: dict[str, Any] = {}
    if not near:
        return _judged(task, "empty", facts, [task.target])
    bins = {int(((p[0] - x0) if across else (p[1] - y0)) // 5) for p in near}
    inked = min(len(bins) * 5.0, long)
    wanted = task.length if task.length is not None else cast("float", task.fraction) * long
    facts["length"] = inked
    reason: str | None = None
    if len(near) < 0.8 * total:
        reason = "outside"
    elif task.ink and any(s.ink != task.ink for s in state.strokes):
        reason, facts["ink"] = "wrong_ink", task.ink
    elif abs(inked - wanted) > task.tolerance:
        reason = "too_few" if inked < wanted else "too_many"
    return _judged(
        task, reason, facts, [task.target] if reason else [], min(min(inked, wanted) / max(inked, wanted), 0.99)
    )


def _bridge(params: CanvasParams, task: BridgeTask, state: State) -> TaskResult:
    objects = {o.id: o for o in params.scene.objects}
    limits = _limits(params.tolerances, task.tolerances)
    one, two = (objects[i] for i in task.lines)
    strokes = [s for s in state.strokes if s.length >= limits.noise_length]
    if not strokes:
        return _judged(task, "empty", {}, list(task.lines))
    if len(strokes) > 1:
        return _judged(task, "extra", {}, list(task.lines))
    stroke = strokes[0]
    a, b = stroke.points[0], stroke.points[-1]
    joins = any(
        _distance(p, one) <= limits.join_pad / 2 and _distance(q, two) <= limits.join_pad / 2
        for p, q in ((a, b), (b, a))
    )
    facts: dict[str, Any] = {}
    if not joins:
        reason = "not_connected"
    else:
        run = math.atan2(one.shape[-1][1] - one.shape[0][1], one.shape[-1][0] - one.shape[0][0])
        off = abs(math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]) - run)) % 180
        facts["angle"] = round(off, 1)
        straight = math.dist(a, b) >= 0.9 * stroke.length
        reason = None if straight and abs(off - 90) <= task.angle else "not_square"
    return _judged(task, reason, facts, list(task.lines) if reason else [])


@dataclass
class CanvasResult:
    tasks: list[TaskResult]

    @property
    def passed(self) -> bool:
        return all(t.passed for t in self.tasks)


def interpret(params: CanvasParams, response: object) -> CanvasResult:
    """Replay the response and judge every task. Raises `InkError` for an unreadable response."""
    state = replay(params, response)
    results: list[TaskResult] = []
    grouped = any(isinstance(t, GroupTask) for t in params.tasks)
    coloured = replace(state, strokes=_split_colouring(params, state)[0]) if grouped else state
    for task in params.tasks:
        if isinstance(task, ColourTask):
            results.append(_colour(params, task, coloured))
        elif isinstance(task, PlaceTask):
            results.append(_place(params, task, state))
        elif isinstance(task, SelectTask):
            results.append(_select(params, task, state))
        elif isinstance(task, JoinTask):
            results.append(_join(params, task, state))
        elif isinstance(task, TraceTask):
            results.append(_trace(params, task, state))
        elif isinstance(task, ShadeTask):
            results.append(_shade(params, task, state))
        elif isinstance(task, LinesumTask):
            results.append(_linesum(task, state))
        elif isinstance(task, CopyrowTask):
            results.append(_copyrow(params, task, state))
        elif isinstance(task, WriteTask):
            results.append(_write(params, task, state))
        elif isinstance(task, ShapesTask):
            results.append(_shapes(params, task, state))
        elif isinstance(task, GroupTask):
            results.append(_group(params, task, state))
        elif isinstance(task, PointsTask):
            results.append(_points(params, task, state))
        elif isinstance(task, ContainersTask):
            results.append(_containers(params, task, state))
        elif isinstance(task, ClustersTask):
            results.append(_clusters(params, task, state))
        elif isinstance(task, CopyTask):
            results.append(_copy(params, task, state))
        elif isinstance(task, PortionTask):
            results.append(_portion(params, task, state))
        elif isinstance(task, BridgeTask):
            results.append(_bridge(params, task, state))
        else:
            results.append(_route(params, task, state))
    return CanvasResult(results)


def accepts(params: CanvasParams, response: object) -> bool:
    """True if every task passes; never raises for a bad response."""
    try:
        return interpret(params, response).passed
    except InkError:
        return False


_SENTENCES: dict[str, str] = {
    "empty": "Have a go first.",
    "too_few": "Count again. There need to be more.",
    "too_many": "Count again. There are too many.",
    "missing": "There is one more to find.",
    "extra": "Look again. One of these does not belong.",
    "wrong_choice": "Look again at the ones you chose.",
    "ambiguous": "Ring just one at a time.",
    "mismatch": "This line joins two that do not match.",
    "reused": "Join each one only once.",
    "incomplete": "Go all the way along the grey line.",
    "off_line": "Stay nearer the grey line.",
    "wrong_start": "Start at the start of the grey line.",
    "wrong_direction": "Go the other way along the line.",
    "copy_missing": "Fill every box.",
    "copy_shape": "Look at the shape and try that box again.",
    "not_connected": "Draw one line from the start to the end.",
    "left_path": "Stay inside the path.",
    "not_coloured": "There is one more to colour.",
    "outside": "Try to stay inside the lines.",
    "unfinished": "Colour in the white bits too.",
    "coloured_extra": "Leave the others blank.",
    "wrong_comparison": "Count each colour again.",
    "not_same": "Colour the ones that match the same.",
    "not_distinct": "Make each one different.",
    "too_small": "Use bigger numbers.",
    "wrong_sum": "Add up each line again.",
    "wrong_values": "Use each of the numbers once.",
    "shape_missing": "Draw all the shapes you need.",
    "wrong_group": "Count what is inside this loop.",
    "shared": "This one is in two loops.",
    "open_loop": "Close this loop.",
    "more_groups": "You can make another group.",
    "wrong_coins": "Draw one coin for each group.",
    "unclear": "Draw your tick or cross again, a bit bigger.",
    "wrong_way": "Look which way each one should lie.",
    "no_sign": "Now write the sign.",
    "wrong_sign": "Look again at your sign.",
    "unequal": "Give each the same number.",
    "too_often": "You have used a number too many times.",
    "wrong_order": "Look at the pattern along the row.",
    "wrong_place": "Look where each shape goes.",
    "not_square": "Draw a straight line, square to both lines.",
}


def feedback(params: CanvasParams, response: object) -> dict[str, Any]:
    """One sentence about the first failing task, and the ids to highlight. The learner's work is kept."""
    try:
        result = interpret(params, response)
    except InkError:
        return {"task": None, "message": "Something did not come through. Try again.", "highlight": []}
    for task in result.tasks:
        if task.passed:
            continue
        reason = task.reason or "empty"
        ink = task.facts.get("ink")
        if task.type == "linesum" and reason == "not_same":
            message = "The same shape is the same number."
        elif task.type == "join" and reason == "wrong_direction":
            message = "An arrow points the wrong way."
        elif task.type == "join" and reason == "reused":
            message = "Make each one different." if task.facts.get("combos") else _SENTENCES[reason]
        elif task.type == "shade" and reason == "wrong_ink":
            message = f"Use the {ink} one."
        elif task.type == "place" and reason == "wrong_comparison":
            message = "Count each group again."
        elif reason in ("wrong_count", "wrong_ink") and ink:
            message = f"Count the {ink} ones again."
        else:
            message = _SENTENCES.get(reason, "Look again.")
        return {"task": task.id, "message": message, "highlight": task.highlight}
    praise = "Well done." if any(t.status == "correct" for t in result.tasks) else "Nice work."
    return {"task": None, "message": praise, "highlight": []}


# --------------------------------------------------------------------------------------------------- generate

_DIGITS: dict[str, list[list[tuple[float, float]]]] = {
    "0": [[(50, 0), (20, 10), (5, 50), (20, 90), (50, 100), (80, 90), (95, 50), (80, 10), (50, 0)]],
    "1": [[(30, 20), (55, 0), (55, 100)]],
    "2": [[(15, 25), (30, 5), (60, 0), (80, 18), (78, 38), (15, 100), (90, 100)]],
    "3": [[(18, 10), (55, 0), (80, 20), (70, 42), (40, 50), (72, 58), (85, 78), (60, 100), (15, 90)]],
    "4": [[(60, 0), (8, 68), (92, 68)], [(68, 28), (68, 100)]],
    "5": [[(22, 0), (18, 48), (55, 40), (85, 60), (80, 88), (50, 100), (15, 90)], [(22, 0), (82, 0)]],
    "6": [[(72, 0), (35, 30), (15, 68), (28, 95), (60, 100), (82, 80), (72, 58), (45, 52), (18, 66)]],
    "7": [[(12, 0), (90, 0), (40, 100)]],
    "8": [[(50, 50), (22, 30), (35, 5), (65, 5), (78, 30), (50, 50), (18, 72), (32, 98), (68, 98), (82, 72), (50, 50)]],
    "9": [[(80, 30), (55, 48), (25, 42), (18, 20), (42, 0), (72, 6), (80, 30), (76, 100)]],
    "square": [[(0, 0), (0, 100), (100, 100), (100, 0), (0, 0)]],
    "triangle": [[(50, 0), (0, 100), (100, 100), (50, 0)]],
    "plus": [[(50, 0), (50, 100)], [(0, 50), (100, 50)]],
    "minus": [[(0, 50), (100, 50)]],
    "equals": [[(0, 30), (100, 30)], [(0, 70), (100, 70)]],
    "percent": [
        [(90, 0), (10, 100)],
        [(20, 5), (8, 18), (20, 32), (32, 18), (20, 5)],
        [(80, 68), (68, 82), (80, 95), (92, 82), (80, 68)],
    ],
    "less": [[(90, 5), (10, 50), (90, 95)]],
    "greater": [[(10, 5), (90, 50), (10, 95)]],
    "circle": [[(50 + 50 * math.sin(a * math.pi / 12), 50 - 50 * math.cos(a * math.pi / 12)) for a in range(25)]],
}


def digit_paths(name: str, x: float, y: float, size: float) -> list[list[tuple[float, float]]]:
    """Reference strokes for a digit `0`-`9`, a sign (`plus`, `minus`, `equals`, `less`, `greater`) or `square`,
    `triangle`, `circle`, in a box `size` high at (x, y)."""
    k = size / 100
    return [[(round(x + px * k, 1), round(y + py * k, 1)) for px, py in path] for path in _DIGITS[name]]


_WORDS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten")
_KINDS = {"circle": "circles", "square": "squares", "triangle": "triangles", "star": "stars", "heart": "hearts"}


def _outline(kind: str, cx: float, cy: float, r: float) -> list[tuple[float, float]]:
    def at(dx: float, dy: float) -> tuple[float, float]:
        return (round(cx + dx * r, 1), round(cy + dy * r, 1))

    if kind == "square":
        return [at(-0.85, -0.85), at(0.85, -0.85), at(0.85, 0.85), at(-0.85, 0.85)]
    if kind == "triangle":
        return [at(0, -1), at(0.95, 0.75), at(-0.95, 0.75)]
    if kind == "star":
        return [
            at(
                math.sin(i * math.pi / 5) * (1 if i % 2 == 0 else 0.45),
                -math.cos(i * math.pi / 5) * (1 if i % 2 == 0 else 0.45),
            )
            for i in range(10)
        ]
    if kind == "heart":
        return [
            at(0, 1),
            at(-1, 0),
            at(-0.95, -0.6),
            at(-0.5, -0.85),
            at(0, -0.4),
            at(0.5, -0.85),
            at(0.95, -0.6),
            at(1, 0),
        ]
    return [at(math.cos(i * math.pi / 8), math.sin(i * math.pi / 8)) for i in range(16)]


def _cells(rng: random.Random, n: int) -> list[tuple[float, float]]:
    """`n` distinct places on a 4 by 3 grid that cannot overlap."""
    places = [(140 + 240 * c, 150 + 200 * r) for r in range(3) for c in range(4)]
    return rng.sample(places, n)


def generate(rng: random.Random | int, task: str = "any") -> CanvasParams:
    """A new round of one task type (`colour`, `place`, `join`, `select`, `trace`), deterministic for a seed."""
    if isinstance(rng, int):
        rng = random.Random(rng)  # noqa: S311 (a seeded layout, not a secret)
    types = ("colour", "place", "join", "select", "trace")
    chosen = rng.choice(types) if task == "any" else task
    if chosen not in types:
        raise ValueError(f"cannot generate a {task!r} round; author its params instead")
    kind = rng.choice(sorted(_KINDS))
    many = _KINDS[kind]
    objects: list[SceneObject] = []
    regions: list[SceneRegion] = []
    stamp: Stamp | None = None
    tools: list[str] = ["pen", "eraser"]
    inks: list[str] = ["black"]
    item: Any
    if chosen == "colour":
        n = rng.randint(3, 9)
        k = rng.randint(1, n - 1)
        ink = rng.choice(["red", "blue", "green"])
        objects = [
            SceneObject(id=f"o{i}", kind=kind, shape=_outline(kind, x, y, 70))
            for i, (x, y) in enumerate(_cells(rng, n))
        ]
        tools, inks = ["fill", "eraser"], ["red", "blue", "green"]
        item = ColourTask(id="t1", targets=[o.id for o in objects], rule=ColourRule(counts={cast("Ink", ink): k}))
        text = f"Colour {_WORDS[k]} of the {many if k > 1 else kind} {ink}."
        if k == 1:
            text = f"Colour one of the {many} {ink}."
    elif chosen == "place":
        k = rng.randint(1, 9)
        objects = [SceneObject(id="plate", kind="decor", shape=_outline("square", 500, 350, 300))]
        regions = [SceneRegion(id="box", polygon=_outline("square", 500, 350, 300))]
        tools, stamp = ["stamp", "eraser"], Stamp(kind=kind)
        item = PlaceTask(id="t1", region="box", count=k)
        text = f"Put {_WORDS[k]} {many if k > 1 else kind} in the box."
    elif chosen == "join":
        n = rng.randint(3, 5)
        sizes = rng.sample(range(1, 7), n)
        rows = [120 + i * 115 for i in range(n)]
        right_order = rng.sample(range(n), n)
        left: list[str] = []
        right: list[str] = []
        pairs: list[tuple[str, str]] = []
        for side, x, order in (("l", 180, list(range(n))), ("r", 820, right_order)):
            for row, which in enumerate(order):
                ident = f"{side}{row}"
                objects.append(
                    SceneObject(
                        id=ident, kind="card", shape=_outline("square", x, rows[row], 55), group=str(sizes[which])
                    )
                )
                for d in range(sizes[which]):
                    dot = _outline("circle", x - 28 + 28 * (d % 3), rows[row] - 14 + 28 * (d // 3), 10)
                    objects.append(SceneObject(id=f"{ident}-{d}", kind="decor", shape=dot, fill="black"))
                (left if side == "l" else right).append(ident)
        for a in left:
            for b in right:
                groups = {o.id: o.group for o in objects}
                if groups[a] == groups[b]:
                    pairs.append((a, b))
        item = JoinTask(id="t1", left=left, right=right, pairs=[*pairs], oneToOne=True)
        text = "Draw a line to join the boxes that have the same number of dots."
    elif chosen == "select":
        other = rng.choice(sorted(set(_KINDS) - {kind}))
        k = rng.randint(1, 2)
        kinds = [kind] * k + [other] * (5 - k)
        rng.shuffle(kinds)
        objects = [
            SceneObject(id=f"o{i}", kind=name, shape=_outline(name, x, y, 70))
            for i, (name, (x, y)) in enumerate(zip(kinds, _cells(rng, 5), strict=True))
        ]
        item = SelectTask(id="t1", targets=[o.id for o in objects], correct=[o.id for o in objects if o.kind == kind])
        text = f"Put a ring around {f'all the {many}' if k > 1 else f'the {kind}'}."
    else:
        name = rng.choice(sorted(_DIGITS))
        paths = digit_paths(name, 320, 120, 440)
        objects = [SceneObject(id=f"g{i}", kind="guide", shape=list(path), line=True) for i, path in enumerate(paths)]
        item = TraceTask(id="t1", paths=paths, ordered=name.isdigit())
        text = f"Trace over the grey {f'number {_WORDS[int(name)]}' if name.isdigit() else name}."
    return CanvasParams(
        scene=Scene(objects=objects, regions=regions),
        tools=cast("list[Literal['pen', 'fill', 'stamp', 'eraser']]", tools),
        inks=cast("list[Ink]", inks),
        tasks=[item],
        stamp=stamp,
        instruction=text,
    )


def mark_path(shape: Sequence[Point], mark: str) -> list[Point]:
    """The points of a stroke that selects `shape` with this kind of mark (`any` is drawn as a ring)."""
    cx, cy = _centre(shape)
    x0, y0, x1, y1 = _box(shape)
    if mark in ("ring", "any"):
        r = max(x1 - x0, y1 - y0) / 2 + 10
        return [(cx + r * math.cos(i / 6), cy + r * math.sin(i / 6)) for i in range(38)]
    if mark == "underline":
        return [(x0, y1 + 20), (x1, y1 + 20)]
    return [(cx - 15, cy), (cx, cy + 15), (cx + 20, cy - 15)]


def _route_path(task: RouteTask, start: SceneObject, end: SceneObject, pad: float) -> list[Point]:
    """The shortest way from start to end that stays in the corridor, turning just inside its corners; the straight
    line when there is none."""
    a, b = _centre(start.shape), _centre(end.shape)
    nodes: list[Point] = [a, b]
    for x, y in task.corridor:
        for dx, dy in ((8, 8), (8, -8), (-8, 8), (-8, -8), (8, 0), (-8, 0), (0, 8), (0, -8)):
            if _inside((x + dx, y + dy), task.corridor):
                nodes.append((x + dx, y + dy))

    def clear(p: Point, q: Point) -> bool:
        return all(
            _inside(s, task.corridor) or _distance(s, start) <= pad or _distance(s, end) <= pad
            for s in resample([p, q], 3)
        )

    best: dict[int, tuple[float, list[Point]]] = {0: (0.0, [a])}
    todo = set(range(len(nodes)))
    while reached := [i for i in todo if i in best]:
        i = min(reached, key=lambda k: best[k][0])
        if i == 1:
            return best[i][1]
        todo.remove(i)
        length, path = best[i]
        for j in todo:
            d = length + math.dist(nodes[i], nodes[j])
            if (j not in best or d < best[j][0]) and clear(nodes[i], nodes[j]):
                best[j] = (d, [*path, nodes[j]])
    return [a, b]


def _colouring(params: CanvasParams, rule: ColourRule, targets: Sequence[str]) -> dict[str, str]:
    """A colouring that satisfies one rule."""
    among = list(rule.among or targets)
    if rule.ids is not None:
        return dict(rule.ids)
    if rule.parity is not None:
        queue = iter(among)
        return {next(queue): ink for ink, p in rule.parity.items() for _ in range(2 if p == "even" else 1)}
    if rule.any_ink is not None:
        ink = next(i for i in params.inks if i not in rule.any_ink.not_)
        return dict.fromkeys(among[: rule.any_ink.count], ink)
    if rule.unit_counts is not None:
        ink = params.inks[0]
        units = sorted(rule.unit_counts.units, key=len)
        return {i: ink for u, n in zip(units, sorted(rule.unit_counts.counts), strict=True) for i in u[:n]}
    if rule.counts is not None or rule.count_range is not None:
        counts: dict[str, int] = {str(k): v for k, v in (rule.counts or {}).items()}
        counts |= {str(k): r.min for k, r in (rule.count_range or {}).items()}
        queue = iter(among)
        return {next(queue): ink for ink, n in counts.items() for _ in range(n)}
    if rule.compare is not None:
        a, op, b = rule.compare
        total = rule.total or (1 if op in "<>" else 2)
        x = {"=": total // 2, "<=": total // 2, ">=": total - total // 2, ">": total // 2 + 1, "<": (total - 1) // 2}[
            op
        ]
        queue = iter(among)
        return {next(queue): ink for ink, n in ((a, x), (b, total - x)) for _ in range(n)}
    if rule.same is not None:
        inks = params.inks
        return {i: inks[k % len(inks) if rule.differ else 0] for k, g in enumerate(rule.same) for i in g}
    if rule.distinct is not None:
        d = rule.distinct
        if d.sets is not None:
            units = d.units[: d.need or len(d.units)]
            seen: set[tuple[str, ...]] = set()
            picked: dict[str, str] = {}
            queue_ways = iter(d.sets)
            for unit in units:
                for way in queue_ways:
                    inks = tuple(x or "" for x in way)
                    key = tuple(sorted(inks)) if d.unordered else inks
                    if d.rotations:
                        key = min(key[i:] + key[:i] for i in range(len(key)))
                    if any(inks) and key not in seen:
                        seen.add(key)
                        picked |= {i: ink for i, ink in zip(unit, inks, strict=True) if ink}
                        break
            return picked
        choose = itertools.combinations_with_replacement if d.unordered else None
        size = len(d.units[0])
        ways = choose(d.inks, size) if choose else itertools.product(d.inks, repeat=size)
        units = d.units[: d.need or len(d.units)]
        return {i: ink for unit, way in zip(units, ways, strict=False) for i, ink in zip(unit, way, strict=True)}
    p = cast("PerGroup", rule.per_group)
    out: dict[str, str] = {}
    for group in p.groups:
        if p.each is None:
            out |= dict.fromkeys(group, (p.one_of or [])[0])
        else:
            queue = iter(group)
            out |= {next(queue): ink for ink, n in p.each.items() for _ in range(n)}
    return out


def _placing(task: PlaceTask) -> dict[str, int]:
    """How many marks to put in each region so that the count and every relation hold."""
    low, high = 1, 1
    if task.count == 0:
        return {task.region: 0}
    if task.relative is not None:
        wanted = task.relative.than + (1 if task.relative.is_ == "more" else -1)
        return {task.region: max(wanted, 0)}
    if task.count is not None:
        low, high = (task.count, task.count) if isinstance(task.count, int) else (task.count.min, task.count.max)
    named = [e for r in task.relate for e in (r.a, r.b) if isinstance(e, str)]
    ids = list(dict.fromkeys([task.region, *named, *task.ink_at]))
    need = {i: max(1, len(at.inks) if at.all else 1) for i, at in task.ink_at.items()}
    if not task.relate:
        counts = dict.fromkeys(ids, 0) | need
        counts[task.region] = low if task.count is not None else max(1, counts[task.region])
        return counts
    order = {i: k for k, i in enumerate(ids)}
    # Each relation is checked as soon as the last of its regions has a number, which prunes the search.
    due: list[list[Relation]] = [[] for _ in ids]
    for r in task.relate:
        due[max((order[e] for e in (r.a, r.b) if isinstance(e, str)), default=0)].append(r)
    counts: dict[str, int] = {}
    steps = 0

    def place(k: int) -> bool:
        nonlocal steps
        if k == len(ids):
            return bool(sum(counts.values())) or task.allow_blank
        own = ids[k] == task.region and task.count is not None
        for n in range(low, high + 1) if own else range(need.get(ids[k], 0), 13):
            steps += 1
            if steps > 200_000:  # an impossible set of relations must not search for ever
                return False
            counts[ids[k]] = n
            if all(
                _compares(x, r.op, y) and (r.diff is None or abs(x - y) == r.diff)
                for r in due[k]
                for x, y in [tuple(e if isinstance(e, int) else counts[e] for e in (r.a, r.b))]
            ) and place(k + 1):
                return True
        counts.pop(ids[k], None)
        return False

    place(0)
    return counts


def _between(a: SceneObject, b: SceneObject) -> list[Point]:
    return [_centre(a.shape), _centre(b.shape)]


def _lines_for(task: JoinTask) -> list[tuple[str, str, str | None]]:
    """The lines that satisfy a join among cards."""
    if task.pairs is not None:
        return task.wanted()
    if task.groups is not None:
        return [(a, b, None) for g in task.groups for a, b in itertools.pairwise(g)]
    if task.open:
        first, second, *_ = task.sets or []
        return [(first[0], second[0], None)]
    if task.order is not None:
        rank = task.order.rank
        above = dict(itertools.pairwise(sorted(set(rank.values()))))
        return [
            (a, b, None)
            for a in rank
            for b in rank
            if (rank[a] < rank[b] if task.order.require == "all" else above.get(rank[a]) == rank[b])
            and (a, b) not in task.order.given
        ]
    relations = cast("JoinRelations", task.relations)
    out: list[tuple[str, str, str | None]] = []
    for a, b in itertools.permutations(relations.sizes, 2):
        ink = next(
            (i for i, op in relations.inks.items() if _compares(relations.sizes[a], op, relations.sizes[b])), None
        )
        if ink:
            out.append((a, b, ink))
    return out


def _numbering(task: LinesumTask) -> dict[str, int]:
    """Numbers for the empty nodes; nothing when a search this long finds none."""
    # Tagged, so that a symbol spelt like another node's id is not that node.
    keys = {n.id: (f"s:{n.symbol}" if n.symbol and task.same_symbol else f"n:{n.id}") for n in task.nodes}
    known = {keys[n.id]: n.given for n in task.nodes if n.given is not None}
    free = list(dict.fromkeys(k for k in keys.values() if k not in known))
    empty = [n.id for n in task.nodes if n.given is None]
    lines = [[keys[i] for i in line] for line in task.lines]
    choices = sorted(set(task.values)) if task.values is not None else range(task.min, task.total + 1)
    steps = 0
    size = {k: sum(keys[i] == k for i in empty) for k in free}  # how many empty nodes each key fills
    bank = None if task.values is None else Counter(task.values)
    if task.repeat is not None:
        choices = sorted(task.repeat)
        bank = Counter(task.repeat)
    if bank is not None:
        # An empty node whose symbol has a given number uses that number from the bank, so no free node may take it.
        fixed = Counter(known[keys[i]] for i in empty if keys[i] in known)
        if fixed - bank:
            return {}
        bank -= fixed

    def place(k: int) -> bool:
        nonlocal steps
        for line in lines:
            have = [known[key] for key in line if key in known]
            if sum(have) > task.total or (len(have) == len(line) and sum(have) != task.total):
                return False
        if k == len(free):
            if task.repeat is not None:
                return not Counter(known[keys[i]] for i in empty) - Counter(task.repeat)
            return task.values is None or sorted(known[keys[i]] for i in empty) == sorted(task.values)
        for value in choices:
            steps += 1
            if steps > 200_000:
                return False
            if bank is not None:
                if bank[value] < size[free[k]]:
                    continue
                bank[value] -= size[free[k]]
            known[free[k]] = value
            if place(k + 1):
                return True
            del known[free[k]]
            if bank is not None:
                bank[value] += size[free[k]]
        return False

    return {i: known[keys[i]] for i in empty} if place(0) else {}


def _grouping(params: CanvasParams, task: GroupTask, colours: Mapping[str, str]) -> list[list[str]]:
    """The loops still to be drawn in one right answer."""
    used = {i for loop in task.given for i in loop.ids}
    by_ink = task.mix is not None and set(task.mix) <= set(INKS)
    piles: dict[str, list[str]] = {}
    for ident in task.targets:
        key = colours.get(ident, "") if by_ink else _ink_of_kind(params, ident)
        if ident not in used:
            piles.setdefault(key if task.mix is not None or task.per_kind else "", []).append(ident)
    groups: list[list[str]] = []
    if task.mix is not None:
        while all(len(piles.get(k, [])) >= n for k, n in task.mix.items()):
            groups.append([piles[k].pop(0) for k, n in task.mix.items() for _ in range(n)])
        return groups
    size = cast("int", task.size)
    for pile in piles.values():
        groups.extend(pile[i : i + size] for i in range(0, len(pile) - size + 1, size))
    return groups


def _lasso(at: Sequence[Point]) -> list[Point]:
    """A closed line enclosing these points and no other: a tiny square round each, joined by a lane along the top
    that is gone along twice and so encloses nothing."""
    r = 2.37
    ordered = sorted(at)
    lane = min(y for _, y in ordered) - r - 1.13  # just above them, so the drawing stays short
    out: list[Point] = []
    for x, y in ordered:
        square = [(x + r, y - r), (x + r, y + r), (x - r, y + r), (x - r, y - r), (x + r, y - r)]
        out += [(x + r, lane), *square, (x + r, lane)]
    out += [(x + r, lane) for x, _ in reversed(ordered)]
    return out


def _solved_shape(shape: str, cx: float, cy: float, rx: float, ry: float) -> list[Point]:
    """A clean drawing of a shape, `rx` and `ry` half its width and height."""
    sides = {"circle": 36, "pentagon": 5, "hexagon": 6, "triangle": 3}.get(shape)
    if sides:
        turn = 2 * math.pi / sides
        ring = [(cx + rx * math.sin(k * turn), cy - ry * math.cos(k * turn)) for k in range(sides)]
    elif shape == "quadrilateral":
        ring = [(cx - rx, cy - ry), (cx + rx / 3, cy - ry), (cx + rx, cy + ry), (cx - rx, cy + ry / 2)]
    else:
        ring = [(cx - rx, cy - ry), (cx + rx, cy - ry), (cx + rx, cy + ry), (cx - rx, cy + ry)]
    return resample([*ring, ring[0]], 5)


def _sharing(task: ContainersTask) -> list[int]:
    """A number for each place that meets a containers rule, smallest first; all blank when a long search finds none."""
    k = len(task.regions)
    choices = sorted(set(task.allowed)) if task.allowed is not None else range(0, 13)
    if task.parity:
        choices = [n for n in choices if (n % 2 == 0) == (task.parity == "even")]
    found: list[int] = []
    steps = 0

    def place(so_far: list[int]) -> bool:
        nonlocal steps
        steps += 1
        if steps > 100_000:
            return False
        if len(so_far) == k:
            if task.filled is not None and sum(map(bool, so_far)) != task.filled:
                return False
            if (task.sum is not None and sum(so_far) != task.sum) or not any(so_far):
                return False
            found.extend(so_far)
            return True
        return any(
            place([*so_far, n])
            for n in choices
            if not (task.different and n in so_far) and (task.sum is None or sum(so_far) + n <= task.sum)
        )

    place([])
    return found or [0] * k


def _two_sided(task: JoinTask) -> list[tuple[str, str]]:
    """Lines that satisfy a two-sided join with required pairs, numbers per card or a sum."""
    if task.required is not None:
        return list(task.required)
    values = task.values or {}
    good = [
        (a, b)
        for a in task.left
        for b in task.right
        if (task.total is None or values[a] + values[b] == task.total)
        and (task.pairs is None or (a, b, None) in task.wanted())
    ]
    if task.per_target == "equal":
        totals = {b: task.printed.get(b, 0) for b in task.right}
        shared: list[tuple[str, str]] = []
        for a in task.left:
            b = min((b for x, b in good if x == a), key=totals.__getitem__, default=task.right[0])
            totals[b] += 1
            shared.append((a, b))
        return shared
    need = (
        {i: n - task.printed.get(i, 0) for i, n in task.per_target.items()} if isinstance(task.per_target, dict) else {}
    )
    out: list[tuple[str, str]] = []
    have: Counter[str] = Counter()
    for a, b in good:
        if need:
            if have[a] < need.get(a, len(good)) and have[b] < need.get(b, len(good)):
                out.append((a, b))
                have.update((a, b))
        elif (not have[a] or (task.cover == "both" and not have[b])) and not (task.one_to_one and (have[a] or have[b])):
            out.append((a, b))
            have.update((a, b))
    return out


def solve(params: CanvasParams) -> dict[str, Any]:
    """A response that passes every task, for checking generated rounds and for tests."""
    events: list[dict[str, Any]] = []

    def add(event: str, **data: Any) -> None:
        events.append({"seq": len(events) + 1, "t": len(events) * 3000, "type": event, **data})

    def line(points: Sequence[Point], ink: str) -> None:
        add(
            "stroke",
            pointer="pen",
            ink=ink,
            points=[[round(x, 1), round(y, 1), i * 10, 0.5] for i, (x, y) in enumerate(points)],
        )

    objects = {o.id: o for o in params.scene.objects}
    pen = params.inks[0]
    # Groups last: a mix of inks is grouped by what the colouring tasks have coloured.
    for task in sorted(params.tasks, key=lambda t: isinstance(t, GroupTask)):
        if isinstance(task, ColourTask):
            if not task.rules():
                add("fill", object=task.targets[0], ink=pen)
                continue
            wanted: dict[str, str] = {}
            for rule in task.rules():
                wanted |= _colouring(params, rule, [i for i in task.targets if i not in task.optional])
            for ident, ink in wanted.items():
                add("fill", object=ident, ink=ink)
        elif isinstance(task, PlaceTask):
            placed = _placing(task)
            if task.count == 0:
                add("none", task=task.id)
            if task.sign:
                x, y = task.sign.total, task.sign.weight * placed.get(task.region, 0)
                add("sign", task=task.id, value="<" if x < y else ">" if x > y else "=")
            for ident, n in placed.items():
                region = next(r for r in params.scene.regions if r.id == ident).polygon
                x0, y0, x1, y1 = _box(region)
                at_inks = task.ink_at.get(ident)
                for i in range(n):
                    at = (x0 + (x1 - x0) * (i % 6 + 1) / 7, y0 + (y1 - y0) * (i // 6 + 1) / 7)
                    ink = at_inks.inks[i % len(at_inks.inks)] if at_inks else task.ink or pen
                    end = (at[0], at[1] + 20) if task.axis == "upright" else (at[0] + 20, at[1])
                    if params.stamp:
                        xy = [round(at[0], 1), round(at[1], 1)]
                        add("stamp", id=f"s{len(events)}", kind=params.stamp.kind, at=xy, ink=ink)
                    else:
                        line([at, end], ink)
        elif isinstance(task, SelectTask) and task.marks is not None:
            for ident, shape in task.marks.items():
                x, y = _centre(objects[ident].shape)
                ink = task.inks.get(ident, pen)
                if shape == "tick":
                    line(resample([(x - 14, y - 4), (x - 4, y + 10), (x + 18, y - 18)], 3), ink)
                else:
                    line([(x - 12, y - 12), (x + 12, y + 12)], ink)
                    line([(x + 12, y - 12), (x - 12, y + 12)], ink)
        elif isinstance(task, SelectTask):
            if task.any_of is not None:
                chosen = task.any_of[0]
            elif task.subset_of is not None:
                chosen = task.subset_of[: task.min]
            else:
                chosen = task.correct or task.targets[:1]
                if task.count is not None:
                    chosen = task.targets[: task.count if isinstance(task.count, int) else task.count.min]
            for ident in chosen:
                line(mark_path(objects[ident].shape, task.mark), task.inks.get(ident, pen))
        elif isinstance(task, JoinTask) and task.combos:
            for chosen in itertools.islice(itertools.product(*task.combos.slots), task.combos.distinct):
                add("combo", ids=list(chosen))
        elif isinstance(task, JoinTask) and not task.plain:
            for a, b, ink in _lines_for(task):
                line(_between(objects[a], objects[b]), ink or pen)
        elif isinstance(task, LinesumTask):
            for node, value in _numbering(task).items():
                add("value", node=node, value=value)
        elif isinstance(task, JoinTask) and (
            task.required or task.total is not None or task.per_target or task.cover == "both"
        ):
            for a, b in _two_sided(task):
                line([_centre(objects[a].shape), _centre(objects[b].shape)], pen)
        elif isinstance(task, JoinTask):
            used: set[str] = set()
            for a in task.left:
                for b in task.right:
                    by = task.by
                    fits = (
                        (a, b, None) in task.wanted()
                        if task.pairs is not None
                        else (by is not None and getattr(objects[a], by) == getattr(objects[b], by))
                    )
                    if fits and not (task.one_to_one and (a in used or b in used)):
                        line([_centre(objects[a].shape), _centre(objects[b].shape)], pen)
                        used |= {a, b}
                        break
        elif isinstance(task, TraceTask):
            paths = task.any_of[0] if task.any_of else task.paths
            inks = task.path_inks or [task.ink] * len(paths)
            for path, ink in zip(paths or [[(100.0, 100.0), (200.0, 200.0)]], inks or [None], strict=True):
                line(resample(path, 20), ink or pen)
            regions = {r.id: r.polygon for r in params.scene.regions}
            for k in range(1, task.copies + 1):
                x0, y0, x1, y1 = _box(regions[f"{task.id}-copy{k}"])
                every = [p for path in task.paths for p in path] or [(0.0, 0.0), (1.0, 1.0)]
                bx0, by0, bx1, by1 = _box(every)
                scale = 0.8 * min((x1 - x0) / ((bx1 - bx0) or 1), (y1 - y0) / ((by1 - by0) or 1))
                for path in task.paths or [every]:
                    line(
                        [
                            (
                                (x0 + x1) / 2 + (x - (bx0 + bx1) / 2) * scale,
                                (y0 + y1) / 2 + (y - (by0 + by1) / 2) * scale,
                            )
                            for x, y in path
                        ],
                        pen,
                    )
        elif isinstance(task, CopyrowTask):
            regions = {r.id: r.polygon for r in params.scene.regions}
            for cell in task.cells:
                for path in _in_cell(cell.token, regions[cell.region]):
                    line(resample(path, 8), pen)
        elif isinstance(task, WriteTask):
            x0, y0, x1, y1 = _box(next(r.polygon for r in params.scene.regions if r.id == task.region))
            line([((x0 + x1) / 2, (y0 + y1) / 2), ((x0 + x1) / 2 + 20, (y0 + y1) / 2)], pen)
            text = " ".join(task.accept[:1] * task.repeat_min)
            add("read", task=task.id, text=text, strokes=[events[-1]["seq"]])
        elif isinstance(task, GroupTask):
            colours = {o.id: o.fill for o in params.scene.objects if o.fill}
            for event in events:
                if event["type"] == "fill":
                    colours[event["object"]] = event["ink"]
            free = not any(isinstance(t, ColourTask) and t.rules() for t in params.tasks)
            if task.mix is not None and set(task.mix) <= set(INKS) and free:
                # The colours are the pupil's to choose: give each group to be the mix, printed loops first.
                pattern = [ink for ink, n in task.mix.items() for _ in range(n)]
                queue = [i for loop in task.given for i in loop.ids]
                queue += [i for i in task.targets if i not in queue]
                for n, ident in enumerate(queue[: len(queue) // len(pattern) * len(pattern)]):
                    ink = pattern[n % len(pattern)]
                    if colours.get(ident) != ink and (ident in colours or not objects[ident].fill):
                        add("fill", object=ident, ink=ink)
                        colours[ident] = ink
            for i, group in enumerate(_grouping(params, task, colours)):
                at = [_centre(objects[n].shape) for n in group]
                line(_lasso(at), pen)
                if task.exchange and params.stamp:
                    xy = [round(at[0][0], 1), round(at[0][1], 1)]
                    add("stamp", id=f"c{i}-{len(events)}", kind=params.stamp.kind, at=xy, ink=pen)
            if task.exchange and params.stamp:
                for k, loop in enumerate(task.given):
                    if not loop.coin:
                        x, y = _centre(objects[loop.ids[0]].shape)
                        add(
                            "stamp",
                            id=f"g{k}-{len(events)}",
                            kind=params.stamp.kind,
                            at=[round(x, 1), round(y, 1)],
                            ink=pen,
                        )
        elif isinstance(task, PointsTask):
            for k, (x, y) in enumerate(task.points):
                if task.cards:
                    line(resample([_centre(objects[task.cards[k]].shape), (x, y)], 10), pen)
                else:
                    line([(x - 2, y), (x + 2, y)], pen)
        elif isinstance(task, ContainersTask):
            for ident, n in zip(task.regions, _sharing(task), strict=True):
                x0, y0, x1, y1 = _box(next(r.polygon for r in params.scene.regions if r.id == ident))
                for i in range(n):
                    at = (x0 + (x1 - x0) * (i % 6 + 1) / 7, y0 + (y1 - y0) * (i // 6 + 1) / 7)
                    if params.stamp:
                        xy = [round(at[0], 1), round(at[1], 1)]
                        add("stamp", id=f"s{len(events)}", kind=params.stamp.kind, at=xy, ink=pen)
                    else:
                        line([at, (at[0], at[1] + 12)], pen)
        elif isinstance(task, ClustersTask):
            x0, y0, x1, y1 = _box(next(r.polygon for r in params.scene.regions if r.id == task.region))
            x = x0 + 15
            for size in task.sizes:
                for _ in range(size):
                    line([(x, (y0 + y1) / 2), (x, (y0 + y1) / 2 + 20)], pen)
                    x += 22
                x += 70
        elif isinstance(task, CopyTask):
            x0, y0, x1, y1 = _box(next(r.polygon for r in params.scene.regions if r.id == task.area))
            model = [objects[i] for i in task.model]
            paths = [list(o.shape) if o.line or task.dots else [*o.shape, o.shape[0]] for o in model]
            mx0, my0, mx1, my1 = _box([p for path in paths for p in path])
            factor = task.scale or min(1.0, 0.8 * (x1 - x0) / ((mx1 - mx0) or 1), 0.8 * (y1 - y0) / ((my1 - my0) or 1))
            sx, sy = (x0 + x1) / 2 - (mx0 + mx1) / 2 * factor, (y0 + y1) / 2 - (my0 + my1) / 2 * factor
            for obj, path in zip(model, paths, strict=True):
                ink = cast("str", obj.fill) if task.ink == "match" and obj.fill in INKS else pen
                if task.dots:
                    cx, cy = _centre(obj.shape)
                    path = [(cx - 2 / factor, cy), (cx + 2 / factor, cy)]
                line(resample([(x * factor + sx, y * factor + sy) for x, y in path], 8), ink)
        elif isinstance(task, PortionTask):
            x0, y0, x1, y1 = _box(objects[task.target].shape)
            across = x1 - x0 >= y1 - y0
            long = (x1 - x0) if across else (y1 - y0)
            want = task.length if task.length is not None else cast("float", task.fraction) * long
            ends = [(x0, (y0 + y1) / 2), (x0 + want, (y0 + y1) / 2)]
            if not across:
                ends = [((x0 + x1) / 2, y0), ((x0 + x1) / 2, y0 + want)]
            line(resample(ends, 5), task.ink or pen)
        elif isinstance(task, BridgeTask):
            (a, b), other = objects[task.lines[0]].shape[:2], objects[task.lines[1]]
            mid = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
            run = math.dist(a, b) or 1.0
            normal = (-(b[1] - a[1]) / run, (b[0] - a[0]) / run)
            c = other.shape[0]
            reach = (c[0] - mid[0]) * normal[0] + (c[1] - mid[1]) * normal[1]
            line(resample([mid, (mid[0] + normal[0] * reach, mid[1] + normal[1] * reach)], 10), pen)
        elif isinstance(task, ShapesTask) and task.net:
            x0, y0, x1, y1 = _box(next(r.polygon for r in params.scene.regions if r.id == task.region))
            kind = task.net.plus if task.net.value >= 0 else task.net.minus
            count = abs(task.net.value) or 0
            drawn = [kind] * count or [task.net.plus, task.net.minus]
            for i, shape in enumerate(drawn):
                r = min((x1 - x0) / len(drawn), y1 - y0) * 0.35
                line(_solved_shape(shape, x0 + (x1 - x0) * (i + 0.5) / len(drawn), (y0 + y1) / 2, r, r), pen)
        elif isinstance(task, ShapesTask):
            x0, y0, x1, y1 = _box(next(r.polygon for r in params.scene.regions if r.id == task.region))
            wanted_shapes: list[ShapeNeed] = [n for n in task.need for _ in range(n.count.min)]
            if task.order:
                pool = list(wanted_shapes)
                wanted_shapes = list[ShapeNeed]()
                for k in itertools.count():
                    key = task.order[k % len(task.order)]
                    found = next((n for n in pool if (n.ink if key in INKS else n.shape) == key), None)
                    if found is None:
                        break
                    wanted_shapes.append(found)
                    pool.remove(found)
                wanted_shapes += pool
            wide = (x1 - x0) / (len(wanted_shapes) or 1)
            places: dict[int, tuple[float, float, float]] = {}
            for i, need in enumerate(wanted_shapes):
                half = 0.35 * min(wide, y1 - y0)
                rx = sum(need.width) / 4 if need.width else half
                ry = sum(need.height) / 4 if need.height else (rx / 2 if need.shape == "rectangle" else rx)
                cx, cy = x0 + wide * (i + 0.5), (y0 + y1) / 2
                index = next(k for k, n in enumerate(task.need) if n is need)
                for relation in task.relations:
                    if relation.a == index and relation.b in places:
                        bx, by, br = places[relation.b]
                        rx = sum(need.width) / 4 if need.width else br / 3
                        ry = sum(need.height) / 4 if need.height else rx
                        cx, cy = (bx, by) if relation.is_ == "inside" else (bx, by - br - ry - 5)
                places[index] = (cx, cy, min(rx, ry))
                line(_solved_shape(need.shape, cx, cy, rx, ry), need.ink or pen)
                if need.fill == "filled" or (need.fill_ink and need.fill != "outline"):
                    for row in range(int(ry // 6) * 2 + 1):
                        y = cy - ry * 0.85 + row * ry * 1.7 / max(int(ry // 6) * 2, 1)
                        line([(cx - rx * 0.85, y), (cx + rx * 0.85, y)], need.fill_ink or pen)
        elif isinstance(task, ShadeTask):
            radius = _brushed(params, task).brush_radius
            for ident in task.targets:
                # Rows a brush apart, each pulled in from the outline so the brush's edge stays on the shape.
                x0, y0, x1, y1 = _box(objects[ident].shape)
                step = max(radius, 5.0)
                for row in range(int((y1 - y0 - radius) / step) + 1):
                    y = y0 + radius / 2 + row * step
                    xs = [x0 + radius / 2 + k * 5 for k in range(int((x1 - x0 - radius) / 5) + 1)]
                    # A stroke for each run inside, so a concave shape's gap is not coloured across.
                    for inside, run in itertools.groupby(
                        xs, lambda x, y=y, shape=objects[ident].shape: _inside((x, y), shape)
                    ):
                        if inside:
                            across = list(run)
                            line([(across[0], y), (across[-1], y)], task.ink or pen)
        else:
            pad = _limits(params.tolerances, task.tolerances).join_pad
            line(_route_path(task, objects[task.start], objects[task.end], pad), task.ink or pen)
    return {"kind": "canvas", "version": 1, "events": events, "submittedAt": len(events) * 3000 + 1000}
