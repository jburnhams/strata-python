"""`strata.maths.comparison_count@1`: how many, how many more, most, same as, signs, make and match, from stated
counts and lengths (MEP comparison-count spec).

Every answer is derived from the items in the question; nothing is read off a printed key. Ids are compared as sets and
numbers as exact integers (no bools, floats or words)."""

from __future__ import annotations

import itertools
import random
from collections.abc import Mapping, Sequence
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, model_validator

from strata_python.exercises import Verdict
from strata_python.maths._mixed_scene import SceneObjectSpec, group_items, mixed_picture
from strata_python.maths._picture_family import (
    BAD,
    PictureFamily,
    as_int,
    as_list,
    as_map,
    distinct_strings,
    string_pairs,
)
from strata_python.templates.pool import PooledParams

__all__ = [
    "SIGNS",
    "ComparisonAsk",
    "ComparisonCountGenerator",
    "ComparisonCountGeneratorParams",
    "ComparisonCountParams",
    "ComparisonItem",
    "check_comparison_count",
    "example_comparison_count",
    "generate_comparison_count",
]

Op = Literal["count", "total", "compare", "extreme", "relative", "possible", "signs", "make", "match"]
Sign = Literal["<", ">", "=", "≤", "≥", "≠"]
SIGNS: tuple[Sign, ...] = ("<", ">", "=", "≤", "≥", "≠")
Dimension = Literal["count", "length", "width", "height"]
Direction = Literal["more", "fewer", "most", "least", "same"]
KINDS = ("boat", "car", "bucket", "ball", "castle", "flower", "toadstool", "ladybird")
# Adjacent sizes differ by at least a fifth, so no comparison of lengths is a near miss by eye.
_LADDER = (20, 25, 32, 40, 50, 63, 80, 100)


class Magnitude(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    length: int | None = Field(default=None, ge=1, le=100)
    width: int | None = Field(default=None, ge=1, le=100)
    height: int | None = Field(default=None, ge=1, le=100)


class ComparisonItem(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(pattern=r"^[a-z0-9-]+$", max_length=40)
    label: str = Field(min_length=1, max_length=40)
    count: int | None = Field(default=None, ge=0, le=60)
    magnitude: Magnitude | None = None
    attributes: dict[str, str] = Field(default_factory=dict, max_length=10)


class ComparisonAsk(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    op: Op
    ids: tuple[str, ...] | tuple[tuple[str, ...], tuple[str, ...]] = ()
    where: dict[str, str] | None = None
    dimension: Dimension = "count"
    direction: Direction | None = None
    ref: str | None = None
    target: int | None = Field(default=None, ge=0, le=20)
    signs: tuple[Sign, ...] = ("<", ">", "=")
    # Whether `compare` also asks by how many.
    difference: bool = True


class ComparisonCountParams(BaseModel):
    """One stated question."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    items: tuple[ComparisonItem, ...] = Field(min_length=1, max_length=12)
    ask: ComparisonAsk
    require_all: bool = False
    # A mixed scene (MEP mixed-scene): each thing is drawn once and `items` are the groups counted from them.
    objects: tuple[SceneObjectSpec, ...] = Field(default=(), max_length=60)
    layout: Literal["free", "scatter", "row"] = "scatter"
    by: str = "kind"  # what the groups of `compare` and `extreme` are told apart by
    mark: bool = False  # the pupil may tap each thing counted; never judged
    prompt: str | None = Field(default=None, max_length=200)

    @model_validator(mode="before")
    @classmethod
    def _from_objects(cls, data: object) -> object:
        """In a mixed scene the groups and their counts come from the objects, never from the params."""
        if not isinstance(data, Mapping):
            return data
        given = dict(cast("Mapping[str, Any]", data))
        if not given.get("objects"):
            return given
        objects = [SceneObjectSpec.model_validate(o) for o in cast("Sequence[object]", given["objects"])]
        ask = ComparisonAsk.model_validate(given.get("ask"))
        given["items"] = group_items(objects, cast("str", given.get("by", "kind")), ask.where or {})
        return given

    def item(self, item_id: str) -> ComparisonItem:
        return next(i for i in self.items if i.id == item_id)

    def flat_ids(self) -> tuple[str, ...]:
        """The ids of a flat `ask.ids`, or every item."""
        ids = cast("tuple[str, ...]", self.ask.ids)
        return ids or tuple(i.id for i in self.items)

    def sides(self) -> tuple[tuple[str, ...], tuple[str, ...]]:
        return cast("tuple[tuple[str, ...], tuple[str, ...]]", self.ask.ids)

    def value(self, item_id: str) -> int:
        item = self.item(item_id)
        if self.ask.dimension == "count":
            return cast("int", item.count)
        return cast("int", getattr(item.magnitude, self.ask.dimension))

    def matching(self) -> list[str]:
        # The groups of a mixed scene are already counted by `where`.
        where = {} if self.objects else self.ask.where or {}
        return [i for i in self.flat_ids() if all(self.item(i).attributes.get(k) == v for k, v in where.items())]

    @model_validator(mode="after")
    def _check(self) -> ComparisonCountParams:
        ask = self.ask
        if self.objects:
            if ask.op not in ("count", "total", "compare", "extreme") or ask.dimension != "count":
                raise ValueError("a mixed scene asks to count, total, compare or find the most or fewest")
            if not self.prompt:
                raise ValueError("a mixed scene needs the question in words")
            if len({o.id for o in self.objects}) != len(self.objects) or len(self.objects) < 2:
                raise ValueError("a mixed scene has 2 or more objects with unique ids")
        elif any((i.count or 0) > 20 for i in self.items):
            raise ValueError("a group has at most 20 things")
        known = {i.id for i in self.items}
        if len(known) != len(self.items):
            raise ValueError("item ids must be unique")
        if ask.op == "compare":
            if len(ask.ids) != 2 or not all(isinstance(s, tuple) and s for s in ask.ids):
                raise ValueError("compare takes two non-empty lists of ids")
            named = [i for side in self.sides() for i in side]
            if ask.direction not in (None, "more", "fewer"):
                raise ValueError("compare asks more or fewer")
        else:
            if any(not isinstance(i, str) for i in ask.ids):
                raise ValueError(f"{ask.op} takes a flat list of ids")
            named = list(cast("tuple[str, ...]", ask.ids))
        if len(set(named)) != len(named) or not set(named) <= known:
            raise ValueError("ids must be distinct known items")
        if ask.ref is not None and ask.ref not in known:
            raise ValueError("unknown ref")
        used = set(named) if named else known
        if ask.ref:
            used.add(ask.ref)
        for i in used:
            item = self.item(i)
            if ask.dimension == "count":
                if item.count is None:
                    raise ValueError(f"{i} needs a count")
            elif item.magnitude is None or getattr(item.magnitude, ask.dimension) is None:
                raise ValueError(f"{i} needs a {ask.dimension}")
        if ask.op in ("count", "total", "possible") and ask.dimension != "count":
            raise ValueError(f"{ask.op} counts things")
        if ask.op == "total" and ask.target is not None and ask.target < sum(self.value(i) for i in self.matching()):
            raise ValueError("target is already passed")
        if ask.dimension != "count":
            # Drawn to scale: a smaller difference cannot be seen.
            sizes = sorted({self.value(i) for i in used})
            if any(b * 5 < a * 6 for a, b in itertools.pairwise(sizes)):
                raise ValueError("different sizes must differ by at least 20%")
        if ask.op == "extreme" and ask.direction not in ("most", "least"):
            raise ValueError("extreme asks most or least")
        if ask.op == "relative" and (ask.ref is None or ask.direction not in ("more", "fewer", "same")):
            raise ValueError("relative needs a ref and more, fewer or same")
        if ask.op == "possible" and ask.target is None:
            raise ValueError("possible needs a target")
        if ask.op == "make":
            if ask.target is None or ask.direction not in ("more", "fewer", "same"):
                raise ValueError("make needs a target and a direction")
            if not _makeable(ask.direction, ask.target):
                raise ValueError("no number of things answers this")
        if ask.op == "signs":
            ids = self.flat_ids()
            if not 2 <= len(ids) <= 5:
                raise ValueError("signs compares 2 to 5 items")
            if len(set(ask.signs)) != len(ask.signs) or not ask.signs:
                raise ValueError("signs must be a non-empty set")
            if not all(self.true_signs(g) for g in range(len(ids) - 1)):
                raise ValueError("every gap needs a true sign on offer")
        if ask.op == "match" and not any(len(c) > 1 for c in self.classes()):
            raise ValueError("match needs two equal groups")
        return self

    def true_signs(self, gap: int) -> list[Sign]:
        ids = self.flat_ids()
        a, b = self.value(ids[gap]), self.value(ids[gap + 1])
        truth = {"<": a < b, ">": a > b, "=": a == b, "≤": a <= b, "≥": a >= b, "≠": a != b}
        return [s for s in self.ask.signs if truth[s]]

    def classes(self) -> list[list[str]]:
        found: dict[int, list[str]] = {}
        for i in self.flat_ids():
            found.setdefault(self.value(i), []).append(i)
        return list(found.values())


def _makeable(direction: str, target: int) -> range:
    if direction == "fewer":
        return range(0, target)
    return range(target + 1, 21) if direction == "more" else range(target, target + 1)


def _side_totals(q: ComparisonCountParams) -> tuple[int, int]:
    a, b = q.sides()
    return sum(q.value(i) for i in a), sum(q.value(i) for i in b)


def _choices(q: ComparisonCountParams) -> list[int]:
    """The sizes of the pictured groups that answer a "choose a set" question; empty when the learner builds one."""
    ask = q.ask
    if ask.op != "make" or len(ask.ids) < 2:
        return []
    right = _makeable(cast("str", ask.direction), cast("int", ask.target))
    return [v for i in ask.ids if (v := q.value(cast("str", i))) in right]


def example_comparison_count(q: ComparisonCountParams) -> dict[str, Any]:
    """The canonical correct response."""
    ask = q.ask
    match ask.op:
        case "count":
            return {"n": sum(q.value(i) for i in q.matching())}
        case "total":
            total = sum(q.value(i) for i in q.matching())
            return {"n": total if ask.target is None else ask.target - total}
        case "compare":
            a, b = _side_totals(q)
            side = "same" if a == b else "a" if (a > b) != (ask.direction == "fewer") else "b"
            return {"side": side, "difference": abs(a - b)} if ask.difference else {"side": side}
        case "extreme":
            values = [q.value(i) for i in q.flat_ids()]
            best = max(values) if ask.direction == "most" else min(values)
            return {"ids": [i for i in q.flat_ids() if q.value(i) == best]}
        case "relative":
            ref = q.value(cast("str", ask.ref))

            def keep(v: int) -> bool:
                return v > ref if ask.direction == "more" else v < ref if ask.direction == "fewer" else v == ref

            return {"ids": [i for i in q.flat_ids() if i != ask.ref and keep(q.value(i))]}
        case "possible":
            return {"possible": cast("int", ask.target) <= sum(q.value(i) for i in q.matching())}
        case "signs":
            return {"signs": [list(q.true_signs(g)[:1] if not q.require_all else q.true_signs(g))
                              for g in range(len(q.flat_ids()) - 1)]}  # fmt: skip
        case "make":
            values = _makeable(cast("str", ask.direction), cast("int", ask.target))
            if pictured := _choices(q):
                return {"n": pictured[0]}
            return {"n": values[-1] if ask.direction == "fewer" else values[0]}
        case "match":
            return {"pairs": [[c[i], c[i + 1]] for c in q.classes() for i in range(len(c) - 1)]}


def check_comparison_count(q: ComparisonCountParams, response: Mapping[str, object]) -> Verdict:
    """Judge an untrusted response."""
    ask = q.ask
    want = example_comparison_count(q)
    ok = Verdict(True, 1.0)
    match ask.op:
        case "count" | "total":
            n = as_int(response.get("n"))
            if n is None:
                return BAD
            if n == want["n"]:
                return ok
            total = sum(q.value(i) for i in q.matching())
            if ask.op == "total" and ask.target is not None and n == total:
                return Verdict(False, 0.0, "gave_the_part")
            return Verdict(False, 0.0, "off_by_one" if abs(n - want["n"]) == 1 else "wrong_value")
        case "compare":
            side = response.get("side")
            if side not in ("a", "b", "same"):
                return BAD
            if not ask.difference:
                return ok if side == want["side"] else Verdict(False, 0.0, "wrong_side")
            gap = response.get("difference", 0 if side == "same" else None)
            d = as_int(gap)
            if d is None:
                return BAD
            side_ok, gap_ok = side == want["side"], d == want["difference"]
            if side_ok and gap_ok:
                return ok
            score = (side_ok + gap_ok) / 2
            if not gap_ok and d == max(_side_totals(q)):
                return Verdict(False, score, "gave_larger_count")
            return Verdict(False, score, "wrong_difference" if side_ok else "wrong_side" if gap_ok else "wrong_value")
        case "extreme" | "relative":
            ids = distinct_strings(response.get("ids"), [i.id for i in q.items])
            if ids is None:
                return BAD
            got, right = set(ids), set(cast("list[str]", want["ids"]))
            if got == right:
                return ok
            score = len(got & right) / len(got | right)
            return Verdict(False, score, "missing" if got < right else "extra" if got > right else "wrong_value")
        case "possible":
            value = response.get("possible")
            if not isinstance(value, bool):
                return BAD
            return ok if value == want["possible"] else Verdict(False, 0.0, "wrong_value")
        case "signs":
            boxes = as_list(response.get("signs"), 8)
            gaps = len(q.flat_ids()) - 1
            if boxes is None or len(boxes) != gaps:
                return BAD
            good = 0
            reason: str | None = None
            for gap, box in enumerate(boxes):
                items = as_list(box, 6)
                if items is None or not all(s in SIGNS for s in items) or len(set(map(str, items))) != len(items):
                    return BAD
                chosen, true = set(cast("list[str]", items)), set[str](q.true_signs(gap))
                if not chosen:
                    reason = reason or "empty_box"
                elif not chosen <= true:
                    reason = reason or "false_sign"
                elif q.require_all and chosen != true:
                    reason = reason or "missing_sign"
                else:
                    good += 1
            return ok if good == gaps else Verdict(False, good / gaps, reason)
        case "make":
            n = as_int(response.get("n"), 0, 20)
            if n is None:
                return BAD
            pictured = _choices(q)
            if n in _makeable(cast("str", ask.direction), cast("int", ask.target)) and (not pictured or n in pictured):
                return ok
            return Verdict(False, 0.0, "not_strict" if n == ask.target else "wrong_direction")
        case "match":
            names = list(q.flat_ids())
            pairs = string_pairs(response.get("pairs"), names, names)
            if pairs is None or any(a == b for a, b in pairs):
                return BAD
            if any(q.value(a) != q.value(b) for a, b in pairs):
                return Verdict(False, 0.0, "unequal_pair")
            root = {i: i for i in names}

            def find(i: str) -> str:
                while root[i] != i:
                    i = root[i]
                return i

            for a, b in pairs:
                root[find(a)] = find(b)
            classes = [c for c in q.classes() if len(c) > 1]
            joined = sum(len({find(i) for i in c}) == 1 for c in classes)
            return ok if joined == len(classes) else Verdict(False, joined / len(classes), "unconnected")


def generate_comparison_count(
    rng: random.Random,
    op: Op | None = None,
    tie_probability: float = 0.15,
    *,
    groups: int | None = None,
    max_count: int = 10,
    ask_one: bool = False,
    difference: bool = True,
    dimension: Dimension | None = None,
) -> ComparisonCountParams:
    """Make up a question with a defined answer.

    The keyword options make easier questions: `groups` kinds in the picture, at most `max_count` of each, a "count"
    about one kind only (`ask_one`), a "compare" that does not ask by how many (`difference`) and a fixed `dimension`
    for "extreme" and "relative" (the other ops ignore it). Left alone they draw from `rng` as before, so seeded rounds do not change."""
    op = op or rng.choice(("count", "total", "compare", "extreme", "relative", "possible", "signs", "make", "match"))
    number = rng.randint(2, 4) if groups is None else groups
    kinds = rng.sample(KINDS, number)
    counts = [rng.randint(1, max_count) for _ in kinds]
    sizes = rng.sample(_LADDER, number)
    ask: dict[str, Any] = {"op": op}
    dimension_wanted, dimension = dimension, "count"
    if op in ("extreme", "relative"):
        dimension = dimension_wanted or rng.choice(("count", "length", "height", "width"))
    ask["dimension"] = dimension
    if op == "compare":
        counts = counts[:2]
        kinds = kinds[:2]
        if rng.random() < tie_probability:
            counts[1] = counts[0]
        elif counts[1] == counts[0]:
            counts[1] = counts[0] % max_count + 1
        ask |= {"ids": [[kinds[0]], [kinds[1]]], "direction": rng.choice(("more", "fewer"))}
        if not difference:
            ask["difference"] = False
    elif op == "count" and ask_one:
        ask["ids"] = [rng.choice(kinds)]
    elif op == "extreme":
        ask["direction"] = rng.choice(("most", "least"))
    elif op == "relative":
        ask |= {"ref": rng.choice(kinds), "direction": rng.choice(("more", "fewer", "same"))}
    elif op == "total" and rng.random() < 0.5:
        ask["target"] = rng.randint(min(sum(counts), 20), 20) if sum(counts) <= 20 else None
    elif op == "possible":
        ask |= {"ids": [kinds[0]], "target": rng.randint(1, 10)}
    elif op == "make":
        direction = rng.choice(("more", "fewer"))
        ask |= {"direction": direction, "target": rng.randint(1, 10), "ids": [kinds[0]]}
    elif op == "signs":
        ask["signs"] = list(SIGNS) if rng.random() < 0.3 else ["<", ">", "="]
    elif op == "match":
        counts[1] = counts[0]
    if op == "relative" and ask["direction"] == "same" and rng.random() < 0.8:
        # Without a twin "the same length as" would always be nobody.
        i = kinds.index(ask["ref"])
        j = (i + 1) % number
        counts[j], sizes[j] = counts[i], sizes[i]
    items = [
        {
            "id": kind,
            "label": kind,
            "count": count,
            **({"magnitude": {dimension: size}} if dimension != "count" else {}),
        }
        for kind, count, size in zip(kinds, counts, sizes, strict=False)
    ]
    return ComparisonCountParams.model_validate({"items": items, "ask": ask})


_SIZE_WORDS = {"length": ("longest", "shortest", "longer", "shorter", "long"),
               "height": ("tallest", "shortest", "taller", "shorter", "tall"),
               "width": ("widest", "narrowest", "wider", "narrower", "wide")}  # fmt: skip


def _words(q: ComparisonCountParams) -> str:
    ask = q.ask
    labels = {i.id: i.label for i in q.items}
    named = " and ".join(labels[i] for i in q.flat_ids()) if ask.op != "compare" else ""
    if ask.where:
        named += " that are " + " and ".join(ask.where.values())
    match ask.op:
        case "count":
            one = q.flat_ids()
            if len(one) == 1 < len(q.items) and not ask.where and labels[one[0]] in KINDS:
                return f"How many {labels[one[0]]}s are there?"
            return f"How many of these are there: {named}?"
        case "total":
            return (
                f"How many altogether: {named}?" if ask.target is None else f"How many more make {ask.target}: {named}?"
            )
        case "compare":
            a, b = (" and ".join(labels[i] for i in side) for side in q.sides())
            more = "fewer" if ask.direction == "fewer" else "more"
            how = " How many " + more + "?" if ask.difference else ""
            return f"Which has {more}, {a} or {b}, or are they the same?{how}"
        case "extreme":
            if ask.dimension == "count":
                return f"Which has the {'most' if ask.direction == 'most' else 'fewest'}?"
            words = _SIZE_WORDS[ask.dimension]
            return f"Which is the {words[0] if ask.direction == 'most' else words[1]}?"
        case "relative":
            ref = labels[cast("str", ask.ref)]
            if ask.dimension == "count":
                what = {"more": "more than", "fewer": "fewer than", "same": "the same number as"}
                return f"Which have {what[cast('str', ask.direction)]} the {ref}?"
            words = _SIZE_WORDS[ask.dimension]
            what = {"more": f"{words[2]} than", "fewer": f"{words[3]} than", "same": f"as {words[4]} as"}
            return f"Which are {what[cast('str', ask.direction)]} the {ref}?"
        case "possible":
            return f"Can {ask.target} of these be coloured: {named}?"
        case "signs":
            return f"Put {'every' if q.require_all else 'a'} true sign in each box."
        case "make":
            than = {"more": "more than", "fewer": "fewer than", "same": "the same number as"}
            return f"Make a set with {than[cast('str', ask.direction)]} {ask.target}."
        case "match":
            return "Join the groups that have the same number."


class ComparisonCountGeneratorParams(PooledParams):
    model_config = ConfigDict(extra="forbid", frozen=True)

    op: Op | None = None
    spec: ComparisonCountParams | None = None
    tie_probability: float = Field(default=0.15, ge=0, le=1)
    groups: int | None = Field(default=None, ge=2, le=4)
    max_count: int = Field(default=10, ge=2, le=10)
    ask_one: bool = False
    difference: bool = True
    dimension: Dimension | None = None


class ComparisonCountGenerator(PictureFamily[ComparisonCountParams]):
    """Native generator for `strata.maths.comparison_count@1`."""

    ref = "strata.maths.comparison_count"
    question_model = ComparisonCountParams
    params_model = ComparisonCountGeneratorParams

    def question(self, params: BaseModel, rng: random.Random) -> ComparisonCountParams:
        p = cast("ComparisonCountGeneratorParams", params)
        return p.spec or generate_comparison_count(
            rng,
            p.op,
            p.tie_probability,
            groups=p.groups,
            max_count=p.max_count,
            ask_one=p.ask_one,
            difference=p.difference,
            dimension=p.dimension,
        )

    def drawn(self, q: ComparisonCountParams, rng: random.Random) -> tuple[dict[str, Any], dict[str, Any]]:
        if not q.objects:
            return self.stimulus(q, rng), {}
        picture, nodes = mixed_picture(q.objects, q.layout, rng, q.mark)
        # `nodes` says which object each drawn thing is, for marking taps.
        return self._mixed(q, picture), {"nodes": nodes}

    def _mixed(self, q: ComparisonCountParams, picture: dict[str, Any]) -> dict[str, Any]:
        # Neither groups nor counts: sorting the things is the learner's part.
        ask = q.ask
        chooses = ask.op in ("compare", "extreme")
        return {
            "kind": "comparison_count",
            "op": ask.op,
            "direction": ask.direction,
            "scene": [],
            "prompt": q.prompt,
            "dimension": "count",
            "ids": [list(s) for s in q.sides()] if ask.op == "compare" else list(q.flat_ids()) if chooses else [],
            "groups": [{"id": i.id, "label": i.label} for i in q.items] if chooses else [],
            "difference": ask.difference,
            "signs": [],
            "mark": q.mark,
            "picture": picture,
        }

    def stimulus(self, q: ComparisonCountParams, rng: random.Random) -> dict[str, Any]:
        ask = q.ask
        if q.objects:
            return self.drawn(q, rng)[0]
        return {
            "kind": "comparison_count",
            "op": ask.op,
            "direction": ask.direction,
            "scene": [
                {
                    "id": i.id,
                    "label": i.label,
                    "items": i.count,
                    "magnitude": i.magnitude.model_dump(exclude_none=True) if i.magnitude else None,
                    "attributes": dict(i.attributes),
                }
                for i in q.items
            ],
            "prompt": _words(q),
            "dimension": ask.dimension,
            "ids": [list(s) for s in q.sides()] if ask.op == "compare" else list(q.flat_ids()),
            "difference": ask.difference,
            "signs": list(ask.signs) if ask.op == "signs" else [],
            "require_all": ask.op == "signs" and q.require_all,
            # Stated in the question; the feedback counts the right things with them.
            "where": dict(ask.where) if ask.where else None,
            "target": ask.target,
            # "Choose a set": the answer is one of the pictured groups, not one built.
            "choose": bool(_choices(q)),
        }

    def example(self, q: ComparisonCountParams) -> dict[str, Any]:
        return example_comparison_count(q)

    def judge(self, q: ComparisonCountParams, response: Mapping[str, object]) -> Verdict:
        return check_comparison_count(q, as_map(response) or {})

    def traps(self, q: ComparisonCountParams) -> list[tuple[dict[str, Any], str]]:
        want = example_comparison_count(q)
        out: list[tuple[dict[str, Any], str]] = []
        if q.ask.op in ("count", "total"):
            total = sum(q.value(i) for i in q.matching())
            gave_part = q.ask.target is not None and total == want["n"] + 1
            out.append(({"n": want["n"] + 1}, "gave_the_part" if gave_part else "off_by_one"))
        elif q.ask.op == "compare" and q.ask.difference:
            wrong = max(_side_totals(q))
            if wrong != want["difference"]:
                out.append(({"side": want["side"], "difference": wrong}, "gave_larger_count"))
        elif q.ask.op == "possible":
            out.append(({"possible": not want["possible"]}, "wrong_value"))
        elif q.ask.op == "signs":
            out.append(({"signs": [[] for _ in cast("Sequence[object]", want["signs"])]}, "empty_box"))
        return out
