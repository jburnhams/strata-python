"""`strata.maths.position_ordinal@1`: nth, between, beside, ahead and behind, left and right, regions, facing,
ordering and picking by position (MEP position-ordinal spec).

The frame is always declared: `viewer` (the picture's left is the learner's) or `subject` (a figure's own left, mirrored
when it faces the learner). Row 0 is the top, column 0 the picture's left. Only the `answer` is scored; `events` are a
record of how it was reached."""

from __future__ import annotations

import random
import re
from collections.abc import Mapping, Sequence
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, model_validator

from strata_python.exercises import Verdict
from strata_python.maths._picture_family import BAD, PictureFamily, as_int, as_list, as_map, distinct_strings
from strata_python.templates.pool import PooledParams

__all__ = [
    "PositionAsk",
    "PositionItem",
    "PositionOrdinalGenerator",
    "PositionOrdinalGeneratorParams",
    "PositionOrdinalParams",
    "check_position_ordinal",
    "example_position_ordinal",
    "generate_position_ordinal",
    "mirrored",
    "replay_order",
]

Layout = Literal["line", "rows", "grid", "scene", "seats", "cards"]
Op = Literal[
    "nth", "ordinal_of", "between", "beside", "ahead", "behind", "relative", "region", "facing", "order",
    "pick_by_position",
]  # fmt: skip
OPS: tuple[Op, ...] = (
    "nth", "ordinal_of", "between", "beside", "ahead", "behind", "relative", "region", "facing", "order",
    "pick_by_position",
)  # fmt: skip
End = Literal["left", "right", "front", "back", "top", "bottom"]
Direction = Literal["left", "right", "above", "below", "front", "back"]
Answer = Literal["names", "count", "one", "side"]
REGIONS: tuple[str, ...] = tuple(f"{v}-{h}" for v in ("top", "middle", "bottom") for h in ("left", "centre", "right"))
_ORDINAL = re.compile(r"\b(first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|last|\d+(st|nd|rd|th)?)\b")


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class PositionItem(_Model):
    id: str = Field(pattern=r"^[a-z0-9-]+$", max_length=30)
    name: str = Field(default="", max_length=30)
    kind: str = Field(default="person", min_length=1, max_length=40)
    tags: tuple[str, ...] = Field(default=(), max_length=8)
    row: int = Field(default=0, ge=0, le=20)
    col: int = Field(default=0, ge=0, le=30)
    region: str | None = None
    facing: Literal["left", "right", "front"] | None = None
    key: int | None = Field(default=None, ge=-10_000, le=10_000)


class Pick(_Model):
    """One colour of `pick_by_position`: the nth, or every kth, from an end."""

    colour: str = Field(min_length=1, max_length=20)
    n: int | None = Field(default=None, ge=1, le=20)
    every: int | None = Field(default=None, ge=1, le=20)
    start: End = Field(alias="from")


class PositionAsk(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)

    op: Op
    ref: str | tuple[str, ...] | None = None
    direction: Direction | None = None
    start: End | None = Field(default=None, alias="from")
    n: int | None = Field(default=None, ge=1, le=20)
    every: int | None = Field(default=None, ge=1, le=20)
    picks: tuple[Pick, ...] = Field(default=(), max_length=3)
    filter: str | None = None
    answer: Answer = "names"
    all: bool = False
    hide_after_s: int | None = Field(default=None, ge=3, le=30)
    # What an `order` question orders by ("shortest to tallest"); shown in the prompt.
    criterion: str | None = Field(default=None, min_length=1, max_length=60)


class PositionOrdinalParams(BaseModel):
    """One stated question."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    layout: Layout
    items: tuple[PositionItem, ...] = Field(min_length=2, max_length=20)
    frame: Literal["viewer", "subject"] = "viewer"
    front: Literal["left", "right"] | None = None
    ask: PositionAsk
    also_accept: tuple[dict[str, Any], ...] = Field(default=(), max_length=4)

    def item(self, item_id: str) -> PositionItem:
        return next(i for i in self.items if i.id == item_id)

    @property
    def refs(self) -> tuple[str, ...]:
        ref = self.ask.ref
        return () if ref is None else (ref,) if isinstance(ref, str) else ref

    def pool(self) -> list[PositionItem]:
        """The items that count, filtered by tag."""
        tag = self.ask.filter
        return [i for i in self.items if tag is None or tag in i.tags]

    def ordered(self, start: str, pool: Sequence[PositionItem] | None = None) -> list[str]:
        """Ids counted from the `start` end."""
        items = list(self.pool() if pool is None else pool)
        if start in ("front", "back"):
            # "front" is the end the line faces.
            start = (
                self.front or "left" if start == "front" else {"left": "right", "right": "left"}[self.front or "left"]
            )

        def key(i: PositionItem) -> tuple[int, int]:
            return (i.row, i.col) if start in ("top", "bottom") else (i.col, i.row)

        return [i.id for i in sorted(items, key=key, reverse=start in ("right", "bottom"))]

    @model_validator(mode="after")
    def _check(self) -> PositionOrdinalParams:
        ask = self.ask
        ids = [i.id for i in self.items]
        if len(set(ids)) != len(ids):
            raise ValueError("item ids must be unique")
        if not set(self.refs) <= set(ids) and not (ask.op == "region" and self.refs and self.refs[0] in REGIONS):
            raise ValueError("unknown ref")
        if any(i.region is not None and i.region not in REGIONS for i in self.items):
            raise ValueError("unknown region")
        shared = len({(i.row, i.col) for i in self.items}) != len(self.items)
        if shared and self.layout not in ("seats", "cards", "scene"):
            raise ValueError("two items share a place")
        if any(_ORDINAL.search(i.name.lower()) for i in self.items):
            raise ValueError("a name must not give the position away")
        op = ask.op
        ends = [ask.start] + [p.start for p in ask.picks] + [ask.direction if op in ("ahead", "behind") else None]
        if (op in ("ahead", "behind") or any(e in ("front", "back") for e in ends)) and self.front is None:
            raise ValueError("front and back need the line's front")
        need_refs = {"ordinal_of": 1, "between": 2, "beside": 1, "ahead": 1, "behind": 1, "region": 1}
        if op == "relative":
            need_refs["relative"] = 2 if ask.answer == "side" else 1
        if op in need_refs and len(self.refs) != need_refs[op]:
            raise ValueError(f"{op} needs {need_refs[op]} ref(s)")
        if op in ("nth", "ordinal_of") and ask.start is None:
            raise ValueError(f"{op} needs from")
        if op == "nth" and (ask.n is None or ask.n > len(self.pool())):
            raise ValueError("n must be within the items counted")
        if op == "ordinal_of" and self.refs[0] not in [i.id for i in self.pool()]:
            raise ValueError("the ref is not counted")
        if op == "between":
            a, b = (self.item(r) for r in self.refs)
            if a.row != b.row and a.col != b.col:
                raise ValueError("between needs refs in one row or column")
        if op == "relative" and ask.answer != "side" and ask.direction not in ("left", "right", "above", "below"):
            raise ValueError("relative needs left, right, above or below")
        if op == "relative" and ask.answer == "side":
            a, b = (self.item(r) for r in self.refs)
            if a.col == b.col:
                raise ValueError("neither is left or right of the other")
        if op == "region" and self.refs[0] not in REGIONS and self.item(self.refs[0]).region is None:
            raise ValueError("the ref has no region")
        if op == "facing" and (ask.direction not in ("left", "right") or not any(i.facing for i in self.items)):
            raise ValueError("facing needs left or right and figures that face")
        if op == "order" and any(i.key is None for i in self.items):
            raise ValueError("order needs a key on every item")
        if op == "pick_by_position":
            if ask.picks:
                if len({p.colour for p in ask.picks}) != len(ask.picks):
                    raise ValueError("colours must differ")
                if any((p.n is None) == (p.every is None) for p in ask.picks):
                    raise ValueError("each pick takes n or every")
                chosen = [set(self.pick(p.start, p.n, p.every)) for p in ask.picks]
                if any(not c for c in chosen):
                    raise ValueError("a pick lands nowhere")
                if sum(map(len, chosen)) != len(set[str]().union(*chosen)):
                    raise ValueError("two colours pick the same item")
            elif (
                ask.start is None
                or (ask.n is None) == (ask.every is None)
                or not self.pick(ask.start, ask.n, ask.every)
            ):
                raise ValueError("pick_by_position takes from and n or every, within the items")
        return self

    def pick(self, start: str, n: int | None, every: int | None) -> list[str]:
        """The nth, or every kth, item counted from an end."""
        order = self.ordered(start)
        if every is not None:
            return order[every - 1 :: every]
        return order[cast("int", n) - 1 : cast("int", n)]


def _line(q: PositionOrdinalParams, ref: PositionItem) -> list[PositionItem]:
    """The ref's row, left to right."""
    return sorted((i for i in q.items if i.row == ref.row), key=lambda i: i.col)


def _left_right(q: PositionOrdinalParams, direction: str, ref: PositionItem) -> int:
    """-1 or 1: which way along the columns this direction is, in the question's frame."""
    sign = -1 if direction == "left" else 1
    return -sign if q.frame == "subject" and ref.facing == "front" else sign


def _seat_neighbour(q: PositionOrdinalParams, ref: str, direction: str) -> str:
    """Seats are listed clockwise from above; someone facing the middle has their left clockwise of them."""
    ids = [i.id for i in q.items]
    return ids[(ids.index(ref) + (1 if direction == "left" else -1)) % len(ids)]


def example_position_ordinal(q: PositionOrdinalParams) -> dict[str, Any]:
    """The canonical correct response: `{"answer": ..., "events": []}`."""
    return {"answer": _answer(q), "events": []}


def _ids_or_count(q: PositionOrdinalParams, ids: list[str]) -> dict[str, Any]:
    return {"n": len(ids)} if q.ask.answer == "count" else {"ids": ids}


def _answer(q: PositionOrdinalParams) -> dict[str, Any]:
    ask = q.ask
    pool = {i.id for i in q.pool()}
    match ask.op:
        case "nth":
            return {"ids": [q.ordered(cast("str", ask.start))[cast("int", ask.n) - 1]]}
        case "ordinal_of":
            return {"n": q.ordered(cast("str", ask.start)).index(q.refs[0]) + 1}
        case "between":
            a, b = (q.item(r) for r in q.refs)
            if a.row == b.row:
                low, high = sorted((a.col, b.col))
                inside = [i for i in _line(q, a) if low < i.col < high]
            else:
                low, high = sorted((a.row, b.row))
                inside = sorted((i for i in q.items if i.col == a.col and low < i.row < high), key=lambda i: i.row)
            return _ids_or_count(q, [i.id for i in inside if i.id in pool])
        case "beside":
            ref = q.item(q.refs[0])
            row = [i.id for i in _line(q, ref)]
            at = row.index(ref.id)
            found = [row[k] for k in (at - 1, at + 1) if 0 <= k < len(row)]
            if q.layout == "seats":
                found = sorted({_seat_neighbour(q, ref.id, d) for d in ("left", "right")} - {ref.id})
            return _ids_or_count(q, [i for i in found if i in pool])
        case "ahead" | "behind":
            order = q.ordered("front", q.items)
            at = order.index(q.refs[0])
            beyond = order[:at] if ask.op == "ahead" else order[at + 1 :]
            return _ids_or_count(q, [i for i in beyond if i in pool])
        case "relative":
            if ask.answer == "side":
                a, b = (q.item(r) for r in q.refs)
                left = a.col < b.col
                if q.frame == "subject" and b.facing == "front":
                    left = not left
                return {"side": "left" if left else "right"}
            ref = q.item(q.refs[0])
            direction = cast("str", ask.direction)
            if q.layout == "seats" and direction in ("left", "right"):
                return _ids_or_count(q, [i for i in [_seat_neighbour(q, ref.id, direction)] if i in pool])
            if direction in ("left", "right"):
                sign = _left_right(q, direction, ref)
                found = sorted(
                    (i for i in q.items if i.row == ref.row and (i.col - ref.col) * sign > 0),
                    key=lambda i: abs(i.col - ref.col),
                )
            else:
                sign = -1 if direction == "above" else 1
                found = sorted(
                    (i for i in q.items if i.col == ref.col and (i.row - ref.row) * sign > 0),
                    key=lambda i: abs(i.row - ref.row),
                )
            ids = [i.id for i in found if i.id in pool]
            # "How many" counts every match; only "who" means the nearest.
            return _ids_or_count(q, ids if ask.all or ask.answer == "count" else ids[:1])
        case "region":
            if q.refs[0] in REGIONS:
                return _ids_or_count(q, [i.id for i in q.pool() if i.region == q.refs[0]])
            return {"side": q.item(q.refs[0]).region}
        case "facing":
            return _ids_or_count(q, [i.id for i in q.pool() if i.facing == ask.direction])
        case "order":
            return {"order": [i.id for i in sorted(q.pool(), key=lambda i: cast("int", i.key))]}
        case "pick_by_position":
            if ask.picks:
                return {"colours": {p.colour: q.pick(p.start, p.n, p.every) for p in ask.picks}}
            return {"ids": q.pick(cast("str", ask.start), ask.n, ask.every)}


def _ids_verdict(got: set[str], want: set[str]) -> Verdict:
    if got == want:
        return Verdict(True, 1.0)
    score = len(got & want) / len(got | want)
    return Verdict(False, score, "missing" if got < want else "extra" if got > want else "wrong_value")


def _judge_one(q: PositionOrdinalParams, want: Mapping[str, Any], answer: Mapping[str, object]) -> Verdict:
    ids = [i.id for i in q.items]
    ok = Verdict(True, 1.0)
    ((shape, value),) = want.items()
    match shape:
        case "ids":
            got = distinct_strings(answer.get("ids"), ids)
            return BAD if got is None else _ids_verdict(set(got), set(value))
        case "n":
            n = as_int(answer.get("n"), 0, 1000)
            if n is None:
                return BAD
            return ok if n == value else Verdict(False, 0.0, "off_by_one" if abs(n - value) == 1 else "wrong_value")
        case "side":
            side = answer.get("side")
            allowed = REGIONS if q.ask.op == "region" else ("left", "right")
            if not isinstance(side, str) or side not in allowed:
                return BAD
            return ok if side == value else Verdict(False, 0.0, "mirrored" if _flip(side) == value else "wrong_value")
        case "order":
            got = distinct_strings(answer.get("order"), ids)
            if got is None:
                return BAD
            if len(got) != len(value):
                return Verdict(False, 0.0, "wrong_length")
            if set(got) != set(value):
                return Verdict(False, 0.0, "wrong_value")
            # Items with the same key may swap: compare the keys, place by place.
            keys = [q.item(i).key for i in got]
            right = [q.item(i).key for i in value]
            if keys == right:
                return ok
            score = sum(a == b for a, b in zip(keys, right, strict=True)) / len(right)
            return Verdict(False, score, "reversed" if keys == right[::-1] else "wrong_order")
        case _:
            colours = as_map(answer.get("colours"), 3)
            if colours is None or set(colours) != set(value):
                return BAD
            chosen = {c: distinct_strings(v, ids) for c, v in colours.items()}
            if any(v is None for v in chosen.values()):
                return BAD
            hits = sum(set(cast("list[str]", chosen[c])) == set(value[c]) for c in value)
            return ok if hits == len(value) else Verdict(False, hits / len(value), "wrong_value")


def _flip(side: str) -> str:
    return side.replace("left", "#").replace("right", "left").replace("#", "right")


def check_position_ordinal(q: PositionOrdinalParams, response: Mapping[str, object]) -> Verdict:
    """Judge `response["answer"]`; `events` are never scored."""
    answer = as_map(response.get("answer"), 4)
    if answer is None:
        return BAD
    want = _answer(q)
    verdict = _judge_one(q, want, answer)
    if verdict.correct:
        return verdict
    if any(set(alt) == set(want) and _judge_one(q, alt, answer).correct for alt in q.also_accept):
        return Verdict(True, 1.0)
    return Verdict(False, verdict.score, _near_miss(q, answer) or verdict.reason)


def _near_miss(q: PositionOrdinalParams, answer: Mapping[str, object]) -> str | None:
    ask = q.ask
    ids = answer.get("ids")
    if ask.op == "nth" and isinstance(ids, list):
        other = {"left": "right", "right": "left", "front": "back", "back": "front", "top": "bottom", "bottom": "top"}
        wrong_end = q.ordered(other[cast("str", ask.start)])[cast("int", ask.n) - 1]
        if ids == [wrong_end]:
            return "counted_from_wrong_end"
    if ask.op == "between" and isinstance(ids, list):
        inside = _answer(q).get("ids", [])
        given = cast("list[object]", ids)
        if all(isinstance(i, str) for i in given) and set(cast("list[str]", given)) == set(inside) | set(q.refs):
            return "included_ends"
    if ask.op == "relative" and ask.answer != "side" and ask.direction in ("left", "right"):
        flipped = q.model_copy(update={"ask": ask.model_copy(update={"direction": _flip(ask.direction)})})
        if ids == _answer(flipped).get("ids") and ids:
            return "mirrored"
    return None


def replay_order(events: object, slots: int) -> list[str | None]:
    """What the slots hold after a log of `place`, `swap`, `deselect` and `undo` events. Untrusted: anything malformed
    is skipped. A drop on a full slot swaps; `undo` restores the arrangement before the last change."""
    state: list[str | None] = [None] * slots
    history: list[list[str | None]] = []
    for raw in as_list(events, 10_000) or []:
        event = as_map(raw, 8)
        if event is None:
            continue
        kind, item, slot = event.get("type"), event.get("item"), as_int(event.get("slot"), 0, slots - 1)
        after = list(state)
        if kind == "undo":
            if history:
                state = history.pop()
            continue
        if not isinstance(item, str):
            continue
        if kind in ("place", "swap") and slot is not None:
            old = after.index(item) if item in after else None
            occupant = after[slot]
            if old is not None:
                after[old] = occupant
            after[slot] = item
        elif kind == "deselect" and item in after:
            after[after.index(item)] = None
        else:
            continue
        if after != state:
            history.append(state)
            state = after
    return state


def mirrored(q: PositionOrdinalParams) -> PositionOrdinalParams:
    """The picture seen in a mirror, with the question's left and right swapped to match."""
    width = max(i.col for i in q.items)
    data = q.model_dump(mode="json", by_alias=True)
    for item in data["items"]:
        item["col"] = width - item["col"]
        for field in ("facing", "region"):
            if item[field]:
                item[field] = _flip(item[field])
    ask = data["ask"]
    for field in ("from", "direction"):
        if ask[field]:
            ask[field] = _flip(ask[field])
    if ask["op"] == "region" and isinstance(ask["ref"], str):
        ask["ref"] = _flip(ask["ref"]) if ask["ref"] in REGIONS else ask["ref"]
    for pick in ask["picks"]:
        pick["from"] = _flip(pick["from"])
    if data["front"]:
        data["front"] = _flip(data["front"])
    if q.layout == "seats":
        data["items"] = [data["items"][0], *data["items"][:0:-1]]
    return PositionOrdinalParams.model_validate(data)


_NAMES = ("Ann", "Ben", "Cal", "Dee", "Eve", "Fay", "Gus", "Hal")
_KINDS = ("car", "duck", "ball", "fish", "house", "tree", "boat", "flower", "book", "egg", "star", "leaf")
_ORDERS: tuple[tuple[str, tuple[tuple[str, str], ...]], ...] = (
    (
        "the seasons, from spring",
        (("Spring", "flower"), ("Summer", "star"), ("Autumn", "leaf"), ("Winter", "toadstool")),
    ),
    (
        "slowest to fastest",
        (
            ("Snail", "snail"),
            ("Walker", "person"),
            ("Skater", "skater"),
            ("Bicycle", "bicycle"),
            ("Car", "car"),
            ("Plane", "plane"),
        ),
    ),
    ("shortest to tallest", (("Mouse", "mouse"), ("Dog", "dog"), ("Horse", "horse"), ("Giraffe", "giraffe"))),
)


def generate_position_ordinal(rng: random.Random, op: Op | None = None) -> PositionOrdinalParams:
    """Make up a question whose answer depends only on a declared frame."""
    op = op or rng.choice(OPS)
    count = rng.randint(4, 6)
    names = rng.sample(_NAMES, count)
    kinds = rng.sample(_KINDS, count)
    end = rng.choice(("left", "right"))
    items: list[dict[str, Any]] = [
        {"id": n.lower(), "name": n, "kind": "person", "col": c} for c, n in enumerate(names)
    ]
    data: dict[str, Any] = {"layout": "line", "items": items, "front": rng.choice(("left", "right"))}
    ask: dict[str, Any] = {"op": op}
    ids = [i["id"] for i in items]
    if op == "nth":
        ask |= {"from": rng.choice(("front", "back", end)), "n": rng.randint(1, count), "answer": "one"}
    elif op == "ordinal_of":
        ask |= {"from": rng.choice(("front", "back", end)), "ref": rng.choice(ids)}
    elif op == "between":
        ask |= {"ref": rng.sample(ids, 2), "answer": rng.choice(("names", "count"))}
    elif op in ("beside", "ahead", "behind"):
        ask |= {"ref": rng.choice(ids), "answer": "names" if op == "beside" else rng.choice(("names", "count"))}
    elif op == "relative":
        ask |= {"ref": rng.choice(ids), "direction": end}
    elif op == "region":
        data["layout"] = "scene"
        places = rng.sample(REGIONS, count)
        for item, kind, region in zip(items, kinds, places, strict=True):
            item |= {"kind": kind, "name": kind, "id": kind, "region": region}
        ask |= {"ref": rng.choice(kinds)} if rng.random() < 0.5 else {"ref": rng.choice(places)}
    elif op == "facing":
        for item in items:
            item["facing"] = rng.choice(("left", "right"))
        ask |= {"direction": end, "answer": rng.choice(("names", "count"))}
    elif op == "order":
        ask["criterion"], cards = rng.choice(_ORDERS)
        data["layout"] = "cards"
        data["items"] = [{"id": n.lower(), "name": n, "kind": k, "key": i} for i, (n, k) in enumerate(cards)]
        rng.shuffle(data["items"])
        for col, item in enumerate(data["items"]):
            item["col"] = col
    else:
        for item, kind in zip(items, kinds, strict=True):
            item |= {"kind": kind, "name": "", "id": kind}
        ask |= {"from": end, "n": rng.randint(1, count)}
    data["ask"] = ask
    return PositionOrdinalParams.model_validate(data)


_END_WORDS = {"left": "from the left", "right": "from the right", "front": "from the front", "back": "from the back",
              "top": "from the top", "bottom": "from the bottom"}  # fmt: skip


def _ordinal(n: int) -> str:
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def _prompt(q: PositionOrdinalParams) -> str:
    text = _question_text(q)
    # `nth` names the filter in its own words.
    if q.ask.filter and q.ask.op != "nth":
        text += f" Count only the {q.ask.filter} ones."
    return text


def _question_text(q: PositionOrdinalParams) -> str:
    ask = q.ask
    name = {i.id: i.name or i.kind for i in q.items}
    refs = [name.get(r, r.replace("-", " ")) for r in q.refs]
    how = "How many are" if ask.answer == "count" else "Who is"
    thing = f" {ask.filter}" if ask.filter else ""
    own = " Use their own left and right." if q.frame == "subject" or q.layout == "seats" else ""
    # Whose left is meant, when it is not the named thing's own.
    seen = "" if own else " in the picture"
    match ask.op:
        case "nth":
            return f"Which{thing or ' one'} is {_ordinal(cast('int', ask.n))} {_END_WORDS[cast('str', ask.start)]}?"
        case "ordinal_of":
            return f"Counting {_END_WORDS[cast('str', ask.start)]}, what number is {refs[0]}?"
        case "between":
            return f"{how} between {refs[0]} and {refs[1]}?"
        case "beside":
            # "Who is" reads as one person, and there may be one on each side.
            return f"{how} beside {refs[0]}?" if ask.answer == "count" else f"Tick everyone beside {refs[0]}."
        case "ahead":
            return f"{how} in front of {refs[0]}?"
        case "behind":
            return f"{how} behind {refs[0]}?"
        case "relative":
            if ask.answer == "side":
                return f"Is {refs[0]} on the left or the right of {refs[1]}{seen}?{own}"
            way = {"left": "on the left of", "right": "on the right of", "above": "above", "below": "below"}
            words = way[cast("str", ask.direction)]
            if not (ask.all or ask.answer == "count"):
                # Only the nearest one is the answer, so the words must say so.
                words = {"left": "just to the left of", "right": "just to the right of"}.get(
                    cast("str", ask.direction), f"just {words}"
                )
            return f"{how} {words} {refs[0]}{seen}?{own}"
        case "region":
            if q.refs[0] in REGIONS:
                return f"What is in the {refs[0]} of the picture?"
            return f"Which part of the picture is the {refs[0]} in?"
        case "facing":
            start = "How many are" if ask.answer == "count" else "Who is"
            return f"{start} looking {ask.direction}?"
        case "order":
            return f"Put the cards in order: {ask.criterion}." if ask.criterion else "Put the cards in order."
        case "pick_by_position":
            if ask.picks:
                parts = [
                    f"{p.colour}: " + (f"every {_ordinal(p.every)}" if p.every else f"the {_ordinal(cast('int', p.n))}")
                    + f" {_END_WORDS[p.start]}"
                    for p in ask.picks
                ]  # fmt: skip
                return "Colour " + "; ".join(parts) + "."
            which = f"every {_ordinal(ask.every)}" if ask.every else f"the {_ordinal(cast('int', ask.n))}"
            return f"Tick {which} one {_END_WORDS[cast('str', ask.start)]}."


class PositionOrdinalGeneratorParams(PooledParams):
    model_config = ConfigDict(extra="forbid", frozen=True)

    op: Op | None = None
    spec: PositionOrdinalParams | None = None


class PositionOrdinalGenerator(PictureFamily[PositionOrdinalParams]):
    """Native generator for `strata.maths.position_ordinal@1`."""

    ref = "strata.maths.position_ordinal"
    question_model = PositionOrdinalParams
    params_model = PositionOrdinalGeneratorParams
    stimulus_names_answer = True

    def question(self, params: BaseModel, rng: random.Random) -> PositionOrdinalParams:
        p = cast("PositionOrdinalGeneratorParams", params)
        return p.spec or generate_position_ordinal(rng, p.op)

    def stimulus(self, q: PositionOrdinalParams, rng: random.Random) -> dict[str, Any]:
        ask = q.ask
        want = _answer(q)
        # Names are drawn only when the question uses them: it names a figure, asks who, or orders named cards.
        prompt = _prompt(q)
        used = any(i.name and re.search(rf"\b{re.escape(i.name)}\b", prompt) for i in q.items)
        named = ask.op != "pick_by_position" and (used or ask.op == "order" or prompt.startswith("Who "))
        items = [
            {"id": i.id, "name": i.name if named else "", "kind": i.kind, "row": i.row, "col": i.col,
             "region": i.region, "facing": i.facing, "tags": list(i.tags) if ask.filter else []}
            for i in q.items
        ]  # fmt: skip
        if ask.op == "order":
            rng.shuffle(items)
            for col, item in enumerate(items):
                item["col"] = col
        return {
            "kind": "position_ordinal",
            "op": ask.op,
            "layout": q.layout,
            "items": items,
            "prompt": prompt,
            # What the question states, so the feedback can show the counting.
            "ask": {
                "from": ask.start,
                "ref": list(q.refs),
                "direction": ask.direction,
                "filter": ask.filter,
                "picks": [{"colour": p.colour, "from": p.start} for p in ask.picks],
            },
            "answer": next(iter(want)),
            "regions": ask.op == "region" and "side" in want,
            "multiple": "ids" in want and ask.op not in ("nth",),
            "front": q.front,
            "frame": q.frame,
            "colours": [p.colour for p in ask.picks],
            "hide_after_s": ask.hide_after_s,
        }

    def example(self, q: PositionOrdinalParams) -> dict[str, Any]:
        return example_position_ordinal(q)

    def judge(self, q: PositionOrdinalParams, response: Mapping[str, object]) -> Verdict:
        return check_position_ordinal(q, response)

    def traps(self, q: PositionOrdinalParams) -> list[tuple[dict[str, Any], str]]:
        want = _answer(q)
        out: list[tuple[dict[str, Any], str]] = []
        if q.ask.op == "nth":
            other = {"left": "right", "right": "left", "front": "back", "back": "front"}
            start = cast("str", q.ask.start)
            if start in other:
                wrong = q.ordered(other[start])[cast("int", q.ask.n) - 1]
                if [wrong] != want["ids"]:
                    out.append(({"answer": {"ids": [wrong]}}, "counted_from_wrong_end"))
        if q.ask.op == "between" and "ids" in want:
            out.append(({"answer": {"ids": [*want["ids"], *q.refs]}}, "included_ends"))
        return out
