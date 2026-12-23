"""The mixed scene of `comparison_count` (MEP mixed-scene spec): objects of different kinds drawn together, so that the
pupil does the sorting before counting.

The counted groups are derived from the objects, so a count is never stated; `ask.where` picks by what can be seen (kind,
size, colour, facing) or by `class`, a word for several kinds. In `scatter` no kind smaller than the majority is left as
one cluster, or its place in the picture would do the sorting again."""

from __future__ import annotations

import itertools
import math
import random
import re
from collections.abc import Mapping, Sequence
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from strata_python import scene

__all__ = ["DOINGS", "SceneObjectSpec", "group_items", "mixed_picture", "picked"]

SHAPES = ("circle", "square", "triangle")
SIZES: dict[str, float] = {"small": 70.0, "medium": 100.0, "large": 130.0}
# What a `where` may select by: each is drawn, but `class`, which is a word for kinds.
SEEN = ("kind", "size", "colour", "facing", "doing", "class")
# What the drawn person can be seen doing. With `art` the app's own picture shows it, so any word will do.
DOINGS = ("drinking", "eating", "playing", "reading", "running", "sitting", "sleeping", "waving")
_TRIES = 200


class SceneObjectSpec(BaseModel):
    """One thing in the picture."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(pattern=r"^[a-z0-9-]+$", max_length=40)
    kind: str = Field(pattern=r"^[a-z0-9 -]+$", max_length=40)
    at: tuple[float, float] | None = None
    size: Literal["small", "medium", "large"] = "medium"
    # An Etch picture name, drawn in place of the built drawing of `kind`, which stays the word the thing is counted by.
    art: str | None = Field(default=None, pattern=r"^[A-Za-z0-9][A-Za-z0-9 _.-]*$", max_length=64)
    attributes: dict[str, str] = Field(default_factory=dict, max_length=6)

    def value(self, key: str) -> str | None:
        if key in ("kind", "size"):
            return self.kind if key == "kind" else self.size
        # A thing is drawn facing right unless it says left.
        return self.attributes.get(key, "right" if key == "facing" else None)

    @field_validator("attributes")
    @classmethod
    def _drawable(cls, attributes: dict[str, str]) -> dict[str, str]:
        if attributes.get("facing", "right") not in ("left", "right"):
            raise ValueError("a thing faces left or right")
        return attributes

    @model_validator(mode="after")
    def _seen(self) -> SceneObjectSpec:
        doing = self.attributes.get("doing")
        # The drawn node holds 1 to 20 characters.
        if doing is not None and not 1 <= len(doing) <= 20:
            raise ValueError("doing is 1 to 20 characters")
        if doing is not None and self.art is None and (self.kind != "person" or doing not in DOINGS):
            raise ValueError(f"only a person can be drawn {doing!r}; name the picture with art for anything else")
        return self


def picked(objects: Sequence[SceneObjectSpec], by: str, where: Mapping[str, str], values: Sequence[str]) -> list[bool]:
    """Whether each object is one `where` selects in one of the groups `values` (ids as `group_items` makes them)."""
    return [_group_id(o.value(by) or "") in values and all(o.value(k) == v for k, v in where.items()) for o in objects]


def _group_id(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-") or "group"


def group_items(objects: Sequence[SceneObjectSpec], by: str, where: Mapping[str, str]) -> list[dict[str, Any]]:
    """One counted group for each value of `by`, holding the number of its objects that `where` selects."""
    if unknown := [k for k in (by, *where) if k not in SEEN]:
        raise ValueError(f"a picture cannot show {unknown[0]!r}")
    groups: dict[str, int] = {}
    for thing in objects:
        key = thing.value(by)
        if key is None:
            raise ValueError(f"{thing.id} has no {by}")
        groups[key] = groups.get(key, 0) + all(thing.value(k) == v for k, v in where.items())
    if not any(groups.values()):
        raise ValueError("nothing in the picture is asked about")
    # A value is free text ("Animal", "sea animal"); an id may only be small letters, digits and hyphens.
    if "" in groups:
        raise ValueError(f"an object has an empty {by}")
    ids = {key: _group_id(key) for key in groups}
    if len(set(ids.values())) < len(ids):
        raise ValueError(f"two values of {by} differ only in capitals or punctuation")
    return [{"id": ids[key], "label": key, "count": n} for key, n in groups.items()]


def _colour(thing: SceneObjectSpec) -> str | None:
    colour = thing.attributes.get("colour")
    if colour is not None and colour not in scene.COLOURS:
        raise ValueError(f"no colour {colour!r}")
    return colour


def _node(ident: str, thing: SceneObjectSpec, size: float, at: tuple[float, float] | None) -> dict[str, Any]:
    colour = _colour(thing)
    shape = thing.kind in SHAPES and thing.art is None
    props: dict[str, Any] = {"form": thing.kind} if shape else {"kind": thing.kind}
    if shape and thing.kind != "circle":
        points = [[0, 0], [1, 0], [1, 1], [0, 1]] if thing.kind == "square" else [[0.5, 0], [1, 1], [0, 1]]
        props = {"form": "polygon", "points": points}
    if colour:
        props["colour"] = colour
    if not shape:
        props |= {k: v for k, v in (("art", thing.art), ("doing", thing.attributes.get("doing"))) if v}
    out: dict[str, Any] = {"id": ident, "type": "shape" if shape else "object", "size": round(size, 1), "props": props}
    if thing.attributes.get("facing") == "left":
        out["flip"] = True
    if at is not None:
        out["at"] = [round(at[0], 1), round(at[1], 1)]
    return out


def _one_cluster(points: Sequence[tuple[float, float]], member: Sequence[bool]) -> bool:
    """True when the members hang together: joined through pairs that no third object lies between."""
    mine = [i for i, m in enumerate(member) if m]
    reached = {mine[0]}
    edge = [mine[0]]
    while edge:
        a = edge.pop()
        for b in mine:
            if b in reached:
                continue
            d = math.dist(points[a], points[b])
            between = any(
                max(math.dist(points[a], p), math.dist(points[b], p)) < d
                for i, p in enumerate(points)
                if i not in (a, b)
            )
            if not between:
                reached.add(b)
                edge.append(b)
    return len(reached) == len(mine)


def _clusters(laid: scene.Scene, kinds: Sequence[str]) -> int:
    """How many kinds, each at most half the picture and two or more, sit in one cluster."""
    points = [n.at for n in laid.nodes]
    found = 0
    for kind in set(kinds):
        member = [k == kind for k in kinds]
        if 2 <= sum(member) <= len(kinds) // 2:
            found += _one_cluster(points, member)
    return found


def _row(sizes: Sequence[float]) -> list[tuple[float, float, float]]:
    """Places in reading order, ten to a row: x, y and the size that fits."""
    columns = min(len(sizes), 10)
    rows = math.ceil(len(sizes) / columns)
    cell = min(1000 / columns, 700 / rows)
    top = (700 - cell * rows) / 2
    # One scale for all, so that a large thing still looks larger than a medium one.
    fit = min(1.0, cell * 0.85 / max(sizes))
    return [
        (
            cell * (i % columns + 0.5) + (1000 - cell * columns) / 2,
            top + cell * (i // columns + 0.5),
            s * fit,
        )
        for i, s in enumerate(sizes)
    ]


def mixed_picture(
    objects: Sequence[SceneObjectSpec], layout: Literal["free", "scatter", "row"], rng: random.Random, mark: bool = True
) -> tuple[dict[str, Any], list[str]]:
    """The picture, as `strata_python.scene` draws it, and the object id behind each node. Node ids say nothing about
    what a node is, so only the second, which is for the key, can mark a tap."""
    order = list(range(len(objects)))
    area = sum(SIZES[o.size] ** 2 for o in objects)
    # Scattered things need room around them: a third of the view at most is covered.
    scale = min(1.0, math.sqrt(1000 * 700 / 3 / area))
    sizes = [SIZES[o.size] * scale for o in objects]
    if layout == "row":
        nodes = [
            _node(f"o{i + 1}", o, size, (x, y))
            for i, (o, (x, y, size)) in enumerate(zip(objects, _row(sizes), strict=True))
        ]
        laid = scene.build({"layout": "free", "nodes": nodes}, 0)
    elif layout == "free":
        if not all(o.at for o in objects):
            raise ValueError("a free layout needs at on every object")
        nodes = [_node(f"o{i + 1}", o, size, o.at) for i, (o, size) in enumerate(zip(objects, sizes, strict=True))]
        laid = scene.build({"layout": "free", "nodes": nodes}, 0)
    else:
        best: tuple[int, scene.Scene, list[int]] | None = None
        for _ in range(_TRIES):
            order = list(range(len(objects)))
            rng.shuffle(order)
            nodes = [_node(f"o{i + 1}", objects[j], sizes[j], objects[j].at) for i, j in enumerate(order)]
            made = scene.build({"layout": "scatter", "nodes": nodes}, rng.randrange(2**31))
            score = _clusters(made, [objects[j].kind for j in order])
            if not scene.layout_problems(made) and (best is None or score < best[0]):
                best = (score, made, order)
            if best and best[0] == 0:
                break
        if best is None:
            raise ValueError("the objects do not fit the picture")
        if best[0]:
            raise ValueError("a kind sits in one cluster, so the picture would sort it")
        _, laid, order = best
    boxes = [scene.bbox(laid, n.id) for n in laid.nodes]
    if scene.layout_problems(laid) or any(
        scene.overlap_fraction(a, b) > 0 for a, b in itertools.combinations(boxes, 2)
    ):
        raise ValueError("objects overlap or leave the picture")
    picture = {
        **laid.to_dict(),
        "nodes": [{**n, "interactive": "tap" if mark else "none"} for n in laid.to_dict()["nodes"]],
    }
    return picture, [objects[j].id for j in order]
