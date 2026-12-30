"""A lighter copy of a scene: the same things, looks and moves with far fewer points, for a small picture or to show while
the whole one is on its way.

Made from the finished scene, so it works for every model `prepare` reads, skins, colours and skeletons included, where
`model3d.detail` takes only plain ones. It keeps the frame, so one can be put in the other's place with nothing moving.
Points nearer than `grain` that are joined to each other become one; those only close (a hand on a hip) stay apart, or
they would be stuck together in a move. A piece too thin for that, which would be lost, is
made lighter by less, or left as it is.

What is left is said in shorter numbers, in the same layout: a number of few digits is a number all the same, and packs to
half the size on its way to a browser (`slim.short`)."""

import copy
import math
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from strata_python.model3d import simplify
from strata_python.model3d.looks.scene import HELD, STRIDE, Grid, Scene
from strata_python.model3d.slim import short

GRAIN = 0.025  # the scene fills a ball of radius 1: about a point and a half of a picture 130 across
SKIN = 256
KEPT = 0.6  # of a piece's surface must be left
TRIES = 5  # how many times the grain is halved for a piece too thin for it
BITS = 13  # a place is kept to: a sixteenth of a point of a picture 1,000 across
LIGHT_RATE = 15  # moments a second a move is kept at here, at most: `scene` keeps what a move needs
VERSION = 3  # raise it when the lightening changes: a kept copy is of one version

type DetailName = Literal["light", "medium", "full"]


@dataclass(frozen=True, slots=True)
class Detail:
    """How much of a scene is kept: `lighter`'s own numbers under a name."""

    grain: float
    skin_size: int
    moves: bool


# The web gets `medium`, and `light` for a small picture or to show first. `full` is for drawing on the server.
DETAILS: dict[DetailName, Detail | None] = {
    "light": Detail(GRAIN, SKIN, moves=False),
    "medium": Detail(0.005, 1024, moves=True),  # two and a half points of a picture 1,000 across
    "full": None,
}

Ints = NDArray[np.int64]
Floats = NDArray[np.float32]


def detailed(scene: Scene, detail: DetailName) -> Scene:
    """`scene` at one of the `DETAILS`; `full` is the scene itself."""
    d = DETAILS[detail]
    return scene if d is None else lighter(scene, d.grain, skin_size=d.skin_size, moves=d.moves)


def lighter(scene: Scene, grain: float = GRAIN, *, skin_size: int = SKIN, moves: bool = True) -> Scene:
    """`scene` with nothing finer than `grain`, in the scene's own measure: it fills a ball of radius 1. Its pictures are
    made no larger than `skin_size`. `moves` False leaves its moves out, which are most of a small scene."""
    facts = copy.deepcopy(scene.facts)
    count, corners = facts["points"], facts["corners"]
    points = np.frombuffer(scene.data, "<f4", count * STRIDE).reshape(count, STRIDE)
    faces = np.frombuffer(scene.data, "<u4", corners, count * STRIDE * 4).astype(np.int64).reshape(-1, 3)
    moving = facts.pop("moves", None)
    if not moves:
        moving = None
    held = np.zeros((count, 0), "<f4")
    if moving:
        held = np.frombuffer(scene.data, "<f4", count * HELD, moving["held"]).reshape(count, HELD)

    where, near = _places(points[:, :3], held, faces, grain)
    part_of = np.zeros(count, np.int64)
    for i, part in enumerate(facts["parts"]):
        part_of[faces[part["first"] // 3 : (part["first"] + part["count"]) // 3]] = i
    # In one place there is a point for each way it faces and each spot of the skin and colour: an edge stays an edge.
    kinds = [np.round(points[:, 3:6]), np.floor(points[:, 6:8] * 16), np.round(points[:, 11:14] * 8)]
    alike = np.column_stack([near, part_of, *(k.astype(np.int64) for k in kinds)])
    own = np.arange(count, dtype=np.int64)
    # What was kept whole keeps every point it had.
    alike = np.column_stack([alike, np.where(near == own, own, -1)])
    _, first, group = np.unique(alike, axis=0, return_index=True, return_inverse=True)
    group = group.ravel()

    made, holds = points[first].copy(), held[first].copy()
    made[:, :3] = points[where[first], :3]
    made[:, 3:6] = _facing(points[:, 3:6], group, len(first))
    if moving:
        facing = _facing(held[:, 3:6], group, len(first))
        holds = held[where[first]].copy()  # a point must be held as the ones beside it in its place are
        holds[:, 3:6] = facing

    order: list[Ints] = []
    start = 0
    for part in facts["parts"]:
        mine = faces[part["first"] // 3 : (part["first"] + part["count"]) // 3]
        at = where[mine]
        mine = group[mine[(at[:, 0] != at[:, 1]) & (at[:, 1] != at[:, 2]) & (at[:, 2] != at[:, 0])]]
        part.update(first=start, count=mine.size)
        start += mine.size
        order.append(mine.ravel())
    used, renamed = np.unique(np.concatenate(order), return_inverse=True)
    facts.update(points=len(used), corners=start)
    made, holds = made[used], holds[used]
    made[:, :3] = short(made[:, :3], BITS)
    made[:, 3:6] = short(made[:, 3:6], 7)
    made[:, 6:] = short(made[:, 6:], 12)  # where on a skin of 4,096, and colours
    data = made.tobytes() + renamed.ravel().astype("<u4").tobytes()
    for image in facts["images"].values():
        data += _smaller(scene.data, image, skin_size, len(data))
    if moving:
        data += _moves(scene.data, moving, holds, len(data))
        facts["moves"] = moving
    return Scene(facts, data)


def _places(at: Floats, held: Floats, faces: Ints, grain: float) -> tuple[Ints, Ints]:
    """For each point, the point whose place it takes, and a number for that place (its own for one kept whole)."""
    count = len(at)
    # Points in one spot are one place already: they differ in how they face or where on the skin they are.
    # But not where different bones hold them: a foot on a floor only touches it, and must be free to leave.
    same = [np.round(at, 5) + 0.0]
    if held.shape[1]:
        bones = np.ascontiguousarray(held[:, 6:8]).view("<u2")  # four numbers in two words that are no numbers
        same += [np.round(held[:, :3], 5) + 0.0, bones, np.round(held[:, 8:], 4)]
    _, spot = np.unique(np.column_stack(same), axis=0, return_inverse=True)
    spot = spot.ravel()
    spots = int(spot.max()) + 1 if count else 0
    place = np.zeros((spots, 3))
    place[spot] = at
    corners = spot[faces]
    edges = np.concatenate([corners[:, [0, 1]], corners[:, [1, 2]], corners[:, [2, 0]]])
    # A piece is what is joined together. One thinner than the grain folds flat, and is tried again at half the grain.
    piece = _joined(spots, edges)
    of = piece[corners[:, 0]]
    before = np.bincount(of, _areas(place[corners]), spots)
    piece_tris = np.bincount(of, minlength=spots)
    total_area = float(before.sum())
    pmin = np.full((spots, 3), np.inf)
    pmax = np.full((spots, 3), -np.inf)
    np.minimum.at(pmin, piece, place)
    np.maximum.at(pmax, piece, place)
    piece_ext = np.where(np.isfinite(pmin[:, 0]), (pmax - pmin).max(axis=1), 0.0)
    into = np.arange(spots)
    first_moved = into
    left = np.ones(spots, bool)  # by piece: still to be made lighter
    for finer in range(TRIES):
        moved = _lumped(place, edges[left[piece[edges[:, 0]]]], grain / 2**finer)
        if finer == 0:
            first_moved = moved
        after = np.bincount(of, _areas(place[moved[corners]]), spots)
        good = left & (after >= before * KEPT)
        into = np.where(good[piece], moved, into)
        left &= ~good
    speck = left & (piece_ext < grain) & (before < total_area * simplify.SIGNIFICANT) & (piece_tris > 128)
    if speck.any():
        into = np.where(speck[piece], first_moved, into)
        left &= ~speck
    whole = left[piece]
    one = np.zeros(spots, np.int64)
    one[spot] = np.arange(count)  # any of the points in a spot will do for where it is
    where = one[into[spot]]
    return where, np.where(whole[spot], np.arange(count), count + into[spot])


def _lumped(place: NDArray[np.float64], edges: Ints, grain: float) -> Ints:
    """For each spot the one that stands for those it is joined to in its cell of a grid."""
    spots = len(place)
    cell = np.floor(place / grain).astype(np.int64)
    lump = _joined(spots, edges[(cell[edges[:, 0]] == cell[edges[:, 1]]).all(axis=1)])
    # The one nearest the middle, so that what is drawn was there before.
    size = np.maximum(np.bincount(lump, minlength=spots), 1)
    middle = np.column_stack([np.bincount(lump, place[:, i], spots) / size for i in range(3)])
    nearest = np.lexsort((np.linalg.norm(place - middle[lump], axis=1), lump))
    chosen = np.arange(spots)
    lumps, begins = np.unique(lump[nearest], return_index=True)
    chosen[lumps] = nearest[begins]
    return chosen[lump]


def _areas(corners: NDArray[np.float64]) -> NDArray[np.float64]:
    return np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1)


def _joined(count: int, edges: Ints) -> Ints:
    """The lowest-numbered of all that each is joined to, however long the way."""
    root = np.arange(count)
    while True:
        a, b = root[edges[:, 0]], root[edges[:, 1]]
        apart = a != b
        if not apart.any():
            return root
        np.minimum.at(root, np.maximum(a, b)[apart], np.minimum(a, b)[apart])
        while (root[root] != root).any():
            root = root[root]


def _facing(normals: Floats, group: Ints, groups: int) -> Floats:
    out = np.column_stack([np.bincount(group, normals[:, i], groups) for i in range(3)])
    return (out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)).astype("<f4")


def _smaller(data: bytes, image: dict[str, int], longest: int, at: int) -> bytes:
    """A skin made to fit, `image` changed to say where it now is."""
    width, height = image["width"], image["height"]
    skin = Image.frombytes("RGBA", (width, height), data[image["at"] : image["at"] + width * height * 4])
    skin.thumbnail((longest, longest))
    image.update(at=at, width=skin.width, height=skin.height)
    return skin.tobytes()


def _moves(data: bytes, moves: dict[str, Any], held: Floats, at: int) -> bytes:
    """The moves at no more than `LIGHT_RATE` moments a second, `moves` changed to say where they now are."""
    still = np.frombuffer(data, "<f4", moves["bones"] * 12, moves["still"]).reshape(-1, 3, 4)
    grid = Grid.of(held, still.astype(np.float64), BITS)
    out = grid.held(held).tobytes()
    moves.update(held=at, still=at + len(out))
    out += grid.bones(still).tobytes()
    for c in moves["clips"]:
        count = c["frames"]
        every: Floats = np.frombuffer(data, "<f4", count * c["bones"] * 12, c["at"]).reshape(count, -1)
        fewer = min(count, max(2, math.ceil(c["seconds"] * LIGHT_RATE) + 1))
        on = np.arange(fewer, dtype=np.float64) * ((count - 1) / max(fewer - 1, 1))
        before = np.minimum(np.floor(on).astype(np.int64), count - 1)  # the last may come out a hair over
        after = np.minimum(before + 1, count - 1)
        share = (on - before).astype(np.float32)[:, None]
        c.update(at=at + len(out), frames=fewer)
        kept = every[before] + (every[after] - every[before]) * share
        out += grid.bones(kept.reshape(fewer, -1, 3, 4), c["first"]).tobytes()
    return out
