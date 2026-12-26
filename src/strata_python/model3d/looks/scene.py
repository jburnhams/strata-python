"""Models put together and made ready for a look: the points, order, materials and skins as plain arrays. A server's
renderer and a browser draw these same arrays, so neither reads GLB files its own way. Needs the `model3d` extra."""

import io
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from strata_python.model3d import gltf
from strata_python.model3d.gltf import Floats

CREASE = math.cos(math.radians(50))  # a game model's facets are its budget, not its shape: only sharper corners stay
STRIDE = 14  # floats a point: where, facing, skin at, where at rest, colour
SKIN = 2048  # a skin's longest side: finer ones only shimmer, as the looks read them without smaller copies


@dataclass(frozen=True)
class Camera:
    """Where a scene is seen from. The scene is made to fit a ball of radius 1 round the origin."""

    yaw: float = 205  # degrees round, as `still.camera`: 180 is the front
    pitch: float = -8  # degrees up and down: below 0 looks down on it
    away: float = 4.1727  # the ball fills a 30 degree picture from here


@dataclass(frozen=True)
class Thing:
    """A model standing in a scene."""

    glb: bytes
    at: tuple[float, float, float] = (0, 0, 0)  # where its foot's middle goes: right, up, forward
    tall: float | None = None  # how high to make it; as the file has it when None
    turn: float = 0  # degrees round
    clip: str | None = None  # a move to catch it in
    time: float = 0  # seconds into the move
    in_place: bool = False  # stays where its file puts it, for a set built round its own origin


@dataclass(frozen=True)
class Slab:
    """A plain block between two corners: a floor, a table top, a back wall."""

    low: tuple[float, float, float]
    high: tuple[float, float, float]
    colour: tuple[float, float, float]  # linear
    marks: tuple[float, float, float] = (0.5, 0.5, 0.5)  # how close brush marks lie along each way: long for wood


@dataclass(frozen=True)
class Scene:
    """What a look draws. `facts` is plain JSON and `data` the arrays it describes; a browser is sent both."""

    facts: dict[str, Any]
    data: bytes

    @property
    def camera(self) -> Camera:
        return Camera(**self.facts["camera"])

    def json(self) -> str:
        return json.dumps(self.facts, separators=(",", ":"))


@dataclass(frozen=True)
class _Piece:
    corners: Floats  # (m, 3, 3)
    uv: Floats
    rest: Floats
    colours: Floats
    surface: gltf.Surface
    skin: int | None
    clear: bool = False  # some of it can be seen through


def prepare(
    things: Sequence[Thing],
    slabs: Sequence[Slab] = (),
    camera: Camera | None = None,
    *,
    fit: Sequence[Thing] = (),
    fit_slabs: bool = False,
    marks: float = 1.0,
    skin_size: int = SKIN,
) -> Scene:
    """The things and slabs as one scene. The frame fits the things, and the slabs too with `fit_slabs`. Those in `fit` are
    left room for and not drawn: name every moment of a move there and its frames line up. `marks` sets how
    close a look's brush marks lie: below 1 for a scene, whose things are smaller in the picture than one model alone.
    ModelError for a model that cannot be read, ValueError for a move it has not got or a scene of nothing."""
    skins: list[Image.Image] = []
    pieces: list[_Piece] = []
    seen: dict[tuple[bytes, int], int] = {}
    for thing in things:
        pieces += _stand(thing, marks, skin_size, skins, seen)
    framed = len(pieces)
    pieces += [_block(s) for s in slabs]
    fitted = pieces if fit_slabs or not framed else pieces[:framed]
    if not fitted:
        raise ValueError("There is nothing to draw.")
    for thing in fit:
        fitted = [*fitted, *_stand(thing, marks, skin_size, [], {})]
    points = np.vstack([p.corners.reshape(-1, 3) for p in fitted])
    low, high = points.min(axis=0), points.max(axis=0)
    middle = (low + high) / 2
    reach = 1 / max(float(np.linalg.norm(points - middle, axis=1).max()), 1e-9)
    rows: list[NDArray[np.float32]] = []
    parts: list[dict[str, Any]] = []
    first = 0
    for p in pieces:
        one = [(p.corners - middle) * reach, creased(p.corners), p.uv, p.rest, p.colours]
        rows.append(np.concatenate(one, axis=-1).reshape(-1, STRIDE).astype("<f4"))
        parts.append({"first": first, "count": len(rows[-1]), **_material(p.surface, p.clear), "image": p.skin})
        first += len(rows[-1])
    every = np.vstack(rows)
    # Points are matched rounded and kept as they are: rounding them would move edges.
    near = np.ascontiguousarray(np.round(every, 5) + 0.0).view(f"V{STRIDE * 4}").ravel()
    _, at, order = np.unique(near, return_index=True, return_inverse=True)
    data = every[at].tobytes() + order.ravel().astype("<u4").tobytes()
    images: dict[str, dict[str, int]] = {}
    for i, picture in enumerate(skins):
        images[str(i)] = {"at": len(data), "width": picture.width, "height": picture.height}
        data += picture.tobytes()
    seen_from = camera or Camera()
    facts = {
        "points": len(at),
        "corners": first,
        "parts": parts,
        "images": images,
        "low": [float(x) for x in (low - middle) * reach],
        "high": [float(x) for x in (high - middle) * reach],
        "camera": {"yaw": seen_from.yaw, "pitch": seen_from.pitch, "away": seen_from.away},
    }
    return Scene(facts, data)


def _stand(
    t: Thing, marks: float, skin_size: int, skins: list[Image.Image], seen: dict[tuple[bytes, int], int]
) -> list[_Piece]:
    model = gltf.Glb(t.glb)
    rest = model.surfaces
    used = [s.points[np.unique(s.faces)] for s in rest if len(s.faces)]
    if not used:
        raise gltf.ModelError("The model has nothing in it to draw.")
    posed = rest
    if t.clip is not None:
        clips = [name for name, _ in model.clips]
        if t.clip not in clips:
            raise ValueError(f"The model has no move called {t.clip}.")
        posed = model.posed(clips.index(t.clip), t.time)
    points = np.vstack(used)
    low, high = points.min(axis=0), points.max(axis=0)
    own = marks / max(float(np.linalg.norm(points - (low + high) / 2, axis=1).max()), 1e-9)
    size = t.tall / max(float(high[1] - low[1]), 1e-9) if t.tall is not None else 1.0
    c, s_ = math.cos(math.radians(t.turn)), math.sin(math.radians(t.turn))
    turn = np.array([[c, 0, s_], [0, 1, 0], [-s_, 0, c]])
    foot = np.zeros(3) if t.in_place else np.array([(low + high)[0] / 2, low[1], (low + high)[2] / 2])
    made: list[_Piece] = []
    for s, r in zip(posed, rest, strict=True):
        if not len(s.faces):
            continue
        f = s.faces
        skin = None
        if s.texture is not None:
            key = (t.glb, s.texture)
            if key not in seen:
                try:
                    with Image.open(io.BytesIO(model.image(s.texture))) as im:
                        picture = im.convert("RGBA")
                    picture.thumbnail((skin_size, skin_size))
                except (OSError, ValueError, KeyError, IndexError) as e:
                    raise gltf.ModelError("A texture of the model cannot be read.") from e
                skins.append(picture)
                seen[key] = len(skins) - 1
            skin = seen[key]
        made.append(
            _Piece(
                corners=((s.points[f] - foot) * size) @ turn.T + np.array(t.at, float),
                uv=s.uv[f] if s.uv is not None else np.zeros((*f.shape, 2)),
                # Marks are looked up where the paint was at rest, so they stay on a limb that moves.
                rest=r.points[f] * own,
                colours=s.colours[f] if s.colours is not None else np.ones((*f.shape, 3)),
                surface=s,
                skin=skin,
                clear=_clear(s, skins[skin] if skin is not None else None),
            )
        )
    return made


def _block(b: Slab) -> _Piece:
    ends = np.array([b.low, b.high], float)
    faces: list[list[Floats]] = []
    for axis in range(3):
        across, up = (axis + 1) % 3, (axis + 2) % 3
        for end in (0, 1):
            ring: list[Floats] = []
            for u, v in ((0, 0), (1, 0), (1, 1), (0, 1)):
                p = np.zeros(3)
                p[axis], p[across], p[up] = ends[end, axis], ends[u, across], ends[v, up]
                ring.append(p)
            ring = ring if end else ring[::-1]
            faces += [[ring[0], ring[1], ring[2]], [ring[0], ring[2], ring[3]]]
    corners = np.array(faces)
    plain = {"pbrMetallicRoughness": {"metallicFactor": 0, "roughnessFactor": 0.85}}
    surface = gltf.Surface(corners[:0, 0], np.zeros((0, 3), np.int64), None, None, (*b.colour, 1), None, False)
    surface = replace(surface, material=plain)
    return _Piece(
        corners, np.zeros((*corners.shape[:2], 2)), corners * np.array(b.marks), np.ones_like(corners), surface, None
    )


def _mixed(low: float, high: float, size: int, wrap: int) -> NDArray[np.int64]:
    """The points of one side of a skin that are read for places from `low` to `high`. A place between two points is a mix
    of both, so the ones just outside count too: round the other side of a skin that repeats."""
    at = np.arange(math.floor(low * size - 0.5), math.floor(high * size - 0.5) + 2)
    return at % size if wrap == gltf.REPEAT else np.clip(at, 0, size - 1)


def _clear(s: gltf.Surface, skin: Image.Image | None) -> bool:
    """Whether a surface marked BLEND really is clear anywhere. Many packs mark everything BLEND, and what is drawn as glass
    casts no shadow and has no dark corners, so the part of the skin it uses is looked at too."""
    if s.material.get("alphaMode") != "BLEND":
        return False
    if s.base[3] < 0.95:
        return True
    if skin is None or s.uv is None:
        return False
    used = s.uv[np.unique(s.faces)]
    low, high = used.min(axis=0), used.max(axis=0)
    if low.min() < 0 or high.max() > 1:  # it repeats, so any of it may be used
        low, high = np.zeros(2), np.ones(2)
    columns, rows = (_mixed(low[i], high[i], skin.size[i], s.wrap[i]) for i in (0, 1))
    least = np.asarray(skin.getchannel("A"))[np.ix_(rows, columns)].min()
    return float(least) * s.base[3] < 0.95 * 255


def _material(s: gltf.Surface, clear: bool) -> dict[str, Any]:
    m = s.material
    pbr, more = m.get("pbrMetallicRoughness", {}), m.get("extensions", {})
    through = float(more.get("KHR_materials_transmission", {}).get("transmissionFactor", 0))
    strength = more.get("KHR_materials_emissive_strength", {}).get("emissiveStrength", 1)
    mode = m.get("alphaMode", "OPAQUE")
    # A glow that comes from a picture is left out: the looks read one picture a part, the colour.
    glow = [0, 0, 0] if "emissiveTexture" in m else [e * strength for e in m.get("emissiveFactor", [0, 0, 0])]
    return {
        "colour": list(s.base),
        "glow": glow,
        "metal": pbr.get("metallicFactor", 1),
        "rough": pbr.get("roughnessFactor", 1),
        "transmission": through,
        "cutoff": m.get("alphaCutoff", 0.5) if mode == "MASK" else -1 if clear else 0,
        "glass": through > 0.05 or clear,
        "both": s.double_sided,
        "wrap": list(s.wrap),
    }


def creased(corners: Floats, limit: float = CREASE) -> Floats:
    """Which way each corner of the triangles (m, 3, 3) faces: smoothed over the ones it meets, but not over a crease."""
    faces = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    faces /= np.maximum(np.linalg.norm(faces, axis=1, keepdims=True), 1e-20)
    points = corners.reshape(-1, 3)
    # From its own corner: how far off it stands must not blur which points are one.
    points = points - points.min(axis=0)
    grid = max(float(points.max()) * 1e-5, 1e-20)
    _, who = np.unique(np.round(points / grid).astype(np.int64), axis=0, return_inverse=True)
    who = who.ravel()
    owner = np.repeat(np.arange(len(corners)), 3)
    order = np.argsort(who, kind="stable")
    counts = np.bincount(who)
    out = np.zeros((len(who), 3))
    # Corners that share a point with the same number of others are worked out together.
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    for size in np.unique(counts):
        group = order[starts[counts == size][:, None] + np.arange(size)]
        for some in np.array_split(group, min(len(group), 1 + len(group) * int(size) ** 2 // 4_000_000)):
            f = faces[owner[some]]
            # A few corners of each at a time, when it is one point that thousands share: the middle of a fan.
            wide = max(1, 4_000_000 // (len(some) * int(size)))
            for i in range(0, int(size), wide):
                near = (np.einsum("gik,gjk->gij", f[:, i : i + wide], f) > limit).astype(float)
                out[some[:, i : i + wide]] = near @ f
    return (out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-20)).reshape(-1, 3, 3)
