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
from strata_python.model3d.slim import short

CREASE = math.cos(math.radians(50))  # a game model's facets are its budget, not its shape: only sharper corners stay
STRIDE = 14  # floats a point: where, facing, skin at, where at rest, colour
HELD = 12  # words a point that moves: where it is held, facing, its four bones in two, how hard each pulls
RATE = 30  # moments a second a move is looked at: between two of them its bones are mixed
RATES = (6, 8, 10, 12, 15, 20)  # and the fewer it is kept at, when that moves no point by more than NEAR
NEAR = 1 / 1500  # of the scene, which fills a ball of radius 1: a third of a point of a picture 1,000 across
FINE = 15  # bits a place is kept to: a sixtieth of a point of that picture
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

    @property
    def moves(self) -> tuple[str, ...]:
        """The moves it can be drawn in, when it was made with them."""
        return tuple(dict.fromkeys(c["name"] for c in self.facts.get("moves", {}).get("clips", [])))

    def json(self) -> str:
        return json.dumps(self.facts, separators=(",", ":"))

    def bones(self, move: str, time: float) -> NDArray[np.float32]:
        """Where every bone is `time` seconds into a move, going round: (bones, 3, 4), rows first. Everything that has a
        move of that name makes it, and the rest stand as they are. ValueError for a move nothing here has."""
        if move not in self.moves:
            raise ValueError(f"Nothing here has a move called {move}.")
        facts = self.facts["moves"]
        out = np.frombuffer(self.data, "<f4", facts["bones"] * 12, facts["still"]).reshape(-1, 3, 4).copy()
        for c in facts["clips"]:
            if c["name"] != move:
                continue
            every = np.frombuffer(self.data, "<f4", c["frames"] * c["bones"] * 12, c["at"]).reshape(
                -1, c["bones"], 3, 4
            )
            on = time % c["seconds"] / c["seconds"] * (c["frames"] - 1) if c["seconds"] > 0 else 0.0
            before = min(int(on), c["frames"] - 1)
            after = min(before + 1, c["frames"] - 1)
            mixed = every[before] + (every[after] - every[before]) * np.float32(on - before)
            out[c["first"] : c["first"] + c["bones"]] = mixed
        return out


@dataclass(frozen=True)
class _Piece:
    corners: Floats  # (m, 3, 3)
    uv: Floats
    rest: Floats
    colours: Floats
    surface: gltf.Surface
    skin: int | None
    clear: bool = False  # some of it can be seen through
    held: tuple[Floats, NDArray[np.int64], Floats] | None = None  # `gltf.Held` a corner, when it can move


@dataclass(frozen=True)
class _Mover:
    """A thing's bones: how it stands, and in each of its moves."""

    place: Floats  # (4, 4) from the file's space to the scene's, before it is fitted
    still: Floats  # (bones, 4, 4)
    clips: list[tuple[str, float, Floats]]  # name, seconds, (frames, bones, 4, 4)


def prepare(
    things: Sequence[Thing],
    slabs: Sequence[Slab] = (),
    camera: Camera | None = None,
    *,
    fit: Sequence[Thing] = (),
    fit_slabs: bool = False,
    marks: float = 1.0,
    skin_size: int = SKIN,
    moves: bool | Sequence[str] = False,
) -> Scene:
    """The things and slabs as one scene. The frame fits the things, and the slabs too with `fit_slabs`. Those in `fit` are
    left room for and not drawn: name every moment of a move there and its frames line up. `marks` sets how
    close a look's brush marks lie: below 1 for a scene, whose things are smaller in the picture than one model alone.
    `moves` keeps the things' moves too, all or those named, to be played in any look: `Renderer.draw(move=...)`, or a
    browser. The frame is fitted to how they stand, so name a move's moments in `fit` when it goes far.
    ModelError for a model that cannot be read, ValueError for a move it has not got or a scene of nothing."""
    skins: list[Image.Image] = []
    pieces: list[_Piece] = []
    seen: dict[tuple[bytes, int], int] = {}
    movers: list[_Mover] = []
    for thing in things:
        pieces += _stand(thing, marks, skin_size, skins, seen, movers if moves else None, moves)
    if not isinstance(moves, bool):
        for name in moves:
            if not any(name == c[0] for m in movers for c in m.clips):
                raise ValueError(f"Nothing here has a move called {name}.")
    moving = any(m.clips for m in movers)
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
        at, faces = (p.corners - middle) * reach, creased(p.corners)
        row = np.concatenate([at, faces, p.uv, p.rest, p.colours], axis=-1).reshape(-1, STRIDE).astype("<f4")
        rows.append(np.hstack([row, _held(p, at, faces)]) if moving else row)
        parts.append({"first": first, "count": len(rows[-1]), **_material(p.surface, p.clear), "image": p.skin})
        first += len(rows[-1])
    every = np.vstack(rows)
    # Points are matched rounded, and kept finer than that: no edge moves by what can be seen.
    near = every.copy()
    near[:, : STRIDE + 6] = np.round(every[:, : STRIDE + 6], 5) + 0.0  # not which bones hold it: that is no number
    near = near.view(f"V{every.shape[1] * 4}").ravel()
    _, at, order = np.unique(near, return_index=True, return_inverse=True)
    kept = every[at]
    kept[:, :3], kept[:, 3:6] = short(kept[:, :3], FINE), short(kept[:, 3:6], 10)
    kept[:, 6:STRIDE] = short(kept[:, 6:STRIDE], 14)
    data = kept[:, :STRIDE].tobytes() + order.ravel().astype("<u4").tobytes()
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
    if moving:
        fitted_by = np.diag([reach, reach, reach, 1.0])
        fitted_by[:3, 3] = -middle * reach
        facts["moves"], more = _moves(movers, fitted_by, kept[:, STRIDE:], len(data))
        data += more
    return Scene(facts, data)


def _held(p: _Piece, at: Floats, faces: Floats) -> NDArray[np.float32]:
    """Each corner's HELD words. What nothing moves hangs from bone 0, which stays put, where it is drawn."""
    corners = at.size // 3
    held, which, weights = p.held or (at, np.zeros((corners, 4), np.int64), np.tile([1.0, 0, 0, 0], (corners, 1)))
    faces = creased(held) if p.held else faces
    packed = which.reshape(-1, 4).astype("<u2").view("<f4")
    # Made small first: two bones in one word are not a number, and must not be turned into another kind of one.
    words = (held.reshape(-1, 3).astype("<f4"), faces.reshape(-1, 3).astype("<f4"), packed, weights.reshape(-1, 4))
    return np.hstack([w.astype("<f4", copy=False) for w in words])


def _moves(
    movers: Sequence[_Mover], fitted: Floats, held: NDArray[np.float32], at: int
) -> tuple[dict[str, Any], bytes]:
    """The facts of the moves and their arrays, which go in the data from `at`. A bone is the top three rows of its matrix."""

    still = np.concatenate([np.eye(4)[None], *(fitted @ m.place @ m.still for m in movers)])[:, :3]
    boxes = _boxes(held, len(still))
    grid = Grid.of(held, still, FINE)
    data = grid.held(held).tobytes()
    begins = len(data)
    data += grid.bones(still).tobytes()
    facts: dict[str, Any] = {"held": at, "still": at + begins, "bones": len(still), "clips": []}
    first = 1
    for i, m in enumerate(movers):
        for name, seconds, every in m.clips:
            frames = _fewer(fitted @ m.place @ every, seconds, boxes[first : first + len(m.still)])
            clip = {"name": name, "thing": i, "seconds": seconds, "frames": len(frames), "at": at + len(data)}
            facts["clips"].append({**clip, "first": first, "bones": len(m.still)})
            data += grid.bones(frames[..., :3, :], first).tobytes()
        first += len(m.still)
    if first > 65535:
        raise ValueError("The things here have too many bones to move together.")
    return facts, data


@dataclass(frozen=True)
class Grid:
    """How many bits after the point the numbers of moving points are kept to, bone by bone. A model may be in millimetres
    or lie far from its own middle, so what a bit is worth is told by where it puts a point in the scene."""

    rest: NDArray[np.int64]  # of where a point it holds rests
    turn: NDArray[np.int64]  # of its matrix's first three columns
    place: int  # of the last one

    @staticmethod
    def of(held: NDArray[np.float32], still: Floats, bits: int) -> "Grid":
        """For the held points and the bones (bones, 3, 4), to 1/2**bits of the scene."""

        def log(x: Floats) -> NDArray[np.int64]:
            return np.ceil(np.log2(np.maximum(x, 1e-12))).astype(np.int64)

        size = np.linalg.norm(still[:, :, :3], axis=(1, 2))
        far = np.abs(_boxes(held, len(still))[..., :3]).max(axis=(1, 2))
        # The turn also says which way a point faces, which wants ten bits however near its bone the point lies.
        return Grid(bits + log(size), np.maximum(bits + log(far), 11 - log(size)), bits)

    def held(self, held: NDArray[np.float32]) -> NDArray[np.float32]:
        """The held points with where they rest and how they face said shortly; which bones, and how hard, as they are."""
        out = held.copy()
        first = np.ascontiguousarray(held[:, 6:8]).view("<u2").reshape(-1, 4)[:, 0]
        out[:, :3] = short(held[:, :3], self.rest[first][:, None])
        out[:, 3:6] = short(held[:, 3:6], min(10, self.place - 6))
        return out

    def bones(self, frames: NDArray[Any], first: int = 0) -> NDArray[np.float32]:
        """Matrices (..., bones, 3, 4) of the bones from `first` on."""
        turn = short(frames[..., :3], self.turn[first : first + frames.shape[-3]][:, None, None])
        return np.concatenate([turn, short(frames[..., 3:], self.place)], axis=-1)


def _boxes(held: NDArray[np.float32], bones: int) -> Floats:
    """The corners (bones, 8, 4) of the box round what each bone holds, where it is held."""
    which = np.ascontiguousarray(held[:, 6:8]).view("<u2").reshape(-1, 4).astype(np.int64)
    low, high = np.full((bones, 3), np.inf), np.full((bones, 3), -np.inf)
    for i in range(4):
        pulled = held[:, 8 + i] > 0
        np.minimum.at(low, which[pulled, i], held[pulled, :3])
        np.maximum.at(high, which[pulled, i], held[pulled, :3])
    low, high = np.where(low <= high, low, 0), np.where(low <= high, high, 0)
    ends = np.stack([low, high])
    corners = [
        np.stack([ends[x, :, 0], ends[y, :, 1], ends[z, :, 2]], axis=-1) for x in (0, 1) for y in (0, 1) for z in (0, 1)
    ]
    return np.concatenate([np.stack(corners, axis=1), np.ones((bones, 8, 1))], axis=-1)


def _fewer(every: Floats, seconds: float, boxes: Floats) -> Floats:
    """The fewest of `RATES`' moments that leave everything the bones hold within `NEAR` of where it was."""
    count = len(every)
    for rate in RATES:
        frames = max(2, math.ceil(seconds * rate) + 1)
        if frames >= count:
            break
        kept = _between(every, np.linspace(0, count - 1, frames))
        off = _between(kept, np.linspace(0, frames - 1, count)) - every
        moved = np.einsum("tbij,bcj->tbci", off[..., :3, :], boxes)
        if float((moved**2).sum(axis=-1).max(initial=0)) <= NEAR**2:
            return kept
    return every


def _between(every: Floats, on: Floats) -> Floats:
    """The bones at each place `on` counts to among the moments, mixed as whatever plays them mixes them."""
    before = np.minimum(np.floor(on).astype(np.int64), len(every) - 1)
    after = np.minimum(before + 1, len(every) - 1)
    share = (on - before).reshape(-1, *([1] * (every.ndim - 1)))
    return every[before] + (every[after] - every[before]) * share


def _stand(
    t: Thing,
    marks: float,
    skin_size: int,
    skins: list[Image.Image],
    seen: dict[tuple[bytes, int], int],
    movers: list[_Mover] | None = None,
    moves: bool | Sequence[str] = False,
) -> list[_Piece]:
    model = gltf.Glb(t.glb)
    rest = model.surfaces
    used = [s.points[np.unique(s.faces)] for s in rest if len(s.faces)]
    if not used:
        raise gltf.ModelError("The model has nothing in it to draw.")
    posed, clip = rest, None
    if t.clip is not None:
        clips = [name for name, _ in model.clips]
        if t.clip not in clips:
            raise ValueError(f"The model has no move called {t.clip}.")
        clip = clips.index(t.clip)
        posed = model.posed(clip, t.time)
    points = np.vstack(used)
    low, high = points.min(axis=0), points.max(axis=0)
    own = marks / max(float(np.linalg.norm(points - (low + high) / 2, axis=1).max()), 1e-9)
    size = t.tall / max(float(high[1] - low[1]), 1e-9) if t.tall is not None else 1.0
    c, s_ = math.cos(math.radians(t.turn)), math.sin(math.radians(t.turn))
    turn = np.array([[c, 0, s_], [0, 1, 0], [-s_, 0, c]])
    foot = np.zeros(3) if t.in_place else np.array([(low + high)[0] / 2, low[1], (low + high)[2] / 2])
    held: list[gltf.Held] | None = None
    first = 0
    if movers is not None:
        held = model.held()
        first = 1 + sum(len(m.still) for m in movers)
        place = np.eye(4)
        place[:3, :3] = turn * size
        place[:3, 3] = np.array(t.at, float) - turn @ foot * size
        movers.append(_Mover(place, model.bones(clip, [t.time])[0], _clips(model, moves)))
    made: list[_Piece] = []
    for i, (s, r) in enumerate(zip(posed, rest, strict=True)):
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
                held=(held[i].points[f], held[i].bones[f] + first, held[i].weights[f]) if held else None,
            )
        )
    return made


def _clips(model: gltf.Glb, moves: bool | Sequence[str]) -> list[tuple[str, float, Floats]]:
    out: dict[str, tuple[str, float, Floats]] = {}
    for i, (name, seconds) in enumerate(model.clips):
        if name in out or not (moves is True or (moves and name in moves)):
            continue
        frames = max(2, math.ceil(seconds * RATE) + 1) if seconds > 0 else 1
        out[name] = (name, seconds, model.bones(i, [float(x) for x in np.linspace(0, seconds, frames)]))
    return list(out.values())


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
