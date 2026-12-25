"""A glTF model as the files Quake 2 loads: a player, a monster, or any animated model.

* **player** (`players/<name>/`): the 198 frames every player model has, plus `weapon.md2` and the icon, without which
  the client shows the default marine instead. The weapon is empty: the model shows no held gun.
* **monster** (`models/monsters/<name>/`): a monster's frame numbers are fixed in the game's code, so to take a stock
  monster's place pass its own `tris.md2` as `like`: its frame names, count, size and skin names are copied, and each
  run of frames is filled from the matching clip. Without it the frames are a plain layout, for a mod's own monster.
* **model** (`models/<name>/`): the plain layout, for anything else.

Unpack over the game folder (`baseq2` or a mod's)."""

# numpy types several functions as partly unknown; every array here is annotated instead.
# pyright: reportUnknownMemberType=false

import io
import re
from dataclasses import dataclass, field
from typing import Literal, get_args

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw

from strata_python.model3d import animation, md2, pcx
from strata_python.model3d.animation import Group
from strata_python.model3d.bake import Sheet, bake
from strata_python.model3d.gltf import Floats, Glb, ModelError

Kind = Literal["model", "player", "monster"]
KINDS: tuple[Kind, ...] = get_args(Kind)

# m_player.h's order: the game asks for these by number.
PLAYER = tuple(
    Group(stem, count)
    for stem, count in (
        ("stand", 40),
        ("run", 6),
        ("attack", 8),
        ("pain1", 4),
        ("pain2", 4),
        ("pain3", 4),
        ("jump", 6),
        ("flip", 12),
        ("salute", 11),
        ("taunt", 17),
        ("wave", 11),
        ("point", 12),
        ("crstnd", 19),
        ("crwalk", 6),
        ("crattak", 9),
        ("crpain", 4),
        ("crdeath", 5),
        ("death1", 6),
        ("death2", 6),
        ("death3", 8),
    )
)
PLAIN = tuple(
    Group(stem, count)
    for stem, count in (("stand", 30), ("walk", 12), ("run", 8), ("attack", 10), ("pain", 6), ("death", 16))
)
PLAYER_HEIGHT, PLAYER_FEET = 56.0, -24.0  # the player's box: z from -24 to +32
UNITS_PER_METRE = 32.0  # a 1.75 m person is the player's 56


@dataclass(frozen=True)
class Request:
    name: str  # the folder the files go in
    kind: Kind = "model"
    skin: str = "skin"
    height: float | None = None  # game units; the default depends on the kind
    palette: bytes | None = None  # 768 bytes, from `pcx.palette_from`
    like: bytes | None = None  # an MD2 whose frames, size and skin names to copy
    clips: dict[str, str] = field(default_factory=dict[str, str])  # action -> clip name


def _skin_name(path: str) -> str:
    """The file name of a reference model's skin. The file came from elsewhere, and this becomes a path written out."""
    name = path.replace("\\", "/").rsplit("/", 1)[-1].rsplit(".", 1)[0]
    if not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]{0,31}", name):
        raise ValueError(f"The model to copy names a skin {path!r}, which cannot be used as a file name.")
    return name


def _to_game(points: Floats) -> Floats:
    """glTF (Y up, front +Z, so its left is +X) to Quake (Z up, front +X, left +Y)."""
    return points[..., [2, 0, 1]]


def _weld(frames: Floats) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Points that are together in every frame become one: (which to keep, each old point's new index). Flat-shaded
    models repeat each corner per face, which would spend the format's 2048 points several times over."""
    together = np.round(frames.transpose(1, 0, 2).reshape(frames.shape[1], -1), 4)
    _, keep, new = np.unique(together, axis=0, return_index=True, return_inverse=True)
    return keep, new.reshape(-1)


def _icon(points: Floats, faces: NDArray[np.int64], sheet: Sheet) -> NDArray[np.uint8]:
    """The 32 x 32 picture the scoreboard shows: the model from the front, far faces first."""
    size = 128
    picture = Image.new("RGB", (size, size))
    draw = ImageDraw.Draw(picture)
    across, up = -points[:, 1], points[:, 2]
    span = max(float(np.ptp(across)), float(np.ptp(up))) or 1.0
    x = (across - (across.max() + across.min()) / 2) / span * size * 0.9 + size / 2
    y = size / 2 - (up - (up.max() + up.min()) / 2) / span * size * 0.9
    for i in np.argsort(points[faces, 0].mean(axis=1), kind="stable"):
        cx, cy = sheet.corners[i].mean(axis=0).astype(int)
        r, g, b = (int(v) for v in sheet.pixels[cy, cx])
        draw.polygon([(float(x[p]), float(y[p])) for p in faces[i]], fill=(r, g, b))
    return np.asarray(picture.resize((32, 32), Image.Resampling.LANCZOS), np.uint8)


def _png(picture: NDArray[np.uint8]) -> bytes:
    out = io.BytesIO()
    Image.fromarray(picture, "RGB").save(out, "PNG")
    return out.getvalue()


def convert(model: Glb, r: Request) -> tuple[dict[str, bytes], list[str]]:
    """The files, by path inside the game folder, and what the person should know about them."""
    if r.kind == "player" and r.like is not None:
        raise ValueError("A player's frames are fixed, so it takes no model to copy.")
    reference = md2.read(r.like) if r.like is not None else None
    height, feet = r.height, PLAYER_FEET
    if reference is not None:
        first = reference.frames[0]
        feet = float(first[:, 2].min())
        height = height or float(first[:, 2].max() - first[:, 2].min())
        groups = animation.groups_of(reference.names)
    else:
        layout = PLAYER if r.kind == "player" else PLAIN
        groups = [(g, g.names()) for g in layout]
    if r.kind == "player":
        height = height or PLAYER_HEIGHT
    names = [n for _, ns in groups for n in ns]
    # Before any pose is made: each is a full copy of the model's points, and `md2.write` would only refuse afterwards.
    if model.triangles > md2.MAX_TRIANGLES:
        raise ModelError(f"An MD2 holds 1 to {md2.MAX_TRIANGLES} triangles; this one would have {model.triangles}.")
    if len(names) > md2.MAX_FRAMES:
        raise ModelError(f"An MD2 holds 1 to {md2.MAX_FRAMES} frames; this one would have {len(names)}.")
    offsets = np.cumsum([0, *(len(s.points) for s in model.surfaces)])
    faces = np.concatenate([s.faces + o for s, o in zip(model.surfaces, offsets, strict=False)])
    drawn, faces = np.unique(faces, return_inverse=True)  # a point no triangle uses must not count towards the size
    faces = faces.reshape(-1, 3)
    frames, used = animation.pose(model, [g for g, _ in groups], r.clips)
    stacked = np.stack(frames)[:, drawn]
    standing = stacked[0]
    size = float(standing[:, 1].max() - standing[:, 1].min())
    if size <= 1e-9:
        raise ModelError("The model is flat, so it cannot be given a height.")
    scale = (height / size) if height else UNITS_PER_METRE
    middle = (standing.max(axis=0) + standing.min(axis=0)) / 2
    middle[1] = standing[:, 1].min()
    game = _to_game((stacked - middle) * scale)
    game[..., 2] += feet

    sheet = bake(model, model.surfaces, height=md2.MAX_SKIN_HEIGHT)
    keep, new = _weld(game)
    game = game[:, keep]
    # glTF's triangles are anticlockwise from outside, an MD2's clockwise.
    order = [0, 2, 1]
    faces = new[faces][:, order]
    st, face_st = np.unique(sheet.corners[:, order].reshape(-1, 2), axis=0, return_inverse=True)

    if r.kind == "player":
        folder, skins = f"players/{r.name}", [r.skin]
    elif r.kind == "monster":
        folder, skins = f"models/monsters/{r.name}", [r.skin, "pain"]
    else:
        folder, skins = f"models/{r.name}", [r.skin]
    if reference is not None and reference.skins:
        skins = [_skin_name(p) for p in reference.skins]
    paths = [f"{folder}/{s}.pcx" for s in skins]
    out = md2.Md2(
        skin_size=(sheet.pixels.shape[1], sheet.pixels.shape[0]),
        skins=tuple(paths),
        st=st,
        faces=faces,
        face_st=face_st.reshape(-1, 3),
        names=tuple(names),
        frames=game,
        normals=np.stack([md2.normal_indices(f, faces) for f in game]),
    )
    files = {f"{folder}/tris.md2": md2.write(out)}
    palette = r.palette or pcx.own_palette(sheet.pixels)
    for i, path in enumerate(paths):
        picture = sheet.pixels
        if i and "pain" in path:  # a hurt monster shows its second skin: the same, bloodied
            picture = (picture * np.array([1.0, 0.55, 0.55])).astype(np.uint8)
        files[path] = pcx.write(pcx.indexed(picture, palette), palette)
        files[path[:-4] + ".png"] = _png(picture)  # to look at or repaint; the game reads the PCX
    if r.kind == "player":
        icon = _icon(game[0], faces, Sheet(sheet.pixels, sheet.corners[:, order]))
        files[f"{folder}/{r.skin}_i.pcx"] = pcx.write(pcx.indexed(icon, palette), palette)
        nothing = md2.Md2(
            skin_size=out.skin_size,
            skins=(paths[0],),
            st=np.zeros((1, 2), np.int64),
            faces=np.zeros((1, 3), np.int64),
            face_st=np.zeros((1, 3), np.int64),
            names=out.names,
            frames=np.zeros((len(names), 1, 3)),
            normals=np.zeros((len(names), 1), np.int64),
        )
        files[f"{folder}/weapon.md2"] = md2.write(nothing)

    notes = [f"{len(names)} frames, {len(keep)} points, {len(faces)} triangles."]
    filled = [f"{a} from {c}" for a, c in used.items() if c]
    moved = [a for a, c in used.items() if not c]
    if filled:
        notes.append("Animated: " + ", ".join(filled) + ".")
    if moved:
        notes.append(f"No clip for {', '.join(moved)}: the model is moved as one piece for these.")
    if r.palette is None:
        notes.append(
            "The skin has its own palette. The original Quake 2 reads skins through the game's palette, so give that "
            "palette (pics/colormap.pcx or the .pak holding it) to get the right colours there."
        )
    return files, notes
