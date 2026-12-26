"""The lamplit look: any model as a hand-painted thing in a dark wooden room, with a warm lamp up on the left, a line of
moonlight down its right side, umber shadows and brush marks. It is the look of a painted adventure game's backdrop, so
models from anywhere can stand in one picture. The same lamp hangs over every view, whichever way the model is turned.

Blender lights the model (`painted_render.py`, in a process of its own, as in `realistic`) and this paints over what it
wrote. A move is painted a frame at a time through one camera, and its brush marks stay where they are on the model.

Needs the `model3d` and `vision` extras, and the path of a Python that has `bpy`."""

import io
import json
import math
import os
import subprocess
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image

from strata_python.model3d import gltf, still
from strata_python.model3d.gltf import Floats

Picture = NDArray[np.float32]
SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "painted_render.py")
VERSION = 1  # in the cached file's name: raise it when the painting changes
SIZE = 1024
DRAWN_AT = 1024  # the size the widths below are for
GREY = np.array([0.30, 0.59, 0.11], np.float32)
SHADE, MIDDLE, LIGHT = ((0.075, 0.05, 0.04), (0.47, 0.33, 0.19), (0.96, 0.84, 0.66))  # umber, ochre, cream
INK = (0.07, 0.045, 0.035)
MOON = (0.36, 0.58, 0.92)


@dataclass(frozen=True)
class Shot:
    """One picture of a model: at rest, or `at` seconds into the move `action`."""

    action: str | None = None
    at: float = 0.0


@dataclass(frozen=True)
class Layers:
    """A shot's picture with what a game needs to light it again: three PNGs of one size that lie over each other."""

    picture: bytes
    facing: bytes  # RGB: which way each point faces, right, up and towards the viewer, from -1 (0) to 1 (255)
    bones: bytes  # greys: 0 where no bone reaches, else the place in `Drawn.bones`, counted from 1


@dataclass(frozen=True)
class Drawn:
    """What `layers` made: the shots in order, and the names of the bones their pictures number."""

    shots: list[Layers]
    bones: list[str]


def draw(
    glb: str,
    python: str,
    size: int = SIZE,
    view: tuple[Floats, Floats, Floats] | None = None,
    shots: Sequence[Shot] = (Shot(),),
    fit: Sequence[Shot] = (),
) -> list[bytes]:
    """The model in the file `glb` as square PNGs on a transparent ground, one for each shot, all framed alike.

    The frame has room for every shot and for those in `fit`, which are not drawn: calls that between them name the same
    shots line up, so a character's moves can be drawn one at a time.

    `view` is `still.camera(yaw, pitch)`'s, by default the standard one. ValueError, saying why, when it cannot be drawn."""
    with tempfile.TemporaryDirectory() as folder:
        _render(folder, glb, python, size, view, shots, fit, bones=False)
        return [paint(*_passes(folder, n)) for n in range(len(shots))]


def layers(
    glb: str,
    python: str,
    size: int = SIZE,
    view: tuple[Floats, Floats, Floats] | None = None,
    shots: Sequence[Shot] = (Shot(),),
    fit: Sequence[Shot] = (),
) -> Drawn:
    """`draw`, with two more pictures of each shot, so a game can light one ear or run stripes round an arm. A model with
    no skeleton has no bones to name, and its pictures of them are all 0. The arguments are `draw`'s."""
    with tempfile.TemporaryDirectory() as folder:
        _render(folder, glb, python, size, view, shots, fit, bones=True)
        made: list[Layers] = []
        for n in range(len(shots)):
            light, facing, distance = _passes(folder, n)
            bone = _read(os.path.join(folder, f"{n}-bone.png"))
            # The edges of the picture are soft and those of the bones are not: each soft point takes a neighbour's.
            numbers = (bone[..., 0] * (bone[..., 3] > 0.5) * 255 + 0.5).astype(np.uint8)
            spread = np.asarray(cv2.dilate(numbers, np.ones((3, 3), np.uint8)))
            numbers = np.where((bone[..., 3] <= 0.5) & (light[..., 3] > 0), spread, numbers)
            turned = facing[..., :3] * (light[..., 3:] > 0)
            made.append(Layers(paint(light, facing, distance), _png(turned), _png(numbers / 255)))
        names: list[str] = []
        if shots:
            with open(os.path.join(folder, "bones.json"), encoding="utf-8") as f:
                names = json.load(f)
        return Drawn(made, names)


def _render(
    folder: str,
    glb: str,
    python: str,
    size: int,
    view: tuple[Floats, Floats, Floats] | None,
    shots: Sequence[Shot],
    fit: Sequence[Shot],
    *,
    bones: bool,
) -> None:
    """Has Blender write each shot's pictures into `folder`."""
    if not python:
        raise ValueError("Painted pictures need Blender: a Python that has bpy.")
    if not shots:
        return
    job = {
        "model": os.path.abspath(glb),
        "rest": _still_copy(glb, folder),
        "folder": folder,
        "size": size,
        "forward": [float(n) for n in (view or still.camera())[2]],
        "margin": still.MARGIN,
        "fov": still.FOV,
        "shots": [{"action": s.action, "at": s.at} for s in shots],
        "fit": [{"action": s.action, "at": s.at} for s in fit],
        "bones": bones,
    }
    path = os.path.join(folder, "job.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(job, f)
    limit = 600 + 120 * len(shots)
    try:
        ran = subprocess.run(  # noqa: S603 - our own script, run by the Python the owner named
            [python, SCRIPT, path], capture_output=True, text=True, timeout=limit, check=False
        )
    except subprocess.TimeoutExpired as late:
        raise ValueError(f"Blender did not draw the pictures within {limit // 60} minutes.") from late
    written = [os.path.join(folder, f"{n}-{'bone' if bones else 'distance'}.png") for n in range(len(shots))]
    if ran.returncode or not all(os.path.isfile(p) for p in written):
        last = (ran.stderr.strip() or ran.stdout.strip() or "no message").splitlines()[-1]
        raise ValueError(f"Blender did not draw the pictures: {last}")


def _still_copy(glb: str, folder: str) -> str | None:
    """The path of the model without its moves, or None when it has none (or is no GLB: Blender says what is wrong)."""
    try:
        with open(glb, "rb") as f:
            doc, binary = gltf.split_glb(f.read())
    except (OSError, ValueError):
        return None
    if not doc.pop("animations", None):
        return None
    path = os.path.join(folder, "rest.glb")
    with open(path, "wb") as f:
        f.write(gltf.join_glb(doc, binary))
    return path


def _passes(folder: str, shot: int) -> tuple[Picture, Picture, Picture]:
    light, facing, distance = (
        _read(os.path.join(folder, f"{shot}-{name}.png")) for name in ("light", "facing", "distance")
    )
    return light, facing, distance


def _read(path: str) -> Picture:
    """A PNG's pixels from 0 to 1, red first, with its alpha. Pillow would cut 16 bits a channel down to 8."""
    pixels = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if pixels is None:
        raise ValueError("Blender wrote a picture that cannot be read.")
    whole = 65535 if pixels.dtype == np.uint16 else 255
    return (np.asarray(cv2.cvtColor(pixels, cv2.COLOR_BGRA2RGBA)) / whole).astype(np.float32)


def paint(light: Picture, facing: Picture, distance: Picture) -> bytes:
    """The PNG painted from one shot's three pictures (RGBA, 0 to 1): the lit model, its normals and its distances."""
    cover = light[..., 3]
    solid = cover > 0.5
    scale = cover.shape[0] / DRAWN_AT
    colour = _dabbed(light[..., :3], cover, max(2, round(4 * scale)))
    colour = _toned(_lamp(colour, solid))
    # How far in from the outline each point is, and which way the nearest outline faces.
    inside = np.asarray(cv2.distanceTransform(solid.astype(np.uint8), cv2.DIST_L2, 5), np.float32)
    line = max(1.2, 3.0 * scale)
    ink = _ink(solid, inside, facing[..., :3] * 2 - 1, distance[..., 0], line, scale)
    cold = np.clip((colour[..., 2] - colour[..., 0]) * 3, 0, 1)  # a line over moonlight stays light
    ink = (ink * 0.88 * (1 - 0.55 * cold))[..., None]
    colour = colour * (1 - ink) + np.array(INK, np.float32) * ink
    rim = _moonlight(inside, solid, line, scale)[..., None]
    colour = colour * (1 - rim) + (colour * 0.35 + np.array(MOON, np.float32) * 0.72) * rim
    return _png(np.dstack([np.where(cover[..., None] > 0, colour, 0), cover]))


def _png(pixels: NDArray[np.floating]) -> bytes:
    out = io.BytesIO()
    Image.fromarray((np.clip(pixels, 0, 1) * 255 + 0.5).astype(np.uint8)).save(out, "PNG")
    return out.getvalue()


def _dabbed(colour: Picture, cover: Picture, reach: int) -> Picture:
    """Each point takes the average of the calmest of eight slices round it (Kuwahara's filter): flat dabs, crisp edges."""
    down, across = np.mgrid[-reach : reach + 1, -reach : reach + 1].astype(np.float32)
    angle, far = np.arctan2(down, across), np.hypot(across, down)
    grey: Picture = colour @ GREY
    # Weighted by cover, so the empty ground's black does not leak in at the edges.
    sums = np.dstack([colour * cover[..., None], cover])
    greys = np.dstack([grey * cover, grey * grey * cover])
    calmest = np.full(cover.shape, np.inf, np.float32)
    out = colour.copy()
    for slice_ in range(8):
        turn = np.abs((angle - slice_ * math.pi / 4 + math.pi) % (2 * math.pi) - math.pi)
        brush = (((turn < math.pi / 7) | (far < 1)) & (far <= reach)) * np.exp(-((far / reach) ** 2))
        kernel = brush.astype(np.float32)
        total = np.asarray(cv2.filter2D(sums, -1, kernel, borderType=cv2.BORDER_CONSTANT))
        spread = np.asarray(cv2.filter2D(greys, -1, kernel, borderType=cv2.BORDER_CONSTANT))
        weight = np.maximum(total[..., 3], 1e-4)
        rough = spread[..., 1] / weight - (spread[..., 0] / weight) ** 2
        better = (rough < calmest) & (cover > 0)
        calmest = np.where(better, rough, calmest)
        out = np.where(better[..., None], total[..., :3] / weight[..., None], out)
    return out


def _lamp(colour: Picture, solid: NDArray[np.bool_]) -> Picture:
    """The lamp's light falls off across the thing, from its top left to its bottom right, and its contrast is raised."""
    if not solid.any():
        return colour
    rows, columns = np.nonzero(solid)
    top, left = int(rows.min()), int(columns.min())
    down: Floats = (np.arange(solid.shape[0], dtype=np.float64) - top) / max(int(rows.max()) - top, 1)
    across: Floats = (np.arange(solid.shape[1], dtype=np.float64) - left) / max(int(columns.max()) - left, 1)
    fall: Floats = (down[:, None] + across[None, :]) / 2
    lit: Floats = np.clip(colour * (1.22 - 0.50 * fall)[..., None], 0, 1)
    return (lit + (lit * lit * (3 - 2 * lit) - lit) * 0.45).astype(np.float32)


def _toned(colour: Picture) -> Picture:
    """Drawn towards the room's own paints: greys to umber, whites to cream. Blues are left, for the moon."""
    grey = (colour @ GREY)[..., None]
    shade, middle, light = (np.array(c, np.float32) for c in (SHADE, MIDDLE, LIGHT))
    dark = shade + (middle - shade) * grey / 0.45
    pale = middle + (light - middle) * np.clip((grey - 0.45) / 0.5, 0, 1)
    share = 0.30 * (1 - np.clip((colour[..., 2:] - colour[..., :1]) * 3, 0, 1))
    rich = grey + (colour - grey) * 1.12
    return np.clip(rich * (1 - share) + np.where(grey < 0.45, dark, pale) * share, 0, 1).astype(np.float32)


def _ink(
    solid: NDArray[np.bool_], inside: Picture, facing: Picture, distance: Picture, line: float, scale: float
) -> Picture:
    """How much ink each point has: the outline, and fainter lines where one part passes in front of another or folds."""
    step = max(1, round(1.5 * scale))
    far = np.where(solid, distance, 1.0)
    jump, fold = np.zeros_like(inside), np.zeros_like(inside)
    for axis in (0, 1):
        before, after = (np.roll(far, s, axis) for s in (step, -step))
        jump = np.maximum(jump, np.abs(before - after))
        fold = np.maximum(fold, np.linalg.norm(np.roll(facing, step, axis) - np.roll(facing, -step, axis), axis=2))
    inner = np.maximum(np.clip((jump - 0.05) / 0.05, 0, 1), 0.55 * np.clip((fold - 0.75) / 0.5, 0, 1))
    inner = np.where(solid & (inside > line), inner, 0).astype(np.float32)
    soft = np.asarray(cv2.GaussianBlur(inner, (0, 0), 0.8 * scale + 0.2))
    outline = np.where(solid, np.clip(1 - (inside - 1) / line, 0, 1), 1)
    return np.maximum(outline, np.clip(soft * 1.3, 0, 1)).astype(np.float32)


def _moonlight(inside: Picture, solid: NDArray[np.bool_], line: float, scale: float) -> Picture:
    """A brushed line just inside the outline wherever the outline faces right."""
    smooth = np.asarray(cv2.GaussianBlur(np.minimum(inside, 12 * scale + 4), (0, 0), 2.2 * scale + 0.3))
    down, across = np.gradient(smooth)
    steep = np.hypot(down, across) + 1e-6
    rightward = np.clip((-0.95 * across / steep - 0.25 * down / steep - 0.35) / 0.4, 0, 1)
    # The same marks every time, so a thing's edge does not flicker from one frame of a move to the next.
    marks = np.random.default_rng(3).standard_normal(inside.shape).astype(np.float32)
    marks = np.asarray(cv2.GaussianBlur(marks, (0, 0), sigmaX=3 * scale + 0.4, sigmaY=7 * scale + 0.5))
    width = 3.2 * scale * np.maximum(1 + 0.35 * marks / (marks.std() or 1), 0.4)
    along = np.clip(1 - np.abs(inside - (line + 3.2 * scale)) / width, 0, 1)
    return (0.85 * rightward * along * solid).astype(np.float32)
