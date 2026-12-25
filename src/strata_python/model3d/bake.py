"""Every triangle's colour as one picture, for a format that allows a model one texture and nothing else.

A glTF model may have several materials, each a colour, a texture, a colour per point or all three. Rather than
special-case them, each triangle is given its own cell of a sheet and painted by sampling its own material. The cost is
detail: a large triangle of a detailed texture gets no more pixels than a small one, which suits low-polygon models."""

# numpy types several functions as partly unknown; every array here is annotated instead.
# pyright: reportUnknownMemberType=false

import io
import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from strata_python.model3d.gltf import CLAMP, MIRRORED, Floats, Glb, ModelError, Surface

LARGEST_CELL = 32  # pixels a side: past this a flat-shaded triangle gains nothing


@dataclass(frozen=True)
class Sheet:
    pixels: NDArray[np.uint8]  # (height, width, 3), sRGB
    corners: NDArray[np.int64]  # (faces, 3, 2): each corner's x and y in pixels, in the surfaces' face order


def _linear(srgb: Floats) -> Floats:
    return np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)


def _srgb(linear: Floats) -> NDArray[np.uint8]:
    c = np.clip(linear, 0, 1)
    return (np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055) * 255 + 0.5).astype(np.uint8)


def _layout(faces: int, width: int, height: int) -> tuple[int, int]:
    """(cell side, cells across) for the largest cell that fits them all."""
    for cell in range(LARGEST_CELL, 3, -1):
        if (width // cell) * (height // cell) >= faces:
            across = min(width // cell, max(1, math.ceil(math.sqrt(faces))))
            if math.ceil(faces / across) * cell > height:
                across = width // cell
            return cell, across
    raise ModelError(f"The model has {faces} triangles, too many to paint on a {width} x {height} skin.")


def _texels(coords: Floats, size: int, wrap: int) -> NDArray[np.int64]:
    """Which pixel each texture coordinate falls on along one side."""
    if wrap == CLAMP:
        coords = np.clip(coords, 0, 1)
    elif wrap == MIRRORED:
        coords = 1 - np.abs(np.mod(coords, 2) - 1)
    at = np.floor(coords * size).astype(np.int64)
    return np.minimum(at, size - 1) if wrap in (CLAMP, MIRRORED) else at % size


def bake(model: Glb, surfaces: list[Surface], width: int = 512, height: int = 480) -> Sheet:
    """The sheet for `surfaces` (normally `model.surfaces`), no larger than `width` x `height`."""
    total = sum(len(s.faces) for s in surfaces)
    cell, across = _layout(total, width, height)
    wide = (across * cell + 3) // 4 * 4
    high = (math.ceil(total / across) * cell + 3) // 4 * 4
    pixels = np.zeros((high, wide, 3), np.uint8)
    corners = np.zeros((total, 3, 2), np.int64)
    # The cell's own triangle: its top left half, a pixel in from the edges so filtering does not reach a neighbour.
    inner = max(cell - 2, 1)
    local = np.array([[1, 1], [1 + inner, 1], [1, 1 + inner]], np.int64)
    centre = np.arange(cell, dtype=np.float64) + 0.5
    u = np.clip((centre[None, :] - 1) / inner, 0, 1) * np.ones((cell, 1))
    v = np.clip((centre[:, None] - 1) / inner, 0, 1) * np.ones((1, cell))
    over = np.maximum(u + v, 1)  # beyond the slanted edge: take the colour on it
    u, v = u / over, v / over
    weights = np.stack([1 - u - v, u, v], axis=2).reshape(-1, 3)
    textures: dict[int, Floats] = {}
    at = 0
    for s in surfaces:
        if s.texture is not None and s.texture not in textures:
            try:
                with Image.open(io.BytesIO(model.image(s.texture))) as im:
                    textures[s.texture] = _linear(np.asarray(im.convert("RGB"), np.float64) / 255)
            except (OSError, ValueError, KeyError, IndexError) as e:
                raise ModelError("A texture of the model cannot be read.") from e
        for face in s.faces:
            colour = np.tile(np.array(s.base[:3], np.float64), (len(weights), 1))
            if s.texture is not None and s.uv is not None:
                texture = textures[s.texture]
                uv = weights @ s.uv[face]
                th, tw = texture.shape[:2]
                colour *= texture[_texels(uv[:, 1], th, s.wrap[1]), _texels(uv[:, 0], tw, s.wrap[0])]
            if s.colours is not None:
                colour *= weights @ s.colours[face]
            x, y = (at % across) * cell, (at // across) * cell
            pixels[y : y + cell, x : x + cell] = _srgb(colour).reshape(cell, cell, 3)
            corners[at] = local + np.array([x, y])
            at += 1
    return Sheet(pixels, corners)
