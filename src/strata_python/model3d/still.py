"""A still of a model, drawn in numpy: a few hundred triangles at a couple of hundred pixels needs no GPU, no browser
and no Blender, so a fresh checkout has pictures the moment a pack is imported, on every platform CI runs.

Three looks, the same as strata-react's `ModelViewer`: `standard` (a sky-and-sun light from its opening view, so the
still a viewer shows while it loads does not jump), `toon` (the same view in flat tones with an ink outline) and `flat`
(no light and no perspective, the paint inside an ink outline, seen square on). The fourth, `realistic`, is Blender's
(`realistic.py`).

The background is transparent: a picture of an object shows just the object."""

# numpy types several functions (`where`, `stack`, `norm`) as partly unknown; every array here is annotated instead.
# pyright: reportUnknownMemberType=false

import io
import math
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from strata_python.model3d.gltf import Floats, Glb, Json, Surface, texture_source

Look = Literal["realistic", "standard", "toon", "flat"]
Drawn = Literal["standard", "toon", "flat"]  # the looks drawn here

VERSION = 3  # in the cached file's name: raise it when the drawing changes, and old stills are left behind
SIZE = 320
SMOOTH = 2  # drawn this many times larger, then reduced: the cheapest anti-aliasing there is
FOV = 30.0  # degrees; ModelViewer's
YAW, PITCH = 150.0, -20.0  # ModelViewer's opening camera: from the front, a little to the side and above
MARGIN = 1.08
INK = (28 / 255, 23 / 255, 20 / 255)
CREASE = 1.1  # how far apart two neighbours' unit normals are before a line is drawn between them (about 67 degrees)
STEP = 0.03  # and how big a jump in distance, as a share of the model's radius


def camera(yaw: float = YAW, pitch: float = PITCH) -> tuple[Floats, Floats, Floats]:
    """The camera's right, up and forward, in the model's axes; by default the standard view's."""
    y, p = math.radians(yaw), math.radians(pitch)
    forward = np.array([-math.cos(p) * math.sin(y), math.sin(p), math.cos(p) * math.cos(y)])
    right = np.array([-math.cos(y), 0.0, -math.sin(y)])
    return right, np.cross(right, forward), forward


def _linear(srgb: Floats) -> Floats:
    return np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)


def _srgb(linear: Floats) -> Floats:
    c = np.clip(linear, 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


def _texture(model: Glb, index: int) -> Floats:
    with Image.open(io.BytesIO(model.image(index))) as im:
        pixels = np.asarray(im.convert("RGBA"), dtype=np.float64) / 255
    pixels[..., :3] = _linear(pixels[..., :3])
    return pixels


def _sun() -> Floats:
    sun = np.array([0.35, 0.8, 0.5])
    return sun / np.linalg.norm(sun)


def _tones(normals: Floats) -> Floats:
    """Three steps in place of a smooth light."""
    lit = normals @ _sun()
    return np.where(lit > 0.33, 0.9, np.where(lit > -0.33, 0.62, 0.45))


def _light(normals: Floats) -> Floats:
    """How bright each face is: sky from above, a sun over the viewer's shoulder. No face is
    ever black, and white facing the sun is 0.9 (243 of 255), as in `ModelViewer`, so colours look as painted."""
    return 0.38 + 0.08 * normals[:, 1] + 0.55 * np.clip(normals @ _sun(), 0, None)


def _metal(model: Glb, material: Json, maps: dict[int, tuple[float, float]]) -> tuple[float, float]:
    """How much of a material is metal, and how rough. A map is taken as one figure, its mean: a still is small.
    Only a material that says so is metal: the format's default of 1 would turn every plain painted thing to chrome."""
    pbr: Json = material.get("pbrMetallicRoughness", {})
    slot: Json | None = pbr.get("metallicRoughnessTexture")
    if slot is None:
        return float(pbr.get("metallicFactor", 0)), float(pbr.get("roughnessFactor", 1))
    source = texture_source(model.doc["textures"][slot["index"]])
    if source is None:
        return 0.0, 1.0
    if source not in maps:  # many surfaces share one material
        with Image.open(io.BytesIO(model.image(source))) as im:
            _, green, blue = (np.asarray(im.convert("RGB"), dtype=np.float64) / 255).mean(axis=(0, 1))
        maps[source] = (float(blue), float(green))
    metal, rough = maps[source]
    return float(metal * pbr.get("metallicFactor", 1)), float(rough * pbr.get("roughnessFactor", 1))


def _reflected(rays: Floats, normal: Floats, rough: float) -> Floats:
    """What a metal shows along each line of sight: a studio of bright sky, darker floor and one long strip light.
    Lit evenly, a metal is indistinguishable from grey paint; the strip is what reads as a shine. Rougher spreads it."""
    rays = rays / np.linalg.norm(rays, axis=1)[:, None]
    back: Floats = rays - 2 * (rays @ normal)[:, None] * normal
    up: Floats = back[:, 1]
    sky = 0.45 + 0.55 * np.clip(up * 0.8 + 0.4, 0, 1)
    width = 0.06 + 0.25 * rough
    # The camera looks down, so an upright face reflects the floor: the low strip is what crosses it, tilted so that
    # it lies across the face and is not taken for a horizon.
    low: Floats = np.exp(-(((up + 0.3 + 0.35 * back[:, 0]) / width) ** 2))
    high: Floats = np.exp(-(((up - 0.55) / (2 * width)) ** 2))
    return sky + (1 - rough) * (0.9 * low + 0.5 * high)


def _relief(model: Glb, material: Json, maps: dict[int, Floats]) -> Floats | None:
    """The material's normal map as directions, if it has one laid out as its colour is: what gives grain and mortar
    their depth."""
    slot: Json | None = material.get("normalTexture")
    if slot is None:
        return None
    colour: Json | None = material.get("pbrMetallicRoughness", {}).get("baseColorTexture")
    if colour and colour.get("texCoord", 0) != slot.get("texCoord", 0):  # only the colour's places are read
        return None
    source = texture_source(model.doc["textures"][slot["index"]])
    if source is None:
        return None
    if source not in maps:
        with Image.open(io.BytesIO(model.image(source))) as im:
            bent = np.asarray(im.convert("RGB"), dtype=np.float64) / 127.5 - 1
        bent[..., :2] *= slot.get("scale", 1.0)
        maps[source] = bent
    return maps[source]


def _bent(normals: Floats, corners: Floats, uv: Floats, relief: Floats, at: Floats) -> Floats:
    """Where a triangle's surface faces at each of the places `at` in its texture. The map's x runs with `u` and its y
    against `v` (glTF's up), so those two directions are found from how the corners lie in space and in the texture."""
    edges = corners[1:] - corners[0]
    steps = uv[1:] - uv[0]
    area = steps[0, 0] * steps[1, 1] - steps[1, 0] * steps[0, 1]
    if abs(area) < 1e-12:  # no direction to lay the map along
        return np.tile(normals, (len(at), 1))
    along = (edges[0] * steps[1, 1] - edges[1] * steps[0, 1]) / area
    down = (edges[1] * steps[0, 0] - edges[0] * steps[1, 0]) / area
    frame = np.stack([v - normals * (v @ normals) for v in (along, -down)] + [normals])
    frame /= np.maximum(np.linalg.norm(frame, axis=1), 1e-12)[:, None]
    high, wide = relief.shape[:2]
    bent = relief[np.floor(at[:, 1] * high).astype(int) % high, np.floor(at[:, 0] * wide).astype(int) % wide] @ frame
    return bent / np.maximum(np.linalg.norm(bent, axis=1), 1e-12)[:, None]


def _bounds_frame(model: Glb) -> tuple[Floats, float]:
    """The model's bounding-box centre and bounding-sphere radius from its drawn vertices."""
    everything = np.concatenate([s.points[s.faces].reshape(-1, 3) for s in model.surfaces if len(s.faces)])
    middle = (everything.min(axis=0) + everything.max(axis=0)) / 2
    radius = float(np.linalg.norm(everything - middle, axis=1).max()) or 1.0
    return middle, radius


def _scene(
    model: Glb,
    look: Drawn,
    view: tuple[Floats, Floats, Floats] | None,
    frame: tuple[Floats, float] | None = None,
) -> tuple[Floats, float, tuple[Floats, Floats, Floats]]:
    """The model's middle, how far it reaches from there, and the camera's axes: the same for every way of drawing it."""
    middle, radius = frame if frame is not None else _bounds_frame(model)
    if look == "flat":
        # A drawing is seen square on, from whichever side shows more of the thing, as the viewer turns it.
        everything = np.concatenate([s.points[s.faces].reshape(-1, 3) for s in model.surfaces if len(s.faces)])
        extent = np.ptp(everything, axis=0)
        return middle, radius, camera(90.0 if extent[2] > extent[0] * 1.2 else 180.0, 0.0)
    return middle, radius, view or camera()


def draw(
    model: Glb,
    size: int = SIZE,
    look: Drawn = "standard",
    view: tuple[Floats, Floats, Floats] | None = None,
    frame: tuple[Floats, float] | None = None,
) -> bytes:
    """The model as a square PNG on a transparent ground; `view` (`camera`'s) and `frame` (`(middle, radius)`) override
    the standard camera and auto-framing."""
    middle, radius, (right, up, forward) = _scene(model, look, view, frame)
    flat = look == "flat"
    distance = MARGIN * radius / math.sin(math.radians(FOV) / 2)
    side = size * SMOOTH
    scale = side / 2 / math.tan(math.radians(FOV) / 2)
    depth = np.zeros((side, side))  # one over the distance: 0 is infinitely far, larger is nearer
    picture = np.zeros((side, side, 4))
    facing = np.zeros((side, side, 3))  # the surface each pixel shows, by its normal: what the ink follows
    textures: dict[int, Floats] = {}
    maps: dict[int, tuple[float, float]] = {}
    reliefs: dict[int, Floats] = {}
    for s in model.surfaces:
        if s.texture is not None and s.texture not in textures:
            textures[s.texture] = _texture(model, s.texture)
        seen = s.points - middle
        z = seen @ forward + distance
        over = np.full_like(z, distance) if flat else z  # no perspective: everything as far as the middle
        screen = np.stack([side / 2 + scale * (seen @ right) / over, side / 2 - scale * (seen @ up) / over], axis=1)
        texture = textures[s.texture] if s.texture is not None else None
        metal = _metal(model, s.material, maps) if look == "standard" else (0.0, 1.0)
        relief = _relief(model, s.material, reliefs) if look == "standard" else None
        _fill(s, seen + forward * distance, screen, z, texture, depth, picture, facing, look, forward, metal, relief)
    if look != "standard":
        _ink(picture, depth, facing, radius, max(1, round(side / 400)))
    drawn = picture[..., 3:] > 0
    picture[..., :3] = np.where(drawn, _srgb(picture[..., :3]), 0)
    # Averaged with the colour weighted by its cover, so an edge does not pick up the empty ground's black.
    blocks = picture.reshape(size, SMOOTH, size, SMOOTH, 4)
    cover = blocks[..., 3:].mean(axis=(1, 3))
    colour = (blocks[..., :3] * blocks[..., 3:]).mean(axis=(1, 3)) / np.where(cover > 0, cover, 1)
    out = io.BytesIO()
    Image.fromarray((np.concatenate([colour, cover], axis=2) * 255 + 0.5).astype(np.uint8), "RGBA").save(out, "PNG")
    return out.getvalue()


def vector(
    model: Glb, size: int = SIZE, look: Drawn = "standard", view: tuple[Floats, Floats, Floats] | None = None
) -> str:
    """The same view as `draw`, as SVG: one flat polygon for each triangle facing the camera, painted from the far one
    to the near one. A texture gives each triangle the colour at its middle. Painting in order of distance is right for
    a solid made of small faces; two large faces that pass through each other can come out in the wrong order."""
    middle, radius, (right, up, forward) = _scene(model, look, view)
    flat = look == "flat"
    distance = MARGIN * radius / math.sin(math.radians(FOV) / 2)
    scale = size / 2 / math.tan(math.radians(FOV) / 2)
    shapes: list[tuple[float, str]] = []
    textures: dict[int, Floats] = {}
    for s in model.surfaces:
        if not len(s.faces):
            continue
        seen = s.points - middle
        z = seen @ forward + distance
        over = np.full_like(z, distance) if flat else z
        screen = np.stack([size / 2 + scale * (seen @ right) / over, size / 2 - scale * (seen @ up) / over], axis=1)
        corners = seen[s.faces]
        normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        length = np.linalg.norm(normals, axis=1)
        normals /= np.where(length > 0, length, 1)[:, None]
        towards = np.broadcast_to(-forward, normals.shape) if flat else -(corners[:, 0] + forward * distance)
        normals *= np.where(np.einsum("ij,ij->i", normals, towards) < 0, -1.0, 1.0)[:, None]
        light = _light(normals) if look == "standard" else _tones(normals) if look == "toon" else np.ones(len(normals))
        colour: Floats = np.tile(np.array(s.base, dtype=np.float64)[:3], (len(s.faces), 1))
        if s.texture is not None and s.uv is not None:
            if s.texture not in textures:
                textures[s.texture] = _texture(model, s.texture)
            texture = textures[s.texture]
            uv: Floats = s.uv[s.faces].mean(axis=1)
            high, wide = texture.shape[:2]
            picked = texture[np.floor(uv[:, 1] * high).astype(int) % high, np.floor(uv[:, 0] * wide).astype(int) % wide]
            colour *= picked[:, :3]
        if s.colours is not None:
            colour *= s.colours[s.faces].mean(axis=1)[:, :3]
        paints: Floats = _srgb(colour * light[:, None])
        for i, face in enumerate(s.faces):
            a, b, c = screen[face].tolist()
            area = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
            if abs(area) < 1e-6 or (area > 0 and not s.double_sided):  # edge-on, or facing away
                continue
            paint = "#" + "".join(f"{round(float(v) * 255):02x}" for v in paints[i])
            points = " ".join(f"{x:.2f},{y:.2f}" for x, y in (a, b, c))
            # A hairline of its own colour closes the seam a renderer leaves between two polygons that share an edge.
            shape = f'<polygon points="{points}" fill="{paint}" stroke="{paint}" stroke-width="0.5"/>'
            shapes.append((float(z[face].mean()), shape))
    body = "".join(shape for _, shape in sorted(shapes, key=lambda item: -item[0]))
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {size} {size}" stroke-linejoin="round">{body}</svg>'


def _fill(
    s: Surface,
    from_eye: Floats,
    screen: Floats,
    z: Floats,
    texture: Floats | None,
    depth: Floats,
    picture: Floats,
    facing: Floats,
    look: Drawn,
    forward: Floats,
    metal: tuple[float, float],
    relief: Floats | None,
) -> None:
    """Draws one surface into `picture`, nearest first by `depth`. One triangle at a time: they are few and small."""
    corners = from_eye[s.faces]
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    length = np.linalg.norm(normals, axis=1)
    normals /= np.where(length > 0, length, 1)[:, None]
    towards = -corners[:, 0]
    if look == "flat":
        towards = np.broadcast_to(-forward, towards.shape)
    normals *= np.where(np.einsum("ij,ij->i", normals, towards) < 0, -1.0, 1.0)[
        :, None
    ]  # a back face seen through a gap
    if look == "standard":
        light = _light(normals)
    elif look == "toon":
        light = _tones(normals)
    else:
        light = np.ones(len(normals))
    base = np.array(s.base, dtype=np.float64)
    side = depth.shape[0]
    for i in range(len(s.faces)):
        face: NDArray[np.int64] = s.faces[i]
        flat: list[list[float]] = screen[face].tolist()  # plain floats: numpy is slow at one number at a time
        a, b, c = flat
        # Weights over depth are what stays straight in perspective: 1/z and anything divided by z. With none, z and
        # the weights are already straight.
        over_z: Floats = np.ones(3) if look == "flat" else 1 / z[face]
        area = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        # On screen y grows downwards, so a face towards the eye has a negative area.
        if area == 0 or (area > 0 and not s.double_sided):
            continue
        x0, y0 = (max(math.floor(min(a[k], b[k], c[k])), 0) for k in (0, 1))
        x1, y1 = (min(math.ceil(max(a[k], b[k], c[k])), side) for k in (0, 1))
        if x0 >= x1 or y0 >= y1:
            continue
        px: Floats = np.arange(x0, x1, dtype=np.float64)[None, :] + 0.5
        py: Floats = np.arange(y0, y1, dtype=np.float64)[:, None] + 0.5
        wa: Floats = ((b[0] - px) * (c[1] - py) - (b[1] - py) * (c[0] - px)) / area
        wb: Floats = ((c[0] - px) * (a[1] - py) - (c[1] - py) * (a[0] - px)) / area
        shares: Floats = np.stack([wa, wb, 1 - wa - wb], axis=2)
        near: Floats = 1 / (shares @ z[face]) if look == "flat" else shares @ over_z
        here = depth[y0:y1, x0:x1]
        inside: NDArray[np.bool_] = (shares >= 0).all(axis=2) & (near > here)
        if not inside.any():
            continue
        weights: Floats = shares[inside] if look == "flat" else shares[inside] * over_z / near[inside][:, None]
        colour: Floats = np.tile(base, (len(weights), 1))
        if texture is not None and s.uv is not None:
            uv: Floats = weights @ s.uv[face]
            high, wide = texture.shape[:2]
            colour *= texture[
                np.floor(uv[:, 1] * high).astype(int) % high, np.floor(uv[:, 0] * wide).astype(int) % wide
            ]
        if s.colours is not None:
            colour[:, :3] *= weights @ s.colours[face]
        shine, rough = metal
        bright = np.full(len(weights), light[i])
        if relief is not None and s.uv is not None:
            bright = _light(_bent(normals[i], corners[i], s.uv[face], relief, weights @ s.uv[face]))
        if shine > 0:
            seen_along: Floats = weights @ corners[i]
            bright = (1 - shine) * bright + shine * _reflected(seen_along, normals[i], rough)
        colour[:, :3] *= bright[:, None]
        colour[:, 3] = 1.0  # see-through materials are drawn solid: a thumbnail has no sorting to blend them right
        here[inside] = near[inside]
        picture[y0:y1, x0:x1][inside] = colour
        facing[y0:y1, x0:x1][inside] = normals[i]


def _ink(picture: Floats, depth: Floats, facing: Floats, radius: float, width: int) -> None:
    """Draws lines into `picture` where what it shows changes sharply: the silhouette, a step in depth and a crease."""
    covered: NDArray[np.bool_] = picture[..., 3] > 0
    far: Floats = np.where(covered, 1 / np.where(depth > 0, depth, 1), 0)
    edge: NDArray[np.bool_] = np.zeros_like(covered)
    for axis in (0, 1):
        for shift in (-width, width):  # the margin round a model is wider than a line, so wrapping round meets nothing
            other = np.roll(covered, shift, axis)
            both = covered & other
            edge |= covered != other
            edge |= both & (np.abs(far - np.roll(far, shift, axis)) > STEP * radius)
            edge |= both & (np.linalg.norm(facing - np.roll(facing, shift, axis), axis=2) > CREASE)
    picture[edge] = (*_linear(np.array(INK)), 1.0)
