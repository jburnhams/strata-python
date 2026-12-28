"""Pure-Python + NumPy + Pillow seamless procedural PBR texture generators and glTF 2.0 embedder.

Produces tileable, deterministic PBR material maps (`albedo`, `roughness`, `metallic`, tangent-space OpenGL `normal`,
and cavity `ao`) with zero Blender dependency, and embeds them directly into self-contained GLB files with glTF ORM
packing (`R=ao, G=roughness, B=metallic`) and box-projected `TEXCOORD_0` fallback when primitives lack UVs."""

from __future__ import annotations

import io
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import partial
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from strata_python.colours import hex_value
from strata_python.model3d import gltf
from strata_python.model3d.builder import MaterialSpec, MeshBuilder, SceneBuilder

FloatArr = NDArray[np.floating[Any]]
U8Arr = NDArray[np.uint8]
I32Arr = NDArray[np.int32]

_REPEAT = 10497
_LINEAR_MIPMAP_LINEAR = 9987
_LINEAR = 9729


@dataclass(frozen=True)
class PBRTextureParams:
    """Parameters describing one seamless procedural PBR texture sample."""

    generator: str
    colour: str | None = None
    secondary_colour: str | None = None
    roughness: float | None = None
    metallic: float | None = None
    scale: float = 1.0
    wear: float = 0.2
    normal_strength: float = 1.0
    seed: int = 0


@dataclass(frozen=True)
class PBRMaps:
    """Seamless square PBR maps in `[0, 255]` (`normal` is OpenGL tangent-space, `+Y` up)."""

    size: int
    albedo: U8Arr  # (H, W, 3) sRGB
    roughness: U8Arr  # (H, W) linear
    metallic: U8Arr  # (H, W) linear
    normal: U8Arr  # (H, W, 3) linear tangent-space
    ao: U8Arr  # (H, W) linear

    def albedo_image(self) -> Image.Image:
        return Image.fromarray(self.albedo, mode="RGB")

    def normal_image(self) -> Image.Image:
        return Image.fromarray(self.normal, mode="RGB")

    def roughness_image(self) -> Image.Image:
        return Image.fromarray(self.roughness, mode="L")

    def metallic_image(self) -> Image.Image:
        return Image.fromarray(self.metallic, mode="L")

    def ao_image(self) -> Image.Image:
        return Image.fromarray(self.ao, mode="L")

    def metallic_roughness_image(self) -> Image.Image:
        """Packed glTF ORM texture: `R = occlusion`, `G = roughness`, `B = metallic`."""
        orm = np.stack((self.ao, self.roughness, self.metallic), axis=-1)
        return Image.fromarray(orm, mode="RGB")


def _hex_rgb(colour: str) -> NDArray[np.float32]:
    clean = hex_value(colour)
    return np.array([int(clean[i : i + 2], 16) / 255.0 for i in (1, 3, 5)], dtype=np.float32)


def _clamp01(arr: FloatArr) -> FloatArr:
    return np.clip(arr, 0.0, 1.0).astype(np.float32, copy=False)


def _to_u8(arr: FloatArr) -> U8Arr:
    return np.rint(np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8)


def _lerp_rgb(c0: FloatArr, c1: FloatArr, t: FloatArr) -> FloatArr:
    tt = np.clip(t, 0.0, 1.0)[..., None]
    return (c0 * (1.0 - tt) + c1 * tt).astype(np.float32, copy=False)


def _scale_freq(base: int, scale: float) -> int:
    return max(1, round(base * max(0.25, min(4.0, scale))))


# ---- seamless tileable procedural noise primitives -------------------------------------------------------------------


def tileable_value_noise(
    size: int,
    period_x: int,
    period_y: int,
    rng: np.random.Generator,
) -> FloatArr:
    """Periodic 2D Hermite-interpolated value noise in `[0, 1]` that wraps seamlessly at edges."""
    px = max(1, int(period_x))
    py = max(1, int(period_y))
    grid = rng.random((py, px), dtype=np.float32)
    yy = (np.arange(size, dtype=np.float32) / size) * py
    xx = (np.arange(size, dtype=np.float32) / size) * px
    x0 = np.floor(xx).astype(np.int32) % px
    y0 = np.floor(yy).astype(np.int32) % py
    x1 = (x0 + 1) % px
    y1 = (y0 + 1) % py
    tx = xx - np.floor(xx)
    ty = yy - np.floor(yy)
    ux = (tx * tx * (3.0 - 2.0 * tx))[None, :]
    uy = (ty * ty * (3.0 - 2.0 * ty))[:, None]
    v00 = grid[y0[:, None], x0[None, :]]
    v10 = grid[y0[:, None], x1[None, :]]
    v01 = grid[y1[:, None], x0[None, :]]
    v11 = grid[y1[:, None], x1[None, :]]
    top = v00 + (v10 - v00) * ux
    bot = v01 + (v11 - v01) * ux
    return (top + (bot - top) * uy).astype(np.float32, copy=False)


def tileable_fbm(
    size: int,
    base_freq: int,
    *,
    octaves: int = 4,
    persistence: float = 0.5,
    freq_x: int | None = None,
    freq_y: int | None = None,
    rng: np.random.Generator,
) -> FloatArr:
    """Normalized periodic fractal Brownian motion in `[0, 1]`."""
    fx0 = max(1, freq_x if freq_x is not None else base_freq)
    fy0 = max(1, freq_y if freq_y is not None else base_freq)
    acc = np.zeros((size, size), dtype=np.float32)
    amp = 1.0
    total = 0.0
    for i in range(max(1, octaves)):
        mult = 1 << i
        acc += tileable_value_noise(size, fx0 * mult, fy0 * mult, rng) * amp
        total += amp
        amp *= persistence
    return (acc / max(total, 1e-6)).astype(np.float32, copy=False)


def tileable_ridged(
    size: int,
    base_freq: int,
    *,
    octaves: int = 3,
    rng: np.random.Generator,
) -> FloatArr:
    """Periodic ridged multifractal noise in `[0, 1]` for stone veins, bark ridges, and cracks."""
    acc = np.zeros((size, size), dtype=np.float32)
    amp = 1.0
    total = 0.0
    for i in range(max(1, octaves)):
        mult = 1 << i
        n = tileable_value_noise(size, base_freq * mult, base_freq * mult, rng)
        r = 1.0 - np.abs(n * 2.0 - 1.0)
        acc += (r * r) * amp
        total += amp
        amp *= 0.5
    return (acc / max(total, 1e-6)).astype(np.float32, copy=False)


def tileable_voronoi(
    size: int,
    cells_x: int,
    cells_y: int,
    *,
    jitter: float = 0.85,
    rng: np.random.Generator,
) -> tuple[I32Arr, FloatArr, FloatArr]:
    """Periodic 2D Voronoi returning `(cell_id, f1, edge_dist = f2 - f1)` wrapped across edges."""
    cx = max(1, int(cells_x))
    cy = max(1, int(cells_y))
    pts_x = np.arange(cx, dtype=np.float32)[None, :] + 0.5 + (rng.random((cy, cx), dtype=np.float32) - 0.5) * jitter
    pts_y = np.arange(cy, dtype=np.float32)[:, None] + 0.5 + (rng.random((cy, cx), dtype=np.float32) - 0.5) * jitter
    yy, xx = np.meshgrid(
        (np.arange(size, dtype=np.float32) + 0.5) / size * cy,
        (np.arange(size, dtype=np.float32) + 0.5) / size * cx,
        indexing="ij",
    )
    gx = np.floor(xx).astype(np.int32) % cx
    gy = np.floor(yy).astype(np.int32) % cy
    f1 = np.full((size, size), 1e9, dtype=np.float32)
    f2 = np.full((size, size), 1e9, dtype=np.float32)
    cid = np.zeros((size, size), dtype=np.int32)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            nx = (gx + dx) % cx
            ny = (gy + dy) % cy
            ox = (gx + dx - nx).astype(np.float32)
            oy = (gy + dy - ny).astype(np.float32)
            rx = pts_x[ny, nx] + ox - xx
            ry = pts_y[ny, nx] + oy - yy
            dist = np.sqrt(rx * rx + ry * ry).astype(np.float32)
            near = dist < f1
            mid = (~near) & (dist < f2)
            f2 = np.where(near, f1, np.where(mid, dist, f2))
            f1 = np.where(near, dist, f1)
            cid = np.where(near, ny * cx + nx, cid)
    edge = np.maximum(0.0, f2 - f1).astype(np.float32, copy=False)
    return cid, f1, edge


def brick_grid(
    size: int,
    rows: int,
    cols: int,
    *,
    mortar: float = 0.07,
    stagger: float = 0.5,
    warp: FloatArr | None = None,
    rng: np.random.Generator,
) -> tuple[I32Arr, FloatArr, FloatArr]:
    """Staggered periodic masonry grid returning `(brick_id, mask, bevel_height)`."""
    nr = max(1, int(rows))
    nc = max(1, int(cols))
    yy, xx = np.meshgrid(
        np.arange(size, dtype=np.float32) / size,
        np.arange(size, dtype=np.float32) / size,
        indexing="ij",
    )
    if warp is not None:
        xx = (xx + (warp - 0.5) * (0.14 / nc)) % 1.0
        yy = (yy + (warp - 0.5) * (0.10 / nr)) % 1.0
    row_f = yy * nr
    row_i = np.floor(row_f).astype(np.int32) % nr
    col_f = (xx * nc + (row_i % 2).astype(np.float32) * stagger) % nc
    col_i = np.floor(col_f).astype(np.int32) % nc
    u = col_f - np.floor(col_f)
    v = row_f - np.floor(row_f)
    mx = mortar * (nr / max(nc, 1)) * 0.5
    my = mortar * 0.5
    dx = np.minimum(u, 1.0 - u)
    dy = np.minimum(v, 1.0 - v)
    in_x = np.clip((dx - mx) / max(mx * 1.4, 0.015), 0.0, 1.0)
    in_y = np.clip((dy - my) / max(my * 1.4, 0.015), 0.0, 1.0)
    mask = ((dx > mx) & (dy > my)).astype(np.float32)
    bevel = (np.minimum(in_x, in_y) * mask).astype(np.float32, copy=False)
    bid = (row_i * nc + col_i).astype(np.int32, copy=False)
    # Deterministic shuffle table ensures adjacent bricks read distinctly.
    perm = rng.permutation(nr * nc).astype(np.int32)
    return perm[bid], mask, bevel


def height_to_normal(height: FloatArr, *, strength: float = 1.5) -> U8Arr:
    """Periodic Sobel tangent-space OpenGL normal map (`+X` right, `+Y` up, `+Z` out)."""
    h = height.astype(np.float32, copy=False)
    # Periodic 3x3 Sobel kernels via roll.
    tl = np.roll(np.roll(h, 1, axis=0), 1, axis=1)
    tc = np.roll(h, 1, axis=0)
    tr = np.roll(np.roll(h, 1, axis=0), -1, axis=1)
    ml = np.roll(h, 1, axis=1)
    mr = np.roll(h, -1, axis=1)
    bl = np.roll(np.roll(h, -1, axis=0), 1, axis=1)
    bc = np.roll(h, -1, axis=0)
    br = np.roll(np.roll(h, -1, axis=0), -1, axis=1)
    gx = (tr + 2.0 * mr + br) - (tl + 2.0 * ml + bl)
    gy = (bl + 2.0 * bc + br) - (tl + 2.0 * tc + tr)
    nx = -gx * strength
    ny = gy * strength
    nz = np.ones_like(h)
    inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
    nrgb = np.stack(((nx * inv_len) * 0.5 + 0.5, (ny * inv_len) * 0.5 + 0.5, (nz * inv_len) * 0.5 + 0.5), axis=-1)
    return _to_u8(nrgb)


def height_to_ao(height: FloatArr, *, radius: int = 3, strength: float = 0.65) -> U8Arr:
    """Periodic cavity ambient occlusion estimated from height against a locally blurred baseline."""
    blur = height.astype(np.float32, copy=True)
    r = max(1, int(radius))
    for _ in range(2):
        acc = np.zeros_like(blur)
        for off in range(-r, r + 1):
            acc += np.roll(blur, off, axis=1)
        blur = acc / float(2 * r + 1)
        acc = np.zeros_like(blur)
        for off in range(-r, r + 1):
            acc += np.roll(blur, off, axis=0)
        blur = acc / float(2 * r + 1)
    cavity = np.clip(blur - height, 0.0, 1.0)
    return _to_u8(1.0 - cavity * strength * 2.2)


# ---- individual procedural material recipes --------------------------------------------------------------------------


def _pack(
    size: int,
    albedo: FloatArr,
    rough: FloatArr,
    metal: FloatArr,
    height: FloatArr,
    p: PBRTextureParams,
    default_normal_strength: float,
) -> PBRMaps:
    if p.roughness is not None:
        base_mean = float(np.mean(rough))
        rough = _clamp01(rough + (p.roughness - base_mean))
    if p.metallic is not None:
        metal = np.full((size, size), float(np.clip(p.metallic, 0.0, 1.0)), dtype=np.float32)
    return PBRMaps(
        size=size,
        albedo=_to_u8(albedo),
        roughness=_to_u8(rough),
        metallic=_to_u8(metal),
        normal=height_to_normal(height, strength=default_normal_strength * p.normal_strength),
        ao=height_to_ao(height, radius=max(2, size // 64), strength=0.55 + p.wear * 0.25),
    )


def _grid(size: int) -> tuple[FloatArr, FloatArr]:
    """Where each pixel is in the tile, `(y, x)` in `[0, 1)`."""
    axis = np.arange(size, dtype=np.float32) / size
    yy, xx = np.meshgrid(axis, axis, indexing="ij")
    return yy, xx


def _speckle(size: int, fx: int, fy: int, over: float, rng: np.random.Generator) -> FloatArr:
    """Small separate marks, `0..1`: where noise of `fx` by `fy` places passes `over`. Pores, pits and grit; a period
    finer than the pixels would only shimmer, so it is held at half the size."""
    noise = tileable_value_noise(size, min(fx, size // 2), min(fy, size // 2), rng)
    return _clamp01((noise - over) / max(1.0 - over, 1e-6) * 2.0)


def _wood(
    size: int, yy: FloatArr, xx: FloatArr, rings: int, scale: float, rng: np.random.Generator
) -> tuple[FloatArr, FloatArr, FloatArr]:
    """Grain running along `x` as `(late, fibre, pores)`, each `0..1`: the thin dark line each growth ring ends in, the
    fine streaks between the lines and the open pores. A wandering of the whole board bends the rings into arches, and
    a second, slower one spaces them unevenly, which is what tells wood from stripes."""
    wander = tileable_fbm(size, 3, octaves=3, freq_x=_scale_freq(2, scale), freq_y=_scale_freq(3, scale), rng=rng)
    spacing = tileable_value_noise(size, 1, _scale_freq(7, scale), rng)
    ripple = tileable_fbm(size, 8, octaves=3, freq_x=_scale_freq(6, scale), freq_y=_scale_freq(24, scale), rng=rng)
    phase = (yy * rings + wander * 5.0 + spacing * 1.6 + ripple * 0.35) % 1.0
    late = (np.clip(phase / 0.82, 0.0, 1.0) ** 5 * np.clip((1.0 - phase) / 0.18, 0.0, 1.0)).astype(np.float32)
    # Streaks are many times longer than wide, and bend with the rings they lie beside.
    fine = tileable_fbm(size, 8, octaves=2, freq_x=_scale_freq(5, scale), freq_y=min(size // 4, 150), rng=rng)
    shift = ((yy + (wander - 0.5) * 5.0 / rings) % 1.0 * size).astype(np.int32) % size
    columns = np.arange(size)[None, :]
    fibre = fine[shift, columns]
    pores = _speckle(size, 70, 340, 0.72, rng)[shift, columns]
    return late, fibre, pores


def _gen_brick(size: int, p: PBRTextureParams, rng: np.random.Generator) -> PBRMaps:
    base = _hex_rgb(p.colour or "#a4503a")
    mortar_c = _hex_rgb(p.secondary_colour or "#c8c0b4")
    # Wandering courses, and edges chipped on a much finer scale.
    warp = tileable_fbm(size, 6, octaves=2, rng=rng) * 0.6 + tileable_fbm(size, 40, octaves=2, rng=rng) * 0.4
    bid, mask, bevel = brick_grid(
        size, _scale_freq(8, p.scale), _scale_freq(4, p.scale), mortar=0.09, warp=warp, rng=rng
    )
    count = int(bid.max()) + 1
    shade = rng.uniform(0.74, 1.2, size=count).astype(np.float32)[bid]
    fired = rng.uniform(-1.0, 1.0, size=count).astype(np.float32)[bid]  # redder or browner from the kiln
    hue = np.stack((1.0 + fired * 0.07, 1.0 - fired * 0.04, 1.0 - fired * 0.09), axis=-1)
    mottle = tileable_fbm(size, _scale_freq(14, p.scale), octaves=4, persistence=0.65, rng=rng)
    grit = tileable_fbm(size, min(size // 4, 110), octaves=2, rng=rng)
    pits = _speckle(size, 90, 90, 0.74, rng)
    flecks = _speckle(size, 130, 130, 0.8, rng)
    wear_n = tileable_fbm(size, 5, octaves=3, rng=rng)
    tone = shade * (0.66 + mottle * 0.68) * (0.82 + grit * 0.36) * (1.0 - pits * 0.45)
    brick_col = np.clip(base[None, None, :] * hue * tone[..., None], 0.0, 1.0)
    brick_col = _lerp_rgb(brick_col, np.clip(base[None, None, :] * 1.7, 0.0, 1.0), flecks * 0.55)
    brick_col = _lerp_rgb(brick_col, mortar_c, np.clip((wear_n - 0.58) * p.wear * 1.4, 0.0, 0.5))
    sand = 0.72 + grit * 0.5 - flecks * 0.3
    albedo = _lerp_rgb(np.clip(mortar_c[None, None, :] * sand[..., None], 0.0, 1.0), brick_col, mask)
    height = bevel * 0.62 + mask * (mottle * 0.3 + grit * 0.14 - pits * 0.2) + (1.0 - mask) * grit * 0.22
    rough = _clamp01(0.86 + (1.0 - mask) * 0.08 + (grit - 0.5) * 0.12 - bevel * 0.04)
    return _pack(size, albedo, rough, np.zeros_like(rough), height, p, 3.0)


def _gen_cobblestone(size: int, p: PBRTextureParams, rng: np.random.Generator) -> PBRMaps:
    base = _hex_rgb(p.colour or "#787a7e")
    grout = _hex_rgb(p.secondary_colour or "#4e4d49")
    cid, f1, edge = tileable_voronoi(size, _scale_freq(7, p.scale), _scale_freq(7, p.scale), jitter=0.68, rng=rng)
    count = int(cid.max()) + 1
    shade = rng.uniform(0.78, 1.20, size=count).astype(np.float32)[cid]
    warmth = rng.uniform(-1.0, 1.0, size=count).astype(np.float32)[cid]
    hue = np.stack((1.0 + warmth * 0.05, np.ones_like(warmth), 1.0 - warmth * 0.06), axis=-1)
    mottle = tileable_fbm(size, _scale_freq(16, p.scale), octaves=4, persistence=0.65, rng=rng)
    grit = tileable_fbm(size, min(size // 4, 110), octaves=2, rng=rng)
    flecks = _speckle(size, 110, 110, 0.76, rng)
    pits = _speckle(size, 80, 80, 0.76, rng)
    # A ragged rim: each stone's outline wanders with the mottling.
    stone = np.clip((edge - 0.06 + (mottle - 0.5) * 0.16) / 0.14, 0.0, 1.0)
    dome = np.clip(1.0 - f1 * 0.75, 0.0, 1.0) * stone
    tone = shade * (0.68 + mottle * 0.64) * (0.8 + grit * 0.4) * (1.0 - pits * 0.4)
    stone_col = np.clip(base[None, None, :] * hue * tone[..., None], 0.0, 1.0)
    stone_col = _lerp_rgb(stone_col, np.clip(base[None, None, :] * 1.75, 0.0, 1.0), flecks * 0.6)
    gravel = 0.6 + grit * 0.8 + flecks * 0.6 - pits * 0.3
    albedo = _lerp_rgb(np.clip(grout[None, None, :] * gravel[..., None], 0.0, 1.0), stone_col, stone)
    height = dome * 0.72 + stone * (mottle * 0.24 + grit * 0.1 - pits * 0.14) + (1.0 - stone) * grit * 0.18
    rough = _clamp01(0.72 + (1.0 - stone) * 0.24 + (grit - 0.5) * 0.14 - p.wear * 0.08)
    return _pack(size, albedo, rough, np.zeros_like(rough), height, p, 3.8)


def _gen_ashlar_stone(size: int, p: PBRTextureParams, rng: np.random.Generator) -> PBRMaps:
    base = _hex_rgb(p.colour or "#cdc6b8")
    mortar_c = _hex_rgb(p.secondary_colour or "#a39d92")
    warp = tileable_fbm(size, 4, octaves=2, rng=rng)
    bid, mask, bevel = brick_grid(
        size, _scale_freq(5, p.scale), _scale_freq(3, p.scale), mortar=0.045, warp=warp, rng=rng
    )
    shade = rng.uniform(0.88, 1.12, size=int(bid.max()) + 1).astype(np.float32)[bid]
    grain = tileable_fbm(size, _scale_freq(10, p.scale), octaves=4, rng=rng)
    block_c = np.clip(base[None, None, :] * (shade[..., None] * (0.9 + grain[..., None] * 0.18)), 0.0, 1.0)
    albedo = _lerp_rgb(mortar_c[None, None, :] * (0.88 + grain[..., None] * 0.18), block_c, mask)
    height = bevel * 0.65 + grain * 0.30
    rough = _clamp01(0.80 + (1.0 - mask) * 0.12 + (grain - 0.5) * 0.10)
    return _pack(size, albedo, rough, np.zeros_like(rough), height, p, 2.2)


def _gen_granite(size: int, p: PBRTextureParams, rng: np.random.Generator) -> PBRMaps:
    base = _hex_rgb(p.colour or "#8a8683")
    fleck_c = _hex_rgb(p.secondary_colour or "#444240")
    fine = tileable_fbm(size, _scale_freq(24, p.scale), octaves=4, rng=rng)
    coarse = tileable_fbm(size, _scale_freq(6, p.scale), octaves=3, rng=rng)
    speck = (rng.random((size, size), dtype=np.float32) > 0.72).astype(np.float32)
    quartz = (rng.random((size, size), dtype=np.float32) > 0.86).astype(np.float32)
    albedo = base[None, None, :] * (0.82 + coarse[..., None] * 0.24 + fine[..., None] * 0.16)
    albedo = _lerp_rgb(albedo, fleck_c, speck * 0.45)
    albedo = _lerp_rgb(albedo, np.array([0.92, 0.91, 0.89], dtype=np.float32), quartz * 0.40)
    height = fine * 0.55 + coarse * 0.35 + (1.0 - speck) * 0.10
    rough = _clamp01(0.50 + fine * 0.24 + speck * 0.12 - quartz * 0.18)
    return _pack(size, albedo, rough, np.zeros_like(rough), height, p, 1.8)


def _gen_marble(size: int, p: PBRTextureParams, rng: np.random.Generator) -> PBRMaps:
    base = _hex_rgb(p.colour or "#e9e6e0")
    vein_c = _hex_rgb(p.secondary_colour or "#8f8b85")
    yy, xx = np.meshgrid(
        np.arange(size, dtype=np.float32) / size,
        np.arange(size, dtype=np.float32) / size,
        indexing="ij",
    )
    turb = tileable_fbm(size, _scale_freq(4, p.scale), octaves=4, rng=rng)
    phase = (xx * 2.0 + yy * 1.0 + turb * 2.4) * (2.0 * math.pi)
    vein = np.power(np.clip(1.0 - np.abs(np.sin(phase)), 0.0, 1.0), 6.0).astype(np.float32)
    albedo = _lerp_rgb(base[None, None, :] * (0.94 + turb[..., None] * 0.08), vein_c, vein * 0.65)
    height = 0.6 + turb * 0.2 - vein * 0.12
    rough = _clamp01(0.18 + vein * 0.16 + turb * 0.08)
    return _pack(size, albedo, rough, np.zeros_like(rough), height, p, 0.7)


def _gen_slate_shingles(size: int, p: PBRTextureParams, rng: np.random.Generator) -> PBRMaps:
    base = _hex_rgb(p.colour or "#4c545e")
    edge_c = _hex_rgb(p.secondary_colour or "#2e343c")
    bid, mask, _ = brick_grid(size, _scale_freq(8, p.scale), _scale_freq(6, p.scale), mortar=0.04, rng=rng)
    shade = rng.uniform(0.78, 1.18, size=int(bid.max()) + 1).astype(np.float32)[bid]
    yy = (np.arange(size, dtype=np.float32) / size) * _scale_freq(8, p.scale)
    slope = (yy - np.floor(yy))[:, None]
    grain = tileable_fbm(size, _scale_freq(12, p.scale), octaves=3, rng=rng)
    tile_c = np.clip(base[None, None, :] * (shade[..., None] * (0.88 + grain[..., None] * 0.22)), 0.0, 1.0)
    albedo = _lerp_rgb(edge_c[None, None, :], tile_c, mask)
    height = mask * (0.35 + (1.0 - slope) * 0.50 + grain * 0.15)
    rough = _clamp01(0.62 + (1.0 - mask) * 0.22 + (grain - 0.5) * 0.14)
    return _pack(size, albedo, rough, np.zeros_like(rough), height, p, 3.2)


def _gen_terracotta_tiles(size: int, p: PBRTextureParams, rng: np.random.Generator) -> PBRMaps:
    base = _hex_rgb(p.colour or "#b8583c")
    shadow_c = _hex_rgb(p.secondary_colour or "#6e3222")
    cols = _scale_freq(8, p.scale)
    rows = _scale_freq(5, p.scale)
    yy, xx = np.meshgrid(
        np.arange(size, dtype=np.float32) / size,
        np.arange(size, dtype=np.float32) / size,
        indexing="ij",
    )
    row_i = np.floor(yy * rows).astype(np.int32) % rows
    col_f = (xx * cols + (row_i % 2).astype(np.float32) * 0.5) % cols
    col_i = np.floor(col_f).astype(np.int32) % cols
    u = col_f - np.floor(col_f)
    v = (yy * rows) - np.floor(yy * rows)
    wave = np.sin(u * math.pi).astype(np.float32)
    step = np.clip(v / 0.10, 0.0, 1.0)
    bid = (row_i * cols + col_i) % (rows * cols)
    shade = rng.uniform(0.84, 1.14, size=rows * cols).astype(np.float32)[bid]
    grain = tileable_fbm(size, _scale_freq(10, p.scale), octaves=3, rng=rng)
    albedo = _lerp_rgb(shadow_c[None, None, :], base[None, None, :] * shade[..., None], 0.35 + wave * 0.65)
    albedo *= 0.88 + step[..., None] * 0.12 + (grain[..., None] - 0.5) * 0.12
    height = wave * step * 0.85 + grain * 0.12
    rough = _clamp01(0.76 + (grain - 0.5) * 0.16 - wave * 0.06)
    return _pack(size, albedo, rough, np.zeros_like(rough), height, p, 3.6)


def _gen_concrete(size: int, p: PBRTextureParams, rng: np.random.Generator) -> PBRMaps:
    base = _hex_rgb(p.colour or "#9e9f9d")
    stain_c = _hex_rgb(p.secondary_colour or "#6d6f6b")
    f1 = tileable_fbm(size, _scale_freq(5, p.scale), octaves=4, rng=rng)
    f2 = tileable_fbm(size, _scale_freq(18, p.scale), octaves=3, rng=rng)
    pores = (rng.random((size, size), dtype=np.float32) > 0.96).astype(np.float32)
    albedo = _lerp_rgb(
        base[None, None, :] * (0.86 + f1[..., None] * 0.24), stain_c, np.clip((f1 - 0.5) * p.wear, 0.0, 0.5)
    )
    albedo *= 1.0 - pores[..., None] * 0.22
    height = f1 * 0.4 + f2 * 0.45 - pores * 0.28
    rough = _clamp01(0.84 + (f2 - 0.5) * 0.14 + pores * 0.10)
    return _pack(size, albedo, rough, np.zeros_like(rough), height, p, 1.5)


def _gen_flagstone(size: int, p: PBRTextureParams, rng: np.random.Generator) -> PBRMaps:
    base = _hex_rgb(p.colour or "#a39f96")
    grout = _hex_rgb(p.secondary_colour or "#625f58")
    warp = tileable_fbm(size, 6, octaves=2, rng=rng)
    bid, mask, bevel = brick_grid(
        size, _scale_freq(4, p.scale), _scale_freq(4, p.scale), mortar=0.055, stagger=0.35, warp=warp, rng=rng
    )
    shade = rng.uniform(0.84, 1.14, size=int(bid.max()) + 1).astype(np.float32)[bid]
    grain = tileable_fbm(size, _scale_freq(10, p.scale), octaves=4, rng=rng)
    slab = np.clip(base[None, None, :] * (shade[..., None] * (0.88 + grain[..., None] * 0.22)), 0.0, 1.0)
    albedo = _lerp_rgb(grout[None, None, :] * (0.85 + grain[..., None] * 0.2), slab, mask)
    height = bevel * 0.65 + mask * grain * 0.26
    rough = _clamp01(0.76 + (1.0 - mask) * 0.18 + (grain - 0.5) * 0.12 - p.wear * 0.08)
    return _pack(size, albedo, rough, np.zeros_like(rough), height, p, 2.5)


def _gen_kerb_granite(size: int, p: PBRTextureParams, rng: np.random.Generator) -> PBRMaps:
    base = _hex_rgb(p.colour or "#969490")
    chip_c = _hex_rgb(p.secondary_colour or "#605e5a")
    fine = tileable_fbm(size, _scale_freq(20, p.scale), octaves=4, rng=rng)
    scuff = tileable_ridged(size, _scale_freq(6, p.scale), octaves=3, rng=rng)
    speck = (rng.random((size, size), dtype=np.float32) > 0.78).astype(np.float32)
    albedo = _lerp_rgb(
        base[None, None, :] * (0.84 + fine[..., None] * 0.24), chip_c, np.clip((scuff - 0.62) * p.wear * 1.5, 0.0, 0.45)
    )
    albedo *= 1.0 - speck[..., None] * 0.12
    height = fine * 0.55 + scuff * 0.25 + (1.0 - speck) * 0.15
    rough = _clamp01(0.68 + fine * 0.18 - np.clip((scuff - 0.7) * 0.2, 0.0, 0.12))
    return _pack(size, albedo, rough, np.zeros_like(rough), height, p, 2.1)


def _gen_limestone(size: int, p: PBRTextureParams, rng: np.random.Generator) -> PBRMaps:
    base = _hex_rgb(p.colour or "#d8d1c2")
    tint = _hex_rgb(p.secondary_colour or "#b9b09d")
    f1 = tileable_fbm(size, _scale_freq(6, p.scale), octaves=4, rng=rng)
    beds = tileable_fbm(size, 4, octaves=3, freq_x=_scale_freq(3, p.scale), freq_y=_scale_freq(10, p.scale), rng=rng)
    albedo = _lerp_rgb(base[None, None, :], tint, np.clip(beds * 0.55 + f1 * 0.25, 0.0, 1.0))
    height = f1 * 0.55 + beds * 0.35
    rough = _clamp01(0.80 + (f1 - 0.5) * 0.14)
    return _pack(size, albedo, rough, np.zeros_like(rough), height, p, 1.6)


def _gen_sandstone(size: int, p: PBRTextureParams, rng: np.random.Generator) -> PBRMaps:
    base = _hex_rgb(p.colour or "#c89c6e")
    band_c = _hex_rgb(p.secondary_colour or "#a07246")
    yy = np.arange(size, dtype=np.float32) / size
    warp = tileable_fbm(size, _scale_freq(5, p.scale), octaves=3, rng=rng)
    strata = (np.sin((yy[:, None] * 6.0 + warp * 1.4) * (2.0 * math.pi)) * 0.5 + 0.5).astype(np.float32)
    fine = tileable_fbm(size, _scale_freq(20, p.scale), octaves=3, rng=rng)
    albedo = _lerp_rgb(base[None, None, :], band_c, strata * 0.45 + (fine - 0.5) * 0.18)
    height = strata * 0.45 + fine * 0.50
    rough = _clamp01(0.84 + (fine - 0.5) * 0.12)
    return _pack(size, albedo, rough, np.zeros_like(rough), height, p, 2.0)


def _gen_asphalt(size: int, p: PBRTextureParams, rng: np.random.Generator) -> PBRMaps:
    base = _hex_rgb(p.colour or "#44464a")
    agg_c = _hex_rgb(p.secondary_colour or "#707276")
    coarse = tileable_fbm(size, _scale_freq(8, p.scale), octaves=3, rng=rng)
    agg = rng.random((size, size), dtype=np.float32)
    speck = (agg > 0.65).astype(np.float32)
    bright = (agg > 0.90).astype(np.float32)
    cracks = tileable_ridged(size, _scale_freq(4, p.scale), octaves=3, rng=rng)
    crack_mask = np.clip((cracks - (0.86 - p.wear * 0.14)) * 12.0, 0.0, 1.0)
    albedo = _lerp_rgb(base[None, None, :] * (0.86 + coarse[..., None] * 0.25), agg_c, speck * 0.35 + bright * 0.40)
    albedo *= 1.0 - crack_mask[..., None] * 0.45
    height = agg * 0.55 + coarse * 0.30 - crack_mask * 0.45
    rough = _clamp01(0.86 + (agg - 0.5) * 0.18 - p.wear * 0.08 + crack_mask * 0.08)
    return _pack(size, albedo, rough, np.zeros_like(rough), height, p, 2.4)


def _gen_gravel(size: int, p: PBRTextureParams, rng: np.random.Generator) -> PBRMaps:
    base = _hex_rgb(p.colour or "#9a9285")
    dark_c = _hex_rgb(p.secondary_colour or "#5f5a52")
    cid, f1, edge = tileable_voronoi(size, _scale_freq(18, p.scale), _scale_freq(18, p.scale), jitter=0.9, rng=rng)
    shade = rng.uniform(0.70, 1.25, size=int(cid.max()) + 1).astype(np.float32)[cid]
    pebble = np.clip(edge / 0.16, 0.0, 1.0)
    albedo = _lerp_rgb(dark_c[None, None, :], np.clip(base[None, None, :] * shade[..., None], 0.0, 1.0), pebble)
    height = np.clip(1.0 - f1 * 0.9, 0.0, 1.0) * pebble
    rough = _clamp01(0.88 + (1.0 - pebble) * 0.10)
    return _pack(size, albedo, rough, np.zeros_like(rough), height, p, 3.8)


def _gen_soil(size: int, p: PBRTextureParams, rng: np.random.Generator) -> PBRMaps:
    base = _hex_rgb(p.colour or "#5a422e")
    dark_c = _hex_rgb(p.secondary_colour or "#362519")
    f1 = tileable_fbm(size, _scale_freq(8, p.scale), octaves=4, rng=rng)
    clods = tileable_fbm(size, _scale_freq(22, p.scale), octaves=3, rng=rng)
    grit = (rng.random((size, size), dtype=np.float32) > 0.92).astype(np.float32)
    albedo = _lerp_rgb(dark_c[None, None, :], base[None, None, :], f1 * 0.7 + clods * 0.3)
    albedo = _lerp_rgb(albedo, np.array([0.52, 0.45, 0.38], dtype=np.float32), grit * 0.35)
    height = f1 * 0.45 + clods * 0.45 + grit * 0.10
    rough = _clamp01(0.94 + (clods - 0.5) * 0.08)
    return _pack(size, albedo, rough, np.zeros_like(rough), height, p, 2.8)


def _gen_grass_turf(size: int, p: PBRTextureParams, rng: np.random.Generator) -> PBRMaps:
    base = _hex_rgb(p.colour or "#5a8242")
    tip_c = _hex_rgb(p.secondary_colour or "#7ea450")
    macro = tileable_fbm(size, _scale_freq(5, p.scale), octaves=3, rng=rng)
    blades = tileable_fbm(size, _scale_freq(28, p.scale), octaves=3, rng=rng)
    albedo = _lerp_rgb(base[None, None, :] * (0.78 + macro[..., None] * 0.32), tip_c, blades * 0.7)
    height = macro * 0.3 + blades * 0.7
    rough = _clamp01(0.88 + (1.0 - blades) * 0.10)
    return _pack(size, albedo, rough, np.zeros_like(rough), height, p, 2.6)


def _gen_bark(size: int, p: PBRTextureParams, rng: np.random.Generator) -> PBRMaps:
    base = _hex_rgb(p.colour or "#5c422c")
    crevice_c = _hex_rgb(p.secondary_colour or "#2e2015")
    ridges = tileable_fbm(size, 6, octaves=4, freq_x=_scale_freq(12, p.scale), freq_y=_scale_freq(3, p.scale), rng=rng)
    cracks = tileable_ridged(size, _scale_freq(8, p.scale), octaves=2, rng=rng)
    groove = np.clip(ridges * 0.7 + (1.0 - cracks) * 0.3, 0.0, 1.0)
    albedo = _lerp_rgb(crevice_c[None, None, :], base[None, None, :], groove)
    height = groove
    rough = _clamp01(0.90 + (1.0 - groove) * 0.08)
    return _pack(size, albedo, rough, np.zeros_like(rough), height, p, 3.6)


def _gen_hedge_foliage(size: int, p: PBRTextureParams, rng: np.random.Generator) -> PBRMaps:
    base = _hex_rgb(p.colour or "#365f2e")
    hi_c = _hex_rgb(p.secondary_colour or "#5f8c44")
    _, f1, edge = tileable_voronoi(size, _scale_freq(14, p.scale), _scale_freq(14, p.scale), jitter=0.9, rng=rng)
    leaf = np.clip(1.0 - f1 * 0.9, 0.0, 1.0)
    albedo = _lerp_rgb(base[None, None, :] * 0.75, hi_c, leaf * 0.75 + edge * 0.25)
    height = leaf * 0.75 + edge * 0.25
    rough = _clamp01(0.82 + (1.0 - leaf) * 0.14)
    return _pack(size, albedo, rough, np.zeros_like(rough), height, p, 3.4)


def _gen_wood_planks(size: int, p: PBRTextureParams, rng: np.random.Generator) -> PBRMaps:
    base = _hex_rgb(p.colour or "#9a6c40")
    dark_c = _hex_rgb(p.secondary_colour or "#593820")
    planks = _scale_freq(6, p.scale)
    yy, xx = _grid(size)
    row_i = np.floor(yy * planks).astype(np.int32) % planks
    v = (yy * planks) - np.floor(yy * planks)
    seam = np.minimum(v, 1.0 - v)
    # Each board is cut from its own place in the tree, and ends somewhere along the run.
    slide = rng.random(planks, dtype=np.float32)[row_i]
    butt = np.abs(((xx + slide) % 1.0) - 0.5)
    mask = ((seam > 0.022) & (butt < 0.4975)).astype(np.float32)
    edge = np.clip((seam - 0.022) / 0.05, 0.0, 1.0)
    late, fibre, pores = _wood(size, (yy + slide * 3.0) % 1.0, xx, _scale_freq(34, p.scale), p.scale, rng)
    shade = rng.uniform(0.8, 1.18, size=planks).astype(np.float32)[row_i]
    tone = _clamp01(0.88 - late * 0.7 + (fibre - 0.5) * 0.9 - pores * 0.45)
    plank_c = _lerp_rgb(dark_c[None, None, :], np.clip(base[None, None, :] * shade[..., None], 0.0, 1.0), tone)
    albedo = _lerp_rgb(dark_c[None, None, :] * 0.45, plank_c, mask)
    height = mask * (0.45 + edge * 0.35 + fibre * 0.14 - pores * 0.12 + late * 0.06)
    rough = _clamp01(0.62 + late * 0.12 + pores * 0.2 + (1.0 - mask) * 0.22 + p.wear * 0.08)
    return _pack(size, albedo, rough, np.zeros_like(rough), height, p, 2.2)


def _gen_wood_grain(size: int, p: PBRTextureParams, rng: np.random.Generator) -> PBRMaps:
    base = _hex_rgb(p.colour or "#7a5233")
    dark_c = _hex_rgb(p.secondary_colour or "#432a18")
    yy, xx = _grid(size)
    late, fibre, pores = _wood(size, yy, xx, _scale_freq(26, p.scale), p.scale, rng)
    flame = tileable_fbm(size, 3, octaves=3, freq_x=_scale_freq(3, p.scale), freq_y=_scale_freq(9, p.scale), rng=rng)
    tone = _clamp01(0.86 - late * 0.68 + (fibre - 0.5) * 0.85 + (flame - 0.5) * 0.5 - pores * 0.4)
    albedo = _lerp_rgb(dark_c[None, None, :], base[None, None, :], tone)
    height = 0.6 + fibre * 0.2 - pores * 0.18 + late * 0.08
    rough = _clamp01(0.56 + late * 0.14 + pores * 0.2)
    return _pack(size, albedo, rough, np.zeros_like(rough), height, p, 1.5)


@dataclass(frozen=True)
class _Timber:
    """What tells one wood from another at a glance, colour aside."""

    base: str
    dark: str
    rings: int  # growth rings across the tile
    bend: float  # how far the rings wander, in rings
    late: float  # how dark the line each ring ends in is
    width: float  # how much of its ring that line fills
    fibre: float  # contrast of the fine streaks
    pores: float  # darkness of the open pores
    porous_ring: bool = False  # pores gathered where each year's growth starts, as in oak
    knots: int = 0
    cloud: float = 0.0  # broad streaks of darker and lighter heartwood
    rays: float = 0.0  # short pale flecks across the rings (oak's silver grain)
    flecks: float = 0.0  # small brown marks along the grain (birch's pith flecks)


_TIMBERS = {
    "oak": _Timber("#b58a55", "#6f4c28", 22, 4.0, 0.34, 0.2, 0.8, 0.85, porous_ring=True, rays=0.3),
    "pine": _Timber("#d9b97c", "#9c6a35", 9, 2.2, 0.82, 0.42, 0.35, 0.0, knots=3),
    "birch": _Timber("#e3c9a0", "#a98a60", 12, 3.0, 0.16, 0.25, 0.3, 0.14, cloud=0.22, flecks=0.45),
    "walnut": _Timber("#6b4a38", "#24160f", 14, 9.0, 0.3, 0.3, 0.75, 0.45, cloud=0.85),
    "cedar": _Timber("#a8603a", "#4f2414", 38, 1.0, 0.72, 0.16, 0.45, 0.0, knots=1, cloud=0.45),
    "plywood": _Timber("#d3b077", "#94713f", 7, 7.5, 0.5, 0.3, 0.55, 0.2),
}


def _timber(kind: str, size: int, p: PBRTextureParams, rng: np.random.Generator) -> PBRMaps:
    t = _TIMBERS[kind]
    base = _hex_rgb(p.colour or t.base)
    dark_c = _hex_rgb(p.secondary_colour or t.dark)
    yy, xx = _grid(size)
    rings = _scale_freq(t.rings, p.scale)
    wander = tileable_fbm(size, 3, octaves=3, freq_x=_scale_freq(2, p.scale), freq_y=_scale_freq(3, p.scale), rng=rng)
    spacing = tileable_value_noise(size, 1, _scale_freq(7, p.scale), rng)
    ripple = tileable_fbm(size, 8, octaves=3, freq_x=_scale_freq(6, p.scale), freq_y=_scale_freq(24, p.scale), rng=rng)

    # A knot pushes the rings aside, so they flow round it. Distances wrap, so the tile still repeats.
    push = np.zeros((size, size), dtype=np.float32)
    knot = np.zeros((size, size), dtype=np.float32)
    halo = np.zeros((size, size), dtype=np.float32)
    for _ in range(t.knots):
        # Knots shrink with a finer scale but never grow past this: a wide one would still be pushing where `dy` wraps.
        cy, cx, r = rng.random(), rng.random(), rng.uniform(0.022, 0.04) / max(1.0, min(4.0, p.scale))
        dy = (yy - cy + 0.5) % 1.0 - 0.5
        dx = (xx - cx + 0.5) % 1.0 - 0.5
        d = np.sqrt(dy * dy + (dx * 0.55) ** 2) / r
        push += (np.tanh(dy / r) * np.exp(-((d / 3.0) ** 2)) * r * 2.2).astype(np.float32)
        knot = np.maximum(knot, np.clip((1.25 - d) * 3.0, 0.0, 1.0)).astype(np.float32)
        halo = np.maximum(halo, np.sin(d * 9.0) * 0.5 * (d < 1.2) + np.exp(-(((d - 1.2) * 3.0) ** 2))).astype(
            np.float32
        )

    phase = ((yy - push) * rings + wander * t.bend + spacing * 1.4 + ripple * 0.3) % 1.0
    start = 1.0 - t.width
    late = (np.clip((phase - start * 0.3) / (1.0 - start * 0.3), 0.0, 1.0) ** (1.5 + start * 4.0)).astype(np.float32)
    late *= np.clip((1.0 - phase) / 0.1, 0.0, 1.0)

    # Streaks and pores are laid along the rings, so they bend with them.
    shift = ((yy - push + (wander - 0.5) * t.bend / rings) % 1.0 * size).astype(np.int32) % size
    columns = np.arange(size)[None, :]
    fine = tileable_fbm(size, 8, octaves=2, freq_x=_scale_freq(5, p.scale), freq_y=min(size // 4, 150), rng=rng)
    fibre = fine[shift, columns]
    # A feature a wood does not have is not drawn: each of these is a full-size map of noise.
    none = np.zeros((size, size), dtype=np.float32)
    pores = cloud = rays = flecks = none
    if t.pores:
        fx, fy = (45, 200) if t.porous_ring else (70, 340)
        pores = _speckle(size, fx, fy, 0.7, rng)[shift, columns]
    if t.porous_ring:
        pores = _clamp01(pores * (np.clip(1.0 - phase / 0.4, 0.0, 1.0) * 1.8 + 0.2))
    if t.cloud:
        broad = tileable_fbm(
            size, 4, octaves=3, freq_x=_scale_freq(1, p.scale), freq_y=_scale_freq(5, p.scale), rng=rng
        )
        cloud = _clamp01((broad[shift, columns] - 0.5) * 2.4)  # positive only: the dark heartwood streaks
    light = _clamp01((0.5 - wander) * 2.0)
    if t.rays:
        rays = _speckle(size, 220, 70, 0.8, rng)  # narrow along the grain, long across it
    if t.flecks:
        flecks = _speckle(size, 55, 220, 0.82, rng)[shift, columns]

    tone = 0.9 - late * t.late + (fibre - 0.5) * t.fibre - pores * t.pores * 0.7
    tone = tone - cloud * t.cloud + (light - 0.3) * t.cloud * 0.3 - flecks * t.flecks - halo * 0.45
    albedo = _lerp_rgb(dark_c[None, None, :], base[None, None, :], _clamp01(tone))
    albedo = _lerp_rgb(albedo, np.clip(base * 1.3, 0.0, 1.0)[None, None, :], rays * t.rays)
    albedo = _lerp_rgb(albedo, dark_c[None, None, :] * (0.45 + fibre * 0.35)[..., None], knot)
    height = _clamp01(0.6 + (fibre - 0.5) * 0.25 - pores * t.pores * 0.3 + late * t.late * 0.12 - knot * 0.1)
    rough = _clamp01(0.56 + late * 0.12 + pores * t.pores * 0.25 - knot * 0.1)
    return _pack(size, albedo, rough, np.zeros_like(rough), height, p, 1.5)


def _gen_thatch(size: int, p: PBRTextureParams, rng: np.random.Generator) -> PBRMaps:
    base = _hex_rgb(p.colour or "#b69658")
    dark_c = _hex_rgb(p.secondary_colour or "#6e552c")
    stalks = tileable_fbm(size, 8, octaves=4, freq_x=_scale_freq(28, p.scale), freq_y=_scale_freq(4, p.scale), rng=rng)
    bundles = tileable_fbm(size, 4, octaves=2, freq_x=_scale_freq(8, p.scale), freq_y=_scale_freq(5, p.scale), rng=rng)
    albedo = _lerp_rgb(dark_c[None, None, :], base[None, None, :], stalks * 0.72 + bundles * 0.28)
    height = stalks * 0.70 + bundles * 0.30
    rough = _clamp01(0.92 + (1.0 - stalks) * 0.08)
    return _pack(size, albedo, rough, np.zeros_like(rough), height, p, 3.6)


def _gen_cardboard(size: int, p: PBRTextureParams, rng: np.random.Generator) -> PBRMaps:
    base = _hex_rgb(p.colour or "#b7925f")
    dark_c = _hex_rgb(p.secondary_colour or "#8c6b42")
    xx = np.arange(size, dtype=np.float32) / size
    ribs = (np.sin(xx[None, :] * _scale_freq(18, p.scale) * (2.0 * math.pi)) * 0.5 + 0.5).astype(np.float32)
    fiber = tileable_fbm(size, _scale_freq(16, p.scale), octaves=3, rng=rng)
    albedo = _lerp_rgb(dark_c[None, None, :], base[None, None, :], 0.55 + fiber * 0.35 + ribs * 0.10)
    height = ribs * 0.35 + fiber * 0.35
    rough = _clamp01(0.88 + (fiber - 0.5) * 0.10)
    return _pack(size, albedo, rough, np.zeros_like(rough), height, p, 1.3)


def _gen_brushed_metal(
    size: int,
    p: PBRTextureParams,
    rng: np.random.Generator,
    default_hex: str = "#b4b8bc",
    default_rough: float = 0.30,
) -> PBRMaps:
    base = _hex_rgb(p.colour or default_hex)
    streaks = tileable_fbm(size, 6, octaves=3, freq_x=_scale_freq(2, p.scale), freq_y=_scale_freq(36, p.scale), rng=rng)
    albedo = np.clip(base[None, None, :] * (0.90 + streaks[..., None] * 0.20), 0.0, 1.0)
    rough = _clamp01(default_rough + (streaks - 0.5) * 0.16 + p.wear * 0.10)
    return _pack(size, albedo, rough, np.ones_like(rough), streaks * 0.35, p, 0.9)


def _gen_cast_iron(size: int, p: PBRTextureParams, rng: np.random.Generator) -> PBRMaps:
    base = _hex_rgb(p.colour or "#2e3136")
    rust_c = _hex_rgb(p.secondary_colour or "#6d402a")
    pits = tileable_fbm(size, _scale_freq(24, p.scale), octaves=4, rng=rng)
    macro = tileable_fbm(size, _scale_freq(6, p.scale), octaves=3, rng=rng)
    rust = np.clip((macro - (0.76 - p.wear * 0.24)) * 3.5, 0.0, 1.0)
    albedo = _lerp_rgb(base[None, None, :] * (0.85 + pits[..., None] * 0.28), rust_c, rust * 0.72)
    metal = np.clip(0.92 - rust * 0.72, 0.0, 1.0)
    rough = _clamp01(0.46 + pits * 0.20 + rust * 0.32)
    return _pack(size, albedo, rough, metal, pits * 0.65 + macro * 0.25, p, 2.0)


def _gen_copper(size: int, p: PBRTextureParams, rng: np.random.Generator) -> PBRMaps:
    base = _hex_rgb(p.colour or "#c4734a")
    patina_c = _hex_rgb(p.secondary_colour or "#4f9b86")
    noise = tileable_fbm(size, _scale_freq(6, p.scale), octaves=4, rng=rng)
    streak = tileable_fbm(size, 6, octaves=3, freq_x=_scale_freq(3, p.scale), freq_y=_scale_freq(24, p.scale), rng=rng)
    patina = np.clip((noise - (0.78 - p.wear * 0.42)) * 3.2, 0.0, 1.0)
    albedo = _lerp_rgb(base[None, None, :] * (0.90 + streak[..., None] * 0.20), patina_c, patina * 0.85)
    metal = np.clip(1.0 - patina * 0.78, 0.0, 1.0)
    rough = _clamp01(0.28 + streak * 0.12 + patina * 0.50)
    return _pack(size, albedo, rough, metal, streak * 0.30 + patina * 0.40, p, 1.1)


def _gen_enamel(size: int, p: PBRTextureParams, rng: np.random.Generator) -> PBRMaps:
    base = _hex_rgb(p.colour or "#b82420")
    chip_c = _hex_rgb(p.secondary_colour or "#484440")
    peel = tileable_fbm(size, _scale_freq(18, p.scale), octaves=2, rng=rng)
    wear_n = tileable_fbm(size, _scale_freq(7, p.scale), octaves=3, rng=rng)
    chips = np.clip((wear_n - (0.86 - p.wear * 0.22)) * 10.0, 0.0, 1.0)
    albedo = _lerp_rgb(base[None, None, :] * (0.96 + peel[..., None] * 0.08), chip_c, chips * 0.90)
    metal = chips * 0.65
    rough = _clamp01(0.22 + peel * 0.08 + chips * 0.45)
    height = 0.72 + peel * 0.12 - chips * 0.45
    return _pack(size, albedo, rough, metal, height, p, 1.0)


def _gen_plaster(size: int, p: PBRTextureParams, rng: np.random.Generator) -> PBRMaps:
    base = _hex_rgb(p.colour or "#ece4d4")
    stain_c = _hex_rgb(p.secondary_colour or "#c6bba8")
    trowel = tileable_fbm(size, _scale_freq(6, p.scale), octaves=4, rng=rng)
    grit = tileable_fbm(size, _scale_freq(22, p.scale), octaves=2, rng=rng)
    albedo = _lerp_rgb(base[None, None, :], stain_c, np.clip(trowel * 0.45 * (0.5 + p.wear), 0.0, 0.6))
    height = trowel * 0.55 + grit * 0.30
    rough = _clamp01(0.86 + (grit - 0.5) * 0.10)
    return _pack(size, albedo, rough, np.zeros_like(rough), height, p, 1.4)


def _gen_porcelain(size: int, p: PBRTextureParams, rng: np.random.Generator) -> PBRMaps:
    base = _hex_rgb(p.colour or "#f4f2ee")
    subtle = tileable_fbm(size, _scale_freq(6, p.scale), octaves=2, rng=rng)
    albedo = np.clip(base[None, None, :] * (0.97 + subtle[..., None] * 0.05), 0.0, 1.0)
    rough = _clamp01(0.14 + subtle * 0.06)
    return _pack(size, albedo, rough, np.zeros_like(rough), subtle * 0.15, p, 0.35)


def _gen_glass(size: int, p: PBRTextureParams, rng: np.random.Generator) -> PBRMaps:
    base = _hex_rgb(p.colour or "#cfe7f0")
    ripple = tileable_fbm(size, _scale_freq(5, p.scale), octaves=2, rng=rng)
    albedo = np.clip(base[None, None, :] * (0.96 + ripple[..., None] * 0.07), 0.0, 1.0)
    rough = _clamp01(0.05 + ripple * 0.05 + p.wear * 0.08)
    return _pack(size, albedo, rough, np.zeros_like(rough), ripple * 0.25, p, 0.4)


def _gen_fabric_weave(size: int, p: PBRTextureParams, rng: np.random.Generator) -> PBRMaps:
    base = _hex_rgb(p.colour or "#d8cfc0")
    alt_c = _hex_rgb(p.secondary_colour or "#a89d8b")
    yy, xx = _grid(size)
    # A whole even number of threads, so the over-and-under meets itself at the edges; at least four pixels to each.
    freq = max(2, min(_scale_freq(56, p.scale), size // 4) // 2 * 2)
    # Hand-made cloth: the threads wander a little and are spun thicker in places.
    sway = tileable_fbm(size, 10, octaves=3, rng=rng) - 0.5
    u = xx * freq + sway * 0.5
    v = yy * freq - sway * 0.5
    col = np.floor(u).astype(np.int32) % freq
    row = np.floor(v).astype(np.int32) % freq
    over = ((col + row) % 2).astype(np.float32)
    across = np.sin(math.pi * (u - np.floor(u))).astype(np.float32)
    along = np.sin(math.pi * (v - np.floor(v))).astype(np.float32)
    # On top the warp is rounded across and humps along; the weft the other way about.
    warp_h = across * (0.55 + along * 0.45)
    weft_h = along * (0.55 + across * 0.45)
    thread = np.where(over > 0.5, warp_h, weft_h).astype(np.float32)
    slub = rng.uniform(0.86, 1.14, size=(2, freq)).astype(np.float32)
    dye = np.where(over > 0.5, slub[0, col], slub[1, row]).astype(np.float32)
    hairs = _speckle(size, 150, 150, 0.62, rng)
    tone = _clamp01(0.3 + thread * 0.7 + hairs * 0.18)
    albedo = np.clip(_lerp_rgb(alt_c[None, None, :] * 0.8, base[None, None, :], tone) * dye[..., None], 0.0, 1.0)
    rough = _clamp01(0.92 + (1.0 - thread) * 0.08)
    return _pack(size, albedo, rough, np.zeros_like(rough), thread * 0.8 + hairs * 0.12, p, 2.2)


def _gen_leather(size: int, p: PBRTextureParams, rng: np.random.Generator) -> PBRMaps:
    base = _hex_rgb(p.colour or "#7a4a2b")
    dark_c = _hex_rgb(p.secondary_colour or "#4a2a16")
    cells = _scale_freq(38, p.scale)
    _, f1, edge = tileable_voronoi(size, cells, cells, jitter=0.95, rng=rng)
    macro = tileable_fbm(size, _scale_freq(5, p.scale), octaves=4, rng=rng)
    creases = tileable_ridged(size, _scale_freq(6, p.scale), octaves=4, rng=rng)
    fine = tileable_fbm(size, min(size // 4, 120), octaves=2, rng=rng)
    crack = 1.0 - np.clip(edge / 0.22, 0.0, 1.0)  # the fine lines between the grain's pebbles
    fold = np.clip((creases - 0.72) / 0.28, 0.0, 1.0)  # and the longer creases across them
    pebble = np.clip(1.0 - f1 * 0.85, 0.0, 1.0)
    tone = _clamp01(0.3 + macro * 0.8 + (fine - 0.5) * 0.5 - crack * 0.4 - fold * 0.35)
    albedo = _lerp_rgb(dark_c[None, None, :], base[None, None, :], tone)
    height = pebble * 0.45 - crack * 0.2 - fold * 0.25 + macro * 0.25 + fine * 0.14 + 0.2
    rough = _clamp01(0.44 + crack * 0.24 + (macro - 0.5) * 0.16)
    return _pack(size, albedo, rough, np.zeros_like(rough), height, p, 1.7)


def _gen_plastic(size: int, p: PBRTextureParams, rng: np.random.Generator) -> PBRMaps:
    base = _hex_rgb(p.colour or "#dddddd")
    grain = tileable_fbm(size, _scale_freq(26, p.scale), octaves=2, rng=rng)
    albedo = np.clip(base[None, None, :] * (0.96 + grain[..., None] * 0.08), 0.0, 1.0)
    rough = _clamp01(0.36 + (grain - 0.5) * 0.12)
    return _pack(size, albedo, rough, np.zeros_like(rough), grain * 0.25, p, 0.6)


def _gen_rubber(size: int, p: PBRTextureParams, rng: np.random.Generator) -> PBRMaps:
    base = _hex_rgb(p.colour or "#2b2b2b")
    grain = tileable_fbm(size, _scale_freq(24, p.scale), octaves=3, rng=rng)
    albedo = np.clip(base[None, None, :] * (0.88 + grain[..., None] * 0.22), 0.0, 1.0)
    rough = _clamp01(0.86 + (grain - 0.5) * 0.10)
    return _pack(size, albedo, rough, np.zeros_like(rough), grain * 0.40, p, 1.1)


GeneratorFn = Callable[[int, PBRTextureParams, np.random.Generator], PBRMaps]

PROCEDURAL_MATERIALS: dict[str, GeneratorFn] = {
    "brick": _gen_brick,
    "cobblestone": _gen_cobblestone,
    "ashlar_stone": _gen_ashlar_stone,
    "granite": _gen_granite,
    "marble": _gen_marble,
    "slate_shingles": _gen_slate_shingles,
    "terracotta_tiles": _gen_terracotta_tiles,
    "concrete": _gen_concrete,
    "flagstone": _gen_flagstone,
    "kerb_granite": _gen_kerb_granite,
    "limestone": _gen_limestone,
    "sandstone": _gen_sandstone,
    "asphalt": _gen_asphalt,
    "gravel": _gen_gravel,
    "soil": _gen_soil,
    "grass_turf": _gen_grass_turf,
    "bark": _gen_bark,
    "hedge_foliage": _gen_hedge_foliage,
    "wood_planks": _gen_wood_planks,
    "wood_grain": _gen_wood_grain,
    "oak": partial(_timber, "oak"),
    "pine": partial(_timber, "pine"),
    "birch": partial(_timber, "birch"),
    "walnut": partial(_timber, "walnut"),
    "cedar": partial(_timber, "cedar"),
    "plywood": partial(_timber, "plywood"),
    "thatch": _gen_thatch,
    "cardboard": _gen_cardboard,
    "brushed_metal": _gen_brushed_metal,
    "cast_iron": _gen_cast_iron,
    "brass": lambda s, p, r: _gen_brushed_metal(s, p, r, default_hex="#c9a94f", default_rough=0.28),
    "copper": _gen_copper,
    "bronze": lambda s, p, r: _gen_brushed_metal(s, p, r, default_hex="#8d6a3e", default_rough=0.34),
    "gold_metal": lambda s, p, r: _gen_brushed_metal(s, p, r, default_hex="#e6c15a", default_rough=0.22),
    "silver_metal": lambda s, p, r: _gen_brushed_metal(s, p, r, default_hex="#d6d8db", default_rough=0.20),
    "enamel": _gen_enamel,
    "plaster": _gen_plaster,
    "porcelain": _gen_porcelain,
    "glass": _gen_glass,
    "fabric_weave": _gen_fabric_weave,
    "leather": _gen_leather,
    "plastic": _gen_plastic,
    "rubber": _gen_rubber,
}


def list_procedural_materials() -> tuple[str, ...]:
    """Return sorted names of all built-in pure-Python procedural PBR material generators."""
    return tuple(sorted(PROCEDURAL_MATERIALS))


def generate_pbr(
    name: str,
    size: int = 256,
    *,
    colour: str | None = None,
    secondary_colour: str | None = None,
    roughness: float | None = None,
    metallic: float | None = None,
    scale: float = 1.0,
    wear: float = 0.2,
    normal_strength: float = 1.0,
    seed: int = 0,
) -> PBRMaps:
    """Generate seamless square PBR texture maps for `name` deterministically from `seed`."""
    key = name.strip().lower()
    if key not in PROCEDURAL_MATERIALS:
        known = ", ".join(list_procedural_materials())
        raise ValueError(f"Unknown procedural material {name!r}. Known: {known}.")
    if size < 16 or size > 2048:
        raise ValueError(f"Texture size must be 16..2048 pixels, not {size}.")
    params = PBRTextureParams(
        generator=key,
        colour=colour,
        secondary_colour=secondary_colour,
        roughness=roughness,
        metallic=metallic,
        scale=scale,
        wear=max(0.0, min(1.0, wear)),
        normal_strength=max(0.1, min(4.0, normal_strength)),
        seed=seed,
    )
    rng = np.random.default_rng(abs(int(seed)) + 1)
    return PROCEDURAL_MATERIALS[key](size, params, rng)


# ---- glTF 2.0 texture embedding --------------------------------------------------------------------------------------


def _encode_image(img: Image.Image, fmt: Literal["png", "jpeg"], quality: int) -> tuple[bytes, str]:
    buf = io.BytesIO()
    if fmt == "jpeg":
        img.convert("RGB").save(buf, format="JPEG", quality=quality, optimize=True)
        return buf.getvalue(), "image/jpeg"
    img.save(buf, format="PNG", compress_level=6)
    return buf.getvalue(), "image/png"


def _read_indices_accessor(doc: dict[str, Any], binary: bytearray, acc_idx: int) -> NDArray[np.int64]:
    acc = doc["accessors"][acc_idx]
    bv = doc["bufferViews"][acc["bufferView"]]
    start = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
    count = int(acc["count"])
    comp = int(acc["componentType"])
    dtype_map = {5121: "<u1", 5123: "<u2", 5125: "<u4"}
    if comp not in dtype_map:
        raise ValueError(f"Unsupported glTF index componentType: {comp}")
    return np.frombuffer(binary, dtype=dtype_map[comp], count=count, offset=start).astype(np.int64)


def _triangle_vertex_normals(positions: NDArray[np.float32], indices: NDArray[np.int64] | None) -> NDArray[np.float32]:
    out = np.zeros_like(positions, dtype=np.float32)
    if indices is None:
        tri_count = len(positions) // 3
        tris = np.arange(tri_count * 3, dtype=np.int64).reshape(tri_count, 3)
    else:
        tri_count = len(indices) // 3
        tris = indices[: tri_count * 3].reshape(tri_count, 3)
    if tri_count > 0:
        p0 = positions[tris[:, 0]]
        p1 = positions[tris[:, 1]]
        p2 = positions[tris[:, 2]]
        fn = np.cross(p1 - p0, p2 - p0)
        np.add.at(out, tris[:, 0], fn)
        np.add.at(out, tris[:, 1], fn)
        np.add.at(out, tris[:, 2], fn)
    mag = np.linalg.norm(out, axis=1)
    degenerate = mag <= 1e-12
    out[degenerate] = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    return out


def _box_uv_from_positions(
    positions: NDArray[np.float32],
    normals: NDArray[np.float32] | None,
    uv_scale: float,
    indices: NDArray[np.int64] | None = None,
) -> NDArray[np.float32]:
    if normals is not None and len(normals) == len(positions):
        an = np.abs(normals)
    else:
        an = np.abs(_triangle_vertex_normals(positions, indices))
    use_x = (an[:, 0] >= an[:, 1]) & (an[:, 0] >= an[:, 2])
    use_y = (~use_x) & (an[:, 1] >= an[:, 2])
    u = np.where(use_x, positions[:, 2], np.where(use_y, positions[:, 0], positions[:, 0]))
    v = np.where(use_x, positions[:, 1], np.where(use_y, positions[:, 2], positions[:, 1]))
    return (np.stack((u, v), axis=-1) * np.float32(uv_scale)).astype(np.float32)


def _read_vec3_accessor(doc: dict[str, Any], binary: bytearray, acc_idx: int) -> NDArray[np.float32]:
    acc = doc["accessors"][acc_idx]
    bv = doc["bufferViews"][acc["bufferView"]]
    start = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
    count = int(acc["count"])
    stride = int(bv.get("byteStride") or 12)
    if stride == 12:
        return np.frombuffer(binary, dtype="<f4", count=count * 3, offset=start).reshape(count, 3).copy()
    out = np.empty((count, 3), dtype=np.float32)
    for i in range(count):
        out[i] = np.frombuffer(binary, dtype="<f4", count=3, offset=start + i * stride)
    return out


def apply_pbr_textures(
    glb: bytes,
    material_maps: Mapping[str, PBRMaps],
    *,
    uv_scale: float = 1.0,
    albedo_format: Literal["png", "jpeg"] = "jpeg",
    jpeg_quality: int = 88,
) -> bytes:
    """Embed seamless PBR textures (`albedo`, `normal`, packed `ORM`) onto named materials in a GLB."""
    if not material_maps:
        return glb
    doc, raw_bin = gltf.split_glb(glb)
    materials: list[dict[str, Any]] = doc.get("materials", [])
    matched_indices = {i: m["name"] for i, m in enumerate(materials) if m.get("name") in material_maps}
    if not matched_indices:
        return glb
    buffers: list[dict[str, Any]] = doc.get("buffers", [])
    if not buffers or "uri" in buffers[0]:
        raise ValueError("apply_pbr_textures requires a packed GLB whose buffer 0 has no external URI.")

    binary = bytearray(raw_bin)
    views: list[dict[str, Any]] = doc.setdefault("bufferViews", [])
    accessors: list[dict[str, Any]] = doc.setdefault("accessors", [])
    images: list[dict[str, Any]] = doc.setdefault("images", [])
    textures: list[dict[str, Any]] = doc.setdefault("textures", [])
    samplers: list[dict[str, Any]] = doc.setdefault("samplers", [])

    def append_chunk(payload: bytes, *, target: int | None = None) -> int:
        binary.extend(b"\x00" * (-len(binary) % 4))
        off = len(binary)
        binary.extend(payload)
        view: dict[str, Any] = {"buffer": 0, "byteOffset": off, "byteLength": len(payload)}
        if target is not None:
            view["target"] = target
        views.append(view)
        return len(views) - 1

    sampler_idx = len(samplers)
    samplers.append(
        {
            "magFilter": _LINEAR,
            "minFilter": _LINEAR_MIPMAP_LINEAR,
            "wrapS": _REPEAT,
            "wrapT": _REPEAT,
        }
    )

    def add_image_tex(img: Image.Image, fmt: Literal["png", "jpeg"]) -> int:
        payload, mime = _encode_image(img, fmt, jpeg_quality)
        bv_idx = append_chunk(payload)
        img_idx = len(images)
        images.append({"bufferView": bv_idx, "mimeType": mime})
        tex_idx = len(textures)
        textures.append({"sampler": sampler_idx, "source": img_idx})
        return tex_idx

    # Auto-generate box-projected TEXCOORD_0 for any matched primitive that lacks UVs.
    for mesh in doc.get("meshes", []):
        for prim in mesh.get("primitives", []):
            if prim.get("material") not in matched_indices:
                continue
            attrs: dict[str, Any] = prim.setdefault("attributes", {})
            if "TEXCOORD_0" in attrs or "POSITION" not in attrs:
                continue
            pos = _read_vec3_accessor(doc, binary, int(attrs["POSITION"]))
            nrm = _read_vec3_accessor(doc, binary, int(attrs["NORMAL"])) if "NORMAL" in attrs else None
            idx = (
                _read_indices_accessor(doc, binary, int(prim["indices"])) if nrm is None and "indices" in prim else None
            )
            uvs = _box_uv_from_positions(pos, nrm, uv_scale, indices=idx)
            bv_idx = append_chunk(uvs.astype("<f4").tobytes(), target=34962)
            acc_idx = len(accessors)
            accessors.append({"bufferView": bv_idx, "componentType": 5126, "count": len(uvs), "type": "VEC2"})
            attrs["TEXCOORD_0"] = acc_idx

    # Embed textures once per unique PBRMaps name referenced by materials.
    for mat_idx, mat_name in matched_indices.items():
        maps = material_maps[mat_name]
        alb_tex = add_image_tex(maps.albedo_image(), albedo_format)
        # Normal and ORM maps are always lossless PNG so tangent directions and metal/rough channels stay exact.
        nrm_tex = add_image_tex(maps.normal_image(), "png")
        orm_tex = add_image_tex(maps.metallic_roughness_image(), "png")
        mat = materials[mat_idx]
        pbr: dict[str, Any] = mat.setdefault("pbrMetallicRoughness", {})
        old_factor = pbr.get("baseColorFactor", [1.0, 1.0, 1.0, 1.0])
        alpha = float(old_factor[3]) if len(old_factor) >= 4 else 1.0
        pbr["baseColorFactor"] = [1.0, 1.0, 1.0, alpha]
        pbr["metallicFactor"] = 1.0
        pbr["roughnessFactor"] = 1.0
        pbr["baseColorTexture"] = {"index": alb_tex}
        pbr["metallicRoughnessTexture"] = {"index": orm_tex}
        mat["normalTexture"] = {"index": nrm_tex}
        mat["occlusionTexture"] = {"index": orm_tex, "strength": 0.85}

    binary.extend(b"\x00" * (-len(binary) % 4))
    doc["buffers"][0]["byteLength"] = len(binary)
    return gltf.join_glb(doc, bytes(binary))


def render_material_swatch_glb(maps: PBRMaps, *, shape: Literal["sphere", "cube"] = "sphere") -> bytes:
    """Build a 1-metre sphere or cube GLB wrapped in `maps` for quick preview via `still.draw`."""
    scene = SceneBuilder()
    scene.define_material(MaterialSpec("swatch", "#ffffff", roughness=0.5))
    node = scene.add_node("swatch")
    mb: MeshBuilder = scene.mesh(node, "swatch")
    if shape == "cube":
        mb.add_beveled_box((0.0, 0.5, 0.0), (0.95, 0.95, 0.95), 0.06, uv_scale=1.0)
    else:
        mb.add_sphere((0.0, 0.5, 0.0), 0.48, segments=28, rings=18, smooth=True, uv_scale=1.0)
    scene.ground_and_center()
    raw = scene.to_glb(physics_static=False)
    return apply_pbr_textures(raw, {"swatch": maps})
