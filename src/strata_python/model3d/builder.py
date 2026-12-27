"""Pure-Python + numpy procedural glTF 2.0 mesh and scene builder (right-handed, Y-up, metres, `+Z` front).

Produces clean, deterministic self-contained GLB files with:
- flat PBR materials (no textures, no vertex colours) so `strata_python.colours.recolour_glb` and
  `strata_python.materials.with_materials` work directly;
- world-space metre UVs (`TEXCOORD_0`) so Infinigen texture baking and WGSL looks render without stretching;
- named hierarchical glTF nodes with optional per-part rigid-body physics, `KHR_implicit_shapes` box or convex-hull
  colliders, `KHR_physics_rigid_bodies` joints (`fixed`, `hinge`, `slide`, `spin`), structural `breakForce` metadata
  and a `"move"` animation clip exercising moving joints.

Needs only the `model3d` extra (`numpy`), with zero Blender dependency."""

from __future__ import annotations

import math
import struct
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from strata_python.colours import Part, check_parts, hex_value
from strata_python.film_looks import srgb_to_linear
from strata_python.model3d import gltf
from strata_python.model3d.slim import slim

SHAPES_EXT = "KHR_implicit_shapes"
PHYSICS_EXT = "KHR_physics_rigid_bodies"
EMISSIVE_STRENGTH_EXT = "KHR_materials_emissive_strength"

Vec3 = tuple[float, float, float]
Vec2 = tuple[float, float]
Quat = tuple[float, float, float, float]
Facing = Literal["pz", "nz", "px", "nx"]
Axis = Literal["x", "y", "z"]
JointKind = Literal["fixed", "hinge", "slide", "spin"]
ColliderKind = Literal["box", "convex_hull", "none"]
RoofStyle = Literal["gable", "hip", "gambrel", "mansard", "shed", "pyramid"]

_EPS = 1e-9
_UP: Vec3 = (0.0, 1.0, 0.0)


def _sub(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _add(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _scale_v(a: Vec3, s: float) -> Vec3:
    return (a[0] * s, a[1] * s, a[2] * s)


def _cross(a: Vec3, b: Vec3) -> Vec3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _length(v: Vec3) -> float:
    return math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])


def _norm(v: Vec3) -> Vec3:
    length = _length(v)
    if length <= _EPS:
        return _UP
    return (v[0] / length, v[1] / length, v[2] / length)


def _rot_vec(v: Vec3, rx: float, ry: float, rz: float) -> Vec3:
    x, y, z = v
    if rx:
        c, s = math.cos(rx), math.sin(rx)
        y, z = y * c - z * s, y * s + z * c
    if ry:
        c, s = math.cos(ry), math.sin(ry)
        x, z = x * c + z * s, -x * s + z * c
    if rz:
        c, s = math.cos(rz), math.sin(rz)
        x, y = x * c - y * s, x * s + y * c
    return (x, y, z)


def _quat_align_x(axis: Vec3) -> Quat:
    """Quaternion `(x, y, z, w)` rotating `+X` onto unit `axis` (KHR joint limits act on local `+X`)."""
    u = _norm(axis)
    dot = max(-1.0, min(1.0, u[0]))
    if dot > 1.0 - 1e-7:
        return (0.0, 0.0, 0.0, 1.0)
    if dot < -1.0 + 1e-7:
        return (0.0, 1.0, 0.0, 0.0)
    c = _cross((1.0, 0.0, 0.0), u)
    w = 1.0 + dot
    mag = math.sqrt(c[0] * c[0] + c[1] * c[1] + c[2] * c[2] + w * w)
    return (c[0] / mag, c[1] / mag, c[2] / mag, w / mag)


def _quat_axis_angle(axis: Vec3, angle: float) -> Quat:
    u = _norm(axis)
    half = angle * 0.5
    s = math.sin(half)
    return (u[0] * s, u[1] * s, u[2] * s, math.cos(half))


def _quat_norm(q: Quat) -> Quat:
    mag = math.sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3])
    if mag <= _EPS:
        return (0.0, 0.0, 0.0, 1.0)
    return (q[0] / mag, q[1] / mag, q[2] / mag, q[3] / mag)


def _quat_conj(q: Quat) -> Quat:
    return (-q[0], -q[1], -q[2], q[3])


def _quat_mul(a: Quat, b: Quat) -> Quat:
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    )


def _quat_rot_vec(q: Quat, v: Vec3) -> Vec3:
    qn = _quat_norm(q)
    r = _quat_mul(_quat_mul(qn, (v[0], v[1], v[2], 0.0)), _quat_conj(qn))
    return (r[0], r[1], r[2])


def _quat_to_mat3(q: Quat) -> NDArray[np.float64]:
    x, y, z, w = _quat_norm(q)
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _mat3_to_quat(r: NDArray[np.float64]) -> Quat:
    trace = float(r[0, 0] + r[1, 1] + r[2, 2])
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        return _quat_norm(
            (float(r[2, 1] - r[1, 2]) / s, float(r[0, 2] - r[2, 0]) / s, float(r[1, 0] - r[0, 1]) / s, 0.25 * s)
        )
    if r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = math.sqrt(1.0 + float(r[0, 0] - r[1, 1] - r[2, 2])) * 2.0
        return _quat_norm(
            (0.25 * s, float(r[0, 1] + r[1, 0]) / s, float(r[0, 2] + r[2, 0]) / s, float(r[2, 1] - r[1, 2]) / s)
        )
    if r[1, 1] > r[2, 2]:
        s = math.sqrt(1.0 + float(r[1, 1] - r[0, 0] - r[2, 2])) * 2.0
        return _quat_norm(
            (float(r[0, 1] + r[1, 0]) / s, 0.25 * s, float(r[1, 2] + r[2, 1]) / s, float(r[0, 2] - r[2, 0]) / s)
        )
    s = math.sqrt(1.0 + float(r[2, 2] - r[0, 0] - r[1, 1])) * 2.0
    return _quat_norm(
        (float(r[0, 2] + r[2, 0]) / s, float(r[1, 2] + r[2, 1]) / s, 0.25 * s, float(r[1, 0] - r[0, 1]) / s)
    )


def _trs_matrix(translation: Vec3, rotation: Quat | None, scale: Vec3 | None) -> NDArray[np.float64]:
    out = np.eye(4, dtype=np.float64)
    rot = _quat_to_mat3(rotation) if rotation is not None else np.eye(3, dtype=np.float64)
    if scale is not None:
        out[:3, :3] = rot * np.array(scale, dtype=np.float64)
    else:
        out[:3, :3] = rot
    out[:3, 3] = translation
    return out


def _decompose_trs(m: NDArray[np.float64]) -> tuple[Vec3, Quat, Vec3] | None:
    lin = m[:3, :3]
    c0 = lin[:, 0]
    c1 = lin[:, 1]
    c2 = lin[:, 2]
    sx = float(np.linalg.norm(c0))
    sy = float(np.linalg.norm(c1))
    sz = float(np.linalg.norm(c2))
    if sx <= _EPS or sy <= _EPS or sz <= _EPS:
        return None
    u0, u1, u2 = c0 / sx, c1 / sy, c2 / sz
    if abs(float(np.dot(u0, u1))) > 1e-4 or abs(float(np.dot(u0, u2))) > 1e-4 or abs(float(np.dot(u1, u2))) > 1e-4:
        return None
    r = np.column_stack((u0, u1, u2))
    if float(np.linalg.det(r)) < 0.0:
        r[:, 0] = -r[:, 0]
        sx = -sx
    t: Vec3 = (float(m[0, 3]), float(m[1, 3]), float(m[2, 3]))
    return t, _mat3_to_quat(r), (sx, sy, sz)


def _mat_point(m: NDArray[np.float64], p: Vec3) -> Vec3:
    out = m[:3, :3] @ np.array(p, dtype=np.float64) + m[:3, 3]
    return (float(out[0]), float(out[1]), float(out[2]))


def _mat_dir(m: NDArray[np.float64], v: Vec3) -> Vec3:
    out = m[:3, :3] @ np.array(v, dtype=np.float64)
    return (float(out[0]), float(out[1]), float(out[2]))


def _is_identity_mat(m: NDArray[np.float64]) -> bool:
    return bool(np.allclose(m, np.eye(4, dtype=np.float64), atol=1e-7))


def _is_identity_rot_scale(m: NDArray[np.float64]) -> bool:
    return bool(np.allclose(m[:3, :3], np.eye(3, dtype=np.float64), atol=1e-7))


def _uv_basis(normal: Vec3) -> tuple[Vec3, Vec3]:
    """Orthonormal tangent axes for projecting world coordinates onto a face plane (metre-scaled UVs)."""
    ref: Vec3 = _UP if abs(normal[1]) < 0.9 else (0.0, 0.0, 1.0)
    u = _norm(_cross(ref, normal))
    v = _norm(_cross(normal, u))
    return u, v


def _project_uv(p: Vec3, u_axis: Vec3, v_axis: Vec3, uv_scale: float) -> Vec2:
    return (_dot(p, u_axis) * uv_scale, _dot(p, v_axis) * uv_scale)


def _signed_area_2d(poly: Sequence[Vec2]) -> float:
    total = 0.0
    n = len(poly)
    for i in range(n):
        x0, y0 = poly[i]
        x1, y1 = poly[(i + 1) % n]
        total += x0 * y1 - x1 * y0
    return 0.5 * total


def _triangulate_2d(poly: Sequence[Vec2]) -> list[tuple[int, int, int]]:
    """Ear-clipping triangulation of a simple 2D polygon (handles convex and concave L/T/U footprints)."""
    n = len(poly)
    if n < 3:
        return []
    order = list(range(n)) if _signed_area_2d(poly) >= 0.0 else list(reversed(range(n)))
    tris: list[tuple[int, int, int]] = []

    def cross2(a: Vec2, b: Vec2, c: Vec2) -> float:
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    def inside(p: Vec2, a: Vec2, b: Vec2, c: Vec2) -> bool:
        return cross2(a, b, p) >= -_EPS and cross2(b, c, p) >= -_EPS and cross2(c, a, p) >= -_EPS

    guard = n * n + 10
    while len(order) > 3 and guard > 0:
        guard -= 1
        clipped = False
        m = len(order)
        for i in range(m):
            ia, ib, ic = order[(i - 1) % m], order[i], order[(i + 1) % m]
            a, b, c = poly[ia], poly[ib], poly[ic]
            if cross2(a, b, c) <= _EPS:
                continue
            if any(inside(poly[j], a, b, c) for j in order if j not in (ia, ib, ic)):
                continue
            tris.append((ia, ib, ic))
            del order[i]
            clipped = True
            break
        if not clipped:
            break
    if len(order) == 3:
        tris.append((order[0], order[1], order[2]))
    return tris


def _welded(
    positions: Sequence[Vec3], normals: Sequence[Vec3], uvs: Sequence[Vec2], indices: Sequence[int]
) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.float32], list[int]]:
    """One vertex for every corner that is alike in place, normal and UV as written (32 bit): the same triangles from
    fewer numbers. Vertices stay in the order they first come, so a scene still exports to the same bytes."""
    every = np.hstack([np.asarray(v, dtype="<f4") for v in (positions, normals, uvs)])
    _, first, which = np.unique(every, axis=0, return_index=True, return_inverse=True)
    order = np.argsort(first)
    kept = every[first[order]]
    renumbered = np.argsort(order)[which.reshape(-1)]
    return kept[:, :3], kept[:, 3:6], kept[:, 6:], renumbered[np.asarray(indices, dtype=np.int64)].tolist()


def _round_num(value: float) -> float:
    return float(f"{value:.6g}") + 0.0  # normalise -0.0 for byte determinism


def wall_frame(origin: Vec3, facing: Facing) -> tuple[Vec3, Vec3, Vec3]:
    """Map local wall coords `(u_along, v_up, w_out)` to world basis vectors `(u_dir, v_dir, n_dir)`."""
    if facing == "pz":
        return (1.0, 0.0, 0.0), _UP, (0.0, 0.0, 1.0)
    if facing == "nz":
        return (-1.0, 0.0, 0.0), _UP, (0.0, 0.0, -1.0)
    if facing == "px":
        return (0.0, 0.0, -1.0), _UP, (1.0, 0.0, 0.0)
    return (0.0, 0.0, 1.0), _UP, (-1.0, 0.0, 0.0)


def wall_point(origin: Vec3, u_dir: Vec3, v_dir: Vec3, n_dir: Vec3, u: float, v: float, w: float) -> Vec3:
    """Convert wall-local `(u, v, w)` coordinates to world space."""
    return (
        origin[0] + u_dir[0] * u + v_dir[0] * v + n_dir[0] * w,
        origin[1] + u_dir[1] * u + v_dir[1] * v + n_dir[1] * w,
        origin[2] + u_dir[2] * u + v_dir[2] * v + n_dir[2] * w,
    )


def wall_box(
    mesh: MeshBuilder,
    origin: Vec3,
    facing: Facing,
    u0: float,
    u1: float,
    v0: float,
    v1: float,
    w0: float,
    w1: float,
    *,
    uv_scale: float = 1.0,
    bevel: float = 0.0,
) -> None:
    """Add an oriented box expressed in wall-local coordinates `(u, v, w)`."""
    u_dir, v_dir, n_dir = wall_frame(origin, facing)
    cx, cy, cz = wall_point(origin, u_dir, v_dir, n_dir, (u0 + u1) * 0.5, (v0 + v1) * 0.5, (w0 + w1) * 0.5)
    su, sv, sw = abs(u1 - u0), abs(v1 - v0), abs(w1 - w0)
    if facing in ("pz", "nz"):
        size: Vec3 = (su, sv, sw)
    else:
        size = (sw, sv, su)
    if bevel > 0.0:
        mesh.add_beveled_box((cx, cy, cz), size, bevel, uv_scale=uv_scale)
    else:
        mesh.add_box((cx, cy, cz), size, uv_scale=uv_scale)


@dataclass(frozen=True)
class MaterialSpec:
    """Flat PBR material descriptor (`colour` and optional `emissive` are sRGB `#rrggbb`)."""

    name: str
    colour: str
    metallic: float = 0.0
    roughness: float = 0.8
    alpha: float = 1.0
    emissive: str | None = None
    emissive_strength: float = 1.0
    double_sided: bool = False

    def __post_init__(self) -> None:
        if not self.name or len(self.name) > 80:
            raise ValueError(f"Material name must be 1..80 characters, not {self.name!r}.")
        hex_value(self.colour)
        if self.emissive is not None:
            hex_value(self.emissive)
        if not (0.0 <= self.metallic <= 1.0):
            raise ValueError(f"metallic must be 0..1, not {self.metallic}.")
        if not (0.0 <= self.roughness <= 1.0):
            raise ValueError(f"roughness must be 0..1, not {self.roughness}.")
        if not (0.0 <= self.alpha <= 1.0):
            raise ValueError(f"alpha must be 0..1, not {self.alpha}.")
        if self.emissive_strength < 0.0:
            raise ValueError(f"emissive_strength must be >= 0, not {self.emissive_strength}.")

    def to_gltf(self) -> dict[str, Any]:
        c = hex_value(self.colour)
        rgb = [srgb_to_linear(int(c[i : i + 2], 16) / 255.0) for i in (1, 3, 5)]
        mat: dict[str, Any] = {
            "name": self.name,
            "pbrMetallicRoughness": {
                "baseColorFactor": [_round_num(rgb[0]), _round_num(rgb[1]), _round_num(rgb[2]), _round_num(self.alpha)],
                "metallicFactor": _round_num(self.metallic),
                "roughnessFactor": _round_num(self.roughness),
            },
        }
        if self.alpha < 0.999:
            mat["alphaMode"] = "BLEND"
        if self.emissive is not None:
            ec = hex_value(self.emissive)
            ergb = [srgb_to_linear(int(ec[i : i + 2], 16) / 255.0) for i in (1, 3, 5)]
            mat["emissiveFactor"] = [_round_num(ergb[0]), _round_num(ergb[1]), _round_num(ergb[2])]
            if abs(self.emissive_strength - 1.0) > 1e-4:
                mat["extensions"] = {EMISSIVE_STRENGTH_EXT: {"emissiveStrength": _round_num(self.emissive_strength)}}
        if self.double_sided:
            mat["doubleSided"] = True
        return mat


@dataclass(frozen=True)
class Opening:
    """Rectangular or arched-top opening in local wall coordinates (`0..width` across, `0..height` up)."""

    x0: float
    y0: float
    x1: float
    y1: float
    arch_height: float = 0.0
    arch_segments: int = 8

    def __post_init__(self) -> None:
        if self.x1 <= self.x0 or self.y1 <= self.y0:
            raise ValueError(f"Opening bounds must have positive width and height: {self!r}.")
        if self.arch_height < 0.0 or self.arch_height >= (self.y1 - self.y0):
            raise ValueError(f"Opening arch_height must be in [0, height): {self!r}.")
        if self.arch_segments < 2:
            raise ValueError(f"Opening arch_segments must be >= 2: {self.arch_segments}.")


@dataclass(frozen=True)
class RoofGeometry:
    """Summary of a generated roof so chimneys, dormers, and gables can sit flush against it."""

    eave_y: float
    ridge_y: float
    half_w: float
    half_d: float
    slope_rad: float
    style: RoofStyle
    axis: Literal["x", "z"]
    ridge_half_len: float = 0.0

    def height_at(self, x: float, z: float) -> float:
        """Approximate outer roof surface Y at local plan coordinates `(x, z)`."""
        rise = self.ridge_y - self.eave_y
        if self.style == "shed":
            t = max(0.0, min(1.0, (self.half_d - z) / max(2.0 * self.half_d, _EPS)))
            return self.eave_y + rise * t
        if self.style == "pyramid":
            frac_x = abs(x) / max(self.half_w, _EPS)
            frac_z = abs(z) / max(self.half_d, _EPS)
            t = max(0.0, 1.0 - max(frac_x, frac_z))
            return self.eave_y + rise * t
        if self.style == "hip":
            if self.axis == "x":
                rlen = max(0.0, self.ridge_half_len)
                frac_side = abs(z) / max(self.half_d, _EPS)
                end_span = self.half_w - rlen
                frac_end = (max(0.0, abs(x) - rlen) / end_span) if end_span > _EPS else (0.0 if abs(x) <= rlen else 1.0)
            else:
                rlen = max(0.0, self.ridge_half_len)
                frac_side = abs(x) / max(self.half_w, _EPS)
                end_span = self.half_d - rlen
                frac_end = (max(0.0, abs(z) - rlen) / end_span) if end_span > _EPS else (0.0 if abs(z) <= rlen else 1.0)
            t = max(0.0, 1.0 - max(frac_side, frac_end))
            return self.eave_y + rise * t
        if self.style == "mansard":
            fx = abs(x) / max(self.half_w, _EPS)
            fz = abs(z) / max(self.half_d, _EPS)
            d = max(fx, fz)
            if d <= 0.68:
                return self.ridge_y
            return self.eave_y + rise * max(0.0, (1.0 - d) / 0.32)
        dist = abs(z) / max(self.half_d, _EPS) if self.axis == "x" else abs(x) / max(self.half_w, _EPS)
        if self.style == "gambrel":
            if dist <= 0.45:
                return self.eave_y + rise * (1.0 - (dist / 0.45) * 0.35)
            return self.eave_y + rise * 0.65 * max(0.0, (1.0 - dist) / 0.55)
        return self.eave_y + rise * max(0.0, 1.0 - dist)


@dataclass(frozen=True)
class PhysicsJoint:
    """Rigid-body constraint connecting `parent` and `child` parts in world rest coordinates."""

    name: str
    kind: JointKind
    parent: str
    child: str
    origin: Vec3 = (0.0, 0.0, 0.0)
    axis: Vec3 = (0.0, 1.0, 0.0)
    lower: float = 0.0
    upper: float = 0.0
    break_force: float | None = None
    break_torque: float | None = None


@dataclass(frozen=True)
class PartMeta:
    """Structured metadata for one physics-enabled part, suitable for damage, physics or inspection."""

    name: str
    parent: str | None
    role: str
    mass_kg: float
    joint_kind: JointKind | None
    breakable: bool
    break_force: float | None
    bounds_min: Vec3
    bounds_max: Vec3
    triangles: int


class MeshBuilder:
    """Accumulates triangles for one `(node, material)` primitive with outward CCW winding."""

    def __init__(self) -> None:
        self.positions: list[Vec3] = []
        self.normals: list[Vec3] = []
        self.uvs: list[Vec2] = []
        self.indices: list[int] = []

    def empty(self) -> bool:
        return not self.indices

    def bounds(self) -> tuple[Vec3, Vec3]:
        if not self.positions:
            return ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
        xs = [p[0] for p in self.positions]
        ys = [p[1] for p in self.positions]
        zs = [p[2] for p in self.positions]
        return ((min(xs), min(ys), min(zs)), (max(xs), max(ys), max(zs)))

    def volume_estimate(self) -> float:
        """Estimate volume (m³) via signed tetrahedra when closed, falling back to AABB volume when open/degenerate."""
        if not self.indices:
            return 0.0
        pos = self.positions
        idx = self.indices
        edges: dict[tuple[tuple[int, int, int], tuple[int, int, int]], int] = {}

        def vkey(p: Vec3) -> tuple[int, int, int]:
            return (round(p[0] * 1e5), round(p[1] * 1e5), round(p[2] * 1e5))

        for i in range(0, len(idx) - 2, 3):
            ka, kb, kc = vkey(pos[idx[i]]), vkey(pos[idx[i + 1]]), vkey(pos[idx[i + 2]])
            if ka == kb or kb == kc or kc == ka:
                continue
            for edge in ((ka, kb), (kb, kc), (kc, ka)):
                edges[edge] = edges.get(edge, 0) + 1
        is_closed = bool(edges) and all(edges.get((v, u), 0) == count for (u, v), count in edges.items())
        if is_closed:
            p0 = pos[idx[0]]
            total = 0.0
            for i in range(0, len(idx) - 2, 3):
                a = _sub(pos[idx[i]], p0)
                b = _sub(pos[idx[i + 1]], p0)
                c = _sub(pos[idx[i + 2]], p0)
                total += _dot(a, _cross(b, c))
            vol = abs(total) / 6.0
            if vol > 1e-6:
                return vol
        lo, hi = self.bounds()
        return max(hi[0] - lo[0], 0.01) * max(hi[1] - lo[1], 0.01) * max(hi[2] - lo[2], 0.01)

    def add_triangle(
        self,
        p0: Vec3,
        p1: Vec3,
        p2: Vec3,
        *,
        normals: tuple[Vec3, Vec3, Vec3] | None = None,
        uvs: tuple[Vec2, Vec2, Vec2] | None = None,
        uv_scale: float = 1.0,
    ) -> None:
        face_n = _norm(_cross(_sub(p1, p0), _sub(p2, p0)))
        if normals is None:
            normals = (face_n, face_n, face_n)
        if uvs is None:
            ua, va = _uv_basis(face_n)
            uvs = (
                _project_uv(p0, ua, va, uv_scale),
                _project_uv(p1, ua, va, uv_scale),
                _project_uv(p2, ua, va, uv_scale),
            )
        base = len(self.positions)
        self.positions.extend((p0, p1, p2))
        self.normals.extend(normals)
        self.uvs.extend(uvs)
        self.indices.extend((base, base + 1, base + 2))

    def add_quad(
        self,
        p0: Vec3,
        p1: Vec3,
        p2: Vec3,
        p3: Vec3,
        *,
        uv_scale: float = 1.0,
        flip: bool = False,
        uvs: tuple[Vec2, Vec2, Vec2, Vec2] | None = None,
    ) -> None:
        if flip:
            p1, p3 = p3, p1
            if uvs is not None:
                uvs = (uvs[0], uvs[3], uvs[2], uvs[1])
        face_n = _norm(_cross(_sub(p1, p0), _sub(p2, p0)))
        if uvs is None:
            ua, va = _uv_basis(face_n)
            uvs = (
                _project_uv(p0, ua, va, uv_scale),
                _project_uv(p1, ua, va, uv_scale),
                _project_uv(p2, ua, va, uv_scale),
                _project_uv(p3, ua, va, uv_scale),
            )
        base = len(self.positions)
        self.positions.extend((p0, p1, p2, p3))
        self.normals.extend((face_n, face_n, face_n, face_n))
        self.uvs.extend(uvs)
        self.indices.extend((base, base + 1, base + 2, base, base + 2, base + 3))

    def add_polygon(
        self,
        points: Sequence[Vec3],
        *,
        normal: Vec3 | None = None,
        uv_scale: float = 1.0,
        flip: bool = False,
    ) -> None:
        if len(points) < 3:
            return
        pts = list(reversed(points)) if flip else list(points)
        n = normal or _norm(_cross(_sub(pts[1], pts[0]), _sub(pts[2], pts[0])))
        ua, va = _uv_basis(n)
        pts_2d = [_project_uv(p, ua, va, 1.0) for p in pts]
        for ia, ib, ic in _triangulate_2d(pts_2d):
            a, b, c = pts[ia], pts[ib], pts[ic]
            if _dot(_cross(_sub(b, a), _sub(c, a)), n) < 0.0:
                b, c = c, b
            self.add_triangle(a, b, c, normals=(n, n, n), uv_scale=uv_scale)

    def merge(
        self,
        other: MeshBuilder,
        *,
        offset: Vec3 = (0.0, 0.0, 0.0),
        rotate_x: float = 0.0,
        rotate_y: float = 0.0,
        rotate_z: float = 0.0,
        scale: float | Vec3 = 1.0,
    ) -> None:
        sx, sy, sz = (scale, scale, scale) if isinstance(scale, (int, float)) else scale
        src_positions = list(other.positions)
        src_normals = list(other.normals)
        src_uvs = list(other.uvs)
        src_indices = list(other.indices)

        def inv_s(s: float) -> float:
            if abs(s) > _EPS:
                return 1.0 / s
            return math.copysign(1.0 / _EPS, s if s != 0.0 else 1.0)

        inv_sx, inv_sy, inv_sz = inv_s(sx), inv_s(sy), inv_s(sz)
        base = len(self.positions)
        for p in src_positions:
            rp = _rot_vec((p[0] * sx, p[1] * sy, p[2] * sz), rotate_x, rotate_y, rotate_z)
            self.positions.append(_add(rp, offset))
        for n in src_normals:
            rn = _rot_vec((n[0] * inv_sx, n[1] * inv_sy, n[2] * inv_sz), rotate_x, rotate_y, rotate_z)
            self.normals.append(_norm(rn))
        self.uvs.extend(src_uvs)
        if sx * sy * sz < 0.0:
            for i in range(0, len(src_indices) - 2, 3):
                self.indices.extend((src_indices[i] + base, src_indices[i + 2] + base, src_indices[i + 1] + base))
        else:
            self.indices.extend(i + base for i in src_indices)

    def translate(self, dx: float, dy: float, dz: float) -> None:
        self.positions = [(p[0] + dx, p[1] + dy, p[2] + dz) for p in self.positions]

    def transform_matrix(self, m: NDArray[np.float64]) -> None:
        """Transform positions, normals and winding in place by a 4x4 affine matrix `m`."""
        if _is_identity_mat(m):
            return
        lin = m[:3, :3]
        det = float(np.linalg.det(lin))
        normal_mat = np.linalg.inv(lin).T
        self.positions = [_mat_point(m, p) for p in self.positions]
        self.normals = [
            _norm((float(v[0]), float(v[1]), float(v[2])))
            for v in (normal_mat @ np.array(n, dtype=np.float64) for n in self.normals)
        ]
        if det < 0.0:
            flipped: list[int] = []
            for i in range(0, len(self.indices) - 2, 3):
                flipped.extend((self.indices[i], self.indices[i + 2], self.indices[i + 1]))
            self.indices = flipped

    def add_box(
        self,
        center: Vec3,
        size: Vec3,
        *,
        uv_scale: float = 1.0,
        faces: Iterable[str] | None = None,
    ) -> None:
        """Axis-aligned box centered at `center` with `(sx, sy, sz)` dimensions."""
        cx, cy, cz = center
        hx, hy, hz = size[0] * 0.5, size[1] * 0.5, size[2] * 0.5
        x0, x1, y0, y1, z0, z1 = cx - hx, cx + hx, cy - hy, cy + hy, cz - hz, cz + hz
        wanted = set(faces) if faces is not None else {"pz", "nz", "px", "nx", "py", "ny"}
        if "pz" in wanted:
            self.add_quad((x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1), uv_scale=uv_scale)
        if "nz" in wanted:
            self.add_quad((x1, y0, z0), (x0, y0, z0), (x0, y1, z0), (x1, y1, z0), uv_scale=uv_scale)
        if "px" in wanted:
            self.add_quad((x1, y0, z1), (x1, y0, z0), (x1, y1, z0), (x1, y1, z1), uv_scale=uv_scale)
        if "nx" in wanted:
            self.add_quad((x0, y0, z0), (x0, y0, z1), (x0, y1, z1), (x0, y1, z0), uv_scale=uv_scale)
        if "py" in wanted:
            self.add_quad((x0, y1, z1), (x1, y1, z1), (x1, y1, z0), (x0, y1, z0), uv_scale=uv_scale)
        if "ny" in wanted:
            self.add_quad((x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1), uv_scale=uv_scale)

    def add_beveled_box(self, center: Vec3, size: Vec3, bevel: float, *, uv_scale: float = 1.0) -> None:
        """Box with chamfered edges so light catches sills, lintels, plinths, books, and planks."""
        sx, sy, sz = size
        b = max(0.0, min(bevel, sx * 0.25, sy * 0.25, sz * 0.25))
        if b <= 1e-5:
            self.add_box(center, size, uv_scale=uv_scale)
            return
        cx, cy, cz = center
        hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
        ix, iy, iz = hx - b, hy - b, hz - b
        ring_in: list[Vec2] = [
            (-ix, hz),
            (ix, hz),
            (hx, iz),
            (hx, -iz),
            (ix, -hz),
            (-ix, -hz),
            (-hx, -iz),
            (-hx, iz),
        ]
        ring_cap: list[Vec2] = [
            (-ix, iz),
            (ix, iz),
            (ix, iz),
            (ix, -iz),
            (ix, -iz),
            (-ix, -iz),
            (-ix, -iz),
            (-ix, iz),
        ]
        ys = (cy - hy, cy - iy, cy + iy, cy + hy)
        rings = [
            [(cx + px, y, cz + pz) for px, pz in (ring_cap if idx in (0, 3) else ring_in)] for idx, y in enumerate(ys)
        ]
        for r_idx in range(3):
            lo, hi = rings[r_idx], rings[r_idx + 1]
            for i in range(8):
                j = (i + 1) % 8
                p0, p1, p2, p3 = lo[i], lo[j], hi[j], hi[i]
                d0 = math.dist(p0, p1) <= _EPS
                d1 = math.dist(p2, p3) <= _EPS
                if d0 and d1:
                    continue
                if d0:
                    self.add_triangle(p0, p2, p3, uv_scale=uv_scale)
                elif d1:
                    self.add_triangle(p0, p1, p2, uv_scale=uv_scale)
                else:
                    self.add_quad(p0, p1, p2, p3, uv_scale=uv_scale)
        self.add_quad(
            (cx - ix, cy + hy, cz + iz),
            (cx + ix, cy + hy, cz + iz),
            (cx + ix, cy + hy, cz - iz),
            (cx - ix, cy + hy, cz - iz),
            uv_scale=uv_scale,
        )
        self.add_quad(
            (cx - ix, cy - hy, cz - iz),
            (cx + ix, cy - hy, cz - iz),
            (cx + ix, cy - hy, cz + iz),
            (cx - ix, cy - hy, cz + iz),
            uv_scale=uv_scale,
        )

    def add_prism(
        self,
        polygon_xz: Sequence[Vec2],
        y0: float,
        y1: float,
        *,
        cap_bottom: bool = True,
        cap_top: bool = True,
        uv_scale: float = 1.0,
    ) -> None:
        """Extrude a 2D footprint in `(x, z)` from `y0` to `y1` with outward normals."""
        if len(polygon_xz) < 3 or y1 <= y0:
            return
        pts = list(polygon_xz) if _signed_area_2d(polygon_xz) < 0.0 else list(reversed(polygon_xz))
        n = len(pts)
        for i in range(n):
            x0, z0 = pts[i]
            x1, z1 = pts[(i + 1) % n]
            self.add_quad((x0, y0, z0), (x1, y0, z1), (x1, y1, z1), (x0, y1, z0), uv_scale=uv_scale)
        if cap_top:
            self.add_polygon([(x, y1, z) for x, z in pts], normal=_UP, uv_scale=uv_scale)
        if cap_bottom:
            self.add_polygon([(x, y0, z) for x, z in reversed(pts)], normal=(0.0, -1.0, 0.0), uv_scale=uv_scale)

    def add_extruded_xy(self, polygon_xy: Sequence[Vec2], z0: float, z1: float, *, uv_scale: float = 1.0) -> None:
        """Extrude a 2D profile in `(x, y)` along Z from `z0` to `z1`."""
        if len(polygon_xy) < 3 or z1 <= z0:
            return
        pts = list(polygon_xy) if _signed_area_2d(polygon_xy) > 0.0 else list(reversed(polygon_xy))
        n = len(pts)
        for i in range(n):
            x0, y0 = pts[i]
            x1, y1 = pts[(i + 1) % n]
            self.add_quad((x0, y0, z0), (x1, y1, z0), (x1, y1, z1), (x0, y0, z1), uv_scale=uv_scale)
        self.add_polygon([(x, y, z1) for x, y in pts], normal=(0.0, 0.0, 1.0), uv_scale=uv_scale)
        self.add_polygon([(x, y, z0) for x, y in reversed(pts)], normal=(0.0, 0.0, -1.0), uv_scale=uv_scale)

    def add_extruded_zy(self, polygon_zy: Sequence[Vec2], x0: float, x1: float, *, uv_scale: float = 1.0) -> None:
        """Extrude a 2D profile in `(z, y)` along X from `x0` to `x1`."""
        if len(polygon_zy) < 3 or x1 <= x0:
            return
        pts = list(polygon_zy) if _signed_area_2d(polygon_zy) < 0.0 else list(reversed(polygon_zy))
        n = len(pts)
        for i in range(n):
            z0, y0 = pts[i]
            z1, y1 = pts[(i + 1) % n]
            self.add_quad((x0, y0, z0), (x0, y1, z1), (x1, y1, z1), (x1, y0, z0), uv_scale=uv_scale)
        self.add_polygon([(x1, y, z) for z, y in pts], normal=(1.0, 0.0, 0.0), uv_scale=uv_scale)
        self.add_polygon([(x0, y, z) for z, y in reversed(pts)], normal=(-1.0, 0.0, 0.0), uv_scale=uv_scale)

    def add_cylinder(
        self,
        center: Vec3,
        radius_bottom: float,
        radius_top: float,
        height: float,
        *,
        segments: int = 16,
        axis: Axis = "y",
        cap_bottom: bool = True,
        cap_top: bool = True,
        smooth: bool = True,
        uv_scale: float = 1.0,
    ) -> None:
        """Cylinder or frustum centered at `center`, oriented along `axis`."""
        segs = max(3, segments)
        local = MeshBuilder()
        hh = height * 0.5
        slope = (radius_bottom - radius_top) / max(height, _EPS)
        top_n: tuple[Vec3, Vec3, Vec3] = (_UP, _UP, _UP)
        bot_n: tuple[Vec3, Vec3, Vec3] = ((0.0, -1.0, 0.0), (0.0, -1.0, 0.0), (0.0, -1.0, 0.0))
        for i in range(segs):
            a0 = 2.0 * math.pi * i / segs
            a1 = 2.0 * math.pi * (i + 1) / segs
            c0, s0 = math.cos(a0), math.sin(a0)
            c1, s1 = math.cos(a1), math.sin(a1)
            p00 = (radius_bottom * s0, -hh, radius_bottom * c0)
            p10 = (radius_bottom * s1, -hh, radius_bottom * c1)
            p11 = (radius_top * s1, hh, radius_top * c1)
            p01 = (radius_top * s0, hh, radius_top * c0)
            u0 = 2.0 * math.pi * max(radius_bottom, radius_top) * (i / segs) * uv_scale
            u1 = 2.0 * math.pi * max(radius_bottom, radius_top) * ((i + 1) / segs) * uv_scale
            v0, v1 = -hh * uv_scale, hh * uv_scale
            if smooth:
                n0 = _norm((s0, slope, c0))
                n1 = _norm((s1, slope, c1))
                local.add_triangle(p00, p10, p11, normals=(n0, n1, n1), uvs=((u0, v0), (u1, v0), (u1, v1)))
                local.add_triangle(p00, p11, p01, normals=(n0, n1, n0), uvs=((u0, v0), (u1, v1), (u0, v1)))
            else:
                local.add_quad(p00, p10, p11, p01, uv_scale=uv_scale)
            if cap_top and radius_top > _EPS:
                local.add_triangle((0.0, hh, 0.0), p01, p11, normals=top_n, uv_scale=uv_scale)
            if cap_bottom and radius_bottom > _EPS:
                local.add_triangle((0.0, -hh, 0.0), p10, p00, normals=bot_n, uv_scale=uv_scale)
        rx = math.pi * 0.5 if axis == "z" else 0.0
        rz = -math.pi * 0.5 if axis == "x" else 0.0
        self.merge(local, offset=center, rotate_x=rx, rotate_z=rz)

    def add_cone(
        self,
        center: Vec3,
        radius: float,
        height: float,
        *,
        segments: int = 16,
        cap_bottom: bool = True,
        smooth: bool = True,
        uv_scale: float = 1.0,
    ) -> None:
        """Cone with base at `center[1] - height/2` and apex at `center[1] + height/2`."""
        self.add_cylinder(
            center,
            radius,
            0.0,
            height,
            segments=segments,
            axis="y",
            cap_bottom=cap_bottom,
            cap_top=False,
            smooth=smooth,
            uv_scale=uv_scale,
        )

    def add_sphere(
        self,
        center: Vec3,
        radius: float,
        *,
        scale: Vec3 = (1.0, 1.0, 1.0),
        segments: int = 16,
        rings: int = 10,
        smooth: bool = True,
        uv_scale: float = 1.0,
    ) -> None:
        """UV sphere/ellipsoid centered at `center` (potion flasks, flames, foliage, finials, globes)."""
        segs = max(4, segments)
        rs = max(3, rings)
        cx, cy, cz = center
        sx, sy, sz = scale
        for r in range(rs):
            phi0 = -math.pi * 0.5 + math.pi * (r / rs)
            phi1 = -math.pi * 0.5 + math.pi * ((r + 1) / rs)
            y0, y1 = math.sin(phi0), math.sin(phi1)
            rad0, rad1 = math.cos(phi0), math.cos(phi1)
            for i in range(segs):
                a0 = 2.0 * math.pi * i / segs
                a1 = 2.0 * math.pi * (i + 1) / segs
                s0, c0 = math.sin(a0), math.cos(a0)
                s1, c1 = math.sin(a1), math.cos(a1)
                d00, d10 = (rad0 * s0, y0, rad0 * c0), (rad0 * s1, y0, rad0 * c1)
                d11, d01 = (rad1 * s1, y1, rad1 * c1), (rad1 * s0, y1, rad1 * c0)
                p00 = (cx + d00[0] * radius * sx, cy + d00[1] * radius * sy, cz + d00[2] * radius * sz)
                p10 = (cx + d10[0] * radius * sx, cy + d10[1] * radius * sy, cz + d10[2] * radius * sz)
                p11 = (cx + d11[0] * radius * sx, cy + d11[1] * radius * sy, cz + d11[2] * radius * sz)
                p01 = (cx + d01[0] * radius * sx, cy + d01[1] * radius * sy, cz + d01[2] * radius * sz)
                if smooth:
                    n00 = _norm((d00[0] / max(sx, _EPS), d00[1] / max(sy, _EPS), d00[2] / max(sz, _EPS)))
                    n10 = _norm((d10[0] / max(sx, _EPS), d10[1] / max(sy, _EPS), d10[2] / max(sz, _EPS)))
                    n11 = _norm((d11[0] / max(sx, _EPS), d11[1] / max(sy, _EPS), d11[2] / max(sz, _EPS)))
                    n01 = _norm((d01[0] / max(sx, _EPS), d01[1] / max(sy, _EPS), d01[2] / max(sz, _EPS)))
                    if r == 0:
                        self.add_triangle(p00, p11, p01, normals=(n00, n11, n01), uv_scale=uv_scale)
                    elif r == rs - 1:
                        self.add_triangle(p00, p10, p01, normals=(n00, n10, n01), uv_scale=uv_scale)
                    else:
                        self.add_triangle(p00, p10, p11, normals=(n00, n10, n11), uv_scale=uv_scale)
                        self.add_triangle(p00, p11, p01, normals=(n00, n11, n01), uv_scale=uv_scale)
                elif r == 0:
                    self.add_triangle(p00, p11, p01, uv_scale=uv_scale)
                elif r == rs - 1:
                    self.add_triangle(p00, p10, p01, uv_scale=uv_scale)
                else:
                    self.add_quad(p00, p10, p11, p01, uv_scale=uv_scale)

    def add_dome(
        self,
        center: Vec3,
        radius: float,
        height: float,
        *,
        segments: int = 16,
        rings: int = 8,
        smooth: bool = True,
        uv_scale: float = 1.0,
    ) -> None:
        """Hemispherical dome resting on `center[1]` and rising to `center[1] + height`."""
        segs = max(4, segments)
        rs = max(2, rings)
        cx, cy, cz = center
        for r in range(rs):
            phi0 = (math.pi * 0.5) * (r / rs)
            phi1 = (math.pi * 0.5) * ((r + 1) / rs)
            y0, y1 = cy + math.sin(phi0) * height, cy + math.sin(phi1) * height
            rad0, rad1 = math.cos(phi0) * radius, math.cos(phi1) * radius
            for i in range(segs):
                a0 = 2.0 * math.pi * i / segs
                a1 = 2.0 * math.pi * (i + 1) / segs
                s0, c0 = math.sin(a0), math.cos(a0)
                s1, c1 = math.sin(a1), math.cos(a1)
                p00 = (cx + rad0 * s0, y0, cz + rad0 * c0)
                p10 = (cx + rad0 * s1, y0, cz + rad0 * c1)
                p11 = (cx + rad1 * s1, y1, cz + rad1 * c1)
                p01 = (cx + rad1 * s0, y1, cz + rad1 * c0)
                if smooth:
                    n00 = _norm((s0 * math.cos(phi0) / radius, math.sin(phi0) / height, c0 * math.cos(phi0) / radius))
                    n10 = _norm((s1 * math.cos(phi0) / radius, math.sin(phi0) / height, c1 * math.cos(phi0) / radius))
                    n11 = _norm((s1 * math.cos(phi1) / radius, math.sin(phi1) / height, c1 * math.cos(phi1) / radius))
                    n01 = _norm((s0 * math.cos(phi1) / radius, math.sin(phi1) / height, c0 * math.cos(phi1) / radius))
                    if r == rs - 1:
                        self.add_triangle(p00, p10, p01, normals=(n00, n10, _UP), uv_scale=uv_scale)
                    else:
                        self.add_triangle(p00, p10, p11, normals=(n00, n10, n11), uv_scale=uv_scale)
                        self.add_triangle(p00, p11, p01, normals=(n00, n11, n01), uv_scale=uv_scale)
                elif r == rs - 1:
                    self.add_triangle(p00, p10, p01, uv_scale=uv_scale)
                else:
                    self.add_quad(p00, p10, p11, p01, uv_scale=uv_scale)

    def add_lathe(
        self,
        profile_ry: Sequence[Vec2],
        center: Vec3 = (0.0, 0.0, 0.0),
        *,
        segments: int = 20,
        axis: Axis = "y",
        smooth: bool = True,
        uv_scale: float = 1.0,
    ) -> None:
        """Revolve a `(radius, y)` profile around `axis` (bottles, barrels, chimney pots, columns, balusters)."""
        if len(profile_ry) < 2:
            return
        segs = max(4, segments)
        local = MeshBuilder()
        for k in range(len(profile_ry) - 1):
            r0, y0 = profile_ry[k]
            r1, y1 = profile_ry[k + 1]
            dr, dy = r1 - r0, y1 - y0
            # Outward radial slope perpendicular to profile tangent `(dr, dy)` is `(dy, -dr)`.
            nr_raw, ny_raw = dy, -dr
            if abs(nr_raw) <= _EPS and abs(ny_raw) <= _EPS:
                continue
            for i in range(segs):
                a0 = 2.0 * math.pi * i / segs
                a1 = 2.0 * math.pi * (i + 1) / segs
                s0, c0 = math.sin(a0), math.cos(a0)
                s1, c1 = math.sin(a1), math.cos(a1)
                p00 = (r0 * s0, y0, r0 * c0)
                p10 = (r0 * s1, y0, r0 * c1)
                p11 = (r1 * s1, y1, r1 * c1)
                p01 = (r1 * s0, y1, r1 * c0)
                if r0 <= _EPS and r1 > _EPS:
                    if smooth:
                        am = 0.5 * (a0 + a1)
                        n0 = _norm((nr_raw * s0, ny_raw, nr_raw * c0))
                        n1 = _norm((nr_raw * s1, ny_raw, nr_raw * c1))
                        nm = _norm((nr_raw * math.sin(am), ny_raw, nr_raw * math.cos(am)))
                        local.add_triangle(p00, p11, p01, normals=(nm, n1, n0), uv_scale=uv_scale)
                    else:
                        local.add_triangle(p00, p11, p01, uv_scale=uv_scale)
                elif r1 <= _EPS and r0 > _EPS:
                    if smooth:
                        am = 0.5 * (a0 + a1)
                        n0 = _norm((nr_raw * s0, ny_raw, nr_raw * c0))
                        n1 = _norm((nr_raw * s1, ny_raw, nr_raw * c1))
                        nm = _norm((nr_raw * math.sin(am), ny_raw, nr_raw * math.cos(am)))
                        local.add_triangle(p00, p10, p01, normals=(n0, n1, nm), uv_scale=uv_scale)
                    else:
                        local.add_triangle(p00, p10, p01, uv_scale=uv_scale)
                elif smooth:
                    n0 = _norm((nr_raw * s0, ny_raw, nr_raw * c0))
                    n1 = _norm((nr_raw * s1, ny_raw, nr_raw * c1))
                    local.add_triangle(p00, p10, p11, normals=(n0, n1, n1), uv_scale=uv_scale)
                    local.add_triangle(p00, p11, p01, normals=(n0, n1, n0), uv_scale=uv_scale)
                else:
                    local.add_quad(p00, p10, p11, p01, uv_scale=uv_scale)
        rx = math.pi * 0.5 if axis == "z" else 0.0
        rz = -math.pi * 0.5 if axis == "x" else 0.0
        self.merge(local, offset=center, rotate_x=rx, rotate_z=rz)

    def add_torus(
        self,
        center: Vec3,
        major_r: float,
        minor_r: float,
        *,
        major_segs: int = 24,
        minor_segs: int = 10,
        axis: Axis = "y",
        smooth: bool = True,
        uv_scale: float = 1.0,
    ) -> None:
        """Ring/torus centered at `center`, lying perpendicular to `axis` (barrel hoops, bezels, door rings)."""
        ms = max(4, minor_segs)
        profile: list[Vec2] = [
            (major_r + minor_r * math.cos(2.0 * math.pi * i / ms), minor_r * math.sin(2.0 * math.pi * i / ms))
            for i in range(ms + 1)
        ]
        self.add_lathe(profile, center=center, segments=major_segs, axis=axis, smooth=smooth, uv_scale=uv_scale)

    def add_capsule(
        self,
        p0: Vec3,
        p1: Vec3,
        r0: float,
        r1: float | None = None,
        *,
        segments: int = 12,
        rings: int = 4,
        smooth: bool = True,
        uv_scale: float = 1.0,
    ) -> None:
        """Tapered rod with rounded end caps spanning `p0` to `p1` (handles, struts, limbs)."""
        rb = r0 if r1 is None else r1
        d = _sub(p1, p0)
        length = _length(d)
        if length <= _EPS:
            self.add_sphere(
                p0, max(r0, rb), segments=segments, rings=max(4, rings * 2), smooth=smooth, uv_scale=uv_scale
            )
            return
        mid = _scale_v(_add(p0, p1), 0.5)
        u = _norm(d)
        # Build along Y from -length/2 to +length/2 with hemispherical caps, then orient onto `u`.
        ref: Vec3 = (1.0, 0.0, 0.0) if abs(u[0]) < 0.9 else (0.0, 0.0, 1.0)
        x_axis = _norm(_cross(_UP if abs(u[1]) < 0.999 else ref, u))
        z_axis = _norm(_cross(x_axis, u))
        segs = max(4, segments)
        rs = max(2, rings)
        profile: list[Vec2] = []
        for k in range(rs + 1):
            phi = -math.pi * 0.5 + (math.pi * 0.5) * (k / rs)
            profile.append((max(0.0, math.cos(phi) * r0), -length * 0.5 + math.sin(phi) * r0))
        for k in range(rs + 1):
            phi = (math.pi * 0.5) * (k / rs)
            profile.append((max(0.0, math.cos(phi) * rb), length * 0.5 + math.sin(phi) * rb))
        local = MeshBuilder()
        local.add_lathe(profile, segments=segs, smooth=smooth, uv_scale=uv_scale)
        # Transform from local (X, Y=axis, Z) into world basis (x_axis, u, z_axis).
        base = len(self.positions)
        for lp in local.positions:
            wp: Vec3 = (
                mid[0] + x_axis[0] * lp[0] + u[0] * lp[1] + z_axis[0] * lp[2],
                mid[1] + x_axis[1] * lp[0] + u[1] * lp[1] + z_axis[1] * lp[2],
                mid[2] + x_axis[2] * lp[0] + u[2] * lp[1] + z_axis[2] * lp[2],
            )
            self.positions.append(wp)
        for ln in local.normals:
            wn = _norm(
                (
                    x_axis[0] * ln[0] + u[0] * ln[1] + z_axis[0] * ln[2],
                    x_axis[1] * ln[0] + u[1] * ln[1] + z_axis[1] * ln[2],
                    x_axis[2] * ln[0] + u[2] * ln[1] + z_axis[2] * ln[2],
                )
            )
            self.normals.append(wn)
        self.uvs.extend(local.uvs)
        self.indices.extend(i + base for i in local.indices)

    def add_tube(
        self,
        points: Sequence[Vec3],
        radius: float,
        *,
        segments: int = 10,
        smooth: bool = True,
        uv_scale: float = 1.0,
    ) -> None:
        """Connected pipe/rod through `points` (sign brackets, drainpipes, railings, lamp arms, handles)."""
        if len(points) < 2:
            return
        for i in range(len(points) - 1):
            self.add_capsule(
                points[i], points[i + 1], radius, radius, segments=segments, rings=2, smooth=smooth, uv_scale=uv_scale
            )

    def add_arch(
        self,
        center: Vec3,
        width: float,
        height: float,
        depth: float,
        thickness: float,
        *,
        segments: int = 12,
        facing: Facing = "pz",
        uv_scale: float = 1.0,
    ) -> None:
        """Masonry arch ring centered at springline bottom (`center`), protruding along `facing`."""
        u_dir, v_dir, n_dir = wall_frame(center, facing)
        rx_in = max(0.05, width * 0.5 - thickness)
        ry_in = max(0.05, height - thickness)
        rx_out = width * 0.5
        ry_out = height
        hd = depth * 0.5
        segs = max(4, segments)

        def pt(u: float, v: float, w: float) -> Vec3:
            return wall_point(center, u_dir, v_dir, n_dir, u, v, w)

        for k in range(segs):
            a0 = math.pi * (k / segs)
            a1 = math.pi * ((k + 1) / segs)
            c0, s0 = math.cos(a0), math.sin(a0)
            c1, s1 = math.cos(a1), math.sin(a1)
            i0, i1 = (rx_in * c0, ry_in * s0), (rx_in * c1, ry_in * s1)
            o0, o1 = (rx_out * c0, ry_out * s0), (rx_out * c1, ry_out * s1)
            self.add_quad(
                pt(i0[0], i0[1], hd),
                pt(o0[0], o0[1], hd),
                pt(o1[0], o1[1], hd),
                pt(i1[0], i1[1], hd),
                uv_scale=uv_scale,
            )
            self.add_quad(
                pt(i0[0], i0[1], -hd),
                pt(i1[0], i1[1], -hd),
                pt(o1[0], o1[1], -hd),
                pt(o0[0], o0[1], -hd),
                uv_scale=uv_scale,
            )
            self.add_quad(
                pt(o0[0], o0[1], hd),
                pt(o0[0], o0[1], -hd),
                pt(o1[0], o1[1], -hd),
                pt(o1[0], o1[1], hd),
                uv_scale=uv_scale,
            )
            self.add_quad(
                pt(i0[0], i0[1], -hd),
                pt(i0[0], i0[1], hd),
                pt(i1[0], i1[1], hd),
                pt(i1[0], i1[1], -hd),
                uv_scale=uv_scale,
            )

    def add_stairs(
        self,
        origin: Vec3,
        width: float,
        total_height: float,
        total_depth: float,
        steps: int,
        *,
        facing: Facing = "pz",
        bevel: float = 0.01,
        uv_scale: float = 1.0,
    ) -> None:
        """Flight of entrance steps descending outward along `facing` from top edge `origin`."""
        count = max(1, steps)
        step_h = total_height / count
        step_d = total_depth / count
        hw = width * 0.5
        for i in range(count):
            top_y = total_height - i * step_h
            w0 = i * step_d
            w1 = (i + 1) * step_d
            wall_box(self, origin, facing, -hw, hw, 0.0, top_y, w0, w1, uv_scale=uv_scale, bevel=bevel)

    def add_wall_with_openings(
        self,
        origin: Vec3,
        width: float,
        height: float,
        thickness: float,
        openings: Sequence[Opening],
        *,
        facing: Facing = "pz",
        uv_scale: float = 1.0,
    ) -> None:
        """Build a solid wall slab extending inward (`-normal`) with clean recessed openings.

        `origin` is the bottom-left outer corner when standing in front of the wall looking at it."""
        u_dir, v_dir, n_dir = wall_frame(origin, facing)

        def pt(u: float, v: float, w: float) -> Vec3:
            return wall_point(origin, u_dir, v_dir, n_dir, u, v, w)

        def face_quad(u0: float, v0: float, u1: float, v1: float, w: float, back: bool = False) -> None:
            if u1 - u0 <= _EPS or v1 - v0 <= _EPS:
                return
            self.add_quad(pt(u0, v0, w), pt(u1, v0, w), pt(u1, v1, w), pt(u0, v1, w), uv_scale=uv_scale, flip=back)

        def arch_reveal(op: Opening) -> None:
            cx = (op.x0 + op.x1) * 0.5
            rx = (op.x1 - op.x0) * 0.5
            spring = op.y1 - op.arch_height
            ry = op.arch_height
            segs = op.arch_segments
            for k in range(segs):
                a0 = math.pi * (k / segs)
                a1 = math.pi * ((k + 1) / segs)
                p0 = (cx + rx * math.cos(a0), spring + ry * math.sin(a0))
                p1 = (cx + rx * math.cos(a1), spring + ry * math.sin(a1))
                corner: Vec2 = (op.x1 if (k + 0.5) < segs * 0.5 else op.x0, op.y1)
                self.add_triangle(
                    pt(p0[0], p0[1], 0.0), pt(corner[0], corner[1], 0.0), pt(p1[0], p1[1], 0.0), uv_scale=uv_scale
                )
                self.add_triangle(
                    pt(p0[0], p0[1], -thickness),
                    pt(p1[0], p1[1], -thickness),
                    pt(corner[0], corner[1], -thickness),
                    uv_scale=uv_scale,
                )
                self.add_quad(
                    pt(p0[0], p0[1], 0.0),
                    pt(p1[0], p1[1], 0.0),
                    pt(p1[0], p1[1], -thickness),
                    pt(p0[0], p0[1], -thickness),
                    uv_scale=uv_scale,
                )
            mid = (cx, op.y1)
            self.add_triangle(
                pt(op.x1, op.y1, 0.0), pt(mid[0], mid[1], 0.0), pt(cx, spring + ry, 0.0), uv_scale=uv_scale
            )
            self.add_triangle(
                pt(mid[0], mid[1], 0.0), pt(op.x0, op.y1, 0.0), pt(cx, spring + ry, 0.0), uv_scale=uv_scale
            )
            self.add_triangle(
                pt(op.x1, op.y1, -thickness),
                pt(cx, spring + ry, -thickness),
                pt(mid[0], mid[1], -thickness),
                uv_scale=uv_scale,
            )
            self.add_triangle(
                pt(mid[0], mid[1], -thickness),
                pt(cx, spring + ry, -thickness),
                pt(op.x0, op.y1, -thickness),
                uv_scale=uv_scale,
            )

        valid = [
            op
            for op in openings
            if op.x0 >= -_EPS and op.x1 <= width + _EPS and op.y0 >= -_EPS and op.y1 <= height + _EPS
        ]
        if not valid:
            face_quad(0.0, 0.0, width, height, 0.0)
            face_quad(0.0, 0.0, width, height, -thickness, back=True)
        else:
            xs = sorted({0.0, width, *(v for op in valid for v in (op.x0, op.x1))})
            ys = sorted({0.0, height, *(v for op in valid for v in (op.y0, op.y1))})
            for ix in range(len(xs) - 1):
                ux0, ux1 = xs[ix], xs[ix + 1]
                uc = (ux0 + ux1) * 0.5
                for iy in range(len(ys) - 1):
                    vy0, vy1 = ys[iy], ys[iy + 1]
                    vc = (vy0 + vy1) * 0.5
                    if any(op.x0 < uc < op.x1 and op.y0 < vc < op.y1 for op in valid):
                        continue
                    face_quad(ux0, vy0, ux1, vy1, 0.0)
                    face_quad(ux0, vy0, ux1, vy1, -thickness, back=True)
            for op in valid:
                side_top = op.y1 - op.arch_height
                self.add_quad(
                    pt(op.x0, op.y0, 0.0),
                    pt(op.x0, op.y0, -thickness),
                    pt(op.x0, side_top, -thickness),
                    pt(op.x0, side_top, 0.0),
                    uv_scale=uv_scale,
                )
                self.add_quad(
                    pt(op.x1, op.y0, -thickness),
                    pt(op.x1, op.y0, 0.0),
                    pt(op.x1, side_top, 0.0),
                    pt(op.x1, side_top, -thickness),
                    uv_scale=uv_scale,
                )
                if op.y0 > _EPS:
                    self.add_quad(
                        pt(op.x0, op.y0, -thickness),
                        pt(op.x0, op.y0, 0.0),
                        pt(op.x1, op.y0, 0.0),
                        pt(op.x1, op.y0, -thickness),
                        uv_scale=uv_scale,
                    )
                if op.arch_height > _EPS:
                    arch_reveal(op)
                else:
                    self.add_quad(
                        pt(op.x0, op.y1, -thickness),
                        pt(op.x1, op.y1, -thickness),
                        pt(op.x1, op.y1, 0.0),
                        pt(op.x0, op.y1, 0.0),
                        uv_scale=uv_scale,
                    )
        self.add_quad(
            pt(0.0, height, 0.0),
            pt(width, height, 0.0),
            pt(width, height, -thickness),
            pt(0.0, height, -thickness),
            uv_scale=uv_scale,
        )
        self.add_quad(
            pt(0.0, 0.0, -thickness),
            pt(width, 0.0, -thickness),
            pt(width, 0.0, 0.0),
            pt(0.0, 0.0, 0.0),
            uv_scale=uv_scale,
        )
        self.add_quad(
            pt(0.0, 0.0, -thickness),
            pt(0.0, 0.0, 0.0),
            pt(0.0, height, 0.0),
            pt(0.0, height, -thickness),
            uv_scale=uv_scale,
        )
        self.add_quad(
            pt(width, 0.0, 0.0),
            pt(width, 0.0, -thickness),
            pt(width, height, -thickness),
            pt(width, height, 0.0),
            uv_scale=uv_scale,
        )

    def add_roof(
        self,
        width: float,
        depth: float,
        y_base: float,
        ridge_height: float,
        *,
        style: RoofStyle = "gable",
        axis: Literal["x", "z"] = "x",
        overhang_x: float = 0.3,
        overhang_z: float = 0.3,
        thickness: float = 0.16,
        uv_scale: float = 1.0,
    ) -> RoofGeometry:
        """Add an overhanging roof slab centered on X=0, Z=0 and return its geometry summary."""
        hw = width * 0.5 + overhang_x
        hd = depth * 0.5 + overhang_z
        y0 = y_base
        y1 = y_base + ridge_height
        t = max(0.06, thickness)
        slope = math.atan2(ridge_height, max(hd if axis == "x" else hw, _EPS))

        ridge_axis: Literal["x", "z"] = axis
        ridge_half_len = 0.0

        if style == "gable":
            if axis == "x":
                profile: list[Vec2] = [(-hd, y0), (0.0, y1), (hd, y0), (hd, y0 + t), (0.0, y1 + t), (-hd, y0 + t)]
                self.add_extruded_zy(profile, -hw, hw, uv_scale=uv_scale)
                ridge_half_len = hw
            else:
                profile = [(-hw, y0), (0.0, y1), (hw, y0), (hw, y0 + t), (0.0, y1 + t), (-hw, y0 + t)]
                self.add_extruded_xy(profile, -hd, hd, uv_scale=uv_scale)
                ridge_half_len = hd
        elif style == "gambrel":
            if axis == "x":
                knee_z, knee_y = hd * 0.48, y0 + ridge_height * 0.66
                profile = [
                    (-hd, y0),
                    (-knee_z, knee_y),
                    (0.0, y1),
                    (knee_z, knee_y),
                    (hd, y0),
                    (hd, y0 + t),
                    (knee_z, knee_y + t),
                    (0.0, y1 + t),
                    (-knee_z, knee_y + t),
                    (-hd, y0 + t),
                ]
                self.add_extruded_zy(profile, -hw, hw, uv_scale=uv_scale)
                ridge_half_len = hw
            else:
                knee_x, knee_y = hw * 0.48, y0 + ridge_height * 0.66
                profile = [
                    (-hw, y0),
                    (-knee_x, knee_y),
                    (0.0, y1),
                    (knee_x, knee_y),
                    (hw, y0),
                    (hw, y0 + t),
                    (knee_x, knee_y + t),
                    (0.0, y1 + t),
                    (-knee_x, knee_y + t),
                    (-hw, y0 + t),
                ]
                self.add_extruded_xy(profile, -hd, hd, uv_scale=uv_scale)
                ridge_half_len = hd
        elif style == "shed":
            profile = [(-hd, y1), (hd, y0), (hd, y0 + t), (-hd, y1 + t)]
            self.add_extruded_zy(profile, -hw, hw, uv_scale=uv_scale)
        elif style == "pyramid":
            bl, br, tr, tl = (-hw, y0, hd), (hw, y0, hd), (hw, y0, -hd), (-hw, y0, -hd)
            apex = (0.0, y1 + t * 0.4, 0.0)
            self.add_triangle(bl, br, apex, uv_scale=uv_scale)
            self.add_triangle(br, tr, apex, uv_scale=uv_scale)
            self.add_triangle(tr, tl, apex, uv_scale=uv_scale)
            self.add_triangle(tl, bl, apex, uv_scale=uv_scale)
            self.add_quad(tl, tr, br, bl, uv_scale=uv_scale)
        elif style == "mansard":
            iw, id_ = hw * 0.68, hd * 0.68
            bl, br, tr, tl = (-hw, y0, hd), (hw, y0, hd), (hw, y0, -hd), (-hw, y0, -hd)
            ubl, ubr, utr, utl = (-iw, y1, id_), (iw, y1, id_), (iw, y1, -id_), (-iw, y1, -id_)
            self.add_quad(bl, br, ubr, ubl, uv_scale=uv_scale)
            self.add_quad(br, tr, utr, ubr, uv_scale=uv_scale)
            self.add_quad(tr, tl, utl, utr, uv_scale=uv_scale)
            self.add_quad(tl, bl, ubl, utl, uv_scale=uv_scale)
            self.add_quad(ubl, ubr, utr, utl, uv_scale=uv_scale)
            self.add_quad(tl, tr, br, bl, uv_scale=uv_scale)
        else:
            bl, br, tr, tl = (-hw, y0, hd), (hw, y0, hd), (hw, y0, -hd), (-hw, y0, -hd)
            yt = y1 + t * 0.4
            if hw >= hd:
                rx = max(0.05, hw - hd * 0.92)
                ridge_axis = "x"
                ridge_half_len = rx
                rl, rr = (-rx, yt, 0.0), (rx, yt, 0.0)
                self.add_quad(bl, br, rr, rl, uv_scale=uv_scale)
                self.add_quad(tr, tl, rl, rr, uv_scale=uv_scale)
                self.add_triangle(br, tr, rr, uv_scale=uv_scale)
                self.add_triangle(tl, bl, rl, uv_scale=uv_scale)
            else:
                rz = max(0.05, hd - hw * 0.92)
                ridge_axis = "z"
                ridge_half_len = rz
                rf, rb = (0.0, yt, rz), (0.0, yt, -rz)
                self.add_quad(br, tr, rb, rf, uv_scale=uv_scale)
                self.add_quad(tl, bl, rf, rb, uv_scale=uv_scale)
                self.add_triangle(bl, br, rf, uv_scale=uv_scale)
                self.add_triangle(tr, tl, rb, uv_scale=uv_scale)
            self.add_quad(tl, tr, br, bl, uv_scale=uv_scale)

        ridge_top = y1 + t
        if style == "mansard":
            ridge_top = y1
        elif style in ("pyramid", "hip"):
            ridge_top = y1 + t * 0.4

        return RoofGeometry(
            eave_y=y0,
            ridge_y=ridge_top,
            half_w=hw,
            half_d=hd,
            slope_rad=slope,
            style=style,
            axis=ridge_axis,
            ridge_half_len=ridge_half_len,
        )


@dataclass
class _Node:
    name: str
    parent: str | None = None
    translation: Vec3 = (0.0, 0.0, 0.0)
    rotation: Quat | None = None
    scale: Vec3 | None = None
    children: list[str] = field(default_factory=list[str])
    meshes: dict[str, MeshBuilder] = field(default_factory=dict[str, MeshBuilder])
    is_part: bool = False
    world_origin: Vec3 = (0.0, 0.0, 0.0)
    mass_kg: float = 0.0
    collider: ColliderKind = "none"
    friction: float = 0.6
    restitution: float = 0.2
    role: str = ""
    breakable: bool = False
    break_force: float | None = None
    extras: dict[str, Any] = field(default_factory=dict[str, Any])


def _joint_limits(j: PhysicsJoint) -> list[dict[str, Any]]:
    lock = {"min": 0.0, "max": 0.0}
    if j.kind == "slide":
        return [
            {"linearAxes": [0], "min": _round_num(j.lower), "max": _round_num(j.upper)},
            {"linearAxes": [1, 2], **lock},
            {"angularAxes": [0, 1, 2], **lock},
        ]
    out: list[dict[str, Any]] = [{"linearAxes": [0, 1, 2], **lock}]
    if j.kind == "fixed":
        return [*out, {"angularAxes": [0, 1, 2], **lock}]
    out.append({"angularAxes": [1, 2], **lock})
    if j.kind == "hinge":
        out.append({"angularAxes": [0], "min": _round_num(j.lower), "max": _round_num(j.upper)})
    return out


class SceneBuilder:
    """Hierarchical scene assembling named glTF nodes, flat PBR materials, rigid-body parts and joints into one GLB."""

    def __init__(self) -> None:
        self._materials: dict[str, MaterialSpec] = {}
        self._nodes: dict[str, _Node] = {}
        self._order: list[str] = []
        self._joints: dict[str, PhysicsJoint] = {}

    @property
    def node_names(self) -> list[str]:
        return list(self._order)

    @property
    def material_names(self) -> list[str]:
        return list(self._materials)

    @property
    def joints(self) -> list[PhysicsJoint]:
        return list(self._joints.values())

    def has_node(self, name: str) -> bool:
        return name in self._nodes

    def has_material(self, name: str) -> bool:
        return name in self._materials

    def material(self, name: str) -> MaterialSpec:
        return self._materials[name]

    def define_material(self, spec: MaterialSpec) -> MaterialSpec:
        self._materials[spec.name] = spec
        return spec

    def add_node(
        self,
        name: str,
        *,
        parent: str | None = None,
        translation: Vec3 = (0.0, 0.0, 0.0),
        rotation: Quat | None = None,
        scale: Vec3 | None = None,
    ) -> str:
        if name in self._nodes:
            raise ValueError(f"Duplicate node name {name!r}.")
        if parent is not None and parent not in self._nodes:
            raise KeyError(f"Parent node {parent!r} does not exist.")
        self._nodes[name] = _Node(name=name, parent=parent, translation=translation, rotation=rotation, scale=scale)
        self._order.append(name)
        if parent is not None:
            self._nodes[parent].children.append(name)
        return name

    def add_part(
        self,
        name: str,
        *,
        parent: str | None = None,
        mass: float = 0.0,
        origin: Vec3 = (0.0, 0.0, 0.0),
        collider: ColliderKind = "box",
        friction: float = 0.6,
        restitution: float = 0.2,
        role: str = "",
        breakable: bool = False,
        break_force: float | None = None,
        extras: Mapping[str, Any] | None = None,
    ) -> str:
        """Register a rigid-body part whose mesh geometry is authored in **world space** and pivots at `origin`."""
        if mass < 0.0:
            raise ValueError(f"Part {name!r} mass must be >= 0, not {mass}.")
        if name in self._nodes:
            raise ValueError(f"Duplicate node name {name!r}.")
        if parent is not None and parent not in self._nodes:
            raise KeyError(f"Parent node {parent!r} does not exist.")
        self._nodes[name] = _Node(
            name=name,
            parent=parent,
            is_part=True,
            world_origin=origin,
            mass_kg=mass,
            collider=collider,
            friction=friction,
            restitution=restitution,
            role=role,
            breakable=breakable,
            break_force=break_force,
            extras=dict(extras) if extras else {},
        )
        self._order.append(name)
        if parent is not None:
            self._nodes[parent].children.append(name)
        return name

    def remove_part(self, name: str) -> list[str]:
        """Remove `name`, all of its descendants, and any physics joints attached to them."""
        if name not in self._nodes:
            return []
        removed: list[str] = []
        stack = [name]
        while stack:
            cur = stack.pop()
            if cur not in self._nodes:
                continue
            removed.append(cur)
            stack.extend(self._nodes[cur].children)
        removed_set = set(removed)
        parent = self._nodes[name].parent
        if parent is not None and parent in self._nodes:
            self._nodes[parent].children = [c for c in self._nodes[parent].children if c not in removed_set]
        for rname in removed:
            self._nodes.pop(rname, None)
        self._order = [n for n in self._order if n not in removed_set]
        for jname in [k for k, j in self._joints.items() if j.parent in removed_set or j.child in removed_set]:
            self._joints.pop(jname, None)
        return removed

    def set_part_mass(self, name: str, mass_kg: float) -> None:
        if mass_kg < 0.0:
            raise ValueError(f"Part {name!r} mass must be >= 0, not {mass_kg}.")
        self._nodes[name].mass_kg = mass_kg

    def estimate_part_mass(self, name: str, density_kg_m3: float, *, minimum: float = 0.5) -> float:
        """Compute mass in kg from a part's estimated volume times material density (`density_kg_m3`)."""
        node = self._nodes[name]
        vol = sum(mb.volume_estimate() for mb in node.meshes.values() if not mb.empty())
        mass = max(minimum, vol * density_kg_m3) if vol > 0.0 else 0.0
        node.mass_kg = _round_num(mass)
        return node.mass_kg

    def add_joint(self, joint: PhysicsJoint) -> PhysicsJoint:
        if joint.name in self._joints:
            raise ValueError(f"Duplicate joint name {joint.name!r}.")
        for end in (joint.parent, joint.child):
            if end not in self._nodes:
                raise KeyError(f"Joint {joint.name!r} references unknown node {end!r}.")
        if any(j.child == joint.child for j in self._joints.values()):
            raise ValueError(f"Part {joint.child!r} already hangs from a joint.")
        cur: str | None = joint.parent
        while cur is not None:
            if cur == joint.child:
                raise ValueError(f"Joint {joint.name!r} introduces a cycle.")
            cur = next((j.parent for j in self._joints.values() if j.child == cur), None)
        if _length(joint.axis) <= _EPS:
            raise ValueError(f"Joint {joint.name!r} axis must have non-zero length.")
        if joint.kind in ("hinge", "slide") and not (joint.lower <= 0.0 <= joint.upper and joint.lower < joint.upper):
            raise ValueError(f"Joint {joint.name!r} ({joint.kind}) needs lower <= 0 <= upper and lower < upper.")
        self._joints[joint.name] = joint
        return joint

    def ensure_node(self, name: str, *, parent: str | None = None) -> str:
        if name in self._nodes:
            return name
        return self.add_node(name, parent=parent)

    def mesh(self, node_name: str, material_name: str) -> MeshBuilder:
        if node_name not in self._nodes:
            raise KeyError(f"Unknown node {node_name!r}; call add_node or add_part first.")
        if material_name not in self._materials:
            raise KeyError(f"Unknown material {material_name!r}; call define_material first.")
        meshes = self._nodes[node_name].meshes
        if material_name not in meshes:
            meshes[material_name] = MeshBuilder()
        return meshes[material_name]

    def _node_world_matrix(self, node_name: str) -> NDArray[np.float64]:
        node = self._nodes[node_name]
        if node.is_part:
            return _trs_matrix(node.world_origin, None, None)
        local = _trs_matrix(node.translation, node.rotation, node.scale)
        if node.parent is None:
            return local
        return self._node_world_matrix(node.parent) @ local

    def _node_world_rotation(self, node_name: str) -> Quat:
        node = self._nodes[node_name]
        if node.is_part:
            return (0.0, 0.0, 0.0, 1.0)
        local_q = _quat_norm(node.rotation) if node.rotation is not None else (0.0, 0.0, 0.0, 1.0)
        if node.parent is None:
            return local_q
        return _quat_mul(self._node_world_rotation(node.parent), local_q)

    def _ancestor_part_origin(self, node_name: str) -> Vec3 | None:
        cur = self._nodes[node_name].parent
        while cur is not None:
            n = self._nodes[cur]
            if n.is_part:
                return n.world_origin
            cur = n.parent
        return None

    def authoring_to_world_matrix(self, node_name: str) -> NDArray[np.float64]:
        """Matrix converting coordinates authored in `node_name`'s local helper frame into world space."""
        node = self._nodes[node_name]
        if node.is_part or self._ancestor_part_origin(node_name) is not None:
            return np.eye(4, dtype=np.float64)
        return self._node_world_matrix(node_name)

    def transform_part_subtree(self, root_part: str, m: NDArray[np.float64]) -> None:
        """Transform a newly built world-space part subtree (origins, meshes, joints) by `m`."""
        if _is_identity_mat(m):
            return
        visited: set[str] = set()
        stack = [root_part]
        while stack:
            cur = stack.pop()
            if cur in visited:
                continue
            visited.add(cur)
            node = self._nodes[cur]
            if node.is_part:
                node.world_origin = _mat_point(m, node.world_origin)
            for mb in node.meshes.values():
                mb.transform_matrix(m)
            stack.extend(node.children)
        self._joints = {
            k: (
                PhysicsJoint(
                    name=j.name,
                    kind=j.kind,
                    parent=j.parent,
                    child=j.child,
                    origin=_mat_point(m, j.origin),
                    axis=_norm(_mat_dir(m, j.axis)),
                    lower=j.lower,
                    upper=j.upper,
                    break_force=j.break_force,
                    break_torque=j.break_torque,
                )
                if j.child in visited
                else j
            )
            for k, j in self._joints.items()
        }

    def _node_world_bounds(self, node: _Node) -> tuple[Vec3, Vec3] | None:
        if not node.meshes:
            return None
        in_world = node.is_part or self._ancestor_part_origin(node.name) is not None
        world_m = None if in_world else self._node_world_matrix(node.name)
        xs: list[float] = []
        ys: list[float] = []
        zs: list[float] = []
        for mb in node.meshes.values():
            if mb.empty():
                continue
            for p in mb.positions:
                wx, wy, wz = p if world_m is None else _mat_point(world_m, p)
                xs.append(wx)
                ys.append(wy)
                zs.append(wz)
        if not xs:
            return None
        return ((min(xs), min(ys), min(zs)), (max(xs), max(ys), max(zs)))

    def _part_subtree_nodes(self, part_name: str) -> list[_Node]:
        out: list[_Node] = [self._nodes[part_name]]
        stack = list(self._nodes[part_name].children)
        while stack:
            child_name = stack.pop()
            child = self._nodes[child_name]
            if child.is_part:
                continue
            out.append(child)
            stack.extend(child.children)
        return out

    def _part_world_bounds(self, part_name: str) -> tuple[Vec3, Vec3] | None:
        lows: list[Vec3] = []
        highs: list[Vec3] = []
        for node in self._part_subtree_nodes(part_name):
            nb = self._node_world_bounds(node)
            if nb is not None:
                lows.append(nb[0])
                highs.append(nb[1])
        if not lows:
            return None
        return (
            (min(p[0] for p in lows), min(p[1] for p in lows), min(p[2] for p in lows)),
            (max(p[0] for p in highs), max(p[1] for p in highs), max(p[2] for p in highs)),
        )

    def bounds(self) -> tuple[Vec3, Vec3]:
        """Axis-aligned world bounds across all non-empty primitives."""
        lows: list[Vec3] = []
        highs: list[Vec3] = []
        for name in self._order:
            nb = self._node_world_bounds(self._nodes[name])
            if nb is not None:
                lows.append(nb[0])
                highs.append(nb[1])
        if not lows:
            return ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
        return (
            (min(p[0] for p in lows), min(p[1] for p in lows), min(p[2] for p in lows)),
            (max(p[0] for p in highs), max(p[1] for p in highs), max(p[2] for p in highs)),
        )

    def ground_and_center(self, *, center_x: bool = True, center_z: bool = True, ground_y: bool = True) -> Vec3:
        """Shift the whole scene (nodes, parts, world vertices, joint origins) onto `y=0` centered in X/Z."""
        low, high = self.bounds()
        dx = -((low[0] + high[0]) * 0.5) if center_x else 0.0
        dy = -low[1] if ground_y else 0.0
        dz = -((low[2] + high[2]) * 0.5) if center_z else 0.0
        for name in self._order:
            node = self._nodes[name]
            if node.is_part:
                node.world_origin = (node.world_origin[0] + dx, node.world_origin[1] + dy, node.world_origin[2] + dz)
                for mb in node.meshes.values():
                    mb.translate(dx, dy, dz)
            elif self._ancestor_part_origin(name) is not None:
                for mb in node.meshes.values():
                    mb.translate(dx, dy, dz)
            elif node.parent is None:
                node.translation = (node.translation[0] + dx, node.translation[1] + dy, node.translation[2] + dz)
        self._joints = {
            k: PhysicsJoint(
                name=j.name,
                kind=j.kind,
                parent=j.parent,
                child=j.child,
                origin=(j.origin[0] + dx, j.origin[1] + dy, j.origin[2] + dz),
                axis=j.axis,
                lower=j.lower,
                upper=j.upper,
                break_force=j.break_force,
                break_torque=j.break_torque,
            )
            for k, j in self._joints.items()
        }
        return (dx, dy, dz)

    def triangle_count(self) -> int:
        return sum(len(mb.indices) // 3 for node in self._nodes.values() for mb in node.meshes.values())

    def part_manifest(self) -> list[PartMeta]:
        """Structured list of all physics parts with their role, mass, joint kind, breakability and bounds."""
        joint_by_child = {j.child: j for j in self._joints.values()}
        out: list[PartMeta] = []
        for name in self._order:
            node = self._nodes[name]
            if not node.is_part:
                continue
            nb = self._part_world_bounds(name) or ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
            tris = sum(len(mb.indices) // 3 for n in self._part_subtree_nodes(name) for mb in n.meshes.values())
            j = joint_by_child.get(name)
            out.append(
                PartMeta(
                    name=name,
                    parent=node.parent,
                    role=node.role,
                    mass_kg=_round_num(node.mass_kg),
                    joint_kind=j.kind if j is not None else None,
                    breakable=node.breakable,
                    break_force=node.break_force,
                    bounds_min=(_round_num(nb[0][0]), _round_num(nb[0][1]), _round_num(nb[0][2])),
                    bounds_max=(_round_num(nb[1][0]), _round_num(nb[1][1]), _round_num(nb[1][2])),
                    triangles=tris,
                )
            )
        return out

    def recolour_parts(self, specs: Sequence[tuple[str, str, Sequence[str], bool]]) -> list[Part]:
        """Build validated `strata_python.colours.Part` entries for `(part_id, default_mat, mats, is_main)`."""
        used = {m for node in self._nodes.values() for m, mb in node.meshes.items() if not mb.empty()}
        parts: list[Part] = []
        for part_id, default_mat, mat_names, is_main in specs:
            present = [m for m in mat_names if m in used]
            if not present or default_mat not in self._materials:
                continue
            parts.append(
                Part(
                    id=part_id,
                    default=hex_value(self._materials[default_mat].colour),
                    main=is_main,
                    any_colour=True,
                    materials=present,
                )
            )
        if parts:
            check_parts(parts)
        return parts

    def to_glb(
        self,
        *,
        physics_static: bool = False,
        physics_mass: float = 0.0,
        per_part_physics: bool = False,
        include_move_clip: bool = False,
        friction: float = 0.6,
        restitution: float = 0.2,
        scene_extras: Mapping[str, Any] | None = None,
    ) -> bytes:
        """Export the scene as one deterministic, self-contained glTF 2.0 binary (GLB)."""
        if self.triangle_count() == 0:
            raise ValueError("Cannot export an empty scene with no triangles.")

        mat_index = {name: i for i, name in enumerate(self._materials)}
        materials_json = [spec.to_gltf() for spec in self._materials.values()]

        binary = bytearray()
        views: list[dict[str, Any]] = []
        accessors: list[dict[str, Any]] = []
        meshes_json: list[dict[str, Any]] = []
        nodes_json: list[dict[str, Any]] = []
        node_index = {name: i for i, name in enumerate(self._order)}

        def append_bytes(payload: bytes, target: int | None = 34962) -> int:
            binary.extend(b"\x00" * (-len(binary) % 4))
            offset = len(binary)
            binary.extend(payload)
            view: dict[str, Any] = {"buffer": 0, "byteOffset": offset, "byteLength": len(payload)}
            if target is not None:
                view["target"] = target
            views.append(view)
            return len(views) - 1

        # The same numbers are written once: repeated pieces (rows of windows, merlons) point at one copy of their arrays.
        written: dict[tuple[str, bytes], int] = {}

        def add_vec_accessor(
            values: Sequence[tuple[float, ...]] | NDArray[np.float32],
            acc_type: str,
            *,
            with_bounds: bool = False,
            target: int | None = 34962,
        ) -> int:
            arr = np.asarray(values, dtype="<f4")
            key = (acc_type, arr.tobytes())
            if key in written:
                return written[key]
            view_idx = append_bytes(arr.tobytes(), target)
            acc: dict[str, Any] = {
                "bufferView": view_idx,
                "componentType": 5126,
                "count": len(values),
                "type": acc_type,
            }
            if with_bounds:
                acc["min"] = [0.0 if float(v) == 0.0 else float(v) for v in arr.min(axis=0)]
                acc["max"] = [0.0 if float(v) == 0.0 else float(v) for v in arr.max(axis=0)]
            accessors.append(acc)
            written[key] = len(accessors) - 1
            return written[key]

        def add_index_accessor(indices: list[int]) -> int:
            use_u16 = max(indices) < 65535
            fmt = "<H" if use_u16 else "<I"
            comp = 5123 if use_u16 else 5125
            payload = struct.pack(f"{fmt[0]}{len(indices)}{fmt[1]}", *indices)
            key = (fmt, payload)
            if key in written:
                return written[key]
            view_idx = append_bytes(payload, 34963)
            accessors.append({"bufferView": view_idx, "componentType": comp, "count": len(indices), "type": "SCALAR"})
            written[key] = len(accessors) - 1
            return written[key]

        used_extensions: set[str] = set()
        for spec in self._materials.values():
            if spec.emissive is not None and abs(spec.emissive_strength - 1.0) > 1e-4:
                used_extensions.add(EMISSIVE_STRENGTH_EXT)

        shapes_list: list[dict[str, Any]] = []
        phys_mats: list[dict[str, Any]] = []
        phys_mat_index: dict[tuple[float, float], int] = {}

        def get_phys_mat(fric: float, rest: float) -> int:
            key = (_round_num(fric), _round_num(rest))
            if key not in phys_mat_index:
                phys_mat_index[key] = len(phys_mats)
                phys_mats.append(
                    {
                        "staticFriction": key[0],
                        "dynamicFriction": _round_num(key[0] * 0.85),
                        "restitution": key[1],
                    }
                )
            return phys_mat_index[key]

        animated_nodes = (
            {j.child for j in self._joints.values() if j.kind != "fixed"} if include_move_clip else set[str]()
        )
        export_world: dict[str, NDArray[np.float64]] = {}

        for name in self._order:
            node = self._nodes[name]
            entry: dict[str, Any] = {"name": name}
            w_p = export_world[node.parent] if node.parent is not None else np.eye(4, dtype=np.float64)
            if node.is_part:
                w_p_inv = np.linalg.inv(w_p)
                desired_w = _trs_matrix(node.world_origin, None, None)
                m_local = w_p_inv @ desired_w
                trs = _decompose_trs(m_local)
                if trs is not None:
                    t_loc, r_loc, s_loc = trs
                    if any(abs(v) > _EPS for v in t_loc):
                        entry["translation"] = [_round_num(v) for v in t_loc]
                    if any(abs(r_loc[i] - (0.0, 0.0, 0.0, 1.0)[i]) > 1e-6 for i in range(4)):
                        entry["rotation"] = [_round_num(v) for v in r_loc]
                    if any(abs(s_loc[i] - 1.0) > 1e-6 for i in range(3)):
                        entry["scale"] = [_round_num(v) for v in s_loc]
                    export_world[name] = desired_w
                elif name not in animated_nodes:
                    entry["matrix"] = [_round_num(float(v)) for v in m_local.T.ravel()]
                    export_world[name] = desired_w
                else:
                    t_loc = _mat_point(w_p_inv, node.world_origin)
                    if any(abs(v) > _EPS for v in t_loc):
                        entry["translation"] = [_round_num(v) for v in t_loc]
                    export_world[name] = w_p @ _trs_matrix(t_loc, None, None)
            else:
                if any(abs(v) > _EPS for v in node.translation):
                    entry["translation"] = [_round_num(v) for v in node.translation]
                if node.rotation is not None:
                    entry["rotation"] = [_round_num(v) for v in node.rotation]
                if node.scale is not None:
                    entry["scale"] = [_round_num(v) for v in node.scale]
                export_world[name] = w_p @ _trs_matrix(node.translation, node.rotation, node.scale)
            if node.children:
                entry["children"] = [node_index[c] for c in node.children]

            if node.meshes:
                in_world = node.is_part or self._ancestor_part_origin(name) is not None
                w_n = export_world[name]
                w_n_inv = np.linalg.inv(w_n) if in_world else np.eye(4, dtype=np.float64)
                pure_trans = in_world and _is_identity_rot_scale(w_n)
                prims: list[dict[str, Any]] = []
                for mat_name, mb in node.meshes.items():
                    if mb.empty():
                        continue
                    if not in_world:
                        positions = mb.positions
                        normals = mb.normals
                        indices = mb.indices
                    elif pure_trans:
                        ox, oy, oz = float(w_n[0, 3]), float(w_n[1, 3]), float(w_n[2, 3])
                        positions = [(p[0] - ox, p[1] - oy, p[2] - oz) for p in mb.positions]
                        normals = mb.normals
                        indices = mb.indices
                    else:
                        positions = [_mat_point(w_n_inv, p) for p in mb.positions]
                        nmat = w_n[:3, :3].T
                        normals = [
                            _norm((float(v[0]), float(v[1]), float(v[2])))
                            for v in (nmat @ np.array(n, dtype=np.float64) for n in mb.normals)
                        ]
                        if float(np.linalg.det(w_n_inv[:3, :3])) < 0.0:
                            indices: list[int] = []
                            for i in range(0, len(mb.indices) - 2, 3):
                                indices.extend((mb.indices[i], mb.indices[i + 2], mb.indices[i + 1]))
                        else:
                            indices = mb.indices
                    positions, normals, uvs, indices = _welded(positions, normals, mb.uvs, indices)
                    pos_acc = add_vec_accessor(positions, "VEC3", with_bounds=True)
                    nrm_acc = add_vec_accessor(normals, "VEC3")
                    uv_acc = add_vec_accessor(uvs, "VEC2")
                    idx_acc = add_index_accessor(indices)
                    prims.append(
                        {
                            "attributes": {"POSITION": pos_acc, "NORMAL": nrm_acc, "TEXCOORD_0": uv_acc},
                            "indices": idx_acc,
                            "material": mat_index[mat_name],
                        }
                    )
                if prims:
                    meshes_json.append({"name": name, "primitives": prims})
                    entry["mesh"] = len(meshes_json) - 1
            nodes_json.append(entry)

        if per_part_physics:
            for name in self._order:
                node = self._nodes[name]
                if not node.is_part:
                    continue
                idx = node_index[name]
                entry = nodes_json[idx]
                strata_meta: dict[str, Any] = dict(node.extras)
                if node.role:
                    strata_meta["role"] = node.role
                if node.breakable:
                    strata_meta["breakable"] = True
                if node.break_force is not None:
                    strata_meta["breakForce"] = _round_num(node.break_force)
                if strata_meta:
                    entry["extras"] = {"strata": strata_meta}
                if node.mass_kg > 0.0:
                    entry.setdefault("extensions", {})[PHYSICS_EXT] = {"motion": {"mass": _round_num(node.mass_kg)}}
                    used_extensions.add(PHYSICS_EXT)
                nb = self._part_world_bounds(name)
                if nb is not None and node.collider != "none":
                    pm_idx = get_phys_mat(node.friction, node.restitution)
                    if node.collider == "convex_hull" and "mesh" in entry:
                        entry.setdefault("extensions", {})[PHYSICS_EXT] = {
                            **entry.get("extensions", {}).get(PHYSICS_EXT, {}),
                            "collider": {"geometry": {"node": idx, "convexHull": True}, "physicsMaterial": pm_idx},
                        }
                    else:
                        sx = max(_round_num(nb[1][0] - nb[0][0]), 0.005)
                        sy = max(_round_num(nb[1][1] - nb[0][1]), 0.005)
                        sz = max(_round_num(nb[1][2] - nb[0][2]), 0.005)
                        cx = _round_num((nb[0][0] + nb[1][0]) * 0.5 - node.world_origin[0])
                        cy = _round_num((nb[0][1] + nb[1][1]) * 0.5 - node.world_origin[1])
                        cz = _round_num((nb[0][2] + nb[1][2]) * 0.5 - node.world_origin[2])
                        shape_idx = len(shapes_list)
                        shapes_list.append({"type": "box", "box": {"size": [sx, sy, sz]}})
                        col_idx = len(nodes_json)
                        nodes_json.append(
                            {
                                "name": f"{name}.collider",
                                "translation": [cx, cy, cz],
                                "extensions": {
                                    PHYSICS_EXT: {
                                        "collider": {"geometry": {"shape": shape_idx}, "physicsMaterial": pm_idx}
                                    }
                                },
                            }
                        )
                        entry.setdefault("children", []).append(col_idx)
                        used_extensions.add(SHAPES_EXT)
                    used_extensions.add(PHYSICS_EXT)

            phys_joints: list[dict[str, Any]] = []
            for j in self._joints.values():
                turn = _quat_align_x(j.axis)
                child_w = export_world[j.child]
                parent_w = export_world[j.parent]
                child_trs = _decompose_trs(child_w)
                parent_trs = _decompose_trs(parent_w)
                child_rot = child_trs[1] if child_trs is not None else self._node_world_rotation(j.child)
                parent_rot = parent_trs[1] if parent_trs is not None else self._node_world_rotation(j.parent)
                at_child_off = _mat_point(np.linalg.inv(child_w), j.origin)
                child_turn = _quat_mul(_quat_conj(child_rot), turn)
                parent_off = _mat_point(np.linalg.inv(parent_w), j.origin)
                parent_turn = _quat_mul(_quat_conj(parent_rot), turn)

                at_child_idx = len(nodes_json)
                child_frame: dict[str, Any] = {
                    "name": f"{j.name}-child",
                    "rotation": [_round_num(v) for v in child_turn],
                }
                if any(abs(v) > _EPS for v in at_child_off):
                    child_frame["translation"] = [_round_num(v) for v in at_child_off]
                nodes_json.append(child_frame)
                nodes_json[node_index[j.child]].setdefault("children", []).append(at_child_idx)

                joint_def: dict[str, Any] = {"limits": _joint_limits(j)}
                j_extras: dict[str, Any] = {}
                if j.break_force is not None:
                    j_extras["breakForce"] = _round_num(j.break_force)
                if j.break_torque is not None:
                    j_extras["breakTorque"] = _round_num(j.break_torque)
                if j_extras:
                    joint_def["extras"] = {"strata": j_extras}
                phys_joints.append(joint_def)

                parent_frame: dict[str, Any] = {
                    "name": j.name,
                    "translation": [_round_num(v) for v in parent_off],
                    "rotation": [_round_num(v) for v in parent_turn],
                    "extensions": {
                        PHYSICS_EXT: {"joint": {"connectedNode": at_child_idx, "joint": len(phys_joints) - 1}}
                    },
                }
                nodes_json.append(parent_frame)
                nodes_json[node_index[j.parent]].setdefault("children", []).append(len(nodes_json) - 1)
                used_extensions.add(PHYSICS_EXT)

            ext_block: dict[str, Any] = {}
            if shapes_list:
                ext_block[SHAPES_EXT] = {"shapes": shapes_list}
            if phys_mats or phys_joints:
                phys_doc: dict[str, Any] = {
                    "physicsMaterials": phys_mats
                    or [{"staticFriction": 0.6, "dynamicFriction": 0.51, "restitution": 0.2}]
                }
                if phys_joints:
                    phys_doc["physicsJoints"] = phys_joints
                ext_block[PHYSICS_EXT] = phys_doc
        else:
            ext_block = {}

        roots = [node_index[name] for name in self._order if self._nodes[name].parent is None]
        scene_entry: dict[str, Any] = {"nodes": roots}
        if scene_extras:
            scene_entry["extras"] = {"strata": dict(scene_extras)}

        doc: dict[str, Any] = {
            "asset": {"version": "2.0", "generator": "strata-python.model3d.builder"},
            "scene": 0,
            "scenes": [scene_entry],
            "nodes": nodes_json,
            "meshes": meshes_json,
            "materials": materials_json,
            "accessors": accessors,
            "bufferViews": views,
            "buffers": [{"byteLength": len(binary)}],
        }
        if ext_block:
            doc["extensions"] = ext_block

        if (physics_static or physics_mass > 0.0) and not per_part_physics:
            low, high = self.bounds()
            size = [max(_round_num(high[i] - low[i]), 0.001) for i in range(3)]
            mid = [_round_num((low[i] + high[i]) * 0.5) for i in range(3)]
            doc["extensions"] = {
                SHAPES_EXT: {"shapes": [{"type": "box", "box": {"size": size}}]},
                PHYSICS_EXT: {
                    "physicsMaterials": [
                        {
                            "staticFriction": _round_num(friction),
                            "dynamicFriction": _round_num(friction * 0.85),
                            "restitution": _round_num(restitution),
                        }
                    ]
                },
            }
            collider_idx = len(nodes_json)
            nodes_json.append(
                {
                    "name": "collider",
                    "translation": mid,
                    "extensions": {PHYSICS_EXT: {"collider": {"geometry": {"shape": 0}, "physicsMaterial": 0}}},
                }
            )
            if physics_mass > 0.0:
                model_idx = len(nodes_json)
                nodes_json.append(
                    {
                        "name": "model",
                        "children": [*roots, collider_idx],
                        "extensions": {PHYSICS_EXT: {"motion": {"mass": _round_num(physics_mass)}}},
                    }
                )
                doc["scenes"] = [{**scene_entry, "nodes": [model_idx]}]
            else:
                doc["scenes"] = [{**scene_entry, "nodes": [*roots, collider_idx]}]
            used_extensions.update((SHAPES_EXT, PHYSICS_EXT))

        if include_move_clip:
            moving = [j for j in self._joints.values() if j.kind != "fixed"]
            if moving:
                steps = 24
                times_acc = add_vec_accessor(
                    [(3.0 * i / steps,) for i in range(steps + 1)], "SCALAR", with_bounds=True, target=None
                )
                samplers: list[dict[str, Any]] = []
                channels: list[dict[str, Any]] = []
                for j in moving:
                    sp = self._nodes[j.child].parent
                    w_sp = export_world[sp] if sp is not None else np.eye(4, dtype=np.float64)
                    w_sp_inv = np.linalg.inv(w_sp)
                    sp_trs = _decompose_trs(w_sp) if sp is not None else None
                    q_sp: Quat = (
                        sp_trs[1]
                        if sp_trs is not None
                        else (self._node_world_rotation(sp) if sp is not None else (0.0, 0.0, 0.0, 1.0))
                    )
                    child_w = export_world[j.child]
                    child_trs = _decompose_trs(child_w)
                    q_c_rest: Quat = child_trs[1] if child_trs is not None else self._node_world_rotation(j.child)
                    o_c = _mat_point(child_w, (0.0, 0.0, 0.0))
                    u_w = _norm(j.axis)
                    if j.kind == "slide":
                        vals: list[tuple[float, ...]] = []
                        for i in range(steps + 1):
                            swing = (1.0 - math.cos(2.0 * math.pi * i / steps)) * 0.5
                            q = swing * (j.upper if j.upper > -j.lower else j.lower)
                            p_w = _add(o_c, _scale_v(u_w, q))
                            vals.append(_mat_point(w_sp_inv, p_w))
                        out_acc = add_vec_accessor(vals, "VEC3", target=None)
                        samplers.append({"input": times_acc, "output": out_acc, "interpolation": "LINEAR"})
                        channels.append(
                            {
                                "sampler": len(samplers) - 1,
                                "target": {"node": node_index[j.child], "path": "translation"},
                            }
                        )
                    else:
                        offset_vec = _sub(o_c, j.origin)
                        needs_pivot_t = _length(offset_vec) > 1e-6
                        rot_vals: list[tuple[float, ...]] = []
                        trans_vals: list[tuple[float, ...]] = []
                        prev_q: Quat | None = None
                        for i in range(steps + 1):
                            if j.kind == "spin":
                                q = 2.0 * math.pi * i / steps
                            else:
                                swing = (1.0 - math.cos(2.0 * math.pi * i / steps)) * 0.5
                                q = swing * (j.upper if j.upper > -j.lower else j.lower)
                            q_rot_w = _quat_axis_angle(u_w, q)
                            q_local = _quat_mul(_quat_conj(q_sp), _quat_mul(q_rot_w, q_c_rest))
                            if (
                                prev_q is not None
                                and q_local[0] * prev_q[0]
                                + q_local[1] * prev_q[1]
                                + q_local[2] * prev_q[2]
                                + q_local[3] * prev_q[3]
                                < 0.0
                            ):
                                q_local = (-q_local[0], -q_local[1], -q_local[2], -q_local[3])
                            prev_q = q_local
                            rot_vals.append(q_local)
                            if needs_pivot_t:
                                p_w = _add(j.origin, _quat_rot_vec(q_rot_w, offset_vec))
                                trans_vals.append(_mat_point(w_sp_inv, p_w))
                        rot_acc = add_vec_accessor(rot_vals, "VEC4", target=None)
                        samplers.append({"input": times_acc, "output": rot_acc, "interpolation": "LINEAR"})
                        channels.append(
                            {
                                "sampler": len(samplers) - 1,
                                "target": {"node": node_index[j.child], "path": "rotation"},
                            }
                        )
                        if needs_pivot_t:
                            t_acc = add_vec_accessor(trans_vals, "VEC3", target=None)
                            samplers.append({"input": times_acc, "output": t_acc, "interpolation": "LINEAR"})
                            channels.append(
                                {
                                    "sampler": len(samplers) - 1,
                                    "target": {"node": node_index[j.child], "path": "translation"},
                                }
                            )
                doc["animations"] = [{"name": "move", "channels": channels, "samplers": samplers}]

        if used_extensions:
            doc["extensionsUsed"] = sorted(used_extensions)

        binary.extend(b"\x00" * (-len(binary) % 4))
        doc["buffers"][0]["byteLength"] = len(binary)
        return slim(gltf.join_glb(doc, bytes(binary)))
