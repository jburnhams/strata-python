"""Error-bounded mesh simplification powered by bundled MIT `meshoptimizer`.

Supports closed solids, open sheets, vertex-coloured meshes, and textured meshes with UV seams
(`TEXCOORD_*`). Duplicate vertices sharing rounded `(POSITION, TEXCOORD_*, COLOR_0)` are welded
before calling `meshopt_simplify` / `meshopt_simplifyWithAttributes`, ignoring split `NORMAL`s so
hard-normal exports simplify cleanly, and clean creased normals are recomputed afterwards."""

# numpy exposes partially unknown array typing; boundaries are explicitly annotated.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from pydantic import Field

from strata_python.contracts import ApiModel
from strata_python.model3d import _meshopt, gltf

Json = dict[str, Any]
Points = NDArray[np.float32]
Faces = NDArray[np.uint32]

CREASE = math.cos(math.radians(35))
_HALF_CREASE = math.cos(math.radians(17.5))  # sufficient condition: all incident pairs within 35 deg
_TEXCOORD_WEIGHT = 0.5
_COLOR_WEIGHT = 1.0


class SimplifyReport(ApiModel):
    """Summary of geometry reduction performed by `simplify_glb`."""

    triangles_before: int = Field(ge=0)
    triangles_after: int = Field(ge=0)
    bytes_before: int = Field(ge=0)
    bytes_after: int = Field(ge=0)
    max_error: float = Field(ge=0.0)


@dataclass(frozen=True, slots=True)
class SimplifyResult:
    """Simplified GLB bytes paired with its `SimplifyReport`."""

    glb: bytes
    report: SimplifyReport


@dataclass(frozen=True, slots=True)
class SimplifiedPrimitive:
    """Simplified per-primitive vertex attributes and triangle indices."""

    positions: Points
    faces: Faces
    normals: Points | None
    texcoords: dict[str, Points]
    colors: Points | None
    color_width: int
    error: float


def read_accessor(doc: Json, binary: bytes, index: int) -> NDArray[Any]:
    """Read a glTF accessor's rows using its bufferView byteOffset and byteStride."""
    a = doc["accessors"][index]
    view = doc["bufferViews"][a["bufferView"]]
    width = gltf.WIDTHS[a["type"]]
    kind = np.dtype(gltf.COMPONENTS[a["componentType"]])
    if a["count"] == 0:
        return np.empty((0, width), kind)
    start = view.get("byteOffset", 0) + a.get("byteOffset", 0)
    stride = view.get("byteStride", width * kind.itemsize)
    raw = np.frombuffer(binary, np.uint8, count=stride * (a["count"] - 1) + width * kind.itemsize, offset=start)
    rows = np.lib.stride_tricks.sliding_window_view(raw, width * kind.itemsize)[::stride]
    return np.frombuffer(rows.tobytes(), kind).reshape(a["count"], width)


def _normalize_colors(raw: NDArray[Any]) -> Points:
    most = float(np.iinfo(raw.dtype).max) if raw.dtype.kind == "u" else 1.0
    return (raw.astype(np.float32) / most).astype(np.float32, copy=False)


def creased_normals(
    positions: Points,
    faces: Faces,
    crease_cos: float = CREASE,
) -> tuple[NDArray[np.intp], Points, Faces]:
    """Compute area-weighted creased normals, splitting vertices across sharp edges.

    Returns `(vertex_map, normals_f32, new_faces_u32)` so every attribute array can be remapped via
    `attr[vertex_map]`."""
    corners = positions[faces].astype(np.float64)
    weighted = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    unit = weighted / np.maximum(np.linalg.norm(weighted, axis=1, keepdims=True), 1e-20)
    half_cos = math.cos(math.acos(max(-1.0, min(1.0, crease_cos))) * 0.5)

    around: list[list[int]] = [[] for _ in range(len(positions))]
    for f, face in enumerate(faces.tolist()):
        for v in face:
            around[v].append(f)

    # Smooth-vertex fast path: skip tuple/dict keys when every incident face agrees within the crease angle.
    smooth_slot: list[int] = [-1] * len(positions)
    where: list[int] = []
    normals: list[NDArray[np.float64]] = []
    for v, near_list in enumerate(around):
        if not near_list:
            continue
        if len(near_list) == 1:
            smooth_slot[v] = len(where)
            where.append(v)
            normals.append(unit[near_list[0]])
            continue
        near = np.asarray(near_list, dtype=np.intp)
        avg = weighted[near].sum(axis=0)
        avg_norm = float(np.linalg.norm(avg))
        if avg_norm > 1e-20:
            avg_u = avg / avg_norm
            if bool((unit[near] @ avg_u >= half_cos).all()):
                smooth_slot[v] = len(where)
                where.append(v)
                normals.append(avg_u)

    made: dict[tuple[int, tuple[int, ...]], int] = {}
    out_faces = np.empty_like(faces)
    for f, face in enumerate(faces.tolist()):
        for k, v in enumerate(face):
            slot = smooth_slot[v]
            if slot >= 0:
                out_faces[f, k] = slot
                continue
            near = np.asarray(around[v], dtype=np.intp)
            group = near[unit[near] @ unit[f] >= crease_cos]
            key = (v, tuple(group.tolist()))
            slot = made.get(key, -1)
            if slot < 0:
                slot = len(where)
                made[key] = slot
                n = weighted[group].sum(axis=0) if len(group) else unit[f]
                normals.append(n / max(float(np.linalg.norm(n)), 1e-20))
                where.append(v)
            out_faces[f, k] = slot

    return np.asarray(where, dtype=np.intp), np.asarray(normals, dtype=np.float32), out_faces


def weld_attributes(
    positions: Points,
    faces: Faces,
    *,
    texcoords: dict[str, Points] | None = None,
    colors: Points | None = None,
    normals: Points | None = None,
) -> tuple[Points, Faces, dict[str, Points], Points | None, Points | None]:
    """Compact to referenced vertices and weld duplicates by rounded `(POSITION, TEXCOORD_*, COLOR_0)`."""
    used, renamed = np.unique(faces, return_inverse=True)
    pos = np.asarray(positions[used], dtype=np.float32)
    f_comp = renamed.reshape(-1, 3).astype(np.uint32)
    uvs = {k: np.asarray(v[used], dtype=np.float32) for k, v in (texcoords or {}).items()}
    cols = None if colors is None else np.asarray(colors[used], dtype=np.float32)
    nrms = None if normals is None else np.asarray(normals[used], dtype=np.float32)

    parts: list[NDArray[Any]] = [np.round(pos, 5)]
    for key in sorted(uvs):
        parts.append(np.round(uvs[key], 5))
    if cols is not None:
        parts.append(np.round(cols, 3))
    weld_key = np.hstack(parts)
    _, first, inv = np.unique(weld_key, axis=0, return_index=True, return_inverse=True)
    first_idx = first.astype(np.intp)
    wpos = pos[first_idx]
    wuvs = {k: v[first_idx] for k, v in uvs.items()}
    wcols = None if cols is None else cols[first_idx]
    wnrms = None if nrms is None else nrms[first_idx]
    wfaces = inv.reshape(-1)[f_comp].astype(np.uint32)
    keep = (wfaces[:, 0] != wfaces[:, 1]) & (wfaces[:, 1] != wfaces[:, 2]) & (wfaces[:, 2] != wfaces[:, 0])
    return wpos, wfaces[keep], wuvs, wcols, wnrms


def _pack_attributes(
    texcoords: dict[str, Points],
    colors: Points | None,
) -> tuple[Points | None, NDArray[np.float32] | None]:
    cols_list: list[Points] = []
    weights: list[float] = []
    if colors is not None and colors.shape[1] > 0:
        cols_list.append(colors)
        weights.extend([_COLOR_WEIGHT] * colors.shape[1])
    if "TEXCOORD_0" in texcoords and texcoords["TEXCOORD_0"].shape[1] > 0:
        uv0 = texcoords["TEXCOORD_0"]
        span = max(float(np.ptp(uv0, axis=0).max()), 1.0)
        uv_w = _TEXCOORD_WEIGHT / span
        cols_list.append(uv0)
        weights.extend([uv_w] * uv0.shape[1])
    if not cols_list:
        return None, None
    return np.hstack(cols_list).astype(np.float32, copy=False), np.asarray(weights, dtype=np.float32)


def simplify_primitive(
    positions: Points,
    faces: Faces,
    *,
    normals: Points | None = None,
    texcoords: dict[str, Points] | None = None,
    colors: Points | None = None,
    error: float = 0.002,
    ratio: float = 0.0,
    lock_border: bool = False,
    absolute_error: bool = False,
    prune: bool = False,
    recompute_normals: bool = True,
    allow_drop: bool = False,
) -> SimplifiedPrimitive | None:
    """Simplify one indexed triangle primitive using `meshoptimizer`.

    Returns `None` only when `allow_drop=True` and every triangle collapsed within the error tolerance."""
    if error < 0.0:
        raise ValueError(f"error must be non-negative; got {error}.")
    if not 0.0 <= ratio <= 1.0:
        raise ValueError(f"ratio must be between 0 and 1; got {ratio}.")
    uv_in = dict(texcoords or {})
    color_width = 0 if colors is None else int(colors.shape[1])

    wpos, wfaces, wuvs, wcols, wnrms = weld_attributes(
        positions, faces, texcoords=uv_in, colors=colors, normals=normals
    )
    if len(wfaces) == 0:
        return None if allow_drop else SimplifiedPrimitive(positions, faces, normals, uv_in, colors, color_width, 0.0)

    options = 0
    if lock_border:
        options |= _meshopt.LOCK_BORDER
    if absolute_error:
        options |= _meshopt.ERROR_ABSOLUTE
    if prune:
        options |= _meshopt.PRUNE

    target_ic = int(ratio * len(wfaces)) * 3
    attr_mat, weights = _pack_attributes(wuvs, wcols)
    flat_idx = wfaces.reshape(-1)
    if attr_mat is not None and weights is not None:
        out_idx, achieved = _meshopt.simplify_with_attributes(
            flat_idx, wpos, attr_mat, weights, target_ic, error, options=options
        )
    else:
        out_idx, achieved = _meshopt.simplify(flat_idx, wpos, target_ic, error, options=options)

    if len(out_idx) == 0:
        if allow_drop:
            return None
        return SimplifiedPrimitive(positions, faces, normals, uv_in, colors, color_width, 0.0)

    out_used, out_ren = np.unique(out_idx, return_inverse=True)
    out_used_i = out_used.astype(np.intp)
    out_pos = wpos[out_used_i]
    out_faces = out_ren.reshape(-1, 3).astype(np.uint32)
    out_uvs = {k: v[out_used_i] for k, v in wuvs.items()}
    out_cols = None if wcols is None else wcols[out_used_i]
    out_nrms: Points | None = None
    if recompute_normals and (normals is not None or len(out_faces) < len(faces)):
        vmap, out_nrms, out_faces = creased_normals(out_pos, out_faces)
        out_pos = out_pos[vmap]
        out_uvs = {k: v[vmap] for k, v in out_uvs.items()}
        out_cols = None if out_cols is None else out_cols[vmap]
    elif wnrms is not None:
        out_nrms = wnrms[out_used_i]

    return SimplifiedPrimitive(out_pos, out_faces, out_nrms, out_uvs, out_cols, color_width, achieved)


def _pack_indices(faces: Faces, vertex_count: int) -> tuple[NDArray[Any], int]:
    short = vertex_count < 65535
    return faces.reshape(-1).astype(np.uint16 if short else np.uint32), 5123 if short else 5125


def simplify_glb(
    data: bytes,
    *,
    error: float = 0.002,
    ratio: float = 0.0,
    lock_border: bool = False,
    absolute_error: bool = False,
    recompute_normals: bool = True,
) -> SimplifyResult:
    """Simplify every non-skinned triangle primitive in a GLB while preserving images, UVs, colors, and animations.

    Defaults to `error=0.002` (0.2% of mesh radius): the super-close hero ingest baseline."""
    if error < 0.0:
        raise ValueError(f"error must be non-negative; got {error}.")
    if not 0.0 <= ratio <= 1.0:
        raise ValueError(f"ratio must be between 0 and 1; got {ratio}.")

    model = gltf.Glb(data)
    doc = copy.deepcopy(model.doc)
    binary = model.binary

    skinned_meshes = {int(n["mesh"]) for n in doc.get("nodes", []) if "skin" in n and "mesh" in n}

    out = bytearray()
    views: list[Json] = []
    accessors: list[Json] = []

    def add_array(arr: NDArray[Any], kind: str, component: int, extra: Json | None = None) -> int:
        out.extend(b"\0" * (-len(out) % 4))
        raw = arr.tobytes()
        views.append({"buffer": 0, "byteOffset": len(out), "byteLength": len(raw)})
        out.extend(raw)
        acc: Json = {"bufferView": len(views) - 1, "componentType": component, "count": len(arr), "type": kind}
        if extra:
            acc.update(extra)
        accessors.append(acc)
        return len(accessors) - 1

    def add_raw(raw: bytes) -> int:
        out.extend(b"\0" * (-len(out) % 4))
        views.append({"buffer": 0, "byteOffset": len(out), "byteLength": len(raw)})
        out.extend(raw)
        return len(views) - 1

    copied_accessors: dict[int, int] = {}

    def copy_accessor(old_idx: int) -> int:
        if old_idx not in copied_accessors:
            a = doc["accessors"][old_idx]
            extra = {k: a[k] for k in ("min", "max", "normalized") if k in a}
            copied_accessors[old_idx] = add_array(
                read_accessor(doc, binary, old_idx), a["type"], a["componentType"], extra
            )
        return copied_accessors[old_idx]

    tris_before = 0
    tris_after = 0
    max_error = 0.0

    for mesh_idx, mesh in enumerate(doc.get("meshes", [])):
        is_skinned = mesh_idx in skinned_meshes
        for p in mesh.get("primitives", []):
            attrs: Json = p.get("attributes", {})
            can_simplify = (
                not is_skinned
                and p.get("mode", 4) == 4
                and "indices" in p
                and "targets" not in p
                and "POSITION" in attrs
            )
            if not can_simplify:
                if "indices" in p:
                    n_tris = int(doc["accessors"][p["indices"]]["count"]) // 3
                    tris_before += n_tris
                    tris_after += n_tris
                    p["indices"] = copy_accessor(int(p["indices"]))
                for k in list(attrs):
                    attrs[k] = copy_accessor(int(attrs[k]))
                for target in p.get("targets", []):
                    for k in list(target):
                        target[k] = copy_accessor(int(target[k]))
                continue

            positions = read_accessor(doc, binary, int(attrs["POSITION"])).astype(np.float32)
            faces = read_accessor(doc, binary, int(p["indices"])).reshape(-1, 3).astype(np.uint32)
            normals = read_accessor(doc, binary, int(attrs["NORMAL"])).astype(np.float32) if "NORMAL" in attrs else None
            texcoords = {
                k: read_accessor(doc, binary, int(attrs[k])).astype(np.float32)
                for k in sorted(attrs)
                if k.startswith("TEXCOORD_")
            }
            colors = (
                _normalize_colors(read_accessor(doc, binary, int(attrs["COLOR_0"]))) if "COLOR_0" in attrs else None
            )

            tris_before += len(faces)
            res = simplify_primitive(
                positions,
                faces,
                normals=normals,
                texcoords=texcoords,
                colors=colors,
                error=error,
                ratio=ratio,
                lock_border=lock_border,
                absolute_error=absolute_error,
                recompute_normals=recompute_normals,
                allow_drop=False,
            )
            if res is None:  # unreachable when allow_drop=False; satisfies strict typing
                continue  # pragma: no cover
            tris_after += len(res.faces)
            max_error = max(max_error, res.error)

            bounds = {"min": res.positions.min(axis=0).tolist(), "max": res.positions.max(axis=0).tolist()}
            new_attrs: Json = {"POSITION": add_array(res.positions, "VEC3", 5126, bounds)}
            if res.normals is not None:
                new_attrs["NORMAL"] = add_array(res.normals, "VEC3", 5126)
            for k in sorted(res.texcoords):
                uv = res.texcoords[k]
                new_attrs[k] = add_array(uv, f"VEC{uv.shape[1]}", 5126)
            if res.colors is not None:
                new_attrs["COLOR_0"] = add_array(res.colors, f"VEC{res.color_width}", 5126)
            p["attributes"] = new_attrs
            idx_arr, idx_comp = _pack_indices(res.faces, len(res.positions))
            p["indices"] = add_array(idx_arr, "SCALAR", idx_comp)

    for skin in doc.get("skins", []):
        if "inverseBindMatrices" in skin:
            skin["inverseBindMatrices"] = copy_accessor(int(skin["inverseBindMatrices"]))
    for clip in doc.get("animations", []):
        for sampler in clip.get("samplers", []):
            sampler["input"] = copy_accessor(int(sampler["input"]))
            sampler["output"] = copy_accessor(int(sampler["output"]))
    for img in doc.get("images", []):
        if "bufferView" in img:
            old_view = model.doc["bufferViews"][int(img["bufferView"])]
            start = int(old_view.get("byteOffset", 0))
            end = start + int(old_view["byteLength"])
            img["bufferView"] = add_raw(binary[start:end])

    out.extend(b"\0" * (-len(out) % 4))
    doc["buffers"] = [{"byteLength": len(out)}] if out else []
    doc["bufferViews"] = views
    doc["accessors"] = accessors
    if not doc["buffers"]:
        doc.pop("buffers")
    out_glb = gltf.join_glb(doc, bytes(out))
    return SimplifyResult(
        glb=out_glb,
        report=SimplifyReport(
            triangles_before=tris_before,
            triangles_after=tris_after,
            bytes_before=len(data),
            bytes_after=len(out_glb),
            max_error=max_error,
        ),
    )
