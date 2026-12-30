"""Error-bounded mesh simplification powered by bundled MIT `meshoptimizer`.

Supports closed solids, open sheets, vertex-coloured meshes, and textured meshes with UV seams
(`TEXCOORD_*`). Duplicate vertices sharing rounded `(POSITION, TEXCOORD_*, COLOR_0)` are welded
before calling `meshopt_simplify` / `meshopt_simplifyWithAttributes`, ignoring split `NORMAL`s so
hard-normal exports simplify cleanly, and clean creased normals are recomputed afterwards."""

# numpy exposes partially unknown array typing; boundaries are explicitly annotated.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

from __future__ import annotations

import copy
import hashlib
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
SIGNIFICANT = 0.005  # share of total surface area above which a primitive/piece is guarded from collapse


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


def _surface_area(positions: Points, faces: Faces, transform: NDArray[np.float64] | None = None) -> float:
    if len(faces) == 0:
        return 0.0
    pts = positions.astype(np.float64)
    if transform is not None:
        pts = pts @ transform
    corners = pts[faces]
    cross = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    return float(np.linalg.norm(cross, axis=1).sum()) * 0.5


def mesh_scales(doc: Json) -> dict[int, float]:
    """Return the maximum world-space uniform scale factor for each mesh index in a glTF doc."""
    nodes: list[Json] = doc.get("nodes", [])
    children = {int(c) for n in nodes for c in n.get("children", [])}
    out: dict[int, float] = {}
    walk = [(i, 1.0) for i in range(len(nodes)) if i not in children]
    while walk:
        i, above = walk.pop()
        node = nodes[i]
        if "matrix" in node:
            here = above * float(np.linalg.norm(np.array(node["matrix"], float).reshape(4, 4)[:3, :3], axis=1).max())
        else:
            here = above * max(abs(float(v)) for v in node.get("scale", [1, 1, 1]))
        if "mesh" in node:
            mid = int(node["mesh"])
            out[mid] = max(here, out.get(mid, 0.0))
        walk.extend((int(c), here) for c in node.get("children", []))
    return out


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

    n_verts = len(positions)
    flat_v = faces.reshape(-1)
    v_sum = np.zeros((n_verts, 3), dtype=np.float64)
    np.add.at(v_sum, flat_v, np.repeat(weighted, 3, axis=0))
    v_len = np.linalg.norm(v_sum, axis=1, keepdims=True)
    v_avg = v_sum / np.maximum(v_len, 1e-20)

    face_u = np.repeat(unit, 3, axis=0)
    dots = np.einsum("ij,ij->i", face_u, v_avg[flat_v])
    is_sharp_corner = (dots < half_cos) | (v_len[flat_v, 0] <= 1e-20)
    is_sharp_vert = np.zeros(n_verts, dtype=bool)
    is_sharp_vert[flat_v[is_sharp_corner]] = True
    is_used = np.zeros(n_verts, dtype=bool)
    is_used[flat_v] = True
    is_smooth = is_used & ~is_sharp_vert

    smooth_vids = np.flatnonzero(is_smooth)
    smooth_slot = np.full(n_verts, -1, dtype=np.int64)
    smooth_slot[smooth_vids] = np.arange(len(smooth_vids), dtype=np.int64)

    where_chunks: list[NDArray[np.intp]] = []
    nrm_chunks: list[NDArray[np.float64]] = []
    if len(smooth_vids):
        where_chunks.append(smooth_vids.astype(np.intp))
        nrm_chunks.append(v_avg[smooth_vids])
    next_slot = len(smooth_vids)

    out_faces = smooth_slot[faces]
    sharp_mask = out_faces < 0
    if sharp_mask.any():
        c_mask = is_sharp_vert[flat_v]
        sv_c_idx = np.flatnonzero(c_mask)
        sv_v = flat_v[sv_c_idx]
        order = np.argsort(sv_v, kind="mergesort")
        sv_v = sv_v[order]
        sv_c_idx = sv_c_idx[order]
        sv_f = sv_c_idx // 3

        change = np.flatnonzero(np.diff(sv_v)) + 1
        starts = np.concatenate(([0], change))
        ends = np.concatenate((change, [len(sv_v)]))
        valences = ends - starts
        v_ids = sv_v[starts]
        out_flat = out_faces.reshape(-1)

        for d in np.unique(valences).tolist():
            sel = np.flatnonzero(valences == d)
            if d <= 24 and len(sel) >= 4:
                offsets = np.arange(d, dtype=np.intp)[None, :]
                gather = starts[sel][:, None] + offsets
                c_mat = sv_c_idx[gather]
                f_mat = sv_f[gather]
                u_mat = unit[f_mat]
                w_mat = weighted[f_mat]
                sim = np.einsum("nij,nkj->nik", u_mat, u_mat) >= crease_cos
                n_mat = np.einsum("nik,nkj->nij", sim.astype(np.float64), w_mat)
                empty = ~sim.any(axis=2)
                if empty.any():
                    n_mat[empty] = u_mat[empty]
                n_len = np.linalg.norm(n_mat, axis=2, keepdims=True)
                n_mat = n_mat / np.maximum(n_len, 1e-20)
                bits = (sim.astype(np.uint64) << np.arange(d, dtype=np.uint64)[None, None, :]).sum(axis=2)
                v_local = np.broadcast_to(np.arange(len(sel), dtype=np.uint64)[:, None], (len(sel), d))
                flat_keys = ((v_local << np.uint64(d)) | bits).reshape(-1)
                _, first_idx, inv_idx = np.unique(flat_keys, return_index=True, return_inverse=True)
                out_flat[c_mat.reshape(-1)] = next_slot + inv_idx
                orig_v_rep = np.broadcast_to(v_ids[sel][:, None], (len(sel), d)).reshape(-1)
                where_chunks.append(orig_v_rep[first_idx].astype(np.intp))
                nrm_chunks.append(n_mat.reshape(-1, 3)[first_idx])
                next_slot += len(first_idx)
            else:
                extra_w: list[int] = []
                extra_n: list[NDArray[np.float64]] = []
                for idx_s in sel.tolist():
                    s0, e0 = int(starts[idx_s]), int(ends[idx_s])
                    v = int(v_ids[idx_s])
                    c_seg = sv_c_idx[s0:e0]
                    f_seg = sv_f[s0:e0]
                    u_seg = unit[f_seg]
                    w_seg = weighted[f_seg]
                    made: dict[bytes, int] = {}
                    # Compute similarity in bounded row chunks so high-valence vertices stay O(chunk * d) in memory.
                    chunk = 64
                    for start_c in range(0, len(c_seg), chunk):
                        sim_rows = (u_seg[start_c : start_c + chunk] @ u_seg.T) >= crease_cos
                        for off_c in range(len(sim_rows)):
                            i_c = start_c + off_c
                            row_m = sim_rows[off_c]
                            key = hashlib.blake2b(row_m.tobytes(), digest_size=16).digest()
                            slot = made.get(key, -1)
                            if slot < 0:
                                slot = next_slot
                                next_slot += 1
                                made[key] = slot
                                n = w_seg[row_m].sum(axis=0) if row_m.any() else u_seg[i_c]
                                nl = float(np.linalg.norm(n))
                                extra_w.append(v)
                                extra_n.append(n / max(nl, 1e-20))
                            out_flat[c_seg[i_c]] = slot
                if extra_w:
                    where_chunks.append(np.asarray(extra_w, dtype=np.intp))
                    nrm_chunks.append(np.asarray(extra_n, dtype=np.float64))

    out_where = np.concatenate(where_chunks) if where_chunks else np.empty(0, dtype=np.intp)
    out_nrms = np.vstack(nrm_chunks).astype(np.float32) if nrm_chunks else np.empty((0, 3), dtype=np.float32)
    return out_where, out_nrms, out_faces.astype(np.uint32)


def weld_attributes(
    positions: Points,
    faces: Faces,
    *,
    texcoords: dict[str, Points] | None = None,
    colors: Points | None = None,
    normals: Points | None = None,
) -> tuple[Points, Faces, dict[str, Points], Points | None, Points | None]:
    """Compact to referenced vertices and weld duplicates by rounded `(POSITION, TEXCOORD_*, COLOR_0)`.

    Vertices shared by opposing faces (angle > 120 deg, e.g. double-sided thin sheet-metal panels) are
    split into non-opposing clusters so welding never creates non-manifold 4-triangle edges."""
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
    wfaces_k = wfaces[keep]

    if len(wfaces_k) > 0:
        corners = wpos[wfaces_k].astype(np.float64)
        fn = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        fn_len = np.linalg.norm(fn, axis=1, keepdims=True)
        fn_u = fn / np.maximum(fn_len, 1e-20)
        n_wv = len(first_idx)
        wf_flat = wfaces_k.reshape(-1)
        c_u = np.repeat(fn_u, 3, axis=0)
        # Necessary condition for any opposing pair (dot < -0.5 => ||a-b||^2 > 3 => max axis span > 1.0):
        # unequal tessellation (e.g. 64 front + 4 back faces) can never hide an opposing normal.
        u_min = np.full((n_wv, 3), np.inf, dtype=np.float64)
        u_max = np.full((n_wv, 3), -np.inf, dtype=np.float64)
        np.minimum.at(u_min, wf_flat, c_u)
        np.maximum.at(u_max, wf_flat, c_u)
        u_cnt = np.bincount(wf_flat, minlength=n_wv)
        suspect = (u_cnt > 1) & ((u_max - u_min).max(axis=1) > 0.99)
        if suspect.any():
            extra_from: list[int] = []
            out_flat = wf_flat.copy()
            s_mask = suspect[wf_flat]
            sc_idx = np.flatnonzero(s_mask)
            sv = wf_flat[sc_idx]
            order = np.argsort(sv, kind="mergesort")
            sv = sv[order]
            sc_idx = sc_idx[order]
            change = np.flatnonzero(np.diff(sv)) + 1
            starts = np.concatenate(([0], change))
            ends = np.concatenate((change, [len(sv)]))
            next_vid = n_wv
            for s0, e0 in zip(starts.tolist(), ends.tolist(), strict=True):
                vid0 = int(sv[s0])
                c_seg = sc_idx[s0:e0]
                u_seg = c_u[c_seg]
                if len(u_seg) <= 128 and float((u_seg @ u_seg.T).min()) >= -0.5:
                    continue
                clusters: list[tuple[list[NDArray[np.float64]], int]] = []
                for ci_val, ui in zip(c_seg.tolist(), u_seg, strict=True):
                    matched = -1
                    for members, vid in clusters:
                        if all(float(np.dot(ui, member)) >= -0.5 for member in members):
                            matched = vid
                            if all(float(np.dot(ui, member)) < 0.9999 for member in members):
                                members.append(ui)
                            break
                    if matched < 0:
                        if not clusters:
                            matched = vid0
                        else:
                            matched = next_vid
                            next_vid += 1
                            extra_from.append(vid0)
                        clusters.append(([ui], matched))
                    out_flat[ci_val] = matched
            if extra_from:
                ef = np.asarray(extra_from, dtype=np.intp)
                wpos = np.vstack([wpos, wpos[ef]])
                wuvs = {k: np.vstack([v, v[ef]]) for k, v in wuvs.items()}
                wcols = None if wcols is None else np.vstack([wcols, wcols[ef]])
                wnrms = None if wnrms is None else np.vstack([wnrms, wnrms[ef]])
                wfaces_k = out_flat.reshape(-1, 3).astype(np.uint32)

    return wpos, wfaces_k, wuvs, wcols, wnrms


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
    min_area_ratio: float | None = None,
    area_transform: NDArray[np.float64] | None = None,
) -> SimplifiedPrimitive | None:
    """Simplify one indexed triangle primitive using `meshoptimizer`.

    Returns `None` only when `allow_drop=True` and every triangle collapsed within the error tolerance.
    When `not allow_drop and not prune`, retries halved error up to 6 times if a primitive collapses to
    0 triangles or drops below `min_area_ratio` of its original surface area."""
    if error < 0.0:
        raise ValueError(f"error must be non-negative; got {error}.")
    if not 0.0 <= ratio <= 1.0:
        raise ValueError(f"ratio must be between 0 and 1; got {ratio}.")
    if min_area_ratio is not None and not 0.0 <= min_area_ratio <= 1.0:
        raise ValueError(f"min_area_ratio must be between 0 and 1; got {min_area_ratio}.")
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

    def _run_meshopt(cur_error: float) -> tuple[NDArray[np.uint32], float]:
        if attr_mat is not None and weights is not None:
            return _meshopt.simplify_with_attributes(
                flat_idx, wpos, attr_mat, weights, target_ic, cur_error, options=options
            )
        return _meshopt.simplify(flat_idx, wpos, target_ic, cur_error, options=options)

    area_before = _surface_area(wpos, wfaces, area_transform) if min_area_ratio is not None else 0.0
    out_idx = np.empty(0, dtype=np.uint32)
    achieved = 0.0
    for attempt in range(7):
        cur_error = error / (2**attempt)
        out_idx, achieved = _run_meshopt(cur_error)
        if len(out_idx) == 0:
            if allow_drop:
                return None
            if prune or error == 0.0:
                break
            continue
        if min_area_ratio is not None and area_before > 0.0:
            area_after = _surface_area(wpos, out_idx.reshape(-1, 3).astype(np.uint32), area_transform)
            if area_after < area_before * min_area_ratio:
                out_idx = np.empty(0, dtype=np.uint32)
                if error == 0.0:
                    break
                continue
        break

    if len(out_idx) == 0:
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
    min_area_ratio: float | None = 0.95,
) -> SimplifyResult:
    """Simplify every non-skinned triangle primitive in a GLB while preserving images, UVs, colors, and animations.

    Defaults to `error=0.002` (0.2% of mesh radius): the super-close hero ingest baseline. Primitives
    accounting for at least 0.5% of total surface area respect `min_area_ratio` so thin walls stay intact,
    while microscopic primitives (< 0.5% area) simplify freely via zero-triangle halving retry."""
    if error < 0.0:
        raise ValueError(f"error must be non-negative; got {error}.")
    if not 0.0 <= ratio <= 1.0:
        raise ValueError(f"ratio must be between 0 and 1; got {ratio}.")
    if min_area_ratio is not None and not 0.0 <= min_area_ratio <= 1.0:
        raise ValueError(f"min_area_ratio must be between 0 and 1; got {min_area_ratio}.")

    model = gltf.Glb(data)
    doc = copy.deepcopy(model.doc)
    binary = model.binary

    skinned_meshes = {int(n["mesh"]) for n in doc.get("nodes", []) if "skin" in n and "mesh" in n}
    world_mats = model._world(model._nodes())  # pyright: ignore[reportPrivateUsage]
    placed_linears: dict[int, list[NDArray[np.float64]]] = {}
    for node_idx, at in world_mats.items():
        node = doc["nodes"][node_idx]
        if "mesh" in node:
            placed_linears.setdefault(int(node["mesh"]), []).append(at[:3, :3].T)

    # Pre-scan simplifiable primitives using their largest world-transformed placement (order-independent).
    prim_areas: dict[tuple[int, int], float] = {}
    prim_transforms: dict[tuple[int, int], NDArray[np.float64] | None] = {}
    total_area = 0.0
    if min_area_ratio is not None:
        for mesh_idx, mesh in enumerate(doc.get("meshes", [])):
            if mesh_idx in skinned_meshes:
                continue
            lins = placed_linears.get(mesh_idx)
            for prim_idx, p in enumerate(mesh.get("primitives", [])):
                attrs: Json = p.get("attributes", {})
                if p.get("mode", 4) == 4 and "indices" in p and "targets" not in p and "POSITION" in attrs:
                    pos_a = read_accessor(doc, binary, int(attrs["POSITION"])).astype(np.float32)
                    idx_a = read_accessor(doc, binary, int(p["indices"])).reshape(-1, 3).astype(np.uint32)
                    if lins:
                        best_lin: NDArray[np.float64] | None = None
                        area = -1.0
                        for lin in lins:
                            cand_area = _surface_area(pos_a, idx_a, lin)
                            if cand_area > area:
                                area = cand_area
                                best_lin = lin
                    else:
                        best_lin = None
                        area = _surface_area(pos_a, idx_a)
                    prim_areas[(mesh_idx, prim_idx)] = area
                    prim_transforms[(mesh_idx, prim_idx)] = best_lin
                    total_area += area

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
        for prim_idx, p in enumerate(mesh.get("primitives", [])):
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
            area_guard = (
                min_area_ratio
                if min_area_ratio is not None and prim_areas.get((mesh_idx, prim_idx), 0.0) >= SIGNIFICANT * total_area
                else None
            )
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
                min_area_ratio=area_guard,
                area_transform=prim_transforms.get((mesh_idx, prim_idx)),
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
