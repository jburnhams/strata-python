"""Lighter copies of a model: the same parts, joints, materials and movements with fewer triangles.

Made from the stored GLB when first asked for and kept beside the stills: the master never changes, so neither does a
copy. Each shape is simplified on its own with the bundled MIT `meshoptimizer` (`model3d._meshopt`), which bounds how
far a surface may move while preserving UV seams and vertex colours, so a level means the same on a spoon and a sofa.
Supports plain and textured models, open or closed; skinned models and morph targets keep their full detail.

`tiny` and `speck` are for something a few points across, or one of thousands (a leaf on a hedge). For untextured
shapes corners in one cell of a grid become one; textured shapes use `meshoptimizer` with `PRUNE` so UV seams stay
intact."""

# numpy exposes partially unknown array typing; boundaries are explicitly annotated.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportPrivateUsage=false

import math
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from strata_python.model3d import _meshopt, gltf, simplify

Level = Literal["full", "medium", "low", "tiny", "speck"]
Lighter = Literal["medium", "low", "tiny", "speck"]
VERSION = 5  # in the cached file's name: raise it when the simplifying changes

# For each level: how far a surface may move, as a share of the model's longest side, and as a multiple of the shape's
# own thickness (twice volume over area for closed solids, half the middle extent for open shapes), so thin things (a
# bicycle's spokes) are not simplified out of sight. None for the second: the level is coarse (`tiny`/`speck`).
LEVELS: dict[Lighter, tuple[float, float | None]] = {
    "medium": (0.003, 0.5),
    "low": (0.008, 1.0),
    "tiny": (0.03, None),
    "speck": (0.08, None),
}
AREA_KEPT: dict[Literal["medium", "low"], float] = {
    "medium": 0.95,
    "low": 0.90,
}
MAIN = 0.25  # a shape with this share of the model's surface or more is what the model looks like
KEPT = 0.5  # and at least this much of its surface is kept, by a finer pass if need be
TRIES = 3
CREASE = math.cos(math.radians(35))  # faces closer than this are one surface, sharper is an edge (the kit's own)

Points = NDArray[np.float32]
Floats = NDArray[np.float64]
Faces = NDArray[np.uint32]

_read = simplify.read_accessor


plain = gltf.is_plain_doc


def supported(doc: dict[str, Any]) -> bool:
    """Whether a model can be simplified (plain or textured, open or closed; no skins or morph targets)."""
    if doc.get("skins"):
        return False
    allowed = {"POSITION", "NORMAL", "COLOR_0", "TANGENT"}
    return all(
        p.get("mode", 4) == 4
        and "indices" in p
        and "targets" not in p
        and all(k in allowed or k.startswith("TEXCOORD_") for k in p["attributes"])
        for mesh in doc.get("meshes", [])
        for p in mesh["primitives"]
    )


def _painted(doc: dict[str, Any], binary: bytes, p: dict[str, Any]) -> Points:
    """A shape's corners, each its place and then its vertex colour if it has one (0 to 1)."""
    points = _read(doc, binary, p["attributes"]["POSITION"]).astype(np.float32)
    if "COLOR_0" not in p["attributes"]:
        return points
    colours = _read(doc, binary, p["attributes"]["COLOR_0"])
    most = float(np.iinfo(colours.dtype).max) if colours.dtype.kind == "u" else 1.0
    return np.concatenate([points, colours.astype(np.float32) / most], axis=1)


def _is_closed_welded(positions: Points, faces: Faces) -> bool:
    _, where = np.unique(np.round(positions, 5), axis=0, return_inverse=True)
    keys = where.reshape(-1)[faces].astype(np.int64)
    if len(keys) == 0:
        return False
    n = int(keys.max()) + 1
    e0 = keys[:, [0, 1, 2]].reshape(-1)
    e1 = keys[:, [1, 2, 0]].reshape(-1)
    if n < 3_000_000_000:
        fwd = e0 * n + e1
        rev = e1 * n + e0
        there, counts = np.unique(fwd, return_counts=True)
        back, others = np.unique(rev, return_counts=True)
    else:
        edges = np.column_stack([e0, e1])
        there, counts = np.unique(edges, axis=0, return_counts=True)
        back, others = np.unique(edges[:, ::-1], axis=0, return_counts=True)
    return np.array_equal(there, back) and np.array_equal(counts, others)


def _thickness(positions: Points, faces: Faces) -> float:
    corners = positions[faces].astype(np.float64)
    cross = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    area = float(np.linalg.norm(cross, axis=1).sum()) / 2
    if area <= 0.0:
        return 0.0
    if _is_closed_welded(positions, faces):
        volume = abs(float(np.einsum("ij,ij->i", corners[:, 0], np.cross(corners[:, 1], corners[:, 2])).sum())) / 6
        if volume > 0.0:
            return 2.0 * volume / area
    extents = np.sort(np.ptp(positions.astype(np.float64), axis=0))
    return 0.5 * float(extents[1]) if extents[1] > 0.0 else float(extents[2])


def _simplify(points: Points, faces: Faces, steps: list[tuple[float, float]]) -> list[tuple[Points, Faces]]:  # pyright: ignore[reportUnusedFunction]
    """The lighter shapes `steps` (share, thin) give; `share` is already in the shape's own units.

    Used directly by `model3d.waste` as well as `lighten`."""
    pos = np.asarray(points[:, :3], dtype=np.float32)
    cols = np.asarray(points[:, 3:], dtype=np.float32) if points.shape[1] > 3 else None
    wpos, wfaces, _, wcols, _ = simplify.weld_attributes(pos, faces, colors=cols)
    if len(wfaces) == 0:
        return []
    thick = _thickness(wpos, wfaces)
    if thick <= 0.0:
        return []
    flat_idx = wfaces.reshape(-1)
    found: list[tuple[Points, Faces]] = []
    for share, thin in steps:
        tol = min(share, thin * thick)
        if wcols is not None:
            weights = np.full(wcols.shape[1], simplify._COLOR_WEIGHT, dtype=np.float32)
            out_idx, _ = _meshopt.simplify_with_attributes(
                flat_idx, wpos, wcols, weights, 0, tol, options=_meshopt.ERROR_ABSOLUTE
            )
        else:
            out_idx, _ = _meshopt.simplify(flat_idx, wpos, 0, tol, options=_meshopt.ERROR_ABSOLUTE)
        if len(out_idx) == 0:
            continue
        out_used, out_ren = np.unique(out_idx, return_inverse=True)
        out_faces = out_ren.reshape(-1, 3).astype(np.uint32)
        if len(out_faces) < len(faces):
            out_pos = wpos[out_used.astype(np.intp)]
            out_pts = out_pos if wcols is None else np.concatenate([out_pos, wcols[out_used.astype(np.intp)]], axis=1)
            found.append((out_pts.astype(np.float32, copy=False), out_faces))
    return found


def _area(points: NDArray[np.floating[Any]], faces: Faces) -> float:
    corners = points[faces][:, :, :3].astype(np.float64)
    cross = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    return float(np.linalg.norm(cross, axis=1).sum()) / 2


def _clustered(points: Points, faces: Faces, cell: float) -> tuple[Points, Faces]:
    """The corners in each cell of a grid made one, at their mean, and the faces that are still faces. Two that now lie
    on each other facing opposite ways (a leaf's two sides) both stay."""
    keys = np.floor((points[:, :3] - points[:, :3].min(axis=0)) / cell).astype(np.int64)
    _, group = np.unique(keys, axis=0, return_inverse=True)
    group = group.reshape(-1)
    means = np.zeros((int(group.max()) + 1, points.shape[1]))
    np.add.at(means, group, points)
    means /= np.bincount(group)[:, None]
    made = group[faces]
    made = made[(made[:, 0] != made[:, 1]) & (made[:, 1] != made[:, 2]) & (made[:, 2] != made[:, 0])]
    if len(made):
        turn = (np.arange(3) + made.argmin(axis=1)[:, None]) % 3
        made = np.unique(np.take_along_axis(made, turn, axis=1), axis=0)
    used, renamed = np.unique(made, return_inverse=True)
    return means[used].astype(np.float32), renamed.reshape(-1, 3).astype(np.uint32)


def _coarse(points: Points, faces: Faces, cell: float, main: bool) -> tuple[Points, Faces] | None:
    """A plain shape on a grid of `cell`; None when nothing of it is left and it is too small to be missed."""
    before = _area(points, faces)
    for finer in range(TRIES if main else 1):
        made = _clustered(points, faces, cell / 2**finer)
        if not main or _area(*made) >= before * KEPT:
            break
    else:
        return points, faces
    return made if len(made[1]) else None


def _coarse_textured(
    pos: Points,
    cols: Points | None,
    uvs: dict[str, Points],
    faces: Faces,
    tol: float,
    main: bool,
) -> simplify.SimplifiedPrimitive | None:
    """Coarse level for textured primitives using `meshoptimizer` (`ERROR_ABSOLUTE | PRUNE`) so UVs stay clean."""
    before = _area(pos, faces)
    for finer in range(TRIES if main else 1):
        res = simplify.simplify_primitive(
            pos,
            faces,
            normals=np.zeros((len(pos), 3), dtype=np.float32),
            texcoords=uvs,
            colors=cols,
            error=tol / 2**finer,
            absolute_error=True,
            prune=True,
            recompute_normals=True,
            allow_drop=True,
        )
        if res is None:
            if not main:
                return None
            continue
        if not main or _area(res.positions, res.faces) >= before * KEPT:
            return res
    return (
        None
        if not main
        else simplify.SimplifiedPrimitive(pos, faces, None, uvs, cols, 0 if cols is None else int(cols.shape[1]), 0.0)
    )


def _drop_empty(doc: dict[str, Any]) -> None:
    """Meshes left with no shape go, and the nodes that drew them draw nothing (they may still be moved)."""
    meshes: list[dict[str, Any]] = doc.get("meshes", [])
    kept = [i for i, mesh in enumerate(meshes) if mesh["primitives"]]
    renamed = {old: new for new, old in enumerate(kept)}
    for node in doc.get("nodes", []):
        if "mesh" in node:
            if node["mesh"] in renamed:
                node["mesh"] = renamed[node["mesh"]]
            else:
                del node["mesh"]
    doc["meshes"] = [meshes[i] for i in kept]


def _indices(faces: Faces, corners: int) -> tuple[NDArray[Any], int]:
    """Two bytes each where they reach, which halves the largest part of a small shape."""
    short = corners < 65535  # 65535 itself is glTF's restart value
    return faces.reshape(-1).astype(np.uint16 if short else np.uint32), 5123 if short else 5125


def _bytes(points: Points, normals: Points | None, uvs: dict[str, Points], faces: Faces) -> int:
    """What a shape takes in the file."""
    uv_bytes = sum(v.nbytes for v in uvs.values())
    return (
        points.nbytes + (0 if normals is None else normals.nbytes) + uv_bytes + _indices(faces, len(points))[0].nbytes
    )


def _creased(points: Points, faces: Faces) -> tuple[Points, Points, Faces]:
    """Corners with normals: smoothed over the faces that meet gently, split where they meet at an edge."""
    vmap, normals, out_faces = simplify.creased_normals(points[:, :3], faces, crease_cos=CREASE)
    return points[vmap], normals, out_faces


def _scales(doc: dict[str, Any]) -> dict[int, float]:
    """How much each mesh is enlarged where it is drawn: an imported model is sized by a node's scale."""
    return simplify.mesh_scales(doc)


def _placed_all(model: gltf.Glb) -> dict[int, list[Floats]]:
    """All linear placements (3, 3) for each drawn mesh index, for order-independent world-space area checks."""
    world = model._world(model._nodes())
    nodes: list[dict[str, Any]] = model.doc.get("nodes", [])
    out: dict[int, list[Floats]] = {}
    for i, at in world.items():
        if "mesh" in nodes[i]:
            out.setdefault(nodes[i]["mesh"], []).append(at[:3, :3].T)
    return out


def _drawn(doc: dict[str, Any]) -> bool:
    """Whether the scene that is shown still has a shape in it."""
    nodes: list[dict[str, Any]] = doc.get("nodes", [])
    scenes: list[dict[str, Any]] = doc.get("scenes", [])
    todo = list(scenes[doc.get("scene", 0)].get("nodes", [])) if scenes else list(range(len(nodes)))
    while todo:
        node = nodes[todo.pop()]
        if "mesh" in node and doc["meshes"][node["mesh"]]["primitives"]:
            return True
        todo += node.get("children", [])
    return False


def _pack_level(
    model: gltf.Glb,
    prim_states: list[
        list[
            tuple[
                dict[str, Any],
                Points,
                Points | None,
                Points | None,
                dict[str, Points],
                Faces,
            ]
        ]
    ],
) -> bytes | None:
    """Serialize one LOD's primitive states into a GLB; returns None if nothing in the scene remains drawn."""
    import copy

    doc = copy.deepcopy(model.doc)
    binary = model.binary
    out = bytearray()
    views: list[dict[str, Any]] = []
    accessors: list[dict[str, Any]] = []

    def add(array: NDArray[Any], kind: str, component: int, extra: dict[str, Any] | None = None) -> int:
        out.extend(b"\0" * (-len(out) % 4))
        raw = array.tobytes()
        views.append({"buffer": 0, "byteOffset": len(out), "byteLength": len(raw)})
        out.extend(raw)
        a = {"bufferView": len(views) - 1, "componentType": component, "count": len(array), "type": kind}
        accessors.append(a | (extra or {}))
        return len(accessors) - 1

    def add_raw(raw: bytes) -> int:
        out.extend(b"\0" * (-len(out) % 4))
        views.append({"buffer": 0, "byteOffset": len(out), "byteLength": len(raw)})
        out.extend(raw)
        return len(views) - 1

    for mesh, states in zip(doc.get("meshes", []), prim_states, strict=True):
        left: list[dict[str, Any]] = []
        for p_tmpl, best_pos, best_cols, best_nrm, best_uvs, best_faces in states:
            p = copy.deepcopy(p_tmpl)
            bounds = {"min": best_pos.min(axis=0).tolist(), "max": best_pos.max(axis=0).tolist()}
            new_attrs: dict[str, int] = {"POSITION": add(best_pos, "VEC3", 5126, bounds)}
            if best_cols is not None and best_cols.shape[1]:
                new_attrs["COLOR_0"] = add(best_cols, f"VEC{best_cols.shape[1]}", 5126)
            if best_nrm is not None:
                new_attrs["NORMAL"] = add(best_nrm, "VEC3", 5126)
            for k in sorted(best_uvs):
                uv = best_uvs[k]
                new_attrs[k] = add(uv, f"VEC{uv.shape[1]}", 5126)
            p["attributes"] = new_attrs
            indices, component = _indices(best_faces, len(best_pos))
            p["indices"] = add(indices, "SCALAR", component)
            left.append(p)
        mesh["primitives"] = left

    if not _drawn(doc):
        return None
    _drop_empty(doc)

    kept: dict[int, int] = {}
    for clip in doc.get("animations", []):
        for sampler in clip["samplers"]:
            for end in ("input", "output"):
                old = sampler[end]
                if old not in kept:
                    a = model.doc["accessors"][old]
                    extra = {k: a[k] for k in ("min", "max", "normalized") if k in a}
                    kept[old] = add(_read(model.doc, binary, old), a["type"], a["componentType"], extra)
                sampler[end] = kept[old]

    for img in doc.get("images", []):
        if "bufferView" in img:
            old_view = model.doc["bufferViews"][int(img["bufferView"])]
            start = int(old_view.get("byteOffset", 0))
            end = start + int(old_view["byteLength"])
            img["bufferView"] = add_raw(binary[start:end])

    out.extend(b"\0" * (-len(out) % 4))
    doc["buffers"], doc["bufferViews"], doc["accessors"] = [{"byteLength": len(out)}], views, accessors
    return gltf.join_glb(doc, bytes(out))


def _lighten_upto(data: bytes, upto: Lighter) -> dict[Lighter, bytes]:
    """Build levels from `medium` through `upto` in a single non-recursive pass."""
    model = gltf.Glb(data)
    doc, binary = model.doc, model.binary
    if not supported(doc):
        raise ValueError("This model has a skeleton or morph targets, so it has only its full detail.")
    names: list[Lighter] = list(LEVELS)
    wanted = names[: names.index(upto) + 1]
    longest = max(model.size)
    scales = _scales(doc)
    placed_all = _placed_all(model)

    orig_meshes: list[
        list[
            tuple[
                dict[str, Any],
                Points,
                Points | None,
                Points | None,
                dict[str, Points],
                Faces,
                float,
                Floats | None,
                float,
                int,
            ]
        ]
    ] = []
    total = 0.0
    for m, mesh in enumerate(doc.get("meshes", [])):
        lins = placed_all.get(m)
        prims: list[
            tuple[
                dict[str, Any],
                Points,
                Points | None,
                Points | None,
                dict[str, Points],
                Faces,
                float,
                Floats | None,
                float,
                int,
            ]
        ] = []
        for p in mesh["primitives"]:
            attrs = p["attributes"]
            points = _painted(doc, binary, p)
            faces = _read(doc, binary, p["indices"]).reshape(-1, 3).astype(np.uint32)
            normals: Points | None = (
                _read(doc, binary, attrs["NORMAL"]).astype(np.float32) if "NORMAL" in attrs else None
            )
            uvs = {
                k: _read(doc, binary, attrs[k]).astype(np.float32) for k in sorted(attrs) if k.startswith("TEXCOORD_")
            }
            used, renamed = np.unique(faces, return_inverse=True)
            points, faces = points[used], renamed.reshape(-1, 3).astype(np.uint32)
            normals = None if normals is None else normals[used]
            uvs = {k: v[used] for k, v in uvs.items()}
            pos = points[:, :3]
            cols = points[:, 3:] if points.shape[1] > 3 else None
            if lins:
                best_lin: Floats | None = None
                placed_area = -1.0
                for lin in lins:
                    cand_area = _area(pos @ lin, faces)
                    if cand_area > placed_area:
                        placed_area = cand_area
                        best_lin = lin
            else:
                best_lin = None
                placed_area = 0.0
            total += placed_area
            wpos, wfaces, _, _, _ = simplify.weld_attributes(pos, faces, texcoords=uvs, colors=cols)
            thick = _thickness(wpos, wfaces) if len(wfaces) else 0.0
            size = _bytes(points, normals, uvs, faces)
            prims.append((p, pos, cols, normals, uvs, faces, placed_area, best_lin, thick, size))
        orig_meshes.append(prims)

    # Current best per-primitive state across fine steps (`medium`, then `low`).
    best_meshes: list[
        list[tuple[dict[str, Any], Points, Points | None, Points | None, dict[str, Points], Faces, int]]
    ] = [
        [(p, pos, cols, nrm, uvs, faces, size) for p, pos, cols, nrm, uvs, faces, _, _, _, size in prims]
        for prims in orig_meshes
    ]

    results: dict[Lighter, bytes] = {}
    above = data
    fine_levels: list[Lighter] = [lvl for lvl in wanted if LEVELS[lvl][1] is not None]
    coarse_levels: list[Lighter] = [lvl for lvl in wanted if LEVELS[lvl][1] is None]

    for lvl in fine_levels:
        share_frac, thin = LEVELS[lvl]
        if thin is None:
            continue
        for m, prims in enumerate(orig_meshes):
            scale = scales.get(m) or 1.0
            share = share_frac * longest / scale
            for pi, (_p, pos, cols, normals, uvs, faces, placed_area, best_lin, thick, _orig_size) in enumerate(prims):
                if thick <= 0.0:
                    continue
                p_tmpl, *_, cur_size = best_meshes[m][pi]
                area_guard = (
                    AREA_KEPT[lvl] if lvl in ("medium", "low") and placed_area >= total * simplify.SIGNIFICANT else None
                )
                cand = simplify.simplify_primitive(
                    pos,
                    faces,
                    normals=normals,
                    texcoords=uvs,
                    colors=cols,
                    error=min(share, thin * thick),
                    absolute_error=True,
                    recompute_normals=True,
                    allow_drop=False,
                    min_area_ratio=area_guard,
                    area_transform=best_lin,
                )
                if cand is None or len(cand.faces) > len(faces):
                    continue
                cand_pts = (
                    cand.positions if cand.colors is None else np.concatenate([cand.positions, cand.colors], axis=1)
                )
                cand_bytes = _bytes(cand_pts, cand.normals, cand.texcoords, cand.faces)
                if cand_bytes < cur_size:
                    best_meshes[m][pi] = (
                        p_tmpl,
                        cand.positions,
                        cand.colors,
                        cand.normals,
                        cand.texcoords,
                        cand.faces,
                        cand_bytes,
                    )
        packed_states = [[(p, bp, bc, bn, bu, bf) for p, bp, bc, bn, bu, bf, _sz in prims] for prims in best_meshes]
        made_file = _pack_level(model, packed_states)
        chosen = made_file if made_file is not None and len(made_file) < len(above) else above
        results[lvl] = chosen
        above = chosen

    # If a coarse level is requested directly, start from the fine state achieved after `low`.
    for lvl in coarse_levels:
        cell_share = LEVELS[lvl][0]
        coarse_states: list[
            list[tuple[dict[str, Any], Points, Points | None, Points | None, dict[str, Points], Faces]]
        ] = []
        for m, best_prims in enumerate(best_meshes):
            scale = scales.get(m) or 1.0
            left_prims: list[tuple[dict[str, Any], Points, Points | None, Points | None, dict[str, Points], Faces]] = []
            for pi, (p_tmpl, best_pos, best_cols, best_nrm, best_uvs, best_faces, _sz) in enumerate(best_prims):
                best_lin = orig_meshes[m][pi][7]
                main = best_lin is not None and _area(best_pos @ best_lin, best_faces) >= total * MAIN
                if best_uvs:
                    coarse_res = _coarse_textured(
                        best_pos, best_cols, best_uvs, best_faces, cell_share * longest / scale, main
                    )
                    if coarse_res is None:
                        continue
                    if len(coarse_res.faces) < len(best_faces):
                        left_prims.append(
                            (
                                p_tmpl,
                                coarse_res.positions,
                                coarse_res.colors,
                                coarse_res.normals,
                                coarse_res.texcoords,
                                coarse_res.faces,
                            )
                        )
                    else:
                        left_prims.append((p_tmpl, best_pos, best_cols, best_nrm, best_uvs, best_faces))
                else:
                    best_pts = best_pos if best_cols is None else np.concatenate([best_pos, best_cols], axis=1)
                    found = _coarse(best_pts, best_faces, cell_share * longest / scale, main)
                    if found is None:
                        continue
                    if len(found[1]) < len(best_faces):
                        creased_pts, c_nrm, c_faces = _creased(*found)
                        c_pos = creased_pts[:, :3]
                        c_cols = creased_pts[:, 3:] if creased_pts.shape[1] > 3 else None
                        left_prims.append((p_tmpl, c_pos, c_cols, c_nrm, best_uvs, c_faces))
                    else:
                        left_prims.append((p_tmpl, best_pos, best_cols, best_nrm, best_uvs, best_faces))
            coarse_states.append(left_prims)
        made_file = _pack_level(model, coarse_states)
        chosen = made_file if made_file is not None and len(made_file) < len(above) else above
        results[lvl] = chosen
        above = chosen

    return results


def lighten(data: bytes, level: Lighter) -> bytes:
    """`data`, a non-skinned self-contained GLB, at a level of detail. ValueError for unsupported models."""
    return _lighten_upto(data, level)[level]


def lighten_all(data: bytes) -> dict[Lighter, bytes]:
    """Build all lighter levels (`medium`, `low`, `tiny`, `speck`) in one pass."""
    return _lighten_upto(data, "speck")
