"""Lighter copies of a model: the same parts, joints, materials and movements with fewer triangles.

Made from the stored GLB when first asked for and kept beside the stills: the master never changes, so neither does a
copy. Each shape is simplified on its own with `manifold3d`, which promises how far a surface may move, so a level means
the same on a spoon and a sofa. Only plain models have levels (no textures, skins, vertex colours or morphs): a
simplifier that knows nothing about those would spoil them. A shape that is not a closed solid is kept as it is."""

# numpy and manifold3d type several functions as partly unknown; every array here is annotated instead.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

import math
from typing import Any, Literal

import manifold3d
import numpy as np
from numpy.typing import NDArray

from strata_python.model3d import gltf

Level = Literal["full", "medium", "low"]
Lighter = Literal["medium", "low"]
VERSION = 3  # in the cached file's name: raise it when the simplifying changes

# For each level: how far a surface may move, as a share of the model's longest side, and as a multiple of the shape's
# own thickness (twice volume over area), so that thin things (a bicycle's spokes) are not simplified out of sight.
LEVELS: dict[Lighter, tuple[float, float]] = {"medium": (0.003, 0.5), "low": (0.008, 1.0)}
CREASE = math.cos(math.radians(35))  # faces closer than this are one surface, sharper is an edge (the kit's own)

Points = NDArray[np.float32]
Faces = NDArray[np.uint32]


def plain(doc: dict[str, Any]) -> bool:
    """Whether a model has nothing the simplifier would spoil."""
    if doc.get("images") or doc.get("skins"):
        return False
    return all(
        p.get("mode", 4) == 4
        and "indices" in p
        and "targets" not in p
        and set(p["attributes"]) <= {"POSITION", "NORMAL"}
        for mesh in doc.get("meshes", [])
        for p in mesh["primitives"]
    )


def _read(doc: dict[str, Any], binary: bytes, index: int) -> NDArray[Any]:
    a = doc["accessors"][index]
    view = doc["bufferViews"][a["bufferView"]]
    width = gltf.WIDTHS[a["type"]]
    kind = np.dtype(gltf.COMPONENTS[a["componentType"]])
    start = view.get("byteOffset", 0) + a.get("byteOffset", 0)
    stride = view.get("byteStride", width * kind.itemsize)
    raw = np.frombuffer(binary, np.uint8, count=stride * (a["count"] - 1) + width * kind.itemsize, offset=start)
    rows = np.lib.stride_tricks.sliding_window_view(raw, width * kind.itemsize)[::stride]
    return np.frombuffer(rows.tobytes(), kind).reshape(a["count"], width)


def _simplify(points: Points, faces: Faces, steps: list[tuple[float, float]]) -> list[tuple[Points, Faces]]:
    """The lighter shapes `steps` (share, thin) give; `share` is already in the shape's own units. A level is given
    every step up to its own: a coarser simplify can collapse a shape to nothing or leave more than a finer one."""
    # The file splits corners along sharp edges so they can be lit; welded, the shape is a solid again.
    unique, where = np.unique(np.round(points, 5), axis=0, return_inverse=True)
    welded = where.reshape(-1)[faces].astype(np.uint32)
    corners = unique[welded]
    cross = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    area = float(np.linalg.norm(cross, axis=1).sum()) / 2
    volume = abs(float(np.einsum("ij,ij->i", corners[:, 0], np.cross(corners[:, 1], corners[:, 2])).sum())) / 6
    if not area or not volume:
        return []
    try:
        solid = manifold3d.Manifold(manifold3d.Mesh(unique.astype(np.float32), welded))
    except manifold3d.ManifoldError:
        return []
    if solid.status() != manifold3d.Error.NoError:
        return []
    found: list[tuple[Points, Faces]] = []
    for share, thin in steps:
        out = solid.simplify(min(share, thin * 2 * volume / area)).to_mesh()
        light = np.asarray(out.tri_verts, np.uint32)
        if len(light) and len(light) < len(faces):
            found.append((np.asarray(out.vert_properties, np.float32)[:, :3], light))
    return found


def _indices(faces: Faces, corners: int) -> tuple[NDArray[Any], int]:
    """Two bytes each where they reach, which halves the largest part of a small shape."""
    short = corners < 65535  # 65535 itself is glTF's restart value
    return faces.reshape(-1).astype(np.uint16 if short else np.uint32), 5123 if short else 5125


def _bytes(points: Points, normals: Points | None, faces: Faces) -> int:
    """What a shape takes in the file."""
    return points.nbytes + (0 if normals is None else normals.nbytes) + _indices(faces, len(points))[0].nbytes


def _creased(points: Points, faces: Faces) -> tuple[Points, Points, Faces]:
    """Corners with normals: smoothed over the faces that meet gently, split where they meet at an edge."""
    corners = points[faces]
    weighted = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])  # area-weighted
    unit = weighted / np.maximum(np.linalg.norm(weighted, axis=1, keepdims=True), 1e-20)
    around: list[list[int]] = [[] for _ in points]
    for f, face in enumerate(faces.tolist()):
        for v in face:
            around[v].append(f)
    made: dict[tuple[int, tuple[int, ...]], int] = {}
    out_faces = np.empty_like(faces)
    where: list[int] = []
    normals: list[NDArray[Any]] = []
    for f, face in enumerate(faces.tolist()):
        for k, v in enumerate(face):
            near = np.array(around[v])
            group = near[unit[near] @ unit[f] >= CREASE]
            key = (v, tuple(group.tolist()))
            if key not in made:
                made[key] = len(where)
                n = weighted[group].sum(axis=0) if len(group) else unit[f]
                normals.append(n / max(float(np.linalg.norm(n)), 1e-20))
                where.append(v)
            out_faces[f, k] = made[key]
    return points[where], np.array(normals, np.float32), out_faces


def _scales(doc: dict[str, Any]) -> dict[int, float]:
    """How much each mesh is enlarged where it is drawn: an imported model is sized by a node's scale."""
    nodes: list[dict[str, Any]] = doc.get("nodes", [])
    children = {c for n in nodes for c in n.get("children", [])}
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
            out[node["mesh"]] = max(here, out.get(node["mesh"], 0.0))
        walk += [(c, here) for c in node.get("children", [])]
    return out


def lighten(data: bytes, level: Lighter) -> bytes:
    """`data`, a plain self-contained GLB, at a level of detail. ValueError for a model that has no levels."""
    model = gltf.Glb(data)
    doc, binary = model.doc, model.binary
    if not plain(doc):
        raise ValueError("This model has textures or a skeleton, so it has only its full detail.")
    upto = list(LEVELS)[: list(LEVELS).index(level) + 1]
    longest = max(model.size)
    scales = _scales(doc)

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

    for m, mesh in enumerate(doc.get("meshes", [])):
        scale = scales.get(m) or 1.0
        for p in mesh["primitives"]:
            points = _read(doc, binary, p["attributes"]["POSITION"]).astype(np.float32)
            faces = _read(doc, binary, p["indices"]).reshape(-1, 3).astype(np.uint32)
            steps = [(share * longest / scale, thin) for share, thin in (LEVELS[name] for name in upto)]
            normals: Points | None = None
            if "NORMAL" in p["attributes"]:
                normals = _read(doc, binary, p["attributes"]["NORMAL"]).astype(np.float32)
            # Judged by bytes, not triangles: splitting corners along creases can make fewer triangles a larger file.
            count, size = len(faces), _bytes(points, normals, faces)
            for candidate in _simplify(points, faces, steps):
                made = _creased(*candidate)
                if len(made[2]) <= count and _bytes(*made) < size:
                    points, normals, faces = made
                    size = _bytes(*made)
            bounds = {"min": points.min(axis=0).tolist(), "max": points.max(axis=0).tolist()}
            p["attributes"] = {"POSITION": add(points, "VEC3", 5126, bounds)}
            if normals is not None:
                p["attributes"]["NORMAL"] = add(normals, "VEC3", 5126)
            indices, component = _indices(faces, len(points))
            p["indices"] = add(indices, "SCALAR", component)

    kept: dict[int, int] = {}
    for clip in doc.get("animations", []):  # the only other thing that points at the buffer in a plain model
        for sampler in clip["samplers"]:
            for end in ("input", "output"):
                old = sampler[end]
                if old not in kept:
                    a = doc["accessors"][old]
                    extra = {k: a[k] for k in ("min", "max", "normalized") if k in a}
                    kept[old] = add(_read(doc, binary, old), a["type"], a["componentType"], extra)
                sampler[end] = kept[old]

    out.extend(b"\0" * (-len(out) % 4))
    doc["buffers"], doc["bufferViews"], doc["accessors"] = [{"byteLength": len(out)}], views, accessors
    made_file = gltf.join_glb(doc, bytes(out))
    above = data if level == "medium" else lighten(data, "medium")
    return made_file if len(made_file) < len(above) else above  # a level is never a larger file than the one above
