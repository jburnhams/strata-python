"""Lighter copies of a model: the same parts, joints, materials and movements with fewer triangles.

Made from the stored GLB when first asked for and kept beside the stills: the master never changes, so neither does a
copy. Each shape is simplified on its own with `manifold3d`, which promises how far a surface may move, so a level means
the same on a spoon and a sofa. Only plain models have levels (no textures, skins or morphs): a
simplifier that knows nothing about those would spoil them. For `medium` and `low` a shape that is not a closed solid is
kept as it is.

`tiny` and `speck` are for something a few points across, or one of thousands (a leaf on a hedge). There the outline
is all that shows, so corners in one cell of a grid become one, whatever the shape: open sheets too, and pieces
smaller than a cell go."""

# numpy and manifold3d type several functions as partly unknown; every array here is annotated instead.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportPrivateUsage=false

import math
from typing import Any, Literal

import manifold3d
import numpy as np
from numpy.typing import NDArray

from strata_python.model3d import gltf

Level = Literal["full", "medium", "low", "tiny", "speck"]
Lighter = Literal["medium", "low", "tiny", "speck"]
VERSION = 3  # in the cached file's name: raise it when the simplifying changes

# For each level: how far a surface may move, as a share of the model's longest side, and as a multiple of the shape's
# own thickness (twice volume over area), so that thin things (a bicycle's spokes) are not simplified out of sight.
# None for the second: the level is clustered instead, and the first number is the grid's cell, the same share.
LEVELS: dict[Lighter, tuple[float, float | None]] = {
    "medium": (0.003, 0.5),
    "low": (0.008, 1.0),
    "tiny": (0.03, None),
    "speck": (0.08, None),
}
MAIN = 0.25  # a shape with this share of the model's surface or more is what the model looks like
KEPT = 0.5  # and at least this much of its surface is kept, by a finer grid if need be
TRIES = 3
SHADES = 16  # steps of each colour channel a simplified surface keeps apart
CREASE = math.cos(math.radians(35))  # faces closer than this are one surface, sharper is an edge (the kit's own)

Points = NDArray[np.float32]
Floats = NDArray[np.float64]
Faces = NDArray[np.uint32]


def plain(doc: dict[str, Any]) -> bool:
    """Whether a model has nothing the simplifier would spoil."""
    if doc.get("images") or doc.get("skins"):
        return False
    return all(
        p.get("mode", 4) == 4
        and "indices" in p
        and "targets" not in p
        and set(p["attributes"]) <= {"POSITION", "NORMAL", "COLOR_0"}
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


def _painted(doc: dict[str, Any], binary: bytes, p: dict[str, Any]) -> Points:
    """A shape's corners, each its place and then its vertex colour if it has one (0 to 1), so that whatever moves or
    merges a corner carries the colour with it."""
    points = _read(doc, binary, p["attributes"]["POSITION"]).astype(np.float32)
    if "COLOR_0" not in p["attributes"]:
        return points
    colours = _read(doc, binary, p["attributes"]["COLOR_0"])
    most = float(np.iinfo(colours.dtype).max) if colours.dtype.kind == "u" else 1.0
    return np.concatenate([points, colours.astype(np.float32) / most], axis=1)


def _rounded(points: Points) -> Points:
    """Places to a hundredth of a millimetre and colours to a thousandth, so that equal corners are found."""
    out = points.copy()
    out[:, :3] = np.round(out[:, :3], 5)
    out[:, 3:] = np.round(out[:, 3:], 3)
    return out


def _simplify(points: Points, faces: Faces, steps: list[tuple[float, float]]) -> list[tuple[Points, Faces]]:
    """The lighter shapes `steps` (share, thin) give; `share` is already in the shape's own units. A level is given
    every step up to its own: a coarser simplify can collapse a shape to nothing or leave more than a finer one."""
    # The file splits corners along sharp edges so they can be lit; welded, the shape is a solid again. Corners in
    # one place but of two colours stay two, joined for the simplifier by its merge lists, or the colours would mix.
    keys = _rounded(points)
    both, where = np.unique(keys, axis=0, return_inverse=True)
    where = where.reshape(-1)
    welded = where[faces].astype(np.uint32)
    unique = both[:, :3]
    _, first, place = np.unique(unique, axis=0, return_index=True, return_inverse=True)
    same = first[place.reshape(-1)]
    seams = np.flatnonzero(same != np.arange(len(both)))
    corners = unique[welded]
    cross = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    area = float(np.linalg.norm(cross, axis=1).sum()) / 2
    volume = abs(float(np.einsum("ij,ij->i", corners[:, 0], np.cross(corners[:, 1], corners[:, 2])).sum())) / 6
    if not area or not volume:
        return []
    try:
        mesh = manifold3d.Mesh(
            both.astype(np.float32),
            welded,
            merge_from_vert=seams.astype(np.uint32),
            merge_to_vert=same[seams].astype(np.uint32),
            **_shades(both[welded, 3:]),
        )
        solid = manifold3d.Manifold(mesh)
    except manifold3d.ManifoldError:
        return []
    if solid.status() != manifold3d.Error.NoError:
        return []
    found: list[tuple[Points, Faces]] = []
    for share, thin in steps:
        out = solid.simplify(min(share, thin * 2 * volume / area)).to_mesh()
        light = np.asarray(out.tri_verts, np.uint32)
        if len(light) and len(light) < len(faces):
            found.append((np.asarray(out.vert_properties, np.float32), light))
    return found


def _shades(corners: NDArray[Any]) -> dict[str, Any]:
    """Faces of one shade, told apart for the simplifier: it looks at the surface only, and would collapse a stripe or a
    gradient on a flat side to two triangles. It keeps the line between faces with different ids."""
    if not corners.size:
        return {}
    keys = np.round(corners.reshape(len(corners), -1) * SHADES).astype(np.int64)
    return {"face_id": np.unique(keys, axis=0, return_inverse=True)[1].reshape(-1).astype(np.uint32)}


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
    if len(made):  # turned to start at its least corner, so one face said twice is one; its winding is kept
        turn = (np.arange(3) + made.argmin(axis=1)[:, None]) % 3
        made = np.unique(np.take_along_axis(made, turn, axis=1), axis=0)
    used, renamed = np.unique(made, return_inverse=True)
    return means[used].astype(np.float32), renamed.reshape(-1, 3).astype(np.uint32)


def _coarse(points: Points, faces: Faces, cell: float, main: bool) -> tuple[Points, Faces] | None:
    """A shape on a grid of `cell`; None when nothing of it is left and it is too small to be missed."""
    before = _area(points, faces)
    for finer in range(TRIES if main else 1):
        made = _clustered(points, faces, cell / 2**finer)
        if not main or _area(*made) >= before * KEPT:
            break
    else:
        return points, faces
    return made if len(made[1]) else None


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


def _bytes(points: Points, normals: Points | None, faces: Faces) -> int:
    """What a shape takes in the file."""
    return points.nbytes + (0 if normals is None else normals.nbytes) + _indices(faces, len(points))[0].nbytes


def _creased(points: Points, faces: Faces) -> tuple[Points, Points, Faces]:
    """Corners with normals: smoothed over the faces that meet gently, split where they meet at an edge."""
    corners = points[faces][:, :, :3]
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


def _placed(model: gltf.Glb) -> dict[int, Floats]:
    """How each drawn mesh is turned and stretched where it stands (3, 3), for areas as they are seen."""
    world = model._world(model._nodes())
    nodes: list[dict[str, Any]] = model.doc.get("nodes", [])
    return {nodes[i]["mesh"]: at[:3, :3].T for i, at in world.items() if "mesh" in nodes[i]}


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


def lighten(data: bytes, level: Lighter) -> bytes:
    """`data`, a plain self-contained GLB, at a level of detail. ValueError for a model that has no levels."""
    model = gltf.Glb(data)
    doc, binary = model.doc, model.binary
    if not plain(doc):
        raise ValueError("This model has textures or a skeleton, so it has only its full detail.")
    names = list(LEVELS)
    cell_share = LEVELS[level][0] if LEVELS[level][1] is None else None
    upto = names[: names.index(level) + 1]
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

    placed = _placed(model)
    total = sum(
        _area(_painted(doc, binary, p)[:, :3] @ placed[m], _read(doc, binary, p["indices"]).reshape(-1, 3))
        for m, mesh in enumerate(doc.get("meshes", []))
        if m in placed
        for p in mesh["primitives"]
    )
    for m, mesh in enumerate(doc.get("meshes", [])):
        scale = scales.get(m) or 1.0
        left: list[dict[str, Any]] = []
        for p in mesh["primitives"]:
            points = _painted(doc, binary, p)
            faces = _read(doc, binary, p["indices"]).reshape(-1, 3).astype(np.uint32)
            normals: Points | None = None
            if "NORMAL" in p["attributes"]:
                normals = _read(doc, binary, p["attributes"]["NORMAL"]).astype(np.float32)
            # Arrays may be shared between shapes: the corners another one draws are not part of this one.
            used, renamed = np.unique(faces, return_inverse=True)
            points, faces = points[used], renamed.reshape(-1, 3).astype(np.uint32)
            normals = None if normals is None else normals[used]
            steps = [(share * longest / scale, thin) for share, thin in (LEVELS[n] for n in upto) if thin]
            # Judged by bytes, not triangles: splitting corners along creases can make fewer triangles a larger file.
            count, size = len(faces), _bytes(points, normals, faces)
            for candidate in _simplify(points, faces, steps):
                made = _creased(*candidate)
                if len(made[2]) <= count and _bytes(*made) < size:
                    points, normals, faces = made
                    size = _bytes(*made)
            if cell_share is not None:  # from the thinned shape: the grid can only take from what that left
                main = m in placed and _area(points[:, :3] @ placed[m], faces) >= total * MAIN
                found = _coarse(points, faces, cell_share * longest / scale, main)
                if found is None:
                    continue
                if len(found[1]) < len(faces):
                    points, normals, faces = _creased(*found)
            at, colours = points[:, :3], points[:, 3:]
            bounds = {"min": at.min(axis=0).tolist(), "max": at.max(axis=0).tolist()}
            p["attributes"] = {"POSITION": add(at, "VEC3", 5126, bounds)}
            if colours.shape[1]:
                p["attributes"]["COLOR_0"] = add(colours, f"VEC{colours.shape[1]}", 5126)
            if normals is not None:
                p["attributes"]["NORMAL"] = add(normals, "VEC3", 5126)
            indices, component = _indices(faces, len(points))
            p["indices"] = add(indices, "SCALAR", component)
            left.append(p)
        mesh["primitives"] = left

    if not _drawn(doc):
        return lighten(data, names[names.index(level) - 1])  # nothing would be left to see
    _drop_empty(doc)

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
    above = data if level == "medium" else lighten(data, names[names.index(level) - 1])
    return made_file if len(made_file) < len(above) else above  # a level is never a larger file than the one above
