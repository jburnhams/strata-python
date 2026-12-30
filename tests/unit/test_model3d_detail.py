import itertools
import json
import math

import numpy as np
import pytest
from shapes3d import box

from strata_python.model3d import detail, gltf, still


def _sphere(radius: float, segments: int = 48, rings: int = 32) -> tuple[np.ndarray, np.ndarray]:
    pts: list[list[float]] = []
    faces: list[list[int]] = []
    for j in range(rings + 1):
        phi = math.pi * j / rings
        for i in range(segments):
            th = 2.0 * math.pi * i / segments
            pts.append(
                [
                    radius * math.sin(phi) * math.cos(th),
                    radius * math.cos(phi),
                    radius * math.sin(phi) * math.sin(th),
                ]
            )
    for j in range(rings):
        for i in range(segments):
            a = j * segments + i
            b = j * segments + (i + 1) % segments
            c = (j + 1) * segments + i
            d = (j + 1) * segments + (i + 1) % segments
            if j > 0:
                faces.append([a, b, c])
            if j < rings - 1:
                faces.append([b, d, c])
    return np.asarray(pts, np.float32), np.asarray(faces, np.uint32)


def _cylinder(height: float, radius: float, segments: int = 48) -> tuple[np.ndarray, np.ndarray]:
    pts: list[list[float]] = []
    faces: list[list[int]] = []
    half = height * 0.5
    for y in (-half, half):
        for i in range(segments):
            th = 2.0 * math.pi * i / segments
            pts.append([radius * math.cos(th), y, radius * math.sin(th)])
    pts.append([0.0, -half, 0.0])
    pts.append([0.0, half, 0.0])
    for i in range(segments):
        j = (i + 1) % segments
        faces.append([i, j, segments + i])
        faces.append([j, segments + j, segments + i])
        faces.append([2 * segments, j, i])
        faces.append([2 * segments + 1, segments + i, segments + j])
    return np.asarray(pts, np.float32), np.asarray(faces, np.uint32)


def a_toy() -> bytes:
    """Two solids under named nodes, a ball and a thin rod that turns, far more triangles than they need."""
    out, views, accessors, meshes = bytearray(), [], [], []

    def add(array: np.ndarray, kind: str, component: int, **more: object) -> int:
        out.extend(b"\0" * (-len(out) % 4))
        views.append({"buffer": 0, "byteOffset": len(out), "byteLength": array.nbytes})
        out.extend(array.tobytes())
        accessors.append(
            {"bufferView": len(views) - 1, "componentType": component, "count": len(array), "type": kind, **more}
        )
        return len(accessors) - 1

    for (raw_pts, raw_faces), at in (
        (_sphere(0.2, 48, 32), 0.2),
        (_cylinder(0.3, 0.002, 48), 0.35),
    ):
        points = raw_pts + np.array([0, at, 0], np.float32)
        faces = raw_faces.reshape(-1)
        normals = points - points.mean(axis=0)
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-6)
        position = add(points, "VEC3", 5126, min=points.min(axis=0).tolist(), max=points.max(axis=0).tolist())
        primitive = {"attributes": {"POSITION": position, "NORMAL": add(normals.astype(np.float32), "VEC3", 5126)}}
        meshes.append({"primitives": [primitive | {"indices": add(faces, "SCALAR", 5125)}]})
    times = add(np.array([0, 1], np.float32), "SCALAR", 5126, min=[0], max=[1])
    turns = add(np.array([[0, 0, 0, 1], [0, 1, 0, 0]], np.float32), "VEC4", 5126)
    doc = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0, 1]}],
        "nodes": [{"name": "ball", "mesh": 0}, {"name": "rod", "mesh": 1}],
        "meshes": meshes,
        "accessors": accessors,
        "bufferViews": views,
        "buffers": [{"byteLength": len(out)}],
        "animations": [
            {
                "name": "move",
                "samplers": [{"input": times, "output": turns}],
                "channels": [{"sampler": 0, "target": {"node": 1, "path": "rotation"}}],
            }
        ],
    }
    return gltf.join_glb(doc, bytes(out))


def triangles(data: bytes) -> int:
    return gltf.Glb(data).triangles


@pytest.mark.parametrize("scaled", [False, True])
def test_a_lighter_copy_keeps_the_shape_the_joints_and_the_movement(scaled: bool):
    data = a_toy()
    if scaled:  # as an imported model is sized: by a node above the meshes
        doc, binary = gltf.split_glb(data)
        roots = doc["scenes"][0]["nodes"]
        doc["nodes"].append({"name": "scaled", "scale": [10, 10, 10], "children": roots})
        doc["scenes"][0]["nodes"] = [len(doc["nodes"]) - 1]
        data = gltf.join_glb(doc, binary)
    medium, low = detail.lighten(data, "medium"), detail.lighten(data, "low")
    assert triangles(low) < triangles(medium) < triangles(data)
    assert len(low) < len(medium) < len(data)
    full = gltf.Glb(data)
    for copy in (medium, low):
        read = gltf.Glb(copy)
        assert read.size == pytest.approx(full.size, rel=0.03)  # the thin rod is still there
        assert [n.get("name") for n in read.doc["nodes"]] == [n.get("name") for n in full.doc["nodes"]]
        assert read.clips == full.clips
        # Compare geometric bbox centers (vertex count distribution can shift under QEM simplification).
        read_pts = read.posed(0, 1.0)[1].points
        full_pts = full.posed(0, 1.0)[1].points
        assert (read_pts.min(axis=0) + read_pts.max(axis=0)) * 0.5 == pytest.approx(
            (full_pts.min(axis=0) + full_pts.max(axis=0)) * 0.5, abs=0.02 * max(full.size)
        )
    assert detail.lighten(data, "low") == low  # the same model gives the same bytes


def test_a_level_that_collapses_a_shape_keeps_the_finer_levels_copy(monkeypatch: pytest.MonkeyPatch):
    data = a_toy()
    monkeypatch.setitem(detail.LEVELS, "low", (10.0, 100.0))  # so coarse that nothing is left of a shape
    assert triangles(detail.lighten(data, "low")) <= triangles(detail.lighten(data, "medium")) < triangles(data)


def test_a_level_is_never_a_larger_file_than_the_one_above():
    doc, binary = gltf.split_glb(a_toy())
    for mesh in doc["meshes"]:
        mesh["primitives"][0]["attributes"].pop("NORMAL")  # nothing to simplify is worth the normals it would add
        doc["accessors"][mesh["primitives"][0]["indices"]]["count"] -= 3
    data = gltf.join_glb(doc, binary)
    assert len(detail.lighten(data, "low")) <= len(detail.lighten(data, "medium")) <= len(data)


def test_a_shape_that_is_not_a_solid_is_simplified_cleanly():
    doc, binary = gltf.split_glb(a_toy())
    for mesh in doc["meshes"]:
        accessor = doc["accessors"][mesh["primitives"][0]["indices"]]
        accessor["count"] -= 3  # a triangle missing: the surface has a hole
    data = gltf.join_glb(doc, binary)
    medium = detail.lighten(data, "medium")
    low = detail.lighten(data, "low")
    assert triangles(low) < triangles(medium) < triangles(data)
    assert gltf.Glb(low).size == pytest.approx(gltf.Glb(data).size, rel=0.05)


def test_a_textured_model_has_levels_and_a_skinned_model_does_not():
    import io

    from PIL import Image

    pts, faces = _sphere(0.3, 32, 24)
    uv = np.column_stack([np.arctan2(pts[:, 2], pts[:, 0]) / (2 * math.pi) + 0.5, pts[:, 1] / 0.6 + 0.5]).astype(
        np.float32
    )
    buf = io.BytesIO()
    Image.new("RGB", (16, 16), (180, 90, 40)).save(buf, format="WEBP", quality=82)
    img_raw = buf.getvalue()
    raw = bytearray()
    views: list[dict[str, object]] = []
    accs: list[dict[str, object]] = []

    def add(arr: np.ndarray, kind: str, comp: int, **extra: object) -> int:
        raw.extend(b"\0" * (-len(raw) % 4))
        views.append({"buffer": 0, "byteOffset": len(raw), "byteLength": arr.nbytes})
        raw.extend(arr.tobytes())
        accs.append({"bufferView": len(views) - 1, "componentType": comp, "count": len(arr), "type": kind, **extra})
        return len(accs) - 1

    pos_a = add(pts, "VEC3", 5126, min=pts.min(axis=0).tolist(), max=pts.max(axis=0).tolist())
    uv_a = add(uv, "VEC2", 5126)
    idx_a = add(faces.reshape(-1), "SCALAR", 5125)
    raw.extend(b"\0" * (-len(raw) % 4))
    iv = len(views)
    views.append({"buffer": 0, "byteOffset": len(raw), "byteLength": len(img_raw)})
    raw.extend(img_raw)
    tex_doc = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"name": "ball", "mesh": 0}],
        "meshes": [
            {"primitives": [{"attributes": {"POSITION": pos_a, "TEXCOORD_0": uv_a}, "indices": idx_a, "material": 0}]}
        ],
        "materials": [{"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "metallicFactor": 0.0}}],
        "textures": [{"extensions": {"EXT_texture_webp": {"source": 0}}}],
        "images": [{"bufferView": iv, "mimeType": "image/webp"}],
        "extensionsUsed": ["EXT_texture_webp"],
        "extensionsRequired": ["EXT_texture_webp"],
        "accessors": accs,
        "bufferViews": views,
        "buffers": [{"byteLength": len(raw)}],
    }
    data = gltf.join_glb(tex_doc, bytes(raw))
    assert not detail.plain(json.loads(json.dumps(tex_doc)))
    assert detail.supported(tex_doc) is True
    sizes = [len(data)]
    for level in detail.LEVELS:
        copy = detail.lighten(data, level)
        sizes.append(len(copy))
        parsed = gltf.Glb(copy)
        assert parsed.doc.get("images")
        assert parsed.doc.get("textures")
        assert "EXT_texture_webp" in parsed.doc.get("extensionsRequired", [])
        assert "TEXCOORD_0" in parsed.doc["meshes"][0]["primitives"][0]["attributes"]
        assert still.draw(parsed, 64)[:4] == b"\x89PNG"
    assert all(b <= a for a, b in itertools.pairwise(sizes))
    assert triangles(detail.lighten(data, "low")) < triangles(data)

    # Skinned models still have only their full detail.
    files = box()
    skin_doc, skin_bin = gltf.split_glb(gltf.pack(files["box.gltf"], files.__getitem__))
    skin_doc["skins"] = [{"joints": [0]}]
    assert detail.supported(skin_doc) is False
    with pytest.raises(ValueError, match="only its full detail"):
        detail.lighten(gltf.join_glb(skin_doc, skin_bin), "low")


def test_a_model_placed_by_a_matrix_is_simplified_and_one_with_nothing_to_give_is_not():
    doc, binary = gltf.split_glb(a_toy())
    # A node placed by a matrix, as some exporters write them; then shapes of one triangle each.
    doc["nodes"][0]["matrix"] = [2, 0, 0, 0, 0, 2, 0, 0, 0, 0, 2, 0, 0, 0, 0, 1]
    assert triangles(detail.lighten(gltf.join_glb(doc, binary), "low")) < triangles(a_toy())
    flat = gltf.split_glb(a_toy())
    for mesh in flat[0]["meshes"]:
        del mesh["primitives"][0]["attributes"]["NORMAL"]
        accessor = flat[0]["accessors"][mesh["primitives"][0]["indices"]]
        accessor["count"] = 3  # one triangle
    data = gltf.join_glb(*flat)
    assert triangles(detail.lighten(data, "low")) == triangles(data)


def test_the_coarse_levels_thin_any_shape_and_keep_its_size_clips_and_nodes():
    doc, binary = gltf.split_glb(a_toy())
    for mesh in doc["meshes"]:  # open: `low` could do nothing with this
        doc["accessors"][mesh["primitives"][0]["indices"]]["count"] -= 3
    data = gltf.join_glb(doc, binary)
    low, tiny, speck = (detail.lighten(data, level) for level in ("low", "tiny", "speck"))
    assert triangles(speck) < triangles(tiny) < triangles(low) < triangles(data)
    assert triangles(speck) < triangles(data) / 2
    full = gltf.Glb(data)
    for copy in (tiny, speck):
        read = gltf.Glb(copy)
        # The rod (0.002m radius, <1% of surface area) may be dropped at coarse levels, leaving the 0.4m ball.
        assert read.size[0] == pytest.approx(full.size[0], rel=0.15)
        assert read.size[2] == pytest.approx(full.size[2], rel=0.15)
        assert 0.35 <= read.size[1] <= full.size[1] * 1.05
        assert [n.get("name") for n in read.doc["nodes"]] == [n.get("name") for n in full.doc["nodes"]]
        assert read.clips == full.clips
    assert detail.lighten(data, "speck") == speck


def test_a_piece_too_small_to_see_goes_and_a_model_of_nothing_else_keeps_the_finer_level(
    monkeypatch: pytest.MonkeyPatch,
):
    doc, binary = gltf.split_glb(a_toy())
    doc["nodes"][1]["scale"] = [0.01, 0.01, 0.01]  # the rod: a speck beside the ball
    data = gltf.join_glb(doc, binary)
    speck = gltf.Glb(detail.lighten(data, "speck"))
    assert len(speck.doc["meshes"]) == 1
    assert [("mesh" in n) for n in speck.doc["nodes"]] == [True, False]
    monkeypatch.setitem(detail.LEVELS, "speck", (10.0, None))  # one cell holds everything
    monkeypatch.setattr(detail, "TRIES", 1)
    monkeypatch.setattr(detail, "MAIN", 2.0)  # and nothing is worth keeping for itself
    assert detail.lighten(data, "speck") == detail.lighten(data, "tiny")


def test_vertex_colours_are_carried_into_every_level():
    doc, binary = gltf.split_glb(a_toy())
    out = bytearray(binary)
    for mesh in doc["meshes"]:  # red at the bottom to green at the top, as bytes, the way many exporters write it
        attributes = mesh["primitives"][0]["attributes"]
        count = doc["accessors"][attributes["POSITION"]]["count"]
        up = np.linspace(0, 255, count).astype(np.uint8)
        colours = np.stack([255 - up, up, np.zeros_like(up), np.full_like(up, 255)], axis=1)
        out.extend(b"\0" * (-len(out) % 4))
        doc["bufferViews"].append({"buffer": 0, "byteOffset": len(out), "byteLength": colours.nbytes})
        out.extend(colours.tobytes())
        accessor = {"bufferView": len(doc["bufferViews"]) - 1, "componentType": 5121, "count": count, "type": "VEC4"}
        doc["accessors"].append(accessor | {"normalized": True})
        attributes["COLOR_0"] = len(doc["accessors"]) - 1
    doc["buffers"][0]["byteLength"] = len(out)
    data = gltf.join_glb(doc, bytes(out))
    for level in detail.LEVELS:
        read = gltf.Glb(detail.lighten(data, level))
        assert read.triangles < triangles(data)
        for surface in read.surfaces:
            assert surface.colours is not None
            assert len(surface.colours) == len(surface.points)
            assert surface.colours[:, :2].max() > 0.5


def _thin_slats_open_glb() -> bytes:
    """Twenty 0.5 mm thick slats plus one open frame strip so `_is_closed_welded` is False."""
    pts: list[list[float]] = []
    faces: list[list[int]] = []
    for k in range(20):
        y0, y1 = k * 0.1, k * 0.1 + 0.0005
        b = len(pts)
        pts.extend(
            [
                [-0.9, y0, -0.025],
                [0.9, y0, -0.025],
                [0.9, y1, -0.025],
                [-0.9, y1, -0.025],
                [-0.9, y0, 0.025],
                [0.9, y0, 0.025],
                [0.9, y1, 0.025],
                [-0.9, y1, 0.025],
            ]
        )
        faces.extend(
            [
                [b + 0, b + 2, b + 1],
                [b + 0, b + 3, b + 2],
                [b + 4, b + 5, b + 6],
                [b + 4, b + 6, b + 7],
                [b + 0, b + 1, b + 5],
                [b + 0, b + 5, b + 4],
                [b + 2, b + 3, b + 7],
                [b + 2, b + 7, b + 6],
                [b + 1, b + 2, b + 6],
                [b + 1, b + 6, b + 5],
                [b + 0, b + 4, b + 7],
                [b + 0, b + 7, b + 3],
            ]
        )
    b = len(pts)
    pts.extend([[-0.9, 0.0, -0.025], [-0.9, 2.0, -0.025], [-0.9, 2.0, 0.025], [-0.9, 0.0, 0.025]])
    faces.extend([[b, b + 1, b + 2], [b, b + 2, b + 3]])

    pos = np.asarray(pts, np.float32)
    idx = np.asarray(faces, np.uint32).reshape(-1)
    raw = bytearray(pos.tobytes())
    raw.extend(b"\0" * (-len(raw) % 4))
    idx_off = len(raw)
    raw.extend(idx.tobytes())
    doc = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"name": "slats", "mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": len(pos),
                "type": "VEC3",
                "min": pos.min(axis=0).tolist(),
                "max": pos.max(axis=0).tolist(),
            },
            {"bufferView": 1, "componentType": 5125, "count": len(idx), "type": "SCALAR"},
        ],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": pos.nbytes},
            {"buffer": 0, "byteOffset": idx_off, "byteLength": idx.nbytes},
        ],
        "buffers": [{"byteLength": len(raw)}],
    }
    return gltf.join_glb(doc, bytes(raw))


def _total_area(glb_bytes: bytes) -> float:
    total = 0.0
    for s in gltf.Glb(glb_bytes).surfaces:
        if len(s.faces):
            c = s.points[s.faces].astype(np.float64)
            total += float(np.linalg.norm(np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0]), axis=1).sum()) * 0.5
    return total


def test_thin_walled_open_box_preserves_area_at_medium_and_low(monkeypatch: pytest.MonkeyPatch) -> None:
    from strata_python.model3d import simplify

    data = _thin_slats_open_glb()
    before = _total_area(data)
    med = detail.lighten(data, "medium")
    low = detail.lighten(data, "low")
    assert _total_area(med) >= before * 0.95
    assert _total_area(low) >= before * 0.90

    # Confirm the unguarded simplifier collapses the thin slats well below 50% area at low.
    real_sp = simplify.simplify_primitive

    def unguarded(*args: object, **kwargs: object) -> object:
        kwargs["min_area_ratio"] = None
        return real_sp(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(simplify, "simplify_primitive", unguarded)
    assert _total_area(detail.lighten(data, "low")) < before * 0.50


def test_lighten_all_matches_individual_levels() -> None:
    data = a_toy()
    all_levels = detail.lighten_all(data)
    assert list(all_levels) == list(detail.LEVELS)
    for lvl in detail.LEVELS:
        assert all_levels[lvl] == detail.lighten(data, lvl)
