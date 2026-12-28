import json

import manifold3d
import numpy as np
import pytest
from shapes3d import box

from strata_python.model3d import detail, gltf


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

    for solid, at in (
        (manifold3d.Manifold.sphere(0.2, 64), 0.2),
        (manifold3d.Manifold.cylinder(0.3, 0.002, 0.002, 64), 0.35),
    ):
        mesh = solid.to_mesh()
        points = np.asarray(mesh.vert_properties, np.float32)[:, :3] + np.array([0, at, 0], np.float32)
        faces = np.asarray(mesh.tri_verts, np.uint32).reshape(-1)
        normals = points - points.mean(axis=0)
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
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
        assert read.posed(0, 1.0)[1].points.mean(axis=0) == pytest.approx(
            full.posed(0, 1.0)[1].points.mean(axis=0), abs=0.02 * max(full.size)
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


def test_a_shape_that_is_not_a_solid_is_kept():
    doc, binary = gltf.split_glb(a_toy())
    for mesh in doc["meshes"]:
        accessor = doc["accessors"][mesh["primitives"][0]["indices"]]
        accessor["count"] -= 3  # a triangle missing: the surface has a hole
    data = gltf.join_glb(doc, binary)
    assert triangles(detail.lighten(data, "low")) == triangles(data)


def test_a_model_with_a_texture_has_no_levels():
    files = box()
    data = gltf.pack(files["box.gltf"], files.__getitem__)
    assert not detail.plain(json.loads(json.dumps(gltf.split_glb(data)[0])))
    with pytest.raises(ValueError, match="only its full detail"):
        detail.lighten(data, "low")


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
    assert triangles(speck) < triangles(tiny) < triangles(low)
    assert triangles(speck) < triangles(low) / 2
    full = gltf.Glb(data)
    for copy in (tiny, speck):
        read = gltf.Glb(copy)
        assert read.size[:2] == pytest.approx(full.size[:2], rel=0.15)  # the rod, thinner than a cell, may go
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
