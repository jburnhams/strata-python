"""What `model3d.waste` finds, on shapes where the right answer is known."""

import numpy as np
from numpy.typing import NDArray

from strata_python.model3d import detail, gltf, waste
from strata_python.model3d.builder import MaterialSpec, MeshBuilder, SceneBuilder


def _glb(*meshes: MeshBuilder) -> bytes:
    scene = SceneBuilder()
    scene.define_material(MaterialSpec("paint", "#808080"))
    for i, mesh in enumerate(meshes):
        scene.add_node(f"part{i}")
        scene.mesh(f"part{i}", "paint").merge(mesh)
    return scene.to_glb()


def _box(size: float) -> MeshBuilder:
    mesh = MeshBuilder()
    mesh.add_box((0, 0, 0), (size, size, size))
    return mesh


def _ball(segments: int, rings: int, radius: float = 0.5) -> MeshBuilder:
    mesh = MeshBuilder()
    mesh.add_sphere((0, 0, 0), radius, segments=segments, rings=rings)
    return mesh


def _painted(data: bytes) -> bytes:
    """`data` (one shape) with its corners in stripes of black and white."""
    model = gltf.Glb(data)
    points = model.numbers(model.doc["meshes"][0]["primitives"][0]["attributes"]["POSITION"])
    return _coloured(data, np.repeat(np.floor(points[:, :1] * 12) % 2, 3, axis=1).astype(np.float32))


def _coloured(data: bytes, colours: NDArray[np.float32]) -> bytes:
    """`data` (one shape) with a colour for each corner."""
    model = gltf.Glb(data)
    doc = model.doc
    binary = model.binary + b"\0" * (-len(model.binary) % 4)
    doc["bufferViews"].append({"buffer": 0, "byteOffset": len(binary), "byteLength": colours.nbytes})
    doc["accessors"].append(
        {"bufferView": len(doc["bufferViews"]) - 1, "componentType": 5126, "count": len(colours), "type": "VEC3"}
    )
    doc["meshes"][0]["primitives"][0]["attributes"]["COLOR_0"] = len(doc["accessors"]) - 1
    doc["meshes"][0]["primitives"][0]["attributes"].pop("TEXCOORD_0", None)  # or the model has no lighter levels
    binary += colours.tobytes()
    doc["buffers"] = [{"byteLength": len(binary)}]
    return gltf.join_glb(doc, binary)


def test_a_plain_box_wastes_nothing() -> None:
    found = waste.total(waste.audit(_glb(_box(1))))
    assert (found.triangles, found.share, found.unjudged, found.coarse) == (12, 0.0, 0, 0)


def test_a_shape_buried_in_another_is_hidden() -> None:
    found = waste.audit(_glb(_box(1), _box(0.4)))
    assert sorted(shape.hidden for shape in found) == [0, 12]


def test_a_face_said_twice_and_a_face_with_no_area() -> None:
    mesh = _box(1)
    mesh.add_triangle((0, 2, 0), (1, 2, 0), (0, 3, 0))
    mesh.add_triangle((0, 2, 0), (1, 2, 0), (0, 3, 0))
    mesh.add_triangle((0, 2, 0), (0, 2, 0), (0, 3, 0))
    found = waste.total(waste.audit(_glb(mesh)))
    assert (found.doubled, found.empty) == (1, 1)
    assert found.unjudged == found.triangles  # the loose faces leave the shape open


def test_a_curve_cut_too_finely_is_spare_and_too_roughly_is_coarse() -> None:
    fine = waste.total(waste.audit(_glb(_ball(96, 64))))
    rough = waste.total(waste.audit(_glb(_ball(10, 6))))
    assert fine.spare > fine.triangles / 2
    assert fine.coarse == 0
    assert rough.coarse > rough.triangles / 2
    assert str(rough).startswith("total: ")


def test_a_chamfer_and_a_long_thin_side_are_not_coarse() -> None:
    mesh = MeshBuilder()
    mesh.add_beveled_box((0, 0, 0), (1, 1, 1), 0.1)
    assert waste.total(waste.audit(_glb(mesh))).coarse == 0


def test_triangles_that_carry_a_change_of_colour_are_not_spare() -> None:
    plain = _glb(_ball(48, 32))
    striped = SceneBuilder()
    striped.define_material(MaterialSpec("paint", "#808080"))
    striped.add_node("ball")
    striped.mesh("ball", "paint").merge(_ball(48, 32))
    painted = waste.total(waste.audit(_painted(striped.to_glb())))
    assert painted.spare < waste.total(waste.audit(plain)).spare / 2


def test_a_lighter_copy_keeps_two_colours_that_meet_at_an_edge_apart() -> None:
    cube = SceneBuilder()
    cube.define_material(MaterialSpec("paint", "#808080"))
    cube.add_node("box")
    side = MeshBuilder()
    for i in range(8):
        for j in range(8):
            x, y = -0.5 + i / 8, -0.5 + j / 8
            side.add_quad((x, y, 0.5), (x + 0.125, y, 0.5), (x + 0.125, y + 0.125, 0.5), (x, y + 0.125, 0.5))
    mesh = cube.mesh("box", "paint")
    for turn in range(4):
        mesh.merge(side, rotate_y=turn * np.pi / 2)
    for turn in (1, -1):
        mesh.merge(side, rotate_x=turn * np.pi / 2)
    data = cube.to_glb()
    normals = gltf.Glb(data).surfaces[0].normals
    assert normals is not None
    low = detail.lighten(_coloured(data, (np.abs(normals) > 0.5).astype(np.float32)), "low")
    drawn = gltf.Glb(low).surfaces[0]
    assert drawn.colours is not None
    assert len(drawn.faces) < 100
    assert set(np.unique(np.round(drawn.colours[:, :3], 3))) == {0.0, 1.0}
