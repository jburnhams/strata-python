import base64
import json
import struct

import numpy as np
import pytest
from shapes3d import bending, box, png

from strata_python.model3d import gltf


def packed(files: dict[str, bytes], name: str = "box") -> bytes:
    return gltf.pack(files[f"{name}.gltf"], files.__getitem__)


def edited(change) -> bytes:
    """The packed box with its JSON changed by `change`."""
    doc, binary = gltf.split_glb(packed(box()))
    change(doc)
    return gltf.join_glb(doc, binary)


def test_a_gltf_with_its_files_becomes_one_glb_with_nothing_outside_it():
    data = packed(box())
    doc, binary = gltf.split_glb(data)
    assert struct.unpack_from("<III", data) == (gltf.MAGIC, 2, len(data))
    assert doc["buffers"] == [{"byteLength": len(binary)}]
    assert doc["images"] == [{"mimeType": "image/png", "bufferView": 3}]
    model = gltf.Glb(data)
    assert model.image(0) == png()
    assert (model.triangles, model.size, model.animations) == (12, (1.0, 1.0, 1.0), 0)
    assert packed(box()) == data  # the same files give the same bytes, so the same hash


def test_a_glb_that_is_already_one_file_is_kept_byte_for_byte():
    data = packed(box())
    assert gltf.pack(data, {}.__getitem__) is data


def test_a_glb_that_names_a_file_beside_it_takes_it_in():
    doc, binary = gltf.split_glb(packed(box()))
    doc["images"] = [{"uri": "paint.png"}]
    out = gltf.pack(gltf.join_glb(doc, binary), {"paint.png": png((1, 2, 3))}.__getitem__)
    assert gltf.Glb(out).image(0) == png((1, 2, 3))


def test_data_uris_and_webp_are_read():
    files = box()
    doc = json.loads(files["box.gltf"])
    doc["images"][0]["uri"] = "data:image/png;base64," + base64.b64encode(png()).decode()
    files["box.gltf"] = json.dumps(doc).encode()
    assert gltf.Glb(packed(files)).image(0) == png()

    # EXT_texture_webp packed via RIFF....WEBP magic bytes is detected and preferred over core source.
    import io

    from PIL import Image

    webp_buf = io.BytesIO()
    Image.new("RGB", (4, 4), (10, 200, 30)).save(webp_buf, format="WEBP", quality=80)
    webp_bytes = webp_buf.getvalue()
    wfiles = box()
    wdoc = json.loads(wfiles["box.gltf"])
    wdoc["images"].append({"uri": "paint.webp"})
    wdoc["textures"][0]["extensions"] = {"EXT_texture_webp": {"source": 1}}
    wfiles["box.gltf"] = json.dumps(wdoc).encode()
    wfiles["paint.webp"] = webp_bytes
    wglb = packed(wfiles)
    wparsed = gltf.Glb(wglb)
    assert wparsed.doc["images"][1]["mimeType"] == "image/webp"
    assert wparsed.surfaces[0].texture == 1
    assert wparsed.image(1) == webp_bytes


@pytest.mark.parametrize(
    "uri", ["../secret.png", "/etc/passwd", "https://example.org/a.png", "a\\b.png", "a/%2e%2e/b.png"]
)
def test_a_reference_away_from_the_model_is_refused(uri: str):
    files = box()
    doc = json.loads(files["box.gltf"])
    doc["images"][0]["uri"] = uri
    files["box.gltf"] = json.dumps(doc).encode()
    with pytest.raises(gltf.ModelError, match="not a file beside it"):
        packed(files)


def test_parts_are_placed_turned_and_scaled_by_their_nodes():
    # A quarter turn about y swaps width and depth; the parent then doubles everything.
    half = 0.5**0.5
    data = edited(
        lambda d: d.update(
            nodes=[
                {"children": [1], "scale": [2, 2, 2], "translation": [5, 0, 0]},
                {"mesh": 0, "rotation": [0, half, 0, half], "scale": [3, 1, 1]},
            ]
        )
    )
    assert gltf.Glb(data).size == pytest.approx((2, 2, 6))
    # The same placing written as a matrix, columns first.
    data = edited(lambda d: d["nodes"][0].update(matrix=[4, 0, 0, 0, 0, 5, 0, 0, 0, 0, 6, 0, 9, 9, 9, 1]))
    assert gltf.Glb(data).size == pytest.approx((4, 5, 6))


def test_a_mirrored_part_keeps_its_outside_outside():
    straight = gltf.Glb(packed(box())).surfaces[0]
    mirrored = gltf.Glb(edited(lambda d: d["nodes"][0].update(scale=[-1, 1, 1]))).surfaces[0]
    assert (mirrored.faces == straight.faces[:, ::-1]).all()


def test_materials_colours_and_lines():
    def change(doc):
        doc["materials"] = [{"doubleSided": True, "pbrMetallicRoughness": {"baseColorFactor": [0.5, 0.25, 0, 1]}}]
        doc["meshes"][0]["primitives"][0]["attributes"]["COLOR_0"] = 0
        doc["meshes"][0]["primitives"].append({"attributes": {"POSITION": 0}, "mode": 1})  # lines: nothing to fill
        del doc["scenes"], doc["scene"]  # a file with no scene is its nodes

    (surface,) = gltf.Glb(edited(change)).surfaces
    assert (surface.base, surface.texture, surface.uv, surface.double_sided) == ((0.5, 0.25, 0, 1), None, None, True)
    assert surface.colours is not None
    assert surface.colours.shape == (24, 3)


def test_a_part_with_no_order_or_material_is_read_in_turn():
    (surface,) = gltf.Glb(
        edited(lambda d: d["meshes"].__setitem__(0, {"primitives": [{"attributes": {"POSITION": 0}}]}))
    ).surfaces
    assert (len(surface.faces), surface.base) == (8, (1, 1, 1, 1))


def test_whole_numbers_that_stand_for_shares_are_scaled():
    def change(doc):
        doc["accessors"][1].update(componentType=5121, normalized=True)

    surface = gltf.Glb(edited(change)).surfaces[0]
    assert surface.uv is not None
    assert surface.uv.max() <= 1


@pytest.mark.parametrize(
    ("change", "why"),
    [
        (lambda d: d.update(extensionsRequired=["KHR_draco_mesh_compression"]), "KHR_draco_mesh_compression"),
        (lambda d: d["images"][0].update(uri="x.png"), "pack it first"),
        (lambda d: d.update(nodes=[{}]), "no triangles"),
        (lambda d: d.update(nodes=[{"children": [1]}, {"children": [0]}]), "loop"),
        (lambda d: d["accessors"][0].pop("bufferView"), "sparse"),
        (lambda d: d["accessors"][0].update(count=9999), "geometry cannot be read"),
        (lambda d: d["accessors"][0].update(count=3), "geometry cannot be read"),
        (lambda d: d["meshes"][0]["primitives"][0].pop("attributes"), "geometry cannot be read"),
        (lambda d: d["nodes"][0].update(scale=[float("inf"), 1, 1]), "geometry cannot be read"),
    ],
)
def test_a_model_the_viewer_could_not_show_is_refused_with_the_reason(change, why: str):
    with pytest.raises(gltf.ModelError, match=why):
        gltf.Glb(edited(change))


@pytest.mark.parametrize(
    ("data", "why"),
    [
        (b"<html>not here</html>", "not a GLB"),
        (struct.pack("<IIIII", gltf.MAGIC, 1, 20, 0, gltf.JSON_CHUNK), "glTF 1"),
        (struct.pack("<IIIII", gltf.MAGIC, 2, 999, 0, gltf.JSON_CHUNK), "cut short"),
        (struct.pack("<IIIII", gltf.MAGIC, 2, 20, 50, gltf.JSON_CHUNK), "cut short"),
        (struct.pack("<IIIII", gltf.MAGIC, 2, 20, 0, 7), "no glTF inside"),
        (struct.pack("<IIIII", gltf.MAGIC, 2, 24, 4, gltf.JSON_CHUNK) + b"[1] ", "JSON cannot be read"),
        (struct.pack("<IIIII", gltf.MAGIC, 2, 24, 4, gltf.JSON_CHUNK) + b"{{{{", "JSON cannot be read"),
    ],
)
def test_a_broken_file_is_refused_with_the_reason(data: bytes, why: str):
    with pytest.raises(gltf.ModelError, match=why):
        gltf.split_glb(data)


def mixed(held: gltf.Held, bones: gltf.Floats) -> gltf.Floats:
    blend = np.einsum("nk,nkij->nij", held.weights, bones[held.bones])
    return np.einsum("nij,nj->ni", blend[:, :3, :3], held.points) + blend[:, :3, 3]


@pytest.mark.parametrize("clip", [None, 0, 1])
def test_points_mixed_through_their_bones_are_where_the_pose_has_them(clip):
    model = gltf.Glb(bending())
    posed = model.surfaces if clip is None else model.posed(clip, 0.3)
    bones = model.bones(clip, [0.0, 0.3])
    assert bones.shape == (2, 6, 4, 4)  # five in the skin, and the plain part's own node
    for held, surface in zip(model.held(), posed, strict=True):
        assert mixed(held, bones[1]) == pytest.approx(surface.points)


def test_a_point_keeps_the_four_bones_that_pull_hardest():
    held = gltf.Glb(bending(five=True)).held()[1]
    top = held.points[:, 1] == 1
    assert set(held.bones[top].ravel()) == {2, 3, 4, 5}  # the first is the plain part's, and the next pulls least
    assert held.weights.sum(axis=1) == pytest.approx(np.ones(24))
    assert held.weights[top].max(axis=1) == pytest.approx(np.full(top.sum(), 0.6))


def test_bones_that_are_not_there_are_the_models_fault():
    doc, binary = gltf.split_glb(bending())
    doc["skins"][0]["joints"] = [2, 3]
    with pytest.raises(gltf.ModelError):
        gltf.Glb(gltf.join_glb(doc, binary)).held()
    model = gltf.Glb(bending())
    model.doc["animations"][0]["channels"][0]["sampler"] = 9
    with pytest.raises(gltf.ModelError, match="animation cannot be read"):
        model.bones(0)
