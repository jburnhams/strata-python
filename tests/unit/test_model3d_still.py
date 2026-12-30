import io
import json

import numpy as np
from PIL import Image
from shapes3d import box

from strata_python.model3d import gltf
from strata_python.model3d import still as stills


def still(node=None, change=lambda doc: None, colour=(200, 40, 40), look="standard"):
    files = box(node=node, colour=colour)
    doc, binary = gltf.split_glb(gltf.pack(files["box.gltf"], files.__getitem__))
    change(doc)
    with Image.open(io.BytesIO(stills.draw(gltf.Glb(gltf.join_glb(doc, binary)), 64, look))) as im:
        assert (im.size, im.mode) == ((64, 64), "RGBA")
        return np.asarray(im).astype(int)


def test_a_box_stands_in_the_middle_on_nothing_with_its_top_lightest():
    im = still()
    assert im[0, 0].tolist() == [0, 0, 0, 0]
    drawn = im[..., 3] > 200
    rows, columns = np.where(drawn.any(axis=1))[0], np.where(drawn.any(axis=0))[0]
    assert abs((columns[0] + columns[-1]) - 63) <= 3
    assert rows[-1] - rows[0] > 32
    assert columns[0] > 0
    red, green, _blue, _alpha = im[32, 32]
    assert red > 2 * green  # the texture's colour, lit
    top, front = im[rows[0] + 8, 32, 0], im[rows[-1] - 14, 30, 0]
    assert top > front


def test_where_and_in_what_units_a_model_was_made_changes_nothing():
    small = still()
    assert (still(node={"scale": [500, 500, 500], "translation": [9000, -4, 7]}) == small).all()


def test_nearer_parts_hide_further_ones_whatever_their_order():
    # A plate in front of the box and one behind it: only the front one may be seen over the box's middle.
    def plates(order):
        def change(doc):
            doc["materials"] += [{"pbrMetallicRoughness": {"baseColorFactor": [0, c, 1 - c, 1]}} for c in (0, 1)]
            doc["meshes"] += [
                {"primitives": [{"attributes": {"POSITION": 0}, "indices": 2, "material": m}]} for m in (1, 2)
            ]
            doc["nodes"] = [
                {"mesh": 0},
                {"mesh": 1, "scale": [1, 1, 0.1], "translation": [0, 0, 2]},
                {"mesh": 2, "scale": [1, 1, 0.1], "translation": [0, 0, -2]},
            ]
            doc["scenes"][0]["nodes"] = order

        return change

    one, other = still(change=plates([0, 1, 2])), still(change=plates([2, 1, 0]))
    assert (one == other).all()
    assert (one[..., 2] > 150).sum() > (one[..., 1] > 150).sum() > 0


def test_a_face_is_drawn_from_behind_only_when_its_material_has_two_sides():
    def one_face(double_sided):
        def change(doc):
            doc["accessors"][2]["count"] = 6  # the front face alone
            doc["nodes"][0]["rotation"] = [0, 1, 0, 0]  # turned to face away
            doc["materials"][0]["doubleSided"] = double_sided

        return change

    assert still(change=one_face(False))[..., 3].max() == 0
    assert still(change=one_face(True))[..., 3].max() == 255


def test_colours_kept_on_the_points_are_used():
    def change(doc):
        doc["materials"] = [{}]
        doc["meshes"][0]["primitives"][0]["attributes"]["COLOR_0"] = 0  # the corners' places, read as colours

    im = still(change=change)
    drawn = im[im[..., 3] == 255]
    assert np.ptp(drawn[:, 0]) > 100


def test_toon_and_flat_are_drawn_with_an_ink_outline():
    standard = still()
    for look in ("toon", "flat"):
        drawn = still(look=look)
        inked = (drawn[..., :3] == (28, 23, 20)).all(axis=2) & (drawn[..., 3] == 255)
        assert inked.any()
        assert (drawn != standard).any()


def test_the_same_view_as_svg_has_only_the_faces_towards_the_camera_painted_far_to_near():
    files = box()
    model = gltf.Glb(gltf.pack(files["box.gltf"], files.__getitem__))
    drawn = stills.vector(model, 64)
    assert drawn.startswith('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64"')
    assert drawn.count("<polygon") == 6  # three faces of a box, two triangles each
    assert stills.vector(model, 64, "flat").count("<polygon") == 2  # square on: the front alone
    assert stills.vector(model, 64, "toon") != drawn


def test_svg_uses_colours_kept_on_the_points():
    files = box()
    doc, binary = gltf.split_glb(gltf.pack(files["box.gltf"], files.__getitem__))
    doc["materials"] = [{}]
    plain = stills.vector(gltf.Glb(gltf.join_glb(doc, binary)), 64)
    doc["meshes"][0]["primitives"][0]["attributes"]["COLOR_0"] = 0
    assert stills.vector(gltf.Glb(gltf.join_glb(doc, binary)), 64) != plain


def _faces(metallic: float | None, rough: float) -> np.ndarray:
    """A grey box drawn with that much metal; None says nothing about it."""

    def change(doc):
        pbr = doc["materials"][0]["pbrMetallicRoughness"]
        pbr.pop("metallicFactor", None)
        pbr["roughnessFactor"] = rough
        if metallic is not None:
            pbr["metallicFactor"] = metallic

    return still(change=change, colour=(180, 180, 180))


def test_a_metal_has_something_to_reflect_and_nothing_else_does():
    plain, unsaid, metal = _faces(0, 0.2), _faces(None, 0.2), _faces(1, 0.2)
    assert np.array_equal(plain, unsaid)  # saying nothing is not chrome, whatever the format's default
    covered = plain[..., 3] == 255
    spread = lambda picture: len(np.unique(picture[..., 0][covered]))  # noqa: E731
    assert spread(metal) > 2 * spread(plain)  # a flat face of plain grey is one shade; of metal, a strip of light


def _mapped(green: int, blue: int, factor: float = 1.0, source: bool = True) -> np.ndarray:
    """The grey box with its metal and roughness said by a map: green is roughness, blue is metal."""
    png = io.BytesIO()
    Image.new("RGB", (4, 4), (0, green, blue)).save(png, "PNG")
    files = box(colour=(180, 180, 180))
    doc = json.loads(files["box.gltf"])
    # The box's corners share one place in its texture, which gives a map no direction to lie in: spread them out.
    spread = np.tile(np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype="<f4"), (6, 1)).tobytes()
    start = doc["bufferViews"][1]["byteOffset"]
    files["box.bin"] = files["box.bin"][:start] + spread + files["box.bin"][start + len(spread) :]
    files["map.png"] = png.getvalue()
    doc["images"].append({"uri": "map.png"})
    doc["textures"].append({"source": len(doc["images"]) - 1})
    pbr = doc["materials"][0]["pbrMetallicRoughness"]
    pbr["metallicRoughnessTexture"] = {"index": len(doc["textures"]) - 1}
    pbr["metallicFactor"] = factor
    pbr["roughnessFactor"] = 1.0
    packed, binary = gltf.split_glb(gltf.pack(json.dumps(doc).encode(), files.__getitem__))
    if not source:
        del packed["textures"][-1]["source"]
    with Image.open(io.BytesIO(stills.draw(gltf.Glb(gltf.join_glb(packed, binary)), 64))) as im:
        return np.asarray(im).astype(int)


def test_a_map_says_how_much_is_metal_in_blue_and_how_rough_in_green():
    plain = _faces(0, 1)
    shining = _mapped(green=40, blue=255)
    assert not np.array_equal(shining, plain)
    assert np.array_equal(_mapped(green=40, blue=0), plain)  # rough is not metal: the channels are not swapped
    assert np.array_equal(_mapped(green=40, blue=255, factor=0), plain)  # the factor scales the map
    assert np.array_equal(_mapped(green=40, blue=255, source=False), plain)  # a texture with no picture says nothing


def _bumped(rgb: tuple[int, int, int] | None, source: bool = True, coord: int = 0) -> np.ndarray:
    """The grey box, plain or with a normal map of one direction all over."""
    files = box(colour=(180, 180, 180))
    doc = json.loads(files["box.gltf"])
    # The box's corners share one place in its texture, which gives a map no direction to lie in: spread them out.
    spread = np.tile(np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype="<f4"), (6, 1)).tobytes()
    start = doc["bufferViews"][1]["byteOffset"]
    files["box.bin"] = files["box.bin"][:start] + spread + files["box.bin"][start + len(spread) :]
    if rgb is not None:
        png = io.BytesIO()
        Image.new("RGB", (4, 4), rgb).save(png, "PNG")
        files["bump.png"] = png.getvalue()
        doc["images"].append({"uri": "bump.png"})
        doc["textures"].append({"source": len(doc["images"]) - 1})
        doc["materials"][0]["normalTexture"] = {"index": len(doc["textures"]) - 1, "texCoord": coord}
    packed, binary = gltf.split_glb(gltf.pack(json.dumps(doc).encode(), files.__getitem__))
    if not source:
        del packed["textures"][-1]["source"]
    with Image.open(io.BytesIO(stills.draw(gltf.Glb(gltf.join_glb(packed, binary)), 64))) as im:
        return np.asarray(im).astype(int)


def test_a_normal_map_turns_the_light_and_a_flat_one_does_not() -> None:
    plain = _bumped(None)
    assert np.abs(_bumped((128, 128, 255)) - plain).max() <= 2  # straight out: as the face already is
    up, down = _bumped((128, 218, 182)), _bumped((128, 38, 182))
    covered = plain[..., 3] == 255
    assert np.abs(up - down)[covered].max() > 20  # leaning one way or the other is lit differently
    assert np.array_equal(_bumped((128, 218, 182), source=False), plain)
    assert np.array_equal(_bumped((128, 218, 182), coord=1), plain)  # laid out apart from the colour: left flat


def test_still_reads_ext_texture_webp_for_base_metal_and_normal() -> None:
    def _webp(rgb: tuple[int, int, int]) -> bytes:
        buf = io.BytesIO()
        Image.new("RGB", (4, 4), rgb).save(buf, format="WEBP", lossless=True)
        return buf.getvalue()

    files = box(colour=(180, 180, 180))
    doc = json.loads(files["box.gltf"])
    spread = np.tile(np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype="<f4"), (6, 1)).tobytes()
    start = doc["bufferViews"][1]["byteOffset"]
    files["box.bin"] = files["box.bin"][:start] + spread + files["box.bin"][start + len(spread) :]
    files["alb.webp"] = _webp((200, 40, 40))
    files["orm.webp"] = _webp((0, 40, 255))
    files["nor.webp"] = _webp((128, 218, 182))
    doc["images"] = [{"uri": "alb.webp"}, {"uri": "orm.webp"}, {"uri": "nor.webp"}]
    doc["textures"] = [{"extensions": {"EXT_texture_webp": {"source": i}}} for i in range(3)]
    doc["extensionsUsed"] = ["EXT_texture_webp"]
    doc["extensionsRequired"] = ["EXT_texture_webp"]
    pbr = doc["materials"][0]["pbrMetallicRoughness"]
    pbr["baseColorTexture"] = {"index": 0}
    pbr["metallicRoughnessTexture"] = {"index": 1}
    pbr["metallicFactor"] = 1.0
    pbr["roughnessFactor"] = 1.0
    doc["materials"][0]["normalTexture"] = {"index": 2}
    data = gltf.pack(json.dumps(doc).encode(), files.__getitem__)
    with Image.open(io.BytesIO(stills.draw(gltf.Glb(data), 64))) as im:
        arr = np.asarray(im).astype(int)
    assert arr[32, 32, 0] > 2 * arr[32, 32, 1]
