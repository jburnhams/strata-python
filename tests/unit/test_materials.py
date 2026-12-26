import json
import struct
from collections.abc import Callable
from typing import Any

import pytest

from strata_python.colours import Part, read_glb
from strata_python.materials import VARIANTS, Look, with_material, with_materials, with_variants

SEAT = Part(id="seat", default="#ffffff", main=True, materials=["cloth"])
LEATHER = Look(name="leather", colour="#8b5a2b", roughness=0.5)
STEEL = Look(name="steel", colour="#ffffff", metallic=1.0, roughness=0.3)


def _glb() -> bytes:
    document = {
        "asset": {"version": "2.0"},
        "materials": [{"name": "cloth", "doubleSided": True, "normalTexture": {"index": 0}}, {"name": "legs"}],
        "meshes": [{"primitives": [{"material": 0}, {"material": 1}]}, {"primitives": [{"material": 0}]}],
    }
    body = json.dumps(document).encode()
    body += b" " * (-len(body) % 4)
    tail = struct.pack("<I4s", 4, b"BIN\0") + b"\1\2\3\4"
    head = struct.pack("<4sIII4s", b"glTF", 2, 20 + len(body) + len(tail), len(body), b"JSON")
    return head + body + tail


def _drawn(document: dict[str, Any]) -> list[str]:
    return [document["materials"][p["material"]]["name"] for m in document["meshes"] for p in m["primitives"]]


def test_a_part_is_drawn_in_its_look_and_the_rest_left_alone() -> None:
    out = with_materials(_glb(), [SEAT], {"seat": LEATHER})
    document, rest = read_glb(out)
    assert _drawn(document) == ["leather", "legs", "leather"]
    assert rest.endswith(b"\1\2\3\4")
    made = document["materials"][2]
    assert (made["doubleSided"], made["normalTexture"], len(document["materials"])) == (True, {"index": 0}, 3)
    assert made["pbrMetallicRoughness"]["roughnessFactor"] == 0.5
    assert with_materials(_glb(), [SEAT], {}) == _glb()


def test_variants_leave_the_model_as_drawn_and_offer_each_look() -> None:
    document, _ = read_glb(with_variants(_glb(), SEAT, [LEATHER, STEEL]))
    assert _drawn(document) == ["cloth", "legs", "cloth"]
    assert document["extensions"][VARIANTS]["variants"] == [{"name": "leather"}, {"name": "steel"}]
    assert document["extensionsUsed"] == [VARIANTS]
    mappings = document["meshes"][0]["primitives"][0]["extensions"][VARIANTS]["mappings"]
    assert [document["materials"][m["material"]]["name"] for m in mappings] == ["leather", "steel"]


def test_what_cannot_be_done_is_refused() -> None:
    with pytest.raises(ValueError, match="no part arm"):
        with_materials(_glb(), [SEAT], {"arm": LEATHER})
    with pytest.raises(ValueError, match="do not fit"):
        with_materials(_glb(), [Part(id="seat", default="#ffffff", materials=["wool"])], {"seat": LEATHER})
    with pytest.raises(ValueError, match="same name"):
        with_variants(_glb(), SEAT, [LEATHER, LEATHER])
    with pytest.raises(ValueError, match="already offers"):
        with_variants(with_variants(_glb(), SEAT, [LEATHER]), SEAT, [STEEL])


def _atlas(uv_set: str = "TEXCOORD_0", **extra: Any) -> bytes:
    """Three triangles of one material, painted from the left, right and left of its texture."""
    places = struct.pack("<18f", *(n for u in (0.1, 0.6, 0.2) for n in (u, 0.1, u + 0.05, 0.1, u, 0.2)))
    corners = struct.pack("<9H", *range(9)) + b"\0\0"
    data = places + corners
    document: dict[str, Any] = {
        "asset": {"version": "2.0"},
        "materials": [{"name": "atlas", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}],
        "meshes": [{"primitives": [{"attributes": {uv_set: 0}, "indices": 1, "material": 0, **extra}]}],
        "buffers": [{"byteLength": len(data)}],
        "bufferViews": [{"buffer": 0, "byteLength": 72}, {"buffer": 0, "byteOffset": 72, "byteLength": 18}],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 9, "type": "VEC2"},
            {"bufferView": 1, "componentType": 5123, "count": 9, "type": "SCALAR"},
        ],
    }
    body = json.dumps(document).encode()
    body += b" " * (-len(body) % 4)
    tail = struct.pack("<I4s", len(data), b"BIN\0") + data
    return struct.pack("<4sIII4s", b"glTF", 2, 20 + len(body) + len(tail), len(body), b"JSON") + body + tail


def _patch(name: str, left: float, right: float, default: str = "#ffffff") -> Part:
    return Part(id=name, default=default, materials=["atlas"], swatches=[(left, 0, right, 1)])


def _corners(glb: bytes) -> dict[str, list[int]]:
    document, rest = read_glb(glb)
    out: dict[str, list[int]] = {}
    for primitive in document["meshes"][0]["primitives"]:
        accessor = document["accessors"][primitive["indices"]]
        start = 8 + document["bufferViews"][accessor["bufferView"]].get("byteOffset", 0)
        letter = "H" if accessor["componentType"] == 5123 else "I"
        name = document["materials"][primitive["material"]]["name"]
        out[name] = list(struct.unpack_from(f"<{accessor['count']}{letter}", rest, start))
    assert document["buffers"][0]["byteLength"] == len(rest) - 8
    return out


def test_a_patch_of_an_atlas_is_drawn_in_its_look_and_the_rest_keeps_the_atlas() -> None:
    seat, legs = _patch("seat", 0, 0.5), _patch("legs", 0.5, 1, "#000000")
    one = with_materials(_atlas(), [seat, legs], {"seat": LEATHER})
    assert _corners(one) == {"atlas": [3, 4, 5], "leather": [0, 1, 2, 6, 7, 8]}
    both = with_materials(_atlas(), [seat, legs], {"seat": LEATHER, "legs": STEEL})
    assert _corners(both) == {"leather": [0, 1, 2, 6, 7, 8], "steel": [3, 4, 5]}
    every = with_materials(_atlas(), [_patch("all", 0, 1)], {"all": STEEL})
    assert _corners(every) == {"steel": list(range(9))}
    offered_glb = with_variants(_atlas(), seat, [LEATHER])
    offered, _ = read_glb(offered_glb)
    kept, taken = offered["meshes"][0]["primitives"]
    assert VARIANTS not in kept.get("extensions", {})
    (mapping,) = taken["extensions"][VARIANTS]["mappings"]
    assert offered["materials"][mapping["material"]]["name"] == "leather"
    # Both still draw from the atlas until a viewer picks: the corners say which is which.
    assert offered["accessors"][kept["indices"]]["count"] == 3
    assert offered["accessors"][taken["indices"]]["count"] == 6


def _edited(glb: bytes, change: Callable[[dict[str, Any]], object]) -> bytes:
    document, rest = read_glb(glb)
    change(document)
    body = json.dumps(document).encode()
    body += b" " * (-len(body) % 4)
    return struct.pack("<4sIII4s", b"glTF", 2, 20 + len(body) + len(rest), len(body), b"JSON") + body + rest


@pytest.mark.parametrize(
    ("change", "why"),
    [
        (lambda d: d["accessors"][0].update(count=4), "damaged"),
        (lambda d: d["accessors"][0].update(sparse={}), "cannot be read"),
        (lambda d: d["materials"][0]["pbrMetallicRoughness"].pop("baseColorTexture"), "no texture"),
        (
            lambda d: d["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"].update(
                extensions={"KHR_texture_transform": {}}
            ),
            "moved texture",
        ),
        (
            lambda d: d["meshes"][0]["primitives"][0].update(extensions={"KHR_draco_mesh_compression": {}}),
            "told apart",
        ),
    ],
)
def test_a_shape_that_cannot_be_read_is_refused(change: Callable[[dict[str, Any]], object], why: str) -> None:
    with pytest.raises(ValueError, match=why):
        with_materials(_edited(_atlas(), change), [_patch("seat", 0, 0.5)], {"seat": LEATHER})


def test_a_primitive_without_indices_is_split_too() -> None:
    bare = _edited(_atlas(), lambda d: d["meshes"][0]["primitives"][0].pop("indices"))
    assert _corners(with_materials(bare, [_patch("seat", 0, 0.5)], {"seat": LEATHER}))["leather"] == [0, 1, 2, 6, 7, 8]


@pytest.mark.parametrize(
    ("glb", "part", "why"),
    [
        (_atlas(), _patch("seat", 0.8, 0.9), "nothing is painted"),
        (_atlas("TEXCOORD_1"), _patch("seat", 0, 0.5), "told apart"),
        (_atlas(mode=5), _patch("seat", 0, 0.5), "told apart"),
    ],
)
def test_patches_that_cannot_be_divided_are_refused(glb: bytes, part: Part, why: str) -> None:
    with pytest.raises(ValueError, match=why):
        with_materials(glb, [part], {"seat": LEATHER})


def test_the_whole_of_an_atlas_painted_model_can_be_one_material() -> None:
    document, _ = read_glb(with_material(_atlas(), STEEL))
    used = {p["material"] for mesh in document["meshes"] for p in mesh["primitives"]}
    assert len(used) == 1
    made = document["materials"][used.pop()]
    assert made["name"] == STEEL.name
    assert "baseColorTexture" not in made["pbrMetallicRoughness"]
    assert all("COLOR_0" not in p["attributes"] for mesh in document["meshes"] for p in mesh["primitives"])
