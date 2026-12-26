import json
import struct
from typing import Any

import pytest

from strata_python.colours import Part, read_glb
from strata_python.materials import VARIANTS, Look, with_materials, with_variants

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
    patch = Part(id="seat", default="#ffffff", materials=["cloth"], swatches=[(0, 0, 0.5, 0.5)])
    with pytest.raises(ValueError, match="shared texture"):
        with_materials(_glb(), [patch], {"seat": LEATHER})
    with pytest.raises(ValueError, match="no part arm"):
        with_materials(_glb(), [SEAT], {"arm": LEATHER})
    with pytest.raises(ValueError, match="do not fit"):
        with_materials(_glb(), [Part(id="seat", default="#ffffff", materials=["wool"])], {"seat": LEATHER})
    with pytest.raises(ValueError, match="same name"):
        with_variants(_glb(), SEAT, [LEATHER, LEATHER])
    with pytest.raises(ValueError, match="already offers"):
        with_variants(with_variants(_glb(), SEAT, [LEATHER]), SEAT, [STEEL])
