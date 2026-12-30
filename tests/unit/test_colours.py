import io
import json
import struct
from typing import Any

import pytest
from PIL import Image

from strata_python.colours import (
    Colour,
    ColourError,
    ColourRequest,
    Offer,
    Part,
    Range,
    check_parts,
    hex_value,
    key,
    offers,
    recolour_glb,
    recolour_svg,
    resolve,
    shift,
)

NAMES = {"red": "#d32f2f", "green": "#388e3c", "brown": "#6d4b41", "blue": "#1565c0"}
DRESS = Part(id="body", default="#1565c0", main=True, any_colour=True, shades=["#0d47a1"])
BUTTONS = Part(id="buttons", default="#ffffff", any_colour=True, shapes=[2])
SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg"><defs><linearGradient id="g"><stop stop-color="#0D47A1"/></linearGradient></defs>'
    '<path d="M0 0" fill="#1565c0"/><path d="M1 1" style="fill:#0d47a1"/>'
    '<circle r="1" fill="#0d47a1"/><rect width="1" height="1" fill="#eeeeee"/></svg>'
)


def test_values_are_read_short_or_long_and_others_refused() -> None:
    assert hex_value(" #FaB ") == "#ffaabb"
    with pytest.raises(ValueError, match="not a colour value"):
        hex_value("red")


def test_a_name_or_a_value_resolves_and_no_part_means_the_main_one() -> None:
    assert resolve([DRESS, BUTTONS], {None: "Red", "buttons": "#0F0"}, NAMES) == {
        "body": "#d32f2f",
        "buttons": "#00ff00",
    }


def test_a_parts_own_name_wins_over_the_shared_word() -> None:
    coin = Part(id="metal", default="#f2bc1a", main=True, colours=[Colour(name="Red", value="#c4703f")])
    assert resolve([coin], {None: "red"}, NAMES) == {"metal": "#c4703f"}


def test_every_problem_is_reported_with_what_is_allowed() -> None:
    coin = Part(id="metal", default="#f2bc1a", main=True, colours=[Colour(name="silver", value="#b8bec6")])
    with pytest.raises(ColourError) as raised:
        resolve([coin], {None: "blue", "stalk": "red", "metal": "mauve-ish"}, NAMES)
    said = raised.value.problems
    assert said[0] == "metal cannot be blue; it takes silver (#b8bec6)."
    assert said[1] == "This has no colourable part 'stalk'; its parts are: metal."
    assert said[2] == "'mauve-ish' is not a known colour; metal takes silver (#b8bec6)."


def test_no_main_part_two_colours_and_a_bad_value_are_errors() -> None:
    with pytest.raises(ColourError, match="no main part"):
        resolve([BUTTONS], {None: "red"}, NAMES)
    with pytest.raises(ColourError, match="two colours"):
        resolve([DRESS], {None: "red", "body": "green"}, NAMES)
    with pytest.raises(ColourError, match="not a known colour"):
        resolve([DRESS], {None: "#12"}, NAMES)


def test_a_range_takes_values_and_names_inside_it_only() -> None:
    browns = Range(name="bark", lightness=(0.25, 0.8), chroma=(0.0, 0.12), hue=(20, 90))
    bark = Part(id="bark", default="#865b50", ranges=[browns])
    assert resolve([bark], {"bark": "brown"}, NAMES) == {"bark": "#6d4b41"}
    with pytest.raises(
        ColourError, match=r"a value within bark \(lightness 25% to 80%, chroma 0 to 0.12, hue 20 to 90"
    ):
        resolve([bark], {"bark": "blue"}, NAMES)
    assert not browns.holds("#ffffff")
    assert browns.holds("#808080")  # a grey has no hue to be outside
    assert not browns.holds("#000000")
    assert not browns.holds("#d32f2f")


def test_a_hue_band_wraps_through_zero() -> None:
    reds = Range(hue=(340, 40))
    assert reds.holds("#d32f2f")
    assert not reds.holds("#388e3c")
    assert "hue 340 to 40" in reds.describe()


def test_a_part_with_nothing_listed_keeps_its_colour() -> None:
    stalk = Part(id="stalk", default="#513630")
    assert stalk.allows("#513630")
    assert stalk.describe() == "only its own colour"


def test_the_key_is_one_spelling_and_drops_what_is_as_drawn() -> None:
    assert key([DRESS, BUTTONS], {"buttons": "#00ff00", "body": "#1565c0"}) == "buttons=#00ff00"


def test_shading_keeps_its_order() -> None:
    dark = shift("#0d47a1", "#1565c0", "#d32f2f")
    light = shift("#80d8ff", "#1565c0", "#d32f2f")
    assert sum(bytes.fromhex(dark[1:])) < sum(bytes.fromhex("d32f2f")) < sum(bytes.fromhex(light[1:]))
    assert shift("#1565c0", "#1565c0", "#d32f2f") == "#d32f2f"


def test_grey_and_white_families_move() -> None:
    assert shift("#808080", "#808080", "#d32f2f") == "#d32f2f"
    assert shift("#ffffff", "#ffffff", "#388e3c") == "#388e3c"


def test_repainting_follows_shades_gradients_styles_and_claimed_shapes() -> None:
    parts = [DRESS, BUTTONS]
    out = recolour_svg(SVG, parts, {"body": "#d32f2f", "buttons": "#00ff00"})
    dark = shift("#0d47a1", "#1565c0", "#d32f2f")
    assert f'stop-color="{dark}"' in out
    assert 'fill="#d32f2f"' in out
    assert f'style="fill:{dark}"' in out
    # The third drawn shape shares the body's shade but is a button.
    assert f'<circle r="1" fill="{shift("#0d47a1", "#ffffff", "#00ff00")}"' in out
    assert 'fill="#eeeeee"' in out


def test_nothing_chosen_leaves_the_file_as_it_is() -> None:
    assert recolour_svg(SVG, [DRESS], {}) == SVG
    assert recolour_svg(SVG, [DRESS], {"body": "#1565c0"}) == SVG


@pytest.mark.parametrize("stale", [{"shades": ["#123456"]}, {"shapes": [9]}])
def test_parts_that_no_longer_fit_are_refused(stale: dict[str, list[object]]) -> None:
    part = Part.model_validate({"id": "body", "default": "#1565c0", "any_colour": True, **stale})
    with pytest.raises(ValueError, match="no longer fit"):
        recolour_svg(SVG, [part], {"body": "#d32f2f"})


@pytest.mark.parametrize(
    ("parts", "said"),
    [
        ([DRESS, DRESS], "same id"),
        ([DRESS, Part(id="b", default="#000000", main=True)], "main"),
        ([DRESS, Part(id="b", default="#0d47a1")], "same shade"),
        ([BUTTONS, Part(id="b", default="#000000", shapes=[2])], "same shape"),
    ],
)
def test_a_declaration_that_could_paint_twice_is_refused(parts: list[Part], said: str) -> None:
    with pytest.raises(ValueError, match=said):
        check_parts(parts)


def test_a_structured_request_names_the_main_colour_and_parts() -> None:
    request = ColourRequest(main="red", parts={"buttons": "green"})
    assert resolve([DRESS, BUTTONS], request.asked(), NAMES) == {"body": "#d32f2f", "buttons": "#388e3c"}
    assert ColourRequest().asked() == {}


def test_red_things_include_what_is_red_and_what_could_be() -> None:
    apple = Part(id="skin", default="#dc0d28", main=True)
    coin = Part(id="metal", default="#f2bc1a", main=True, colours=[Colour(name="scarlet", value="#c9302c")])
    silver = Part(id="metal", default="#f2bc1a", main=True, colours=[Colour(name="silver", value="#b8bec6")])
    assert offers([apple], "red", NAMES) == Offer(part="skin", value="#dc0d28", as_drawn=True)
    assert offers([DRESS], "red", NAMES) == Offer(part="body", value="#d32f2f", as_drawn=False)
    assert offers([coin], "red", NAMES) == Offer(part="metal", value="#c9302c", as_drawn=False)
    assert offers([DRESS, BUTTONS], "red", NAMES, part="buttons") == Offer(
        part="buttons", value="#d32f2f", as_drawn=False
    )
    assert offers([silver], "red", NAMES) is None
    assert offers([BUTTONS], "red", NAMES) is None  # no main part
    assert offers([apple], "mauve-ish", NAMES) is None


def _glb(materials: list[dict[str, object]]) -> bytes:
    body = json.dumps({"asset": {"version": "2.0"}, "materials": materials}).encode()
    body += b" " * (-len(body) % 4)
    tail = struct.pack("<I4s", 4, b"BIN\0") + b"\1\2\3\4"
    return (
        struct.pack("<4sII", b"glTF", 2, 20 + len(body) + len(tail))
        + struct.pack("<I4s", len(body), b"JSON")
        + body
        + tail
    )


def _factors(glb: bytes) -> list[list[float]]:
    length = struct.unpack_from("<I", glb, 12)[0]
    assert struct.unpack_from("<I", glb, 8)[0] == len(glb)
    return [m["pbrMetallicRoughness"]["baseColorFactor"] for m in json.loads(glb[20 : 20 + length])["materials"]]


PAINT = Part(id="body", default="#ffffff", main=True, any_colour=True, materials=["paint"])


def test_a_models_material_takes_the_colour_and_the_rest_is_untouched() -> None:
    glb = _glb([{"name": "paint"}, {"name": "steel", "pbrMetallicRoughness": {"baseColorFactor": [0.5, 0.5, 0.5, 1]}}])
    out = recolour_glb(glb, [PAINT], {"body": "#ff0000"})
    painted, steel = _factors(out)
    assert painted == pytest.approx([1.0, 0.0, 0.0, 1.0], abs=0.01)
    assert steel == [0.5, 0.5, 0.5, 1]
    assert out.endswith(b"\1\2\3\4")
    assert recolour_glb(glb, [PAINT], {}) == glb


def test_a_model_that_cannot_be_repainted_says_why() -> None:
    textured = _glb([{"name": "paint", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}])
    with pytest.raises(ValueError, match="painted from a picture"):
        recolour_glb(textured, [PAINT], {"body": "#ff0000"})
    with pytest.raises(ValueError, match="do not fit"):
        recolour_glb(_glb([]), [PAINT], {"body": "#ff0000"})
    with pytest.raises(ValueError, match="not a GLB"):
        recolour_glb(b"nonsense", [PAINT], {"body": "#ff0000"})
    with pytest.raises(ValueError, match="same material"):
        check_parts([PAINT, Part(id="lid", default="#000000", materials=["paint"])])


def test_a_full_hue_circle_takes_every_hue_and_values_may_be_written_any_way() -> None:
    assert Range(hue=(0, 360)).holds("#388E3C")
    assert DRESS.allows("#F00")
    assert key([DRESS], {"body": "#1565C0"}) == ""
    assert shift("#1565C0", "#1565c0", "#F00") == "#ff0000"
    bark = Part(id="bark", default="#865b50", main=True, ranges=[Range(hue=(20, 90))])
    assert offers([bark], "brown", NAMES) is not None


def test_comments_and_cdata_are_neither_counted_nor_repainted() -> None:
    svg = '<svg><!-- <path fill="#1565c0"/> --><style><![CDATA[<g fill="#1565c0">]]></style><path stroke="#FFF"/></svg>'
    part = Part(id="trim", default="#ffffff", any_colour=True, shapes=[0])
    out = recolour_svg(svg, [part], {"trim": "#ff0000"})
    assert out == svg.replace("#FFF", "#ff0000")
    with pytest.raises(ValueError, match="no longer fit"):
        recolour_svg(SVG, [part.model_copy(update={"shapes": [-1]})], {"trim": "#ff0000"})


def test_a_shade_seen_only_on_another_parts_shape_is_missing() -> None:
    body = Part(id="body", default="#1565c0", any_colour=True, shades=["#eeeeee"])
    trim = Part(id="trim", default="#000000", shapes=[3])
    with pytest.raises(ValueError, match="no longer fit"):
        recolour_svg(SVG, [body, trim], {"body": "#ff0000"})


def test_a_models_shades_and_transparency_are_kept_across_its_materials() -> None:
    grey = Part(id="body", default="#808080", any_colour=True, materials=["light", "dark"])
    glb = _glb(
        [
            {"name": "light", "pbrMetallicRoughness": {"baseColorFactor": [0.5, 0.5, 0.5, 0.25]}},
            {"name": "dark", "pbrMetallicRoughness": {"baseColorFactor": [0.05, 0.05, 0.05, 1]}},
        ]
    )
    light, dark = _factors(recolour_glb(glb, [grey], {"body": "#ff0000"}))
    assert light[3] == 0.25
    assert light[0] > dark[0] > 0.0
    assert light[0] > light[1]
    assert dark[0] > dark[1]


@pytest.mark.parametrize(
    "bad",
    [
        _glb([])[:24],
        _glb([])[:4] + b"\1" + _glb([])[5:],
        struct.pack("<4sIII4s", b"glTF", 2, 24, 4, b"JSON") + b"{{{ ",
        struct.pack("<4sIII4s", b"glTF", 2, 24, 4, b"JSON") + b"[]  ",
    ],
)
def test_a_broken_glb_is_refused(bad: bytes) -> None:
    with pytest.raises(ValueError, match="not a GLB"):
        recolour_glb(bad, [PAINT], {"body": "#ff0000"})


def test_vertex_colours_and_a_null_material_block() -> None:
    body = json.dumps(
        {
            "materials": [{"name": "paint", "pbrMetallicRoughness": None}],
            "meshes": [{"primitives": [{"material": 0, "attributes": {"COLOR_0": 1}}]}],
        }
    ).encode()
    body += b" " * (-len(body) % 4)
    glb = struct.pack("<4sIII4s", b"glTF", 2, 20 + len(body), len(body), b"JSON") + body
    with pytest.raises(ValueError, match="vertex colours"):
        recolour_glb(glb, [PAINT], {"body": "#ff0000"})


def test_vertex_colours_are_found_by_a_materials_place_not_its_look() -> None:
    body = json.dumps(
        {
            "materials": [{"name": "paint"}, {"name": "paint"}],
            "meshes": [{"primitives": [{"material": 1, "attributes": {"COLOR_0": 1}}]}],
        }
    ).encode()
    body += b" " * (-len(body) % 4)
    glb = struct.pack("<4sIII4s", b"glTF", 2, 20 + len(body), len(body), b"JSON") + body
    with pytest.raises(ValueError, match="vertex colours"):
        recolour_glb(glb, [PAINT], {"body": "#ff0000"})


def _atlas_glb(count: int = 1, **changes: Any) -> bytes:
    """A GLB whose materials are painted from one atlas inside it: blue on the left half, orange on the right."""
    atlas = Image.new("RGB", (8, 4), "#538cc5")
    atlas.paste("#f79945", (4, 0, 8, 4))
    held = io.BytesIO()
    atlas.save(held, "PNG")
    data = held.getvalue() + b"\0" * (-len(held.getvalue()) % 4)
    document: dict[str, Any] = {
        "asset": {"version": "2.0"},
        "materials": [
            {"name": f"atlas{i or ''}", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}
            for i in range(count)
        ],
        "textures": [{"source": 0}],
        "images": [{"bufferView": 0, "mimeType": "image/png"}],
        "bufferViews": [{"buffer": 0, "byteLength": len(held.getvalue())}],
        "buffers": [{"byteLength": len(data)}],
        **changes,
    }
    body = json.dumps(document).encode()
    body += b" " * (-len(body) % 4)
    tail = struct.pack("<I4s", len(data), b"BIN\0") + data
    head = struct.pack("<4sII", b"glTF", 2, 20 + len(body) + len(tail))
    return head + struct.pack("<I4s", len(body), b"JSON") + body + tail


def _atlas_of(glb: bytes) -> Image.Image:
    length = struct.unpack_from("<I", glb, 12)[0]
    document = json.loads(glb[20 : 20 + length])
    data = glb[28 + length :]
    view = document["bufferViews"][document["images"][0]["bufferView"]]
    assert (
        0 <= len(data) - document["buffers"][0]["byteLength"] < 4
    )  # the chunk may be padded, the buffer need not say so
    start = view.get("byteOffset", 0)
    return Image.open(io.BytesIO(data[start : start + view["byteLength"]])).convert("RGB")


BODY = Part(id="body", default="#538cc5", main=True, any_colour=True, materials=["atlas"], swatches=[(0, 0, 0.5, 1)])
CUSHIONS = Part(id="cushions", default="#f79945", any_colour=True, materials=["atlas"], swatches=[(0.5, 0, 1, 1)])


@pytest.mark.parametrize(
    "slot",
    [
        {"normalTexture": {"index": 0}},
        {"emissiveTexture": {"index": 0}},
        {"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "metallicRoughnessTexture": {"index": 0}}},
        {"extensions": {"KHR_materials_clearcoat": {"clearcoatTexture": {"index": 0}}}},
    ],
)
def test_a_picture_that_is_also_another_map_is_not_repainted(slot: dict[str, Any]) -> None:
    pbr = {"baseColorTexture": {"index": 0}}
    materials = [{"name": "atlas", "pbrMetallicRoughness": pbr, **slot}]
    with pytest.raises(ValueError, match="not a colour"):
        recolour_glb(_atlas_glb(materials=materials), [BODY], {"body": "#d32f2f"})


def test_a_picture_an_extension_of_another_texture_offers_is_not_repainted() -> None:
    textures = [{"source": 0}, {"extensions": {"KHR_texture_basisu": {"source": 0}}}]
    pbr = {"baseColorTexture": {"index": 0}}
    materials = [{"name": "atlas", "pbrMetallicRoughness": pbr, "normalTexture": {"index": 1}}]
    with pytest.raises(ValueError, match="not a colour"):
        recolour_glb(_atlas_glb(textures=textures, materials=materials), [BODY], {"body": "#d32f2f"})


def test_patches_of_a_texture_are_repainted_apart() -> None:
    glb = _atlas_glb()
    one = _atlas_of(recolour_glb(glb, [BODY, CUSHIONS], {"body": "#d32f2f"}))
    assert (one.getpixel((0, 0)), one.getpixel((7, 0))) == ((211, 47, 47), (247, 153, 69))
    both = _atlas_of(recolour_glb(glb, [BODY, CUSHIONS], {"body": "#d32f2f", "cushions": "#388e3c"}))
    assert (both.getpixel((0, 0)), both.getpixel((7, 0))) == ((211, 47, 47), (56, 142, 60))
    assert recolour_glb(glb, [BODY], {}) == glb


@pytest.mark.parametrize(
    ("glb", "problem"),
    [
        (_atlas_glb(count=2), "no part names"),
        (_atlas_glb(images=[{"uri": "atlas.png"}]), "not inside the file"),
        (_atlas_glb(textures=[]), "names no picture"),
        (_glb([{"name": "atlas"}]), "no texture"),
        (
            _glb(
                [
                    {
                        "name": "atlas",
                        "pbrMetallicRoughness": {"baseColorFactor": [0.5, 0.5, 0.5, 1], "baseColorTexture": {}},
                    }
                ]
            ),
            "names no picture",
        ),
    ],
)
def test_a_texture_that_cannot_be_repainted_says_why(glb: bytes, problem: str) -> None:
    with pytest.raises(ValueError, match=problem):
        recolour_glb(glb, [BODY], {"body": "#d32f2f"})


def test_swatches_must_be_apart_and_inside_the_texture() -> None:
    with pytest.raises(ValueError, match="from 0 to 1"):
        Part(id="x", default="#000000", materials=["m"], swatches=[(0.5, 0, 0.5, 1)])
    with pytest.raises(ValueError, match="need the materials"):
        Part(id="x", default="#000000", swatches=[(0, 0, 1, 1)])
    with pytest.raises(ValueError, match="same patch"):
        check_parts([BODY, CUSHIONS.model_copy(update={"swatches": [(0.25, 0, 1, 1)]})])
    with pytest.raises(ValueError, match="same material"):
        check_parts([BODY, CUSHIONS.model_copy(update={"swatches": []})])


def test_a_shaded_part_is_tinted_under_its_vertex_colours() -> None:
    body = json.dumps(
        {
            "materials": [{"name": "paint"}],
            "meshes": [{"primitives": [{"material": 0, "attributes": {"COLOR_0": 1}}]}],
        }
    ).encode()
    body += b" " * (-len(body) % 4)
    glb = struct.pack("<4sIII4s", b"glTF", 2, 20 + len(body), len(body), b"JSON") + body
    out = recolour_glb(glb, [PAINT.model_copy(update={"shaded": True})], {"body": "#ff0000"})
    document = json.loads(out[20 : 20 + struct.unpack_from("<I", out, 12)[0]])
    assert document["materials"][0]["pbrMetallicRoughness"]["baseColorFactor"] == pytest.approx([1, 0, 0, 1], abs=0.01)
    assert document["meshes"][0]["primitives"][0]["attributes"] == {"COLOR_0": 1}


@pytest.mark.parametrize("beside", [False, True])
def test_a_webp_sheet_is_repainted_exactly_and_stays_webp(beside: bool) -> None:
    from strata_python.model3d import gltf
    from strata_python.model3d.normalize import compress_textures

    small = compress_textures(_atlas_glb(), convert=True).glb
    document, binary = gltf.split_glb(small)
    assert _atlas_of(small).getpixel((3, 0)) == (0x53, 0x8C, 0xC5)  # beside the orange, and not run into it
    if beside:  # an older picture for readers without WebP
        document["textures"][0]["source"] = 0
        document["images"].append(dict(document["images"][0]))
        document["textures"][0]["source"] = 1
        del document["extensionsRequired"]
    out = recolour_glb(gltf.join_glb(document, binary), [BODY, CUSHIONS], {"body": "#d32f2f"})
    painted, _ = gltf.split_glb(out)
    assert painted["images"][0]["mimeType"] == "image/webp"
    assert painted["textures"][0] == {"extensions": {"EXT_texture_webp": {"source": 0}}}  # not one in the old colours
    assert painted["extensionsRequired"] == ["EXT_texture_webp"]
    assert _atlas_of(out).getpixel((0, 0)) == (0xD3, 0x2F, 0x2F)
    assert _atlas_of(out).getpixel((7, 0)) == (0xF7, 0x99, 0x45)
