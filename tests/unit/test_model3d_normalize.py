"""Unit tests for Pass 1 material generalization and Pass 2 texture compression (`model3d.normalize`)."""

from __future__ import annotations

import io
from typing import Any

import numpy as np
import pytest
from PIL import Image

from strata_python.model3d import detail, gltf, slim, still
from strata_python.model3d.normalize import (
    compress_textures,
    generalize_materials,
    image_world_spans,
    normalize_glb,
    texture_tier_for_size,
)


def _png_bytes(arr: np.ndarray[Any, Any], mode: str = "RGB") -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr, mode=mode).save(buf, format="PNG")
    return buf.getvalue()


def _make_textured_glb(
    *,
    mat_name: str = "body",
    albedo: np.ndarray[Any, Any],
    albedo_mode: str = "RGB",
    normal: np.ndarray[Any, Any] | None = None,
    orm: np.ndarray[Any, Any] | None = None,
    image_name: str = "albedo",
) -> bytes:
    verts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
    nrms = np.array([[0, 0, 1], [0, 0, 1], [0, 0, 1]], dtype=np.float32)
    uvs = np.array([[0, 0], [1, 0], [0, 1]], dtype=np.float32)
    idx = np.array([0, 1, 2], dtype=np.uint16)

    binary = bytearray()
    views: list[dict[str, Any]] = []

    def push(raw: bytes, target: int | None = None) -> int:
        binary.extend(b"\0" * (-len(binary) % 4))
        vi = len(views)
        entry: dict[str, Any] = {"buffer": 0, "byteOffset": len(binary), "byteLength": len(raw)}
        if target is not None:
            entry["target"] = target
        views.append(entry)
        binary.extend(raw)
        return vi

    v_pos = push(verts.tobytes(), 34962)
    v_nrm = push(nrms.tobytes(), 34962)
    v_uv = push(uvs.tobytes(), 34962)
    v_idx = push(idx.tobytes(), 34963)

    images: list[dict[str, Any]] = []
    textures: list[dict[str, Any]] = []
    mat: dict[str, Any] = {
        "name": mat_name,
        "pbrMetallicRoughness": {
            "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
            "metallicFactor": 1.0,
            "roughnessFactor": 1.0,
        },
    }

    def add_tex(arr: np.ndarray[Any, Any], mode: str, name: str) -> int:
        vi = push(_png_bytes(arr, mode=mode))
        ii = len(images)
        images.append({"bufferView": vi, "mimeType": "image/png", "name": name})
        ti = len(textures)
        textures.append({"source": ii, "sampler": 0})
        return ti

    mat["pbrMetallicRoughness"]["baseColorTexture"] = {"index": add_tex(albedo, albedo_mode, image_name)}
    if normal is not None:
        mat["normalTexture"] = {"index": add_tex(normal, "RGB", "normal")}
    if orm is not None:
        mat["pbrMetallicRoughness"]["metallicRoughnessTexture"] = {"index": add_tex(orm, "RGB", "orm")}

    doc: dict[str, Any] = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"name": "tri", "mesh": 0}],
        "meshes": [
            {
                "name": "tri",
                "primitives": [
                    {
                        "attributes": {"POSITION": v_pos, "NORMAL": v_nrm, "TEXCOORD_0": v_uv},
                        "indices": v_idx,
                        "material": 0,
                    }
                ],
            }
        ],
        "materials": [mat],
        "samplers": [{"wrapS": 10497, "wrapT": 10497}],
        "textures": textures,
        "images": images,
        "accessors": [
            {
                "bufferView": v_pos,
                "componentType": 5126,
                "count": 3,
                "type": "VEC3",
                "min": [0, 0, 0],
                "max": [1, 1, 0],
            },
            {"bufferView": v_nrm, "componentType": 5126, "count": 3, "type": "VEC3"},
            {"bufferView": v_uv, "componentType": 5126, "count": 3, "type": "VEC2"},
            {"bufferView": v_idx, "componentType": 5123, "count": 3, "type": "SCALAR"},
        ],
        "bufferViews": views,
        "buffers": [{"byteLength": len(binary)}],
    }
    return gltf.join_glb(doc, bytes(binary))


def test_texture_tiers_by_physical_size() -> None:
    assert texture_tier_for_size(None, 2048) == 2048
    assert texture_tier_for_size(0.16, 2048) == 512
    assert texture_tier_for_size(0.24, 2048) == 512
    assert texture_tier_for_size(0.25, 2048) == 1024
    assert texture_tier_for_size(0.8, 2048) == 1024
    assert texture_tier_for_size(1.0, 2048) == 2048
    assert texture_tier_for_size(8.0, 2048) == 2048
    assert texture_tier_for_size(8.0, 256) == 256
    with pytest.raises(ValueError, match="at least 16"):
        texture_tier_for_size(1.0, 8)
    for bad in (0.0, -0.5, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="positive and finite"):
            texture_tier_for_size(bad, 2048)


def test_pass1_generalizes_uniform_and_hinted_materials_to_plain() -> None:
    # Uniform albedo + flat normal + uniform ORM -> stripped cleanly and becomes detail.plain() == True.
    albedo = np.full((64, 64, 3), [190, 195, 200], dtype=np.uint8)
    normal = np.full((64, 64, 3), [128, 128, 255], dtype=np.uint8)
    orm = np.full((64, 64, 3), [255, 128, 230], dtype=np.uint8)
    raw = _make_textured_glb(mat_name="steel_body", albedo=albedo, normal=normal, orm=orm)
    raw_doc, _ = gltf.split_glb(raw)
    assert not detail.plain(raw_doc)

    res = generalize_materials(raw)
    out_doc, _ = gltf.split_glb(res.glb)
    assert res.report.stripped_materials == ["steel_body"]
    assert res.report.now_plain is True
    assert detail.plain(out_doc) is True
    assert "images" not in out_doc
    mat = out_doc["materials"][0]
    assert mat["extras"]["strata_material"] == "generic"
    assert mat["pbrMetallicRoughness"]["metallicFactor"] == pytest.approx(230 / 255, abs=0.01)
    assert mat["pbrMetallicRoughness"]["roughnessFactor"] == pytest.approx(128 / 255, abs=0.01)
    assert res.report.bytes_after < res.report.bytes_before

    # Explicit tiling/hint strips even high-variance texture.
    rng = np.random.default_rng(0)
    noisy = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
    tile_glb = _make_textured_glb(mat_name="m_plastic_tile_01", albedo=noisy, image_name="plastic_tile_alb")
    tile_res = generalize_materials(tile_glb)
    assert tile_res.report.now_plain is True
    tile_doc, _ = gltf.split_glb(tile_res.glb)
    assert tile_doc["materials"][0]["extras"]["strata_material"] == "plastic"

    hint_res = generalize_materials(_make_textured_glb(mat_name="Body", albedo=noisy), material_hints={"body": "steel"})
    assert hint_res.report.now_plain is True
    hint_doc, _ = gltf.split_glb(hint_res.glb)
    assert hint_doc["materials"][0]["extras"]["strata_material"] == "steel"

    # material_labels tags stripped low-variance materials without force-stripping bespoke textures.
    lbl_strip = generalize_materials(raw, material_labels={"steel_body": "steel"})
    assert lbl_strip.report.now_plain is True
    assert gltf.split_glb(lbl_strip.glb)[0]["materials"][0]["extras"]["strata_material"] == "steel"
    lbl_keep = generalize_materials(
        _make_textured_glb(mat_name="book_cover", albedo=noisy), material_labels={"book_cover": "paper"}
    )
    assert lbl_keep.report.stripped_materials == []
    assert lbl_keep.report.now_plain is False


def test_pass2_compresses_bespoke_textures_and_collapses_flat_orm() -> None:
    rng = np.random.default_rng(42)
    noisy_albedo = rng.integers(0, 256, size=(1024, 1024, 3), dtype=np.uint8)
    bumpy_normal = rng.integers(40, 220, size=(1024, 1024, 3), dtype=np.uint8)
    flat_orm = np.full((512, 512, 3), [255, 200, 10], dtype=np.uint8)
    raw = _make_textured_glb(mat_name="label", albedo=noisy_albedo, normal=bumpy_normal, orm=flat_orm)

    res = normalize_glb(raw, generalize=True, max_texture_size=2048, physical_size_m=0.18)
    assert res.report.stripped_materials == []  # bespoke artwork is preserved, not stripped
    assert res.report.collapsed_orm == ["label"]
    assert res.report.now_plain is False
    assert len(res.report.resized_textures) == 2
    assert res.report.bytes_after < res.report.bytes_before

    # Default texture_format="webp" writes EXT_texture_webp (lossy albedo, lossless normal) readable everywhere.
    out_doc, _ = gltf.split_glb(res.glb)
    mimes = {img["mimeType"] for img in out_doc["images"]}
    assert mimes == {"image/webp"}
    assert "EXT_texture_webp" in out_doc["extensionsUsed"]
    assert "EXT_texture_webp" in out_doc["extensionsRequired"]
    for tex in out_doc["textures"]:
        assert "source" not in tex
        assert "source" in tex["extensions"]["EXT_texture_webp"]
    for entry in res.report.resized_textures:
        assert "512x512" in entry
    assert still.draw(gltf.Glb(res.glb), 64)[:4] == b"\x89PNG"
    assert gltf.Glb(slim.slim(res.glb)).doc["images"][0]["mimeType"] == "image/webp"

    # Legacy texture_format="jpeg" keeps JPEG opaque albedo and PNG normal without EXT_texture_webp.
    jpeg_res = normalize_glb(raw, generalize=True, max_texture_size=2048, physical_size_m=0.18, texture_format="jpeg")
    jpeg_doc, _ = gltf.split_glb(jpeg_res.glb)
    assert {img["mimeType"] for img in jpeg_doc["images"]} == {"image/jpeg", "image/png"}
    assert "EXT_texture_webp" not in jpeg_doc.get("extensionsUsed", [])
    assert "EXT_texture_webp" not in jpeg_doc.get("extensionsRequired", [])

    # max_texture_bytes halves from the untouched pre-Pass-2 source until aggregate image bytes fit, stopping at 128px.
    budget_res = compress_textures(raw, max_texture_size=512, max_texture_bytes=400_000)
    assert budget_res.glb == compress_textures(raw, max_texture_size=256).glb
    bdoc, _ = gltf.split_glb(budget_res.glb)
    total_img_bytes = sum(bdoc["bufferViews"][im["bufferView"]]["byteLength"] for im in bdoc["images"])
    assert total_img_bytes <= 400_000

    floor_res = compress_textures(raw, max_texture_size=512, max_texture_bytes=1)
    floor_model = gltf.Glb(floor_res.glb)
    with Image.open(io.BytesIO(floor_model.image(0))) as decoded:
        assert decoded.size == (128, 128)

    with pytest.raises(ValueError, match="positive"):
        compress_textures(raw, max_texture_bytes=0)

    # Alpha-channel bespoke albedo becomes WebP preserving alpha under default, or PNG under jpeg mode.
    alpha_arr = np.dstack([noisy_albedo[:256, :256], np.full((256, 256), 120, dtype=np.uint8)])
    alpha_raw = _make_textured_glb(mat_name="decal", albedo=alpha_arr, albedo_mode="RGBA")
    alpha_webp_res = compress_textures(alpha_raw, max_texture_size=128)
    alpha_webp_model = gltf.Glb(alpha_webp_res.glb)
    assert alpha_webp_model.doc["images"][0]["mimeType"] == "image/webp"
    with Image.open(io.BytesIO(alpha_webp_model.image(0))) as decoded:
        assert np.asarray(decoded.getchannel("A")).min() < 255
    alpha_res = compress_textures(alpha_raw, max_texture_size=128, texture_format="jpeg")
    alpha_doc, _ = gltf.split_glb(alpha_res.glb)
    assert alpha_doc["images"][0]["mimeType"] == "image/png"

    # Non-uniform ORM is retained; generic material with no textures and high-variance normal stays untouched.
    noisy_orm = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
    mixed_raw = _make_textured_glb(
        mat_name="painted_custom",
        albedo=np.full((64, 64, 3), [120, 130, 140], dtype=np.uint8),
        normal=bumpy_normal[:64, :64],
        orm=noisy_orm,
        image_name="custom_paint",
    )
    mixed_res = normalize_glb(mixed_raw, generalize=True, max_texture_size=512)
    assert mixed_res.report.stripped_materials == []
    assert mixed_res.report.collapsed_orm == []

    # Tileable material without known material token falls back to "generic".
    unknown_tile = _make_textured_glb(mat_name="mystery_tile_01", albedo=noisy_albedo[:64, :64])
    ut_res = generalize_materials(unknown_tile)
    assert gltf.split_glb(ut_res.glb)[0]["materials"][0]["extras"]["strata_material"] == "generic"

    # Running Pass 1 on an already-plain GLB leaves it unchanged.
    plain_again = generalize_materials(ut_res.glb)
    assert plain_again.report.stripped_materials == []
    assert plain_again.report.now_plain is True
    # generalize=False skips Pass 1 completely.
    only_p2 = normalize_glb(mixed_raw, generalize=False, max_texture_size=512)
    assert only_p2.report.stripped_materials == []
    # Low-variance ORM with no baseColorTexture still collapses cleanly in Pass 2.
    res_no_gen = compress_textures(raw, max_texture_size=512)
    assert res_no_gen.report.collapsed_orm == ["label"]

    # Exact material hint match + occlusionTexture stripped in Pass 1.
    occ_doc, occ_bin = gltf.split_glb(raw)
    occ_doc["materials"][0]["occlusionTexture"] = {"index": 0}
    occ_glb = gltf.join_glb(occ_doc, occ_bin)
    occ_res = generalize_materials(occ_glb, material_hints={"label": "paper"})
    assert occ_res.report.now_plain is True
    assert gltf.split_glb(occ_res.glb)[0]["materials"][0]["extras"]["strata_material"] == "paper"

    # Untextured GLB (no images/textures) goes through Pass 1 & 2 cleanly.
    plain_doc, plain_bin = gltf.split_glb(occ_res.glb)
    plain_doc["materials"][0]["pbrMetallicRoughness"].pop("baseColorTexture", None)
    plain_only = gltf.join_glb(plain_doc, plain_bin)
    assert generalize_materials(plain_only).report.stripped_materials == []
    assert compress_textures(plain_only).report.resized_textures == []

    # Linear-before-average: equal black & white halves average to ~0.5 linear (not srgb_to_linear(0.5)=0.214).
    bw = np.zeros((16, 16, 3), dtype=np.uint8)
    bw[:, 8:, :] = 255
    bw_res = generalize_materials(_make_textured_glb(mat_name="bw", albedo=bw), material_hints={"bw": "paint"})
    bw_bc = gltf.split_glb(bw_res.glb)[0]["materials"][0]["pbrMetallicRoughness"]["baseColorFactor"]
    assert bw_bc[0] == pytest.approx(0.5, abs=0.01)

    # White texture with alternating alpha 0 / 255 has zero RGB variance but high alpha variance -> NOT stripped unhinted.
    alpha_mask = np.full((16, 16, 4), 255, dtype=np.uint8)
    alpha_mask[:, 8:, 3] = 0
    mask_res = generalize_materials(_make_textured_glb(mat_name="cutout", albedo=alpha_mask, albedo_mode="RGBA"))
    assert mask_res.report.stripped_materials == []

    # Alpha value 252 (< 255) stays PNG under texture_format="jpeg" and preserves alpha under "webp".
    near_opaque = np.full((32, 32, 4), 255, dtype=np.uint8)
    near_opaque[0, 0, 3] = 252
    near_glb = _make_textured_glb(mat_name="soft", albedo=near_opaque, albedo_mode="RGBA")
    no_res = compress_textures(near_glb, max_texture_size=32, texture_format="jpeg")
    assert gltf.split_glb(no_res.glb)[0]["images"][0]["mimeType"] == "image/png"
    no_webp = compress_textures(near_glb, max_texture_size=32, texture_format="webp")
    no_webp_model = gltf.Glb(no_webp.glb)
    assert no_webp_model.doc["images"][0]["mimeType"] in {"image/webp", "image/png"}
    with Image.open(io.BytesIO(no_webp_model.image(0))) as decoded:
        assert np.asarray(decoded.getchannel("A")).min() < 255

    # High-variance occlusion-only map is NOT stripped unhinted.
    occ_only_doc, occ_only_bin = gltf.split_glb(_make_textured_glb(mat_name="ao", albedo=noisy_albedo[:32, :32]))
    occ_only_doc["materials"][0]["pbrMetallicRoughness"].pop("baseColorTexture")
    occ_only_doc["materials"][0]["occlusionTexture"] = {"index": 0}
    occ_only_res = generalize_materials(gltf.join_glb(occ_only_doc, occ_only_bin))
    assert occ_only_res.report.stripped_materials == []

    # Extension texture references (KHR_materials_clearcoat) are preserved and remapped.
    ext_doc, ext_bin = gltf.split_glb(
        _make_textured_glb(
            mat_name="clearcoat_m",
            albedo=np.full((16, 16, 3), 180, dtype=np.uint8),
            normal=noisy_albedo[:16, :16],
        )
    )
    ext_doc["materials"][0].pop("normalTexture")
    ext_doc["materials"][0]["extensions"] = {"KHR_materials_clearcoat": {"clearcoatTexture": {"index": 1}}}
    ext_res = generalize_materials(gltf.join_glb(ext_doc, ext_bin))
    ext_out = gltf.split_glb(ext_res.glb)[0]
    assert len(ext_out["images"]) == 1
    assert ext_out["materials"][0]["extensions"]["KHR_materials_clearcoat"]["clearcoatTexture"]["index"] == 0
    assert "TEXCOORD_0" in ext_out["meshes"][0]["primitives"][0]["attributes"]


def test_4k_uniform_texture_does_not_overflow_float32() -> None:
    """Regression test: 4096x4096 (16.77M pixels) hits float32 precision limits; stats must use float64."""
    albedo_4k = np.full((4096, 4096, 3), [198, 197, 190], dtype=np.uint8)
    raw = _make_textured_glb(mat_name="cabinet_body", albedo=albedo_4k)
    res = generalize_materials(raw)
    assert res.report.now_plain is True
    bc = gltf.split_glb(res.glb)[0]["materials"][0]["pbrMetallicRoughness"]["baseColorFactor"]
    assert bc[0] == pytest.approx(0.5647, abs=0.005)
    assert bc[1] == pytest.approx(0.5583, abs=0.005)
    assert bc[2] == pytest.approx(0.5149, abs=0.005)


def test_pass2_reencodes_existing_webp_to_jpeg_and_clears_extension() -> None:
    rng = np.random.default_rng(7)
    noisy = rng.integers(0, 256, size=(128, 128, 3), dtype=np.uint8)
    raw = _make_textured_glb(mat_name="art", albedo=noisy)
    webp_res = compress_textures(raw, max_texture_size=64, texture_format="webp")
    webp_doc, _ = gltf.split_glb(webp_res.glb)
    assert "EXT_texture_webp" in webp_doc["extensionsRequired"]

    back_res = compress_textures(webp_res.glb, max_texture_size=32, texture_format="jpeg")
    back_doc, _ = gltf.split_glb(back_res.glb)
    assert back_doc["images"][0]["mimeType"] == "image/jpeg"
    assert "EXT_texture_webp" not in back_doc.get("extensionsUsed", [])
    assert "EXT_texture_webp" not in back_doc.get("extensionsRequired", [])


def _images(glb: bytes) -> list[tuple[str, bytes]]:
    doc, binary = gltf.split_glb(glb)
    views = [doc["bufferViews"][i["bufferView"]] for i in doc["images"]]
    parts = [binary[v["byteOffset"] : v["byteOffset"] + v["byteLength"]] for v in views]
    return [(i["mimeType"], part) for i, part in zip(doc["images"], parts, strict=True)]


def test_convert_puts_every_texture_in_the_format_asked_for() -> None:
    noisy = np.random.default_rng(3).integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
    raw = _make_textured_glb(albedo=noisy, normal=noisy, orm=np.full((8, 8, 3), 90, dtype=np.uint8))
    webp = compress_textures(raw, max_texture_size=64, convert=True, orm_variance_threshold=-1).glb
    assert [mime for mime, _ in _images(webp)] == ["image/webp"] * 3  # the even map is kept too
    # Twice changes nothing: a lossy picture is not encoded again.
    assert compress_textures(webp, max_texture_size=64, convert=True, orm_variance_threshold=-1).glb == webp

    png = compress_textures(
        webp, max_texture_size=64, texture_format="png", convert=True, orm_variance_threshold=-1
    ).glb
    assert [mime for mime, _ in _images(png)] == ["image/png"] * 3  # though each is larger
    assert all(part.startswith(b"\x89PNG") for _, part in _images(png))
    assert "EXT_texture_webp" not in gltf.split_glb(png)[0].get("extensionsRequired", [])
    with Image.open(io.BytesIO(_images(png)[1][1])) as normal:  # directions, not colours: exact all the way
        assert np.array_equal(np.asarray(normal.convert("RGB")), noisy)

    jpeg = compress_textures(webp, texture_format="jpeg", convert=True, orm_variance_threshold=-1).glb
    assert [mime for mime, _ in _images(jpeg)] == ["image/jpeg", "image/png", "image/png"]


def _with_albedo(picture: Image.Image, **save: Any) -> bytes:
    """A triangle painted with a picture saved as given."""
    buf = io.BytesIO()
    picture.save(buf, format="PNG", **save)
    doc, binary = gltf.split_glb(_make_textured_glb(albedo=np.zeros((4, 4, 3), dtype=np.uint8)))
    doc["images"][0]["bufferView"] = len(doc["bufferViews"])
    doc["bufferViews"].append({"buffer": 0, "byteOffset": len(binary), "byteLength": len(buf.getvalue())})
    doc["buffers"][0]["byteLength"] = len(binary) + len(buf.getvalue())
    return gltf.join_glb(doc, binary + buf.getvalue())


def test_a_palettes_transparency_and_a_deep_grey_survive() -> None:
    holed = Image.new("P", (16, 16), 0)
    holed.putpalette([255, 0, 0, 0, 255, 0])
    holed.paste(1, (0, 0, 8, 16))
    out = compress_textures(_with_albedo(holed, transparency=0), convert=True).glb
    with Image.open(io.BytesIO(_images(out)[0][1])) as img:
        assert img.convert("RGBA").getpixel((12, 8))[3] == 0  # type: ignore[index]
        assert img.convert("RGBA").getpixel((2, 8))[3] == 255  # type: ignore[index]

    deep = Image.fromarray(np.full((16, 16), 32896, dtype=np.uint16))
    out = compress_textures(_with_albedo(deep), convert=True).glb
    with Image.open(io.BytesIO(_images(out)[0][1])) as img:
        assert abs(img.convert("RGB").getpixel((8, 8))[0] - 128) <= 2  # type: ignore[index]

    half = np.full((16, 16), 32896, dtype=np.uint16)
    half[:, 8:] = 5
    out = compress_textures(_with_albedo(Image.fromarray(half), transparency=5), convert=True).glb
    with Image.open(io.BytesIO(_images(out)[0][1])) as img:
        assert img.convert("RGBA").getpixel((12, 8))[3] == 0  # type: ignore[index]
        assert img.convert("RGBA").getpixel((2, 8))[3] == 255  # type: ignore[index]


def _noisy_rgb(w: int, h: int, seed: int) -> np.ndarray[Any, Any]:
    return np.random.default_rng(seed).integers(0, 256, size=(h, w, 3), dtype=np.uint8)


def _quad_geometry(width: float, height: float, uv_scale: tuple[float, float] = (1.0, 1.0)) -> tuple[Any, Any, Any]:
    verts = np.array([[0.0, 0.0, 0.0], [width, 0.0, 0.0], [width, height, 0.0], [0.0, height, 0.0]], dtype=np.float32)
    su, sv = uv_scale
    uvs = np.array([[0.0, 0.0], [su, 0.0], [su, sv], [0.0, sv]], dtype=np.float32)
    idx = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint16)
    return verts, uvs, idx


def _box_geometry(width: float, height: float, depth: float, uv_area_total: float = 0.8) -> tuple[Any, Any, Any]:
    """Six-sided box whose faces share a single UV atlas covering `uv_area_total` of `[0,1]^2`."""
    hx, hy, hz = width * 0.5, height * 0.5, depth * 0.5
    faces_corners = [
        [[-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz]],
        [[hx, -hy, -hz], [-hx, -hy, -hz], [-hx, hy, -hz], [hx, hy, -hz]],
        [[-hx, -hy, -hz], [-hx, -hy, hz], [-hx, hy, hz], [-hx, hy, -hz]],
        [[hx, -hy, hz], [hx, -hy, -hz], [hx, hy, -hz], [hx, hy, hz]],
        [[-hx, hy, hz], [hx, hy, hz], [hx, hy, -hz], [-hx, hy, -hz]],
        [[-hx, -hy, -hz], [hx, -hy, -hz], [hx, -hy, hz], [-hx, -hy, hz]],
    ]
    verts_list: list[list[float]] = []
    uv_list: list[list[float]] = []
    idx_list: list[int] = []
    tile_w = 1.0 / 3.0
    tile_h = (uv_area_total / 6.0) / tile_w
    for fi, quad in enumerate(faces_corners):
        base = len(verts_list)
        verts_list.extend(quad)
        u0 = (fi % 3) * tile_w
        v0 = (fi // 3) * tile_h
        uv_list.extend([[u0, v0], [u0 + tile_w, v0], [u0 + tile_w, v0 + tile_h], [u0, v0 + tile_h]])
        idx_list.extend([base, base + 1, base + 2, base, base + 2, base + 3])
    return (
        np.array(verts_list, dtype=np.float32),
        np.array(uv_list, dtype=np.float32),
        np.array(idx_list, dtype=np.uint16),
    )


def _build_scene_glb(
    meshes_spec: list[dict[str, Any]],
    materials: list[dict[str, Any]],
    image_arrays: list[np.ndarray[Any, Any]],
    *,
    nodes: list[dict[str, Any]] | None = None,
    skins: list[dict[str, Any]] | None = None,
    root_nodes: list[int] | None = None,
) -> bytes:
    binary = bytearray()
    views: list[dict[str, Any]] = []
    accessors: list[dict[str, Any]] = []

    def push_raw(raw: bytes, target: int | None = None) -> int:
        binary.extend(b"\0" * (-len(binary) % 4))
        vi = len(views)
        entry: dict[str, Any] = {"buffer": 0, "byteOffset": len(binary), "byteLength": len(raw)}
        if target is not None:
            entry["target"] = target
        views.append(entry)
        binary.extend(raw)
        return vi

    def push_acc(arr: np.ndarray[Any, Any], acc_type: str, comp_type: int, target: int | None = None) -> int:
        vi = push_raw(arr.tobytes(), target)
        ai = len(accessors)
        acc: dict[str, Any] = {
            "bufferView": vi,
            "componentType": comp_type,
            "count": int(arr.shape[0]),
            "type": acc_type,
        }
        if acc_type == "VEC3" and comp_type == 5126:
            acc["min"] = [float(x) for x in arr.min(axis=0)]
            acc["max"] = [float(x) for x in arr.max(axis=0)]
        accessors.append(acc)
        return ai

    meshes: list[dict[str, Any]] = []
    for mspec in meshes_spec:
        prims: list[dict[str, Any]] = []
        for pspec in mspec["primitives"]:
            attrs: dict[str, int] = {"POSITION": push_acc(pspec["verts"], "VEC3", 5126, 34962)}
            for k, uv_arr in pspec.get("uvs", {}).items():
                attrs[k] = push_acc(uv_arr, "VEC2", 5126, 34962)
            if "joints" in pspec:
                attrs["JOINTS_0"] = push_acc(pspec["joints"], "VEC4", 5121, 34962)
                attrs["WEIGHTS_0"] = push_acc(pspec["weights"], "VEC4", 5126, 34962)
            prim: dict[str, Any] = {
                "attributes": attrs,
                "indices": push_acc(pspec["idx"], "SCALAR", 5123, 34963),
                "material": pspec["material"],
            }
            prims.append(prim)
        meshes.append({"name": mspec.get("name", "mesh"), "primitives": prims})

    images: list[dict[str, Any]] = []
    textures: list[dict[str, Any]] = []
    for i, arr in enumerate(image_arrays):
        vi = push_raw(_png_bytes(arr, mode="RGB"))
        images.append({"bufferView": vi, "mimeType": "image/png", "name": f"img_{i}"})
        textures.append({"source": i})

    if nodes is None:
        nodes = [{"name": f"node_{i}", "mesh": i} for i in range(len(meshes))]
    if root_nodes is None:
        root_nodes = list(range(len(nodes)))

    doc: dict[str, Any] = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": root_nodes}],
        "nodes": nodes,
        "meshes": meshes,
        "materials": materials,
        "textures": textures,
        "images": images,
        "accessors": accessors,
        "bufferViews": views,
        "buffers": [{"byteLength": len(binary)}],
    }
    if skins:
        doc["skins"] = skins
    return gltf.join_glb(doc, bytes(binary))


def _decoded_sizes(glb: bytes) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for _, raw in _images(glb):
        with Image.open(io.BytesIO(raw)) as img:
            out.append(img.size)
    return out


def test_unwrapped_area_book_box_vs_flat_quad_and_tiling() -> None:
    # A 0.24 m wrapped 6-sided book box (A_3d = 0.24*0.24*2 + 0.24*0.24*4? Make it book-like: 0.24 x 0.20 x 0.04,
    # scaled via 0.24 m box so A_3d ~ 0.297 m^2 -> span ~ 0.61 m -> 1024 px, NOT crushed to 512 px).
    bv, buv, bi = _box_geometry(0.24, 0.24, 0.20, uv_area_total=0.8)  # A_3d = 0.3072, A_uv = 0.8 -> span = 0.6197 m
    book_glb = _build_scene_glb(
        [{"primitives": [{"verts": bv, "uvs": {"TEXCOORD_0": buv}, "idx": bi, "material": 0}]}],
        [{"name": "book", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}],
        [_noisy_rgb(1536, 1536, 1)],
    )
    bdoc, bbin = gltf.split_glb(book_glb)
    bspan = image_world_spans(bdoc, bbin, physical_size_m=0.24)[0]
    assert bspan == pytest.approx((0.3072 / 0.8) ** 0.5, rel=1e-3)
    book_out = compress_textures(book_glb, max_texture_size=2048, physical_size_m=0.24)
    assert _decoded_sizes(book_out.glb) == [(1024, 1024)]

    # A 0.24 m flat single-sided quad has span = 0.24 m -> 512 px.
    qv, quv, qi = _quad_geometry(0.24, 0.24)
    flat_glb = _build_scene_glb(
        [{"primitives": [{"verts": qv, "uvs": {"TEXCOORD_0": quv}, "idx": qi, "material": 0}]}],
        [{"name": "badge", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}],
        [_noisy_rgb(1024, 1024, 2)],
    )
    flat_out = compress_textures(flat_glb, max_texture_size=2048, physical_size_m=0.24)
    assert _decoded_sizes(flat_out.glb) == [(512, 512)]

    # A 1.0 m quad tiled 5x5 via UVs has span = 0.20 m -> 512 px (not bloated to 2048 px).
    tv, tuv, ti = _quad_geometry(1.0, 1.0, uv_scale=(5.0, 5.0))
    tile_uv_glb = _build_scene_glb(
        [{"primitives": [{"verts": tv, "uvs": {"TEXCOORD_0": tuv}, "idx": ti, "material": 0}]}],
        [{"name": "fabric", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}],
        [_noisy_rgb(2048, 2048, 3)],
    )
    tdoc, tbin = gltf.split_glb(tile_uv_glb)
    assert image_world_spans(tdoc, tbin, physical_size_m=1.0)[0] == pytest.approx(0.20, rel=1e-3)
    assert _decoded_sizes(compress_textures(tile_uv_glb, max_texture_size=2048, physical_size_m=1.0).glb) == [
        (512, 512)
    ]

    # Same 1.0 m quad tiled 5x5 via KHR_texture_transform scale -> span = 0.20 m -> 512 px.
    kv, kuv, ki = _quad_geometry(1.0, 1.0)
    tile_khr_glb = _build_scene_glb(
        [{"primitives": [{"verts": kv, "uvs": {"TEXCOORD_0": kuv}, "idx": ki, "material": 0}]}],
        [
            {
                "name": "fabric_khr",
                "pbrMetallicRoughness": {
                    "baseColorTexture": {
                        "index": 0,
                        "extensions": {"KHR_texture_transform": {"scale": [5.0, 5.0]}},
                    }
                },
            }
        ],
        [_noisy_rgb(2048, 2048, 4)],
    )
    kdoc, kbin = gltf.split_glb(tile_khr_glb)
    assert image_world_spans(kdoc, kbin, physical_size_m=1.0)[0] == pytest.approx(0.20, rel=1e-3)
    assert _decoded_sizes(compress_textures(tile_khr_glb, max_texture_size=2048, physical_size_m=1.0).glb) == [
        (512, 512)
    ]


def test_unwrapped_area_khr_texcoord_dedup_orm_and_aspect_banner() -> None:
    # KHR_texture_transform texCoord=1 overrides TEXCOORD_0; packed ORM in both occlusion + metallicRoughness
    # is deduplicated so its area ratio equals the single binding's ratio.
    qv, uv0, qi = _quad_geometry(1.0, 1.0, uv_scale=(1.0, 1.0))
    _, uv1, _ = _quad_geometry(1.0, 1.0, uv_scale=(4.0, 4.0))
    glb = _build_scene_glb(
        [{"primitives": [{"verts": qv, "uvs": {"TEXCOORD_0": uv0, "TEXCOORD_1": uv1}, "idx": qi, "material": 0}]}],
        [
            {
                "name": "packed",
                "occlusionTexture": {"index": 0},
                "pbrMetallicRoughness": {
                    "metallicRoughnessTexture": {"index": 0},
                    "baseColorTexture": {
                        "index": 1,
                        "texCoord": 0,
                        "extensions": {"KHR_texture_transform": {"texCoord": 1}},
                    },
                },
            }
        ],
        [_noisy_rgb(256, 256, 5), _noisy_rgb(256, 256, 6)],
    )
    doc, binary = gltf.split_glb(glb)
    spans = image_world_spans(doc, binary, physical_size_m=1.0)
    assert spans[0] == pytest.approx(1.0, rel=1e-3)
    assert spans[1] == pytest.approx(0.25, rel=1e-3)

    # Non-square 2048x512 banner on a 2.0 m x 0.5 m wall keeps 2048x512 via sqrt(max/min) = 2.0 factor.
    wv, wuv, wi = _quad_geometry(2.0, 0.5)
    banner_glb = _build_scene_glb(
        [{"primitives": [{"verts": wv, "uvs": {"TEXCOORD_0": wuv}, "idx": wi, "material": 0}]}],
        [{"name": "banner", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}],
        [_noisy_rgb(2048, 512, 7)],
    )
    bdoc, bbin = gltf.split_glb(banner_glb)
    assert image_world_spans(bdoc, bbin, physical_size_m=2.0)[0] == pytest.approx(1.0, rel=1e-3)
    assert _decoded_sizes(compress_textures(banner_glb, max_texture_size=2048, physical_size_m=2.0).glb) == [
        (2048, 512)
    ]


def test_unwrapped_area_mixed_caps_budget_halving_and_min_texture_size() -> None:
    # One GLB containing a small flat 0.20 m badge (512 px) and a 0.24 m wrapped book atlas (1024 px).
    bv, buv, bi = _box_geometry(0.24, 0.24, 0.20, uv_area_total=0.8)
    qv, quv, qi = _quad_geometry(0.20, 0.20)
    mixed_glb = _build_scene_glb(
        [
            {"name": "book", "primitives": [{"verts": bv, "uvs": {"TEXCOORD_0": buv}, "idx": bi, "material": 0}]},
            {"name": "badge", "primitives": [{"verts": qv, "uvs": {"TEXCOORD_0": quv}, "idx": qi, "material": 1}]},
        ],
        [
            {"name": "book_mat", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}},
            {"name": "badge_mat", "pbrMetallicRoughness": {"baseColorTexture": {"index": 1}}},
        ],
        [_noisy_rgb(1024, 1024, 8), _noisy_rgb(1024, 1024, 9)],
    )
    unbounded = compress_textures(mixed_glb, max_texture_size=2048, physical_size_m=0.24)
    assert _decoded_sizes(unbounded.glb) == [(1024, 1024), (512, 512)]

    # A tight byte budget halves from 1024 -> 512, trimming the book atlas first while leaving the 512 badge alone.
    udoc, _ = gltf.split_glb(unbounded.glb)
    full_bytes = sum(udoc["bufferViews"][im["bufferView"]]["byteLength"] for im in udoc["images"])
    halved = compress_textures(
        mixed_glb,
        max_texture_size=2048,
        physical_size_m=0.24,
        max_texture_bytes=full_bytes - 1,
    )
    assert _decoded_sizes(halved.glb) == [(512, 512), (512, 512)]

    # Custom min_texture_size=64 allows halving down to 64x64.
    tiny = compress_textures(
        mixed_glb,
        max_texture_size=2048,
        min_texture_size=64,
        physical_size_m=0.24,
        max_texture_bytes=1,
    )
    assert _decoded_sizes(tiny.glb) == [(64, 64), (64, 64)]

    with pytest.raises(ValueError, match="min_texture_size must be at least 16"):
        compress_textures(mixed_glb, min_texture_size=8)

    # A 1536px source with max_texture_size=2048 retries at 1024px (not 768px) when over budget.
    big_glb = _build_scene_glb(
        [{"primitives": [{"verts": qv, "uvs": {"TEXCOORD_0": quv}, "idx": qi, "material": 0}]}],
        [{"name": "big", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}],
        [_noisy_rgb(1536, 1536, 14)],
    )
    at_1024 = compress_textures(big_glb, max_texture_size=1024, convert=True)
    b1024_doc, _ = gltf.split_glb(at_1024.glb)
    b1024_bytes = sum(b1024_doc["bufferViews"][im["bufferView"]]["byteLength"] for im in b1024_doc["images"])
    retried = compress_textures(big_glb, max_texture_size=2048, max_texture_bytes=b1024_bytes + 1, convert=True)
    assert _decoded_sizes(retried.glb) == [(1024, 1024)]

    # An unreferenced embedded PNG is pruned before budget acceptance even when the referenced WebP is kept as-is.
    ref_doc, ref_bin = gltf.split_glb(at_1024.glb)
    extra_png = _png_bytes(_noisy_rgb(256, 256, 15), mode="RGB")
    ref_bin_ext = bytearray(ref_bin)
    ref_bin_ext.extend(b"\0" * (-len(ref_bin_ext) % 4))
    extra_bv = len(ref_doc["bufferViews"])
    ref_doc["bufferViews"].append({"buffer": 0, "byteOffset": len(ref_bin_ext), "byteLength": len(extra_png)})
    ref_bin_ext.extend(extra_png)
    ref_doc["images"].append({"bufferView": extra_bv, "mimeType": "image/png", "name": "unused"})
    ref_doc["buffers"][0]["byteLength"] = len(ref_bin_ext)
    with_unused = gltf.join_glb(ref_doc, bytes(ref_bin_ext))
    pruned = compress_textures(with_unused, max_texture_size=1024, max_texture_bytes=b1024_bytes + 1, convert=True)
    pdoc, _ = gltf.split_glb(pruned.glb)
    assert len(pdoc["images"]) == 1
    assert _images(pruned.glb) == _images(at_1024.glb)
    assert sum(pdoc["bufferViews"][im["bufferView"]]["byteLength"] for im in pdoc["images"]) <= b1024_bytes + 1

    # Dual-source texture (core PNG fallback + EXT_texture_webp) keeps its fallback and stays optional.
    dual_doc, dual_bin = gltf.split_glb(at_1024.glb)
    fb_png = _png_bytes(_noisy_rgb(64, 64, 16), mode="RGB")
    dual_bin_ext = bytearray(dual_bin)
    dual_bin_ext.extend(b"\0" * (-len(dual_bin_ext) % 4))
    fb_bv = len(dual_doc["bufferViews"])
    dual_doc["bufferViews"].append({"buffer": 0, "byteOffset": len(dual_bin_ext), "byteLength": len(fb_png)})
    dual_bin_ext.extend(fb_png)
    dual_doc["images"].append({"bufferView": fb_bv, "mimeType": "image/png", "name": "fallback_png"})
    dual_doc["textures"][0]["source"] = 1
    dual_doc.pop("extensionsRequired", None)
    dual_doc["buffers"][0]["byteLength"] = len(dual_bin_ext)
    dual_glb = gltf.join_glb(dual_doc, bytes(dual_bin_ext))
    dual_out = compress_textures(
        dual_glb, max_texture_size=1024, max_texture_bytes=b1024_bytes + len(fb_png) + 1000, convert=True
    )
    dual_out_doc, _ = gltf.split_glb(dual_out.glb)
    assert len(dual_out_doc["images"]) == 2
    assert dual_out_doc["textures"][0]["source"] == 1
    assert "EXT_texture_webp" not in dual_out_doc.get("extensionsRequired", [])

    # Optional primitive extension buffer views (e.g. KHR_draco_mesh_compression) keep their dedicated payload bytes
    # intact even when a tight byte budget forces a resize retry.
    draco_payload = b"DRACO_SENTINEL_PAYLOAD_BYTES"
    draco_doc, draco_bin = gltf.split_glb(with_unused)
    draco_bin_ext = bytearray(draco_bin)
    draco_bin_ext.extend(b"\0" * (-len(draco_bin_ext) % 4))
    draco_bv = len(draco_doc["bufferViews"])
    draco_doc["bufferViews"].append({"buffer": 0, "byteOffset": len(draco_bin_ext), "byteLength": len(draco_payload)})
    draco_bin_ext.extend(draco_payload)
    draco_doc["buffers"][0]["byteLength"] = len(draco_bin_ext)
    draco_doc["meshes"][0]["primitives"][0]["extensions"] = {
        "KHR_draco_mesh_compression": {"bufferView": draco_bv, "attributes": {"POSITION": 0}}
    }
    draco_glb = gltf.join_glb(draco_doc, bytes(draco_bin_ext))
    draco_out = compress_textures(draco_glb, max_texture_size=1024, max_texture_bytes=b1024_bytes // 2, convert=True)
    dout_doc, dout_bin = gltf.split_glb(draco_out.glb)
    out_draco_bv = dout_doc["meshes"][0]["primitives"][0]["extensions"]["KHR_draco_mesh_compression"]["bufferView"]
    out_view = dout_doc["bufferViews"][out_draco_bv]
    out_start = out_view.get("byteOffset", 0)
    assert out_draco_bv == draco_bv
    assert dout_bin[out_start : out_start + out_view["byteLength"]] == draco_payload
    assert max(_decoded_sizes(draco_out.glb)[0]) < 1024
    assert len(dout_doc["images"]) == 2

    # Format change (WebP -> PNG) on the extension-preserving path updates source and removes EXT_texture_webp.
    draco_png = compress_textures(draco_glb, max_texture_size=512, texture_format="png", convert=True)
    dpng_doc, dpng_bin = gltf.split_glb(draco_png.glb)
    dpng_view = dpng_doc["bufferViews"][
        dpng_doc["meshes"][0]["primitives"][0]["extensions"]["KHR_draco_mesh_compression"]["bufferView"]
    ]
    dpng_start = dpng_view.get("byteOffset", 0)
    assert dpng_bin[dpng_start : dpng_start + dpng_view["byteLength"]] == draco_payload
    assert dpng_doc["images"][0]["mimeType"] == "image/png"
    assert dpng_doc["textures"][0]["source"] == 0
    assert "EXT_texture_webp" not in dpng_doc["textures"][0].get("extensions", {})
    assert "EXT_texture_webp" not in dpng_doc.get("extensionsRequired", [])

    # Shared PNG used both directly and as fallback for an in-cap WebP drops core `source` when converted to WebP.
    shared_doc, shared_bin = gltf.split_glb(draco_glb)
    fb_png_bytes = _png_bytes(_noisy_rgb(64, 64, 17), mode="RGB")
    shared_bin_ext = bytearray(shared_bin)
    shared_bin_ext.extend(b"\0" * (-len(shared_bin_ext) % 4))
    shared_bv = len(shared_doc["bufferViews"])
    shared_doc["bufferViews"].append({"buffer": 0, "byteOffset": len(shared_bin_ext), "byteLength": len(fb_png_bytes)})
    shared_bin_ext.extend(fb_png_bytes)
    shared_img_idx = len(shared_doc["images"])
    shared_doc["images"].append({"bufferView": shared_bv, "mimeType": "image/png", "name": "shared_fb"})
    shared_doc["textures"][0]["source"] = shared_img_idx
    shared_doc["textures"].append({"source": shared_img_idx})
    shared_doc["materials"].append({"name": "direct_png", "pbrMetallicRoughness": {"baseColorTexture": {"index": 1}}})
    shared_doc["meshes"][0]["primitives"].append(
        {
            "attributes": shared_doc["meshes"][0]["primitives"][0]["attributes"],
            "indices": shared_doc["meshes"][0]["primitives"][0]["indices"],
            "material": 1,
        }
    )
    shared_doc["buffers"][0]["byteLength"] = len(shared_bin_ext)
    shared_out = compress_textures(
        gltf.join_glb(shared_doc, bytes(shared_bin_ext)), max_texture_size=1024, convert=True
    )
    sout_doc, _ = gltf.split_glb(shared_out.glb)
    assert sout_doc["images"][shared_img_idx]["mimeType"] == "image/webp"
    assert "source" not in sout_doc["textures"][0]
    assert sout_doc["textures"][0]["extensions"]["EXT_texture_webp"]["source"] == 0
    assert "source" not in sout_doc["textures"][1]
    assert sout_doc["textures"][1]["extensions"]["EXT_texture_webp"]["source"] == shared_img_idx
    assert "EXT_texture_webp" in sout_doc["extensionsRequired"]

    # Two distinct image records sharing one bufferView reuse that slot once when both are converted to WebP.
    sv_doc, sv_bin = gltf.split_glb(draco_glb)
    sv_png = _png_bytes(_noisy_rgb(64, 64, 18), mode="RGB")
    sv_bin_ext = bytearray(sv_bin)
    sv_bin_ext.extend(b"\0" * (-len(sv_bin_ext) % 4))
    sv_bv = len(sv_doc["bufferViews"])
    sv_doc["bufferViews"].append({"buffer": 0, "byteOffset": len(sv_bin_ext), "byteLength": len(sv_png)})
    sv_bin_ext.extend(sv_png)
    sv_i0 = len(sv_doc["images"])
    sv_doc["images"].append({"bufferView": sv_bv, "mimeType": "image/png", "name": "shared_view_0"})
    sv_doc["images"].append({"bufferView": sv_bv, "mimeType": "image/png", "name": "shared_view_1"})
    sv_doc["textures"].extend([{"source": sv_i0}, {"source": sv_i0 + 1}])
    sv_doc["materials"].extend(
        [
            {"name": "sv_m0", "pbrMetallicRoughness": {"baseColorTexture": {"index": 1}}},
            {"name": "sv_m1", "pbrMetallicRoughness": {"baseColorTexture": {"index": 2}}},
        ]
    )
    sv_doc["meshes"][0]["primitives"].extend(
        [
            {
                "attributes": sv_doc["meshes"][0]["primitives"][0]["attributes"],
                "indices": sv_doc["meshes"][0]["primitives"][0]["indices"],
                "material": 1,
            },
            {
                "attributes": sv_doc["meshes"][0]["primitives"][0]["attributes"],
                "indices": sv_doc["meshes"][0]["primitives"][0]["indices"],
                "material": 2,
            },
        ]
    )
    sv_doc["buffers"][0]["byteLength"] = len(sv_bin_ext)
    sv_out = compress_textures(gltf.join_glb(sv_doc, bytes(sv_bin_ext)), max_texture_size=1024, convert=True)
    sv_out_doc, sv_out_bin = gltf.split_glb(sv_out.glb)
    assert sv_out_doc["images"][sv_i0]["bufferView"] == sv_bv
    assert sv_out_doc["images"][sv_i0 + 1]["bufferView"] != sv_bv
    reused_view = sv_out_doc["bufferViews"][sv_bv]
    reused_bytes = sv_out_bin[reused_view["byteOffset"] : reused_view["byteOffset"] + reused_view["byteLength"]]
    assert reused_bytes != sv_png
    assert reused_bytes.startswith(b"RIFF")
    assert reused_bytes[8:12] == b"WEBP"


def test_unwrapped_area_fallbacks_none_size_transforms_and_skinning() -> None:
    # Missing UVs and degenerate zero-area UVs fall back to texture_tier_for_size(physical_size_m).
    qv, _, qi = _quad_geometry(0.20, 0.20)
    zero_uv = np.zeros((4, 2), dtype=np.float32)
    fallback_glb = _build_scene_glb(
        [
            {"name": "no_uv", "primitives": [{"verts": qv, "idx": qi, "material": 0}]},
            {
                "name": "zero_uv",
                "primitives": [{"verts": qv, "uvs": {"TEXCOORD_0": zero_uv}, "idx": qi, "material": 1}],
            },
        ],
        [
            {"name": "m0", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}},
            {"name": "m1", "pbrMetallicRoughness": {"baseColorTexture": {"index": 1}}},
        ],
        [_noisy_rgb(1024, 1024, 10), _noisy_rgb(1024, 1024, 11)],
    )
    fdoc, fbin = gltf.split_glb(fallback_glb)
    assert image_world_spans(fdoc, fbin, physical_size_m=0.20) == {}
    assert _decoded_sizes(compress_textures(fallback_glb, max_texture_size=2048, physical_size_m=0.20).glb) == [
        (512, 512),
        (512, 512),
    ]
    # physical_size_m=None ignores raw mesh units and keeps max_texture_size.
    assert _decoded_sizes(compress_textures(fallback_glb, max_texture_size=1024, physical_size_m=None).glb) == [
        (1024, 1024),
        (1024, 1024),
    ]
    for bad in (0.0, -1.0, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="positive and finite"):
            image_world_spans(fdoc, fbin, physical_size_m=bad)

    # Scaled node hierarchy: 1x1 quad scaled by 2x gives span = 2.0 m when physical_size_m is omitted.
    sv, suv, si = _quad_geometry(1.0, 1.0)
    scaled_glb = _build_scene_glb(
        [{"primitives": [{"verts": sv, "uvs": {"TEXCOORD_0": suv}, "idx": si, "material": 0}]}],
        [{"name": "scaled", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}],
        [_noisy_rgb(128, 128, 12)],
        nodes=[{"name": "parent", "scale": [2.0, 2.0, 2.0], "children": [1]}, {"name": "child", "mesh": 0}],
        root_nodes=[0],
    )
    sdoc, sbin = gltf.split_glb(scaled_glb)
    assert image_world_spans(sdoc, sbin)[0] == pytest.approx(2.0, rel=1e-3)

    # Skinned mesh: joint scale of 3x enlarges world span from 1.0 m to 3.0 m even though mesh node scale is 1x.
    joints = np.zeros((4, 4), dtype=np.uint8)
    weights = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (4, 1))
    skinned_glb = _build_scene_glb(
        [
            {
                "primitives": [
                    {
                        "verts": sv,
                        "uvs": {"TEXCOORD_0": suv},
                        "joints": joints,
                        "weights": weights,
                        "idx": si,
                        "material": 0,
                    }
                ]
            }
        ],
        [{"name": "skinned", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}],
        [_noisy_rgb(128, 128, 13)],
        nodes=[{"name": "joint0", "scale": [3.0, 3.0, 3.0]}, {"name": "skin_mesh", "mesh": 0, "skin": 0}],
        skins=[{"joints": [0]}],
        root_nodes=[0, 1],
    )
    kdoc, kbin = gltf.split_glb(skinned_glb)
    assert image_world_spans(kdoc, kbin)[0] == pytest.approx(3.0, rel=1e-3)
