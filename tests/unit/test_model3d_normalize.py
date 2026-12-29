"""Unit tests for Pass 1 material generalization and Pass 2 texture compression (`model3d.normalize`)."""

from __future__ import annotations

import io
from typing import Any

import numpy as np
import pytest
from PIL import Image

from strata_python.model3d import detail, gltf
from strata_python.model3d.normalize import (
    compress_textures,
    generalize_materials,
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
    assert texture_tier_for_size(None, 512) == 512
    assert texture_tier_for_size(0.16, 1024) == 128
    assert texture_tier_for_size(0.8, 1024) == 256
    assert texture_tier_for_size(2.5, 1024) == 512
    assert texture_tier_for_size(8.0, 1024) == 1024
    assert texture_tier_for_size(8.0, 256) == 256
    with pytest.raises(ValueError, match="at least 16"):
        texture_tier_for_size(1.0, 8)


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


def test_pass2_compresses_bespoke_textures_and_collapses_flat_orm() -> None:
    rng = np.random.default_rng(42)
    noisy_albedo = rng.integers(0, 256, size=(512, 512, 3), dtype=np.uint8)
    bumpy_normal = rng.integers(40, 220, size=(512, 512, 3), dtype=np.uint8)
    flat_orm = np.full((512, 512, 3), [255, 200, 10], dtype=np.uint8)
    raw = _make_textured_glb(mat_name="label", albedo=noisy_albedo, normal=bumpy_normal, orm=flat_orm)

    res = normalize_glb(raw, generalize=True, max_texture_size=512, physical_size_m=0.18)
    assert res.report.stripped_materials == []  # bespoke artwork is preserved, not stripped
    assert res.report.collapsed_orm == ["label"]
    assert res.report.now_plain is False
    assert len(res.report.resized_textures) == 2
    assert res.report.bytes_after < res.report.bytes_before

    out_doc, _ = gltf.split_glb(res.glb)
    mimes = {img["mimeType"] for img in out_doc["images"]}
    assert mimes == {"image/jpeg", "image/png"}  # opaque albedo -> JPEG, normal -> PNG
    for entry in res.report.resized_textures:
        assert "128x128" in entry

    # Alpha-channel bespoke albedo stays PNG.
    alpha_arr = np.dstack([noisy_albedo[:256, :256], np.full((256, 256), 120, dtype=np.uint8)])
    alpha_raw = _make_textured_glb(mat_name="decal", albedo=alpha_arr, albedo_mode="RGBA")
    alpha_res = compress_textures(alpha_raw, max_texture_size=128)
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

    # Alpha value 252 (< 255) stays PNG in Pass 2 (never JPEG-discarded).
    near_opaque = np.full((32, 32, 4), 255, dtype=np.uint8)
    near_opaque[0, 0, 3] = 252
    no_res = compress_textures(
        _make_textured_glb(mat_name="soft", albedo=near_opaque, albedo_mode="RGBA"), max_texture_size=32
    )
    assert gltf.split_glb(no_res.glb)[0]["images"][0]["mimeType"] == "image/png"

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
