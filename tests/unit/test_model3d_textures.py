import numpy as np
import pytest

from strata_python.model3d import gltf, still, textures
from strata_python.model3d.builder import MaterialSpec, SceneBuilder


def test_tileable_noise_and_voronoi_wrap_seamlessly() -> None:
    rng = np.random.default_rng(7)
    n = textures.tileable_value_noise(64, 4, 4, rng)
    assert n.shape == (64, 64)
    assert float(n.min()) >= 0.0
    assert float(n.max()) <= 1.0
    # Wrap-around edge difference is smooth (comparable to interior neighbor difference).
    interior_dx = float(np.abs(n[:, 1:] - n[:, :-1]).mean())
    edge_dx = float(np.abs(n[:, 0] - n[:, -1]).mean())
    assert edge_dx < interior_dx * 3.0 + 0.05

    fbm = textures.tileable_fbm(64, 4, octaves=3, rng=np.random.default_rng(11))
    assert fbm.shape == (64, 64)
    ridged = textures.tileable_ridged(64, 4, octaves=3, rng=np.random.default_rng(12))
    assert ridged.shape == (64, 64)
    cid, f1, edge = textures.tileable_voronoi(64, 4, 4, rng=np.random.default_rng(13))
    assert cid.shape == (64, 64)
    assert float(f1.min()) >= 0.0
    assert float(edge.min()) >= 0.0


def test_all_procedural_materials_generate_valid_deterministic_pbr_maps() -> None:
    names = textures.list_procedural_materials()
    assert len(names) >= 34
    for name in names:
        m1 = textures.generate_pbr(name, size=64, seed=5, wear=0.35)
        m2 = textures.generate_pbr(name, size=64, seed=5, wear=0.35)
        assert np.array_equal(m1.albedo, m2.albedo), name
        assert np.array_equal(m1.normal, m2.normal), name
        assert np.array_equal(m1.roughness, m2.roughness), name
        assert np.array_equal(m1.metallic, m2.metallic), name
        assert np.array_equal(m1.ao, m2.ao), name
        assert m1.albedo.shape == (64, 64, 3)
        assert m1.normal.shape == (64, 64, 3)
        assert m1.roughness.shape == (64, 64)
        assert m1.metallic.shape == (64, 64)
        assert m1.ao.shape == (64, 64)
        assert m1.albedo_image().size == (64, 64)
        assert m1.normal_image().size == (64, 64)
        assert m1.roughness_image().size == (64, 64)
        assert m1.metallic_image().size == (64, 64)
        assert m1.ao_image().size == (64, 64)
        assert m1.metallic_roughness_image().size == (64, 64)

    # Overrides for colour, roughness, metallic work cleanly.
    custom = textures.generate_pbr("copper", size=64, colour="#c4734a", roughness=0.4, metallic=0.8, wear=0.8, seed=9)
    assert float(custom.metallic.mean()) == pytest.approx(0.8 * 255.0, abs=1.5)
    assert float(custom.roughness.mean()) == pytest.approx(0.4 * 255.0, abs=15.0)

    with pytest.raises(ValueError, match="Unknown procedural material"):
        textures.generate_pbr("unobtainium", size=64)
    with pytest.raises(ValueError, match=r"16\.\.2048"):
        textures.generate_pbr("brick", size=8)


def test_apply_pbr_textures_and_swatch_glb_render_cleanly() -> None:
    brick = textures.generate_pbr("brick", size=64, seed=3)
    iron = textures.generate_pbr("cast_iron", size=64, seed=4)

    sc = SceneBuilder()
    sc.define_material(MaterialSpec("brick", "#a4503a", roughness=0.9))
    sc.define_material(MaterialSpec("iron", "#2c2e33", metallic=0.9, roughness=0.4))
    n = sc.add_node("wall")
    sc.mesh(n, "brick").add_box((0.0, 0.5, 0.0), (2.0, 1.0, 0.3))
    sc.mesh(n, "iron").add_cylinder((1.2, 0.5, 0.0), 0.1, 0.1, 1.0, segments=8)
    raw = sc.to_glb()

    # Empty map / unmatched material return input unchanged.
    assert textures.apply_pbr_textures(raw, {}) == raw
    assert textures.apply_pbr_textures(raw, {"nonexistent": brick}) == raw

    baked = textures.apply_pbr_textures(raw, {"brick": brick, "iron": iron}, albedo_format="png")
    parsed = gltf.Glb(baked)
    mat_by_name = {m["name"]: m for m in parsed.doc["materials"]}
    assert "baseColorTexture" in mat_by_name["brick"]["pbrMetallicRoughness"]
    assert "metallicRoughnessTexture" in mat_by_name["brick"]["pbrMetallicRoughness"]
    assert "normalTexture" in mat_by_name["brick"]
    assert "occlusionTexture" in mat_by_name["brick"]
    assert mat_by_name["brick"]["pbrMetallicRoughness"]["metallicFactor"] == 1.0
    assert mat_by_name["brick"]["pbrMetallicRoughness"]["roughnessFactor"] == 1.0

    # Auto-UV fallback on a UV-less primitive works cleanly.
    doc, raw_bin = gltf.split_glb(raw)
    del doc["meshes"][0]["primitives"][0]["attributes"]["TEXCOORD_0"]
    uvless = gltf.join_glb(doc, raw_bin)
    fixed = textures.apply_pbr_textures(uvless, {"brick": brick})
    fdoc, _ = gltf.split_glb(fixed)
    assert "TEXCOORD_0" in fdoc["meshes"][0]["primitives"][0]["attributes"]

    swatch_s = textures.render_material_swatch_glb(brick, shape="sphere")
    swatch_c = textures.render_material_swatch_glb(iron, shape="cube")
    png_s = still.draw(gltf.Glb(swatch_s), size=64, look="standard")
    png_c = still.draw(gltf.Glb(swatch_c), size=64, look="standard")
    assert png_s[:8] == b"\x89PNG\r\n\x1a\n"
    assert png_c[:8] == b"\x89PNG\r\n\x1a\n"
