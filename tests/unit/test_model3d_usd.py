"""Unit tests for OpenUSD adapters, coordinate transforms, hollow drawers, and stage validation (`model3d.usd`)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdSemantics

from strata_python.model3d import detail, gltf, still
from strata_python.model3d.usd import (
    SIMREADY_IGNORE_PATTERNS,
    CoordinateFrame,
    WorldStageBuilding,
    find_simready_root_usd,
    from_canonical_axis,
    from_canonical_pos,
    glb_to_usd,
    hollow_drawer_boxes,
    ingest_usd_hero,
    pack_minimal_glb_box,
    slice_world_stage,
    to_canonical_axis,
    to_canonical_pos,
    to_engine_axis,
    to_engine_hinge_limits,
    to_engine_pos,
    to_engine_yaw_deg,
    usd_to_glb,
    validate_stage,
    write_world_stage,
)


def test_coordinate_frame_conversions_and_hollow_drawer_boxes() -> None:
    z_up_cm = CoordinateFrame(up_axis="Z", handedness="right", meters_per_unit=0.01)
    assert to_canonical_pos((100.0, 200.0, 300.0), z_up_cm) == pytest.approx((1.0, 3.0, -2.0))
    assert from_canonical_pos((1.0, 3.0, -2.0), z_up_cm) == pytest.approx((100.0, 200.0, 300.0))
    assert to_canonical_axis((1.0, 0.0, 0.0), z_up_cm) == (1.0, 0.0, 0.0)
    assert to_canonical_axis((0.0, 1.0, 0.0), z_up_cm) == (0.0, 0.0, -1.0)
    assert to_canonical_axis((0.0, 0.0, 1.0), z_up_cm) == (0.0, 1.0, 0.0)

    lh_y = CoordinateFrame(up_axis="Y", handedness="left", meters_per_unit=1.0)
    assert to_canonical_pos((2.0, 3.0, 4.0), lh_y) == (-2.0, 3.0, 4.0)
    assert from_canonical_pos((2.0, 3.0, 4.0), lh_y) == (-2.0, 3.0, 4.0)
    assert to_engine_pos((2.0, 3.0, 4.0)) == (-2.0, 3.0, 4.0)
    assert to_engine_axis((1.0, 0.0, 1.0)) == (-1.0, 0.0, 1.0)
    assert to_engine_yaw_deg(45.0) == -45.0
    assert to_engine_hinge_limits(-10.0, 90.0) == (-90.0, 10.0)

    boxes, vol = hollow_drawer_boxes(0.8, 0.2, 0.5, wall_thickness_m=0.02)
    assert len(boxes) == 5
    assert {b.id for b in boxes} == {"bottom", "left", "right", "back", "front"}
    assert vol.size == pytest.approx((0.76, 0.18, 0.46))
    assert vol.contains((0.0, 0.1, 0.0))
    assert not vol.contains((0.45, 0.1, 0.0))
    with pytest.raises(ValueError, match="positive"):
        hollow_drawer_boxes(0.0, 0.2, 0.5)


def test_glb_usd_roundtrip_and_instanceable_traversal(tmp_path: Path) -> None:
    src_glb = pack_minimal_glb_box(width=0.8, height=0.2, depth=0.5, color=(0.5, 0.6, 0.7, 1.0), name="drawer")
    usd_file = tmp_path / "assets" / "fork.usda"
    glb_to_usd(
        src_glb,
        usd_file,
        concept_id="urn:strata:concept:fork",
        instance_id="urn:strata:instance:fork-1",
        material_semantics={"drawer_mat": "steel"},
        frame=CoordinateFrame(up_axis="Y", meters_per_unit=1.0),
    )

    report = validate_stage(usd_file)
    assert report.ok, report.issues
    assert report.up_axis == "Y"
    assert report.meters_per_unit == pytest.approx(1.0)

    converted = usd_to_glb(usd_file)
    doc, _ = gltf.split_glb(converted.glb)
    assert len(doc["meshes"]) == 1
    assert any(i.concept_id == "urn:strata:concept:fork" for i in converted.bindings.instances)
    assert any(i.instance_id == "urn:strata:instance:fork-1" for i in converted.bindings.instances)
    assert any("steel" in tags for tags in converted.bindings.material_semantics.values())

    # Build a Z-up articulated drawer scene with an instanceable prototype and SDF collider.
    scene_path = tmp_path / "cabinet.usda"
    stage = Usd.Stage.CreateNew(str(scene_path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/Cabinet")
    stage.SetDefaultPrim(root.GetPrim())

    inst = UsdGeom.Xform.Define(stage, "/Cabinet/ForkCopy")
    inst.GetPrim().GetReferences().AddReference("./assets/fork.usda")
    inst.GetPrim().SetInstanceable(True)
    inst.GetPrim().CreateAttribute("strata:instanceId", Sdf.ValueTypeNames.String).Set(
        "urn:strata:instance:fork-copy-1"
    )

    drawer = UsdGeom.Mesh.Define(stage, "/Cabinet/drawer_01")
    drawer.CreatePointsAttr(
        [Gf.Vec3f(-0.4, -0.25, 0.0), Gf.Vec3f(0.4, -0.25, 0.0), Gf.Vec3f(0.4, 0.25, 0.2), Gf.Vec3f(-0.4, 0.25, 0.2)]
    )
    drawer.CreateFaceVertexCountsAttr([4])
    drawer.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    drawer.GetPrim().CreateAttribute("physics:approximation", Sdf.ValueTypeNames.Token).Set("sdf")
    drawer.GetPrim().CreateAttribute("strata:instanceId", Sdf.ValueTypeNames.String).Set(
        "urn:strata:instance:drawer-01"
    )
    sem = UsdSemantics.LabelsAPI.Apply(drawer.GetPrim(), "strata")
    sem.CreateLabelsAttr().Set(["urn:strata:concept:drawer"])

    pj = UsdPhysics.PrismaticJoint.Define(stage, "/Cabinet/joint_drawer_01")
    pj.CreateAxisAttr("Y")
    pj.CreateLowerLimitAttr(0.0)
    pj.CreateUpperLimitAttr(0.35)
    rj = UsdPhysics.RevoluteJoint.Define(stage, "/Cabinet/joint_door_01")
    rj.CreateAxisAttr("Z")
    rj.CreateLowerLimitAttr(-90.0)
    rj.CreateUpperLimitAttr(0.0)
    stage.GetRootLayer().Save()

    val = validate_stage(scene_path)
    assert val.ok, val.issues
    assert val.instance_count == 1

    conv_cab = usd_to_glb(scene_path)
    # Z-up +Y slide axis converts to canonical RH Y-up -Z; +Z hinge axis converts to +Y.
    pjoint = next(j for j in conv_cab.bindings.joints if j.kind == "prismatic")
    rjoint = next(j for j in conv_cab.bindings.joints if j.kind == "revolute")
    assert pjoint.axis == (0.0, 0.0, -1.0)
    assert pjoint.upper_limit == pytest.approx(0.35)
    assert rjoint.axis == (0.0, 1.0, 0.0)
    assert (rjoint.lower_limit, rjoint.upper_limit) == pytest.approx((-90.0, 0.0))
    drawer_bind = next(i for i in conv_cab.bindings.instances if len(i.colliders) == 5)
    assert drawer_bind.usable_volume is not None


def test_validate_stage_rejects_absolute_paths_and_duplicate_ids(tmp_path: Path) -> None:
    bad_path = tmp_path / "bad.usda"
    stage = Usd.Stage.CreateNew(str(bad_path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    a = UsdGeom.Xform.Define(stage, "/World/A")
    a.GetPrim().CreateAttribute("strata:instanceId", Sdf.ValueTypeNames.String).Set("dup-1")
    a.GetPrim().GetReferences().AddReference("https://example.invalid/chair.usd")
    b = UsdGeom.Xform.Define(stage, "/World/B")
    b.GetPrim().CreateAttribute("strata:instanceId", Sdf.ValueTypeNames.String).Set("dup-1")
    b.GetPrim().GetPayloads().AddPayload("./missing.usda")
    stage.GetRootLayer().Save()

    report = validate_stage(bad_path)
    assert not report.ok
    codes = {issue.code for issue in report.issues}
    assert {"absolute_path", "missing_asset", "duplicate_instance_id"} <= codes


def test_write_and_slice_world_stage(tmp_path: Path) -> None:
    glb = pack_minimal_glb_box()
    bldg_usd = tmp_path / "assets" / "house.usda"
    payload_usd = tmp_path / "payloads" / "h42_interior.usda"
    glb_to_usd(glb, bldg_usd, concept_id="urn:strata:concept:house")
    glb_to_usd(glb, payload_usd, concept_id="urn:strata:concept:interior")

    stage_path = tmp_path / "world.usda"
    write_world_stage(
        stage_path,
        buildings=[
            WorldStageBuilding(
                building_id="house_42",
                instance_id="urn:strata:instance:bldg-house-42",
                concept_id="urn:strata:concept:house",
                position=(-16.0, 0.0, -12.0),
                asset_rel_path="./assets/house.usda",
                payload_rel_path="./payloads/h42_interior.usda",
            ),
            WorldStageBuilding(
                building_id="house_43",
                instance_id="urn:strata:instance:bldg-house-43",
                concept_id="urn:strata:concept:house",
                position=(-9.6, 0.0, -12.0),
                asset_rel_path="./assets/house.usda",
            ),
        ],
    )
    assert validate_stage(stage_path).ok

    sliced = slice_world_stage(stage_path, building_ids=["house_42"])
    assert sliced.building_ids == ["house_42"]
    assert sliced.asset_refs == ["./assets/house.usda", "./payloads/h42_interior.usda"]
    assert [i.instance_id for i in sliced.instances] == ["urn:strata:instance:bldg-house-42"]

    # Slice all buildings (building_ids=None) and verify asset-path validation on attributes + overwrite behavior.
    all_sliced = slice_world_stage(stage_path)
    assert all_sliced.building_ids == ["house_42", "house_43"]

    glb_to_usd(glb, bldg_usd, concept_id="urn:strata:concept:house", frame=CoordinateFrame(up_axis="Z"))
    assert validate_stage(bldg_usd).up_axis == "Z"

    # Non-existent stage errors cleanly; invalid upAxis/units & asset attribute absolute path are flagged.
    attr_bad = tmp_path / "attr_bad.usda"
    st = Usd.Stage.CreateNew(str(attr_bad))
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    xf = UsdGeom.Xform.Define(st, "/Root/X")
    xf.GetPrim().CreateAttribute("inputs:file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath("/abs/secret.png"))
    st.GetRootLayer().Save()
    rep = validate_stage(attr_bad)
    assert not rep.ok
    assert any(i.code == "absolute_path" for i in rep.issues)

    # Round-trip a mesh with no materials and normals present, plus an existing file overwrite.
    bare_path = tmp_path / "bare.usda"
    st2 = Usd.Stage.CreateNew(str(bare_path))
    UsdGeom.SetStageUpAxis(st2, UsdGeom.Tokens.y)
    UsdGeom.SetStageMetersPerUnit(st2, 1.0)
    m = UsdGeom.Mesh.Define(st2, "/Root/Plain")
    m.CreatePointsAttr([Gf.Vec3f(0.0, 0.0, 0.0), Gf.Vec3f(1.0, 0.0, 0.0), Gf.Vec3f(0.0, 1.0, 0.0)])
    m.CreateFaceVertexCountsAttr([3])
    m.CreateFaceVertexIndicesAttr([0, 1, 2])
    m.CreateNormalsAttr([Gf.Vec3f(0.0, 0.0, 1.0)] * 3)
    st2.GetRootLayer().Save()
    bare_conv = usd_to_glb(bare_path)
    assert gltf.split_glb(bare_conv.glb)[0]["materials"][0]["name"] == "default"
    # Unbind check: overwrite re.usda, plus test glb_to_usd with a NORMAL attribute and non-existent paths.
    re_usd = tmp_path / "re.usda"
    glb_to_usd(pack_minimal_glb_box(), re_usd)
    glb_to_usd(pack_minimal_glb_box(), re_usd)
    assert re_usd.exists()
    with_nrm_usd = tmp_path / "with_nrm.usda"
    import numpy as np

    verts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
    nrms = np.array([[0, 0, 1], [0, 0, 1], [0, 0, 1]], dtype=np.float32)
    raw_bin = verts.tobytes() + nrms.tobytes()
    doc_nrm = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"name": "tri", "mesh": 0}],
        "meshes": [{"name": "tri", "primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1}}]}],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"},
            {"bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC3"},
        ],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": len(verts.tobytes())},
            {"buffer": 0, "byteOffset": len(verts.tobytes()), "byteLength": len(nrms.tobytes())},
        ],
        "buffers": [{"byteLength": len(raw_bin)}],
    }
    glb_with_nrm = gltf.join_glb(doc_nrm, raw_bin)
    glb_to_usd(glb_with_nrm, with_nrm_usd)
    assert validate_stage(with_nrm_usd).ok

    # Cover remaining coordinate helper branches + bad axis/empty mesh/non-triangle checks.
    assert to_canonical_axis((1.0, 2.0, 3.0), CoordinateFrame(up_axis="Y", handedness="left")) == (-1.0, 2.0, 3.0)
    assert to_canonical_axis((1.0, 2.0, 3.0), CoordinateFrame(up_axis="Y", handedness="right")) == (1.0, 2.0, 3.0)
    empty_mesh_path = tmp_path / "empty_mesh.usda"
    st_e = Usd.Stage.CreateNew(str(empty_mesh_path))
    UsdGeom.SetStageUpAxis(st_e, UsdGeom.Tokens.y)
    UsdGeom.SetStageMetersPerUnit(st_e, 1.0)
    UsdGeom.Mesh.Define(st_e, "/Root/Empty")
    m_deg = UsdGeom.Mesh.Define(st_e, "/Root/Degenerate")
    m_deg.CreatePointsAttr([Gf.Vec3f(0.0, 0.0, 0.0)])
    m_deg.CreateFaceVertexCountsAttr([2])
    m_deg.CreateFaceVertexIndicesAttr([0, 0])
    st_e.GetRootLayer().Save()
    assert usd_to_glb(empty_mesh_path).glb[:4] == b"glTF"

    # Cover invalid upAxis/units in validate_stage and bad glb material with missing diffuseColor.
    bad_meta = tmp_path / "bad_meta.usda"
    st_b = Usd.Stage.CreateNew(str(bad_meta))
    st_b.SetMetadata("upAxis", "X")
    UsdGeom.SetStageMetersPerUnit(st_b, -1.0)
    st_b.GetRootLayer().Save()
    bad_rep = validate_stage(bad_meta)
    assert {"bad_up_axis", "bad_units"} <= {i.code for i in bad_rep.issues}


def test_usd_review_regressions(tmp_path: Path) -> None:
    import numpy as np

    # AssetArray + time-sampled absolute path rejected by validate_stage.
    ts_path = tmp_path / "ts_bad.usda"
    st = Usd.Stage.CreateNew(str(ts_path))
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.y)
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    xf = UsdGeom.Xform.Define(st, "/Root/T")
    arr_attr = xf.GetPrim().CreateAttribute("inputs:files", Sdf.ValueTypeNames.AssetArray)
    arr_attr.Set([Sdf.AssetPath("/abs/bad.png")], time=1.0)
    st.GetRootLayer().Save()
    ts_rep = validate_stage(ts_path)
    assert not ts_rep.ok
    assert any(i.code == "absolute_path" for i in ts_rep.issues)

    # Left-handed stage export rejected; atomic glb_to_usd preserves existing file on failure.
    existing = tmp_path / "keep.usda"
    existing.write_text("original", encoding="utf-8")
    with pytest.raises(ValueError, match="right-handed"):
        glb_to_usd(pack_minimal_glb_box(), existing, frame=CoordinateFrame(handedness="left"))
    with pytest.raises(ValueError, match="not a GLB"):
        glb_to_usd(b"not-a-glb", existing)
    assert existing.read_text(encoding="utf-8") == "original"

    # Textured GLB rejected unless allow_drop_textures=True; non-triangle mode rejected.
    tex_doc = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"name": "n", "mesh": 0}],
        "meshes": [{"name": "m", "primitives": [{"attributes": {"POSITION": 0}, "material": 0, "mode": 4}]}],
        "materials": [{"name": "tm", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}],
        "accessors": [{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"}],
        "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 36}],
        "buffers": [{"byteLength": 36}],
    }
    raw_tri = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32).tobytes()
    with pytest.raises(ValueError, match="textured materials"):
        glb_to_usd(gltf.join_glb(tex_doc, raw_tri), tmp_path / "t.usda")
    glb_to_usd(gltf.join_glb(tex_doc, raw_tri), tmp_path / "t.usda", allow_drop_textures=True)

    strip_doc = {
        **tex_doc,
        "materials": [],
        "meshes": [{"name": "m", "primitives": [{"attributes": {"POSITION": 0}, "mode": 5}]}],
    }
    with pytest.raises(ValueError, match="primitive mode"):
        glb_to_usd(gltf.join_glb(strip_doc, raw_tri), tmp_path / "strip.usda")

    # Unit normal stays unit length in cm output frame + node translation applied.
    cm_usd = tmp_path / "cm.usda"
    nrm_bin = raw_tri + np.array([[0, 0, 1]] * 3, dtype=np.float32).tobytes()
    cm_doc = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"name": "shifted", "mesh": 0, "translation": [2.0, 0.0, 0.0]}],
        "meshes": [{"name": "m", "primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1}}]}],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"},
            {"bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC3"},
        ],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": 36},
            {"buffer": 0, "byteOffset": 36, "byteLength": 36},
        ],
        "buffers": [{"byteLength": 72}],
    }
    glb_to_usd(gltf.join_glb(cm_doc, nrm_bin), cm_usd, frame=CoordinateFrame(up_axis="Y", meters_per_unit=0.01))
    cm_stage = Usd.Stage.Open(str(cm_usd))
    mesh_prim = next(p for p in cm_stage.Traverse() if p.IsA(UsdGeom.Mesh))
    um = UsdGeom.Mesh(mesh_prim)
    assert um.GetPointsAttr().Get()[0][0] == pytest.approx(200.0)
    assert um.GetNormalsAttr().Get()[0][2] == pytest.approx(1.0)
    # Round-trip back preserves authored NORMAL accessor.
    cm_conv = usd_to_glb(cm_usd)
    cm_back_doc, _ = gltf.split_glb(cm_conv.glb)
    assert "NORMAL" in cm_back_doc["meshes"][0]["primitives"][0]["attributes"]

    # Concave U-shaped polygon ear-clips cleanly (4 triangles covering 6 vertices, no notch bridge).
    concave_path = tmp_path / "concave.usda"
    cs = Usd.Stage.CreateNew(str(concave_path))
    UsdGeom.SetStageUpAxis(cs, UsdGeom.Tokens.y)
    UsdGeom.SetStageMetersPerUnit(cs, 1.0)
    u_mesh = UsdGeom.Mesh.Define(cs, "/Root/U")
    u_mesh.CreatePointsAttr(
        [
            Gf.Vec3f(0.0, 0.0, 0.0),
            Gf.Vec3f(3.0, 0.0, 0.0),
            Gf.Vec3f(3.0, 3.0, 0.0),
            Gf.Vec3f(2.0, 3.0, 0.0),
            Gf.Vec3f(2.0, 1.0, 0.0),
            Gf.Vec3f(1.0, 1.0, 0.0),
            Gf.Vec3f(1.0, 3.0, 0.0),
            Gf.Vec3f(0.0, 3.0, 0.0),
        ]
    )
    u_mesh.CreateFaceVertexCountsAttr([8])
    u_mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3, 4, 5, 6, 7])
    u_mesh.CreateOrientationAttr(UsdGeom.Tokens.leftHanded)
    cs.GetRootLayer().Save()
    u_doc, u_bin = gltf.split_glb(usd_to_glb(concave_path).glb)
    assert u_doc["accessors"][u_doc["meshes"][0]["primitives"][0]["indices"]]["count"] == 18
    assert len(u_bin) > 0

    # Offset drawer retains offset; single merged binding; path-keyed materials stay distinct.
    off_path = tmp_path / "off_drawer.usda"
    os_st = Usd.Stage.CreateNew(str(off_path))
    UsdGeom.SetStageUpAxis(os_st, UsdGeom.Tokens.y)
    UsdGeom.SetStageMetersPerUnit(os_st, 1.0)
    d = UsdGeom.Mesh.Define(os_st, "/Root/drawer_off")
    d.CreatePointsAttr(
        [Gf.Vec3f(1.0, 0.5, 2.0), Gf.Vec3f(1.8, 0.5, 2.0), Gf.Vec3f(1.8, 0.7, 2.4), Gf.Vec3f(1.0, 0.7, 2.4)]
    )
    d.CreateFaceVertexCountsAttr([4])
    d.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    d.GetPrim().CreateAttribute("physics:approximation", Sdf.ValueTypeNames.Token).Set("sdf")
    d.GetPrim().CreateAttribute("strata:instanceId", Sdf.ValueTypeNames.String).Set("urn:strata:instance:drawer-off")
    os_st.GetRootLayer().Save()
    off_conv = usd_to_glb(off_path)
    matches = [i for i in off_conv.bindings.instances if i.instance_id == "urn:strata:instance:drawer-off"]
    assert len(matches) == 1
    assert matches[0].usable_volume is not None
    assert matches[0].usable_volume.center[0] == pytest.approx(1.4, abs=1e-4)
    assert matches[0].usable_volume.center[2] == pytest.approx(2.2, abs=1e-4)

    # write_world_stage rejects duplicate instance IDs, colliding prim names, and absolute paths; preserves original ID.
    b1 = WorldStageBuilding(
        building_id="house-1",
        instance_id="id-1",
        concept_id="c",
        asset_rel_path="./a.usda",
    )
    b_dup_id = b1.model_copy(update={"building_id": "house_2"})
    with pytest.raises(ValueError, match="Duplicate instance_id"):
        write_world_stage(tmp_path / "bad1.usda", buildings=[b1, b_dup_id])
    b_dup_prim = b1.model_copy(update={"building_id": "house_1", "instance_id": "id-2"})
    with pytest.raises(ValueError, match="Colliding USD prim"):
        write_world_stage(tmp_path / "bad2.usda", buildings=[b1, b_dup_prim])
    b_abs = b1.model_copy(update={"asset_rel_path": "/abs/a.usda"})
    with pytest.raises(ValueError, match="relative"):
        write_world_stage(tmp_path / "bad3.usda", buildings=[b_abs])
    good_ws = tmp_path / "good_ws.usda"
    glb_to_usd(pack_minimal_glb_box(), tmp_path / "a.usda")
    write_world_stage(good_ws, buildings=[b1])
    assert slice_world_stage(good_ws, building_ids=["house-1"]).building_ids == ["house-1"]
    # Test write_world_stage overwrite too.
    write_world_stage(good_ws, buildings=[])
    assert slice_world_stage(good_ws).building_ids == []
    with pytest.raises(ValueError, match="Could not open"):
        validate_stage(tmp_path / "nonexistent.usda")
    with pytest.raises(ValueError, match="Could not open"):
        usd_to_glb(tmp_path / "nonexistent.usda")
    with pytest.raises(ValueError, match="Could not open"):
        slice_world_stage(tmp_path / "nonexistent.usda")

    # Extension-only textures are also rejected unless allow_drop_textures=True.
    ext_doc, ext_bin = gltf.split_glb(pack_minimal_glb_box())
    ext_doc["textures"] = [{"source": 0}]
    ext_doc["materials"] = [
        {"name": "Clearcoat", "extensions": {"KHR_materials_clearcoat": {"clearcoatTexture": {"index": 0}}}}
    ]
    ext_glb = gltf.join_glb(ext_doc, ext_bin)
    with pytest.raises(ValueError, match="textured materials"):
        glb_to_usd(ext_glb, tmp_path / "ext_reject.usda")
    assert glb_to_usd(ext_glb, tmp_path / "ext_ok.usda", allow_drop_textures=True).exists()

    # Nested child node + list-wrapped extension texture + nodes-absent GLB fallback.
    child_doc = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"name": "parent", "children": [1], "translation": [1.0, 0.0, 0.0]}, {"name": "child", "mesh": 0}],
        "meshes": [{"name": "m", "primitives": [{"attributes": {"POSITION": 0}}]}],
        "materials": [{"name": "list_ext", "extensions": {"X_test": {"items": [{"fooTexture": {"index": 0}}]}}}],
        "accessors": [{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"}],
        "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 36}],
        "buffers": [{"byteLength": 36}],
    }
    child_glb = gltf.join_glb(child_doc, raw_tri)
    with pytest.raises(ValueError, match="textured materials"):
        glb_to_usd(child_glb, tmp_path / "child_reject.usda")
    assert glb_to_usd(child_glb, tmp_path / "child_ok.usda", allow_drop_textures=True).exists()

    bare_doc = {
        "asset": {"version": "2.0"},
        "meshes": [{"name": "123bad", "primitives": [{"attributes": {"POSITION": 0}}]}],
        "accessors": [{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"}],
        "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 36}],
        "buffers": [{"byteLength": 36}],
    }
    assert glb_to_usd(gltf.join_glb(bare_doc, raw_tri), tmp_path / "bare.usda").exists()

    # _safe_usd_name fallback and empty AssetPath ref are handled cleanly.
    empty_ref = tmp_path / "empty_ref.usda"
    es = Usd.Stage.CreateNew(str(empty_ref))
    UsdGeom.SetStageUpAxis(es, UsdGeom.Tokens.y)
    UsdGeom.SetStageMetersPerUnit(es, 1.0)
    exf = UsdGeom.Xform.Define(es, "/Root/E")
    exf.GetPrim().CreateAttribute("inputs:empty", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(""))
    es.GetRootLayer().Save()
    assert validate_stage(empty_ref).ok

    # from_canonical_axis handles Z-up and left-handed target frames without scaling.
    z_left = CoordinateFrame(up_axis="Z", handedness="left", meters_per_unit=0.01)
    assert from_canonical_axis((1.0, 2.0, 3.0), z_left) == pytest.approx((-1.0, -3.0, 2.0))

    # Concave polygon lying in the YZ plane (exercises X-dominant Newell normal branch + reflex skip).
    yz_path = tmp_path / "yz_concave.usda"
    yz = Usd.Stage.CreateNew(str(yz_path))
    UsdGeom.SetStageUpAxis(yz, UsdGeom.Tokens.y)
    UsdGeom.SetStageMetersPerUnit(yz, 1.0)
    yz_mesh = UsdGeom.Mesh.Define(yz, "/Root/YZ")
    yz_mesh.CreatePointsAttr(
        [
            Gf.Vec3f(0.0, 0.0, 0.0),
            Gf.Vec3f(0.0, 1.0, 1.0),
            Gf.Vec3f(0.0, 0.0, 3.0),
            Gf.Vec3f(0.0, 3.0, 3.0),
            Gf.Vec3f(0.0, 3.0, 0.0),
        ]
    )
    yz_mesh.CreateFaceVertexCountsAttr([5])
    yz_mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3, 4])
    yz.GetRootLayer().Save()
    yz_doc, _ = gltf.split_glb(usd_to_glb(yz_path).glb)
    assert yz_doc["accessors"][yz_doc["meshes"][0]["primitives"][0]["indices"]]["count"] == 9


def test_simready_subsets_textures_omnipbr_and_hero_ingest(tmp_path: Path) -> None:
    import math

    import numpy as np
    from PIL import Image
    from pxr import UsdShade

    asset_dir = tmp_path / "book_asset"
    tex_dir = asset_dir / "Textures"
    usd_dir = asset_dir / "simready_usd"
    tex_dir.mkdir(parents=True)
    usd_dir.mkdir(parents=True)

    # Noisy bespoke albedo + normal + uniform ORM + uniform tileable metal PNGs + WebP texture.
    rng = np.random.default_rng(11)
    Image.fromarray(rng.integers(0, 256, (128, 128, 3), dtype=np.uint8), "RGB").save(tex_dir / "cover_alb.png")
    Image.fromarray(rng.integers(40, 220, (128, 128, 3), dtype=np.uint8), "RGB").save(tex_dir / "cover_nor.png")
    Image.fromarray(np.full((64, 64, 3), [255, 180, 0], dtype=np.uint8), "RGB").save(tex_dir / "cover_orm.png")
    Image.fromarray(np.full((32, 32, 3), [190, 190, 190], dtype=np.uint8), "RGB").save(tex_dir / "metal_tile_alb.png")
    Image.fromarray(rng.integers(0, 256, (64, 64, 3), dtype=np.uint8), "RGB").save(
        tex_dir / "omni_alb.webp", format="WEBP", quality=82
    )

    stage_path = usd_dir / "sm_book_test.usda"
    stage = Usd.Stage.CreateNew(str(stage_path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/Root")
    stage.SetDefaultPrim(root.GetPrim())

    # Material 1: UsdPreviewSurface with UsdUVTexture + UsdTransform2d + clamp + nonvisual label.
    m_cover = UsdShade.Material.Define(stage, "/Root/Looks/cover_mat")
    m_cover.GetPrim().CreateAttribute("omni:simready:nonvisual:base", Sdf.ValueTypeNames.String).Set("paper")
    pvs = UsdShade.Shader.Define(stage, "/Root/Looks/cover_mat/PreviewSurface")
    pvs.CreateIdAttr("UsdPreviewSurface")
    st_xform = UsdShade.Shader.Define(stage, "/Root/Looks/cover_mat/Transform")
    st_xform.CreateIdAttr("UsdTransform2d")
    st_xform.CreateInput("scale", Sdf.ValueTypeNames.Float2).Set(Gf.Vec2f(2.0, 2.0))
    st_xform.CreateInput("rotation", Sdf.ValueTypeNames.Float).Set(15.0)
    st_xform.CreateInput("translation", Sdf.ValueTypeNames.Float2).Set(Gf.Vec2f(0.1, 0.2))
    alb_tex = UsdShade.Shader.Define(stage, "/Root/Looks/cover_mat/AlbTex")
    alb_tex.CreateIdAttr("UsdUVTexture")
    alb_tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath("../Textures/cover_alb.png"))
    alb_tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("clamp")
    alb_tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st_xform.ConnectableAPI(), "result")
    orm_tex = UsdShade.Shader.Define(stage, "/Root/Looks/cover_mat/OrmTex")
    orm_tex.CreateIdAttr("UsdUVTexture")
    orm_tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath("../Textures/cover_orm.png"))
    nor_tex = UsdShade.Shader.Define(stage, "/Root/Looks/cover_mat/NorTex")
    nor_tex.CreateIdAttr("UsdUVTexture")
    nor_tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath("../Textures/cover_nor.png"))
    pvs.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(alb_tex.ConnectableAPI(), "rgb")
    pvs.CreateInput("metallic", Sdf.ValueTypeNames.Float).ConnectToSource(orm_tex.ConnectableAPI(), "b")
    pvs.CreateInput("roughness", Sdf.ValueTypeNames.Float).ConnectToSource(orm_tex.ConnectableAPI(), "g")
    pvs.CreateInput("normal", Sdf.ValueTypeNames.Normal3f).ConnectToSource(nor_tex.ConnectableAPI(), "rgb")
    m_cover.CreateSurfaceOutput().ConnectToSource(pvs.ConnectableAPI(), "surface")

    # Material 2: UsdPreviewSurface with uniform tileable albedo (stripped cleanly in hero ingest).
    m_metal = UsdShade.Material.Define(stage, "/Root/Looks/metal_trim")
    sem_metal = UsdSemantics.LabelsAPI.Apply(m_metal.GetPrim(), "material")
    sem_metal.CreateLabelsAttr().Set(["steel"])
    pvs2 = UsdShade.Shader.Define(stage, "/Root/Looks/metal_trim/PreviewSurface")
    pvs2.CreateIdAttr("UsdPreviewSurface")
    m_tex = UsdShade.Shader.Define(stage, "/Root/Looks/metal_trim/AlbTex")
    m_tex.CreateIdAttr("UsdUVTexture")
    m_tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath("../Textures/metal_tile_alb.png"))
    pvs2.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(m_tex.ConnectableAPI(), "rgb")
    pvs2.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.9)
    pvs2.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.2)
    m_metal.CreateSurfaceOutput().ConnectToSource(pvs2.ConnectableAPI(), "surface")

    # Material 3: mdl:surface (OmniPBR fallback) with WebP texture + opacity_constant.
    m_omni = UsdShade.Material.Define(stage, "/Root/Looks/omni_label")
    mdl_sh = UsdShade.Shader.Define(stage, "/Root/Looks/omni_label/OmniPBR")
    mdl_sh.CreateInput("diffuse_texture", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath("../Textures/omni_alb.webp"))
    mdl_sh.CreateInput("metallic_constant", Sdf.ValueTypeNames.Float).Set(0.1)
    mdl_sh.CreateInput("reflection_roughness_constant", Sdf.ValueTypeNames.Float).Set(0.4)
    mdl_sh.CreateInput("opacity_constant", Sdf.ValueTypeNames.Float).Set(0.6)
    mdl_sh.CreateInput("texture_scale", Sdf.ValueTypeNames.Float2).Set(Gf.Vec2f(1.5, 1.5))
    mdl_sh.CreateInput("texture_translate", Sdf.ValueTypeNames.Float2).Set(Gf.Vec2f(0.1, 0.0))
    m_omni.CreateOutput("mdl:surface", Sdf.ValueTypeNames.Token).ConnectToSource(mdl_sh.ConnectableAPI(), "out")

    # Material 4: translucent glass fallback (m_trans__glass without opacity input).
    m_glass = UsdShade.Material.Define(stage, "/Root/Looks/m_trans__glass__clear")
    gsh = UsdShade.Shader.Define(stage, "/Root/Looks/m_trans__glass__clear/PreviewSurface")
    gsh.CreateIdAttr("UsdPreviewSurface")
    m_glass.CreateSurfaceOutput().ConnectToSource(gsh.ConnectableAPI(), "surface")

    # Fine curved dome mesh split across 4 UsdGeom.Subsets with faceVarying normals & indexed UVs.
    seg, rings = 20, 14
    pts: list[Gf.Vec3f] = []
    fvc: list[int] = []
    fvi: list[int] = []
    uvs: list[Gf.Vec2f] = []
    uv_idx: list[int] = []
    nrms: list[Gf.Vec3f] = []
    for j in range(rings + 1):
        phi = math.pi * 0.5 * j / rings
        for i in range(seg):
            th = 2.0 * math.pi * i / seg
            pts.append(
                Gf.Vec3f(0.4 * math.sin(phi) * math.cos(th), 0.4 * math.sin(phi) * math.sin(th), 0.4 * math.cos(phi))
            )
            uvs.append(Gf.Vec2f(i / seg, j / rings))
    for j in range(rings):
        for i in range(seg):
            a = j * seg + i
            b = j * seg + (i + 1) % seg
            c = (j + 1) * seg + (i + 1) % seg
            d = (j + 1) * seg + i
            fvc.append(4)
            fvi.extend([a, b, c, d])
            uv_idx.extend([a, b, c, d])
            for vi in (a, b, c, d):
                p = pts[vi]
                ln = max(math.sqrt(p[0] ** 2 + p[1] ** 2 + p[2] ** 2), 1e-6)
                nrms.append(Gf.Vec3f(p[0] / ln, p[1] / ln, p[2] / ln))
    mesh = UsdGeom.Mesh.Define(stage, "/Root/Dome")
    mesh.CreatePointsAttr(pts)
    mesh.CreateFaceVertexCountsAttr(fvc)
    mesh.CreateFaceVertexIndicesAttr(fvi)
    mesh.CreateNormalsAttr(nrms)
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
    st_pv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying
    )
    st_pv.Set(uvs)
    st_pv.SetIndices(uv_idx)
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(m_cover)
    n_faces = len(fvc)
    for sname, mat, idxs in (
        ("metal", m_metal, list(range(n_faces // 4, n_faces // 2))),
        ("omni", m_omni, list(range(n_faces // 2, 3 * n_faces // 4))),
        ("glass", m_glass, list(range(3 * n_faces // 4, n_faces))),
    ):
        sub = UsdGeom.Subset.Define(stage, f"/Root/Dome/{sname}")
        sub.CreateElementTypeAttr(UsdGeom.Tokens.face)
        sub.CreateIndicesAttr(idxs)
        UsdShade.MaterialBindingAPI.Apply(sub.GetPrim()).Bind(mat)

    # Guide mesh and invisible mesh must be skipped when skip_guide_proxy=True.
    guide = UsdGeom.Mesh.Define(stage, "/Root/GuideBox")
    guide.CreatePurposeAttr(UsdGeom.Tokens.guide)
    guide.CreatePointsAttr([Gf.Vec3f(0, 0, 0), Gf.Vec3f(1, 0, 0), Gf.Vec3f(0, 1, 0)])
    guide.CreateFaceVertexCountsAttr([3])
    guide.CreateFaceVertexIndicesAttr([0, 1, 2])
    invis = UsdGeom.Mesh.Define(stage, "/Root/HiddenTri")
    invis.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
    invis.CreatePointsAttr([Gf.Vec3f(0, 0, 0), Gf.Vec3f(1, 0, 0), Gf.Vec3f(0, 1, 0)])
    invis.CreateFaceVertexCountsAttr([3])
    invis.CreateFaceVertexIndicesAttr([0, 1, 2])
    stage.GetRootLayer().Save()

    assert "**/source_assets/**" in SIMREADY_IGNORE_PATTERNS
    assert find_simready_root_usd(asset_dir) == stage_path.resolve()
    with pytest.raises(ValueError, match="No root USD"):
        find_simready_root_usd(tmp_path / "empty_dir")

    # Hero ingest: keeps bespoke cover_mat & omni_label as WebP, strips metal_trim and tags it "steel".
    hero = ingest_usd_hero(stage_path, error=0.002, max_texture_size=512)
    hdoc, _ = gltf.split_glb(hero.glb)
    assert len(hdoc["meshes"]) == 1  # guide & invisible skipped
    assert len(hdoc["meshes"][0]["primitives"]) == 4  # 4 UsdGeom.Subsets preserved
    assert hero.simplification.triangles_after < hero.simplification.triangles_before
    assert "metal_trim" in hero.normalization.stripped_materials
    assert "cover_mat" not in hero.normalization.stripped_materials  # material_labels never force-strips bespoke art
    mats_by_name = {m["name"]: m for m in hdoc["materials"]}
    assert mats_by_name["metal_trim"]["extras"]["strata_material"] == "steel"
    assert "baseColorTexture" in mats_by_name["cover_mat"]["pbrMetallicRoughness"]
    assert mats_by_name["omni_label"]["alphaMode"] == "BLEND"
    assert mats_by_name["m_trans__glass__clear"]["alphaMode"] == "BLEND"
    assert "EXT_texture_webp" in hdoc["extensionsRequired"]
    assert all(img["mimeType"] == "image/webp" for img in hdoc["images"])
    assert still.draw(gltf.Glb(hero.glb), 64)[:4] == b"\x89PNG"
    assert detail.supported(hdoc) is True
    assert len(detail.lighten(hero.glb, "low")) <= len(hero.glb)


def test_usd_physics_extraction_and_strict_json(tmp_path: Path) -> None:
    import json
    import math

    from pxr import UsdShade

    from strata_python.model3d.usd import _matrix_to_quat, _quat_to_matrix

    # Cover all four Shepperd quaternion extraction branches.
    for q in ((0.0, 0.0, 0.0, 1.0), (1.0, 0.0, 0.0, 0.0), (0.0, 1.0, 0.0, 0.0), (0.0, 0.0, 1.0, 0.0)):
        out_q = _matrix_to_quat(_quat_to_matrix(q))
        assert abs(sum(a * b for a, b in zip(q, out_q, strict=True))) == pytest.approx(1.0, abs=1e-6)

    stage_path = tmp_path / "physics_cabinet.usda"
    stage = Usd.Stage.CreateNew(str(stage_path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/RootNode")
    stage.SetDefaultPrim(root.GetPrim())
    UsdPhysics.ArticulationRootAPI.Apply(root.GetPrim())

    # Physics material.
    pmat_prim = UsdShade.Material.Define(stage, "/RootNode/PhysicsMaterials/steel_pmat").GetPrim()
    pm = UsdPhysics.MaterialAPI.Apply(pmat_prim)
    pm.CreateStaticFrictionAttr(0.35)
    pm.CreateDynamicFrictionAttr(0.25)
    pm.CreateRestitutionAttr(0.1)
    pm.CreateDensityAttr(7850.0)

    # Parent Xform + child Mesh BOTH carrying identical mass (SimReady convention) -> must NOT double-count!
    drawer_xf = UsdGeom.Xform.Define(stage, "/RootNode/Geometry/drawer_obj")
    UsdPhysics.RigidBodyAPI.Apply(drawer_xf.GetPrim())
    dm_mass = UsdPhysics.MassAPI.Apply(drawer_xf.GetPrim())
    dm_mass.CreateMassAttr(5.0)
    dm_mass.CreateCenterOfMassAttr(Gf.Vec3f(1.0, 2.0, 3.0))
    dm_mass.CreateDiagonalInertiaAttr(Gf.Vec3f(0.1, 0.2, 0.3))
    pm_rel = drawer_xf.GetPrim().CreateRelationship("material:binding:physics")
    pm_rel.SetTargets([pmat_prim.GetPath()])

    drawer_mesh = UsdGeom.Mesh.Define(stage, "/RootNode/Geometry/drawer_obj/drawer_mesh")
    drawer_mesh.CreatePointsAttr([Gf.Vec3f(0, 0, 0), Gf.Vec3f(1, 0, 0), Gf.Vec3f(0, 1, 0)])
    drawer_mesh.CreateFaceVertexCountsAttr([3])
    drawer_mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
    UsdPhysics.CollisionAPI.Apply(drawer_mesh.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(drawer_mesh.GetPrim()).CreateApproximationAttr("sdf")
    UsdPhysics.MassAPI.Apply(drawer_mesh.GetPrim()).CreateMassAttr(5.0)

    # Separate body with filtered collision pair.
    glass_mesh = UsdGeom.Mesh.Define(stage, "/RootNode/Geometry/glass_mesh")
    glass_mesh.CreatePointsAttr([Gf.Vec3f(0, 0, 0), Gf.Vec3f(1, 0, 0), Gf.Vec3f(0, 0, 1)])
    glass_mesh.CreateFaceVertexCountsAttr([3])
    glass_mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
    UsdPhysics.CollisionAPI.Apply(glass_mesh.GetPrim())
    UsdPhysics.MassAPI.Apply(glass_mesh.GetPrim()).CreateMassAttr(1.5)
    fp = UsdPhysics.FilteredPairsAPI.Apply(glass_mesh.GetPrim())
    fp.CreateFilteredPairsRel().SetTargets([drawer_mesh.GetPath()])

    # Prismatic joint with linear drive, anchors, and rotation (Z-up -> Y-up).
    pj = UsdPhysics.PrismaticJoint.Define(stage, "/RootNode/Joints/slide_01")
    pj.CreateAxisAttr("Y")
    pj.CreateLowerLimitAttr(0.0)
    pj.CreateUpperLimitAttr(0.4)
    pj.CreateLocalPos0Attr(Gf.Vec3f(1.0, 2.0, 3.0))
    pj.CreateLocalPos1Attr(Gf.Vec3f(0.0, 0.0, 0.0))
    s = math.sqrt(0.5)
    pj.CreateLocalRot0Attr(Gf.Quatf(s, 0.0, 0.0, s))  # +90 deg around Z -> +90 deg around Y in Y-up
    pj.CreateLocalRot1Attr(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
    pj.CreateCollisionEnabledAttr(True)
    pj.CreateBody0Rel().SetTargets([drawer_xf.GetPath()])
    pj.CreateBody1Rel().SetTargets([glass_mesh.GetPath()])
    drive = UsdPhysics.DriveAPI.Apply(pj.GetPrim(), "linear")
    drive.CreateTypeAttr("acceleration")
    drive.CreateStiffnessAttr(10.0)
    drive.CreateDampingAttr(2.0)
    drive.CreateMaxForceAttr(float("inf"))
    drive.CreateTargetPositionAttr(0.1)
    drive.CreateTargetVelocityAttr(0.5)

    # Unbounded revolute joint (-inf / +inf limits must become None for strict JSON).
    rj = UsdPhysics.RevoluteJoint.Define(stage, "/RootNode/Joints/wheel_01")
    rj.CreateAxisAttr("Z")
    rj.CreateLowerLimitAttr(float("-inf"))
    rj.CreateUpperLimitAttr(float("inf"))

    # Fixed joint.
    fj = UsdPhysics.FixedJoint.Define(stage, "/RootNode/Joints/fix_01")
    fj.CreateBody0Rel().SetTargets([drawer_xf.GetPath()])
    fj.CreateBody1Rel().SetTargets([glass_mesh.GetPath()])

    stage.GetRootLayer().Save()

    conv = usd_to_glb(stage_path, target_frame=CoordinateFrame(up_axis="Y", meters_per_unit=1.0))
    b = conv.bindings
    assert len(b.physics_materials) == 1
    assert b.physics_materials[0].static_friction == pytest.approx(0.35)
    assert b.physics_materials[0].density == pytest.approx(7850.0)

    assert b.physics is not None
    # Parent drawer_obj (5.0) + glass_mesh (1.5) = 6.5 (child drawer_mesh 5.0 NOT double-counted!).
    assert b.physics.total_mass_kg == pytest.approx(6.5)
    assert b.physics.static_friction == pytest.approx(0.35)
    assert b.physics.dynamic_friction == pytest.approx(0.25)
    assert b.physics.restitution == pytest.approx(0.1)
    assert b.physics.articulated is True

    bodies = {body.name: body for body in b.physics_bodies}
    assert bodies["drawer_obj"].rigid_body is True
    assert bodies["drawer_obj"].center_of_mass == pytest.approx((1.0, 3.0, -2.0))
    assert bodies["drawer_obj"].diagonal_inertia == pytest.approx((0.1, 0.3, 0.2))
    assert bodies["drawer_obj"].physics_material == "/RootNode/PhysicsMaterials/steel_pmat"
    assert bodies["drawer_mesh"].collision_approximation == "sdf"
    assert b.filtered_collision_pairs == [
        ("/RootNode/Geometry/glass_mesh", "/RootNode/Geometry/drawer_obj/drawer_mesh")
    ]

    joints = {j.joint_id: j for j in b.joints}
    assert joints["slide_01"].local_pos0 == pytest.approx((1.0, 3.0, -2.0))
    assert joints["slide_01"].local_rot0 == pytest.approx((0.0, s, 0.0, s), abs=1e-5)
    assert joints["slide_01"].collision_enabled is True
    assert joints["slide_01"].drive is not None
    assert joints["slide_01"].drive.drive_type == "acceleration"
    assert joints["slide_01"].drive.max_force is None
    assert joints["slide_01"].drive.target_position == pytest.approx(0.1)

    assert joints["wheel_01"].axis == (0.0, 1.0, 0.0)
    assert joints["wheel_01"].lower_limit is None
    assert joints["wheel_01"].upper_limit is None

    assert joints["fix_01"].kind == "fixed"
    assert joints["fix_01"].axis is None

    # Strict JSON validation: reject Infinity / -Infinity / NaN.
    def _reject_const(token: str) -> None:
        raise AssertionError(f"Non-finite JSON constant emitted: {token}")

    raw_json = b.model_dump_json()
    parsed = json.loads(raw_json, parse_constant=_reject_const)
    assert parsed["physics"]["total_mass_kg"] == pytest.approx(6.5)


def _painted_boxes(path: Path) -> None:
    """Two boxes of one colour, one of another in no colour, one turned over by a mirror, and one that is only a guide."""
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.Xform.Define(stage, "/Room")
    guide = UsdGeom.Xform.Define(stage, "/Room/Guide")
    guide.CreatePurposeAttr(UsdGeom.Tokens.guide)
    UsdGeom.Cube.Define(stage, "/Room/Guide/Inside")
    for name, colour, scale, x in (
        ("Table", (0.5, 0.25, 0.125), (2.0, 0.5, 1.0), 0.0),
        ("Bench", (0.5, 0.25, 0.125), (1.0, 0.25, 0.5), 3.0),
        ("Plain", None, (1.0, 1.0, 1.0), 6.0),
        ("Mirrored", (0.0, 1.0, 0.0), (-1.0, 1.0, 1.0), 9.0),
    ):
        box = UsdGeom.Cube.Define(stage, f"/Room/{name}")
        box.CreateSizeAttr(1.0)
        if colour:
            box.CreateDisplayColorAttr([Gf.Vec3f(*colour)])
        box.CreateOrientationAttr(UsdGeom.Tokens.leftHanded if name == "Bench" else UsdGeom.Tokens.rightHanded)
        box.AddTranslateOp().Set(Gf.Vec3d(x, 0, 0))
        box.AddScaleOp().Set(Gf.Vec3f(*scale))
    stage.GetRootLayer().Save()


def test_boxes_are_read_as_well_as_meshes(tmp_path: Path) -> None:
    _painted_boxes(tmp_path / "room.usda")
    made = usd_to_glb(tmp_path / "room.usda")
    doc, binary = gltf.split_glb(made.glb)
    assert [n["name"] for n in doc["nodes"]] == ["Table", "Bench", "Plain", "Mirrored"]  # not the guide's
    colours = [m["pbrMetallicRoughness"]["baseColorFactor"] for m in doc["materials"]]
    assert colours == [[0.5, 0.25, 0.125, 1.0], [1.0, 1.0, 1.0, 1.0], [0.0, 1.0, 0.0, 1.0]]
    assert doc["meshes"][0]["primitives"][0]["material"] == doc["meshes"][1]["primitives"][0]["material"]

    def read(index: int, dtype: str, width: int) -> np.ndarray[Any, Any]:
        a = doc["accessors"][index]
        at = doc["bufferViews"][a["bufferView"]]["byteOffset"]
        numbers = a["count"] * (3 if a["type"] == "VEC3" else 1)
        return np.frombuffer(binary, dtype, numbers, at).reshape(-1, width)

    for mesh, size, x in zip(
        doc["meshes"], ([2, 0.5, 1], [1, 0.25, 0.5], [1, 1, 1], [1, 1, 1]), (0, 3, 6, 9), strict=True
    ):
        part = mesh["primitives"][0]
        points = read(part["attributes"]["POSITION"], "<f4", 3)
        normals = read(part["attributes"]["NORMAL"], "<f4", 3)
        corners = points[read(part["indices"], "<u4", 3)]
        assert np.ptp(points, axis=0).tolist() == size
        across = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        outward = corners.mean(axis=1) - [x, 0, 0]
        assert len(corners) == 12
        assert (np.einsum("ij,ij->i", across, outward) > 0).all()  # every side is seen from outside, mirrored or not
        assert (np.einsum("ij,ij->i", across, normals[read(part["indices"], "<u4", 3)[:, 0]]) > 0).all()


def test_a_colour_is_used_where_no_material_is_bound(tmp_path: Path) -> None:
    from PIL import Image
    from pxr import UsdShade

    Image.new("RGB", (4, 4), (200, 30, 30)).save(tmp_path / "paint.png")
    stage = Usd.Stage.CreateNew(str(tmp_path / "colours.usda"))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    root = UsdGeom.Xform.Define(stage, "/Root")
    inherited = UsdGeom.PrimvarsAPI(root).CreatePrimvar("displayColor", Sdf.ValueTypeNames.Color3fArray)
    inherited.Set([Gf.Vec3f(0.25, 0.5, 0.75)])

    def triangle(name: str) -> UsdGeom.Mesh:
        mesh = UsdGeom.Mesh.Define(stage, f"/Root/{name}")
        mesh.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (0, 1, 0)])
        mesh.CreateFaceVertexCountsAttr([3])
        mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
        return mesh

    triangle("Inherits")
    palette = triangle("Palette").CreateDisplayColorPrimvar(UsdGeom.Tokens.constant)
    palette.Set([Gf.Vec3f(1, 0, 0), Gf.Vec3f(0, 0, 1)])
    palette.SetIndices([1])
    triangle("Bright").CreateDisplayColorAttr([Gf.Vec3f(2.0, 0.5, -1.0)])
    triangle("Nearly").CreateDisplayColorAttr([Gf.Vec3f(0.00003, 0, 0)])
    triangle("Black").CreateDisplayColorAttr([Gf.Vec3f(0, 0, 0)])
    look = UsdShade.Material.Define(stage, "/Root/Paint")
    shader = UsdShade.Shader.Define(stage, "/Root/Paint/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    look.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    picture = UsdShade.Shader.Define(stage, "/Root/Paint/Picture")
    picture.CreateIdAttr("UsdUVTexture")
    picture.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath("./paint.png"))
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(picture.ConnectableAPI(), "rgb")
    bound = UsdGeom.Cube.Define(stage, "/Root/Bound")
    bound.CreateDisplayColorAttr([Gf.Vec3f(0, 1, 0)])
    UsdShade.MaterialBindingAPI.Apply(bound.GetPrim()).Bind(look)
    one_place = UsdGeom.Xform.Define(stage, "/Root/Placed")
    UsdGeom.PrimvarsAPI(one_place).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray).Set([Gf.Vec2f(0.25, 0.5)])
    under = UsdGeom.Cube.Define(stage, "/Root/Placed/OnePlace")
    UsdShade.MaterialBindingAPI.Apply(under.GetPrim()).Bind(look)
    stage.GetRootLayer().Save()

    doc, binary = gltf.split_glb(usd_to_glb(tmp_path / "colours.usda").glb)
    part = {m["name"]: m["primitives"][0] for m in doc["meshes"]}
    material = {name: doc["materials"][p["material"]] for name, p in part.items()}
    colour = {name: m["pbrMetallicRoughness"]["baseColorFactor"][:3] for name, m in material.items()}
    assert colour["Inherits"] == [0.25, 0.5, 0.75]
    assert colour["Palette"] == [0, 0, 1]
    assert colour["Bright"] == [1, 0.5, 0]  # a glTF factor stops at 1
    assert colour["Nearly"][0] > 0
    assert colour["Black"] == [0, 0, 0]
    assert material["Bound"]["name"] == "Paint"  # what is bound comes before a colour
    assert "baseColorTexture" in material["Bound"]["pbrMetallicRoughness"]

    def corners(name: str) -> np.ndarray[Any, Any]:
        accessor = doc["accessors"][part[name]["attributes"]["TEXCOORD_0"]]
        view = doc["bufferViews"][accessor["bufferView"]]
        start = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
        return np.frombuffer(binary, np.float32, accessor["count"] * 2, start).reshape(-1, 2)

    # Each side shows the whole picture: all four of its corners are used, six times over.
    assert {(float(u), float(v)) for u, v in corners("Bound")} == {(0, 0), (1, 0), (1, 1), (0, 1)}
    assert len(corners("Bound")) >= 24
    assert np.allclose(corners("OnePlace")[:, 0], 0.25)  # what a box inherits is used before that
    assert "TEXCOORD_0" not in part["Inherits"]["attributes"]


def test_embed_khr_physics_rigid_bodies_and_ground_center(tmp_path: Path) -> None:
    import math

    # 1. Single rigid body whose mass and collision sit on a child mesh (SimReady convention).
    single_path = tmp_path / "single_rb.usda"
    st = Usd.Stage.CreateNew(str(single_path))
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    root = UsdGeom.Xform.Define(st, "/Root")
    st.SetDefaultPrim(root.GetPrim())
    pm_prim = UsdGeom.Xform.Define(st, "/Root/pmat_steel").GetPrim()
    pm = UsdPhysics.MaterialAPI.Apply(pm_prim)
    pm.CreateStaticFrictionAttr(0.35)
    pm.CreateDynamicFrictionAttr(0.28)
    pm.CreateRestitutionAttr(0.12)

    rb = UsdGeom.Xform.Define(st, "/Root/fork_obj")
    rb.AddTranslateOp().Set(Gf.Vec3d(2.0, 3.0, 1.0))
    UsdPhysics.RigidBodyAPI.Apply(rb.GetPrim())
    mesh = UsdGeom.Cube.Define(st, "/Root/fork_obj/fork_mesh")
    mesh.CreateSizeAttr(0.2)
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    UsdPhysics.MassAPI.Apply(mesh.GetPrim()).CreateMassAttr(0.16)
    mesh.GetPrim().CreateRelationship("material:binding:physics").SetTargets([pm_prim.GetPath()])
    st.GetRootLayer().Save()

    conv_single = usd_to_glb(single_path, ground_center=True)
    sdoc, _ = gltf.split_glb(conv_single.glb)
    assert "KHR_physics_rigid_bodies" in sdoc["extensionsUsed"]
    assert "KHR_physics_rigid_bodies" not in sdoc.get("extensionsRequired", [])
    lo, hi = gltf.Glb(conv_single.glb).bounds
    assert lo[1] == pytest.approx(0.0, abs=1e-5)
    assert (lo[0] + hi[0]) * 0.5 == pytest.approx(0.0, abs=1e-5)
    assert (lo[2] + hi[2]) * 0.5 == pytest.approx(0.0, abs=1e-5)
    rb_node = sdoc["nodes"][sdoc["scenes"][0]["nodes"][0]]
    assert rb_node["name"] == "fork_obj"
    assert rb_node["extensions"]["KHR_physics_rigid_bodies"]["motion"]["mass"] == pytest.approx(0.16)
    col_node = sdoc["nodes"][rb_node["children"][0]]
    assert col_node["extensions"]["KHR_physics_rigid_bodies"]["collider"]["geometry"] == {
        "node": rb_node["children"][0],
        "convexHull": True,
    }
    assert sdoc["extensions"]["KHR_physics_rigid_bodies"]["physicsMaterials"] == [
        {"staticFriction": 0.35, "dynamicFriction": 0.28, "restitution": 0.12}
    ]

    # 2. Articulated Z-up stage: prismatic drawer, bounded door, unauthored caster spin, fixed part,
    #    and duplicate inner mesh names under distinct RB Xforms.
    art_path = tmp_path / "articulated.usda"
    ast = Usd.Stage.CreateNew(str(art_path))
    UsdGeom.SetStageUpAxis(ast, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(ast, 1.0)
    UsdGeom.Xform.Define(ast, "/Root")

    def make_rb(path: str, mesh_name: str, pos: tuple[float, float, float], mass: float) -> UsdGeom.Xform:
        xf = UsdGeom.Xform.Define(ast, path)
        xf.AddTranslateOp().Set(Gf.Vec3d(*pos))
        UsdPhysics.RigidBodyAPI.Apply(xf.GetPrim())
        UsdPhysics.MassAPI.Apply(xf.GetPrim()).CreateMassAttr(mass)
        c = UsdGeom.Cube.Define(ast, f"{path}/{mesh_name}")
        c.CreateSizeAttr(0.4)
        UsdPhysics.CollisionAPI.Apply(c.GetPrim())
        return xf

    # Static collision shape outside any rigid body must keep its collider extension.
    floor = UsdGeom.Cube.Define(ast, "/Root/Floor")
    floor.CreateSizeAttr(2.0)
    floor.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, -1.0))
    UsdPhysics.CollisionAPI.Apply(floor.GetPrim())

    # Rigid body with explicitly disabled collision must NOT get a fallback collider.
    ghost = UsdGeom.Xform.Define(ast, "/Root/ghost_obj")
    UsdPhysics.RigidBodyAPI.Apply(ghost.GetPrim())
    UsdPhysics.MassAPI.Apply(ghost.GetPrim()).CreateMassAttr(0.5)
    ghost_mesh = UsdGeom.Cube.Define(ast, "/Root/ghost_obj/ghost_mesh")
    ghost_mesh.CreateSizeAttr(0.2)
    UsdPhysics.CollisionAPI.Apply(ghost_mesh.GetPrim()).CreateCollisionEnabledAttr(False)

    body = make_rb("/Root/body_obj", "shared_mesh", (0.0, 0.0, 0.5), 10.0)
    drawer = make_rb("/Root/drawer_obj", "shared_mesh", (0.5, 0.0, 0.5), 2.0)
    door = make_rb("/Root/door_obj", "shared_mesh", (0.0, 0.5, 0.5), 1.5)
    wheel = make_rb("/Root/Left/wheel_obj", "shared_mesh", (0.0, -0.5, 0.2), 0.3)
    wheel2 = make_rb("/Root/Right/wheel_obj", "shared_mesh", (0.0, -0.9, 0.2), 0.3)
    trim = make_rb("/Root/trim_obj", "shared_mesh", (0.0, 0.0, 1.0), 0.2)

    # Displaced prismatic drawer: body0 anchor at (0.25, 0, 0), body1 anchor at (-0.1, 0, 0).
    pj = UsdPhysics.PrismaticJoint.Define(ast, "/Root/j_drawer")
    pj.CreateAxisAttr("X")
    pj.CreateLowerLimitAttr(0.0)
    pj.CreateUpperLimitAttr(0.3)
    pj.CreateLocalPos0Attr(Gf.Vec3f(0.25, 0.0, 0.0))
    pj.CreateLocalPos1Attr(Gf.Vec3f(-0.1, 0.0, 0.0))
    pj.CreateBody0Rel().SetTargets([body.GetPath()])
    pj.CreateBody1Rel().SetTargets([drawer.GetPath()])

    dj = UsdPhysics.RevoluteJoint.Define(ast, "/Root/j_door")
    dj.CreateAxisAttr("Z")
    dj.CreateLowerLimitAttr(0.0)
    dj.CreateUpperLimitAttr(90.0)
    dj.CreateLocalPos0Attr(Gf.Vec3f(0.2, 0.2, 0.0))
    dj.CreateBody0Rel().SetTargets([body.GetPath()])
    dj.CreateBody1Rel().SetTargets([door.GetPath()])

    # Unauthored revolute limits -> None in UsdBindings, axis 0 omitted (free spin) in KHR limits.
    wj = UsdPhysics.RevoluteJoint.Define(ast, "/Root/j_wheel")
    wj.CreateAxisAttr("Z")
    wj.CreateBody0Rel().SetTargets([body.GetPath()])
    wj.CreateBody1Rel().SetTargets([wheel.GetPath()])

    # Active joint with excludeFromArticulation=true must still be exported.
    fj = UsdPhysics.FixedJoint.Define(ast, "/Root/j_trim")
    fj.CreateExcludeFromArticulationAttr(True)
    fj.CreateBody0Rel().SetTargets([body.GetPath()])
    fj.CreateBody1Rel().SetTargets([trim.GetPath()])

    # Disabled joint must NOT be exported.
    off_j = UsdPhysics.PrismaticJoint.Define(ast, "/Root/j_disabled")
    off_j.CreateJointEnabledAttr(False)
    off_j.CreateBody0Rel().SetTargets([body.GetPath()])
    off_j.CreateBody1Rel().SetTargets([wheel2.GetPath()])

    # World-attached joint (only body1 authored) must be exported with a static world anchor.
    world_j = UsdPhysics.FixedJoint.Define(ast, "/Root/j_world")
    world_j.CreateLocalPos0Attr(Gf.Vec3f(0.0, 0.0, 0.5))
    world_j.CreateBody1Rel().SetTargets([body.GetPath()])

    ast.GetRootLayer().Save()

    hero = ingest_usd_hero(art_path, error=0.002, ground_center=True)
    hdoc, _ = gltf.split_glb(hero.glb)
    assert "KHR_physics_rigid_bodies" in hdoc["extensionsUsed"]
    assert "KHR_physics_rigid_bodies" not in hdoc.get("extensionsRequired", [])

    # RB node names must be unique and suffixed when two RB prims share a name (Left/wheel_obj, Right/wheel_obj).
    root_names = [hdoc["nodes"][i]["name"] for i in hdoc["scenes"][0]["nodes"]]
    assert "wheel_obj" in root_names
    assert "wheel_obj_2" in root_names
    assert len(set(root_names)) == len(root_names)

    # Static Floor mesh outside any RB keeps its collider; ghost_mesh with collisionEnabled=false has none.
    nodes_by_name = {n["name"]: n for n in hdoc["nodes"]}
    assert "collider" in nodes_by_name["Floor"]["extensions"]["KHR_physics_rigid_bodies"]
    assert "collider" not in nodes_by_name["ghost_mesh"].get("extensions", {}).get("KHR_physics_rigid_bodies", {})

    # Unauthored wheel revolute limits stay None in bindings.
    bind_joints = {j.joint_id: j for j in hero.bindings.joints}
    assert bind_joints["j_wheel"].lower_limit is None
    assert bind_joints["j_wheel"].upper_limit is None

    # Verify KHR joint definitions and anchor wiring.
    pjoints = hdoc["extensions"]["KHR_physics_rigid_bodies"]["physicsJoints"]
    joint_nodes = {
        n["name"]: n["extensions"]["KHR_physics_rigid_bodies"]["joint"]
        for n in hdoc["nodes"]
        if "joint" in n.get("extensions", {}).get("KHR_physics_rigid_bodies", {})
    }
    assert set(joint_nodes) == {"j_drawer", "j_door", "j_wheel", "j_trim", "j_world"}
    assert "j_disabled" not in joint_nodes
    assert "j_world-world" in nodes_by_name
    drawer_limits = pjoints[joint_nodes["j_drawer"]["joint"]]["limits"]
    assert {"linearAxes": [0], "min": 0.0, "max": 0.3} in drawer_limits
    door_limits = pjoints[joint_nodes["j_door"]["joint"]]["limits"]
    door_ang0 = next(lim for lim in door_limits if lim.get("angularAxes") == [0])
    assert door_ang0["min"] == pytest.approx(0.0)
    assert door_ang0["max"] == pytest.approx(math.pi * 0.5, abs=1e-5)
    wheel_limits = pjoints[joint_nodes["j_wheel"]["joint"]]["limits"]
    assert not any(lim.get("angularAxes") == [0] for lim in wheel_limits)  # free spin
    trim_limits = pjoints[joint_nodes["j_trim"]["joint"]]["limits"]
    assert trim_limits == [
        {"linearAxes": [0, 1, 2], "min": 0.0, "max": 0.0},
        {"angularAxes": [0, 1, 2], "min": 0.0, "max": 0.0},
    ]

    # Verify j_drawer preserves BOTH authored body-0 (0.25, 0, 0) and body-1 (-0.1, 0, 0) local anchors.
    j_drawer_node = nodes_by_name["j_drawer"]
    j_drawer_child = hdoc["nodes"][j_drawer_node["extensions"]["KHR_physics_rigid_bodies"]["joint"]["connectedNode"]]
    assert j_drawer_node["translation"] == pytest.approx([0.25, 0.0, 0.0], abs=1e-5)
    assert j_drawer_child["translation"] == pytest.approx([-0.1, 0.0, 0.0], abs=1e-5)

    # Grounded and survives detail.lighten("low").
    hlo, _ = gltf.Glb(hero.glb).bounds
    assert hlo[1] == pytest.approx(0.0, abs=1e-5)
    low_glb = detail.lighten(hero.glb, "low") if detail.supported(hdoc) else hero.glb
    ldoc, _ = gltf.split_glb(low_glb)
    assert "KHR_physics_rigid_bodies" in ldoc["extensionsUsed"]
    assert len(ldoc["extensions"]["KHR_physics_rigid_bodies"]["physicsJoints"]) == 5

    # embed_physics=False disables KHR emission.
    no_phys_doc, _ = gltf.split_glb(usd_to_glb(single_path, embed_physics=False).glb)
    assert "KHR_physics_rigid_bodies" not in no_phys_doc.get("extensionsUsed", [])


def test_ingest_usd_hero_keeps_512_for_small_prop_and_honors_budget(tmp_path: Path) -> None:
    import io

    from PIL import Image
    from pxr import UsdShade

    rng = np.random.default_rng(7)
    Image.fromarray(rng.integers(0, 256, (1024, 1024, 3), dtype=np.uint8), "RGB").save(tmp_path / "cover.png")
    stage_path = tmp_path / "book.usda"
    st = Usd.Stage.CreateNew(str(stage_path))
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.y)
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    cube = UsdGeom.Cube.Define(st, "/Root/Book")
    cube.CreateSizeAttr(0.2)  # < 0.25 m -> must keep 512px textures, not crush to 128px
    mat = UsdShade.Material.Define(st, "/Root/Looks/cover")
    sh = UsdShade.Shader.Define(st, "/Root/Looks/cover/Surface")
    sh.CreateIdAttr("UsdPreviewSurface")
    tx = UsdShade.Shader.Define(st, "/Root/Looks/cover/Tex")
    tx.CreateIdAttr("UsdUVTexture")
    tx.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath("./cover.png"))
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tx.ConnectableAPI(), "rgb")
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(mat)
    st.GetRootLayer().Save()

    hero = ingest_usd_hero(stage_path)
    model = gltf.Glb(hero.glb)
    with Image.open(io.BytesIO(model.image(0))) as decoded:
        assert decoded.size == (512, 512)
    assert hero.glb == ingest_usd_hero(stage_path, max_texture_size=2048, webp_quality=90, max_texture_mb=8.0).glb
    assert hero.glb != ingest_usd_hero(stage_path, webp_quality=82).glb

    # Larger prop (>= 1.0 m) keeps > 512px under the new default max_texture_size=2048.
    cube.CreateSizeAttr(1.2)
    st.GetRootLayer().Save()
    big_hero = ingest_usd_hero(stage_path)
    with Image.open(io.BytesIO(gltf.Glb(big_hero.glb).image(0))) as decoded:
        assert decoded.size == (1024, 1024)

    cube.CreateSizeAttr(0.2)
    st.GetRootLayer().Save()
    tight = ingest_usd_hero(stage_path, max_texture_mb=0.08)
    tight_model = gltf.Glb(tight.glb)
    with Image.open(io.BytesIO(tight_model.image(0))) as decoded:
        assert max(decoded.size) <= 256
    assert len(tight_model.image(0)) <= 80_000
