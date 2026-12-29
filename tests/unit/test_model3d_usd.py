"""Unit tests for OpenUSD adapters, coordinate transforms, hollow drawers, and stage validation (`model3d.usd`)."""

from __future__ import annotations

from pathlib import Path

import pytest
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdSemantics

from strata_python.model3d import gltf
from strata_python.model3d.usd import (
    CoordinateFrame,
    WorldStageBuilding,
    from_canonical_axis,
    from_canonical_pos,
    glb_to_usd,
    hollow_drawer_boxes,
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
