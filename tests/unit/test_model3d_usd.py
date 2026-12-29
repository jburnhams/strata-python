"""Unit tests for OpenUSD adapters, coordinate transforms, hollow drawers, and stage validation (`model3d.usd`)."""

from __future__ import annotations

from pathlib import Path

import pytest
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdSemantics

from strata_python.model3d import gltf
from strata_python.model3d.usd import (
    CoordinateFrame,
    WorldStageBuilding,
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
    # Test write_world_stage overwrite too.
    write_world_stage(stage_path, buildings=[])
    assert slice_world_stage(stage_path).building_ids == []
    with pytest.raises(ValueError, match="Could not open"):
        validate_stage(tmp_path / "nonexistent.usda")
    with pytest.raises(ValueError, match="Could not open"):
        usd_to_glb(tmp_path / "nonexistent.usda")
    with pytest.raises(ValueError, match="Could not open"):
        slice_world_stage(tmp_path / "nonexistent.usda")
