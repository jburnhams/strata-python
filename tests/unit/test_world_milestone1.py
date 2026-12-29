"""Milestone 1 interoperability test suite covering all 8 pass conditions in `docs/world-plan.md`."""

from __future__ import annotations

from pathlib import Path

import pytest
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdSemantics

from strata_python.model3d import gltf
from strata_python.model3d.placement import (
    BuildingState,
    CapacityShortfallError,
    ContainerState,
    DeterministicPlacementBackend,
    PlacementConstraint,
    PlacementItemSpec,
    PlacementRequest,
    SceneSynthesizerAdapter,
    UsableVolume,
    WorldStateSnapshot,
    evaluate_bddl,
    move_item,
    swap_cabinet,
)
from strata_python.model3d.usd import (
    WorldStageBuilding,
    glb_to_usd,
    pack_minimal_glb_box,
    to_engine_axis,
    to_engine_pos,
    usd_to_glb,
    validate_stage,
    write_world_stage,
)


def _fork_items(n: int = 6) -> list[PlacementItemSpec]:
    return [
        PlacementItemSpec(
            instance_id=f"urn:strata:instance:fork-{7841 + i}",
            concept_id="urn:strata:concept:fork",
            name=f"Stainless Fork #{i + 1}",
            size_m=(0.04, 0.02, 0.18),
        )
        for i in range(n)
    ]


def _make_world_snapshot() -> WorldStateSnapshot:
    d42 = ContainerState(
        instance_id="urn:strata:instance:drawer-4201",
        concept_id="urn:strata:concept:drawer",
        cabinet_instance_id="urn:strata:instance:cabinet-4201",
        name="Oak Drawer",
        usable_volume=UsableVolume(center=(0.0, 0.24, 0.0), size=(0.76, 0.16, 0.46)),
        lower_limit_m=0.0,
        upper_limit_m=0.35,
        openness=0.4,
    )
    d43 = ContainerState(
        instance_id="urn:strata:instance:drawer-4301",
        concept_id="urn:strata:concept:drawer",
        cabinet_instance_id="urn:strata:instance:cabinet-4301",
        name="Painted Drawer",
        usable_volume=UsableVolume(center=(0.0, 0.24, 0.0), size=(0.66, 0.16, 0.42)),
        lower_limit_m=0.0,
        upper_limit_m=0.28,
        openness=0.0,
    )
    d_cottage = ContainerState(
        instance_id="urn:strata:instance:drawer-cottage",
        concept_id="urn:strata:concept:drawer",
        cabinet_instance_id="urn:strata:instance:cabinet-cottage",
        name="Unpopulated Drawer",
        usable_volume=UsableVolume(center=(0.0, 0.24, 0.0), size=(0.66, 0.16, 0.42)),
        contents_known=False,
    )
    packed = DeterministicPlacementBackend().place(
        PlacementRequest(
            request_id="seed-h42",
            container_id=d42.instance_id,
            usable_volume=d42.usable_volume,
            items=_fork_items(6),
        )
    )
    assert packed.ok
    return WorldStateSnapshot(
        revision="v1",
        buildings={
            "house_42": BuildingState(
                building_id="house_42",
                name="42 Market Row",
                rooms=["hallway", "kitchen"],
                containers={d42.instance_id: d42},
            ),
            "house_43": BuildingState(
                building_id="house_43",
                name="43 Market Row",
                rooms=["hallway", "kitchen"],
                containers={d43.instance_id: d43},
            ),
            "cottage_1": BuildingState(
                building_id="cottage_1",
                name="Meadow Cottage",
                rooms=["hallway", "main_room"],
                contents_known=False,
                containers={d_cottage.instance_id: d_cottage},
            ),
        },
        items=packed.placements,
    )


def test_m1_1_query_without_rendering() -> None:
    snap = _make_world_snapshot()
    kitchens = {b.building_id for b in snap.buildings_with_room("kitchen")}
    assert kitchens == {"house_42", "house_43"}
    assert snap.container_status("house_42", "urn:strata:instance:drawer-4201").status == "populated"
    assert snap.container_status("house_43", "urn:strata:instance:drawer-4301").status == "empty"
    assert snap.container_status("cottage_1", "urn:strata:instance:drawer-cottage").status == "unknown"


def test_m1_2_independent_usd_reader(tmp_path: Path) -> None:
    house_usd = tmp_path / "assets" / "house.usda"
    glb_to_usd(pack_minimal_glb_box(), house_usd, concept_id="urn:strata:concept:house")
    stage_path = write_world_stage(
        tmp_path / "market.usda",
        buildings=[
            WorldStageBuilding(
                building_id="house_42",
                instance_id="urn:strata:instance:bldg-house-42",
                concept_id="urn:strata:concept:house",
                asset_rel_path="./assets/house.usda",
            )
        ],
    )
    # Stock OpenUSD reader opens cleanly with zero Etch plugins and resolves relative refs.
    stock_stage = Usd.Stage.Open(str(stage_path.resolve()))
    assert stock_stage is not None
    assert stock_stage.GetPrimAtPath("/World/house_42").IsValid()
    assert validate_stage(stock_stage).ok


def test_m1_3_semantic_binding_unique_under_instancing(tmp_path: Path) -> None:
    fork_usd = tmp_path / "assets" / "fork.usda"
    glb_to_usd(
        pack_minimal_glb_box(width=0.03, height=0.02, depth=0.18), fork_usd, concept_id="urn:strata:concept:fork"
    )
    stage_path = tmp_path / "cutlery.usda"
    stage = Usd.Stage.CreateNew(str(stage_path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    for i in range(6):
        xf = UsdGeom.Xform.Define(stage, f"/Drawer/Fork_{i}")
        xf.GetPrim().GetReferences().AddReference("./assets/fork.usda")
        xf.GetPrim().SetInstanceable(True)
        xf.GetPrim().CreateAttribute("strata:instanceId", Sdf.ValueTypeNames.String).Set(
            f"urn:strata:instance:fork-{7841 + i}"
        )
        UsdSemantics.LabelsAPI.Apply(xf.GetPrim(), "strata").CreateLabelsAttr().Set(["urn:strata:concept:fork"])
    stage.GetRootLayer().Save()

    assert validate_stage(stage_path).ok
    conv = usd_to_glb(stage_path)
    fork_ids = [
        b.instance_id
        for b in conv.bindings.instances
        if b.instance_id and b.instance_id.startswith("urn:strata:instance:fork-")
    ]
    assert len(fork_ids) == 6
    assert len(set(fork_ids)) == 6


def test_m1_4_swap_generator_backends(monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib

    real_import = importlib.import_module
    monkeypatch.setattr(
        importlib,
        "import_module",
        lambda name, package=None: (
            (_ for _ in ()).throw(ImportError("absent")) if name == "scene_synthesizer" else real_import(name, package)
        ),
    )
    items = _fork_items(6)
    req = PlacementRequest(
        request_id="swap-gen",
        container_id="urn:strata:instance:drawer-4201",
        usable_volume=UsableVolume(center=(0.0, 0.24, 0.0), size=(0.76, 0.16, 0.46)),
        items=items,
        constraints=[
            PlacementConstraint(
                relation="inside",
                item_instance_id=items[0].instance_id,
                target_container_id="urn:strata:instance:drawer-4201",
            )
        ],
    )
    in_house = DeterministicPlacementBackend().place(req)
    assert in_house.ok
    assert len(in_house.placements) == 6

    absent = SceneSynthesizerAdapter().place(req)
    assert not absent.ok
    assert len(absent.shortfalls) == 6

    synth = SceneSynthesizerAdapter(
        synthesizer_fn=lambda r: (
            DeterministicPlacementBackend().place(r).model_copy(update={"backend": "scene-synthesizer"})
        )
    ).place(req)
    assert synth.ok
    assert synth.backend == "scene-synthesizer"
    assert len(synth.placements) == 6


def test_m1_5_swap_cabinet_compatible_and_undersized() -> None:
    snap = _make_world_snapshot()
    compat = ContainerState(
        instance_id="urn:strata:instance:drawer-compat",
        concept_id="urn:strata:concept:drawer",
        cabinet_instance_id="urn:strata:instance:cabinet-compat",
        name="Compatible Drawer",
        usable_volume=UsableVolume(center=(0.0, 0.24, 0.0), size=(0.82, 0.18, 0.48)),
        upper_limit_m=0.40,
    )
    swapped = swap_cabinet(snap, "house_42", "urn:strata:instance:drawer-4201", compat)
    st = swapped.container_status("house_42", "urn:strata:instance:drawer-compat")
    assert len(st.item_ids) == 6
    assert st.openness == pytest.approx(0.4)
    assert st.travel_m == pytest.approx(0.16)

    undersized = ContainerState(
        instance_id="urn:strata:instance:drawer-small",
        concept_id="urn:strata:concept:drawer",
        cabinet_instance_id="urn:strata:instance:cabinet-small",
        name="Tiny Drawer",
        usable_volume=UsableVolume(center=(0.0, 0.12, 0.0), size=(0.12, 0.12, 0.12)),
    )
    with pytest.raises(CapacityShortfallError):
        swap_cabinet(snap, "house_42", "urn:strata:instance:drawer-4201", undersized)


def test_m1_6_persist_move_revision() -> None:
    snap = _make_world_snapshot()
    rev2 = move_item(snap, "urn:strata:instance:fork-7841", "house_43", "urn:strata:instance:drawer-4301")
    assert rev2.revision != snap.revision
    assert rev2.find_duplicate_ids() == []
    assert len(rev2.container_status("house_42", "urn:strata:instance:drawer-4201").item_ids) == 5
    assert rev2.container_status("house_43", "urn:strata:instance:drawer-4301").item_ids == [
        "urn:strata:instance:fork-7841"
    ]
    # Original immutable snapshot stays intact.
    assert len(snap.container_status("house_42", "urn:strata:instance:drawer-4201").item_ids) == 6


def test_m1_7_runtime_conversion_matches_units_axes_joints_and_colliders(tmp_path: Path) -> None:
    path = tmp_path / "drawer_zup.usda"
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    drawer = UsdGeom.Mesh.Define(stage, "/Root/drawer_01")
    drawer.CreatePointsAttr(
        [Gf.Vec3f(-0.4, -0.25, 0.0), Gf.Vec3f(0.4, -0.25, 0.0), Gf.Vec3f(0.4, 0.25, 0.18), Gf.Vec3f(-0.4, 0.25, 0.18)]
    )
    drawer.CreateFaceVertexCountsAttr([4])
    drawer.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    drawer.GetPrim().CreateAttribute("physics:approximation", Sdf.ValueTypeNames.Token).Set("sdf")
    drawer.GetPrim().CreateAttribute("strata:instanceId", Sdf.ValueTypeNames.String).Set(
        "urn:strata:instance:drawer-4201"
    )
    pj = UsdPhysics.PrismaticJoint.Define(stage, "/Root/slide")
    pj.CreateAxisAttr("X")
    pj.CreateLowerLimitAttr(0.0)
    pj.CreateUpperLimitAttr(0.35)
    stage.GetRootLayer().Save()

    conv = usd_to_glb(path)
    doc, _ = gltf.split_glb(conv.glb)
    assert doc["asset"]["version"] == "2.0"
    joint = conv.bindings.joints[0]
    assert joint.axis == (1.0, 0.0, 0.0)
    assert to_engine_axis(joint.axis) == (-1.0, 0.0, 0.0)
    assert to_engine_pos((1.0, 0.0, 2.0)) == (-1.0, 0.0, 2.0)
    assert (joint.lower_limit, joint.upper_limit) == pytest.approx((0.0, 0.35))
    drawer_b = next(i for i in conv.bindings.instances if len(i.colliders) == 5)
    assert drawer_b.usable_volume is not None


def test_m1_8_bddl_goal_before_and_after_across_compatible_cabinets() -> None:
    empty_snap = _make_world_snapshot().model_copy(update={"items": []})
    goal = ["(inside urn:strata:instance:fork-7841 urn:strata:instance:drawer-4201)"]
    assert not evaluate_bddl(empty_snap, goal).satisfied

    populated = _make_world_snapshot()
    assert evaluate_bddl(populated, goal).satisfied

    alt = ContainerState(
        instance_id="urn:strata:instance:drawer-alt",
        concept_id="urn:strata:concept:drawer",
        cabinet_instance_id="urn:strata:instance:cabinet-alt",
        name="Alt Drawer",
        usable_volume=UsableVolume(center=(0.0, 0.24, 0.0), size=(0.80, 0.18, 0.48)),
    )
    swapped = swap_cabinet(populated, "house_42", "urn:strata:instance:drawer-4201", alt)
    assert evaluate_bddl(swapped, ["(inside urn:strata:instance:fork-7841 urn:strata:instance:drawer-alt)"]).satisfied
