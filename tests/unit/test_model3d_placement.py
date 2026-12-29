"""Unit tests for placement contracts, Scene Synthesizer adapter, cabinet swap, moves, and BDDL."""

from __future__ import annotations

import pytest

from strata_python.model3d.placement import (
    BuildingState,
    CapacityShortfallError,
    ContainerState,
    DeterministicPlacementBackend,
    PlacedItemSpec,
    PlacementConstraint,
    PlacementItemSpec,
    PlacementRequest,
    PlacementResult,
    SceneSynthesizerAdapter,
    UsableVolume,
    WorldStateSnapshot,
    evaluate_bddl,
    move_item,
    swap_cabinet,
)


def _fork_specs(count: int = 6) -> list[PlacementItemSpec]:
    return [
        PlacementItemSpec(
            instance_id=f"urn:strata:instance:fork-{7841 + i}",
            concept_id="urn:strata:concept:fork",
            name=f"Fork #{i + 1}",
            size_m=(0.04, 0.02, 0.18),
        )
        for i in range(count)
    ]


def _snapshot() -> WorldStateSnapshot:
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
    dc = ContainerState(
        instance_id="urn:strata:instance:drawer-cottage",
        concept_id="urn:strata:concept:drawer",
        cabinet_instance_id="urn:strata:instance:cabinet-cottage",
        name="Unpopulated Drawer",
        usable_volume=UsableVolume(center=(0.0, 0.24, 0.0), size=(0.66, 0.16, 0.42)),
        contents_known=False,
    )
    req = PlacementRequest(
        request_id="init-42",
        container_id=d42.instance_id,
        usable_volume=d42.usable_volume,
        items=_fork_specs(6),
    )
    packed = DeterministicPlacementBackend().place(req)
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
                containers={dc.instance_id: dc},
            ),
        },
        items=packed.placements,
    )


def test_deterministic_packer_wrapping_and_shortfalls() -> None:
    backend = DeterministicPlacementBackend()
    req = PlacementRequest(
        request_id="tight",
        container_id="d1",
        usable_volume=UsableVolume(center=(0.0, 0.1, 0.0), size=(0.20, 0.10, 0.25)),
        items=[
            PlacementItemSpec(instance_id="a", concept_id="c", name="A", size_m=(0.08, 0.04, 0.10)),
            PlacementItemSpec(instance_id="b", concept_id="c", name="B", size_m=(0.08, 0.04, 0.10)),
            PlacementItemSpec(instance_id="c", concept_id="c", name="C", size_m=(0.08, 0.04, 0.10)),  # wraps row 2
            PlacementItemSpec(instance_id="huge", concept_id="c", name="Huge", size_m=(0.50, 0.04, 0.10)),
            PlacementItemSpec(instance_id="overflow", concept_id="c", name="Overflow", size_m=(0.18, 0.04, 0.18)),
        ],
        constraints=[PlacementConstraint(relation="inside", item_instance_id="huge", target_container_id="d1")],
        spacing_m=0.02,
    )
    res = backend.place(req)
    assert not res.ok
    assert [p.instance_id for p in res.placements] == ["a", "b", "c"]
    assert {s.instance_id for s in res.shortfalls} == {"huge", "overflow"}
    assert len(res.unresolved_constraints) == 1


def test_scene_synthesizer_adapter_absent_and_injected(monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib

    real_import = importlib.import_module

    def block_scene_synth(name: str, package: str | None = None):
        if name == "scene_synthesizer":
            raise ImportError("simulated missing scene_synthesizer")
        return real_import(name, package)

    monkeypatch.setattr(importlib, "import_module", block_scene_synth)
    req = PlacementRequest(
        request_id="ss",
        container_id="d1",
        usable_volume=UsableVolume(center=(0.0, 0.2, 0.0), size=(0.5, 0.2, 0.5)),
        items=_fork_specs(2),
        constraints=[
            PlacementConstraint(
                relation="inside", item_instance_id="urn:strata:instance:fork-7841", target_container_id="d1"
            )
        ],
    )
    absent = SceneSynthesizerAdapter()
    assert not absent.is_available()
    absent_res = absent.place(req)
    assert not absent_res.ok
    assert len(absent_res.shortfalls) == 2
    assert "not installed" in absent_res.shortfalls[0].reason

    def fake_synth(r: PlacementRequest) -> PlacementResult:
        out = DeterministicPlacementBackend().place(r)
        return out.model_copy(update={"backend": "scene-synthesizer"})

    injected = SceneSynthesizerAdapter(synthesizer_fn=fake_synth)
    assert injected.is_available()
    ok_res = injected.place(req)
    assert ok_res.ok
    assert ok_res.backend == "scene-synthesizer"
    assert len(ok_res.placements) == 2


def test_queries_swap_move_and_bddl() -> None:
    snap = _snapshot()
    assert {b.building_id for b in snap.buildings_with_room("kitchen")} == {"house_42", "house_43"}
    assert snap.container_status("house_42", "urn:strata:instance:drawer-4201").status == "populated"
    assert snap.container_status("house_42", "urn:strata:instance:drawer-4201").travel_m == pytest.approx(0.14)
    assert snap.container_status("house_43", "urn:strata:instance:drawer-4301").status == "empty"
    assert snap.container_status("cottage_1", "urn:strata:instance:drawer-cottage").status == "unknown"

    # Compatible swap keeps 6 forks and 0.4 openness.
    bigger = ContainerState(
        instance_id="urn:strata:instance:drawer-9901",
        concept_id="urn:strata:concept:drawer",
        cabinet_instance_id="urn:strata:instance:cabinet-9901",
        name="Wide Drawer",
        usable_volume=UsableVolume(center=(0.0, 0.24, 0.0), size=(0.90, 0.18, 0.50)),
        upper_limit_m=0.40,
    )
    swapped = swap_cabinet(snap, "house_42", "urn:strata:instance:drawer-4201", bigger)
    assert swapped.revision == "v2"
    st = swapped.container_status("house_42", "urn:strata:instance:drawer-9901")
    assert st.status == "populated"
    assert len(st.item_ids) == 6
    assert st.openness == pytest.approx(0.4)
    assert st.travel_m == pytest.approx(0.16)

    # Undersized swap raises structured CapacityShortfallError.
    tiny = ContainerState(
        instance_id="urn:strata:instance:drawer-tiny",
        concept_id="urn:strata:concept:drawer",
        cabinet_instance_id="urn:strata:instance:cabinet-tiny",
        name="Tiny Drawer",
        usable_volume=UsableVolume(center=(0.0, 0.1, 0.0), size=(0.10, 0.10, 0.10)),
    )
    with pytest.raises(CapacityShortfallError, match="cannot fit") as exc_info:
        swap_cabinet(snap, "house_42", "urn:strata:instance:drawer-4201", tiny)
    assert len(exc_info.value.shortfalls) == 6

    # Move one fork to house 43.
    moved = move_item(snap, "urn:strata:instance:fork-7841", "house_43", "urn:strata:instance:drawer-4301")
    assert moved.revision == "v2"
    assert moved.find_duplicate_ids() == []
    assert len(moved.container_status("house_42", "urn:strata:instance:drawer-4201").item_ids) == 5
    assert moved.container_status("house_43", "urn:strata:instance:drawer-4301").item_ids == [
        "urn:strata:instance:fork-7841"
    ]
    with pytest.raises(KeyError, match="not found"):
        move_item(snap, "ghost", "house_43", "urn:strata:instance:drawer-4301")

    # BDDL evaluation covers inside, not, open, missing, and unsupported predicates.
    report = evaluate_bddl(
        moved,
        [
            "(inside urn:strata:instance:fork-7841 urn:strata:instance:drawer-4301)",
            "(not (inside urn:strata:instance:fork-7841 urn:strata:instance:drawer-4201))",
            "(open urn:strata:instance:drawer-4201)",
            "(not (open urn:strata:instance:drawer-4301))",
            "(inside missing urn:strata:instance:drawer-4301)",
        ],
    )
    assert not report.satisfied
    assert report.results["(inside urn:strata:instance:fork-7841 urn:strata:instance:drawer-4301)"] is True
    assert report.results["(inside missing urn:strata:instance:drawer-4301)"] is False

    unsup = evaluate_bddl(moved, ["(sliced apple)"])
    assert not unsup.satisfied
    assert unsup.unsupported == ["(sliced apple)"]
    with pytest.raises(ValueError, match="Malformed"):
        evaluate_bddl(moved, ["not-a-predicate"])

    # Duplicate ID detection on manually constructed invalid snapshot.
    dup = PlacedItemSpec(
        instance_id="urn:strata:instance:fork-7841",
        concept_id="urn:strata:concept:fork",
        name="Dup",
        container_id="urn:strata:instance:drawer-4201",
        relation="inside",
        local_pos=(0.0, 0.22, 0.0),
        size_m=(0.03, 0.02, 0.18),
    )
    bad_snap = snap.model_copy(update={"items": [*snap.items, dup]})
    assert bad_snap.find_duplicate_ids() == ["urn:strata:instance:fork-7841"]


def test_placement_review_regressions() -> None:
    # Non-positive dimensions are rejected at validation time.
    with pytest.raises(ValueError, match="strictly positive"):
        UsableVolume(center=(0.0, 0.0, 0.0), size=(0.0, 0.1, 0.1))
    with pytest.raises(ValueError, match="strictly positive"):
        PlacementItemSpec(instance_id="bad", concept_id="c", name="Bad", size_m=(0.1, -0.01, 0.1))
    with pytest.raises(ValueError, match="strictly positive"):
        PlacedItemSpec(
            instance_id="bad",
            concept_id="c",
            name="Bad",
            container_id="d1",
            relation="inside",
            local_pos=(0.0, 0.0, 0.0),
            size_m=(0.1, 0.1, 0.0),
        )

    # Tight unrounded dimensions stay exact inside usable_volume.
    tight_req = PlacementRequest(
        request_id="tight-exact",
        container_id="d-tight",
        usable_volume=UsableVolume(center=(0.0, 0.00002, 0.0), size=(0.00004, 0.00004, 0.00004)),
        items=[PlacementItemSpec(instance_id="pin", concept_id="c", name="Pin", size_m=(0.00004, 0.00004, 0.00004))],
        spacing_m=0.0,
    )
    tight_res = DeterministicPlacementBackend().place(tight_req)
    assert tight_res.ok
    assert tight_req.usable_volume.contains(tight_res.placements[0].local_pos, eps=0.0)

    # min_clearance_m is enforced against container walls and between items.
    clearance_req = PlacementRequest(
        request_id="clear",
        container_id="d-clear",
        usable_volume=UsableVolume(center=(0.0, 0.05, 0.0), size=(0.30, 0.10, 0.30)),
        items=[
            PlacementItemSpec(instance_id="i1", concept_id="c", name="I1", size_m=(0.08, 0.04, 0.08)),
            PlacementItemSpec(instance_id="i2", concept_id="c", name="I2", size_m=(0.08, 0.04, 0.08)),
        ],
        constraints=[
            PlacementConstraint(
                relation="inside",
                item_instance_id="i1",
                target_container_id="d-clear",
                min_clearance_m=0.04,
            ),
            PlacementConstraint(
                relation="inside",
                item_instance_id="i2",
                target_container_id="d-clear",
                min_clearance_m=0.04,
            ),
        ],
        spacing_m=0.0,
    )
    clear_res = DeterministicPlacementBackend().place(clearance_req)
    assert clear_res.ok
    p1, p2 = clear_res.placements
    assert abs(p2.local_pos[0] - p1.local_pos[0]) >= 0.08 + 0.04 - 1e-9

    # Failed clearance when margin leaves no room for item.
    impossible_clear = clearance_req.model_copy(
        update={
            "constraints": [
                PlacementConstraint(
                    relation="inside",
                    item_instance_id="i1",
                    target_container_id="d-clear",
                    min_clearance_m=0.12,
                )
            ]
        }
    )
    imp_res = DeterministicPlacementBackend().place(impossible_clear)
    assert not imp_res.ok
    assert imp_res.unresolved_constraints

    # swap_cabinet rejects colliding replacement container IDs and preserves ontop relation + contents_known.
    snap = _snapshot()
    other_container = ContainerState(
        instance_id="urn:strata:instance:drawer-4202",
        concept_id="urn:strata:concept:drawer",
        cabinet_instance_id="urn:strata:instance:cabinet-4202",
        name="Second Drawer",
        usable_volume=UsableVolume(center=(0.0, 0.24, 0.0), size=(0.80, 0.20, 0.50)),
    )
    snap_two = snap.model_copy(
        deep=True,
        update={
            "buildings": {
                **snap.buildings,
                "house_42": snap.buildings["house_42"].model_copy(
                    update={
                        "containers": {
                            **snap.buildings["house_42"].containers,
                            other_container.instance_id: other_container,
                        }
                    }
                ),
            }
        },
    )
    with pytest.raises(ValueError, match="collides"):
        swap_cabinet(snap_two, "house_42", "urn:strata:instance:drawer-4201", other_container)

    # Put an ontop item on drawer-4201, swap, and verify relation + snapshot isolation.
    ontop_snap = move_item(
        snap, "urn:strata:instance:fork-7841", "house_42", "urn:strata:instance:drawer-4201", relation="ontop"
    )
    assert ontop_snap.items[0].container_id == "urn:strata:instance:drawer-4201"
    # Original snapshot untouched (deep copy isolation).
    assert snap.buildings["house_42"].containers["urn:strata:instance:drawer-4201"].openness == pytest.approx(0.4)
    replacement = ContainerState(
        instance_id="urn:strata:instance:drawer-9902",
        concept_id="urn:strata:concept:drawer",
        cabinet_instance_id="urn:strata:instance:cabinet-9902",
        name="New Drawer",
        usable_volume=UsableVolume(center=(0.0, 0.24, 0.0), size=(0.90, 0.18, 0.50)),
        contents_known=False,
    )
    swapped = swap_cabinet(ontop_snap, "house_42", "urn:strata:instance:drawer-4201", replacement)
    assert swapped.buildings["house_42"].containers["urn:strata:instance:drawer-9902"].contents_known is True
    swapped_ontop = next(i for i in swapped.items if i.instance_id == "urn:strata:instance:fork-7841")
    assert swapped_ontop.relation == "ontop"
    assert swapped_ontop.container_id == "urn:strata:instance:drawer-9902"

    # Moving an item into a container with contents_known=False preserves unknown state.
    moved_unknown = move_item(snap, "urn:strata:instance:fork-7841", "cottage_1", "urn:strata:instance:drawer-cottage")
    assert moved_unknown.container_status("cottage_1", "urn:strata:instance:drawer-cottage").status == "unknown"

    # Incomplete backend result raises CapacityShortfallError.
    class DroppingBackend:
        name = "dropping"

        def place(self, request: PlacementRequest) -> PlacementResult:
            return PlacementResult(
                backend=self.name, placements=DeterministicPlacementBackend().place(request).placements[:-1]
            )

    with pytest.raises(CapacityShortfallError, match="incomplete/mismatched"):
        swap_cabinet(snap, "house_42", "urn:strata:instance:drawer-4201", replacement, backend=DroppingBackend())
    with pytest.raises(CapacityShortfallError, match="incomplete/mismatched"):
        move_item(
            snap,
            "urn:strata:instance:fork-7841",
            "house_43",
            "urn:strata:instance:drawer-4301",
            backend=DroppingBackend(),
        )
