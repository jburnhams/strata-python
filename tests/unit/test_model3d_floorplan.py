"""Unit tests for the unified floorplan schema (`strata_python.model3d.floorplan`)."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from strata_python.model3d.floorplan import (
    FloorplanDocument,
    OpeningSpec,
    RoomSpec,
    WallSpec,
    rectangular_floorplan,
)


def _rooms() -> list[RoomSpec]:
    return [
        RoomSpec(
            id="hallway",
            concept_id="urn:strata:concept:hallway",
            name="Hallway",
            x=0.0,
            z=1.9,
            width_m=6.4,
            depth_m=3.8,
            floor_colour="#b99e7e",
            wall_colour="#efe7da",
        ),
        RoomSpec(
            id="kitchen",
            concept_id="urn:strata:concept:kitchen",
            name="Kitchen",
            x=0.0,
            z=-1.9,
            width_m=6.4,
            depth_m=3.8,
            floor_colour="#d7d2c6",
            wall_colour="#e5e9e2",
        ),
    ]


def test_rectangular_floorplan_walls_openings_doorways_and_roundtrip() -> None:
    plan = rectangular_floorplan(
        plan_id="house_42",
        name="42 Market Row",
        width_m=6.4,
        depth_m=7.6,
        rooms=_rooms(),
        split_z=0.0,
        front_windows=(-1.9, 1.9),
        back_windows=(0.0,),
        side_windows=(-1.5, 1.5),
    )

    boxes = plan.wall_boxes()
    assert any(b.is_lintel and b.wall_id == "wall_south" for b in boxes)
    assert any(b.is_lintel and b.wall_id == "wall_partition" for b in boxes)
    assert any(b.is_sill and b.wall_id == "wall_north" for b in boxes)
    assert any(b.wall_id == "wall_east" and b.width_m == pytest.approx(0.16) for b in boxes)

    openings = plan.opening_boxes()
    assert len(openings) == 9
    assert {o.kind for o in openings} == {"door", "window"}

    doorways = plan.doorways()
    assert len(doorways) == 2
    assert plan.portals() == doorways  # the old name
    ext = next(p for p in doorways if p.kind == "exterior_door")
    intr = next(p for p in doorways if p.kind == "interior_door")
    assert ext.local_pos == (0.0, 0.0, 3.8)
    assert ext.normal == (0.0, 0.0, 1.0)
    assert intr.local_pos == (0.0, 0.0, 0.0)

    assert len(plan.exterior_openings("pz")) == 3
    assert len(plan.exterior_openings("nz")) == 1
    assert len(plan.exterior_openings("px")) == 2
    assert len(plan.exterior_openings("nx")) == 2

    hall = plan.room_at(0.0, 2.0)
    kitchen = plan.room_at(0.0, -2.0)
    assert hall is not None
    assert hall.id == "hallway"
    assert kitchen is not None
    assert kitchen.id == "kitchen"
    assert plan.room_at(20.0, 0.0) is None

    reloaded = FloorplanDocument.from_json(plan.to_json())
    assert reloaded == plan


def test_diagonal_wall_and_validation_errors() -> None:
    room = _rooms()[0]
    diag = FloorplanDocument(
        id="diag",
        name="Diagonal Room",
        width_m=8.0,
        depth_m=8.0,
        rooms=[room],
        walls=[
            WallSpec(
                id="w_diag",
                start=(0.0, 0.0),
                end=(4.0, 4.0),
                exterior=True,
                room_ids=("hallway",),
                openings=[OpeningSpec(id="arch", kind="archway", width_m=1.2, height_m=3.0)],
            )
        ],
        exit_door_pos=(2.0, 0.0, 2.0),
        spawn_pos=(0.0, 1.55, 0.0),
    )
    boxes = diag.wall_boxes()
    assert len(boxes) == 2
    assert boxes[0].yaw_deg == pytest.approx(-45.0)
    assert not any(b.is_lintel for b in boxes)
    assert diag.doorways()[0].kind == "exterior_door"

    # Reversed exterior wall normal flips outward away from origin.
    rev = FloorplanDocument(
        id="rev",
        name="Reversed",
        width_m=6.0,
        depth_m=6.0,
        rooms=[room],
        walls=[
            WallSpec(
                id="w_south_rev",
                start=(3.0, 3.0),
                end=(-3.0, 3.0),
                exterior=True,
                openings=[OpeningSpec(id="d", kind="door", width_m=1.0, height_m=2.0)],
            )
        ],
        exit_door_pos=(0.0, 0.0, 3.0),
        spawn_pos=(0.0, 1.55, 2.0),
    )
    assert rev.doorways()[0].normal == (0.0, 0.0, 1.0)

    with pytest.raises(ValidationError, match="positive length"):
        WallSpec(id="zero", start=(1.0, 1.0), end=(1.0, 1.0))

    with pytest.raises(ValidationError, match="Duplicate opening"):
        WallSpec(
            id="dup",
            start=(0.0, 0.0),
            end=(4.0, 0.0),
            openings=[
                OpeningSpec(id="a", kind="door", offset_m=-1.0, width_m=0.8, height_m=2.0),
                OpeningSpec(id="a", kind="door", offset_m=1.0, width_m=0.8, height_m=2.0),
            ],
        )

    with pytest.raises(ValidationError, match="exceeds bounds"):
        WallSpec(
            id="oob",
            start=(0.0, 0.0),
            end=(2.0, 0.0),
            openings=[OpeningSpec(id="wide", kind="door", width_m=3.0, height_m=2.0)],
        )

    with pytest.raises(ValidationError, match="exceeds height"):
        WallSpec(
            id="tall",
            start=(0.0, 0.0),
            end=(4.0, 0.0),
            height_m=2.5,
            openings=[OpeningSpec(id="win", kind="window", width_m=1.0, height_m=2.0, sill_m=1.0)],
        )

    with pytest.raises(ValidationError, match="overlap"):
        WallSpec(
            id="ov",
            start=(0.0, 0.0),
            end=(4.0, 0.0),
            openings=[
                OpeningSpec(id="a", kind="door", offset_m=0.0, width_m=1.2, height_m=2.0),
                OpeningSpec(id="b", kind="window", offset_m=0.5, width_m=1.0, height_m=1.0, sill_m=1.0),
            ],
        )

    with pytest.raises(ValidationError, match="Duplicate room id"):
        FloorplanDocument(
            id="dup_r",
            name="Dup",
            width_m=4.0,
            depth_m=4.0,
            rooms=[room, room],
            exit_door_pos=(0.0, 0.0, 2.0),
            spawn_pos=(0.0, 1.55, 0.0),
        )

    w = WallSpec(id="w1", start=(0.0, 0.0), end=(2.0, 0.0))
    with pytest.raises(ValidationError, match="Duplicate wall id"):
        FloorplanDocument(
            id="dup_w",
            name="Dup",
            width_m=4.0,
            depth_m=4.0,
            rooms=[room],
            walls=[w, w],
            exit_door_pos=(0.0, 0.0, 2.0),
            spawn_pos=(0.0, 1.55, 0.0),
        )

    with pytest.raises(ValidationError, match="unknown room"):
        FloorplanDocument(
            id="bad_ref",
            name="Bad",
            width_m=4.0,
            depth_m=4.0,
            rooms=[room],
            walls=[WallSpec(id="w1", start=(0.0, 0.0), end=(2.0, 0.0), room_ids=("ghost",))],
            exit_door_pos=(0.0, 0.0, 2.0),
            spawn_pos=(0.0, 1.55, 0.0),
        )


def test_tiny_openings_and_colliding_keys() -> None:
    room = _rooms()[0]
    tiny = FloorplanDocument(
        id="tiny",
        name="Tiny",
        width_m=4.0,
        depth_m=4.0,
        rooms=[room],
        walls=[
            WallSpec(
                id="w",
                start=(-2.0, 0.0),
                end=(2.0, 0.0),
                openings=[OpeningSpec(id="slit", kind="window", width_m=0.000051, height_m=0.5, sill_m=0.00014)],
            )
        ],
        exit_door_pos=(0.0, 0.0, 2.0),
        spawn_pos=(0.0, 1.55, 1.0),
    )
    boxes = tiny.wall_boxes()
    sill = next(b for b in boxes if b.is_sill)
    assert sill.width_m == pytest.approx(0.000051, abs=1e-9)
    assert sill.height_m == pytest.approx(0.00014, abs=1e-9)
    op = tiny.opening_boxes()[0]
    assert op.width_m == pytest.approx(0.000051, abs=1e-9)

    with pytest.raises(ValidationError, match="Colliding opening key"):
        FloorplanDocument(
            id="collide",
            name="Collide",
            width_m=4.0,
            depth_m=4.0,
            rooms=[room],
            walls=[
                WallSpec(
                    id="a",
                    start=(-2.0, 0.0),
                    end=(2.0, 0.0),
                    openings=[OpeningSpec(id="b_c", kind="window", width_m=0.5, height_m=0.5, sill_m=1.0)],
                ),
                WallSpec(
                    id="a_b",
                    start=(-2.0, 2.0),
                    end=(2.0, 2.0),
                    openings=[OpeningSpec(id="c", kind="window", width_m=0.5, height_m=0.5, sill_m=1.0)],
                ),
            ],
            exit_door_pos=(0.0, 0.0, 2.0),
            spawn_pos=(0.0, 1.55, 1.0),
        )


def test_offset_room_normals_and_recessed_exterior_openings() -> None:
    offset_room = RoomSpec(
        id="east_wing",
        concept_id="urn:strata:concept:room",
        name="East Wing",
        x=4.0,
        z=0.0,
        width_m=4.0,
        depth_m=4.0,
        floor_colour="#ccc",
        wall_colour="#eee",
    )
    plan = FloorplanDocument(
        id="l_shape",
        name="L Shape",
        width_m=12.0,
        depth_m=8.0,
        rooms=[offset_room],
        walls=[
            WallSpec(
                id="recessed_west",
                start=(2.0, -2.0),
                end=(2.0, 2.0),
                exterior=True,
                room_ids=("east_wing",),
                openings=[OpeningSpec(id="side_door", kind="door", width_m=1.0, height_m=2.0)],
            ),
            WallSpec(
                id="recessed_south",
                start=(2.0, 2.0),
                end=(6.0, 2.0),
                exterior=True,
                room_ids=("east_wing",),
                openings=[OpeningSpec(id="recessed_win", kind="window", width_m=1.0, height_m=1.0, sill_m=1.0)],
            ),
        ],
        exit_door_pos=(2.0, 0.0, 0.0),
        spawn_pos=(4.0, 1.55, 0.0),
    )
    # West wall of room centred at x=4 faces -X even though x=2 is positive in world coordinates.
    assert plan.doorways()[0].normal == (-1.0, 0.0, 0.0)
    assert [o.id for o in plan.exterior_openings("nx")] == ["side_door"]
    assert [o.id for o in plan.exterior_openings("pz")] == ["recessed_win"]


def test_rectangular_floorplan_split_validation_and_spawn_clearance() -> None:
    room = _rooms()[0]
    with pytest.raises(ValueError, match="split_z"):
        rectangular_floorplan(plan_id="bad_split", name="Bad", width_m=6.0, depth_m=6.0, rooms=[room], split_z=3.0)
    with pytest.raises(ValueError, match="split_z"):
        rectangular_floorplan(plan_id="bad_split_n", name="Bad", width_m=6.0, depth_m=6.0, rooms=[room], split_z=-3.0)

    # Default spawn (hd - 1.1 = 1.9) hits partition at split_z = 1.9 -> shifted clear of partition wall.
    near = rectangular_floorplan(plan_id="near", name="Near", width_m=6.0, depth_m=6.0, rooms=[room], split_z=1.9)
    assert abs(near.spawn_pos[2] - 1.9) >= 0.32

    # Tiny south bay forces spawn to the north bay midpoint (-0.1), not the old default (1.9).
    tight_south = rectangular_floorplan(
        plan_id="tight", name="Tight", width_m=6.0, depth_m=6.0, rooms=[room], split_z=2.8
    )
    assert tight_south.spawn_pos[2] == pytest.approx(-0.1)

    # Very thick partition leaves neither bay clear: spawn safely in the open doorway at x = 0.
    thick = rectangular_floorplan(
        plan_id="thick",
        name="Thick",
        width_m=6.0,
        depth_m=2.0,
        rooms=[room],
        split_z=0.0,
        partition_thickness_m=1.8,
        door_offset_m=2.0,
    )
    sx, _, sz = thick.spawn_pos
    assert (sx, sz) == (0.0, 0.0)
    for box in thick.wall_boxes():
        if box.is_lintel:
            continue
        overlaps = abs(sx - box.x) < box.width_m * 0.5 and abs(sz - box.z) < box.depth_m * 0.5
        assert not overlaps, f"spawn overlaps wall box {box.id}"
