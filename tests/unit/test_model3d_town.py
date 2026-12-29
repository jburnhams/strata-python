from __future__ import annotations

import pytest

from strata_python.model3d.town import (
    AssetRef,
    NetworkEdge,
    NetworkNode,
    PlacedBuilding,
    PlacedProp,
    TerrainPatch,
    TownDocument,
    TownEnvironment,
    TownGrid,
    TownLot,
    TownNetwork,
    TownPlace,
)


def _sample_doc() -> TownDocument:
    return TownDocument(
        id="sample_town",
        name="Sample Town",
        seed=7,
        grid=TownGrid(
            tile_m=4.0,
            width_tiles=18,
            depth_tiles=15,
            chunk_size=16,
            patches=[TerrainPatch(name="square", surface="cobble", x=0.0, z=0.0, width_m=24.0, depth_m=20.0)],
        ),
        network=TownNetwork(
            nodes=[
                NetworkNode(id="sq", x=0.0, z=0.0, kind="junction"),
                NetworkNode(id="bakery_door", x=-10.0, z=-10.0, kind="door"),
                NetworkNode(id="landing", x=0.0, z=20.0, kind="landing"),
                NetworkNode(id="far_bank", x=0.0, z=28.0, kind="landing"),
                NetworkNode(id="island", x=40.0, z=40.0, kind="stop"),
            ],
            edges=[
                NetworkEdge(id="p1", start="sq", end="bakery_door", kind="footpath", width_m=2.0),
                NetworkEdge(id="r1", start="sq", end="landing", kind="road", width_m=4.5, kerb=True),
                NetworkEdge(id="w1", start="landing", end="far_bank", kind="water", width_m=7.5, bidirectional=False),
            ],
        ),
        lots=[
            TownLot(
                id="lot_bakery",
                x=-10.0,
                z=-14.0,
                width_m=8.0,
                depth_m=7.0,
                zone="commercial",
                approach_node_id="bakery_door",
                unlock_level=1,
            ),
        ],
        buildings=[
            PlacedBuilding(
                id="bakery",
                label="Bakery",
                building_type="bakery",
                lot_id="lot_bakery",
                x=-10.0,
                z=-14.0,
                size_m=(8.0, 7.5, 6.5),
                asset=AssetRef(etch_name="bakery", generator_kind="building", generator_type="bakery", seed=42),
                door_world=(-10.0, 0.0, -10.75),
                stand_spot=(-10.0, 0.0, -9.4),
                camera_spot=(-10.0, 5.0, -2.0),
            )
        ],
        props=[
            PlacedProp(
                id="lamp_1",
                label="Lamp",
                prop_type="street_lamp",
                edge_id="r1",
                x=3.0,
                z=6.0,
                size_m=(0.5, 3.4, 0.5),
            )
        ],
        places={
            "bakery": TownPlace(
                id="bakery",
                label="Bakery",
                target_id="bakery",
                lot_id="lot_bakery",
                approach_node_id="bakery_door",
                stand_spots=((-10.0, 0.0, -9.4),),
                bell_note="C5",
                jobs=("The bakery opens",),
                game="turn-the-day",
            )
        },
    )


def test_town_document_round_trip_and_queries() -> None:
    doc = _sample_doc()
    assert doc.grid.size_m() == (72.0, 60.0)
    assert doc.grid.world_to_tile(0.0, 0.0) == (9, 7)
    assert doc.grid.tile_to_chunk(17, 14) == (1, 0)

    loaded = TownDocument.from_json(doc.to_json())
    assert loaded == doc
    assert loaded.place("bakery").bell_note == "C5"
    assert loaded.building("bakery").building_type == "bakery"
    assert [p.id for p in loaded.places_for_job("The bakery opens")] == ["bakery"]
    with pytest.raises(KeyError, match="no place"):
        loaded.place("missing")
    with pytest.raises(KeyError, match="no building"):
        loaded.building("missing")


def test_town_network_find_path() -> None:
    net = _sample_doc().network
    assert net.find_path("bakery_door", "landing") == ["bakery_door", "sq", "landing"]
    assert net.find_path("sq", "sq") == ["sq"]
    assert net.find_path("missing", "sq") == []
    assert net.find_path("bakery_door", "island") == []
    assert net.find_path("landing", "far_bank") == []
    assert net.find_path("landing", "far_bank", allowed_kinds=("water",)) == ["landing", "far_bank"]
    assert net.find_path("far_bank", "landing", allowed_kinds=("water",)) == []


def test_town_document_validation_errors() -> None:
    with pytest.raises(ValueError, match="Duplicate network node id"):
        TownNetwork(nodes=[NetworkNode(id="a", x=0.0, z=0.0), NetworkNode(id="a", x=1.0, z=1.0)])
    with pytest.raises(ValueError, match="Duplicate network edge id"):
        TownNetwork(
            nodes=[NetworkNode(id="a", x=0.0, z=0.0), NetworkNode(id="b", x=1.0, z=0.0)],
            edges=[
                NetworkEdge(id="e1", start="a", end="b", kind="road"),
                NetworkEdge(id="e1", start="a", end="b", kind="road"),
            ],
        )
    with pytest.raises(ValueError, match="unknown start node"):
        TownNetwork(
            nodes=[NetworkNode(id="b", x=0.0, z=0.0)], edges=[NetworkEdge(id="e", start="a", end="b", kind="road")]
        )
    with pytest.raises(ValueError, match="unknown end node"):
        TownNetwork(
            nodes=[NetworkNode(id="a", x=0.0, z=0.0)], edges=[NetworkEdge(id="e", start="a", end="b", kind="road")]
        )

    base = _sample_doc()
    with pytest.raises(ValueError, match="Duplicate lot id"):
        TownDocument(id="t", name="T", network=base.network, lots=[base.lots[0], base.lots[0]])
    with pytest.raises(ValueError, match="unknown approach node"):
        TownDocument(
            id="t", name="T", lots=[TownLot(id="l", x=0.0, z=0.0, width_m=4.0, depth_m=4.0, approach_node_id="nope")]
        )
    with pytest.raises(ValueError, match="Duplicate building id"):
        TownDocument(
            id="t", name="T", network=base.network, lots=base.lots, buildings=[base.buildings[0], base.buildings[0]]
        )
    with pytest.raises(ValueError, match="unknown lot"):
        TownDocument(id="t", name="T", network=base.network, buildings=base.buildings)
    with pytest.raises(ValueError, match="Duplicate prop id"):
        TownDocument(id="t", name="T", network=base.network, props=[base.props[0], base.props[0]])
    with pytest.raises(ValueError, match="unknown lot"):
        TownDocument(
            id="t",
            name="T",
            props=[PlacedProp(id="p", label="P", prop_type="bollard", lot_id="nope", x=0.0, z=0.0)],
        )
    with pytest.raises(ValueError, match="unknown edge"):
        TownDocument(id="t", name="T", props=base.props)
    with pytest.raises(ValueError, match=r"does not match place\.id"):
        TownDocument(id="t", name="T", network=base.network, lots=base.lots, places={"wrong": base.places["bakery"]})
    with pytest.raises(ValueError, match="unknown lot"):
        TownDocument(id="t", name="T", network=base.network, places={"bakery": base.places["bakery"]})
    with pytest.raises(ValueError, match="unknown approach node"):
        TownDocument(
            id="t",
            name="T",
            lots=base.lots,
            places={"bakery": base.places["bakery"].model_copy(update={"approach_node_id": "nope"})},
        )


@pytest.mark.parametrize("bad", [float("inf"), float("-inf"), float("nan")])
def test_town_models_reject_non_finite_values(bad: float) -> None:
    with pytest.raises(ValueError, match="finite"):
        TownGrid(tile_m=bad)
    with pytest.raises(ValueError, match="finite"):
        TerrainPatch(name="p", surface="grass", x=bad, z=0.0, width_m=4.0, depth_m=4.0)
    with pytest.raises(ValueError, match="finite"):
        TerrainPatch(name="p", surface="grass", x=0.0, z=0.0, width_m=bad, depth_m=4.0)
    with pytest.raises(ValueError, match="finite"):
        NetworkNode(id="n", x=0.0, y=bad, z=0.0)
    with pytest.raises(ValueError, match="finite"):
        PlacedProp(id="pr", label="P", prop_type="bollard", x=0.0, z=0.0, size_m=(1.0, bad, 1.0))
    with pytest.raises(ValueError, match="finite"):
        TownEnvironment(overview_camera_pos=(0.0, bad, 10.0))
    with pytest.raises(ValueError, match="finite"):
        TownEnvironment(river_flow_dir=(bad, 0.0))
    with pytest.raises(ValueError, match="finite"):
        PlacedBuilding(
            id="b",
            label="B",
            building_type="house",
            x=bad,
            z=0.0,
            size_m=(4.0, 4.0, 4.0),
            asset=AssetRef(),
            door_world=(0.0, 0.0, 2.0),
            stand_spot=(0.0, 0.0, 3.0),
            camera_spot=(0.0, 4.0, 8.0),
        )


def test_town_document_to_json_enforces_integrity_after_mutation() -> None:
    doc = _sample_doc()
    doc.lots.clear()
    with pytest.raises(ValueError, match="unknown lot"):
        doc.to_json()


def test_town_asset_ref_overrides_and_district_chunking() -> None:
    doc = _sample_doc()
    bldg = doc.building("bakery").model_copy(
        update={
            "asset": doc.building("bakery").asset.model_copy(
                update={"part_colours": {"walls": "#c47a5e"}, "part_materials": {"walls": "brick material"}}
            )
        }
    )
    far_bldg = PlacedBuilding(
        id="theatre",
        label="Theatre",
        building_type="theatre",
        x=40.0,
        z=-10.0,
        size_m=(8.0, 8.0, 8.0),
        asset=AssetRef(etch_name="theatre"),
        door_world=(40.0, 0.0, -6.0),
        stand_spot=(40.0, 0.0, -5.0),
        camera_spot=(40.0, 5.0, 2.0),
    )
    far_prop = PlacedProp(
        id="lamp_far",
        label="Far Lamp",
        prop_type="lamp",
        x=42.0,
        z=-8.0,
        edge_id="r1",
    )
    expanded = doc.model_copy(update={"buildings": [bldg, far_bldg], "props": [*doc.props, far_prop]})
    assert expanded.building("bakery").asset.part_colours == {"walls": "#c47a5e"}
    assert expanded.building("bakery").asset.part_materials == {"walls": "brick material"}

    chunks = expanded.chunks(chunk_size_m=32.0)
    assert [(c.chunk_x, c.chunk_z) for c in chunks] == [(-1, -1), (-1, 0), (0, -1), (0, 0), (1, -1)]
    c_bakery = next(c for c in chunks if (c.chunk_x, c.chunk_z) == (-1, -1))
    assert c_bakery.building_ids == ["bakery"]
    assert "square" in c_bakery.patch_names
    c_far = next(c for c in chunks if (c.chunk_x, c.chunk_z) == (1, -1))
    assert c_far.building_ids == ["theatre"]
    assert c_far.prop_ids == ["lamp_far"]

    sliced = expanded.slice_chunks([(1, -1)], chunk_size_m=32.0)
    assert [b.id for b in sliced.buildings] == ["theatre"]
    assert [p.id for p in sliced.props] == ["lamp_far"]
    assert sliced.props[0].edge_id is None  # `r1` was outside the sliced chunk

    bakery_slice = expanded.slice_chunks([(-1, -1)], chunk_size_m=32.0)
    assert [b.id for b in bakery_slice.buildings] == ["bakery"]
    assert "bakery" in bakery_slice.places
    assert bakery_slice.lots[0].id == "lot_bakery"

    with pytest.raises(ValueError, match="greater than zero"):
        expanded.chunks(chunk_size_m=0.0)
    with pytest.raises(ValueError, match="greater than zero"):
        expanded.slice_chunks([(0, 0)], chunk_size_m=-4.0)


def test_town_chunk_edge_cases() -> None:
    # Tiny patch at the origin must be included (no -1e-6 underflow dropping it).
    tiny_patch = TerrainPatch(name="pebble", surface="cobble", x=0.0, z=0.0, width_m=1e-7, depth_m=1e-7)
    huge_patch = TerrainPatch(name="world_sea", surface="water", x=0.0, z=0.0, width_m=2000.0, depth_m=2000.0)
    # Place whose approach node is in chunk (1, 0) while its lot is in chunk (-1, -1).
    doc = TownDocument(
        id="edge_town",
        name="Edge Town",
        grid=TownGrid(patches=[tiny_patch, huge_patch]),
        network=TownNetwork(
            nodes=[
                NetworkNode(id="lot_node", x=-10.0, z=-10.0),
                NetworkNode(id="remote_approach", x=40.0, z=4.0),
            ]
        ),
        lots=[TownLot(id="lot_far", x=-10.0, z=-10.0, width_m=4.0, depth_m=4.0, approach_node_id="lot_node")],
        places={
            "far_place": TownPlace(
                id="far_place",
                label="Far Place",
                target_id="far_place",
                lot_id="lot_far",
                approach_node_id="remote_approach",
            )
        },
    )
    chunks = doc.chunks(chunk_size_m=32.0)
    assert any(c.chunk_x == 0 and c.chunk_z == 0 and "pebble" in c.patch_names for c in chunks)

    sliced = doc.slice_chunks([(1, 0)], chunk_size_m=32.0)
    assert "far_place" in sliced.places
    assert [lot.id for lot in sliced.lots] == ["lot_far"]
    assert {n.id for n in sliced.network.nodes} == {"lot_node", "remote_approach"}
    assert [p.name for p in sliced.grid.patches] == ["world_sea"]
