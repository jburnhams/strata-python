from __future__ import annotations

import json
from typing import Any, cast

import pytest

from strata_python.model3d import town
from strata_python.model3d.town import (
    AssetRef,
    GroundPatch,
    NetworkLink,
    NetworkNode,
    PlacedBuilding,
    PlacedFixture,
    TownDocument,
    TownEnvironment,
    TownGrid,
    TownNetwork,
    TownPlace,
    TownPlot,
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
            patches=[GroundPatch(name="square", surface="cobble", x=0.0, z=0.0, width_m=24.0, depth_m=20.0)],
        ),
        network=TownNetwork(
            nodes=[
                NetworkNode(id="sq", x=0.0, z=0.0, kind="junction"),
                NetworkNode(id="bakery_door", x=-10.0, z=-10.0, kind="door"),
                NetworkNode(id="landing", x=0.0, z=20.0, kind="landing"),
                NetworkNode(id="far_bank", x=0.0, z=28.0, kind="landing"),
                NetworkNode(id="island", x=40.0, z=40.0, kind="stop"),
            ],
            links=[
                NetworkLink(id="p1", start="sq", end="bakery_door", kind="footpath", width_m=2.0),
                NetworkLink(id="r1", start="sq", end="landing", kind="road", width_m=4.5, kerb=True),
                NetworkLink(id="w1", start="landing", end="far_bank", kind="water", width_m=7.5, bidirectional=False),
            ],
        ),
        plots=[
            TownPlot(
                id="plot_bakery",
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
                plot_id="plot_bakery",
                x=-10.0,
                z=-14.0,
                size_m=(8.0, 7.5, 6.5),
                asset=AssetRef(etch_name="bakery", generator_kind="building", generator_type="bakery", seed=42),
                door_world=(-10.0, 0.0, -10.75),
                stand_spot=(-10.0, 0.0, -9.4),
                camera_spot=(-10.0, 5.0, -2.0),
            )
        ],
        fixtures=[
            PlacedFixture(
                id="lamp_1",
                label="Lamp",
                fixture_type="street_lamp",
                link_id="r1",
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
                plot_id="plot_bakery",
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
    with pytest.raises(ValueError, match="Duplicate network link id"):
        TownNetwork(
            nodes=[NetworkNode(id="a", x=0.0, z=0.0), NetworkNode(id="b", x=1.0, z=0.0)],
            links=[
                NetworkLink(id="e1", start="a", end="b", kind="road"),
                NetworkLink(id="e1", start="a", end="b", kind="road"),
            ],
        )
    with pytest.raises(ValueError, match="unknown start node"):
        TownNetwork(
            nodes=[NetworkNode(id="b", x=0.0, z=0.0)], links=[NetworkLink(id="e", start="a", end="b", kind="road")]
        )
    with pytest.raises(ValueError, match="unknown end node"):
        TownNetwork(
            nodes=[NetworkNode(id="a", x=0.0, z=0.0)], links=[NetworkLink(id="e", start="a", end="b", kind="road")]
        )

    base = _sample_doc()
    with pytest.raises(ValueError, match="Duplicate plot id"):
        TownDocument(id="t", name="T", network=base.network, plots=[base.plots[0], base.plots[0]])
    with pytest.raises(ValueError, match="unknown approach node"):
        TownDocument(
            id="t", name="T", plots=[TownPlot(id="l", x=0.0, z=0.0, width_m=4.0, depth_m=4.0, approach_node_id="nope")]
        )
    with pytest.raises(ValueError, match="Duplicate building id"):
        TownDocument(
            id="t", name="T", network=base.network, plots=base.plots, buildings=[base.buildings[0], base.buildings[0]]
        )
    with pytest.raises(ValueError, match="unknown plot"):
        TownDocument(id="t", name="T", network=base.network, buildings=base.buildings)
    with pytest.raises(ValueError, match="Duplicate fixture id"):
        TownDocument(id="t", name="T", network=base.network, fixtures=[base.fixtures[0], base.fixtures[0]])
    with pytest.raises(ValueError, match="unknown plot"):
        TownDocument(
            id="t",
            name="T",
            fixtures=[PlacedFixture(id="p", label="P", fixture_type="bollard", plot_id="nope", x=0.0, z=0.0)],
        )
    with pytest.raises(ValueError, match="unknown link"):
        TownDocument(id="t", name="T", fixtures=base.fixtures)
    with pytest.raises(ValueError, match=r"does not match place\.id"):
        TownDocument(id="t", name="T", network=base.network, plots=base.plots, places={"wrong": base.places["bakery"]})
    with pytest.raises(ValueError, match="unknown plot"):
        TownDocument(id="t", name="T", network=base.network, places={"bakery": base.places["bakery"]})
    with pytest.raises(ValueError, match="unknown approach node"):
        TownDocument(
            id="t",
            name="T",
            plots=base.plots,
            places={"bakery": base.places["bakery"].model_copy(update={"approach_node_id": "nope"})},
        )


@pytest.mark.parametrize("bad", [float("inf"), float("-inf"), float("nan")])
def test_town_models_reject_non_finite_values(bad: float) -> None:
    with pytest.raises(ValueError, match="finite"):
        TownGrid(tile_m=bad)
    with pytest.raises(ValueError, match="finite"):
        GroundPatch(name="p", surface="grass", x=bad, z=0.0, width_m=4.0, depth_m=4.0)
    with pytest.raises(ValueError, match="finite"):
        GroundPatch(name="p", surface="grass", x=0.0, z=0.0, width_m=bad, depth_m=4.0)
    with pytest.raises(ValueError, match="finite"):
        NetworkNode(id="n", x=0.0, y=bad, z=0.0)
    with pytest.raises(ValueError, match="finite"):
        PlacedFixture(id="pr", label="P", fixture_type="bollard", x=0.0, z=0.0, size_m=(1.0, bad, 1.0))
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
    doc.plots.clear()
    with pytest.raises(ValueError, match="unknown plot"):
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
    far_prop = PlacedFixture(
        id="lamp_far",
        label="Far Lamp",
        fixture_type="lamp",
        x=42.0,
        z=-8.0,
        link_id="r1",
    )
    expanded = doc.model_copy(update={"buildings": [bldg, far_bldg], "fixtures": [*doc.fixtures, far_prop]})
    assert expanded.building("bakery").asset.part_colours == {"walls": "#c47a5e"}
    assert expanded.building("bakery").asset.part_materials == {"walls": "brick material"}

    chunks = expanded.chunks(chunk_size_m=32.0)
    assert [(c.chunk_x, c.chunk_z) for c in chunks] == [(-1, -1), (-1, 0), (0, -1), (0, 0), (1, -1)]
    c_bakery = next(c for c in chunks if (c.chunk_x, c.chunk_z) == (-1, -1))
    assert c_bakery.building_ids == ["bakery"]
    assert "square" in c_bakery.patch_names
    c_far = next(c for c in chunks if (c.chunk_x, c.chunk_z) == (1, -1))
    assert c_far.building_ids == ["theatre"]
    assert c_far.fixture_ids == ["lamp_far"]

    sliced = expanded.slice_chunks([(1, -1)], chunk_size_m=32.0)
    assert [b.id for b in sliced.buildings] == ["theatre"]
    assert [p.id for p in sliced.fixtures] == ["lamp_far"]
    assert sliced.fixtures[0].link_id is None  # `r1` was outside the sliced chunk

    bakery_slice = expanded.slice_chunks([(-1, -1)], chunk_size_m=32.0)
    assert [b.id for b in bakery_slice.buildings] == ["bakery"]
    assert "bakery" in bakery_slice.places
    assert bakery_slice.plots[0].id == "plot_bakery"

    with pytest.raises(ValueError, match="greater than zero"):
        expanded.chunks(chunk_size_m=0.0)
    with pytest.raises(ValueError, match="greater than zero"):
        expanded.slice_chunks([(0, 0)], chunk_size_m=-4.0)


def test_town_chunk_edge_cases() -> None:
    # Tiny patch at the origin must be included (no -1e-6 underflow dropping it).
    tiny_patch = GroundPatch(name="pebble", surface="cobble", x=0.0, z=0.0, width_m=1e-7, depth_m=1e-7)
    huge_patch = GroundPatch(name="world_sea", surface="water", x=0.0, z=0.0, width_m=2000.0, depth_m=2000.0)
    # Place whose approach node is in chunk (1, 0) while its plot is in chunk (-1, -1).
    doc = TownDocument(
        id="edge_town",
        name="Edge Town",
        grid=TownGrid(patches=[tiny_patch, huge_patch]),
        network=TownNetwork(
            nodes=[
                NetworkNode(id="plot_node", x=-10.0, z=-10.0),
                NetworkNode(id="remote_approach", x=40.0, z=4.0),
            ]
        ),
        plots=[TownPlot(id="plot_far", x=-10.0, z=-10.0, width_m=4.0, depth_m=4.0, approach_node_id="plot_node")],
        places={
            "far_place": TownPlace(
                id="far_place",
                label="Far Place",
                target_id="far_place",
                plot_id="plot_far",
                approach_node_id="remote_approach",
            )
        },
    )
    chunks = doc.chunks(chunk_size_m=32.0)
    assert any(c.chunk_x == 0 and c.chunk_z == 0 and "pebble" in c.patch_names for c in chunks)

    sliced = doc.slice_chunks([(1, 0)], chunk_size_m=32.0)
    assert "far_place" in sliced.places
    assert [plot.id for plot in sliced.plots] == ["plot_far"]
    assert {n.id for n in sliced.network.nodes} == {"plot_node", "remote_approach"}
    assert [p.name for p in sliced.grid.patches] == ["world_sea"]


def _renamed(value: Any, names: dict[str, str]) -> Any:
    if isinstance(value, dict):
        return {names.get(k, k): _renamed(v, names) for k, v in cast("dict[str, Any]", value).items()}
    if isinstance(value, list):
        return [_renamed(v, names) for v in cast("list[Any]", value)]
    return value


def test_a_town_saved_with_the_old_names_loads_and_is_written_with_the_new() -> None:
    doc = _sample_doc()
    saved = json.loads(doc.to_json())
    old = _renamed(saved, {new: was for was, new in town._OLD_FIELD_NAMES.items()})
    assert "lots" in old
    assert "edges" in old["network"]
    loaded = TownDocument.from_json(json.dumps(old))
    assert loaded == doc
    assert json.loads(loaded.to_json()) == saved


def test_the_old_names_still_read() -> None:
    doc = _sample_doc()
    assert doc.lots is doc.plots
    assert doc.props is doc.fixtures
    assert doc.network.edges is doc.network.links
    assert doc.buildings[0].lot_id == doc.buildings[0].plot_id == "plot_bakery"
    assert doc.places["bakery"].lot_id == "plot_bakery"
    fixture = doc.fixtures[0]
    assert (fixture.lot_id, fixture.edge_id, fixture.prop_type) == (None, fixture.link_id, fixture.fixture_type)
    assert [c.prop_ids for c in doc.chunks()] == [c.fixture_ids for c in doc.chunks()]
    assert town.TownLot is TownPlot
    assert town.NetworkEdge is NetworkLink


def test_a_field_named_both_ways_is_refused() -> None:
    with pytest.raises(ValueError, match="'plots' twice"):
        TownDocument.model_validate({"id": "t", "name": "T", "lots": [], "plots": []})


def test_a_copy_takes_the_old_names_too() -> None:
    doc = _sample_doc()
    assert doc.model_copy(update={"props": []}).fixtures == []
    assert doc.fixtures[0].model_copy(update={"prop_type": "tree"}).fixture_type == "tree"
