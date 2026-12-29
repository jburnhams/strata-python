"""Shared 6-layer `TownDocument` schema for hand-authored towns, procedural generators, and future city builders.

Layers:
  0. `grid`: tile scale, dimensions, chunk size, and ground surface patches
  1. `network`: graph of roads, footpaths, rail, water, and bridges with A* `find_path()`
  2. `plots`: plots of land with zoning, approach node, and progressive `unlock_level`
  3. `buildings` & `fixtures`: asset references (`etch_name` or generator params), bounds, anchors, and runtime state
  4. `places`: semantic game locations (`bakery`, `landing`, `owl_tree`, ...) mapping to targets, cameras, and jobs
  5. `environment` & optional `sim`: look/camera/sun defaults plus optional city-builder simulation state

Names follow the `world` glossary in jburnhams/taxonomies (plot, network link, ground patch, fixture). A document
written with the names used up to 1.11 (`lots`, `edges`, `props`, ...) still loads, and the old class and attribute
names still read; only the new names are written.
"""

from __future__ import annotations

import heapq
import math
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, Literal, Self, cast

from pydantic import ConfigDict, Field, model_validator

from strata_python.contracts import ApiModel

GridSurface = Literal["grass", "cobble", "road", "water", "bridge", "park", "plaza", "sand", "cliff", "pitch"]
ZoneKind = Literal["none", "residential", "commercial", "civic", "industrial", "park"]
NetworkNodeKind = Literal["junction", "crossing", "stop", "door", "landing", "portal"]
NetworkLinkKind = Literal["road", "footpath", "rail", "water", "bridge"]

Vec3 = tuple[float, float, float]


_OLD_FIELD_NAMES = {
    "lots": "plots",
    "lot_id": "plot_id",
    "edges": "links",
    "edge_id": "link_id",
    "props": "fixtures",
    "prop_type": "fixture_type",
    "prop_ids": "fixture_ids",
}


class _TownModel(ApiModel):
    """Base for town schema models, rejecting NaN and infinity without altering shared `ApiModel`."""

    model_config = ConfigDict(allow_inf_nan=False)

    @classmethod
    def _new_names(cls, data: Mapping[str, Any]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for key, value in data.items():
            new = _OLD_FIELD_NAMES.get(key, key)
            name = new if new in cls.model_fields else key
            if name in out:
                raise ValueError(f"{cls.__name__} was given {name!r} twice, once by its old name.")
            out[name] = value
        return out

    @model_validator(mode="before")
    @classmethod
    def _read_old_names(cls, data: Any) -> Any:
        """Accept the field names used up to 1.11, so saved towns load; naming a field both ways is refused."""
        return cls._new_names(cast("dict[str, Any]", data)) if isinstance(data, dict) else data

    def model_copy(self, *, update: Mapping[str, Any] | None = None, deep: bool = False) -> Self:
        """As pydantic's, which checks no names: an old one would otherwise be stored where nothing reads it."""
        return super().model_copy(update=self._new_names(update) if update else None, deep=deep)


class GroundPatch(_TownModel):
    """Rectangular ground surface patch on layer 0."""

    name: str
    surface: GridSurface
    x: float
    z: float
    width_m: float = Field(gt=0.0)
    depth_m: float = Field(gt=0.0)
    y: float = 0.0
    zone: ZoneKind = "none"
    tags: tuple[str, ...] = ()


class TownGrid(_TownModel):
    """Layer 0: world tile grid, optional chunk size for large cities, and ground patches."""

    tile_m: float = Field(default=4.0, gt=0.0)
    width_tiles: int = Field(default=18, ge=1)
    depth_tiles: int = Field(default=15, ge=1)
    chunk_size: int = Field(default=16, ge=1)
    patches: list[GroundPatch] = Field(default_factory=list[GroundPatch])

    def size_m(self) -> tuple[float, float]:
        """Return total `(width_m, depth_m)` extent of the grid."""
        return (self.width_tiles * self.tile_m, self.depth_tiles * self.tile_m)

    def world_to_tile(self, x: float, z: float) -> tuple[int, int]:
        """Convert world `(x, z)` metres (centred at origin) to tile indices `(tx, tz)`."""
        w, d = self.size_m()
        return (math.floor((x + w * 0.5) / self.tile_m), math.floor((z + d * 0.5) / self.tile_m))

    def tile_to_chunk(self, tx: int, tz: int) -> tuple[int, int]:
        """Map tile indices `(tx, tz)` to sparse chunk coordinates `(cx, cz)`."""
        return (tx // self.chunk_size, tz // self.chunk_size)


class NetworkNode(_TownModel):
    """One waypoint/intersection on layer 1."""

    id: str
    x: float
    y: float = 0.0
    z: float
    kind: NetworkNodeKind = "junction"
    tags: tuple[str, ...] = ()


class NetworkLink(_TownModel):
    """One navigable or infrastructure link connecting two `NetworkNode`s."""

    id: str
    start: str
    end: str
    kind: NetworkLinkKind
    width_m: float = Field(default=4.0, gt=0.0)
    kerb: bool = False
    bidirectional: bool = True
    tags: tuple[str, ...] = ()


class TownNetwork(_TownModel):
    """Layer 1: graph of footpaths, roads, railway tracks, rivers, and bridges."""

    nodes: list[NetworkNode] = Field(default_factory=list[NetworkNode])
    links: list[NetworkLink] = Field(default_factory=list[NetworkLink])

    @model_validator(mode="after")
    def _validate_graph(self) -> TownNetwork:
        node_ids: set[str] = set()
        for node in self.nodes:
            if node.id in node_ids:
                raise ValueError(f"Duplicate network node id: {node.id!r}.")
            node_ids.add(node.id)
        link_ids: set[str] = set()
        for link in self.links:
            if link.id in link_ids:
                raise ValueError(f"Duplicate network link id: {link.id!r}.")
            link_ids.add(link.id)
            if link.start not in node_ids:
                raise ValueError(f"Network link {link.id!r} references unknown start node {link.start!r}.")
            if link.end not in node_ids:
                raise ValueError(f"Network link {link.id!r} references unknown end node {link.end!r}.")
        return self

    def node_map(self) -> dict[str, NetworkNode]:
        return {n.id: n for n in self.nodes}

    def find_path(
        self,
        start_id: str,
        goal_id: str,
        *,
        allowed_kinds: Sequence[str] = ("footpath", "road", "bridge"),
    ) -> list[str]:
        """Return shortest sequence of node IDs from `start_id` to `goal_id` via A*, or `[]` if unreachable."""
        by_id = self.node_map()
        if start_id not in by_id or goal_id not in by_id:
            return []
        if start_id == goal_id:
            return [start_id]

        allowed = set(allowed_kinds)
        adj: dict[str, list[tuple[str, float]]] = {nid: [] for nid in by_id}
        for link in self.links:
            if link.kind not in allowed:
                continue
            a, b = by_id[link.start], by_id[link.end]
            dist = math.sqrt((a.x - b.x) ** 2 + (a.y - b.y) ** 2 + (a.z - b.z) ** 2)
            adj[link.start].append((link.end, dist))
            if link.bidirectional:
                adj[link.end].append((link.start, dist))

        goal = by_id[goal_id]

        def heuristic(nid: str) -> float:
            n = by_id[nid]
            return math.sqrt((n.x - goal.x) ** 2 + (n.y - goal.y) ** 2 + (n.z - goal.z) ** 2)

        open_heap: list[tuple[float, float, str]] = [(heuristic(start_id), 0.0, start_id)]
        best_g: dict[str, float] = {start_id: 0.0}
        came_from: dict[str, str] = {}

        while open_heap:
            _f, g, current = heapq.heappop(open_heap)
            if current == goal_id:
                path = [current]
                while current in came_from:
                    current = came_from[current]
                    path.append(current)
                path.reverse()
                return path
            if g > best_g.get(current, math.inf):
                continue
            for nxt, weight in adj[current]:
                tentative = g + weight
                if tentative < best_g.get(nxt, math.inf):
                    best_g[nxt] = tentative
                    came_from[nxt] = current
                    heapq.heappush(open_heap, (tentative + heuristic(nxt), tentative, nxt))
        return []

    @property
    def edges(self) -> list[NetworkLink]:
        """The old name of `links`."""
        return self.links


class TownPlot(_TownModel):
    """Layer 2: buildable or assigned plot on the town map."""

    id: str
    x: float
    z: float
    width_m: float = Field(gt=0.0)
    depth_m: float = Field(gt=0.0)
    yaw_deg: float = 0.0
    zone: ZoneKind = "none"
    approach_node_id: str | None = None
    unlock_level: int = Field(default=1, ge=1)
    tags: tuple[str, ...] = ()


class AssetRef(_TownModel):
    """Reference to an Etch library model and/or deterministic generator specification (never embedded geometry)."""

    etch_name: str | None = None
    variant: str = ""
    generator_kind: Literal["building", "street_prop"] | None = None
    generator_type: str | None = None
    seed: int = 0
    params: dict[str, Any] = Field(default_factory=dict[str, Any])
    part_colours: dict[str, str] = Field(default_factory=dict[str, str])
    part_materials: dict[str, str] = Field(default_factory=dict[str, str])


class DistrictChunk(_TownModel):
    """One sparse square world chunk indexing the buildings, fixtures, and ground patches inside it."""

    chunk_x: int
    chunk_z: int
    origin_x: float
    origin_z: float
    size_m: float = Field(gt=0.0)
    building_ids: list[str] = Field(default_factory=list[str])
    fixture_ids: list[str] = Field(default_factory=list[str])
    patch_names: list[str] = Field(default_factory=list[str])

    @property
    def prop_ids(self) -> list[str]:
        """The old name of `fixture_ids`."""
        return self.fixture_ids


class PlacedBuilding(_TownModel):
    """Layer 3a: one building placed in town coordinates (metres, Y up)."""

    id: str
    label: str
    building_type: str
    plot_id: str | None = None
    x: float
    y: float = 0.0
    z: float
    yaw_deg: float = 0.0
    size_m: Vec3
    asset: AssetRef
    door_world: Vec3
    stand_spot: Vec3
    camera_spot: Vec3
    smoke_spots: tuple[Vec3, ...] = ()
    clock_spot: Vec3 | None = None
    unlock_level: int = Field(default=1, ge=1)
    state: dict[str, Any] = Field(default_factory=dict[str, Any])

    @property
    def lot_id(self) -> str | None:
        """The old name of `plot_id`."""
        return self.plot_id


class PlacedFixture(_TownModel):
    """Layer 3b: one street-furniture, signage, park, rail, or riverside fixture."""

    id: str
    label: str
    fixture_type: str
    plot_id: str | None = None
    link_id: str | None = None
    x: float
    y: float = 0.0
    z: float
    yaw_deg: float = 0.0
    size_m: Vec3 = (1.0, 1.0, 1.0)
    asset: AssetRef | None = None
    state: dict[str, Any] = Field(default_factory=dict[str, Any])

    @property
    def lot_id(self) -> str | None:
        """The old name of `plot_id`."""
        return self.plot_id

    @property
    def edge_id(self) -> str | None:
        """The old name of `link_id`."""
        return self.link_id

    @property
    def prop_type(self) -> str:
        """The old name of `fixture_type`."""
        return self.fixture_type


class TownPlace(_TownModel):
    """Layer 4: semantic location referenced by games (`bakery`, `landing`, `owl_tree`, ...)."""

    id: str
    label: str
    target_id: str | None = None
    plot_id: str | None = None
    approach_node_id: str | None = None
    stand_spots: tuple[Vec3, ...] = ()
    camera_spot: Vec3 | None = None
    camera_look_at: Vec3 | None = None
    bell_note: str | None = None
    jobs: tuple[str, ...] = ()
    game: str | None = None

    @property
    def lot_id(self) -> str | None:
        """The old name of `plot_id`."""
        return self.plot_id


class TownEnvironment(_TownModel):
    """Layer 5: default look, framing camera, sun arc offset, and river flow direction."""

    default_look: str = "lamplit"
    overview_camera_pos: Vec3 = (0.0, 38.0, 52.0)
    overview_camera_look_at: Vec3 = (0.0, 2.0, 0.0)
    sun_azimuth_offset_deg: float = 0.0
    river_flow_dir: tuple[float, float] = (1.0, 0.0)


def _patch_chunk_bounds(patch: GroundPatch, chunk_size_m: float) -> tuple[int, int, int, int]:
    """Return inclusive `(min_cx, max_cx, min_cz, max_cz)` chunk bounds overlapping `patch`."""
    min_cx = math.floor((patch.x - patch.width_m * 0.5) / chunk_size_m)
    max_cx = max(min_cx, math.ceil((patch.x + patch.width_m * 0.5) / chunk_size_m) - 1)
    min_cz = math.floor((patch.z - patch.depth_m * 0.5) / chunk_size_m)
    max_cz = max(min_cz, math.ceil((patch.z + patch.depth_m * 0.5) / chunk_size_m) - 1)
    return (min_cx, max_cx, min_cz, max_cz)


class TownDocument(_TownModel):
    """Complete serializable 6-layer town description shared by `strata-etch` and `strata-game`."""

    schema_version: int = 1
    id: str
    name: str
    seed: int = 0
    style_region: str = "market_town"
    grid: TownGrid = Field(default_factory=TownGrid)
    network: TownNetwork = Field(default_factory=TownNetwork)
    plots: list[TownPlot] = Field(default_factory=list[TownPlot])
    buildings: list[PlacedBuilding] = Field(default_factory=list[PlacedBuilding])
    fixtures: list[PlacedFixture] = Field(default_factory=list[PlacedFixture])
    places: dict[str, TownPlace] = Field(default_factory=dict[str, TownPlace])
    environment: TownEnvironment = Field(default_factory=TownEnvironment)
    sim: dict[str, Any] = Field(default_factory=dict[str, Any])

    @model_validator(mode="after")
    def _validate_refs(self) -> TownDocument:
        node_ids = {n.id for n in self.network.nodes}
        link_ids = {e.id for e in self.network.links}

        plot_ids: set[str] = set()
        for plot in self.plots:
            if plot.id in plot_ids:
                raise ValueError(f"Duplicate plot id: {plot.id!r}.")
            plot_ids.add(plot.id)
            if plot.approach_node_id is not None and plot.approach_node_id not in node_ids:
                raise ValueError(f"Plot {plot.id!r} references unknown approach node {plot.approach_node_id!r}.")

        building_ids: set[str] = set()
        for b in self.buildings:
            if b.id in building_ids:
                raise ValueError(f"Duplicate building id: {b.id!r}.")
            building_ids.add(b.id)
            if b.plot_id is not None and b.plot_id not in plot_ids:
                raise ValueError(f"Building {b.id!r} references unknown plot {b.plot_id!r}.")

        fixture_ids: set[str] = set()
        for fixture in self.fixtures:
            if fixture.id in fixture_ids:
                raise ValueError(f"Duplicate fixture id: {fixture.id!r}.")
            fixture_ids.add(fixture.id)
            if fixture.plot_id is not None and fixture.plot_id not in plot_ids:
                raise ValueError(f"Fixture {fixture.id!r} references unknown plot {fixture.plot_id!r}.")
            if fixture.link_id is not None and fixture.link_id not in link_ids:
                raise ValueError(f"Fixture {fixture.id!r} references unknown link {fixture.link_id!r}.")

        for key, place in self.places.items():
            if place.id != key:
                raise ValueError(f"Place key {key!r} does not match place.id {place.id!r}.")
            if place.plot_id is not None and place.plot_id not in plot_ids:
                raise ValueError(f"Place {key!r} references unknown plot {place.plot_id!r}.")
            if place.approach_node_id is not None and place.approach_node_id not in node_ids:
                raise ValueError(f"Place {key!r} references unknown approach node {place.approach_node_id!r}.")
        return self

    def place(self, place_id: str) -> TownPlace:
        if place_id not in self.places:
            raise KeyError(f"Town {self.id!r} has no place {place_id!r}.")
        return self.places[place_id]

    def building(self, building_id: str) -> PlacedBuilding:
        for b in self.buildings:
            if b.id == building_id:
                return b
        raise KeyError(f"Town {self.id!r} has no building {building_id!r}.")

    def places_for_job(self, job: str) -> list[TownPlace]:
        """Return every place serving `job` (case-sensitive match against `TownPlace.jobs`)."""
        return [p for p in self.places.values() if job in p.jobs]

    def chunks(self, chunk_size_m: float = 32.0) -> list[DistrictChunk]:
        """Bucket buildings, fixtures, and overlapping ground patches into sparse square chunks."""
        if chunk_size_m <= 0.0:
            raise ValueError("chunk_size_m must be greater than zero.")
        buckets: dict[tuple[int, int], DistrictChunk] = {}

        def bucket(cx: int, cz: int) -> DistrictChunk:
            key = (cx, cz)
            if key not in buckets:
                buckets[key] = DistrictChunk(
                    chunk_x=cx,
                    chunk_z=cz,
                    origin_x=cx * chunk_size_m,
                    origin_z=cz * chunk_size_m,
                    size_m=chunk_size_m,
                )
            return buckets[key]

        for b in self.buildings:
            cx, cz = math.floor(b.x / chunk_size_m), math.floor(b.z / chunk_size_m)
            bucket(cx, cz).building_ids.append(b.id)
        for fixture in self.fixtures:
            cx, cz = math.floor(fixture.x / chunk_size_m), math.floor(fixture.z / chunk_size_m)
            bucket(cx, cz).fixture_ids.append(fixture.id)
        for patch in self.grid.patches:
            min_cx, max_cx, min_cz, max_cz = _patch_chunk_bounds(patch, chunk_size_m)
            for cx in range(min_cx, max_cx + 1):
                for cz in range(min_cz, max_cz + 1):
                    bucket(cx, cz).patch_names.append(patch.name)
        return [buckets[key] for key in sorted(buckets)]

    def slice_chunks(self, chunk_coords: Iterable[tuple[int, int]], *, chunk_size_m: float = 32.0) -> TownDocument:
        """Return a validated sub-document containing only entities in or overlapping `chunk_coords`."""
        if chunk_size_m <= 0.0:
            raise ValueError("chunk_size_m must be greater than zero.")
        coords = set(chunk_coords)

        def in_coords(x: float, z: float) -> bool:
            return (math.floor(x / chunk_size_m), math.floor(z / chunk_size_m)) in coords

        def overlaps(patch: GroundPatch) -> bool:
            min_cx, max_cx, min_cz, max_cz = _patch_chunk_bounds(patch, chunk_size_m)
            return any(min_cx <= cx <= max_cx and min_cz <= cz <= max_cz for cx, cz in coords)

        kept_buildings = [b for b in self.buildings if in_coords(b.x, b.z)]
        kept_bldg_ids = {b.id for b in kept_buildings}
        kept_fixtures = [p for p in self.fixtures if in_coords(p.x, p.z)]
        kept_patches = [patch for patch in self.grid.patches if overlaps(patch)]

        referenced_plot_ids = {b.plot_id for b in kept_buildings if b.plot_id is not None} | {
            p.plot_id for p in kept_fixtures if p.plot_id is not None
        }
        kept_plot_ids = {plot.id for plot in self.plots if plot.id in referenced_plot_ids or in_coords(plot.x, plot.z)}
        node_by_id = self.network.node_map()

        kept_places = {
            pid: place
            for pid, place in self.places.items()
            if (place.target_id in kept_bldg_ids)
            or (place.plot_id in kept_plot_ids)
            or (
                place.approach_node_id is not None
                and in_coords(node_by_id[place.approach_node_id].x, node_by_id[place.approach_node_id].z)
            )
        }

        kept_plot_ids |= {place.plot_id for place in kept_places.values() if place.plot_id is not None}
        kept_plots = [plot for plot in self.plots if plot.id in kept_plot_ids]

        referenced_node_ids = {plot.approach_node_id for plot in kept_plots if plot.approach_node_id is not None} | {
            place.approach_node_id for place in kept_places.values() if place.approach_node_id is not None
        }
        kept_nodes = [n for n in self.network.nodes if n.id in referenced_node_ids or in_coords(n.x, n.z)]
        kept_node_ids = {n.id for n in kept_nodes}
        kept_links = [e for e in self.network.links if e.start in kept_node_ids and e.end in kept_node_ids]
        kept_link_ids = {e.id for e in kept_links}

        sanitised_fixtures = [
            p if (p.link_id is None or p.link_id in kept_link_ids) else p.model_copy(update={"link_id": None})
            for p in kept_fixtures
        ]
        return TownDocument(
            schema_version=self.schema_version,
            id=self.id,
            name=self.name,
            seed=self.seed,
            style_region=self.style_region,
            grid=self.grid.model_copy(update={"patches": kept_patches}),
            network=TownNetwork(nodes=kept_nodes, links=kept_links),
            plots=kept_plots,
            buildings=kept_buildings,
            fixtures=sanitised_fixtures,
            places=kept_places,
            environment=self.environment.model_copy(deep=True),
            sim=dict(self.sim),
        )

    def to_json(self, *, indent: int | None = 1) -> str:
        validated = type(self).model_validate(self.model_dump(mode="python"))
        return validated.model_dump_json(indent=indent)

    @classmethod
    def from_json(cls, text: str) -> TownDocument:
        return cls.model_validate_json(text)

    @property
    def lots(self) -> list[TownPlot]:
        """The old name of `plots`."""
        return self.plots

    @property
    def props(self) -> list[PlacedFixture]:
        """The old name of `fixtures`."""
        return self.fixtures


# The class names used up to 1.11, kept so an app can move when it is ready.
TownLot = TownPlot
NetworkEdge = NetworkLink
NetworkEdgeKind = NetworkLinkKind
TerrainPatch = GroundPatch
PlacedProp = PlacedFixture
