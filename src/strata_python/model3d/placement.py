"""Placement-request contracts, Scene Synthesizer adapter, cabinet swapping, and BDDL evaluation.

Pure stdlib + Pydantic (`strata_python.contracts.ApiModel`) so database/API apps can import it without
heavy geometry extras. Implements the Milestone 1 interoperability operations:
- `DeterministicPlacementBackend` and optional `SceneSynthesizerAdapter` sharing `PlacementRequest` / `PlacementResult`;
- `swap_cabinet` preserving contained instances and normalised openness `[0, 1]` (or raising `CapacityShortfallError`);
- `move_item` producing a new immutable `WorldStateSnapshot` revision with zero duplicate instance IDs;
- `evaluate_bddl` evaluating `(inside ...)`, `(ontop ...)`, `(open ...)`, and `(not ...)` while reporting unsupported predicates."""

from __future__ import annotations

import importlib
import re
from collections.abc import Callable, Sequence
from typing import Literal, Protocol

from pydantic import ConfigDict, Field

from strata_python.contracts import ApiModel

Vec3 = tuple[float, float, float]
RelationKind = Literal["inside", "ontop"]


class _PlacementModel(ApiModel):
    """Base model rejecting NaN and infinity."""

    model_config = ConfigDict(allow_inf_nan=False)


class UsableVolume(_PlacementModel):
    """Axis-aligned inner box of a container in the container's own local RH Y-up metre frame."""

    center: Vec3
    size: Vec3

    def contains(self, local_pos: Vec3, *, eps: float = 1e-9) -> bool:
        """Return `True` when `local_pos` lies inside (or on the boundary of) this volume."""
        px, py, pz = local_pos
        cx, cy, cz = self.center
        sx, sy, sz = self.size
        return abs(px - cx) <= sx * 0.5 + eps and abs(py - cy) <= sy * 0.5 + eps and abs(pz - cz) <= sz * 0.5 + eps


class PlacementItemSpec(_PlacementModel):
    """One persistent world instance requested for placement inside or on a container."""

    instance_id: str
    concept_id: str
    name: str
    size_m: Vec3
    colour: str = "#c6ced6"


class PlacementConstraint(_PlacementModel):
    """Declarative relation constraint requested of a placement backend."""

    relation: RelationKind
    item_instance_id: str
    target_container_id: str
    min_clearance_m: float = Field(default=0.0, ge=0.0)


class PlacementRequest(_PlacementModel):
    """Bounded request shared by the in-house deterministic packer and external Scene Synthesizer adapters."""

    request_id: str
    container_id: str
    relation: RelationKind = "inside"
    usable_volume: UsableVolume
    items: list[PlacementItemSpec]
    constraints: list[PlacementConstraint] = Field(default_factory=list[PlacementConstraint])
    spacing_m: float = Field(default=0.02, ge=0.0)


class PlacedItemSpec(_PlacementModel):
    """Resolved persistent world instance placed relative to its parent container."""

    instance_id: str
    concept_id: str
    name: str
    container_id: str
    relation: RelationKind
    local_pos: Vec3
    size_m: Vec3
    colour: str = "#c6ced6"


class PlacementShortfall(_PlacementModel):
    """Structured explanation for an item that could not be placed."""

    instance_id: str
    reason: str


class PlacementResult(_PlacementModel):
    """Result emitted by any `PlacementBackend`."""

    backend: str
    placements: list[PlacedItemSpec]
    unresolved_constraints: list[PlacementConstraint] = Field(default_factory=list[PlacementConstraint])
    shortfalls: list[PlacementShortfall] = Field(default_factory=list[PlacementShortfall])

    @property
    def ok(self) -> bool:
        return not self.shortfalls and not self.unresolved_constraints


class CapacityShortfallError(ValueError):
    """Raised when a replacement or destination container cannot fit the requested items."""

    def __init__(self, message: str, shortfalls: Sequence[PlacementShortfall]) -> None:
        super().__init__(message)
        self.shortfalls = list(shortfalls)


class ContainerState(_PlacementModel):
    """One articulated drawer or surface container inside a building snapshot."""

    instance_id: str
    concept_id: str
    cabinet_instance_id: str
    name: str
    usable_volume: UsableVolume
    lower_limit_m: float = 0.0
    upper_limit_m: float = Field(default=0.35, gt=0.0)
    openness: float = Field(default=0.0, ge=0.0, le=1.0)
    contents_known: bool = True

    def travel_m(self) -> float:
        """Convert semantic openness `[0, 1]` into physical linear travel along the joint axis."""
        return self.lower_limit_m + self.openness * (self.upper_limit_m - self.lower_limit_m)


class BuildingState(_PlacementModel):
    """Lightweight semantic state for a building, queryable without loading 3D geometry."""

    building_id: str
    name: str
    rooms: list[str]
    contents_known: bool = True
    containers: dict[str, ContainerState] = Field(default_factory=dict[str, ContainerState])


class ContainerStatusReport(_PlacementModel):
    """Headless status summary distinguishing `unknown`, `empty`, and `populated` containers."""

    building_id: str
    container_id: str
    status: Literal["unknown", "empty", "populated"]
    contents_known: bool
    openness: float
    travel_m: float
    item_ids: list[str]


class WorldStateSnapshot(_PlacementModel):
    """Immutable master-world revision tracking buildings, containers, and persistent item instances."""

    revision: str
    buildings: dict[str, BuildingState]
    items: list[PlacedItemSpec] = Field(default_factory=list[PlacedItemSpec])

    def find_duplicate_ids(self) -> list[str]:
        """Return any `instance_id` appearing more than once across `items`."""
        seen: set[str] = set()
        dups: list[str] = []
        for item in self.items:
            if item.instance_id in seen:
                dups.append(item.instance_id)
            seen.add(item.instance_id)
        return dups

    def buildings_with_room(self, room_name: str) -> list[BuildingState]:
        """Query buildings containing `room_name` without rendering any scene."""
        target = room_name.strip().lower()
        return [b for b in self.buildings.values() if any(r.lower() == target for r in b.rooms)]

    def container_status(self, building_id: str, container_id: str) -> ContainerStatusReport:
        """Report whether a container's contents are `unknown`, `empty`, or `populated`."""
        building = self.buildings[building_id]
        container = building.containers[container_id]
        known = building.contents_known and container.contents_known
        contained = [
            item.instance_id
            for item in self.items
            if item.container_id == container_id
            and item.relation == "inside"
            and container.usable_volume.contains(item.local_pos)
        ]
        if not known:
            status: Literal["unknown", "empty", "populated"] = "unknown"
        else:
            status = "populated" if contained else "empty"
        return ContainerStatusReport(
            building_id=building_id,
            container_id=container_id,
            status=status,
            contents_known=known,
            openness=container.openness,
            travel_m=container.travel_m(),
            item_ids=contained if known else [],
        )


class PlacementBackend(Protocol):
    """Protocol satisfied by in-house and external placement generators."""

    name: str

    def place(self, request: PlacementRequest) -> PlacementResult: ...


class DeterministicPlacementBackend:
    """In-house row packer respecting `usable_volume` dimensions and per-item spacing."""

    name = "strata-deterministic"

    def place(self, request: PlacementRequest) -> PlacementResult:
        cx, cy, cz = request.usable_volume.center
        vx, vy, vz = request.usable_volume.size
        spacing = request.spacing_m

        min_x = cx - vx * 0.5
        max_x = cx + vx * 0.5
        min_z = cz - vz * 0.5
        max_z = cz + vz * 0.5

        cursor_x = min_x
        cursor_z = min_z
        row_depth = 0.0
        placements: list[PlacedItemSpec] = []
        shortfalls: list[PlacementShortfall] = []

        for item in request.items:
            iw, ih, idp = item.size_m
            if iw > vx + 1e-9 or ih > vy + 1e-9 or idp > vz + 1e-9:
                shortfalls.append(
                    PlacementShortfall(
                        instance_id=item.instance_id,
                        reason=f"Item {item.instance_id} ({iw:.3f}x{ih:.3f}x{idp:.3f} m) exceeds volume ({vx:.3f}x{vy:.3f}x{vz:.3f} m).",
                    )
                )
                continue

            if cursor_x + iw > max_x + 1e-9 and cursor_x > min_x + 1e-9:
                cursor_x = min_x
                cursor_z += row_depth + spacing
                row_depth = 0.0

            if cursor_z + idp > max_z + 1e-9:
                shortfalls.append(
                    PlacementShortfall(
                        instance_id=item.instance_id,
                        reason=f"Container {request.container_id} ran out of floor space for {item.instance_id}.",
                    )
                )
                continue

            local_pos: Vec3 = (
                round(cursor_x + iw * 0.5, 4),
                round(cy - vy * 0.5 + ih * 0.5, 4),
                round(cursor_z + idp * 0.5, 4),
            )
            placements.append(
                PlacedItemSpec(
                    instance_id=item.instance_id,
                    concept_id=item.concept_id,
                    name=item.name,
                    container_id=request.container_id,
                    relation=request.relation,
                    local_pos=local_pos,
                    size_m=item.size_m,
                    colour=item.colour,
                )
            )
            cursor_x += iw + spacing
            row_depth = max(row_depth, idp)

        placed_ids = {p.instance_id for p in placements}
        unresolved = [
            c
            for c in request.constraints
            if c.item_instance_id not in placed_ids
            or c.target_container_id != request.container_id
            or c.relation != request.relation
        ]
        return PlacementResult(
            backend=self.name,
            placements=placements,
            unresolved_constraints=unresolved,
            shortfalls=shortfalls,
        )


class SceneSynthesizerAdapter:
    """Replaceable adapter wrapping optional `scene_synthesizer` (or an injected callable in tests)."""

    name = "scene-synthesizer"

    def __init__(self, synthesizer_fn: Callable[[PlacementRequest], PlacementResult] | None = None) -> None:
        self._synthesizer_fn = synthesizer_fn

    def is_available(self) -> bool:
        if self._synthesizer_fn is not None:
            return True
        try:
            importlib.import_module("scene_synthesizer")
        except ImportError:
            return False
        return True

    def place(self, request: PlacementRequest) -> PlacementResult:
        if self._synthesizer_fn is not None:
            return self._synthesizer_fn(request)
        if not self.is_available():
            return PlacementResult(
                backend=self.name,
                placements=[],
                unresolved_constraints=list(request.constraints),
                shortfalls=[
                    PlacementShortfall(
                        instance_id=item.instance_id,
                        reason="Optional 'scene_synthesizer' package is not installed in this environment.",
                    )
                    for item in request.items
                ],
            )
        # Fallback deterministic packing when package is installed without custom callback binding.
        res = DeterministicPlacementBackend().place(request)
        return res.model_copy(update={"backend": self.name})


def _next_revision(revision: str) -> str:
    match = re.fullmatch(r"(.*?)(\d+)", revision)
    if not match:
        return f"{revision}.1"
    return f"{match.group(1)}{int(match.group(2)) + 1}"


def _item_to_spec(item: PlacedItemSpec) -> PlacementItemSpec:
    return PlacementItemSpec(
        instance_id=item.instance_id,
        concept_id=item.concept_id,
        name=item.name,
        size_m=item.size_m,
        colour=item.colour,
    )


def swap_cabinet(
    snapshot: WorldStateSnapshot,
    building_id: str,
    old_container_id: str,
    new_container: ContainerState,
    *,
    backend: PlacementBackend | None = None,
    revision: str | None = None,
) -> WorldStateSnapshot:
    """Replace `old_container_id` with `new_container`, preserving items and normalised openness if feasible."""
    packer = DeterministicPlacementBackend() if backend is None else backend
    building = snapshot.buildings[building_id]
    old = building.containers[old_container_id]
    contained = [i for i in snapshot.items if i.container_id == old_container_id]
    others = [i for i in snapshot.items if i.container_id != old_container_id]

    request = PlacementRequest(
        request_id=f"swap-{old_container_id}-to-{new_container.instance_id}",
        container_id=new_container.instance_id,
        relation="inside",
        usable_volume=new_container.usable_volume,
        items=[_item_to_spec(i) for i in contained],
    )
    result = packer.place(request)
    if result.shortfalls:
        raise CapacityShortfallError(
            f"Replacement container {new_container.instance_id!r} cannot fit {len(result.shortfalls)} item(s).",
            result.shortfalls,
        )

    preserved = new_container.model_copy(update={"openness": old.openness, "contents_known": old.contents_known})
    next_containers = {k: v for k, v in building.containers.items() if k != old_container_id}
    next_containers[preserved.instance_id] = preserved
    next_buildings = dict(snapshot.buildings)
    next_buildings[building_id] = building.model_copy(update={"containers": next_containers})
    return WorldStateSnapshot(
        revision=_next_revision(snapshot.revision) if revision is None else revision,
        buildings=next_buildings,
        items=[*others, *result.placements],
    )


def move_item(
    snapshot: WorldStateSnapshot,
    item_instance_id: str,
    target_building_id: str,
    target_container_id: str,
    *,
    backend: PlacementBackend | None = None,
    revision: str | None = None,
) -> WorldStateSnapshot:
    """Move `item_instance_id` into `target_container_id`, returning a new revision with zero duplicate IDs."""
    packer = DeterministicPlacementBackend() if backend is None else backend
    target_building = snapshot.buildings[target_building_id]
    target_container = target_building.containers[target_container_id]
    item = next((i for i in snapshot.items if i.instance_id == item_instance_id), None)
    if item is None:
        raise KeyError(f"Item instance {item_instance_id!r} not found in revision {snapshot.revision!r}.")

    existing_in_target = [
        i for i in snapshot.items if i.container_id == target_container_id and i.instance_id != item_instance_id
    ]
    others = [i for i in snapshot.items if i.container_id != target_container_id and i.instance_id != item_instance_id]
    request = PlacementRequest(
        request_id=f"move-{item_instance_id}-to-{target_container_id}",
        container_id=target_container_id,
        relation="inside",
        usable_volume=target_container.usable_volume,
        items=[_item_to_spec(i) for i in [*existing_in_target, item]],
    )
    result = packer.place(request)
    if result.shortfalls:
        raise CapacityShortfallError(
            f"Target container {target_container_id!r} cannot fit {item_instance_id!r}.",
            result.shortfalls,
        )

    next_containers = dict(target_building.containers)
    next_containers[target_container_id] = target_container.model_copy(update={"contents_known": True})
    next_buildings = dict(snapshot.buildings)
    next_buildings[target_building_id] = target_building.model_copy(update={"containers": next_containers})
    next_snapshot = WorldStateSnapshot(
        revision=_next_revision(snapshot.revision) if revision is None else revision,
        buildings=next_buildings,
        items=[*others, *result.placements],
    )
    dups = next_snapshot.find_duplicate_ids()
    if dups:
        raise ValueError(f"Duplicate instance IDs after move: {dups}.")
    return next_snapshot


class BddlReport(_PlacementModel):
    """Result of evaluating grounded BDDL goal predicates against a `WorldStateSnapshot`."""

    satisfied: bool
    results: dict[str, bool]
    unsupported: list[str]


def _tokenize_bddl(expr: str) -> list[str]:
    return re.findall(r"\(|\)|[^\s()]+", expr.strip())


def _parse_atom(tokens: list[str]) -> tuple[str, list[str]]:
    if len(tokens) < 3 or tokens[0] != "(" or tokens[-1] != ")":
        raise ValueError(f"Malformed BDDL expression: {' '.join(tokens)!r}.")
    return tokens[1].lower(), tokens[2:-1]


def evaluate_bddl(
    snapshot: WorldStateSnapshot, goal_predicates: Sequence[str], *, open_threshold: float = 0.25
) -> BddlReport:
    """Evaluate `(inside item container)`, `(ontop item surface)`, `(open container)`, and `(not ...)` predicates."""
    containers: dict[str, ContainerState] = {
        cid: cont for b in snapshot.buildings.values() for cid, cont in b.containers.items()
    }
    items_by_id = {i.instance_id: i for i in snapshot.items}

    def eval_single(expr: str) -> bool | None:
        toks = _tokenize_bddl(expr)
        if len(toks) >= 5 and toks[0] == "(" and toks[1].lower() == "not" and toks[-1] == ")":
            inner = " ".join(toks[2:-1])
            val = eval_single(inner)
            return None if val is None else (not val)
        pred, args = _parse_atom(toks)
        if pred in {"inside", "ontop"} and len(args) == 2:
            item_id, cont_id = args
            item = items_by_id.get(item_id)
            cont = containers.get(cont_id)
            if item is None or cont is None:
                return False
            if item.container_id != cont_id or item.relation != pred:
                return False
            return cont.usable_volume.contains(item.local_pos) if pred == "inside" else True
        if pred == "open" and len(args) == 1:
            cont = containers.get(args[0])
            return False if cont is None else cont.openness >= open_threshold
        return None

    results: dict[str, bool] = {}
    unsupported: list[str] = []
    for raw in goal_predicates:
        val = eval_single(raw)
        if val is None:
            unsupported.append(raw)
        else:
            results[raw] = val
    return BddlReport(
        satisfied=(not unsupported) and all(results.values()),
        results=results,
        unsupported=unsupported,
    )
