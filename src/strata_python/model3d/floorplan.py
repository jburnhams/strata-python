"""Unified interior/exterior floorplan schema shared by `strata-etch` and `strata-game`.

One `FloorplanDocument` defines rooms, wall segments, and openings (doors, windows, archways), emitting:
- `wall_boxes()` — solid wall piers, window sills, and doorway lintels for collision and rendering;
- `opening_boxes()` — exact opening bounds (for glazing panes, door frames, and exterior facade alignment);
- `doorways()` — semantic exterior/interior doorways with outward normals;
- `exterior_openings(facing)` — openings per facade (`pz`, `nz`, `px`, `nx`).

Uses only stdlib (`math`) and `pydantic` so `strata-python[db]` apps can import it without `[model3d]`/`numpy`."""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from typing import Literal

from pydantic import ConfigDict, Field, model_validator

from strata_python.contracts import ApiModel

Vec2 = tuple[float, float]
Vec3 = tuple[float, float, float]
OpeningKind = Literal["door", "window", "archway"]
Facing = Literal["pz", "nz", "px", "nx"]
DoorwayKind = Literal["exterior_door", "interior_door"]

_EPS = 1e-4


class _FloorplanModel(ApiModel):
    """Base model rejecting NaN and infinity without altering shared `ApiModel`."""

    model_config = ConfigDict(allow_inf_nan=False)


class OpeningSpec(_FloorplanModel):
    """A door, window, or archway cut into a `WallSpec`, positioned relative to the wall midpoint."""

    id: str
    kind: OpeningKind
    offset_m: float = 0.0
    width_m: float = Field(gt=0.0)
    height_m: float = Field(gt=0.0)
    sill_m: float = Field(default=0.0, ge=0.0)
    target_room_id: str | None = None


class WallSpec(_FloorplanModel):
    """One wall segment in building-local RH Y-up metres (floor at `y = 0`)."""

    id: str
    start: Vec2
    end: Vec2
    thickness_m: float = Field(default=0.16, gt=0.0)
    height_m: float = Field(default=3.0, gt=0.0)
    colour: str = "#efe7da"
    material: str | None = None
    exterior: bool = False
    room_ids: tuple[str, ...] = ()
    openings: list[OpeningSpec] = Field(default_factory=list[OpeningSpec])

    def length_m(self) -> float:
        """Horizontal length of the wall segment in metres."""
        return math.hypot(self.end[0] - self.start[0], self.end[1] - self.start[1])

    @model_validator(mode="after")
    def _validate_openings(self) -> WallSpec:
        length = self.length_m()
        if length <= _EPS:
            raise ValueError(f"Wall {self.id!r} must have positive length.")
        half = length * 0.5
        seen_ids: set[str] = set()
        spans: list[tuple[float, float, str]] = []
        for op in self.openings:
            if op.id in seen_ids:
                raise ValueError(f"Duplicate opening id {op.id!r} on wall {self.id!r}.")
            seen_ids.add(op.id)
            lo = op.offset_m - op.width_m * 0.5
            hi = op.offset_m + op.width_m * 0.5
            if lo < -half - 1e-6 or hi > half + 1e-6:
                raise ValueError(f"Opening {op.id!r} exceeds bounds of wall {self.id!r}.")
            if op.sill_m + op.height_m > self.height_m + 1e-6:
                raise ValueError(f"Opening {op.id!r} exceeds height of wall {self.id!r}.")
            spans.append((lo, hi, op.id))
        spans.sort(key=lambda item: item[0])
        for prev, curr in itertools.pairwise(spans):
            if curr[0] < prev[1] - 1e-6:
                raise ValueError(f"Openings {prev[2]!r} and {curr[2]!r} overlap on wall {self.id!r}.")
        return self


class WallBox(_FloorplanModel):
    """Axis-aligned or yaw-rotated solid box derived from a `WallSpec`."""

    id: str
    wall_id: str
    x: float
    y: float
    z: float
    width_m: float = Field(gt=0.0)
    height_m: float = Field(gt=0.0)
    depth_m: float = Field(gt=0.0)
    yaw_deg: float = 0.0
    colour: str
    exterior: bool = False
    is_lintel: bool = False
    is_sill: bool = False


class OpeningBox(_FloorplanModel):
    """3D box for a door, window, or archway opening derived from a `WallSpec`."""

    id: str
    wall_id: str
    opening_id: str
    kind: OpeningKind
    x: float
    y: float
    z: float
    width_m: float = Field(gt=0.0)
    height_m: float = Field(gt=0.0)
    depth_m: float = Field(gt=0.0)
    yaw_deg: float = 0.0
    exterior: bool = False


class RoomSpec(_FloorplanModel):
    """One interior room footprint in building-local coordinates."""

    id: str
    concept_id: str
    name: str
    x: float
    z: float
    width_m: float = Field(gt=0.0)
    depth_m: float = Field(gt=0.0)
    floor_colour: str
    wall_colour: str


class DoorwaySpec(_FloorplanModel):
    """Doorway or open archway people can walk through, derived from a wall opening."""

    id: str
    wall_id: str
    opening_id: str
    kind: DoorwayKind
    local_pos: Vec3
    normal: Vec3
    width_m: float = Field(gt=0.0)
    height_m: float = Field(gt=0.0)
    room_ids: tuple[str, ...] = ()


def _clean_dim(value: float) -> float:
    """Trim float noise without distorting or zeroing small positive dimensions."""
    rounded = round(value, 6)
    return rounded if rounded > 0.0 and abs(value - rounded) < 1e-9 else value


def _box_dims(wall: WallSpec, seg_len: float) -> tuple[float, float, float]:
    """Return `(width_m, depth_m, yaw_deg)` for a span along `wall`."""
    dx = wall.end[0] - wall.start[0]
    dz = wall.end[1] - wall.start[1]
    length = _clean_dim(seg_len)
    if abs(dz) < 1e-6:
        return (length, wall.thickness_m, 0.0)
    if abs(dx) < 1e-6:
        return (wall.thickness_m, length, 0.0)
    return (length, wall.thickness_m, round(-math.degrees(math.atan2(dz, dx)), 4))


def _wall_point(wall: WallSpec, offset_m: float) -> Vec2:
    length = wall.length_m()
    mx = (wall.start[0] + wall.end[0]) * 0.5
    mz = (wall.start[1] + wall.end[1]) * 0.5
    ux = (wall.end[0] - wall.start[0]) / length
    uz = (wall.end[1] - wall.start[1]) / length
    return (round(mx + ux * offset_m, 4), round(mz + uz * offset_m, 4))


class FloorplanDocument(_FloorplanModel):
    """Unified building-local floorplan driving exterior openings, interior walls, and doorways."""

    schema_version: int = 1
    id: str
    name: str
    width_m: float = Field(gt=0.0)
    depth_m: float = Field(gt=0.0)
    height_m: float = Field(default=3.0, gt=0.0)
    rooms: list[RoomSpec] = Field(default_factory=list[RoomSpec])
    walls: list[WallSpec] = Field(default_factory=list[WallSpec])
    exit_door_pos: Vec3
    spawn_pos: Vec3
    spawn_yaw_deg: float = 0.0

    @model_validator(mode="after")
    def _validate_refs(self) -> FloorplanDocument:
        room_ids: set[str] = set()
        for room in self.rooms:
            if room.id in room_ids:
                raise ValueError(f"Duplicate room id {room.id!r} in floorplan {self.id!r}.")
            room_ids.add(room.id)
        wall_ids: set[str] = set()
        seen_opening_keys: set[str] = set()
        for wall in self.walls:
            if wall.id in wall_ids:
                raise ValueError(f"Duplicate wall id {wall.id!r} in floorplan {self.id!r}.")
            wall_ids.add(wall.id)
            for rid in wall.room_ids:
                if rid not in room_ids:
                    raise ValueError(f"Wall {wall.id!r} references unknown room {rid!r}.")
            for op in wall.openings:
                derived_key = f"{wall.id}_{op.id}"
                if derived_key in seen_opening_keys:
                    raise ValueError(f"Colliding opening key {derived_key!r} in floorplan {self.id!r}.")
                seen_opening_keys.add(derived_key)
        return self

    def _exterior_outward_normal(self, wall: WallSpec) -> Vec2:
        """Return unit outward 2D normal `(nx, nz)` for an exterior wall relative to its room centroid."""
        length = wall.length_m()
        dx = wall.end[0] - wall.start[0]
        dz = wall.end[1] - wall.start[1]
        mx = (wall.start[0] + wall.end[0]) * 0.5
        mz = (wall.start[1] + wall.end[1]) * 0.5
        room_by_id = {r.id: r for r in self.rooms}
        ref_rooms = [room_by_id[rid] for rid in wall.room_ids if rid in room_by_id] or list(self.rooms)
        if ref_rooms:
            rx = sum(r.x for r in ref_rooms) / len(ref_rooms)
            rz = sum(r.z for r in ref_rooms) / len(ref_rooms)
        else:
            rx, rz = 0.0, 0.0
        nx, nz = -dz / length, dx / length
        if nx * (mx - rx) + nz * (mz - rz) < 0.0:
            nx, nz = -nx, -nz
        return (nx, nz)

    def wall_boxes(self) -> list[WallBox]:
        """Expand every wall and its openings into solid piers, window sills, and lintels."""
        out: list[WallBox] = []
        for wall in self.walls:
            half = wall.length_m() * 0.5
            ordered = sorted(wall.openings, key=lambda op: op.offset_m - op.width_m * 0.5)
            cursor = -half
            pier_idx = 0
            for op in ordered:
                op_lo = op.offset_m - op.width_m * 0.5
                op_hi = op.offset_m + op.width_m * 0.5
                if op_lo - cursor > _EPS:
                    seg_len = op_lo - cursor
                    cx, cz = _wall_point(wall, (cursor + op_lo) * 0.5)
                    bw, bd, yaw = _box_dims(wall, seg_len)
                    out.append(
                        WallBox(
                            id=f"{wall.id}_pier_{pier_idx}",
                            wall_id=wall.id,
                            x=cx,
                            y=round(wall.height_m * 0.5, 4),
                            z=cz,
                            width_m=bw,
                            height_m=wall.height_m,
                            depth_m=bd,
                            yaw_deg=yaw,
                            colour=wall.colour,
                            exterior=wall.exterior,
                        )
                    )
                    pier_idx += 1
                ox, oz = _wall_point(wall, op.offset_m)
                ow, od, oyaw = _box_dims(wall, op.width_m)
                if op.sill_m > _EPS:
                    out.append(
                        WallBox(
                            id=f"{wall.id}_{op.id}_sill",
                            wall_id=wall.id,
                            x=ox,
                            y=round(op.sill_m * 0.5, 4),
                            z=oz,
                            width_m=ow,
                            height_m=_clean_dim(op.sill_m),
                            depth_m=od,
                            yaw_deg=oyaw,
                            colour=wall.colour,
                            exterior=wall.exterior,
                            is_sill=True,
                        )
                    )
                top = op.sill_m + op.height_m
                lintel_h = wall.height_m - top
                if lintel_h > _EPS:
                    out.append(
                        WallBox(
                            id=f"{wall.id}_{op.id}_lintel",
                            wall_id=wall.id,
                            x=ox,
                            y=round(top + lintel_h * 0.5, 4),
                            z=oz,
                            width_m=ow,
                            height_m=_clean_dim(lintel_h),
                            depth_m=od,
                            yaw_deg=oyaw,
                            colour=wall.colour,
                            exterior=wall.exterior,
                            is_lintel=True,
                        )
                    )
                cursor = op_hi
            if half - cursor > _EPS:
                seg_len = half - cursor
                cx, cz = _wall_point(wall, (cursor + half) * 0.5)
                bw, bd, yaw = _box_dims(wall, seg_len)
                out.append(
                    WallBox(
                        id=f"{wall.id}_pier_{pier_idx}",
                        wall_id=wall.id,
                        x=cx,
                        y=round(wall.height_m * 0.5, 4),
                        z=cz,
                        width_m=bw,
                        height_m=wall.height_m,
                        depth_m=bd,
                        yaw_deg=yaw,
                        colour=wall.colour,
                        exterior=wall.exterior,
                    )
                )
        return out

    def opening_boxes(self) -> list[OpeningBox]:
        """Return exact 3D bounding boxes for every opening across all walls."""
        out: list[OpeningBox] = []
        for wall in self.walls:
            for op in wall.openings:
                cx, cz = _wall_point(wall, op.offset_m)
                bw, bd, yaw = _box_dims(wall, op.width_m)
                out.append(
                    OpeningBox(
                        id=f"{wall.id}_{op.id}",
                        wall_id=wall.id,
                        opening_id=op.id,
                        kind=op.kind,
                        x=cx,
                        y=round(op.sill_m + op.height_m * 0.5, 4),
                        z=cz,
                        width_m=bw,
                        height_m=op.height_m,
                        depth_m=bd,
                        yaw_deg=yaw,
                        exterior=wall.exterior,
                    )
                )
        return out

    def doorways(self) -> list[DoorwaySpec]:
        """Return navigable doorways and open archways with outward normals on exterior walls."""
        out: list[DoorwaySpec] = []
        for wall in self.walls:
            length = wall.length_m()
            dx = wall.end[0] - wall.start[0]
            dz = wall.end[1] - wall.start[1]
            for op in wall.openings:
                if op.kind == "window":
                    continue
                cx, cz = _wall_point(wall, op.offset_m)
                if wall.exterior:
                    nx, nz = self._exterior_outward_normal(wall)
                else:
                    nx, nz = -dz / length, dx / length
                out.append(
                    DoorwaySpec(
                        id=f"doorway_{wall.id}_{op.id}",
                        wall_id=wall.id,
                        opening_id=op.id,
                        kind="exterior_door" if wall.exterior else "interior_door",
                        local_pos=(cx, op.sill_m, cz),
                        normal=(round(nx, 4), 0.0, round(nz, 4)),
                        width_m=op.width_m,
                        height_m=op.height_m,
                        room_ids=wall.room_ids,
                    )
                )
        return out

    def portals(self) -> list[DoorwaySpec]:
        """The old name of `doorways()`."""
        return self.doorways()

    def room_at(self, x: float, z: float) -> RoomSpec | None:
        """Return the room containing `(x, z)` in building-local metres, or `None` if outside."""
        for room in self.rooms:
            if abs(x - room.x) <= room.width_m * 0.5 and abs(z - room.z) <= room.depth_m * 0.5:
                return room
        return None

    def exterior_openings(self, facing: Facing) -> list[OpeningSpec]:
        """Return all openings on exterior walls facing `pz` (+Z), `nz` (-Z), `px` (+X), or `nx` (-X)."""
        out: list[OpeningSpec] = []
        for wall in self.walls:
            if not wall.exterior:
                continue
            nx, nz = self._exterior_outward_normal(wall)
            match = (
                (facing == "pz" and nz > 0.5)
                or (facing == "nz" and nz < -0.5)
                or (facing == "px" and nx > 0.5)
                or (facing == "nx" and nx < -0.5)
            )
            if match:
                out.extend(wall.openings)
        return out

    def to_json(self, *, indent: int | None = 1) -> str:
        validated = type(self).model_validate(self.model_dump(mode="python"))
        return validated.model_dump_json(indent=indent)

    @classmethod
    def from_json(cls, text: str) -> FloorplanDocument:
        return cls.model_validate_json(text)


def rectangular_floorplan(
    *,
    plan_id: str,
    name: str,
    width_m: float,
    depth_m: float,
    rooms: Sequence[RoomSpec],
    height_m: float = 3.0,
    wall_colour: str = "#efe7da",
    door_width_m: float = 1.2,
    door_height_m: float = 2.15,
    door_offset_m: float = 0.0,
    split_z: float | None = None,
    front_windows: Sequence[float] = (),
    back_windows: Sequence[float] = (),
    side_windows: Sequence[float] = (),
    window_width_m: float = 1.1,
    window_height_m: float = 1.15,
    window_sill_m: float = 0.95,
    spawn_pos: Vec3 | None = None,
    spawn_yaw_deg: float = 0.0,
    exterior_thickness_m: float = 0.16,
    partition_thickness_m: float = 0.14,
) -> FloorplanDocument:
    """Build a canonical rectangular floorplan with front door (+Z), optional windows, and optional room split."""
    hw, hd = width_m * 0.5, depth_m * 0.5
    all_room_ids = tuple(r.id for r in rooms)

    def window_ops(prefix: str, offsets: Sequence[float]) -> list[OpeningSpec]:
        return [
            OpeningSpec(
                id=f"{prefix}_win_{i}",
                kind="window",
                offset_m=offset,
                width_m=window_width_m,
                height_m=window_height_m,
                sill_m=window_sill_m,
            )
            for i, offset in enumerate(offsets)
        ]

    walls = [
        WallSpec(
            id="wall_north",
            start=(-hw, -hd),
            end=(hw, -hd),
            thickness_m=exterior_thickness_m,
            height_m=height_m,
            colour=wall_colour,
            exterior=True,
            room_ids=all_room_ids,
            openings=window_ops("north", back_windows),
        ),
        WallSpec(
            id="wall_south",
            start=(-hw, hd),
            end=(hw, hd),
            thickness_m=exterior_thickness_m,
            height_m=height_m,
            colour=wall_colour,
            exterior=True,
            room_ids=all_room_ids,
            openings=[
                OpeningSpec(
                    id="front_door",
                    kind="door",
                    offset_m=door_offset_m,
                    width_m=door_width_m,
                    height_m=door_height_m,
                ),
                *window_ops("south", front_windows),
            ],
        ),
        WallSpec(
            id="wall_west",
            start=(-hw, -hd),
            end=(-hw, hd),
            thickness_m=exterior_thickness_m,
            height_m=height_m,
            colour=wall_colour,
            exterior=True,
            room_ids=all_room_ids,
            openings=window_ops("west", side_windows),
        ),
        WallSpec(
            id="wall_east",
            start=(hw, -hd),
            end=(hw, hd),
            thickness_m=exterior_thickness_m,
            height_m=height_m,
            colour=wall_colour,
            exterior=True,
            room_ids=all_room_ids,
            openings=window_ops("east", side_windows),
        ),
    ]
    if split_z is not None:
        if abs(split_z) >= hd - _EPS:
            raise ValueError(f"split_z ({split_z}) must lie strictly inside ({-hd}, {hd}).")
        walls.append(
            WallSpec(
                id="wall_partition",
                start=(-hw, split_z),
                end=(hw, split_z),
                thickness_m=partition_thickness_m,
                height_m=height_m,
                colour=wall_colour,
                exterior=False,
                room_ids=all_room_ids,
                openings=[
                    OpeningSpec(
                        id="partition_door",
                        kind="door",
                        offset_m=0.0,
                        width_m=door_width_m,
                        height_m=door_height_m,
                    )
                ],
            )
        )

    spawn_x = door_offset_m
    spawn_z = round(min(max(hd - 1.1, -hd + 0.35), hd - 0.35), 4)
    if split_z is not None:
        clearance = partition_thickness_m * 0.5 + 0.25
        if abs(spawn_z - split_z) < clearance or spawn_z < split_z:
            south_span = hd - split_z
            north_span = split_z + hd
            if south_span >= 2.0 * clearance:
                spawn_z = round((split_z + hd) * 0.5, 4)
            elif north_span >= 2.0 * clearance:
                spawn_z = round((-hd + split_z) * 0.5, 4)
            else:
                # Neither bay has clearance beside a very thick partition: spawn inside the open doorway at x=0.
                spawn_x = 0.0
                spawn_z = round(split_z, 4)
    default_spawn: Vec3 = (spawn_x, 1.55, spawn_z)
    return FloorplanDocument(
        id=plan_id,
        name=name,
        width_m=width_m,
        depth_m=depth_m,
        height_m=height_m,
        rooms=list(rooms),
        walls=walls,
        exit_door_pos=(door_offset_m, 0.0, hd),
        spawn_pos=default_spawn if spawn_pos is None else spawn_pos,
        spawn_yaw_deg=spawn_yaw_deg,
    )


# The class names used up to 1.11, kept so an app can move when it is ready.
PortalSpec = DoorwaySpec
PortalKind = DoorwayKind
