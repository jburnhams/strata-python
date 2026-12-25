"""`strata.maths.arrange_pieces@1` (MEP arrange-pieces spec): join two pieces into different shapes, fill out a bigger
copy of a shape, give every one-eared rabbit its second ear, or tile a floor with three sizes. (Moving two matchsticks
is `manipulatives` with a `moves` rule of 2.)

A piece's pose is `at` (where its own origin goes), `turn` (degrees, clockwise on screen) and `flip` (mirrored left to
right before turning). No search is made for an arrangement: an author gives a `witness`, and it is checked."""

from __future__ import annotations

import itertools
import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, model_validator

from strata_python.exercises import Verdict
from strata_python.maths._geometry import (
    Point,
    area,
    ccw,
    corners,
    is_simple,
    overlap,
    segment_distance,
    triangles,
)
from strata_python.maths._marks import number
from strata_python.maths._parts import Part, verdict
from strata_python.maths._picture_family import BAD, PictureFamily, as_list, as_map
from strata_python.templates.pool import PooledParams

__all__ = [
    "ArrangePiecesGenerator",
    "ArrangePiecesParams",
    "arrange_pieces_parts",
    "check_arrange_pieces",
    "example_arrange_pieces",
]

_MAX_PIECES = 12
_MAX_ATTEMPTS = 12


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class Piece(_Frozen):
    id: str = Field(pattern=r"^[a-z0-9-]{1,20}$")
    polygon: tuple[Point, ...] = Field(min_length=3, max_length=12)
    count: int = Field(default=1, ge=1, le=_MAX_PIECES)
    colour: str | None = Field(default=None, max_length=20)
    art: str | None = Field(default=None, max_length=30)


class Goal(_Frozen):
    similar_to: str
    scale: int = Field(ge=2, le=4)


class Joint(_Frozen):
    at: Point
    dir: float = Field(ge=-360, le=360)  # which way it points (ear) or faces (socket)


class Link(_Frozen):
    piece: str
    ear: Joint
    socket: Joint


Paint = Literal["red", "blue", "green", "yellow"]


def _inks() -> dict[str, Paint]:
    return {"R": "red", "B": "blue", "Y": "yellow"}


class Floor(_Frozen):
    cols: int = Field(ge=2, le=20)
    rows: int = Field(ge=2, le=20)


class Tolerance(_Frozen):
    dist_pct: float = Field(default=5.0, gt=0, le=10)
    angle: float = Field(default=8.0, gt=0, le=15)


class ArrangePiecesParams(_Frozen):
    """One stated question."""

    task: Literal["join", "outline", "match", "tile"]
    pieces: tuple[Piece, ...] = Field(default=(), max_length=_MAX_PIECES)
    turn_step: int = Field(default=15, ge=15, le=90)
    flip: bool = True
    need: int | None = Field(default=None, ge=1, le=6)
    goal: Goal | None = None
    links: tuple[Link, ...] = Field(default=(), max_length=_MAX_PIECES)
    floor: Floor | None = None
    tile_sizes: int = Field(default=3, ge=1, le=4)
    max_piece: tuple[int, int] = (2, 2)
    boxes: dict[str, Paint] = Field(default_factory=_inks, max_length=4)
    tolerance: Tolerance = Tolerance()
    witness: dict[str, Any] | None = None

    @model_validator(mode="after")
    def _check(self) -> ArrangePiecesParams:
        if self.task == "tile":
            if self.floor is None or self.pieces or not all(1 <= n <= 4 for n in self.max_piece):
                raise ValueError("tile needs a floor and a max_piece of 1 to 4, and no pieces")
            if len(set(self.boxes.values())) != len(self.boxes) or len(self.boxes) < self.tile_sizes:
                raise ValueError("each size needs an ink of its own")
        else:
            total = sum(p.count for p in self.pieces)
            if not self.pieces or len({p.id for p in self.pieces}) != len(self.pieces) or not 2 <= total <= _MAX_PIECES:
                raise ValueError("2 to 12 pieces with their own ids")
            for p in self.pieces:
                if not is_simple(p.polygon) or area(p.polygon) < 100 or any(abs(c) > 500 for v in p.polygon for c in v):
                    raise ValueError(f"{p.id} is not a simple shape of a fair size")
            if self.task == "join" and (total != 2 or self.need is None):
                raise ValueError("join takes two pieces and a need")
            if self.task == "outline" and (
                self.goal is None or self.goal.similar_to not in {p.id for p in self.pieces}
            ):
                raise ValueError("outline needs a goal like one of the pieces")
            if self.task == "match" and {x.piece for x in self.links} != {p.id for p in self.pieces}:
                raise ValueError("every piece has an ear and a socket")
            if self.witness is None:
                raise ValueError("give a witness: a right arrangement")
        if not check_arrange_pieces(self, example_arrange_pieces(self)).correct:
            raise ValueError("the witness does not pass" if self.task != "tile" else "the floor cannot be tiled so")
        return self


@dataclass(frozen=True)
class _Pose:
    name: str
    kind: str
    at: Point
    turn: float
    flip: bool


def _instances(q: ArrangePiecesParams) -> dict[str, Piece]:
    return {p.id if p.count == 1 else f"{p.id}-{n + 1}": p for p in q.pieces for n in range(p.count)}


def _turned(v: Point, degrees: float) -> Point:
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    return (v[0] * c - v[1] * s, v[0] * s + v[1] * c)


def _place(pose: _Pose, v: Point) -> Point:
    x, y = _turned((-v[0], v[1]) if pose.flip else v, pose.turn)
    return (pose.at[0] + x, pose.at[1] + y)


def _diameter(p: Piece) -> float:
    return max(math.dist(a, b) for a, b in itertools.combinations(p.polygon, 2))


def _reach(q: ArrangePiecesParams) -> float:
    return max(_diameter(p) for p in q.pieces) * q.tolerance.dist_pct / 100


def _poses(q: ArrangePiecesParams, raw: object) -> list[_Pose] | None:
    """Every piece placed once, or None."""
    rows = as_list(raw, _MAX_PIECES)
    pieces = _instances(q)
    if rows is None:
        return None
    found: dict[str, _Pose] = {}
    for row in rows:
        m = as_map(row, 8)
        if m is None:
            return None
        name, at, turn, flip = (
            m.get("piece"),
            point_any(m.get("at")),
            number(m.get("turn", 0), -3600, 3600),
            m.get("flip", False),
        )
        if not isinstance(name, str) or name not in pieces or name in found or at is None or turn is None:
            return None
        if not isinstance(flip, bool) or (flip and not q.flip):
            return None
        near = round(turn / q.turn_step) * q.turn_step
        found[name] = _Pose(name, pieces[name].id, at, near if abs(near - turn) <= q.tolerance.angle else turn, flip)
    return list(found.values())


def point_any(value: object) -> Point | None:
    """A point on the work area, which may run past the drawn scene."""
    pair = as_list(value, 2)
    if pair is None or len(pair) != 2:
        return None
    x, y = (None if isinstance(v, str) else number(v, -5000, 5000) for v in pair)
    return None if x is None or y is None else (x, y)


def _foot(p: Point, a: Point, b: Point) -> Point:
    """The point of the side a to b nearest to p."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    t = max(0.0, min(1.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / (dx * dx + dy * dy)))
    return (a[0] + dx * t, a[1] + dy * t)


def _snapped(q: ArrangePiecesParams, poses: Sequence[_Pose]) -> list[list[Point]]:
    """Each piece's outline, anticlockwise, moved (never bent) so that near corners and sides meet exactly."""
    pieces, reach = _instances(q), _reach(q)
    placed: list[list[Point]] = []
    waiting = [ccw([_place(p, v) for v in pieces[p.name].polygon]) for p in poses]
    placed.append(waiting.pop(0))
    while waiting:
        # (0 for corner on corner or 1 for corner on side, how far, which piece, the move): corners come first.
        best: tuple[int, float, int, Point] | None = None
        for i, poly in enumerate(waiting):
            for other in placed:
                for v in poly:
                    moves = [(0, math.dist(v, w), w) for w in other]
                    moves += [
                        (1, segment_distance(v, a, b), _foot(v, a, b))
                        for a, b in itertools.pairwise([*other, other[0]])
                    ]
                    for tier, d, w in moves:
                        if d <= reach and (best is None or (tier, d) < best[:2]):
                            best = (tier, d, i, (w[0] - v[0], w[1] - v[1]))
        if best is None:
            placed.append(waiting.pop(0))
            continue
        _, _, i, (dx, dy) = best
        placed.append([(x + dx, y + dy) for x, y in waiting.pop(i)])
    return placed


def _overlapping(polys: Sequence[Sequence[Point]]) -> bool:
    cut = [triangles(p) for p in polys]
    return any(
        overlap(cut[i], cut[j]) > 0.01 * min(area(polys[i]), area(polys[j]))
        for i, j in itertools.combinations(range(len(polys)), 2)
    )


def _union(polys: Sequence[Sequence[Point]], near: float) -> list[Point] | None:
    """The outline of pieces that fit together without a hole, or None."""
    nodes: list[Point] = []

    def node(p: Point) -> int:
        for i, v in enumerate(nodes):
            if math.dist(p, v) <= near:
                return i
        nodes.append(p)
        return len(nodes) - 1

    rings = [[node(v) for v in poly] for poly in polys]
    edges: dict[tuple[int, int], int] = {}
    for ring in rings:
        for a, b in zip(ring, [*ring[1:], ring[0]], strict=True):
            if a == b:
                continue
            start, end = nodes[a], nodes[b]
            on = [i for i, v in enumerate(nodes) if i not in (a, b) and segment_distance(v, start, end) <= near]
            chain = [a, *sorted(on, key=lambda i, at=start: math.dist(nodes[i], at)), b]
            for x, y in itertools.pairwise(chain):
                if edges.get((y, x)):
                    edges[(y, x)] -= 1
                else:
                    edges[(x, y)] = edges.get((x, y), 0) + 1
    out: dict[int, int] = {}
    for (x, y), n in edges.items():
        if n:
            if n > 1 or x in out:
                return None
            out[x] = y
    if not out:
        return None
    start = next(iter(out))
    loop = [start]
    while out.get(loop[-1]) != start:
        step = out.get(loop[-1])
        if step is None or step in loop:
            return None
        loop.append(step)
    return [nodes[i] for i in loop] if len(loop) == len(out) else None


def _sides(q: ArrangePiecesParams, poly: Sequence[Point]) -> list[tuple[float, float]]:
    """Each side's length and the turn at its far end, going anticlockwise."""
    found = corners(ccw(poly), q.tolerance.angle, 1.0)
    out: list[tuple[float, float]] = []
    for i, a in enumerate(found):
        b, c = found[(i + 1) % len(found)], found[(i + 2) % len(found)]
        u, v = (b[0] - a[0], b[1] - a[1]), (c[0] - b[0], c[1] - b[1])
        out.append((math.hypot(*u), math.degrees(math.atan2(u[0] * v[1] - u[1] * v[0], u[0] * v[0] + u[1] * v[1]))))
    return out


def _congruent(q: ArrangePiecesParams, a: Sequence[Point], b: Sequence[Point]) -> bool:
    """The same shape moved, turned or flipped."""
    one = _sides(q, a)
    for other in (_sides(q, b), _sides(q, [(-x, y) for x, y in b])):
        if len(one) != len(other):
            continue
        for k in range(len(other)):
            turned = other[k:] + other[:k]
            if all(
                abs(m - n) <= 2 * _reach(q) and abs(s - t) <= q.tolerance.angle
                for (m, s), (n, t) in zip(one, turned, strict=True)
            ):
                return True
    return False


def _shared_side(a: Sequence[Point], b: Sequence[Point], near: float) -> bool:
    """A whole side of one is a whole side of the other, corner to corner."""
    return any(
        math.dist(p, s) <= near and math.dist(q, r) <= near
        for p, q in itertools.pairwise([*a, a[0]])
        for r, s in itertools.pairwise([*b, b[0]])
    )


def _join(q: ArrangePiecesParams, response: Mapping[str, object]) -> list[Part] | None:
    attempts = as_list(response.get("attempts", []), _MAX_ATTEMPTS)
    if attempts is None:
        return None
    shapes: list[list[Point]] = []
    faults: list[str] = []
    near = _reach(q)
    for attempt in attempts:
        m = as_map(attempt, 4)
        poses = None if m is None else _poses(q, m.get("poses"))
        if poses is None:
            return None
        if len(poses) != 2:
            faults.append("not_joined")
            continue
        polys = _snapped(q, poses)
        if _overlapping(polys):
            faults.append("overlap")
            continue
        union = _union(polys, near) if _shared_side(polys[0], polys[1], near) else None
        if union is None:
            faults.append("not_joined")
        elif any(_congruent(q, union, other) for other in shapes):
            faults.append("repeated")
        else:
            shapes.append(union)
    need = q.need or 1
    fault = faults[0] if faults else "empty"
    return [(f"shape{n + 1}", None if n < len(shapes) else fault) for n in range(need)]


def _outline(q: ArrangePiecesParams, poses: Sequence[_Pose]) -> str | None:
    polys = _snapped(q, poses)
    if _overlapping(polys):
        return "overlap"
    union = _union(polys, _reach(q))
    if union is None:
        return "gap"
    goal = cast("Goal", q.goal)
    unit = next(p for p in q.pieces if p.id == goal.similar_to)
    big = [(x * goal.scale, y * goal.scale) for x, y in unit.polygon]
    return None if _congruent(q, union, big) else "wrong_shape"


def _match(q: ArrangePiecesParams, poses: Sequence[_Pose]) -> list[Part]:
    pieces, reach = _instances(q), _reach(q)
    links = {x.piece: x for x in q.links}

    def joint(p: _Pose, j: Joint) -> tuple[Point, float]:
        return _place(p, j.at), (180 - j.dir if p.flip else j.dir) + p.turn

    ears = {p.name: joint(p, links[p.kind].ear) for p in poses}
    feeds: dict[str, list[str]] = {}
    for p in poses:
        at, facing = joint(p, links[p.kind].socket)
        feeds[p.name] = [
            name
            for name, (tip, way) in ears.items()
            if name != p.name
            and math.dist(tip, at) <= reach
            and abs((way - facing - 180 + 180) % 360 - 180) <= q.tolerance.angle
        ]
    used = [n for found in feeds.values() for n in found]
    polys = {p.name: ccw([_place(p, v) for v in pieces[p.name].polygon]) for p in poses}
    cut = {n: triangles(v) for n, v in polys.items()}
    parts: list[Part] = []
    for p in poses:
        lapped = any(overlap(cut[p.name], cut[n]) > 0.01 * area(polys[p.name]) for n in polys if n != p.name)
        ok = len(feeds[p.name]) == 1 and used.count(p.name) == 1
        parts.append((p.name, "overlap" if lapped else None if ok else "ear_missing"))
    return parts


@dataclass(frozen=True)
class _Tile:
    ink: str
    x: int
    y: int
    w: int
    h: int


def _tiles(q: ArrangePiecesParams, raw: object) -> list[_Tile] | None:
    rows = as_list(raw, 400)
    floor = cast("Floor", q.floor)
    if rows is None:
        return None
    out: list[_Tile] = []
    for row in rows:
        m = as_map(row, 6)
        cell = None if m is None else as_list(m.get("cell"), 2)
        if m is None or cell is None or len(cell) != 2:
            return None
        ink, w, h = m.get("ink"), m.get("w"), m.get("h")
        values = [cell[0], cell[1], w, h]
        if not isinstance(ink, str) or len(ink) > 10 or not all(type(v) is int for v in values):
            return None
        x, y, width, height = cast("list[int]", values)
        big, small = max(q.max_piece), min(q.max_piece)
        if not (width >= 1 and height >= 1 and max(width, height) <= big and min(width, height) <= small):
            return None
        if not (0 <= x <= floor.cols - width and 0 <= y <= floor.rows - height):
            return None
        out.append(_Tile(ink, x, y, width, height))
    return out


def _tile(q: ArrangePiecesParams, response: Mapping[str, object]) -> list[Part] | None:
    tiles = _tiles(q, response.get("tiles", []))
    inputs = as_map(response.get("inputs", {}), 8)
    if tiles is None or inputs is None:
        return None
    floor = cast("Floor", q.floor)
    cells = [(x, y) for t in tiles for x in range(t.x, t.x + t.w) for y in range(t.y, t.y + t.h)]
    sizes: dict[tuple[int, int], set[str]] = {}
    for t in tiles:
        sizes.setdefault((min(t.w, t.h), max(t.w, t.h)), set()).add(t.ink)
    reason = None
    if not tiles:
        reason = "empty"
    elif len(cells) != len(set(cells)):
        reason = "overlap"
    elif len(cells) != floor.cols * floor.rows:
        reason = "gap"
    elif len(sizes) != q.tile_sizes:
        reason = "wrong_sizes"
    elif (
        any(len(inks) != 1 for inks in sizes.values())
        or len({ink for inks in sizes.values() for ink in inks}) != len(sizes)
        or not {t.ink for t in tiles} <= set(q.boxes.values())
    ):
        reason = "wrong_ink"
    parts: list[Part] = [("floor", reason)]
    for box, ink in q.boxes.items():
        raw = inputs.get(box)
        count = sum(t.ink == ink for t in tiles)
        if raw is None or raw == "":
            parts.append((box, "empty"))
        else:
            parts.append((box, None if number(raw, 0, 400) == count else "wrong_count"))
    return parts


def arrange_pieces_parts(q: ArrangePiecesParams, response: Mapping[str, object]) -> list[Part] | None:
    """Each shape, piece or box with why it is wrong; None for a response that cannot be read."""
    if q.task == "tile":
        return _tile(q, response)
    if q.task == "join":
        return _join(q, response)
    attempts = as_list(response.get("attempts", []), _MAX_ATTEMPTS)
    if attempts is None:
        return None
    if not attempts:
        return [("shape", "empty")]
    last = as_map(attempts[-1], 4)
    poses = None if last is None else _poses(q, last.get("poses"))
    if poses is None:
        return None
    if len(poses) != len(_instances(q)):
        return [("shape", "gap" if q.task == "outline" else "ear_missing")]
    return [("shape", _outline(q, poses))] if q.task == "outline" else _match(q, poses)


def check_arrange_pieces(q: ArrangePiecesParams, response: Mapping[str, object]) -> Verdict:
    """Judge an untrusted response; never raises."""
    parts = arrange_pieces_parts(q, response)
    return BAD if parts is None else verdict(parts)


def _tiling(q: ArrangePiecesParams) -> dict[str, Any]:
    """One of each size but the single squares, which fill the rest."""
    floor = cast("Floor", q.floor)
    big, small = max(q.max_piece), min(q.max_piece)
    shapes = [(w, h) for h in range(1, small + 1) for w in range(h, big + 1) if (w, h) != (1, 1)]
    chosen = shapes[: q.tile_sizes - 1]
    inks = list(q.boxes.values())
    taken: set[tuple[int, int]] = set()
    tiles: list[dict[str, Any]] = []
    for ink, (w, h) in zip(inks[1:], chosen, strict=False):
        for y, x, (a, b) in itertools.product(range(floor.rows), range(floor.cols), ((w, h), (h, w))):
            cells = {(i, j) for i in range(x, x + a) for j in range(y, y + b)}
            if x + a <= floor.cols and y + b <= floor.rows and not cells & taken:
                taken |= cells
                tiles.append({"ink": ink, "cell": [x, y], "w": a, "h": b})
                break
    tiles += [
        {"ink": inks[0], "cell": [x, y], "w": 1, "h": 1}
        for x in range(floor.cols)
        for y in range(floor.rows)
        if (x, y) not in taken
    ]
    return {"tiles": tiles, "inputs": {box: sum(t["ink"] == ink for t in tiles) for box, ink in q.boxes.items()}}


def example_arrange_pieces(q: ArrangePiecesParams) -> dict[str, Any]:
    """A correct response: the witness, or a tiling."""
    if q.witness is not None:
        return q.witness
    return _tiling(q) if q.task == "tile" else {}


def _prompt(q: ArrangePiecesParams) -> str:
    if q.task == "join":
        return "Join the two pieces side to side to make different shapes."
    if q.task == "outline":
        return "Use all the pieces to make the same shape, only bigger."
    if q.task == "match":
        return "Put them together so that each one has two ears."
    return f"Cover the floor with {q.tile_sizes} sizes of tile, one colour for each size. Count each colour."


def _pose(name: str, at: Point, turn: float = 0, flip: bool = False) -> dict[str, Any]:
    return {"piece": name, "at": list(at), "turn": turn, "flip": flip}


def _made(rng: random.Random, task: str | None) -> ArrangePiecesParams:
    spec: dict[str, Any]
    piece: dict[str, Any]
    poses: list[dict[str, Any]]
    task = task or rng.choice(("join", "outline", "match", "tile"))
    if task == "tile":
        floor = {"cols": rng.randint(5, 12), "rows": rng.randint(3, 5)}
        return ArrangePiecesParams.model_validate({"task": task, "floor": floor})
    if task == "join":
        u = float(rng.randrange(40, 61, 5))
        across, up = rng.choice(((4, 3), (3, 2), (5, 3), (2, 1)))
        w, h = across * u, up * u
        attempts = [
            [_pose("t-1", (300, 300)), _pose("t-2", (300 + w, 300 + h), 180)],
            [_pose("t-1", (300, 300)), _pose("t-2", (300 + w, 300), 180)],
            [_pose("t-1", (300, 300)), _pose("t-2", (300, 300), 0, True)],
        ]
        piece = {"id": "t", "polygon": [[0, 0], [w, 0], [0, h]], "count": 2}
        spec = {"task": task, "pieces": [piece], "need": 3, "witness": {"attempts": [{"poses": p} for p in attempts]}}
    elif task == "outline":
        u = float(rng.randrange(40, 85, 5))
        piece = {"id": "s", "polygon": [[0, 0], [u, 0], [u, u], [0, u]], "count": 4}
        corners_: list[Point] = [(100, 100), (100 + u, 100), (100, 100 + u), (100 + u, 100 + u)]
        poses = [_pose(f"s-{n + 1}", p) for n, p in enumerate(corners_)]
        spec = {
            "task": task,
            "pieces": [piece],
            "goal": {"similar_to": "s", "scale": 2},
            "witness": {"attempts": [{"poses": poses}]},
        }
    else:
        ear, socket = (80.0, 0.0), _turned((45.0, 0.0), 60)
        poses = []
        at: Point = (float(rng.randrange(300, 500, 10)), 300.0)
        for k in range(3):
            turn = 120.0 * k
            poses.append(_pose(f"r-{k + 1}", (round(at[0], 3), round(at[1], 3)), turn))
            e, s = _turned(ear, turn), _turned(socket, turn + 120)
            at = (at[0] + e[0] - s[0], at[1] + e[1] - s[1])
        piece = {"id": "r", "polygon": [[-25, -25], [25, -25], [25, 25], [-25, 25]], "count": 3, "art": "rabbit"}
        link = {"piece": "r", "ear": {"at": list(ear), "dir": 0}, "socket": {"at": list(socket), "dir": 60}}
        spec = {"task": task, "pieces": [piece], "links": [link], "witness": {"attempts": [{"poses": poses}]}}
    return ArrangePiecesParams.model_validate(spec)


class ArrangePiecesGeneratorParams(PooledParams, _Frozen):
    task: Literal["join", "outline", "match", "tile"] | None = None
    spec: ArrangePiecesParams | None = None


class ArrangePiecesGenerator(PictureFamily[ArrangePiecesParams]):
    """Native generator for `strata.maths.arrange_pieces@1`."""

    ref = "strata.maths.arrange_pieces"
    question_model = ArrangePiecesParams
    params_model = ArrangePiecesGeneratorParams

    def question(self, params: BaseModel, rng: random.Random) -> ArrangePiecesParams:
        p = cast("ArrangePiecesGeneratorParams", params)
        return p.spec or _made(rng, p.task)

    def stimulus(self, q: ArrangePiecesParams, rng: random.Random) -> dict[str, Any]:
        out: dict[str, Any] = {"kind": "arrange_pieces", "task": q.task, "prompt": _prompt(q)}
        if q.task == "tile":
            return out | {
                "floor": cast("Floor", q.floor).model_dump(mode="json"),
                "max_piece": list(q.max_piece),
                "inks": list(q.boxes.values()),
                "boxes": dict(q.boxes),
            }
        out["turn_step"], out["flip"] = q.turn_step, q.flip
        out["pieces"] = [
            {"id": name, "polygon": [list(v) for v in p.polygon], "turn": rng.randrange(0, 360, q.turn_step)}
            | ({"colour": p.colour} if p.colour else {})
            | ({"art": p.art} if p.art else {})
            for name, p in _instances(q).items()
        ]
        if q.task == "match":
            out["links"] = [x.model_dump(mode="json") for x in q.links]  # the board draws the ears
        if q.task == "join":
            out["keep"] = True
        return out

    def example(self, q: ArrangePiecesParams) -> dict[str, Any]:
        return example_arrange_pieces(q)

    def judge(self, q: ArrangePiecesParams, response: Mapping[str, object]) -> Verdict:
        return check_arrange_pieces(q, response)

    def traps(self, q: ArrangePiecesParams) -> list[tuple[dict[str, Any], str]]:
        if q.task == "tile":
            good = _tiling(q)
            return [(good | {"tiles": good["tiles"][:-1]}, "gap")]
        return []
