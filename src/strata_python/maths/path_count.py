"""`strata.maths.path_count@1`: routes on an authored map (MEP path-count spec).

Reach, length, crossings, closest and furthest, sum-to-target, finding every route and saying where each entrance comes
out (MEP routes-and-mazes spec). Every answer is computed from the
graph, never keyed by hand; the stimulus carries the map only, with no lengths or counts. Lengths are polyline lengths
in the map's 0 to 1 units. The wobbly-finger snapping of a drag lives in the board (strata-react `PathMap`), which sends
node ids."""

from __future__ import annotations

import heapq
import math
import random
from collections.abc import Mapping, Sequence
from itertools import combinations, pairwise
from typing import Annotated, Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, model_validator

from strata_python.exercises import Verdict
from strata_python.maths._common import format_text, is_strict_int
from strata_python.templates.model import (
    BuiltRound,
    EmptyModel,
    SampleResponses,
    Step,
    TrapResponse,
    VerificationContext,
    Wording,
)
from strata_python.templates.pool import PooledParams, drawn

__all__ = [
    "Edge",
    "Node",
    "PathCountGenerator",
    "PathCountGeneratorParams",
    "PathCountParams",
    "Route",
    "Scenery",
    "Walk",
    "all_routes",
    "check_path_count",
    "crossing_counts",
    "exits",
    "extreme_routes",
    "reachable",
    "route_length",
    "shortest_distance",
]

Task = Literal["extreme", "compare", "reach", "crossings", "rank", "all-routes", "sum-route", "exits"]
# Search budget for path enumeration: authored maps are small, and a hostile one must not hang the server.
_MAX_VISITS = 200_000
_MAX_PATH = 60
_MAX_PATHS_SENT = 48
_EPS = 1e-9


class Node(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(min_length=1, max_length=20)
    x: float = Field(ge=0, le=1)
    y: float = Field(ge=0, le=1)
    value: int | None = Field(default=None, ge=0, le=100)
    crossing: bool = False
    label: str | None = Field(default=None, max_length=40)
    # A thing drawn at this place, by the app's own name for it. On a map with pictures a place with nothing to show is
    # only a bend in a road, and the board draws nothing there.
    picture: str | None = Field(default=None, min_length=1, max_length=40)


class Scenery(BaseModel):
    """A picture beside the roads, so that a map looks like a place. It plays no part in the answer."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    picture: str = Field(min_length=1, max_length=40)
    x: float = Field(ge=0, le=1)
    y: float = Field(ge=0, le=1)


class Edge(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    a: str
    b: str
    points: tuple[tuple[float, float], ...] = Field(default=(), max_length=40)
    directed: bool = False


class Route(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(min_length=1, max_length=20)
    path: tuple[str, ...] = Field(min_length=2, max_length=_MAX_PATH)


class PathCountParams(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    task: Task
    nodes: tuple[Node, ...] = Field(min_length=2, max_length=60)
    edges: tuple[Edge, ...] = Field(min_length=1, max_length=120)
    starts: tuple[str, ...] = Field(default=(), max_length=6)
    goals: tuple[str, ...] = Field(default=(), max_length=6)
    routes: tuple[Route, ...] = Field(default=(), max_length=6)
    want: Literal["shortest", "longest"] = "shortest"
    target_sum: int | None = Field(default=None, ge=1, le=100)
    monotone: bool = False
    tie_tolerance: float = Field(default=0.05, ge=0, le=0.5)
    trace: bool = False
    # all-routes: how many small empty maps are offered. Never derived from the number of routes.
    grids: int | None = Field(default=None, ge=1, le=_MAX_PATHS_SENT)
    # The question as read to the pupil; a story map names its own people and places.
    question: str | None = Field(default=None, max_length=300)
    # sum-route: how many different routes are asked for.
    min_routes: int = Field(default=1, ge=1, le=6)
    # Page art drawn under the map; `draw_roads` is false when it already shows the paths (they still steer a trace).
    background: str | None = Field(default=None, min_length=1, max_length=100, pattern=r"^[A-Za-z0-9._/-]+$")
    draw_roads: bool = True
    scenery: tuple[Scenery, ...] = Field(default=(), max_length=12)
    # One per route or start, for the pupil's lines.
    colours: tuple[str, ...] = Field(default=(), max_length=6)

    @model_validator(mode="after")
    def _check(self) -> PathCountParams:
        ids = [n.id for n in self.nodes]
        if len(set(ids)) != len(ids):
            raise ValueError("node ids must be distinct.")
        known = set(ids)
        for edge in self.edges:
            if edge.a not in known or edge.b not in known or edge.a == edge.b:
                raise ValueError(f"edge {edge.a}-{edge.b} must join two different existing nodes.")
        for name in (*self.starts, *self.goals):
            if name not in known:
                raise ValueError(f"no node {name!r}.")
        if self.task in ("extreme", "compare"):
            if len(self.routes) < 2:
                raise ValueError(f"{self.task} needs 2 to 6 routes.")
            if len({r.id for r in self.routes}) != len(self.routes):
                raise ValueError("route ids must be distinct.")
            for route in self.routes:
                if route_length(self, route.path) is None:
                    raise ValueError(f"route {route.id} does not follow the roads.")
        elif not self.starts or not self.goals:
            raise ValueError(f"{self.task} needs starts and goals.")
        if self.min_routes != 1 and self.task != "sum-route":
            raise ValueError("min_routes is for sum-route.")
        if self.min_routes > 1 and len(all_routes(self, limit=self.min_routes)) < self.min_routes:
            raise ValueError("the map has fewer routes than min_routes asks for.")
        if any(not 0 < len(c) <= 20 for c in self.colours):
            raise ValueError("a colour is 1 to 20 characters.")
        if self.colours and len(self.colours) < (len(self.starts) if self.task == "exits" else self.min_routes):
            raise ValueError("colours need one for each route or start.")
        if self.task == "exits":
            if not 2 <= len(self.starts) <= 6 or not 2 <= len(self.goals) <= 6 or self.trace:
                raise ValueError("exits needs 2 to 6 starts and goals, and no trace flag.")
            if len(set(self.starts)) != len(self.starts) or set(self.starts) & set(self.goals):
                raise ValueError("exits needs different starts, none of them a goal.")
            found = exits(self)
            if any(len(g) != 1 for g in found.values()) or len({g[0] for g in found.values() if g}) != len(found):
                raise ValueError("every start must reach exactly one goal, all of them different.")
        if self.task == "sum-route" and (self.target_sum is None or any(n.value is None for n in self.nodes)):
            raise ValueError("sum-route needs target_sum and a value on every node.")
        if self.task in ("all-routes", "sum-route", "crossings") and not all_routes(self, limit=1):
            raise ValueError(f"{self.task} has no route that answers it.")
        if self.task == "crossings" and not crossing_counts(self):
            raise ValueError("crossings counts from the first start to the first goal, which must be joined.")
        if self.task == "all-routes" and len(all_routes(self, limit=_MAX_PATHS_SENT + 1)) > _MAX_PATHS_SENT:
            raise ValueError(f"all-routes can take at most {_MAX_PATHS_SENT} routes.")
        if self.task == "all-routes" and len(all_routes(self, limit=_MAX_PATHS_SENT + 1)) > (self.grids or 10):
            raise ValueError("all-routes needs a map for each route: set grids to at least the number of routes.")
        if self.trace and self.task not in ("all-routes", "sum-route") and not all_routes(self, limit=1):
            raise ValueError("trace needs a route from a start to a goal.")
        if self.task == "rank" and any(shortest_distance(self, g) is None for g in self.goals):
            raise ValueError("rank needs every goal to be reachable.")
        return self


def _node_map(p: PathCountParams) -> dict[str, Node]:
    return {n.id: n for n in p.nodes}


def _edge_length(nodes: Mapping[str, Node], e: Edge) -> float:
    pts = [(nodes[e.a].x, nodes[e.a].y), *e.points, (nodes[e.b].x, nodes[e.b].y)]
    return sum(math.dist(a, b) for a, b in pairwise(pts))


def _adjacency(p: PathCountParams, reverse: bool = False) -> dict[str, dict[str, float]]:
    """Neighbour to shortest edge length; a monotone map only lets a step go right or up (y grows downwards)."""
    nodes = _node_map(p)
    out: dict[str, dict[str, float]] = {n: {} for n in nodes}
    for e in p.edges:
        length = _edge_length(nodes, e)
        ways = [(e.a, e.b)] if e.directed else [(e.a, e.b), (e.b, e.a)]
        for u, v in ways:
            if p.monotone and not (nodes[v].x >= nodes[u].x - _EPS and nodes[v].y <= nodes[u].y + _EPS):
                continue
            if reverse:
                u, v = v, u
            out[u][v] = min(length, out[u].get(v, math.inf))
    return out


def route_length(p: PathCountParams, path: Sequence[str]) -> float | None:
    """The length of a walk along the roads, or None if two nodes are not joined, or a node repeats."""
    adj = _adjacency(p)
    if len(path) < 2 or len(set(path)) != len(path):
        return None
    total = 0.0
    for a, b in pairwise(path):
        if b not in adj.get(a, {}):
            return None
        total += adj[a][b]
    return total


def _dijkstra(adj: Mapping[str, Mapping[str, float]], sources: Sequence[str]) -> dict[str, float]:
    dist = dict.fromkeys(sources, 0.0)
    heap = [(0.0, s) for s in sources]
    heapq.heapify(heap)
    while heap:
        d, u = heapq.heappop(heap)
        if d > dist.get(u, math.inf):
            continue
        for v, w in adj.get(u, {}).items():
            if d + w < dist.get(v, math.inf) - _EPS:
                dist[v] = d + w
                heapq.heappush(heap, (d + w, v))
    return dist


def shortest_distance(p: PathCountParams, goal: str) -> float | None:
    """Shortest length from any start to `goal`, or None if it cannot be reached."""
    return _dijkstra(_adjacency(p), p.starts).get(goal)


def reachable(p: PathCountParams) -> dict[str, bool]:
    """For each start, whether some goal can be reached from it."""
    adj = _adjacency(p)
    return {s: any(g in _dijkstra(adj, [s]) for g in p.goals) for s in p.starts}


def all_routes(p: PathCountParams, limit: int = 1000) -> list[list[str]]:
    """Every simple route from a start to a goal (for sum-route, only those summing to the target), up to `limit`.

    A route ends at the first goal it meets."""
    adj = _adjacency(p)
    # Only walk towards nodes that can still reach a goal, so dead ends cost nothing.
    alive = set(_dijkstra(_adjacency(p, reverse=True), p.goals))
    values = {n.id: n.value or 0 for n in p.nodes}
    target = p.target_sum if p.task == "sum-route" else None
    goals = set(p.goals)
    found: list[list[str]] = []
    visits = 0

    def walk(path: list[str], seen: set[str], total: int) -> None:
        nonlocal visits
        visits += 1
        if visits > _MAX_VISITS or len(found) >= limit:
            return
        here = path[-1]
        if here in goals and len(path) > 1:
            if target is None or total == target:
                found.append(list(path))
            return
        if target is not None and total > target:
            return
        for nxt in sorted(adj[here]):
            if nxt not in seen and nxt in alive:
                seen.add(nxt)
                path.append(nxt)
                walk(path, seen, total + values[nxt])
                path.pop()
                seen.discard(nxt)

    for start in dict.fromkeys(p.starts):  # a start listed twice is still one set of routes
        walk([start], {start}, values[start])
    return found


def exits(p: PathCountParams) -> dict[str, list[str]]:
    """For each start, the goals it can reach without walking on through another goal."""
    adj = _adjacency(p)
    ends = set(p.goals)
    out: dict[str, list[str]] = {}
    for start in p.starts:
        seen, todo = {start}, [start]
        while todo:
            here = todo.pop()
            if here in ends:
                continue
            fresh = [n for n in adj[here] if n not in seen]
            seen.update(fresh)
            todo += fresh
        out[start] = sorted(seen & ends)
    return out


def _way_to(p: PathCountParams, start: str, goal: str) -> list[str]:
    """One route from `start` to a goal it reaches. Breadth first, so unlike `all_routes` no dead end can use up a
    search budget before the route is found."""
    adj = _adjacency(p)
    before: dict[str, str] = {}
    todo = [start]
    for here in todo:  # grows as it is walked
        if here in p.goals and here != start:
            continue
        for n in sorted(adj[here]):
            if n != start and n not in before:
                before[n] = here
                todo.append(n)
    path = [goal]
    while path[-1] != start:
        path.append(before[path[-1]])
    return path[::-1]


def extreme_routes(p: PathCountParams) -> list[str]:
    """Route ids within `tie_tolerance` of the shortest (or longest) drawn route."""
    lengths = {r.id: cast("float", route_length(p, r.path)) for r in p.routes}
    best = min(lengths.values()) if p.want == "shortest" else max(lengths.values())
    return [i for i, v in lengths.items() if abs(v - best) <= p.tie_tolerance * best]


def _compare_answer(p: PathCountParams) -> list[str]:
    lengths = {r.id: cast("float", route_length(p, r.path)) for r in p.routes}
    low, high = min(lengths.values()), max(lengths.values())
    if high - low <= p.tie_tolerance * high:
        return [r.id for r in p.routes]
    return [min(lengths, key=lambda i: lengths[i])]


def _interior_crossings(p: PathCountParams, path: Sequence[str]) -> int:
    nodes = _node_map(p)
    return sum(nodes[n].crossing for n in path[1:-1])


def crossing_counts(p: PathCountParams) -> set[int]:
    """Crossings strictly inside each shortest path to the goal (equal shortest paths may differ)."""
    start, goal = p.starts[0], p.goals[0]
    adj = _adjacency(p)
    to_goal = _dijkstra(_adjacency(p, reverse=True), [goal])
    best = to_goal.get(start)
    if best is None:
        return set()
    counts: set[int] = set()
    visits = 0

    def walk(path: list[str], length: float) -> None:
        nonlocal visits
        visits += 1
        if visits > _MAX_VISITS:
            return
        here = path[-1]
        if here == goal:
            counts.add(_interior_crossings(p, path))
            return
        for nxt, w in adj[here].items():
            if nxt not in path and length + w + to_goal.get(nxt, math.inf) <= best + 1e-6:
                walk([*path, nxt], length + w)

    walk([start], 0.0)
    return counts


def _rank_answer(p: PathCountParams) -> list[str]:
    dist = {g: cast("float", shortest_distance(p, g)) for g in p.goals}
    best = min(dist.values()) if p.want == "shortest" else max(dist.values())
    return [g for g, d in dist.items() if abs(d - best) <= p.tie_tolerance * best]


# ---------------------------------------------------------------- checking


def _ids(value: object, limit: int) -> list[str] | None:
    if not isinstance(value, list):
        return None
    items = cast("list[object]", value)
    if len(items) > limit or any(not isinstance(i, str) or len(i) > 20 for i in items):
        return None
    return cast("list[str]", items)


def _paths(response: Mapping[str, Any]) -> list[list[str]] | None:
    raw = response.get("paths")
    if not isinstance(raw, list):
        return None
    rows = cast("list[object]", raw)
    if len(rows) > _MAX_PATHS_SENT:
        return None
    out = [_ids(row, _MAX_PATH) for row in rows]
    return None if any(r is None for r in out) else cast("list[list[str]]", out)


def _route_fault(p: PathCountParams, path: Sequence[str], goals: Sequence[str] | None = None) -> str | None:
    """Why `path` is not a route from a start to a goal, or None."""
    if len(set(path)) != len(path):
        return "revisit"
    if route_length(p, path) is None:
        return "gap"
    if path[0] not in p.starts or path[-1] not in (goals or p.goals):
        return "wrong_end"
    return None


def check_path_count(p: PathCountParams, response: Mapping[str, Any]) -> Verdict:
    """Judge the response shape for `p.task`; with `trace` a valid traced route is also needed."""
    bad = Verdict(False, 0.0, "invalid_value")
    right = Verdict(True, 1.0)
    traced: list[list[str]] | None = None
    if p.trace and p.task not in ("all-routes", "sum-route"):
        traced = _paths(response)
        if not traced:
            return Verdict(False, 0.0, "no_route")
    verdict: Verdict
    match p.task:
        case "extreme" | "rank":
            choice = _ids(response.get("choice"), 6)
            if choice is None or len(choice) != 1:
                return bad
            if p.task == "extreme":
                ids, good = {r.id for r in p.routes}, extreme_routes(p)
            else:
                ids, good = set(p.goals), _rank_answer(p)
            if choice[0] not in ids:
                return bad
            verdict = right if choice[0] in good else Verdict(False, 0.0, "wrong_choice")
        case "compare":
            choice = _ids(response.get("choice"), 6)
            if not choice or len(set(choice)) != len(choice) or set(choice) - {r.id for r in p.routes}:
                return bad
            want = _compare_answer(p)
            if set(choice) == set(want):
                verdict = right
            else:
                reason = "not_equal" if len(choice) > len(want) else "are_equal" if len(want) > 1 else "wrong_choice"
                verdict = Verdict(False, 0.0, reason)
        case "reach":
            raw = response.get("reach")
            if not isinstance(raw, Mapping):
                return bad
            got = cast("Mapping[object, object]", raw)
            want_reach = reachable(p)
            if set(got) - set(want_reach) or any(type(v) is not bool for v in got.values()):
                return bad
            hits = sum(got.get(s) is v for s, v in want_reach.items())
            if hits == len(want_reach):
                verdict = right
            else:
                verdict = Verdict(
                    False, hits / len(want_reach), "incomplete" if len(got) < len(want_reach) else "wrong_reach"
                )
        case "crossings":
            count = response.get("count")
            if not is_strict_int(count) or not 0 <= count <= 60:
                return bad
            counts = crossing_counts(p)
            route = _paths(response)
            # The count of the route the pupil traced is also fair (spec), for an authored question ("on the way
            # the fox walks"). The made-up question says "the shortest way", so there a longer trace earns nothing.
            if (
                route
                and _route_fault(p, route[0], p.goals[:1]) is None
                and route[0][0] == p.starts[0]
                and (
                    p.question is not None
                    or cast("float", route_length(p, route[0]))
                    <= _dijkstra(_adjacency(p), p.starts[:1])[p.goals[0]] + 1e-6
                )
            ):
                counts = counts | {_interior_crossings(p, route[0])}
            if count in counts:
                verdict = right
            else:
                near = any(abs(count - c) == 1 for c in counts)
                verdict = Verdict(False, 0.0, "off_by_one" if near else "wrong_count")
        case "sum-route":
            return _check_sum_routes(p, response)
        case "exits":
            return _check_exits(p, response)
        case "all-routes":
            return _check_all_routes(p, response)
    if verdict.correct and traced is not None and _route_fault(p, traced[0]) is not None:
        return Verdict(False, 0.5, _route_fault(p, traced[0]))
    return verdict


def _check_sum_routes(p: PathCountParams, response: Mapping[str, Any]) -> Verdict:
    sent = _paths(response)
    if sent is None:
        return Verdict(False, 0.0, "invalid_value")
    drawn = [r for r in sent if r]
    if not drawn:
        return Verdict(False, 0.0, "no_route")
    values = {n.id: n.value or 0 for n in p.nodes}
    for route in drawn:
        fault = _route_fault(p, route)
        # A route ends at the first goal it meets, as `all_routes` has it.
        if fault is None and set(route[1:-1]) & set(p.goals):
            fault = "wrong_end"
        if fault is None and sum(values[n] for n in route) != p.target_sum:
            fault = "wrong_sum"
        if fault:
            return Verdict(False, 0.0, fault)
    distinct = len({tuple(r) for r in drawn})
    score = min(1.0, distinct / p.min_routes)
    if distinct != len(drawn):
        return Verdict(False, score, "duplicate_route")
    return Verdict(True, 1.0) if distinct >= p.min_routes else Verdict(False, score, "too_few")


def _check_exits(p: PathCountParams, response: Mapping[str, Any]) -> Verdict:
    """The chosen goal for each start; `paths` is optional working, only required to follow the roads."""
    bad = Verdict(False, 0.0, "invalid_value")
    raw = response.get("exits", {})
    sent = _paths(response) if "paths" in response else []
    if not isinstance(raw, Mapping) or sent is None:
        return bad
    chosen = cast("Mapping[object, object]", raw)
    if set(chosen) - set(p.starts) or any(v not in p.goals for v in chosen.values()):
        return bad
    if not chosen:
        return Verdict(False, 0.0, "empty")
    for path in sent:
        if len(path) < 2:
            if path and path[0] not in _node_map(p):
                return bad
            continue
        if len(set(path)) != len(path):
            return Verdict(False, 0.0, "revisit")
        if route_length(p, path) is None:
            return Verdict(False, 0.0, "gap")
    want = {s: g[0] for s, g in exits(p).items()}
    hits = sum(chosen.get(s) == g for s, g in want.items())
    if hits == len(want):
        return Verdict(True, 1.0)
    return Verdict(False, hits / len(want), "incomplete" if len(chosen) < len(want) else "wrong_exit")


def _check_all_routes(p: PathCountParams, response: Mapping[str, Any]) -> Verdict:
    sent = _paths(response)
    total = response.get("total")
    if sent is None:
        return Verdict(False, 0.0, "invalid_value")
    drawn = [r for r in sent if r]  # blank grids are left empty
    want = {tuple(r) for r in all_routes(p)}
    for route in drawn:
        fault = _route_fault(p, route)
        if fault:
            return Verdict(False, 0.0, fault)
    distinct = {tuple(r) for r in drawn}
    score = len(distinct & want) / len(want)
    if len(distinct) != len(drawn):
        return Verdict(False, score, "duplicate_route")
    if distinct != want:
        return Verdict(False, score, "missing_route" if distinct < want else "not_allowed")
    if not is_strict_int(total):
        return Verdict(False, score, "no_total")
    return Verdict(True, 1.0) if total == len(want) else Verdict(False, score, "wrong_total")


def _example_response(p: PathCountParams) -> dict[str, Any]:
    # all-routes and sum-route answer with their own paths.
    trace = [all_routes(p, limit=1)[0]] if p.trace and p.task not in ("all-routes", "sum-route") else None
    out: dict[str, Any]
    match p.task:
        case "extreme":
            out = {"choice": extreme_routes(p)[:1]}
        case "compare":
            out = {"choice": _compare_answer(p)}
        case "rank":
            out = {"choice": _rank_answer(p)[:1]}
        case "reach":
            out = {"reach": reachable(p)}
        case "crossings":
            out = {"count": min(crossing_counts(p))}
        case "sum-route":
            out = {"paths": all_routes(p, limit=p.min_routes)}
        case "exits":
            found = {s: g[0] for s, g in exits(p).items()}
            out = {"exits": found, "paths": [_way_to(p, s, g) for s, g in found.items()]}
        case "all-routes":
            routes = all_routes(p)
            out = {"paths": routes, "total": len(routes)}
    if trace:
        out["paths"] = trace
    return out


# ---------------------------------------------------------------- generating


def _grid(w: int, h: int, values: Sequence[int] | None = None) -> tuple[list[Node], list[Edge]]:
    """A w by h cell grid; node `n{col}_{row}`, row 0 at the bottom."""
    nodes = [
        Node(
            id=f"n{c}_{r}",
            x=0.1 + 0.8 * c / w,
            y=0.9 - 0.8 * r / h,
            value=None if values is None else values[r * (w + 1) + c],
        )
        for r in range(h + 1)
        for c in range(w + 1)
    ]
    edges = [Edge(a=f"n{c}_{r}", b=f"n{c + 1}_{r}") for r in range(h + 1) for c in range(w)]
    edges += [Edge(a=f"n{c}_{r}", b=f"n{c}_{r + 1}") for r in range(h) for c in range(w + 1)]
    return nodes, edges


# Shapes with C(w+h, w) <= 10 routes.
_ROUTE_SHAPES = ((2, 2), (2, 3), (3, 2), (1, 2), (2, 1), (1, 3), (3, 1), (1, 4), (4, 1))
_GRID_SHAPES = ((2, 2), (3, 2), (3, 3), (4, 3))


def _random_extreme(rng: random.Random, want: Literal["shortest", "longest"]) -> PathCountParams:
    # Three arcs between the same ends; the heights make each at least 25% longer than the next shorter.
    heights = [0.0, -0.31, 0.5]
    rng.shuffle(heights)
    nodes = [Node(id="s", x=0.1, y=0.45), Node(id="g", x=0.9, y=0.45)]
    edges: list[Edge] = []
    routes: list[Route] = []
    for i, h in enumerate(heights):
        mid = f"m{i}"
        nodes.append(Node(id=mid, x=0.5, y=0.45 + h))
        edges += [Edge(a="s", b=mid), Edge(a=mid, b="g")]
        routes.append(Route(id=f"r{i + 1}", path=("s", mid, "g")))
    return PathCountParams(task="extreme", nodes=tuple(nodes), edges=tuple(edges), routes=tuple(routes), want=want)


# One map of winding roads: none is a ruled line, so "straight is shorter" is not what is asked, and each road is at
# least 1.4 times as long as the next shorter, which shows at a glance.
_MAP_ENDS = ((0.1, 0.42), (0.9, 0.42))
_MAP_ROADS: Mapping[str, tuple[tuple[float, float], ...]] = {
    "direct": ((0.36, 0.36), (0.5, 0.41), (0.64, 0.47)),
    "over": ((0.18, 0.16), (0.42, 0.07), (0.62, 0.16), (0.84, 0.12)),
    "snake": ((0.12, 0.72), (0.26, 0.9), (0.4, 0.68), (0.52, 0.62), (0.62, 0.88), (0.8, 0.9), (0.9, 0.68)),
}
_MAP_SPOTS = ((0.5, 0.24), (0.27, 0.56), (0.75, 0.66), (0.43, 0.87), (0.76, 0.28))
# The same three with every road on one side of the direct one, which in the map above is always the middle of three.
_STACKED_ENDS = ((0.1, 0.78), (0.9, 0.78))
_STACKED_ROADS: Mapping[str, tuple[tuple[float, float], ...]] = {
    "direct": ((0.36, 0.85), (0.5, 0.81), (0.64, 0.74)),
    "over": ((0.24, 0.54), (0.42, 0.46), (0.58, 0.58), (0.77, 0.5)),
    "snake": (
        (0.06, 0.5), (0.08, 0.12), (0.24, 0.33), (0.4, 0.1), (0.56, 0.35), (0.72, 0.1), (0.93, 0.14), (0.94, 0.52),
    ),
}  # fmt: skip
_STACKED_SPOTS = ((0.5, 0.66), (0.24, 0.12), (0.56, 0.12), (0.3, 0.68), (0.78, 0.9))
_ROADS = {"far": ("direct", "snake"), "near": ("direct", "over"), "three": ("direct", "over", "snake")}


def _random_walk(rng: random.Random, g: PathCountGeneratorParams) -> PathCountParams:
    walk = rng.choice(g.walks)
    across, down = rng.random() < 0.5, rng.random() < 0.5
    ends, roads, spots = (
        (_STACKED_ENDS, _STACKED_ROADS, _STACKED_SPOTS)
        if g.roads == "three" and rng.random() < 0.5
        else (_MAP_ENDS, _MAP_ROADS, _MAP_SPOTS)
    )

    def at(spot: tuple[float, float]) -> tuple[float, float]:
        return round(1 - spot[0] if across else spot[0], 3), round(1 - spot[1] if down else spot[1], 3)

    (sx, sy), (gx, gy) = (at(e) for e in ends)
    nodes = [Node(id="s", x=sx, y=sy, picture=walk.who), Node(id="g", x=gx, y=gy, picture=walk.to)]
    edges: list[Edge] = []
    routes: list[Route] = []
    names = list(_ROADS[g.roads])
    rng.shuffle(names)  # so the first road is not always the answer
    for i, name in enumerate(names):
        bends = [at(b) for b in roads[name]]
        half = len(bends) // 2
        mid = f"m{i}"
        nodes.append(Node(id=mid, x=bends[half][0], y=bends[half][1]))
        edges += [
            Edge(a="s", b=mid, points=tuple(bends[:half])),
            Edge(a=mid, b="g", points=tuple(bends[half + 1 :])),
        ]
        routes.append(Route(id=f"r{i + 1}", path=("s", mid, "g")))
    things = rng.sample(g.scenery, min(len(g.scenery), len(spots)))
    beside = [at(s) for s in rng.sample(spots, len(things))]
    word = {2: {"shortest": "shorter", "longest": "longer"}}.get(len(routes), {}).get(g.want, g.want)
    story = walk.story or f"The {walk.who} is going to the {walk.to}."
    return PathCountParams(
        task="extreme", nodes=tuple(nodes), edges=tuple(edges), routes=tuple(routes), want=g.want,
        question=f"{story} Which way is {word}?",
        scenery=tuple(Scenery(picture=t, x=x, y=y) for t, (x, y) in zip(things, beside, strict=True)),
    )  # fmt: skip


def _random_reach(rng: random.Random) -> PathCountParams:
    """A grid split into two tangled parts, so only following the roads says which starts reach the flag."""
    w, h = rng.choice(((3, 3), (4, 3)))
    nodes, edges = _grid(w, h)
    at = {n.id: tuple(int(v) for v in n.id[1:].split("_")) for n in nodes}
    shown = {n.id: (n.x, n.y) for n in nodes}
    near: dict[str, list[str]] = {n.id: [] for n in nodes}
    for e in edges:
        near[e.a].append(e.b)
        near[e.b].append(e.a)
    while True:
        goal, other = rng.sample(sorted(at), 2)
        side = {goal: True, other: False}
        while len(side) < len(at):  # grow both parts a node at a time, from one already in it
            a, b = rng.choice([(a, b) for a in side for b in near[a] if b not in side])
            side[b] = side[a]
        can = sorted(n for n in side if side[n] and n != goal)
        cannot = sorted(n for n in side if not side[n])
        if len(can) < 2 or len(cannot) < 2:
            continue
        yes, no = rng.sample(can, 2), rng.sample(cannot, 2)
        far = {n: math.dist(shown[n], shown[goal]) for n in (*yes, *no)}  # as drawn, not in grid steps
        # Neither "the near ones can" nor "the far ones can't" gives it away, and no ruled line parts the marked places.
        interleaved = min(far[n] for n in no) < max(far[n] for n in yes) - _EPS
        interleaved = interleaved and min(far[n] for n in yes) < max(far[n] for n in no) - _EPS
        if interleaved and not _split_by_a_line([at[n] for n in (goal, *yes)], [at[n] for n in no]):
            starts = [*yes, *no]
            break
    rng.shuffle(starts)
    kept = tuple(e for e in edges if side[e.a] == side[e.b])
    return PathCountParams(task="reach", nodes=tuple(nodes), edges=kept, starts=tuple(starts), goals=(goal,))


def _split_by_a_line(one: Sequence[tuple[int, ...]], other: Sequence[tuple[int, ...]]) -> bool:
    """Whether one straight line, at any slope, has all of `one` on one side of it and all of `other` on the other."""
    for (ax, ay), (bx, by) in combinations((*one, *other), 2):
        for dx, dy in ((bx - ax, by - ay), (ay - by, bx - ax)):
            first = [x * dx + y * dy for x, y in one]
            second = [x * dx + y * dy for x, y in other]
            if max(first) < min(second) or max(second) < min(first):
                return True
    return False


def _random_exits(rng: random.Random) -> PathCountParams:
    """A woven maze: three paths that cross over one another without joining."""
    heights = (0.2, 0.5, 0.8)
    order = rng.sample(range(3), 3)
    nodes = [Node(id=f"s{i}", x=0.1, y=y) for i, y in enumerate(heights)]
    nodes += [Node(id=f"g{i}", x=0.9, y=y) for i, y in enumerate(heights)]
    edges = [Edge(a=f"s{i}", b=f"g{g}", points=((0.35, heights[i]), (0.65, heights[g]))) for i, g in enumerate(order)]
    return PathCountParams(
        task="exits", nodes=tuple(nodes), edges=tuple(edges), starts=("s0", "s1", "s2"), goals=("g0", "g1", "g2")
    )


def _random_params(rng: random.Random, task: Task | None) -> PathCountParams:
    task = task or rng.choice(("extreme", "reach", "crossings", "rank", "all-routes", "sum-route"))
    if task == "extreme":
        return _random_extreme(rng, rng.choice(("shortest", "longest")))
    if task == "compare":
        base = _random_extreme(rng, "shortest")
        return base.model_copy(update={"task": "compare", "routes": base.routes[:2]})
    if task == "reach":
        return _random_reach(rng)
    if task == "exits":
        return _random_exits(rng)
    if task == "all-routes":
        w, h = rng.choice(_ROUTE_SHAPES)
        nodes, edges = _grid(w, h)
        return PathCountParams(
            task=task, nodes=tuple(nodes), edges=tuple(edges), starts=("n0_0",), goals=(f"n{w}_{h}",), monotone=True
        )
    w, h = rng.choice(_GRID_SHAPES)
    if task == "sum-route":
        values = [rng.randint(1, 6) for _ in range((w + 1) * (h + 1))]
        nodes, edges = _grid(w, h, values)
        base = PathCountParams(
            task="all-routes", nodes=tuple(nodes), edges=tuple(edges), starts=("n0_0",), goals=(f"n{w}_{h}",),
            monotone=True, grids=_MAX_PATHS_SENT,
        )  # fmt: skip
        route = rng.choice(all_routes(base))
        total = sum(cast("int", n.value) for n in nodes if n.id in route)
        return PathCountParams(
            task=task, nodes=tuple(nodes), edges=tuple(edges), starts=("n0_0",), goals=(f"n{w}_{h}",), target_sum=total
        )
    nodes, edges = _grid(w, h)
    start = "n0_0"
    others = [n.id for n in nodes if n.id != start]
    if task == "crossings":
        goal = f"n{w}_{h}"
        # The question has one answer: on a full grid every shortest way passes the same number of crossings only when
        # they lie along diagonals, each of which such a way meets once.
        diagonals = set(rng.sample(range(1, w + h), rng.randint(1, max(1, w + h - 2))))
        marked = {f"n{x}_{y}" for x in range(w + 1) for y in range(h + 1) if x + y in diagonals}
        drawn_nodes = tuple(n.model_copy(update={"crossing": n.id in marked}) for n in nodes)
        return PathCountParams(task=task, nodes=drawn_nodes, edges=tuple(edges), starts=(start,), goals=(goal,))
    goals = rng.sample(others, 3)
    return PathCountParams(
        task="rank", nodes=tuple(nodes), edges=tuple(edges), starts=(start,), goals=tuple(goals),
        want=rng.choice(("shortest", "longest")),
    )  # fmt: skip


def _prompt(p: PathCountParams) -> str:
    if p.question:
        return p.question
    match p.task:
        case "extreme":
            return f"Which way is {'shortest' if p.want == 'shortest' else 'longest'}?"
        case "compare":
            return "Which way is shorter? Or are they the same?"
        case "reach":
            return "Which of these can get to the flag?"
        case "crossings":
            return "How many crossings are on the shortest way to the flag?"
        case "rank":
            return f"Which place is {'closest to' if p.want == 'shortest' else 'furthest from'} the start?"
        case "all-routes":
            return "Find every way to the flag, going only up or right."
        case "sum-route":
            if p.min_routes > 1:
                return f"Show {p.min_routes} different ways whose numbers add up to {p.target_sum}."
            return f"Find a way whose numbers add up to {p.target_sum}."
        case "exits":
            return "Where does each one come out?"


class Walk(BaseModel):
    """Who is going where, as pictures; `story` replaces "The dog is going to the bone."."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    who: str = Field(min_length=1, max_length=40)
    to: str = Field(min_length=1, max_length=40)
    story: str | None = Field(default=None, min_length=1, max_length=120)


class PathCountGeneratorParams(PooledParams):
    """One authored map (`question`), a picture map of winding roads (`walks`), or a random one, optionally of one
    `task`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    question: PathCountParams | None = None
    task: Task | None = None
    walks: tuple[Walk, ...] = Field(default=(), max_length=40)
    scenery: tuple[Annotated[str, Field(min_length=1, max_length=40)], ...] = Field(default=(), max_length=40)
    # Two roads, one far longer (`far`) or half as long again (`near`), or all three.
    roads: Literal["far", "near", "three"] = "far"
    want: Literal["shortest", "longest"] = "shortest"

    @model_validator(mode="after")
    def _walks_alone(self) -> PathCountGeneratorParams:
        if self.walks and (self.question is not None or self.task not in (None, "extreme")):
            raise ValueError("walks make their own shortest or longest way: leave out question and any other task.")
        if not self.walks and {"scenery", "roads", "want"} & self.model_fields_set:
            raise ValueError("scenery, roads and want are for walks.")
        return self


class PathCountGenerator:
    """Native generator for `strata.maths.path_count@1`."""

    ref = "strata.maths.path_count"
    version = 1

    @property
    def ParamsModel(self) -> type[BaseModel]:
        return PathCountGeneratorParams

    @property
    def DataModel(self) -> type[BaseModel]:
        return EmptyModel

    @property
    def ExtensionsModel(self) -> type[BaseModel]:
        return EmptyModel

    @property
    def allowed_mechanics(self) -> frozenset[str]:
        return frozenset({"encode_compose"})

    @property
    def allowed_scoring(self) -> frozenset[str]:
        return frozenset({"verifier_check"})

    def placeholders(self, params: BaseModel, data: BaseModel) -> frozenset[str]:
        del params, data
        return frozenset()

    def expected_cardinality(self, params: BaseModel, data: BaseModel, step: Step) -> int | None:
        """A picture map has as many answers as roads: two on an easy step, which is no lack of variety."""
        del data, step
        g = cast("PathCountGeneratorParams", params)
        return len(_ROADS[g.roads]) if g.walks else None

    def generate(
        self,
        ctx: VerificationContext,
        params: BaseModel,
        data: BaseModel,
        wording: Wording,
        step: Step,
        rng: random.Random,
    ) -> BuiltRound:
        params = drawn(params, rng)
        del ctx, data, step
        g = cast("PathCountGeneratorParams", params)
        p = g.question or (_random_walk(rng, g) if g.walks else _random_params(rng, g.task))
        prompt = format_text(wording.prompt, _prompt(p).replace("{", "{{").replace("}", "}}"), {})
        example = _example_response(p)
        stimulus: dict[str, Any] = {
            "kind": "path_count",
            "task": p.task,
            "prompt": prompt,
            "monotone": p.monotone,
            "trace": p.trace,
            "nodes": [n.model_dump(mode="json", exclude_defaults=True) for n in p.nodes],
            "edges": [e.model_dump(mode="json", exclude_defaults=True) for e in p.edges],
            "starts": list(p.starts),
            "goals": list(p.goals),
            "routes": [r.model_dump(mode="json") for r in p.routes],
        }
        if p.task == "sum-route":
            stimulus["target_sum"] = p.target_sum
        # Sent only when used, so older maps are sent as before.
        if p.min_routes > 1:
            stimulus["min_routes"] = p.min_routes
        if p.background:
            stimulus["background"] = p.background
        if not p.draw_roads:
            stimulus["draw_roads"] = False
        if p.scenery:
            stimulus["scenery"] = [s.model_dump(mode="json") for s in p.scenery]
        if p.colours:
            stimulus["colours"] = list(p.colours)
        if p.task == "all-routes":
            # A made-up grid has at most 10 routes, so 10 maps say nothing about how many there are.
            stimulus["grids"] = p.grids or 10
        return BuiltRound(
            prompt=prompt,
            say=format_text(wording.say, prompt.replace("{", "{{").replace("}", "}}"), {}),
            answer=str(example),
            stimulus=stimulus,
            # Defaults are left out so an older release, which forbids fields it does not know, can still mark the round.
            key={"params": p.model_dump(mode="json", exclude_defaults=True)},
        )

    def check(self, key: Mapping[str, Any], response: Mapping[str, Any]) -> Verdict:
        return check_path_count(PathCountParams.model_validate(key["params"]), response)

    def sample_responses(self, built: BuiltRound, key: Mapping[str, Any]) -> SampleResponses:
        del built
        p = PathCountParams.model_validate(key["params"])
        good = _example_response(p)
        traps: list[TrapResponse] = []
        if p.task == "all-routes":
            routes = good["paths"]
            traps.append(TrapResponse({"paths": routes[:-1], "total": len(routes) - 1}, "missing_route"))
            traps.append(TrapResponse({"paths": [*routes, routes[0]], "total": len(routes)}, "duplicate_route"))
        if p.task == "sum-route":
            route = good["paths"][0]
            # Start to finish in one stride is a gap unless they really are joined.
            if route_length(p, [route[0], route[-1]]) is None:
                traps.append(TrapResponse({"paths": [[route[0], route[-1]]]}, "gap"))
            traps.append(TrapResponse({"paths": [route, route]}, "duplicate_route"))
        if p.task == "exits":
            traps.append(TrapResponse({"exits": {}}, "empty"))
        return SampleResponses(
            valid=(good,),
            invalid=({}, {"choice": ["nope"]}, {"count": True}, {"paths": "x"}, {"reach": {"nope": True}}),
            traps=tuple(traps),
        )

    def verify_round(self, built: BuiltRound, key: Mapping[str, Any]) -> list[str]:
        issues: list[str] = []
        p = PathCountParams.model_validate(key["params"])
        if not check_path_count(p, _example_response(p)).correct:
            issues.append("The computed answer does not pass.")
        if "want" in built.stimulus or "question" in built.stimulus:
            issues.append("Stimulus carries more than the map.")
        return issues
