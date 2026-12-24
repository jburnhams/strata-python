"""Positions on the earth, standard library only: distance, the length of a path, a simpler path for drawing, and
grouping positions into places. A position is `(latitude, longitude)` in WGS84 degrees."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from math import asin, cos, radians, sin, sqrt

__all__ = ["Cluster", "LatLon", "bounds", "cluster", "distance_m", "path_length_m", "simplify"]

LatLon = tuple[float, float]
_DIAMETER_M = 12_742_000
_DEGREE_M = 111_195  # a degree of latitude


def distance_m(a: LatLon, b: LatLon) -> float:
    """Great-circle distance in metres."""
    p, q = radians(a[0]), radians(b[0])
    h = sin((q - p) / 2) ** 2 + cos(p) * cos(q) * sin(radians(b[1] - a[1]) / 2) ** 2
    return _DIAMETER_M * asin(min(1.0, sqrt(h)))


def path_length_m(path: Sequence[LatLon]) -> float:
    return sum(distance_m(a, b) for a, b in pairwise(path))


def bounds(path: Sequence[LatLon]) -> tuple[LatLon, LatLon] | None:
    """South-west and north-east corners, or None for no positions. Does not handle a path over the date line."""
    if not path:
        return None
    lats, lons = [p[0] for p in path], [p[1] for p in path]
    return (min(lats), min(lons)), (max(lats), max(lons))


def simplify(path: Sequence[LatLon], tolerance_m: float) -> list[LatLon]:
    """Douglas-Peucker: the fewest of the path's own points that stay within `tolerance_m` of all the others."""
    if len(path) < 3 or tolerance_m <= 0:
        return list(path)
    shrink = cos(radians(path[0][0]))
    xy = [(lon * _DEGREE_M * shrink, lat * _DEGREE_M) for lat, lon in path]
    keep = [False] * len(path)
    keep[0] = keep[-1] = True
    spans = [(0, len(path) - 1)]
    while spans:  # a stack, not recursion: a long recording passes the recursion limit
        first, last = spans.pop()
        (ax, ay), (bx, by) = xy[first], xy[last]
        dx, dy = bx - ax, by - ay
        squared = dx * dx + dy * dy
        worst, at = tolerance_m * tolerance_m, -1
        for i in range(first + 1, last):
            px, py = xy[i]
            t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / squared)) if squared else 0.0
            off = (px - ax - t * dx) ** 2 + (py - ay - t * dy) ** 2
            if off > worst:
                worst, at = off, i
        if at >= 0:
            keep[at] = True
            spans += [(first, at), (at, last)]
    return [p for p, kept in zip(path, keep, strict=True) if kept]


@dataclass
class Cluster:
    """A place: the weighted middle of its members, which are indexes into what was clustered."""

    at: LatLon
    weight: float = 0.0
    members: list[int] = field(default_factory=list[int])


def cluster(points: Sequence[LatLon], radius_m: float, weights: Sequence[float] | None = None) -> list[Cluster]:
    """Group positions into places, heaviest first: each position joins the nearest place whose first (heaviest)
    position is within `radius_m`, else starts one. A grid keeps it near-linear for tens of thousands of positions."""
    if radius_m <= 0:
        raise ValueError("radius_m must be positive")
    w = [1.0] * len(points) if weights is None else list(weights)
    cell = radius_m / _DEGREE_M
    grid: dict[tuple[int, int], list[int]] = {}
    seeds: list[LatLon] = []
    found: list[Cluster] = []
    sums: list[tuple[float, float]] = []
    for i in sorted(range(len(points)), key=lambda i: (-w[i], i)):
        lat, lon = points[i]
        row, column = int(lat // cell), int(lon // cell)
        reach = int(1 / max(cos(radians(lat)), 0.02)) + 1  # cells of longitude narrow towards the poles
        near = [
            (distance_m(points[i], seeds[c]), c)
            for dr in (-1, 0, 1)
            for dc in range(-reach, reach + 1)
            for c in grid.get((row + dr, column + dc), ())
        ]
        best = min((n for n in near if n[0] <= radius_m), default=None)
        if best is None:
            index = len(found)
            grid.setdefault((row, column), []).append(index)
            seeds.append(points[i])
            found.append(Cluster(points[i]))
            sums.append((0.0, 0.0))
        else:
            index = best[1]
        place = found[index]
        weight = max(w[i], 1e-9)
        sums[index] = (sums[index][0] + lat * weight, sums[index][1] + lon * weight)
        place.weight += weight
        place.members.append(i)
        place.at = (sums[index][0] / place.weight, sums[index][1] / place.weight)
    return sorted(found, key=lambda c: -c.weight)
