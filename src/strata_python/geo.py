"""Positions on the earth, standard library only: distance, the length of a path, a simpler path for drawing, and
grouping positions into places. A position is `(latitude, longitude)` in WGS84 degrees."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from math import asin, atan2, cos, degrees, floor, hypot, radians, sin, sqrt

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
    """Douglas-Peucker: some of the path's own points, with all the others within `tolerance_m` of the line they make
    (not always the fewest possible). Flat-earth arithmetic about the path's mean latitude, so for paths of a journey's
    size, not of a continent's."""
    if len(path) < 3 or not tolerance_m > 0:
        return list(path)
    shrink = cos(radians(sum(lat for lat, _ in path) / len(path)))
    lons = [path[0][1]]
    for _, lon in path[1:]:  # carried past 180 where the path crosses the date line, not jumped to -180
        lons.append(lons[-1] + (lon - lons[-1] + 180) % 360 - 180)
    xy = [(lon * _DEGREE_M * shrink, lat * _DEGREE_M) for (lat, _), lon in zip(path, lons, strict=True)]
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
    if not radius_m > 0:
        raise ValueError("radius_m must be positive")
    w = [1.0] * len(points) if weights is None else list(weights)
    if len(w) != len(points):
        raise ValueError("there must be one weight for each position")
    if not all(weight >= 0 for weight in w):
        raise ValueError("weights must not be negative")
    # Cubes of space, not of latitude and longitude, so the poles and the date line are like anywhere else.
    grid: dict[tuple[int, int, int], list[int]] = {}
    seeds: list[LatLon] = []
    found: list[Cluster] = []
    sums: list[tuple[float, float, float]] = []
    for i in sorted(range(len(points)), key=lambda i: (-w[i], i)):
        lat, lon = radians(points[i][0]), radians(points[i][1])
        unit = (cos(lat) * cos(lon), cos(lat) * sin(lon), sin(lat))
        x, y, z = (floor(v * _DIAMETER_M / 2 / radius_m) for v in unit)
        near = [
            (distance_m(points[i], seeds[c]), c)
            for dx in (-1, 0, 1)
            for dy in (-1, 0, 1)
            for dz in (-1, 0, 1)
            for c in grid.get((x + dx, y + dy, z + dz), ())
        ]
        best = min((n for n in near if n[0] <= radius_m), default=None)
        if best is None:
            index = len(found)
            grid.setdefault((x, y, z), []).append(index)
            seeds.append(points[i])
            found.append(Cluster(points[i]))
            sums.append((0.0, 0.0, 0.0))
        else:
            index = best[1]
        place = found[index]
        sx, sy, sz = (total + v * w[i] for total, v in zip(sums[index], unit, strict=True))
        sums[index] = (sx, sy, sz)
        place.weight += w[i]
        place.members.append(i)
        if place.weight:  # positions that weigh nothing leave the place where it started
            place.at = (degrees(atan2(sz, hypot(sx, sy))), degrees(atan2(sy, sx)))
    return sorted(found, key=lambda c: -c.weight)
