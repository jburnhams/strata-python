"""Marks for the globe board in strata-react (learning-research `globe_pilot`): sail to a named ocean or sea, place
climate-belt markers, trace a voyage and name its oceans in order.

Shaped like `exercises`, and returns its `Verdict`. The water outlines (`waters.json`) are Natural Earth's marine areas
(public domain, naturalearthdata.com), thinned to about half a degree (0.1 for the seas round the UK), each ocean taking
in the seas that open off it. They are school outlines: a point within a degree of a coast or a boundary can fall either
side, so a task should sample well inside. Places are `(latitude, longitude)` in degrees.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from functools import cache
from importlib import resources
from typing import cast

from .exercises import Verdict

__all__ = [
    "Place",
    "check_belts",
    "check_route",
    "check_water",
    "distance_degrees",
    "is_in_water",
    "water_names",
]

Place = tuple[float, float]
_Ring = list[list[float]]
_TROPIC = 23.5
_POLAR = 66.5


@cache
def _waters() -> dict[str, list[_Ring]]:
    text = (resources.files("strata_python") / "waters.json").read_text(encoding="utf-8")
    return cast("dict[str, list[_Ring]]", json.loads(text))


def water_names() -> tuple[str, ...]:
    """The oceans (`arctic`, `atlantic`, ...) and the seas round the UK (`north_sea`, ...) that can be asked for."""
    return tuple(_waters())


def _inside(rings: list[_Ring], lat: float, lon: float) -> bool:
    # Even-odd over every ring, so a hole (an island inside a sea) counts as outside. The outlines are already split at
    # the date line, and the polar ones run along latitude ±90, so flat longitude and latitude serve.
    inside = False
    for ring in rings:
        for (x1, y1), (x2, y2) in zip(ring, ring[1:] + ring[:1], strict=True):
            if (y1 > lat) != (y2 > lat) and lon < x1 + (lat - y1) / (y2 - y1) * (x2 - x1):
                inside = not inside
    return inside


def _place(at: Place) -> Place:
    lat, lon = at
    if not (math.isfinite(lat) and math.isfinite(lon) and -90 <= lat <= 90):
        raise ValueError(f"not a place: {at!r}")
    return lat, (lon + 180) % 360 - 180


def is_in_water(name: str, at: Place) -> bool:
    """Whether a place lies in the named ocean or sea."""
    if name not in _waters():
        raise ValueError(f"no water called {name!r}")
    lat, lon = _place(at)
    return _inside(_waters()[name], lat, lon)


def check_water(name: str, at: Place) -> Verdict:
    """Sail to a named ocean or sea. A miss in other water is `other_water`; on land or an unlisted sea, `not_water`."""
    if is_in_water(name, at):
        return Verdict(True, 1.0)
    other = any(is_in_water(n, at) for n in water_names())
    return Verdict(False, 0.0, "other_water" if other else "not_water")


def check_belts(warm: Sequence[Place], cold: Sequence[Place]) -> Verdict:
    """One warm marker between the tropics and two cold ones inside the polar circles, one at each end of the Earth."""
    if len(warm) != 1 or len(cold) != 2:
        return Verdict(False, 0.0, "unfinished")
    hot = abs(_place(warm[0])[0]) <= _TROPIC
    poles = [_place(c)[0] for c in cold]
    north = any(lat >= _POLAR for lat in poles)
    south = any(lat <= -_POLAR for lat in poles)
    score = (hot + north + south) / 3
    if hot and north and south:
        return Verdict(True, 1.0)
    reason = "warm_not_tropical" if not hot else "one_pole_only" if (north or south) else "cold_not_polar"
    return Verdict(False, score, reason)


def distance_degrees(a: Place, b: Place) -> float:
    """The angle between two places seen from the middle of the Earth."""
    (p1, l1), (p2, l2) = _place(a), _place(b)
    p1, l1, p2, l2 = map(math.radians, (p1, l1, p2, l2))
    h = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin((l2 - l1) / 2) ** 2
    return math.degrees(2 * math.asin(min(1.0, math.sqrt(h))))


def check_route(
    traced: Sequence[Place],
    waypoints: Sequence[Place],
    labels: Sequence[str],
    oceans: Sequence[str],
    within: float = 15.0,
) -> Verdict:
    """A voyage: the traced line passes each waypoint in order (within so many degrees), and the oceans are named in
    travel order. `reason` is `off_route` or `wrong_oceans`; the two halves score equally."""
    if not waypoints or not oceans:
        raise ValueError("a route needs waypoints and oceans")
    met = 0
    for point in traced:
        if met < len(waypoints) and distance_degrees(point, waypoints[met]) <= within:
            met += 1
    named = sum(a == b for a, b in zip(labels, oceans, strict=False))
    sailed = met == len(waypoints)
    told = list(labels) == list(oceans)
    score = (met / len(waypoints) + named / len(oceans)) / 2
    if sailed and told:
        return Verdict(True, 1.0)
    return Verdict(False, score, "off_route" if not sailed else "wrong_oceans")
