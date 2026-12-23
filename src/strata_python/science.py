"""Rules and marks for the science boards in strata-react: a circuit bench, a food web, a branching key and a particle
model (learning-research `museum_evidence_desk` and `nature_museum_dispatch`).

Shaped like `exercises`, and returns its `Verdict`: pure functions, standard library only, fixed reason words. The same
function decides what the scene shows (which lamp is lit, which way a population goes) and what the mark is, so the
picture cannot disagree with it. These are school models, not physics or ecology, and each says where it simplifies.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, cast

from .exercises import Verdict

__all__ = [
    "PARTICLE_STATES",
    "Arrow",
    "Change",
    "Circuit",
    "Daylight",
    "Effect",
    "Particles",
    "Specimen",
    "check_arrows",
    "check_daylight",
    "check_effect",
    "check_key",
    "check_lamps",
    "check_particle_change",
    "check_particles",
    "check_prediction_of_lamps",
    "check_switch",
    "circuit_state",
    "day_length",
    "declination",
    "effect",
    "longer_day",
    "place_in_key",
]


# ---------------------------------------------------------------- Circuit bench

PartKind = Literal["cell", "lamp", "switch"]
_MAX_PARTS = 12  # the path search below is exponential; a school bench holds a handful


@dataclass(frozen=True)
class Circuit:
    """What is on the bench. Each part has two terminals, `"<id>.a"` and `"<id>.b"` (a cell's `a` is its `+`); `wires`
    join terminals, and `closed` names the switches that are on. A lead left off is a wire that is not there."""

    parts: Mapping[str, PartKind]
    wires: Collection[tuple[str, str]]
    closed: Collection[str] = ()


@dataclass(frozen=True)
class CircuitState:
    """The lamps that shine, and whether the cell is shorted (its ends joined with nothing in between, so nothing shines)."""

    lit: frozenset[str]
    short: bool


def circuit_state(circuit: Circuit) -> CircuitState:
    """A lamp shines when it lies on a route from one end of the cell to the other that passes no point twice. Wires and
    closed switches have no resistance, so a wire across a lamp puts it out, and across the cell shorts everything.
    Brightness is not modelled. Exactly one cell."""
    if len(circuit.parts) > _MAX_PARTS:
        raise ValueError(f"at most {_MAX_PARTS} parts")
    cells = [p for p, kind in circuit.parts.items() if kind == "cell"]
    if len(cells) != 1:
        raise ValueError("a circuit has exactly one cell")
    unknown = [p for p in circuit.closed if circuit.parts.get(p) != "switch"]
    if unknown:
        raise ValueError(f"not a switch: {unknown[0]!r}")
    parent = {f"{p}.{end}": f"{p}.{end}" for p in circuit.parts for end in "ab"}

    def find(t: str) -> str:
        if t not in parent:
            raise ValueError(f"no terminal {t!r}")
        while parent[t] != t:
            parent[t] = parent[parent[t]]
            t = parent[t]
        return t

    for a, b in circuit.wires:
        parent[find(a)] = find(b)
    for s in circuit.closed:
        parent[find(f"{s}.a")] = find(f"{s}.b")
    start, goal = find(f"{cells[0]}.a"), find(f"{cells[0]}.b")
    if start == goal:
        return CircuitState(frozenset(), True)
    edges: dict[str, list[tuple[str, str]]] = {}
    for lamp, kind in circuit.parts.items():
        if kind == "lamp":
            a, b = find(f"{lamp}.a"), find(f"{lamp}.b")
            edges.setdefault(a, []).append((lamp, b))
            edges.setdefault(b, []).append((lamp, a))
    lit: set[str] = set()

    def walk(at: str, seen: frozenset[str], used: tuple[str, ...]) -> None:
        if at == goal:
            lit.update(used)
            return
        for lamp, to in edges.get(at, []):
            if to not in seen:
                walk(to, seen | {to}, (*used, lamp))

    walk(start, frozenset({start}), ())
    return CircuitState(frozenset(lit), False)


def check_prediction_of_lamps(circuit: Circuit, predicted: Mapping[str, bool]) -> Verdict:
    """Did the learner say which lamps would shine? `predicted` answers every lamp asked about. Reason `opposite` when
    every answer is the wrong way round."""
    if not predicted or any(circuit.parts.get(p) != "lamp" for p in predicted):
        raise ValueError("predictions are about lamps on the bench")
    lit = circuit_state(circuit).lit
    right = sum(says == (lamp in lit) for lamp, says in predicted.items())
    if right == len(predicted):
        return Verdict(True, 1.0)
    return Verdict(False, right / len(predicted), "opposite" if right == 0 else None)


def check_lamps(circuit: Circuit, want: Collection[str]) -> Verdict:
    """A circuit the learner wired: exactly the wanted lamps shine. Reasons `short`, `open` (none of them shines) and
    `extra` (a lamp that should be out shines)."""
    wanted = frozenset(want)
    if not wanted or any(circuit.parts.get(p) != "lamp" for p in wanted):
        raise ValueError("wanted lamps must be on the bench")
    state = circuit_state(circuit)
    if state.short:
        return Verdict(False, 0.0, "short")
    score = len(wanted & state.lit) / len(wanted)
    if state.lit == wanted:
        return Verdict(True, 1.0)
    return Verdict(False, score if not state.lit - wanted else 0.0, "extra" if state.lit - wanted else "open")


def check_switch(circuit: Circuit, switch: str, lamp: str) -> Verdict:
    """Does this switch work this lamp: on when closed, out when open (other switches left as they are)? Reasons `open`
    (never shines), `bypassed` (shines with the switch off too) and `short`."""
    if circuit.parts.get(switch) != "switch" or circuit.parts.get(lamp) != "lamp":
        raise ValueError("needs a switch and a lamp on the bench")
    rest = [s for s in circuit.closed if s != switch]
    on = circuit_state(Circuit(circuit.parts, circuit.wires, [*rest, switch]))
    off = circuit_state(Circuit(circuit.parts, circuit.wires, rest))
    if on.short or off.short:
        return Verdict(False, 0.0, "short")
    if lamp not in on.lit:
        return Verdict(False, 0.0, "open")
    return Verdict(False, 0.0, "bypassed") if lamp in off.lit else Verdict(True, 1.0)


# ---------------------------------------------------------------- Food web

Arrow = tuple[str, str]
"""`(food, eater)`: the arrow points the way the food goes."""
Change = Literal["more", "fewer"]
Effect = Literal["more", "fewer", "same", "competing"]


def check_arrows(made: Collection[Arrow], key: Collection[Arrow]) -> Verdict:
    """The arrows drawn against the true ones. Reasons `reversed` (every wrong arrow is a true one the wrong way round,
    the usual "eats" mistake), `missing` (nothing wrong, some left out) and `extra`."""
    got, want = set(made), set(key)
    if not want:
        raise ValueError("a food web needs arrows")
    if got == want:
        return Verdict(True, 1.0)
    wrong = got - want
    score = max(0, len(got & want) - len(wrong)) / len(want)
    if not wrong:
        return Verdict(False, score, "missing")
    return Verdict(False, score, "reversed" if all((b, a) in want for a, b in wrong) else "extra")


def effect(arrows: Collection[Arrow], changed: str, change: Change, target: str, steps: int = 1) -> Effect:
    """What one population changing does to another, under the model the round states: more food means more eaters, more
    eaters mean less food, along routes of at most `steps` arrows (1 is the immediate effect, 2 an indirect one).
    Routes that disagree give `competing`; no route gives `same`."""
    if steps < 1:
        raise ValueError("steps must be at least 1")
    if changed == target:
        raise ValueError("ask about another population")
    found: set[int] = set()

    def walk(at: str, sign: int, seen: frozenset[str], left: int) -> None:
        if at == target:
            found.add(sign)
            return
        if left == 0:
            return
        for food, eater in arrows:
            if food == at and eater not in seen:
                walk(eater, sign, seen | {eater}, left - 1)
            elif eater == at and food not in seen:
                walk(food, -sign, seen | {food}, left - 1)

    walk(changed, 1 if change == "more" else -1, frozenset({changed}), steps)
    if not found:
        return "same"
    if len(found) > 1:
        return "competing"
    return "more" if 1 in found else "fewer"


def check_effect(predicted: Effect, actual: Effect) -> Verdict:
    """The prediction against `effect`. Reason `opposite` for more said as fewer or the reverse."""
    if predicted == actual:
        return Verdict(True, 1.0)
    return Verdict(False, 0.0, "opposite" if {predicted, actual} == {"more", "fewer"} else None)


# ---------------------------------------------------------------- Branching key


@dataclass(frozen=True)
class Specimen:
    """A card: the features it has (a yes to that question; a feature not listed is a no) and the group it belongs to,
    which is the name a leaf must give it (its own name when the key tells every specimen apart)."""

    id: str
    features: Collection[str]
    group: str


Node = Mapping[str, object]
"""A question `{"ask": feature, "yes": node, "no": node}` or an end `{"name": group}`. A missing branch or an empty name
is an unfinished key."""


def place_in_key(key: Node, specimen: Specimen) -> tuple[tuple[bool, ...], str | None]:
    """The answers a specimen takes down the key and the name it arrives at (`None` where the key is unfinished)."""
    path: list[bool] = []
    node = cast("object", key)  # a declared `object` would be narrowed back to Node, and the branches below are not one
    while isinstance(node, Mapping):
        here = cast("Mapping[str, object]", node)
        ask = here.get("ask")
        if ask is None:
            name = here.get("name")
            return tuple(path), name if isinstance(name, str) and name else None
        if len(path) >= 32:
            raise ValueError("the key is too deep")
        yes = ask in specimen.features
        path.append(yes)
        node = here.get("yes" if yes else "no")
    return tuple(path), None


def check_key(key: Node, specimens: Sequence[Specimen]) -> Verdict:
    """Send every specimen down the learner's key; the score is the share that reaches its own group. Reasons
    `unfinished` (one reaches no name), `unlike_together` (two groups reach the same end) and `misnamed`. Run it again
    with specimens the learner did not see to test the key on new ones."""
    if not specimens:
        raise ValueError("a key needs specimens to test")
    placed = [(s, *place_in_key(key, s)) for s in specimens]
    right = sum(name == s.group for s, _, name in placed)
    score = right / len(specimens)
    if any(name is None for _, _, name in placed):
        return Verdict(False, score, "unfinished")
    ends: dict[tuple[bool, ...], set[str]] = {}
    for s, path, _ in placed:
        ends.setdefault(path, set()).add(s.group)
    if any(len(groups) > 1 for groups in ends.values()):
        return Verdict(False, score, "unlike_together")
    return Verdict(True, 1.0) if right == len(specimens) else Verdict(False, score, "misnamed")


# ---------------------------------------------------------------- Particle model


@dataclass(frozen=True)
class Particles:
    """The three things a particle picture shows."""

    spacing: Literal["close", "apart"]
    arrangement: Literal["pattern", "jumbled"]
    motion: Literal["vibrate", "slide", "fly"]


State = Literal["solid", "liquid", "gas"]
PARTICLE_STATES: Mapping[State, Particles] = {
    "solid": Particles("close", "pattern", "vibrate"),
    "liquid": Particles("close", "jumbled", "slide"),
    "gas": Particles("apart", "jumbled", "fly"),
}
_SETTINGS = ("spacing", "arrangement", "motion")


def check_particles(set_to: Particles, state: State) -> Verdict:
    """The three settings against the school description of `state`; the score is the share that is right. Reason
    `like_solid`, `like_liquid` or `like_gas` when they describe another state exactly."""
    want = PARTICLE_STATES[state]
    if set_to == want:
        return Verdict(True, 1.0)
    other = next((f"like_{name}" for name, model in PARTICLE_STATES.items() if model == set_to), None)
    return Verdict(False, sum(getattr(set_to, f) == getattr(want, f) for f in _SETTINGS) / 3, other)


def check_particle_change(predicted: Collection[str], before: State, after: State) -> Verdict:
    """Which settings change on melting, boiling, freezing or condensing? Reasons `missed` (only right ones, not all)
    and `extra`."""
    if before == after:
        raise ValueError("a change goes from one state to another")
    if not set(predicted) <= set(_SETTINGS):
        raise ValueError(f"settings are {', '.join(_SETTINGS)}")
    a, b = PARTICLE_STATES[before], PARTICLE_STATES[after]
    want = {f for f in _SETTINGS if getattr(a, f) != getattr(b, f)}
    got = set(predicted)
    if got == want:
        return Verdict(True, 1.0)
    score = max(0, len(got & want) - len(got - want)) / len(want)
    return Verdict(False, score, "extra" if got - want else "missed")


# ---------------------------------------------------------------- Daylight on two hemispheres

Daylight = Literal["north", "south", "same"]
TILT = 23.4  # degrees, the Earth's axis against its orbit


def declination(position: float, tilt: float = TILT) -> float:
    """The latitude the Sun stands over, in degrees, with the Earth `position` degrees round its orbit from the March
    equinox (90 is the June solstice). The orbit is taken as a circle."""
    return math.degrees(math.asin(math.sin(math.radians(tilt)) * math.sin(math.radians(position))))


def day_length(latitude: float, position: float, tilt: float = TILT) -> float:
    """Hours of daylight, the Sun a point and no air (so an equinox is exactly 12)."""
    x = -math.tan(math.radians(latitude)) * math.tan(math.radians(declination(position, tilt)))
    return 24 / math.pi * math.acos(max(-1.0, min(1.0, x)))


def longer_day(position: float, tilt: float = TILT) -> Daylight:
    """Which hemisphere has the longer day there: compared at 45 degrees north and south, to the nearest minute."""
    gap = day_length(45, position, tilt) - day_length(-45, position, tilt)
    return "same" if abs(gap) < 1 / 60 else "north" if gap > 0 else "south"


def check_daylight(predicted: Mapping[float, Daylight], tilt: float = TILT) -> Verdict:
    """A prediction for each orbit position asked about. `swapped` when every tilted answer is the other hemisphere,
    which is what thinking the axis turns, or the near half is summer, gives."""
    if not predicted:
        return Verdict(False, 0.0, "unfinished")
    actual = {at: longer_day(at, tilt) for at in predicted}
    right = sum(predicted[at] == actual[at] for at in predicted)
    if right == len(predicted):
        return Verdict(True, 1.0)
    tilted = [at for at in predicted if actual[at] != "same"]
    other = {"north": "south", "south": "north"}
    swapped = bool(tilted) and all(predicted[at] == other.get(actual[at]) for at in tilted)
    return Verdict(False, right / len(predicted), "swapped" if swapped else None)
