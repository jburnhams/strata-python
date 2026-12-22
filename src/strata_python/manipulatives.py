"""Rule checker for counters, sticks and cards placed in zones: the server half of strata-react's `ManipulativesBoard`.

The learner drags or taps things into zones (or lays matchsticks into slots); the response is the final state, and
every authored rule is judged on it. Pure standard library and pydantic, no clock.

    spec = ManipulativesSpec(items=[{"kind": "square", "supply": 20}], zones=[{"id": "z", "preset": {"square": 6}}],
                             rules=[{"count": {"zone": "z", "eq": 16}}])
    grade(spec, {"zones": {"z": {"square": 16}}}).verdict  # correct: the 6 preset plus 10

Why it is shaped this way:

- **Rules are data, judged on the final state only**, so any arrangement that meets them is right and the order it was
  made in never matters. Rules never travel to the client (`stimulus`).
- **A zone's count includes its preset**; presets cannot be removed (a `locked` zone cannot change at all), and the
  supply bounds what is added on top of the presets.
- **Sticks are judged by what they spell.** A glyph group is one position in a written statement: the slots it owns and
  which occupied set reads as which symbol. A group whose occupied slots match no glyph is `unparsable`, never guessed.
- **`swapped`** is named when exchanging two zones' contents would have satisfied every rule.
- **The event record** (`replay`) is for review and analytics; the response is the authority. A log that dropped its
  oldest events (cap 500) cannot be replayed from the presets.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, model_validator

from strata_python.exercises import Verdict

__all__ = [
    "MAX_EVENTS",
    "Item",
    "ManipulativesSpec",
    "Report",
    "RuleResult",
    "Slot",
    "State",
    "Sticks",
    "Zone",
    "evaluate_statement",
    "feedback",
    "grade",
    "initial_state",
    "parse_state",
    "parse_sticks",
    "replay",
    "solve",
    "stimulus",
]

MAX_EVENTS = 500
_MAX_ZONES = 16
_MAX_N = 30
_MAX_SLOTS = 80

Op = Literal["=", "<", ">", "<=", ">="]
Counts = dict[str, dict[str, int]]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Item(_Model):
    kind: str = Field(min_length=1, max_length=40, pattern=r"^[a-z][a-z0-9-]*$")
    value: int | None = Field(default=None, ge=1, le=10_000)
    supply: int | Literal["unlimited"] = "unlimited"
    colour: str | None = Field(default=None, max_length=20)

    @model_validator(mode="after")
    def _supply(self) -> Item:
        if isinstance(self.supply, int) and not 0 <= self.supply <= _MAX_N:
            raise ValueError(f"supply must be 0 to {_MAX_N} or 'unlimited'.")
        return self


class Zone(_Model):
    id: str = Field(min_length=1, max_length=40)
    preset: dict[str, int] = Field(default_factory=dict[str, int])
    locked: bool = False
    capacity: int | None = Field(default=None, ge=1, le=_MAX_N)
    label: str | None = Field(default=None, max_length=60)
    # Kinds the preset things may be coloured (tap to colour): colouring changes a thing's kind, never how many there are.
    paint: tuple[str, ...] = Field(default=(), max_length=7)
    # A strip of dots under the zone that mirrors how many things are in it (p007/q03).
    dot_strip: bool = False


class Slot(_Model):
    id: str = Field(min_length=1, max_length=20)
    x1: float = Field(ge=-1000, le=1000)
    y1: float = Field(ge=-1000, le=1000)
    x2: float = Field(ge=-1000, le=1000)
    y2: float = Field(ge=-1000, le=1000)


class Sticks(_Model):
    """`glyph_groups` are read left to right; each maps a symbol to the exact set of its slots that draws it."""

    slots: tuple[Slot, ...] = Field(min_length=1, max_length=_MAX_SLOTS)
    preset: tuple[str, ...] = ()
    glyph_groups: tuple[dict[str, tuple[str, ...]], ...] = Field(max_length=40)

    @model_validator(mode="after")
    def _check(self) -> Sticks:
        ids = [s.id for s in self.slots]
        if len(set(ids)) != len(ids):
            raise ValueError("slot ids must be unique")
        known = set(ids)
        used = [*self.preset, *(i for g in self.glyph_groups for glyph in g.values() for i in glyph)]
        if not set(used) <= known:
            raise ValueError("preset and glyph slots must be known slot ids")
        return self


class ManipulativesSpec(_Model):
    items: tuple[Item, ...] = Field(default=(), max_length=8)
    zones: tuple[Zone, ...] = Field(default=(), max_length=_MAX_ZONES)
    inputs: tuple[str, ...] = Field(default=(), max_length=16)
    sticks: Sticks | None = None
    rules: tuple[dict[str, Any], ...] = Field(default=(), max_length=40)

    @model_validator(mode="after")
    def _check(self) -> ManipulativesSpec:
        kinds = [i.kind for i in self.items]
        zones = [z.id for z in self.zones]
        if len(set(kinds)) != len(kinds) or len(set(zones)) != len(zones):
            raise ValueError("item kinds and zone ids must be unique")
        if not zones and self.sticks is None:
            raise ValueError("needs zones or sticks")
        for z in self.zones:
            if not set(z.preset) <= set(kinds) or any(v < 0 for v in z.preset.values()):
                raise ValueError(f"zone {z.id} presets an unknown kind or a negative count")
            if not set(z.paint) <= set(kinds):
                raise ValueError(f"zone {z.id} paints an unknown kind")
            if z.capacity is not None and sum(z.preset.values()) > z.capacity:
                raise ValueError(f"zone {z.id} presets more than its capacity")
        for rule in self.rules:
            _check_rule(rule, self)
        return self

    def item(self, kind: str) -> Item | None:
        return next((i for i in self.items if i.kind == kind), None)


@dataclass
class State:
    zones: Counts = field(default_factory=dict[str, dict[str, int]])
    sticks: list[str] = field(default_factory=list[str])
    inputs: dict[str, int] = field(default_factory=dict[str, int])


@dataclass(frozen=True)
class RuleResult:
    type: str
    passed: bool
    message: str = ""


@dataclass(frozen=True)
class Report:
    verdict: Verdict
    rules: tuple[RuleResult, ...] = ()
    statement: str | None = None


# ---------------------------------------------------------------- state


def initial_state(spec: ManipulativesSpec) -> State:
    return State(
        zones={z.id: dict(z.preset) for z in spec.zones},
        sticks=list(spec.sticks.preset) if spec.sticks else [],
    )


def _strict_int(value: object, low: int, high: int) -> int | None:
    return value if type(value) is int and low <= value <= high else None


def parse_state(spec: ManipulativesSpec, response: Mapping[str, Any]) -> State | str:
    """Validate a response; returns the state, or a fixed reason word for the first thing wrong with it."""
    raw_zones = response.get("zones", {})
    raw_sticks = response.get("sticks", [])
    raw_inputs = response.get("inputs", {})
    if not isinstance(raw_zones, Mapping) or not isinstance(raw_sticks, list) or not isinstance(raw_inputs, Mapping):
        return "invalid_value"
    zones_in = cast("Mapping[object, object]", raw_zones)
    if len(zones_in) > _MAX_ZONES:
        return "invalid_value"
    known = {z.id: z for z in spec.zones}
    zones: Counts = {z: {} for z in known}
    for key, value in zones_in.items():
        if not isinstance(key, str) or key not in known:
            return "unknown_zone"
        if not isinstance(value, Mapping):
            return "invalid_value"
        for kind, n in cast("Mapping[object, object]", value).items():
            count = _strict_int(n, 0, 1000)
            if not isinstance(kind, str) or spec.item(kind) is None or count is None:
                return "invalid_value"
            if count:
                zones[key][kind] = count
    sticks: list[str] = []
    stick_list = cast("list[object]", raw_sticks)
    if len(stick_list) > _MAX_SLOTS:
        return "invalid_value"
    slot_ids = {s.id for s in spec.sticks.slots} if spec.sticks else set[str]()
    for s in stick_list:
        if not isinstance(s, str) or s not in slot_ids or s in sticks:
            return "invalid_value"
        sticks.append(s)
    inputs: dict[str, int] = {}
    for key, value in cast("Mapping[object, object]", raw_inputs).items():
        if key not in spec.inputs:
            return "invalid_value"
        if value is None or value == "":
            continue
        n = _strict_int(value, -1_000_000, 1_000_000)
        if n is None:
            return "invalid_value"
        inputs[cast("str", key)] = n
    return State(zones=zones, sticks=sticks, inputs=inputs)


def _physical(spec: ManipulativesSpec, state: State) -> str | None:
    """Rules of the board itself: presets stay, capacity and supply hold, sticks stay unless the puzzle moves them."""
    for zone in spec.zones:
        have = state.zones.get(zone.id, {})
        if zone.locked and have != {k: v for k, v in zone.preset.items() if v}:
            return "preset_removed"
        if zone.paint:
            # Colouring swaps kinds one for one, so only the number of things and which kinds they are can be checked.
            if sum(have.values()) != sum(zone.preset.values()) or set(have) - {*zone.paint, *zone.preset}:
                return "preset_removed"
            # A kind that is not a paint can be coloured away, never made.
            if any(have.get(k, 0) > v for k, v in zone.preset.items() if k not in zone.paint):
                return "preset_removed"
        elif any(have.get(k, 0) < v for k, v in zone.preset.items()):
            return "preset_removed"
        if zone.capacity is not None and sum(have.values()) > zone.capacity:
            return "over_capacity"
    for item in spec.items:
        if isinstance(item.supply, int):
            placed = sum(
                state.zones[z.id].get(item.kind, 0) - z.preset.get(item.kind, 0)
                for z in spec.zones
                if not z.paint or item.kind in z.paint
            )
            if placed > item.supply:
                return "over_supply"
    if spec.sticks and not _has_moves(spec.rules) and not set(spec.sticks.preset) <= set(state.sticks):
        return "preset_removed"
    return None


def _has_moves(rules: Sequence[Mapping[str, Any]]) -> bool:
    for rule in rules:
        name, body = next(iter(rule.items()))
        if name == "moves":
            return True
        if name == "any_of" and _has_moves(cast("list[Mapping[str, Any]]", body)):
            return True
    return False


# ---------------------------------------------------------------- sticks

_UNREADABLE = "Those sticks do not spell anything yet."
_ROMAN = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100}


def parse_sticks(sticks: Sticks, occupied: Sequence[str]) -> str | None:
    """What the occupied slots spell, or None when a group draws no known symbol or a stick belongs to no group."""
    have = set(occupied)
    used: set[str] = set()
    out: list[str] = []
    for group in sticks.glyph_groups:
        universe = {i for slots in group.values() for i in slots}
        mine = have & universe
        used |= mine
        if not mine:
            continue
        symbol = next((s for s, slots in group.items() if set(slots) == mine), None)
        if symbol is None:
            return None
        out.append(symbol)
    if have - used:
        return None
    return "".join(out)


def _number(text: str) -> int | None:
    if not text:
        return None
    if text.isascii() and text.isdigit():
        return int(text) if len(text) <= 6 and (text == "0" or text[0] != "0") else None
    if any(c not in _ROMAN for c in text):
        return None
    total = 0
    for i, c in enumerate(text):
        v = _ROMAN[c]
        total += -v if i + 1 < len(text) and _ROMAN[text[i + 1]] > v else v
    return total


def _sum_side(side: str) -> int | None:
    total, sign, term = 0, 1, ""
    for c in side:
        if c in "+-":
            n = _number(term)
            if n is None:
                return None
            total += sign * n
            sign, term = (1 if c == "+" else -1), ""
        else:
            term += c
    n = _number(term)
    return None if n is None else total + sign * n


def evaluate_statement(statement: str) -> bool | None:
    """Whether an equation such as `X+I=XI` or `7-2=5` is true; None when it is not a well-formed equation."""
    sides = statement.split("=")
    if len(sides) < 2:
        return None
    values = [_sum_side(s) for s in sides]
    if any(v is None for v in values):
        return None
    return len(set(values)) == 1


# ---------------------------------------------------------------- rules


def _check_ref(ref: object, spec: ManipulativesSpec) -> None:
    if type(ref) is int:
        return
    zones = {z.id for z in spec.zones}
    if isinstance(ref, str) and ref in zones:
        return
    if isinstance(ref, Mapping):
        r = cast("Mapping[str, Any]", ref)
        if r.get("zone") in zones and (r.get("kind") is None or spec.item(str(r["kind"])) is not None):
            return
    raise ValueError(f"unknown rule operand {ref!r}")


_RULES = frozenset(
    {
        "count",
        "total",
        "relation",
        "equals_input",
        "distinct",
        "strict_min",
        "strict_max",
        "parity",
        "combination",
        "moves",
        "statement_true",
        "any_of",
    }
)


def _check_rule(rule: Mapping[str, Any], spec: ManipulativesSpec) -> None:
    """Reject an authored rule that names something that does not exist, when the spec is built, not when graded."""
    if len(rule) != 1 or next(iter(rule)) not in _RULES:
        raise ValueError(f"a rule is one of {sorted(_RULES)}: got {list(rule)}")
    name, body = next(iter(rule.items()))
    if name == "any_of":
        if not body:
            raise ValueError("any_of needs rules")
        for sub in cast("list[Mapping[str, Any]]", body):
            _check_rule(sub, spec)
        return
    b = cast("Mapping[str, Any]", body if isinstance(body, Mapping) else {})
    zones = {z.id for z in spec.zones}

    def need_zones(ids: Sequence[object]) -> None:
        if not ids or any(z not in zones for z in ids):
            raise ValueError(f"{name}: unknown zone in {list(ids)}")

    def need_ints(*fields: str) -> None:
        if any(f in b and type(b[f]) is not int for f in fields):
            raise ValueError(f"{name}: {', '.join(fields)} must be whole numbers")

    def need_kind() -> None:
        if b.get("kind") is not None and spec.item(str(b["kind"])) is None:
            raise ValueError(f"{name}: unknown kind {b['kind']!r}")

    if name == "count":
        need_zones([b.get("zone")])
        need_kind()
        if not {"eq", "min", "max"} & set(b):
            raise ValueError("count needs eq, min or max")
        need_ints("eq", "min", "max")
    elif name == "total":
        need_zones(b.get("zones", []))
        if type(b.get("value")) is not int:
            raise ValueError("total needs an int value")
    elif name == "relation":
        if b.get("op") not in ("=", "<", ">", "<=", ">="):
            raise ValueError("relation op must be = < > <= or >=")
        _check_ref(b.get("a"), spec)
        _check_ref(b.get("b"), spec)
        need_ints("offset")
    elif name == "equals_input":
        need_zones([b.get("zone")])
        need_kind()
        if b.get("input") not in spec.inputs:
            raise ValueError("equals_input: unknown input")
    elif name == "distinct":
        need_zones(b.get("zones", []))
    elif name in ("strict_min", "strict_max"):
        need_zones([b.get("zone"), *b.get("among", [])])
    elif name == "parity":
        need_zones([b.get("zone")])
        need_kind()
        if b.get("is", b.get("parity")) not in ("even", "odd"):
            raise ValueError("parity must be even or odd")
    elif name == "combination":
        need_zones(b.get("zones", []))
        groups = cast("list[list[str]]", b.get("choose_from", []))
        if not groups or any(not g or any(spec.item(k) is None for k in g) for g in groups):
            raise ValueError("combination needs groups of known kinds")
    elif name in ("moves", "statement_true"):
        if spec.sticks is None:
            raise ValueError(f"{name} needs sticks")
        need_ints("eq")


def _amount(spec: ManipulativesSpec, state: State, ref: object) -> int:
    if type(ref) is int:
        return ref
    if isinstance(ref, str):
        return sum(state.zones[ref].values())
    r = cast("Mapping[str, Any]", ref)
    zone = state.zones[r["zone"]]
    return zone.get(r["kind"], 0) if r.get("kind") is not None else sum(zone.values())


def _value_of(spec: ManipulativesSpec, state: State, zones: Sequence[str]) -> int:
    total = 0
    for z in zones:
        for kind, n in state.zones[z].items():
            item = spec.item(kind)
            total += n * (item.value if item and item.value else 1)
    return total


def _compare(a: int, op: str, b: int) -> bool:
    return {"=": a == b, "<": a < b, ">": a > b, "<=": a <= b, ">=": a >= b}[op]


def _label(spec: ManipulativesSpec, zone_id: str) -> str:
    zone = next(z for z in spec.zones if z.id == zone_id)
    return zone.label or "This group"


def _rule(spec: ManipulativesSpec, state: State, rule: Mapping[str, Any]) -> RuleResult:
    """Judge one rule; the message is in words a child can act on."""
    name, body = next(iter(rule.items()))
    if name == "any_of":
        results = [_rule(spec, state, sub) for sub in cast("list[Mapping[str, Any]]", body)]
        if any(r.passed for r in results):
            return RuleResult(name, True)
        return RuleResult(name, False, results[0].message)
    b = cast("Mapping[str, Any]", body if isinstance(body, Mapping) else {})

    def result(passed: bool, message: str) -> RuleResult:
        return RuleResult(name, passed, "" if passed else message)

    if name == "count":
        n = _amount(spec, state, {"zone": b["zone"], "kind": b.get("kind")})
        label = _label(spec, b["zone"])
        if "eq" in b:
            return result(n == b["eq"], f"{label} must have {b['eq']}. It has {n}.")
        if "min" in b and n < b["min"]:
            return result(False, f"{label} needs at least {b['min']}. It has {n}.")
        return result("max" not in b or n <= b["max"], f"{label} can have at most {b.get('max')}. It has {n}.")
    if name == "total":
        got = _value_of(spec, state, b["zones"])
        return result(got == b["value"], f"Make {b['value']}. These make {got}.")
    if name == "relation":
        a, c = _amount(spec, state, b["a"]), _amount(spec, state, b["b"]) + int(b.get("offset", 0))
        words = {"=": "the same as", "<": "fewer than", ">": "more than", "<=": "no more than", ">=": "at least"}
        return result(_compare(a, b["op"], c), f"One side must have {words[b['op']]} the other: {a} and {c}.")
    if name == "equals_input":
        n = _amount(spec, state, {"zone": b["zone"], "kind": b.get("kind")})
        said = state.inputs.get(b["input"])
        return result(said == n, f"Your number should match the {n} you made.")
    if name == "distinct":
        made = [tuple(sorted(state.zones[z].items())) for z in b["zones"]]
        return result(len(set(made)) == len(made), "Every one must be different.")
    if name in ("strict_min", "strict_max"):
        others = [z for z in b.get("among", [z.id for z in spec.zones]) if z != b["zone"]]
        mine = _amount(spec, state, b["zone"])
        rest = [_amount(spec, state, z) for z in others]
        least = name == "strict_min"
        ok = all(mine < r if least else mine > r for r in rest)
        return result(ok, f"{_label(spec, b['zone'])} must have the {'fewest' if least else 'most'}.")
    if name == "parity":
        n = _amount(spec, state, {"zone": b["zone"], "kind": b.get("kind")})
        want = b.get("is", b.get("parity"))
        return result(n % 2 == (want == "odd"), f"{n} is not an {want} number.")
    if name == "combination":
        groups = cast("list[list[str]]", b["choose_from"])
        trays = [state.zones[z] for z in b["zones"]]
        whole = all(
            sum(t.values()) == len(groups) and all(sum(t.get(k, 0) for k in g) == 1 for g in groups) for t in trays
        )
        if not whole:
            return result(False, "Each one needs one of each kind of thing.")
        made = [tuple(sorted(t.items())) for t in trays]
        return result(len(set(made)) == len(made), "Every one must be different.")
    sticks = cast("Sticks", spec.sticks)
    if name == "moves":
        k = int(b.get("eq", 1))
        out, new = set(sticks.preset) - set(state.sticks), set(state.sticks) - set(sticks.preset)
        if len(out) != k or len(new) != k:
            return result(False, f"Move exactly {k} stick{'' if k == 1 else 's'}.")
        if b.get("statement_true", True):
            return _rule(spec, state, {"statement_true": True})
        return result(True, "")
    # statement_true
    said = parse_sticks(sticks, state.sticks)
    if said is None:
        return RuleResult("statement_true", False, _UNREADABLE)
    return RuleResult(
        "statement_true", evaluate_statement(said) is True, "" if evaluate_statement(said) else f"{said} is not true."
    )


_REASONS = {
    "count": "count",
    "total": "total",
    "relation": "relation",
    "equals_input": "input",
    "distinct": "not_distinct",
    "strict_min": "not_fewest",
    "strict_max": "not_most",
    "parity": "parity",
    "combination": "combination",
    "moves": "moves",
    "statement_true": "false_statement",
    "any_of": "rule",
}


def _all(spec: ManipulativesSpec, state: State) -> list[RuleResult]:
    return [_rule(spec, state, r) for r in spec.rules]


def _swapped(spec: ManipulativesSpec, state: State) -> bool:
    ids = [z.id for z in spec.zones]
    for i, a in enumerate(ids):
        for b in ids[i + 1 :]:
            zones = {**state.zones, a: state.zones[b], b: state.zones[a]}
            other = State(zones, state.sticks, state.inputs)
            if _physical(spec, other) is None and all(r.passed for r in _all(spec, other)):
                return True
    return False


def grade(spec: ManipulativesSpec, response: Mapping[str, Any]) -> Report:
    """Judge a response: the board's own rules first, then every authored rule, with per-rule results."""
    state = parse_state(spec, response)
    if isinstance(state, str):
        return Report(Verdict(False, 0.0, state))
    broken = _physical(spec, state)
    if broken is not None:
        return Report(Verdict(False, 0.0, broken))
    results = _all(spec, state)
    statement = parse_sticks(spec.sticks, state.sticks) if spec.sticks else None
    passed = sum(r.passed for r in results)
    if passed == len(results):
        return Report(Verdict(True, 1.0), tuple(results), statement)
    failed = next(r for r in results if not r.passed)
    reason = _REASONS[failed.type]
    if failed.message == _UNREADABLE:
        reason = "unparsable"
    elif _swapped(spec, state):
        reason = "swapped"
    return Report(Verdict(False, passed / len(results), reason), tuple(results), statement)


# ---------------------------------------------------------------- feedback


_BOARD_MESSAGES = {
    "preset_removed": "Leave the things that were there at the start.",
    "over_capacity": "That is too many to fit.",
    "over_supply": "You used more than there are.",
    "invalid_value": "Something did not come through. Try again.",
}


def _zones_of(rule: Mapping[str, Any]) -> set[str]:
    """The zones a rule is about: named outright, inside a relation's operands, or in any alternative of `any_of`."""
    name, body = next(iter(rule.items()))
    if name == "any_of":
        return {z for sub in cast("list[Mapping[str, Any]]", body) for z in _zones_of(sub)}
    if not isinstance(body, Mapping):
        return set()
    b = cast("Mapping[str, Any]", body)
    refs = [b.get("zone"), b.get("a"), b.get("b"), *b.get("zones", [])]
    refs = [cast("Mapping[str, Any]", r).get("zone") if isinstance(r, Mapping) else r for r in refs]
    return {r for r in refs if isinstance(r, str)}


def feedback(spec: ManipulativesSpec, response: Mapping[str, Any]) -> dict[str, list[str | None]]:
    """What a board says after a check, in the shape of its verdict.

    `item_statuses` is one per zone, "wrong" for those a failing rule is about, to point at; `item_messages` is the
    statement as read (sticks), then the failing rules in child words."""
    report = grade(spec, response)
    wrong: set[str] = set()
    for rule, result in zip(spec.rules, report.rules, strict=False):
        if not result.passed:
            wrong |= _zones_of(rule)
    said = [f"You made {report.statement}."] if report.statement and not report.verdict.correct else []
    # A broken board stops the check before any rule is read, so say why here or nothing is said at all.
    if not report.rules and report.verdict.reason in _BOARD_MESSAGES:
        said = [_BOARD_MESSAGES[report.verdict.reason]]
    return {
        "item_statuses": ["wrong" if z.id in wrong else None for z in spec.zones],
        "item_messages": [*said, *(r.message for r in report.rules if not r.passed and r.message)],
    }


# ---------------------------------------------------------------- stimulus and replay


def stimulus(spec: ManipulativesSpec) -> dict[str, Any]:
    """What the client draws: tray, zones with presets, inputs and sticks. No rules and no glyph tables."""

    def zone(z: Zone) -> dict[str, Any]:
        data = z.model_dump(mode="json", exclude_none=True)
        # Left out when unused, so a board without them is sent as before.
        for name in ("paint", "dot_strip"):
            if not data[name]:
                del data[name]
        return data

    out: dict[str, Any] = {
        "kind": "manipulatives",
        "items": [i.model_dump(exclude_none=True) for i in spec.items],
        "zones": [zone(z) for z in spec.zones],
        "inputs": list(spec.inputs),
    }
    if spec.sticks:
        out["sticks"] = {
            "slots": [s.model_dump() for s in spec.sticks.slots],
            "preset": list(spec.sticks.preset),
        }
    return out


def _kind_of(spec: ManipulativesSpec, item: str) -> str:
    """The kind an event's item names: "cube-3" is a cube, unless "cube-3" is itself an authored kind."""
    if spec.item(item) is not None:
        return item
    head, _, tail = item.rpartition("-")
    return head if head and tail.isdigit() else item


def replay(spec: ManipulativesSpec, events: Sequence[Mapping[str, Any]]) -> State:
    """Where a complete event log (from the first event) leaves the board; malformed events are ignored."""
    state = initial_state(spec)
    history: list[State] = []
    start = initial_state(spec)

    def copy(s: State) -> State:
        return State({k: dict(v) for k, v in s.zones.items()}, list(s.sticks), dict(s.inputs))

    def add(zone: object, kind: str, delta: int) -> None:
        if isinstance(zone, str) and zone in state.zones:
            n = state.zones[zone].get(kind, 0) + delta
            if n > 0:
                state.zones[zone][kind] = n
            else:
                state.zones[zone].pop(kind, None)

    for event in events[-MAX_EVENTS:]:
        action = event.get("action")
        raw_target: object = event.get("target")
        target = cast("Mapping[str, Any]", raw_target if isinstance(raw_target, Mapping) else {})
        kind = _kind_of(spec, str(event.get("item", "")))
        source = event.get("from")
        if action == "undo":
            if history:
                state = history.pop()
            continue
        if action not in ("drop", "remove", "colour", "input", "reset"):
            continue
        history.append(copy(state))
        if action == "reset":
            state = copy(start)
        elif action == "input":
            key, value = target.get("input"), event.get("value")
            if key in spec.inputs:
                if type(value) is int:
                    state.inputs[cast("str", key)] = value
                else:
                    state.inputs.pop(cast("str", key), None)
        elif "stick" in target or kind == "stick":
            src = source if isinstance(source, str) else None
            if src in state.sticks:
                state.sticks.remove(src)
            stick = target.get("stick")
            if action == "drop" and isinstance(stick, str) and stick not in state.sticks:
                state.sticks.append(stick)
        elif action == "remove":
            add(target.get("zone"), kind, -1)
        elif action == "colour":
            replaced = event.get("replaces")
            if isinstance(replaced, str):
                add(target.get("zone"), replaced, -1)
            add(target.get("zone"), kind, 1)
        else:
            if source != "tray":
                add(source, kind, -1)
            add(target.get("zone"), kind, 1)
    return state


# ---------------------------------------------------------------- solving

_Cell = tuple[str, str, int, int]


def solve(
    spec: ManipulativesSpec, budget: int = 200_000, accept: Callable[[State], bool] | None = None
) -> State | None:
    """A state that passes every rule, found by trying counts per zone and kind; None if none within the budget."""
    cells: list[_Cell] = []
    for zone in spec.zones:
        for item in spec.items:
            preset = zone.preset.get(item.kind, 0)
            painted = bool(zone.paint) and not zone.locked
            top = preset if zone.locked else (zone.capacity if zone.capacity is not None else _MAX_N)
            if painted and item.kind not in zone.paint:
                top = preset
            if isinstance(item.supply, int):
                top = min(top, preset + item.supply)
            # Paint can take a preset kind away; anywhere else the preset stays.
            low = 0 if painted else preset
            cells.append((zone.id, item.kind, low, max(low, top)))
    # An exact count or total bounds every cell it covers, which makes brute force tractable.
    for rule in spec.rules:
        name, body = next(iter(rule.items()))
        b = cast("Mapping[str, Any]", body if isinstance(body, Mapping) else {})
        if name == "count" and ("eq" in b or "max" in b):
            limit = b.get("eq", b.get("max"))
            cells = [
                (z, k, lo, min(hi, limit)) if z == b["zone"] and b.get("kind") in (None, k) else (z, k, lo, hi)
                for z, k, lo, hi in cells
            ]
        elif name == "total":
            cells = [
                (z, k, lo, min(hi, b["value"] // (getattr(spec.item(k), "value", None) or 1)))
                if z in b["zones"]
                else (z, k, lo, hi)
                for z, k, lo, hi in cells
            ]
    state = initial_state(spec)
    spent = 0

    def walk(i: int) -> State | None:
        nonlocal spent
        spent += 1
        if spent > budget:
            return None
        if i == len(cells):
            ok = _physical(spec, state) is None and all(r.passed for r in _all(spec, state))
            return state if ok and (accept is None or accept(state)) else None
        zone, kind, low, high = cells[i]
        for n in range(low, high + 1):
            if n:
                state.zones[zone][kind] = n
            else:
                state.zones[zone].pop(kind, None)
            found = walk(i + 1)
            if found is not None:
                return found
        state.zones[zone].pop(kind, None)
        return None

    return walk(0)
