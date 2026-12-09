"""Parameters an effect declares once, so a form, a validator and a JSON file all come from the same place.

    @dataclass(frozen=True, kw_only=True)
    class Blur(Params):
        sigma: float = param(2.0, "Blur", min=0, max=40, unit="px", help="Gaussian sigma")

    Blur.schema()            # [Field(name="sigma", label="Blur", kind="float", default=2.0, min=0, max=40, ...)]
    Blur.from_json({"sigma": 3})   # checked: unknown names, wrong types and out-of-range values raise ValueError

Why: "everything configurable" must cost one declaration per setting, not a screen and a validator each. An app's
editor draws its form from `schema()` (label, unit, bounds, step, choices), stores `to_json()` on the timeline item and
reads it back with `from_json`; a value outside its bounds is refused with a sentence naming the setting, never clamped
silently (the same stance as grade.Grade)."""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field
from typing import Any, ClassVar, Self

_KINDS: dict[str, str] = {"float": "float", "int": "int", "bool": "bool", "str": "choice"}


@dataclass(frozen=True)
class Field:
    """One setting as a form needs it."""

    name: str
    label: str
    kind: str  # "float" | "int" | "bool" | "choice" | "waypoints" | "track"
    default: Any
    min: float | None = None
    max: float | None = None
    step: float | None = None
    unit: str = ""
    choices: tuple[str, ...] = ()
    help: str = ""
    group: str = ""

    def to_json(self) -> dict[str, Any]:
        d = dataclasses.asdict(self)
        d["choices"] = list(self.choices)
        return d


def param(
    default: Any,
    label: str,
    *,
    min: float | None = None,
    max: float | None = None,
    step: float | None = None,
    unit: str = "",
    choices: tuple[str, ...] = (),
    help: str = "",
    group: str = "",
) -> Any:
    """A dataclass field that knows its label, bounds and unit. `choices` makes a string a choice."""
    meta = {
        "label": label,
        "min": min,
        "max": max,
        "step": step,
        "unit": unit,
        "choices": choices,
        "help": help,
        "group": group,
    }
    return field(default=default, metadata=meta)


@dataclass(frozen=True, kw_only=True)
class Params:
    """Base of an effect's settings: checked when made, with a schema and a JSON round trip."""

    #: Pairs of (low, high) setting names that must not cross; checked after the individual bounds.
    ordered: ClassVar[tuple[tuple[str, str], ...]] = ()

    def __post_init__(self) -> None:
        for f in dataclasses.fields(self):
            v = getattr(self, f.name)
            m = f.metadata
            kind = _kind_of(f)
            if kind is None:
                raise TypeError(f"{type(self).__name__}.{f.name}: unsupported type {f.type!r}")
            label = m.get("label", f.name)
            if kind == "bool":
                if not isinstance(v, bool):
                    raise ValueError(f"{label} ({f.name}) must be true or false, not {v!r}")
            elif kind in ("waypoints", "track"):
                pass  # a list of records: the effect's own `__post_init__` checks them (it has the rules for each)
            elif kind == "choice":
                if m["choices"] and v not in m["choices"]:
                    raise ValueError(f"{label} ({f.name}) must be one of {', '.join(m['choices'])}, not {v!r}")
            else:
                if isinstance(v, bool) or not isinstance(v, int | float) or not math.isfinite(v):
                    raise ValueError(f"{label} ({f.name}) must be a finite number, not {v!r}")
                if kind == "int" and v != int(v):
                    raise ValueError(f"{label} ({f.name}) must be a whole number, not {v!r}")
                if kind == "int" and not isinstance(v, int):
                    object.__setattr__(self, f.name, int(v))  # 6.0 from JSON is 6: `range(6.0)` would fail later
                if (m.get("min") is not None and v < m["min"]) or (m.get("max") is not None and v > m["max"]):
                    raise ValueError(f"{label} ({f.name}) must be between {m.get('min')} and {m.get('max')}, not {v}")
        for lo, hi in self.ordered:
            if getattr(self, lo) > getattr(self, hi):
                raise ValueError(f"{lo} ({getattr(self, lo)}) must not be more than {hi} ({getattr(self, hi)})")

    def with_(self, **changes: Any) -> Self:
        """These settings with `changes` made (checked like any others): `VhsParams(rate=2).with_(intensity=0.9)`."""
        return dataclasses.replace(self, **changes)

    @classmethod
    def schema(cls) -> list[Field]:
        out: list[Field] = []
        for f in dataclasses.fields(cls):
            m = f.metadata
            kind = _kind_of(f) or "float"
            out.append(
                Field(f.name, m.get("label", f.name), kind, f.default, m.get("min"), m.get("max"), m.get("step"),
                      m.get("unit", ""), tuple(m.get("choices", ())), m.get("help", ""), m.get("group", ""))
            )  # fmt: skip
        return out

    def to_json(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_json(cls, d: dict[str, Any] | None) -> Self:
        """Settings from JSON; names left out take their defaults, names the effect does not have are refused."""
        d = dict(d or {})
        known = {f.name for f in dataclasses.fields(cls)}
        extra = sorted(set(d) - known)
        if extra:
            raise ValueError(f"{cls.__name__} has no setting called {', '.join(extra)}")
        return cls(**d)


def _kind_of(f: dataclasses.Field[Any]) -> str | None:
    """The form kind of a setting from its annotation (a string under `from __future__ import annotations`)."""
    name = f.type if isinstance(f.type, str) else getattr(f.type, "__name__", "")
    if "MotionTrack" in name:
        return "track"  # a measured clip's movement: per-frame numbers, chosen from a clip, not typed
    if "Waypoint" in name:
        return "waypoints"  # `tuple[Waypoint, ...]`: a path of keyframes, drawn by an editor as points on a frame, not a field
    return _KINDS.get(name)
