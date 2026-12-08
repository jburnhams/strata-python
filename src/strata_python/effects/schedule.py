"""What an effect will do and when, as data: the one place an effect's times live.

An effect is two steps. `schedule(...)` is pure and cheap: from settings, a seed and a length it returns a `Schedule`
of **events** (a roll, a tear, a defocus) and per-frame **curves** (the blur at each frame). Renderers then only read it:
the picture filters, the matching sound, a cue sheet an app hands to other tools, and the markers an editor draws on
a timeline before anything is rendered. So picture and sound cannot disagree, and every timing is testable without a
single pixel.

Times are exact (`Fraction` seconds, snapped to the frame grid of the schedule's rate, written as text in JSON like the
rest of `mediatime`) and are in the effect's own time, starting at 0; `shifted` moves them into an edit's time."""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

from strata_python import mediatime


@dataclass(frozen=True)
class Event:
    """Something that happens in `[start, end)`; `end == start` is a moment (a cut, a refocus). `intensity` is 0 to 1."""

    kind: str
    start: Fraction
    end: Fraction
    intensity: float = 1.0
    attrs: dict[str, Any] = field(default_factory=dict[str, Any])

    def to_json(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "start": mediatime.text(self.start),
            "end": mediatime.text(self.end),
            "intensity": self.intensity,
            "attrs": self.attrs,
        }

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> Event:
        return cls(
            d["kind"], mediatime.rational(d["start"]), mediatime.rational(d["end"]), float(d.get("intensity", 1.0)),
            dict(d.get("attrs", {})),
        )  # fmt: skip


@dataclass(frozen=True)
class Schedule:
    """An effect's events and curves over `[0, duration)` at `rate`. `params` is what made it (so it can be re-made)."""

    effect: str
    version: int
    seed: int
    rate: mediatime.Rate
    duration: Fraction
    params: dict[str, Any]
    events: tuple[Event, ...] = ()
    #: Named per-frame series, one value per frame of the span (a blur radius, a roll offset).
    curves: dict[str, list[float]] = field(default_factory=dict[str, list[float]])
    #: Where the schedule starts in an edit (0 in its own time); `shifted` sets it.
    origin: Fraction = Fraction(0)

    def shifted(self, by: Fraction) -> Schedule:
        """The same schedule `by` seconds later, for the manifest and an editor's lane: events move, curves do not."""
        from dataclasses import replace

        return replace(
            self,
            origin=self.origin + by,
            events=tuple(replace(e, start=e.start + by, end=e.end + by) for e in self.events),
        )

    def cues(self) -> list[dict[str, Any]]:
        """The cue sheet: every event as `{t, end, kind, intensity, ...attrs}`, in time order, in the schedule's time.
        What an app hands to a sound designer or a tool that is not this library; JSON-ready."""
        rows = [
            {
                "t": mediatime.text(e.start),
                "end": mediatime.text(e.end),
                "kind": e.kind,
                "intensity": e.intensity,
                **e.attrs,
            }
            for e in sorted(self.events, key=lambda e: (e.start, e.end, e.kind))
        ]
        return rows

    def to_json(self) -> dict[str, Any]:
        return {
            "effect": self.effect,
            "version": self.version,
            "seed": self.seed,
            "rate": str(self.rate),
            "duration": mediatime.text(self.duration),
            "origin": mediatime.text(self.origin),
            "params": self.params,
            "events": [e.to_json() for e in self.events],
            "curves": self.curves,
        }

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> Schedule:
        return cls(
            d["effect"], int(d["version"]), int(d["seed"]), mediatime.Rate.parse(d["rate"]),
            mediatime.rational(d["duration"]), dict(d["params"]), tuple(Event.from_json(e) for e in d["events"]),
            {k: list(v) for k, v in d.get("curves", {}).items()}, mediatime.rational(d.get("origin", 0)),
        )  # fmt: skip
