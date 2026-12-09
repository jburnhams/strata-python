"""Effects for a render: configurable, seeded, and every one says when it acts so sound can follow the picture.

    fx = Applied("vhs", {"rate": 1.2, "static_mono": True}, seed=7)          # an effect and its settings, as an item
    Cut("tape.mkv", span, effects=(fx,))                                   # on a cut (times are the cut's own)
    Cut("a.mkv", span_a, effects=(Applied("focus", {"side": "out"}),))     # a focus pull: out on the tail of A,
    Cut("b.mkv", span_b, effects=(Applied("focus", {"side": "in"}),))      #   in on the head of B
    made = render(cuts, "reel.mp4")
    made.cuts[0]["effects"]                                                # each effect's schedule: events, curves, cues

    sched = make_schedule(fx, Fraction(6), Rate.parse(25))    # without rendering: the events, the cue sheet, the curves
    sched.cues()                                              # [{t, end, kind, intensity, ...}], JSON-ready for sound design
    schema("vhs")                                             # the settings a form is drawn from (label, bounds, unit)

How an app and this package divide the work: an app (strata-reels) owns the *concept*, a filter
as a draggable item with a start and an end on a timeline and a stack of them; each effect's implementation lives
wherever it is reusable, and a picture or sound effect that only needs ffmpeg lives here. An `Applied` is the plain
data of one such item (effect name, settings, seed, and where it starts and ends in its cut or edit), so the app can store it
in its timeline document and `render` can make it. Nothing excludes anything: where several effects overlap in time they
are all applied in the order given; an app that does not want grain under VHS leaves the grain item out of that stretch.

An effect is: a settings class (`Params`, bounds and labels declared once), `schedule(params, seed, duration, rate)`
(pure: events and curves), `video_filters` (ffmpeg, reading the schedule), and optionally sound: `audio_wav` (a generated
stem, mixed in) and `audio_filters` (processing of the cut's own sound)."""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

from strata_python import mediatime
from strata_python.effects import camera, focus, pause, sound, vhs
from strata_python.effects.params import Field, Params, param
from strata_python.effects.schedule import Event, Schedule

__all__ = [
    "Applied",
    "Event",
    "Field",
    "Params",
    "Schedule",
    "audio_filters",
    "audio_wav",
    "follows_level",
    "has_sound",
    "make_schedule",
    "names",
    "param",
    "pre_fit_filters",
    "schema",
    "stage",
    "video_filters",
]  # fmt: skip

#: name -> (settings class, schedule function, description)
_REGISTRY: dict[str, tuple[type[Params], Any, Any]] = {
    vhs.NAME: (vhs.VhsParams, vhs.schedule, vhs),
    focus.NAME: (focus.FocusParams, focus.schedule, focus),
    pause.NAME: (pause.PauseParams, pause.schedule, pause),
    camera.NAME: (camera.CameraParams, camera.schedule, camera),
    sound.GAIN: (sound.GainParams, sound.gain_schedule, sound),
    sound.HISS: (sound.HissParams, sound.hiss_schedule, sound),
}


def names() -> list[str]:
    """The effects this version has."""
    return sorted(_REGISTRY)


def schema(effect: str) -> list[dict[str, Any]]:
    """The settings of `effect` as JSON a form is drawn from: name, label, kind, default, bounds, unit, choices, help, group."""
    return [f.to_json() for f in _lookup(effect)[0].schema()]


def stage(effect: str) -> str:
    """`"pre"` for an effect that works on a cut's own picture before it is fitted to the output (the camera: a window
    taken from the source's pixels), `"post"` for the rest (on the fitted picture, or on the joined edit)."""
    return str(getattr(_lookup(effect)[2], "STAGE", "post"))


def pre_fit_filters(s: Schedule, src_w: int, src_h: int, out_w: int, out_h: int) -> list[str]:
    """Filters for a `"pre"` effect: they take the cut's picture at `src_w` x `src_h` and give the output's shape,
    `out_w` x `out_h`, so the fit that follows changes nothing."""
    if s.effect == camera.NAME:
        return camera.video_filters(s, src_w, src_h, out_w, out_h)
    raise ValueError(f"the {s.effect} effect does not work before the fit")


def _lookup(effect: str) -> tuple[type[Params], Any, Any]:
    try:
        return _REGISTRY[effect]
    except KeyError:
        raise ValueError(f"no effect called {effect!r}; the effects are {', '.join(names())}") from None


@dataclass(frozen=True)
class Applied:
    """One effect as an item: which, with what settings and seed, and the stretch it covers (`start` to `end`, in the
    time of what it is on: a cut's own time on a `Cut`, the edit's on `Output`; `end` None runs to the end). Checked when
    made: an unknown effect, a setting outside its bounds or an empty stretch raise `ValueError`."""

    effect: str
    params: dict[str, Any] = field(default_factory=dict[str, Any])
    seed: int = 0
    start: Fraction = Fraction(0)
    end: Fraction | None = None

    def __post_init__(self) -> None:
        cls = _lookup(self.effect)[0]
        object.__setattr__(self, "params", cls.from_json(self.params).to_json())  # checked, and every setting named
        object.__setattr__(self, "start", mediatime.rational(self.start))
        if self.end is not None:
            object.__setattr__(self, "end", mediatime.rational(self.end))
        if self.start < 0 or (self.end is not None and self.end <= self.start):
            raise ValueError(f"an effect must cover a stretch of time: [{self.start}, {self.end})")

    def to_json(self) -> dict[str, Any]:
        return {
            "effect": self.effect, "params": self.params, "seed": self.seed, "start": mediatime.text(self.start),
            "end": None if self.end is None else mediatime.text(self.end),
        }  # fmt: skip

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> Applied:
        return cls(d["effect"], d.get("params", {}), int(d.get("seed", 0)), mediatime.rational(d.get("start", 0)),
                   None if d.get("end") is None else mediatime.rational(d["end"]))  # fmt: skip


def make_schedule(applied: Applied, total: Fraction, rate: mediatime.Rate) -> Schedule:
    """The schedule of `applied` over a thing `total` seconds long: events and curves in the thing's time (the schedule's
    `origin` is where the stretch starts). Pure; renders nothing. A stretch past `total` is refused."""
    end = total if applied.end is None else applied.end
    if end > total or applied.start >= total:
        raise ValueError(
            f"the {applied.effect} effect covers [{applied.start}, {end}) but its cut or edit is {total} seconds long"
        )
    cls, make, _ = _lookup(applied.effect)
    s = make(cls.from_json(applied.params), applied.seed, end - applied.start, rate)
    return s.shifted(applied.start) if applied.start else s


def video_filters(s: Schedule, width: int, height: int, workdir: str) -> list[str]:
    """ffmpeg filters for a yuv420p picture of `width` x `height` whose timestamps are the schedule's time. Any command
    files go into `workdir`, which must outlive the ffmpeg run."""
    if s.effect == vhs.NAME:
        return vhs.video_filters(s, width, height, workdir)
    if s.effect == pause.NAME:
        return pause.video_filters(s, width, height, workdir)
    if s.effect == camera.NAME:
        raise ValueError(
            "the camera works on a cut's own picture before the fit, so it belongs on a Cut, not on an Output"
        )
    if s.effect in (sound.GAIN, sound.HISS):
        return []  # sound only
    return focus.video_filters(s, width, height, workdir)


def audio_wav(s: Schedule, path: str, sample_rate: int = 48000, level_db: float = 0.0) -> bool:
    """Write the effect's generated sound as a WAV of the schedule's length; False (and no file) when it has none."""
    if s.effect == pause.NAME:
        return pause.audio_wav(s, path, sample_rate, level_db)
    if s.effect in (sound.GAIN, sound.HISS):
        return sound.audio_wav(s, path, sample_rate, level_db)
    return vhs.audio_wav(s, path, sample_rate, level_db) if s.effect == vhs.NAME else False


def audio_filters(s: Schedule, workdir: str) -> list[str]:
    """Filters that process the cut's own sound."""
    if s.effect == camera.NAME:
        return []  # a camera has no sound; it can sit on a cut beside effects that do
    if s.effect == pause.NAME:
        return pause.audio_filters(s, workdir)
    if s.effect in (sound.GAIN, sound.HISS):
        return sound.audio_filters(s)
    return focus.audio_filters(s, workdir) if s.effect == focus.NAME else vhs.audio_filters(s, workdir)


def follows_level(s: Schedule) -> bool:
    """Whether the generated sound is to be set by how loud the footage under it is."""
    return s.effect == vhs.NAME and bool(s.params["audio"] and s.params["audio_follow"])


def has_sound(s: Schedule) -> bool:
    """Whether `s` adds sound: a generated stem or a filter on the cut's own."""
    if s.effect == camera.NAME:
        return False
    if s.effect == vhs.NAME:
        return vhs.has_sound(s)
    if s.effect == pause.NAME:
        return pause.has_sound(s)
    if s.effect in (sound.GAIN, sound.HISS):
        return sound.has_sound(s)
    return bool(focus.FocusParams.from_json(s.params).lowpass)
