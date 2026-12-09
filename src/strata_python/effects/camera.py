"""Rostrum camera (Ken Burns) and handheld: a window moves over the picture, and the picture is what is seen through it.

It applies to whatever is under it, a still or a video, and is the one effect that runs *before* the fit to the output
(`STAGE = "pre"`), on a cut's own pixels. Why:

- **Crop first, resize once.** A zoom made on the output-sized frame magnifies pixels that were already scaled down; a
  3x zoom into a 4K photo shown at 720p would be a 240p picture. Here the window is taken from the source and resampled
  to the output in one step, so a 720p pan and zoom over a 4K still is as sharp as the pixels allow (measured on
  2026-12-09: 45 dB against the true frame, 27 dB for zoom-after-fit).
- **The window is data.** `schedule` turns the settings into per-frame curves (`cx`, `cy`, `zoom`) in fractions of the
  source, so it needs no file size: `cx`, `cy` are the window's centre as fractions across and down the source, `zoom` is
  1 for the largest window of the output's shape that fits and 2 for half its width. `windows` then gives pixels for a
  given source and output shape, never leaving the frame, and `summary` says how much of the source was used. That is the
  metadata a later upscaling step needs: `used_min`, the smaller of the window's shares of the source's width and
  height at its smallest, is a ratio, and `needed_source_height` is the source height that makes that window full size
  at the output (from the window's own shape, whatever file or proxy was read). Nothing is upscaled here.
- **A path of waypoints, eased between.** Each waypoint (`t` as a share of the item's length, the window, the ease into
  it from the one before) is a rectangle an editor draws on the frame. `interpolation="eased"` stops at every waypoint
  as each segment's ease says; `"smooth"` runs a monotone spline through them (no stop, no overshoot), for a drift
  through three or more points. Zoom is interpolated as its logarithm, so a zoom feels even. Before the first waypoint
  and after the last the camera holds there; an item shorter than its cut leaves the camera where it ended.
- **Handheld is a wobble of the same window.** `shake` (0 to 1, one knob) adds a seeded sum of slow sines to the centre
  and a slight breathing to the zoom, and shrinks the window a little so the wobble never reaches an edge. With no
  waypoints it is a still held in the hand.
- **ffmpeg.** `zoompan` crops at whole pixels, which would step on a slow move, so the picture is first made large
  enough that half a pixel is a third of an output pixel at most (`prescale`; a 4K source into 720p needs none), and the
  path is written as a piecewise-linear expression in the frame number from a handful of knots (`_knots`), not one value
  per frame, which would overrun the command line. Not done yet: measuring a clip's motion to make a `MotionTrack` (playing one back, and roll, are done).
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, cast

from strata_python import mediatime
from strata_python.effects.params import Params, param
from strata_python.effects.schedule import Event, Schedule

NAME = "camera"
VERSION = 1
STAGE = "pre"  # before the fit to the output: see `effects.stage`
EASES = ("inout", "in", "out", "linear", "hold")
INTERPOLATIONS = ("eased", "smooth")
LOOPS = ("mirror", "wrap", "hold")
MAX_ZOOM = 8.0
_ZOOMPAN_MAX = 10.0  # zoompan's own limit on the zoom it takes
_MAX_TRACK = 30000  # frames: twenty minutes at 25 a second
_MAX_EXPRESSION = 20000  # characters of the x, y and zoom expressions together, and 4000 more for a tilt: a command line holds 32 K on Windows


@dataclass(frozen=True)
class Waypoint:
    """One place the camera passes: the window's centre (`cx`, `cy`, fractions of the source) and `zoom` at `t`, a share
    of the item's length, reached with `ease` from the waypoint before (`hold` stays put until `t`, then jumps)."""

    t: float
    cx: float = 0.5
    cy: float = 0.5
    zoom: float = 1.0
    ease: str = "inout"


@dataclass(frozen=True)
class MotionTrack:
    """How the picture of a real clip moved from frame to frame, measured by a tracker, to be played back on another picture.
    One value per frame at `rate` frames a second: `dx`, `dy` are how far the picture's content shifted, as fractions of the
    frame's width and height (right and down positive), `zoom` its change of size (0.01 is one per cent larger), `roll` its
    turn in degrees (clockwise positive). The `camera` moves its window the opposite way to the content, so a still shakes as
    the clip did. `zoom` and `roll` may be left empty for none. Use `shake_only` to take the deliberate pan out of a track."""

    rate: float
    dx: tuple[float, ...]
    dy: tuple[float, ...]
    zoom: tuple[float, ...] = ()
    roll: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        for name in ("dx", "dy", "zoom", "roll"):
            try:
                object.__setattr__(self, name, tuple(getattr(self, name)))
            except TypeError:
                raise ValueError(
                    f"the motion track's {name} must be a list of numbers, not {getattr(self, name)!r}"
                ) from None
        n = len(self.dx)
        rate: Any = self.rate  # from JSON it can be anything
        if isinstance(rate, bool) or not isinstance(rate, int | float) or not 0 < rate <= 240:
            raise ValueError(
                f"the motion track's rate must be a number of frames a second up to 240, not {self.rate!r}"
            )
        if not 2 <= n <= _MAX_TRACK:
            raise ValueError(f"a motion track needs between 2 and {_MAX_TRACK} frames, not {n}")
        for name, limit in (("dx", 0.5), ("dy", 0.5), ("zoom", 0.5), ("roll", 10.0)):
            vals: tuple[Any, ...] = getattr(self, name)
            if (vals or name == "dy") and len(vals) != n:
                raise ValueError(f"the motion track's {name} has {len(vals)} values but dx has {n}")
            if any(
                isinstance(v, bool) or not isinstance(v, int | float) or not math.isfinite(v) or abs(v) > limit
                for v in vals
            ):
                raise ValueError(f"the motion track's {name} must be numbers between -{limit:g} and {limit:g}")

    @property
    def duration(self) -> float:
        """Seconds the track covers."""
        return len(self.dx) / self.rate

    def at(self, t: float, loop: str = "mirror") -> tuple[float, float, float, float]:
        """`(dx, dy, zoom, roll)` at `t` seconds, interpolated between frames; past the end it `mirror`s back and forth,
        `wrap`s round, or `hold`s the last frame."""
        n = len(self.dx)
        pos = t * self.rate
        if loop == "wrap":
            pos %= n - 1
        elif loop == "mirror":
            pos %= 2 * (n - 1)
            pos = 2 * (n - 1) - pos if pos > n - 1 else pos
        pos = min(max(pos, 0.0), n - 1.0)
        i = min(int(pos), n - 2)
        u = pos - i

        def lerp(v: tuple[float, ...]) -> float:
            return v[i] + (v[i + 1] - v[i]) * u if v else 0.0

        return lerp(self.dx), lerp(self.dy), lerp(self.zoom), lerp(self.roll)

    def peak(self) -> tuple[float, float, float]:
        """The largest `(|dx|, |dy|, |roll|)`."""
        return max(map(abs, self.dx)), max(map(abs, self.dy)), max(map(abs, self.roll), default=0.0)


def shake_only(track: MotionTrack, seconds: float = 1.0) -> MotionTrack:
    """The track without its slow part: each value less the average over the `seconds` around it, so a pan or a push that
    the footage made on purpose is left out and only the shake is kept."""
    half = max(1, round(seconds * track.rate / 2))

    def high(v: tuple[float, ...]) -> tuple[float, ...]:
        if not v:
            return v
        total = [0.0]
        for x in v:
            total.append(total[-1] + x)
        out: list[float] = []
        for i in range(len(v)):
            lo, hi = max(0, i - half), min(len(v), i + half + 1)
            out.append(v[i] - (total[hi] - total[lo]) / (hi - lo))
        return tuple(out)

    return MotionTrack(track.rate, high(track.dx), high(track.dy), high(track.zoom), high(track.roll))


@dataclass(frozen=True, kw_only=True)
class CameraParams(Params):
    waypoints: tuple[Waypoint, ...] = param(
        (), "Path", help="Where the camera is over the item: each point is a window on the frame", group="Path"
    )
    interpolation: str = param(
        "eased",
        "Movement",
        choices=INTERPOLATIONS,
        help="eased: stop and start at each point; smooth: drift through them",
        group="Path",
    )
    shake: float = param(
        0.0,
        "Handheld",
        min=0,
        max=1,
        step=0.05,
        help="How much the camera is jostled by hand: 0 still, 1 a lot",
        group="Handheld",
    )
    shake_rate: float = param(
        1.4, "Sway rate", min=0.2, max=6, step=0.1, unit="Hz", help="How fast the main sway goes", group="Handheld"
    )
    breath: float = param(
        0.5,
        "Zoom breathing",
        min=0,
        max=5,
        step=0.1,
        unit="%",
        help="How far the zoom drifts in and out with the shake",
        group="Handheld",
    )

    shake_roll: float = param(
        0.3,
        "Handheld roll",
        min=0,
        max=3,
        step=0.1,
        unit="°",
        help="How far the handheld shake tilts the picture",
        group="Handheld",
    )
    motion: MotionTrack | None = param(  # noqa: RUF009 (`param` only makes the field's metadata)
        None, "Motion of a clip", help="A measured clip's shake, played back on this picture", group="Motion"
    )
    motion_start: float = param(
        0.0,
        "Start in the clip",
        min=0,
        max=3600,
        step=0.1,
        unit="s",
        help="Where in the measured clip to start",
        group="Motion",
    )
    motion_gain: float = param(
        1.0, "Amount", min=0, max=4, step=0.05, help="1 is the clip's own movement", group="Motion"
    )
    motion_loop: str = param(
        "mirror",
        "When the clip runs out",
        choices=LOOPS,
        help="mirror: back and forth; wrap: again from the start; hold: stay put",
        group="Motion",
    )

    slice_from: float = param(
        0.0,
        "Slice starts",
        min=0,
        max=1,
        step=0.01,
        help="Set by an editor when it cuts a camera across shots; leave alone",
        group="Slice",
    )
    slice_to: float = param(
        1.0,
        "Slice ends",
        min=0,
        max=1,
        step=0.01,
        help="Set by an editor when it cuts a camera across shots; leave alone",
        group="Slice",
    )
    slice_offset: float = param(
        0.0,
        "Slice offset",
        min=0,
        max=86400,
        step=0.01,
        unit="s",
        help="Seconds into the camera item this slice starts; leave alone",
        group="Slice",
    )

    def __post_init__(self) -> None:
        m: Any = self.motion  # from JSON it is a dict
        if m is not None and not isinstance(m, MotionTrack):
            if not isinstance(m, dict):
                raise ValueError(f"the motion track must be an object with rate, dx and dy, not {m!r}")
            object.__setattr__(self, "motion", _track(cast("dict[str, Any]", m)))
        try:
            raw: tuple[Any, ...] = tuple(
                self.waypoints or ()
            )  # from JSON these are dicts, until made into Waypoints here
        except TypeError:
            raise ValueError(f"the camera's waypoints must be a list, not {self.waypoints!r}") from None
        points = tuple(w if isinstance(w, Waypoint) else _waypoint(w, i) for i, w in enumerate(raw))
        object.__setattr__(self, "waypoints", points)
        super().__post_init__()
        if not self.slice_from < self.slice_to:
            raise ValueError(f"the slice must start ({self.slice_from}) before it ends ({self.slice_to})")
        last = -1.0
        for i, w in enumerate(points):
            where = f"waypoint {i + 1}"
            for name, v in (("t", w.t), ("cx", w.cx), ("cy", w.cy), ("zoom", w.zoom)):
                value: Any = v  # a Waypoint made by hand can hold anything
                if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
                    raise ValueError(f"{where}: {name} must be a finite number, not {v!r}")
            if not 0 <= w.t <= 1:
                raise ValueError(f"{where}: t must be between 0 and 1 (a share of the item's length), not {w.t}")
            if w.t <= last:
                raise ValueError(f"{where}: t ({w.t}) must be after the waypoint before it ({last})")
            last = w.t
            if not (0 <= w.cx <= 1 and 0 <= w.cy <= 1):
                raise ValueError(f"{where}: the centre (cx {w.cx}, cy {w.cy}) must be on the frame, between 0 and 1")
            if not 1 <= w.zoom <= MAX_ZOOM:
                raise ValueError(f"{where}: zoom must be between 1 and {MAX_ZOOM:g}, not {w.zoom}")
            if w.ease not in EASES:
                raise ValueError(f"{where}: ease must be one of {', '.join(EASES)}, not {w.ease!r}")


def _track(d: dict[str, Any]) -> MotionTrack:
    known = {"rate", "dx", "dy", "zoom", "roll"}
    extra = sorted(set(d) - known)
    if extra or "rate" not in d or "dx" not in d or "dy" not in d:
        raise ValueError(
            f"the motion track needs rate, dx and dy and may have zoom and roll, not {', '.join(extra) or 'nothing else'}"
        )
    return MotionTrack(**{k: d[k] for k in known if k in d})


def _waypoint(d: Any, i: int) -> Waypoint:
    if not isinstance(d, dict):
        raise ValueError(f"waypoint {i + 1} must be an object with t, cx, cy, zoom and ease, not {d!r}")
    known = {"t", "cx", "cy", "zoom", "ease"}
    got = cast("dict[str, Any]", d)
    extra = sorted(set(got) - known)
    if extra or "t" not in d:
        raise ValueError(
            f"waypoint {i + 1} needs t and may have cx, cy, zoom and ease, not {', '.join(extra) or 'nothing'}"
        )
    return Waypoint(**{k: got[k] for k in known if k in got})


# --- the path ------------------------------------------------------------------------------------------------------


def _ease(kind: str, u: float) -> float:
    if kind == "linear":
        return u
    if kind == "in":
        return u * u
    if kind == "out":
        return 1 - (1 - u) * (1 - u)
    if kind == "hold":
        return 1.0 if u >= 1 else 0.0
    return u * u * (3 - 2 * u)  # inout: smoothstep, gentle at both ends


def _pchip(xs: list[float], ys: list[float]) -> Callable[[float], float]:
    """A monotone cubic through the points (Fritsch and Carlson): no overshoot between them, and no stop at one."""
    n = len(xs)
    h = [xs[i + 1] - xs[i] for i in range(n - 1)]
    d = [(ys[i + 1] - ys[i]) / h[i] for i in range(n - 1)]
    m = [0.0] * n
    if n == 2:
        m = [d[0], d[0]]
    else:
        for i in range(1, n - 1):
            if d[i - 1] * d[i] > 0:
                w1, w2 = 2 * h[i] + h[i - 1], h[i] + 2 * h[i - 1]
                m[i] = (w1 + w2) / (w1 / d[i - 1] + w2 / d[i])
        m[0] = _end(h[0], h[1], d[0], d[1])
        m[-1] = _end(h[-1], h[-2], d[-1], d[-2])

    def at(x: float) -> float:
        if x <= xs[0]:
            return ys[0]
        if x >= xs[-1]:
            return ys[-1]
        i = max(k for k in range(n - 1) if xs[k] <= x)
        u = (x - xs[i]) / h[i]
        u2, u3 = u * u, u * u * u
        return (
            (2 * u3 - 3 * u2 + 1) * ys[i]
            + (u3 - 2 * u2 + u) * h[i] * m[i]
            + (-2 * u3 + 3 * u2) * ys[i + 1]
            + (u3 - u2) * h[i] * m[i + 1]
        )

    return at


def _end(h0: float, h1: float, d0: float, d1: float) -> float:
    m = ((2 * h0 + h1) * d0 - h0 * d1) / (h0 + h1)
    if m * d0 <= 0:
        return 0.0
    if d0 * d1 <= 0 and abs(m) > 3 * abs(d0):
        return 3 * d0
    return m


def _path(p: CameraParams) -> Callable[[float], tuple[float, float, float]]:
    """`u` (0..1 across the item) -> (cx, cy, zoom)."""
    pts = p.waypoints
    if not pts:
        return lambda _u: (0.5, 0.5, 1.0)
    if len(pts) == 1:
        only = pts[0]
        return lambda _u: (only.cx, only.cy, only.zoom)
    if p.interpolation == "smooth":
        ts = [w.t for w in pts]
        fx = _pchip(ts, [w.cx for w in pts])
        fy = _pchip(ts, [w.cy for w in pts])
        fz = _pchip(ts, [math.log(w.zoom) for w in pts])
        return lambda u: (fx(u), fy(u), math.exp(fz(u)))

    def eased(u: float) -> tuple[float, float, float]:
        if u <= pts[0].t:
            return pts[0].cx, pts[0].cy, pts[0].zoom
        if u >= pts[-1].t:
            return pts[-1].cx, pts[-1].cy, pts[-1].zoom
        i = max(k for k in range(len(pts) - 1) if pts[k].t <= u)
        a, b = pts[i], pts[i + 1]
        e = _ease(b.ease, (u - a.t) / (b.t - a.t))
        return (
            a.cx + (b.cx - a.cx) * e,
            a.cy + (b.cy - a.cy) * e,
            math.exp(math.log(a.zoom) + (math.log(b.zoom) - math.log(a.zoom)) * e),
        )

    return eased


def _wobble(seed: int, rate: float) -> Callable[[float], tuple[float, float, float, float]]:
    """Four slow sines per axis, seeded: `t` seconds -> (dx, dy, dz) each about -1..1. The mean of a few incommensurate
    sways reads as a hand, where one sine reads as a machine."""
    rng = random.Random(f"camera/{seed}")  # noqa: S311 (placing a wobble, not secrets)
    parts = [
        [
            (rate * rng.uniform(0.5, 1.6) * (0.55 + 0.3 * k), rng.uniform(0, math.tau), 1.0 / (1 + 0.5 * k))
            for k in range(4)
        ]
        for _ in range(4)
    ]
    norm = [sum(a for _, _, a in axis) for axis in parts]

    def at(t: float) -> tuple[float, float, float, float]:
        dx, dy, dz, dr = (
            sum(a * math.sin(math.tau * f * t + ph) for f, ph, a in axis) / n
            for axis, n in zip(parts, norm, strict=True)
        )
        return dx, dy, dz, dr

    return at


#: The shake at full strength, as fractions of the window's width (pan) and of the zoom (breath scale and headroom).
_PAN = 0.012
_HEADROOM = 0.05
_TILT_ASPECT = 2.0  # the widest picture a tilt's headroom is made for (2:1); a squarer one has a little to spare


def schedule(params: CameraParams, seed: int, duration: Fraction, rate: mediatime.Rate) -> Schedule:
    """The window at every frame of `[0, duration)`: `cx`, `cy`, `zoom` (see the module text), with the handheld wobble in."""
    n = len(mediatime.Span(Fraction(0), duration).frames(rate))
    d = float(duration)
    path = _path(params)
    wobble = _wobble(seed, params.shake_rate) if params.shake > 0 else None
    # A slice is a stretch of a longer item, made when an editor cuts the item across shots: the path is read from `slice_from`
    # to `slice_to` of it and the wobble and the clip's motion from `slice_offset` seconds in, so each shot's piece joins the next.
    span = params.slice_to - params.slice_from
    off = params.slice_offset
    cx: list[float] = []
    cy: list[float] = []
    zoom: list[float] = []
    roll: list[float] = []
    track = params.motion
    # Room for what is added to the path: the window is made smaller by twice the largest shift (it can then move that
    # far each way without leaving the picture) and by what a tilt of the picture sweeps out of its corners. Constant
    # over the item, so the picture does not breathe because of it.
    room = 1.0
    peak_roll = 0.0
    if track is not None and params.motion_gain > 0:
        pdx, pdy, proll = track.peak()
        # a shift of p of the source each way needs a window of 1 - 2p of it (a margin of p on each side)
        room /= 1 - 2 * min(max(pdx, pdy) * params.motion_gain, 0.4)
        peak_roll = proll * params.motion_gain
    if wobble is not None:
        room *= 1 + _HEADROOM * params.shake
        peak_roll += params.shake_roll * params.shake  # the two add, so their peaks can meet
    if peak_roll:
        theta = math.radians(peak_roll)
        room *= math.cos(theta) + math.sin(theta) * _TILT_ASPECT
    for k in range(n):
        t = float(rate.time_of(k))
        x, y, z = path(params.slice_from + span * (t / d if d else 0.0))
        z *= room
        r = 0.0
        if wobble is not None:
            dx, dy, dz, dr = wobble(off + t)
            x += dx * _PAN * params.shake / z
            y += dy * _PAN * params.shake / z
            z *= 1 + dz * params.breath / 100 * params.shake
            r += dr * params.shake_roll * params.shake
        if track is not None and params.motion_gain > 0:
            mx, my, mz, mr = track.at(params.motion_start + off + t, params.motion_loop)
            g = params.motion_gain
            x -= mx * g  # the window goes the way the picture did not
            y -= my * g
            z *= 1 + mz * g
            r += mr * g
        cx.append(round(x, 6))
        cy.append(round(y, 6))
        zoom.append(round(min(max(z, 1.0), MAX_ZOOM * 1.5), 6))
        roll.append(round(r, 4))
    events: list[Event] = []
    for i, w in enumerate(params.waypoints):
        if not params.slice_from <= w.t <= params.slice_to:
            continue
        share = (w.t - params.slice_from) / span
        at = rate.time_of(min(round(share * n), max(n - 1, 0))) if n else Fraction(0)
        events.append(
            Event("waypoint", at, at, 1.0, {"index": i, "cx": w.cx, "cy": w.cy, "zoom": w.zoom, "ease": w.ease})
        )
    if len([e for e in events if e.kind == "waypoint"]) > 1:
        events.append(Event("move", events[0].start, events[-1].start, 1.0, {"interpolation": params.interpolation}))
    if params.shake > 0:
        events.append(Event("shake", Fraction(0), duration, params.shake, {"rate": params.shake_rate}))
    if track is not None:
        events.append(
            Event(
                "motion",
                Fraction(0),
                duration,
                min(params.motion_gain, 1.0),
                {"gain": params.motion_gain, "loop": params.motion_loop},
            )
        )
    return Schedule(
        NAME,
        VERSION,
        seed,
        rate,
        duration,
        params.to_json(),
        tuple(events),
        {"cx": cx, "cy": cy, "zoom": zoom, "roll": roll},
    )


def slice_params(params: dict[str, Any], length: Fraction, a: Fraction, b: Fraction) -> dict[str, Any]:
    """The settings of the stretch `[a, b)` of a camera item `length` seconds long, for an editor that cuts the item across shots:
    each piece is its own `Applied`, and together their windows are the item's, frame for frame (the path, the wobble and a clip's
    motion carry on from one piece to the next). A piece of a piece composes."""
    if not 0 <= a < b <= length:
        raise ValueError(f"the stretch [{a}, {b}) is not inside a camera item of {length} seconds")
    p = CameraParams.from_json(params)
    share_a, share_b = float(a / length), float(b / length)
    out = p.to_json()
    out["slice_from"] = p.slice_from + (p.slice_to - p.slice_from) * share_a
    out["slice_to"] = p.slice_from + (p.slice_to - p.slice_from) * share_b
    out["slice_offset"] = p.slice_offset + float(a)
    return CameraParams.from_json(out).to_json()


# --- the window in pixels, and what it says about the source -----------------------------------------------------------


def windows(s: Schedule, src_w: int, src_h: int, out_w: int, out_h: int) -> list[tuple[float, float, float, float]]:
    """The window at every frame as `(x, y, w, h)` in source pixels, of the output's shape and inside the source: zoom 1
    is the largest such window, the centre is moved in if the window would leave the frame."""
    aspect = out_w / out_h
    bw = min(float(src_w), src_h * aspect)
    out: list[tuple[float, float, float, float]] = []
    for cx, cy, z in zip(s.curves["cx"], s.curves["cy"], s.curves["zoom"], strict=True):
        w = max(bw / z, max(src_w, src_h * aspect) / _ZOOMPAN_MAX)  # zoompan's own limit, on the padded frame
        w = min(w, float(src_w))  # the floor can exceed a very narrow source
        h = w / aspect
        if h > src_h:
            h, w = float(src_h), src_h * aspect
        x = min(max(cx * src_w - w / 2, 0.0), src_w - w)
        y = min(max(cy * src_h - h / 2, 0.0), src_h - h)
        out.append((x, y, w, h))
    return out


def summary(s: Schedule, src_w: int, src_h: int, out_w: int, out_h: int) -> dict[str, Any]:
    """What this camera used of the source, for the render's manifest and an editor: `used_min` is the smallest share of
    the source's width (or height, if less) the window ever was, `used_at` when, `window_min_px` its size then, and
    `needed_scale` how far that window is enlarged to the output (above 1 the picture is being upscaled; `needed_source_height` is the
    source height at which it would not be). `path` is the window at each waypoint, as fractions of the source."""
    wins = windows(s, src_w, src_h, out_w, out_h)
    if not wins:
        return {}
    share = [min(w / src_w, h / src_h) for _, _, w, h in wins]
    k = min(range(len(share)), key=share.__getitem__)
    _, _, w, h = wins[k]
    n = len(wins)
    path: list[dict[str, float]] = []
    for ev in s.events:
        if ev.kind == "waypoint":
            i = min(max(round(float((ev.start - s.origin) / s.rate.frame_s)), 0), n - 1)  # the item's own frames
            x, y, ww, hh = wins[i]
            path.append({"t": float(ev.start), "x": x / src_w, "y": y / src_h, "w": ww / src_w, "h": hh / src_h})
    return {
        "source": {"w": src_w, "h": src_h},
        "output": {"w": out_w, "h": out_h},
        "used_min": round(share[k], 6),
        "used_at": mediatime.text(s.rate.time_of(k) + s.origin),
        "window_min_px": {"w": round(w, 2), "h": round(h, 2)},
        "needed_scale": round(max(out_w / w, out_h / h), 4),
        "needed_source_height": math.ceil(src_h * max(out_w / w, out_h / h)),
        "path": path,
    }


# --- ffmpeg ---------------------------------------------------------------------------------------------------------------


def _knots(values: list[float], tol: float) -> list[tuple[int, float]]:
    """Few `(frame, value)` points a straight line through which stays within `tol` of every value (Ramer, Douglas and
    Peucker), so a path of seconds is a short expression and not a number per frame."""
    if len(values) <= 2:
        return list(enumerate(values))
    keep = {0, len(values) - 1}
    stack = [(0, len(values) - 1)]
    while stack:
        a, b = stack.pop()
        worst, at = 0.0, -1
        for i in range(a + 1, b):
            err = abs(values[i] - (values[a] + (values[b] - values[a]) * (i - a) / (b - a)))
            if err > worst:
                worst, at = err, i
        if worst > tol:
            keep.add(at)
            stack += [(a, at), (at, b)]
    return [(i, values[i]) for i in sorted(keep)]


def _tree(knots: list[tuple[int, float]], var: str = "on") -> str:
    """The piecewise-linear line through `knots` as an ffmpeg expression in `var`, a balanced `if` tree (depth log n)."""
    if len(knots) == 1:
        return f"{knots[0][1]:.4f}"

    def build(lo: int, hi: int) -> str:  # segments lo..hi-1 of the knots
        if hi - lo == 1:
            (n0, v0), (n1, v1) = knots[lo], knots[hi]
            return f"{v0:.4f}+{(v1 - v0) / (n1 - n0):.6f}*({var}-{n0})"
        mid = (lo + hi) // 2
        return f"if(lt({var},{knots[mid][0]}),{build(lo, mid)},{build(mid, hi)})"

    return f"({build(0, len(knots) - 1)})"


def prescale(wins: list[tuple[float, float, float, float]], src_w: int, src_h: int, out_w: int) -> float:
    """How much to enlarge the source before cropping so that half a pixel of `zoompan`'s whole-pixel crop is at most a
    third of an output pixel: 1 whenever the smallest window has more than 1.5 pixels for each output pixel, as a 4K still
    shown at 720p does. Held to 8192 pixels across."""
    w_min = min(w for _, _, w, _ in wins)
    return max(1.0, min(1.5 * out_w / w_min, 8192 / src_w))


def video_filters(s: Schedule, src_w: int, src_h: int, out_w: int, out_h: int) -> list[str]:
    """Filters that take a `src_w` x `src_h` picture (a cut's, shaped to its display, in the schedule's frame count from
    the cut's first frame) to the window's view at `out_w` x `out_h`: an enlargement if the move is deep and the file small,
    then `zoompan` with the path as expressions of the frame number. Frames before the item hold its first window and
    after it its last."""
    wins = windows(s, src_w, src_h, out_w, out_h)
    if not wins:
        return []
    f = prescale(wins, src_w, src_h, out_w)
    lead = round(float(s.origin * s.rate.fps))  # the item's first frame in the cut
    # The working picture: the source, enlarged if the move is deep and the file small.
    enlarge = f > 1.0001
    work_w = int(src_w * f / 2) * 2 if enlarge else src_w
    work_h = int(src_h * f / 2) * 2 if enlarge else src_h
    fx, fy = work_w / src_w, work_h / src_h
    steps = [f"scale=w=trunc({src_w}*{f:.6f}/2)*2:h=trunc({src_h}*{f:.6f}/2)*2:flags=lanczos"] if enlarge else []
    # `zoompan` takes a window of iw/zoom by ih/zoom: the picture's own shape. The window is the output's shape, so the
    # picture is first given that shape with black bars. The window never reaches them (it is kept inside the source), and
    # a 4:3 tape into 16:9 is then not stretched.
    aspect = out_w / out_h
    if work_w / work_h < aspect:
        pad_w, pad_h = math.ceil(work_h * aspect / 2) * 2, work_h
    else:
        pad_w, pad_h = work_w, math.ceil(work_w / aspect / 2) * 2
    px, py = (pad_w - work_w) // 2, (pad_h - work_h) // 2
    if (pad_w, pad_h) != (work_w, work_h):
        steps.append(f"pad=w={pad_w}:h={pad_h}:x={px}:y={py}:color=black")
    tol = 0.02 * (min(w for _, _, w, _ in wins) / out_w) * f  # a fiftieth of an output pixel, in working pixels
    rolls = s.curves["roll"]
    tilt = math.radians(max(map(abs, rolls), default=0.0))
    # A tilted picture needs more picture than it shows: the window is taken larger by what the turn sweeps out of the
    # corners, turned, and cut back to the output's size (turning an output-sized picture would leave black corners).
    rr = math.cos(tilt) + math.sin(tilt) * min(max(aspect, 1 / aspect), _TILT_ASPECT) if tilt > 1e-6 else 1.0
    big_w, big_h = (math.ceil(out_w * rr / 2) * 2, math.ceil(out_h * rr / 2) * 2) if rr > 1.0 else (out_w, out_h)
    big: list[tuple[float, float, float, float]] = []
    for x0, y0, w0, h0 in wins:
        wb, hb = min(w0 * rr, float(src_w)), min(h0 * rr, float(src_h))
        big.append(
            (min(max(x0 + w0 / 2 - wb / 2, 0.0), src_w - wb), min(max(y0 + h0 / 2 - hb / 2, 0.0), src_h - hb), wb, hb)
        )
    zoom_of = [pad_w / (w[2] * fx) for w in big]
    xs = [w[0] * fx + px for w in big]
    ys = [w[1] * fy + py for w in big]
    ztol = 1e-4
    for _ in range(24):
        parts = {"x": _knots(xs, tol), "y": _knots(ys, tol), "z": _knots(zoom_of, ztol)}
        exprs = {k: _tree([(i + lead, v) for i, v in kn]) for k, kn in parts.items()}
        if sum(len(e) for e in exprs.values()) <= _MAX_EXPRESSION:
            break
        tol *= 2
        ztol *= 2
    else:
        raise ValueError("the camera's path is too long to write as a filter; shorten the item or smooth the shake")
    # Before the item the path holds its first window; after it, its last.
    first, last = lead, lead + len(wins) - 1

    def held(e: str, a: float, b: float) -> str:
        return f"if(lt(on,{first}),{a:.4f},if(gt(on,{last}),{b:.4f},{e}))"

    x = held(exprs["x"], xs[0], xs[-1])
    y = held(exprs["y"], ys[0], ys[-1])
    z = held(exprs["z"], zoom_of[0], zoom_of[-1])
    fps = f"{s.rate.fps.numerator}/{s.rate.fps.denominator}"
    out = [*steps, f"zoompan=z='{z}':x='{x}':y='{y}':d=1:s={big_w}x{big_h}:fps={fps}"]
    if any(abs(r) > 1e-4 for r in rolls):
        # A tilt about the middle of the output, in radians (ffmpeg turns clockwise for a positive angle). The picture was
        # given room for it in the schedule's zoom, so no corner shows.
        rtol, angle = 1e-4, "0"
        for _ in range(24):
            knots = _knots([math.radians(r) for r in rolls], rtol)
            angle = _tree([(i + lead, v) for i, v in knots], "n")
            if len(angle) <= _MAX_EXPRESSION // 5:
                break
            rtol *= 2
        else:
            raise ValueError("the camera's tilt is too long to write as a filter; shorten the item or smooth the shake")
        out.append(
            f"rotate=a='if(lt(n,{first}),{math.radians(rolls[0]):.6f},if(gt(n,{last}),{math.radians(rolls[-1]):.6f},{angle}))':ow=iw:oh=ih:c=black"
        )
    if (big_w, big_h) != (out_w, out_h):
        out.append(f"crop=w={out_w}:h={out_h}")  # the middle of the turned picture
    return out


def has_sound(s: Schedule) -> bool:
    """A camera has no sound of its own."""
    return False


def describe() -> dict[str, Any]:
    return {
        "name": NAME,
        "version": VERSION,
        "stage": STAGE,
        "kinds": ["waypoint", "move", "shake", "motion"],
        "schema": [f.to_json() for f in CameraParams.schema()],
    }
