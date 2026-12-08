"""Focus pull: a shot goes out of focus into a cut, and the next one comes into focus with a breath, hunting through
sharp and soft before it settles. Two effects of one kind, placed on either side of a cut (`side="out"` on the tail of
the first shot, `side="in"` on the head of the second): the cut stays a hard cut at peak blur, so it needs no overlap and
works on `render`'s butt-joined cuts.

Why it is built as it is (spike of 2026-12-08):

- **The curve is the effect.** `schedule` computes the blur radius of every frame (`curves["sigma"]`) from the settings;
  the picture reads it through `sendcmd` driving `gblur` frame by frame (exact and deterministic), and the sound reads
  the same numbers (a low-pass that closes as the picture softens and opens as it sharpens). An editor draws the curve
  as the transition's shape.
- **A breath is a damped oscillation of the blur through near-focus** (`hunt` is how deep it swings, `tau` how fast it
  dies, `period` how fast it goes), with a little zoom, as a real lens changes its field of view as it focuses.
- **ffmpeg's `gblur` is a Gaussian, not a lens disc**, and has no bloom: a bokeh renderer is a later, GPU-side option
  if real footage shows it is needed.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from strata_python import mediatime
from strata_python.effects.params import Params, param
from strata_python.effects.schedule import Event, Schedule

NAME = "focus"
VERSION = 1


@dataclass(frozen=True)
class FocusParams(Params):
    side: str = param(
        "out",
        "Side of the cut",
        choices=("out", "in"),
        help="out: defocus into the end of the span; in: breathe into focus from its start",
        group="Shape",
    )
    peak_sigma: float = param(22.0, "Blur at the cut", min=1, max=120, step=1, unit="px", group="Shape")
    ramp: float = param(
        0.6,
        "Defocus length",
        min=0.04,
        max=5,
        step=0.05,
        unit="s",
        help="How long the blur takes to build up (side out)",
        group="Shape",
    )
    ramp_curve: str = param("smooth", "Defocus curve", choices=("smooth", "linear", "ease_in"), group="Shape")
    tau: float = param(
        0.5,
        "Breath settles in",
        min=0.05,
        max=5,
        step=0.05,
        unit="s",
        help="Time constant of the decay (side in)",
        group="Breath",
    )
    period: float = param(0.45, "Breath period", min=0.05, max=3, step=0.05, unit="s", group="Breath")
    hunt: float = param(
        0.45,
        "Breath depth",
        min=0,
        max=1,
        step=0.05,
        help="0 is a plain refocus; 1 swings fully through sharp",
        group="Breath",
    )
    settle_below: float = param(
        0.25,
        "Sharp below",
        min=0,
        max=3,
        step=0.05,
        unit="px",
        help="The refocus is called when the blur falls under this",
        group="Breath",
    )
    zoom: float = param(
        0.02, "Lens breathing", min=0, max=0.15, step=0.005, help="Share the picture grows at peak blur", group="Breath"
    )
    lowpass: bool = param(True, "Soften the sound", help="A low-pass on the audio that follows the blur", group="Sound")
    lowpass_hz: float = param(700.0, "Sound at peak blur", min=100, max=15000, step=50, unit="Hz", group="Sound")


def _ramp(p: FocusParams, x: float) -> float:
    x = min(1.0, max(0.0, x))
    return {"smooth": x * x * (3 - 2 * x), "linear": x, "ease_in": x * x}[p.ramp_curve]


def _sigma(p: FocusParams, t: float, duration: float) -> float:
    """The blur radius at `t` seconds into the span; 0 where the picture is sharp."""
    if p.side == "out":
        start = max(0.0, duration - p.ramp)
        return p.peak_sigma * _ramp(p, (t - start) / (duration - start)) if t >= start and duration > start else 0.0
    s = p.peak_sigma * math.exp(-t / p.tau) * ((1 - p.hunt) + p.hunt * math.cos(2 * math.pi * t / p.period))
    return s if s > p.settle_below else 0.0


def schedule(params: FocusParams, seed: int, duration: Fraction, rate: mediatime.Rate) -> Schedule:
    """The blur at every frame of `[0, duration)` and the events that describe it. `seed` is unused (a focus pull has no
    randomness) and kept so every effect has the same call."""
    d = float(duration)
    n = len(rate_frames(duration, rate))
    sigma = [round(_sigma(params, float(rate.time_of(k)), d), 3) for k in range(n)]
    scale = [round(1 + params.zoom * s / params.peak_sigma, 5) for s in sigma]
    events: list[Event] = []
    if params.side == "out":
        first = next((k for k, s in enumerate(sigma) if s > 0), None)
        if first is not None:
            events.append(
                Event(
                    "defocus",
                    rate.time_of(first),
                    duration,
                    1.0,
                    {"peak_sigma": params.peak_sigma, "curve": params.ramp_curve},
                )
            )
        events.append(Event("cut", duration, duration, 1.0, {}))
    else:
        events.append(Event("cut", Fraction(0), Fraction(0), 1.0, {}))
        # The refocus is the frame after the last one that is still soft (a breath swings through sharp on its way, so the
        # first sharp frame is not it); if the span ends before the breath does, the span's end.
        last = max((k for k, s in enumerate(sigma) if s > 0), default=-1)
        gone = last + 1 if last + 1 < len(sigma) else None
        end = rate.time_of(gone) if gone is not None else duration
        events.append(
            Event("breath", Fraction(0), end, 1.0, {"tau": params.tau, "period": params.period, "hunt": params.hunt})
        )
        if gone is not None:
            events.append(Event("refocus", end, end, 1.0, {}))
    return Schedule(
        NAME, VERSION, seed, rate, duration, params.to_json(), tuple(events), {"sigma": sigma, "scale": scale}
    )


def rate_frames(duration: Fraction, rate: mediatime.Rate) -> range:
    """The frames that start inside `[0, duration)`."""
    return mediatime.Span(Fraction(0), duration).frames(rate)


def _tag(s: Schedule) -> str:
    return hashlib.sha256(json.dumps(s.to_json(), sort_keys=True).encode()).hexdigest()[:8]


def _commands(s: Schedule, command: str, value: Callable[[float], str]) -> str:
    """sendcmd lines, one per frame where the value changes, at the frame's own time in the stream."""
    lines: list[str] = []
    last: str | None = None
    for k, sigma in enumerate(s.curves["sigma"]):
        v = value(sigma)
        if v != last:
            lines.append(f"{float(s.origin + s.rate.time_of(k)):.6f} {command} {v};")
            last = v
    return "\n".join(lines) + "\n"


def video_filters(s: Schedule, width: int, height: int, workdir: str) -> list[str]:
    """Filters for `s`: `gblur` driven frame by frame from a command file written into `workdir`, and the lens zoom.
    Frames before the effect and after the refocus pass through unchanged."""
    p = FocusParams.from_json(s.params)
    tag = _tag(s)
    path = os.path.join(workdir, f"focus-{tag}.cmd")
    with open(path, "w") as f:
        f.write(_commands(s, f"gblur@fx{tag} sigma", _sigma_text))
    out = [f"sendcmd=f={_quote(path)}", f"gblur@fx{tag}=sigma=0"]
    if p.zoom > 0:
        a, b = float(s.origin), float(s.origin + s.duration)
        t = f"(t-{a:.6f})"
        if p.side == "out":
            start = max(0.0, (b - a) - p.ramp)
            x = f"clip(({t}-{start:.6f})/{(b - a) - start:.6f},0,1)"
            z = {"smooth": f"{x}*{x}*(3-2*{x})", "linear": x, "ease_in": f"{x}*{x}"}[p.ramp_curve]
        else:
            z = f"exp(-{t}/{p.tau})*({1 - p.hunt}+{p.hunt}*cos(2*PI*{t}/{p.period}))"
        grow = f"(1+{p.zoom}*if(between(t,{a:.6f},{b:.6f}),{z},0))"
        out += [
            f"scale=w='trunc(iw*{grow}/2)*2':h='trunc(ih*{grow}/2)*2':eval=frame",
            f"crop=w={width}:h={height}",
            "setsar=1",
        ]
    return out


def audio_filters(s: Schedule, workdir: str) -> list[str]:
    """A low-pass on the cut's own sound that closes as the picture softens, from the same curve."""
    p = FocusParams.from_json(s.params)
    if not p.lowpass:
        return []
    tag = _tag(s)
    path = os.path.join(workdir, f"focus-{tag}.acmd")
    with open(path, "w") as f:
        f.write(_commands(s, f"lowpass@fx{tag} frequency", lambda sg: _cutoff(p, sg)))
    return [f"asendcmd=f={_quote(path)}", f"lowpass@fx{tag}=f=20000"]


def _sigma_text(sigma: float) -> str:
    return f"{sigma:.3f}"


def _cutoff(p: FocusParams, sigma: float) -> str:
    """The low-pass frequency for a blur: 20 kHz when sharp, `lowpass_hz` at the peak, on a log scale between."""
    return f"{20000 * (p.lowpass_hz / 20000) ** min(1.0, sigma / p.peak_sigma):.1f}"


def _quote(path: str) -> str:
    """A path inside a filter option: single-quoted, with a drive letter's colon escaped for Windows."""
    if "'" in path:
        raise ValueError(f"a path with a single quote cannot go in a filter graph: {path}")
    return "'" + path.replace("\\", "/").replace(":", "\\:") + "'"


def describe() -> dict[str, Any]:
    return {
        "name": NAME,
        "version": VERSION,
        "kinds": ["defocus", "cut", "breath", "refocus"],
        "schema": [f.to_json() for f in FocusParams.schema()],
    }
