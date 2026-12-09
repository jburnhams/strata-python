"""Focus pull: a shot starts to breathe, each swing deeper than the last, and goes far out of focus into a cut; the next
one comes into focus the same way backwards, swinging through sharp to the other side of focus before it settles. Two effects of one kind, placed on either side of a
cut (`side="out"` on the tail of the first shot, `side="in"` on the head of the second). Where both ask for a `blend`,
`render` also turns the first shot's wash of colour into the second's while both are blurred flat (see `blend`), so the
cut cannot be seen. The edit's length does not change: each side holds its peak for half the blend.

Why it is built as it is (spike of 2026-12-08, then a run on real tape the same day):

- **The curve is the effect.** `schedule` computes the blur radius of every frame (`curves["sigma"]`) from the settings;
  the picture reads it through `sendcmd` driving `gblur` frame by frame (exact and deterministic), and the sound reads
  the same numbers (a low-pass that closes as the picture softens and opens as it sharpens). An editor draws the curve
  as the transition's shape.
- **A breath is a damped swing of the focus, and blur is its size.** A lens that overshoots is as soft on the far side
  as it was on the near side, so the curve is the absolute value of the swing (`hunt` is how deep it goes, `tau` how
  fast it dies, `period` one full cycle). The picture grows and shrinks with it (`zoom`), as a real lens changes its
  field of view as it focuses.
- **Zoom first, then blur**, so that at depth the capture's black edges are already cropped away and do not smear in
  as a dark frame. The zoom is `perspective`, which moves by fractions of a pixel; `scale` and `crop` step by two.
- **ffmpeg's `gblur` is a Gaussian, not a lens disc**, and has no bloom: a bokeh renderer is a later, GPU-side option
  if real footage shows it is needed.
"""

from __future__ import annotations

import dataclasses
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
VERSION = 2  # 2: deeper slower breath through to the far side of focus, a hold and blend at the cut


@dataclass(frozen=True, kw_only=True)
class FocusParams(Params):
    side: str = param(
        "out",
        "Side of the cut",
        choices=("out", "in"),
        help="out: defocus into the end of the span; in: breathe into focus from its start",
        group="Shape",
    )
    peak_sigma: float = param(90.0, "Blur at the cut", min=1, max=250, step=1, unit="px", group="Shape")
    lead: float = param(
        3.0,
        "Breathing before",
        min=0,
        max=12,
        step=0.1,
        unit="s",
        help="Side out: the breath played backwards into the cut, swings growing; 0 for one plain defocus",
        group="Shape",
    )
    ramp: float = param(
        1.2,
        "Defocus length",
        min=0.04,
        max=5,
        step=0.05,
        unit="s",
        help="Side out with no breathing before: how long the blur takes to build up",
        group="Shape",
    )
    ramp_curve: str = param("smooth", "Defocus curve", choices=("smooth", "linear", "ease_in"), group="Shape")
    blend: float = param(
        1.0,
        "Blend across the cut",
        min=0,
        max=4,
        step=0.1,
        unit="s",
        help="One shot's blurred colours turn into the next's; half each side of the cut. 0 for a plain cut",
        group="Shape",
    )
    tau: float = param(
        0.9,
        "Breath settles in",
        min=0.05,
        max=5,
        step=0.05,
        unit="s",
        help="Time constant of the decay (side in)",
        group="Breath",
    )
    period: float = param(1.5, "Breath period", min=0.05, max=5, step=0.05, unit="s", group="Breath")
    hunt: float = param(
        0.9,
        "Breath depth",
        min=0,
        max=1,
        step=0.05,
        help="0 is a plain refocus; 1 swings as far past sharp as it started",
        group="Breath",
    )
    settle_below: float = param(
        1.0,
        "Sharp below",
        min=0,
        max=10,
        step=0.05,
        unit="px",
        help="The breath ends once its swings stay under this",
        group="Breath",
    )
    zoom: float = param(
        0.12, "Lens breathing", min=0, max=0.4, step=0.01, help="Share the picture grows at peak blur", group="Breath"
    )
    adapt: bool = param(
        True,
        "Fit the shots",
        help="Blur only as deep and as long as the two shots' difference needs; unmeasured, the full pull",
        group="Fit",
    )
    difference: float = param(
        -1.0,
        "Difference of the shots",
        min=-1,
        max=1,
        step=0.05,
        help="0 (alike) to 1 (nothing in common); `render` measures it at a cut and sets it on both halves; -1 unmeasured",
        group="Fit",
    )
    min_depth: float = param(
        0.3, "Least depth", min=0, max=1, step=0.05, help="Share of the blur kept for shots that are alike", group="Fit"
    )
    min_length: float = param(
        0.35,
        "Least length",
        min=0,
        max=1,
        step=0.05,
        help="Share of the lead, blend and breath kept when alike",
        group="Fit",
    )
    lowpass: bool = param(True, "Soften the sound", help="A low-pass on the audio that follows the blur", group="Sound")
    lowpass_hz: float = param(700.0, "Sound at peak blur", min=100, max=15000, step=50, unit="Hz", group="Sound")


def _effective(p: FocusParams) -> FocusParams:
    """The settings the shots' difference asks for: blur, lead, blend and breath scaled down together for shots that are alike
    (never below `min_depth` and `min_length`), so what is left is enough to hide the colours meeting; both halves of a pair
    have the same difference, so the blur at the cut is the same on both sides."""
    if not p.adapt or p.difference < 0:
        return p
    depth = p.min_depth + (1 - p.min_depth) * p.difference
    length = p.min_length + (1 - p.min_length) * p.difference
    return dataclasses.replace(
        p,
        peak_sigma=max(1.0, p.peak_sigma * depth),
        lead=p.lead * length,
        ramp=max(0.04, p.ramp * length),
        tau=max(0.05, p.tau * length),
        blend=min(p.blend, max(0.5, p.blend * length)) if p.blend else 0.0,
        zoom=p.zoom * depth,
    )


def _of(s: Schedule) -> FocusParams:
    """A schedule's settings, with the difference applied."""
    return _effective(FocusParams.from_json(s.params))


def _ramp(p: FocusParams, x: float) -> float:
    x = min(1.0, max(0.0, x))
    return {"smooth": x * x * (3 - 2 * x), "linear": x, "ease_in": x * x}[p.ramp_curve]


#: Seconds over which the first swing before a cut comes up from nothing, so it does not start with a jump.
_FADE = 0.5


def _ease(x: float) -> float:
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


def _hold(p: FocusParams, duration: Fraction, rate: mediatime.Rate) -> Fraction:
    """The time at peak blur next to the cut: half the blend, in whole frames, never more than half the span."""
    frames = min(round(mediatime.rational(p.blend) / 2 * rate.fps), len(rate_frames(duration, rate)) // 2)
    return rate.time_of(frames)


def _reach(p: FocusParams, duration: Fraction, rate: mediatime.Rate) -> Fraction:
    """How long before the end the way out is at its peak: the hold, or with none the last frame itself."""
    hold = _hold(p, duration, rate)
    return max(hold, rate.frame_s) if p.side == "out" else hold


def _envelope(p: FocusParams, u: float) -> float:
    """How much of the breath is left `u` seconds into it: exponential, so each swing is smaller than the last."""
    return math.exp(-u / p.tau)


def _length(p: FocusParams) -> float:
    """When the breath is over: its envelope is under `settle_below` pixels of blur."""
    return p.tau * math.log(p.peak_sigma / max(p.settle_below, 0.05))


def _shape(p: FocusParams, t: float, duration: float, hold: float) -> tuple[float, float]:
    """The blur radius and the zoom's share of its most (0 to 1) at `t` seconds into the span."""
    if p.side == "out" and p.lead > 0:
        # the mirror of the way in: `u` runs back from the hold, and the first swing fades up from nothing
        u = duration - hold - t
        if u <= 0:
            return p.peak_sigma, 1.0
        start = min(p.lead, duration - hold)
        if u >= start:
            return 0.0, 0.0
        env = _envelope(p, u) * _ease((start - u) / min(_FADE, start))
        cos = math.cos(2 * math.pi * u / p.period)
        sigma = p.peak_sigma * env * abs((1 - p.hunt) + p.hunt * cos)
        return sigma, env * ((1 - p.hunt) + p.hunt * (1 + cos) / 2)
    if p.side == "out":
        peak = duration - hold
        start = max(0.0, peak - p.ramp)
        if t < start:
            return 0.0, 0.0
        # the last frame of the ramp is the peak itself, not one frame short of it
        x = _ramp(p, (t - start) / (peak - start)) if peak > start else 1.0
        return p.peak_sigma * x, x
    u = t - hold
    if u <= 0:
        return p.peak_sigma, 1.0
    if u >= _length(p):
        return 0.0, 0.0
    env = _envelope(p, u)
    cos = math.cos(2 * math.pi * u / p.period)
    sigma = p.peak_sigma * env * abs((1 - p.hunt) + p.hunt * cos)
    return sigma, env * ((1 - p.hunt) + p.hunt * (1 + cos) / 2)


def schedule(params: FocusParams, seed: int, duration: Fraction, rate: mediatime.Rate) -> Schedule:
    """The blur at every frame of `[0, duration)` and the events that describe it. `seed` is unused (a focus pull has no
    randomness) and kept so every effect has the same call."""
    d = float(duration)
    raw, params = params, _effective(params)
    n = len(rate_frames(duration, rate))
    hold = _hold(params, duration, rate)
    reach = _reach(params, duration, rate)
    shape = [_shape(params, float(rate.time_of(k)), d, float(reach)) for k in range(n)]
    sigma = [round(s, 3) for s, _ in shape]
    scale = [round(1 + params.zoom * z, 5) for _, z in shape]
    events: list[Event] = []
    if params.side == "out":
        first = next((k for k, s in enumerate(sigma) if s > 0), None)
        if first is not None and params.lead > 0:
            events.append(
                Event("breath_out", rate.time_of(first), duration - hold, 1.0,
                      {"tau": params.tau, "period": params.period, "hunt": params.hunt})
            )  # fmt: skip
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
        if hold:
            events.append(Event("blend", duration - hold, duration, 1.0, {}))
        events.append(Event("cut", duration, duration, 1.0, {}))
    else:
        events.append(Event("cut", Fraction(0), Fraction(0), 1.0, {}))
        if hold:
            events.append(Event("blend", Fraction(0), hold, 1.0, {}))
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
    return Schedule(NAME, VERSION, seed, rate, duration, raw.to_json(), tuple(events), {"sigma": sigma, "scale": scale})


def rate_frames(duration: Fraction, rate: mediatime.Rate) -> range:
    """The frames that start inside `[0, duration)`."""
    return mediatime.Span(Fraction(0), duration).frames(rate)


def _tag(s: Schedule, workdir: str, ext: str) -> str:
    """A name for this use of the effect in the graph and on disk: the schedule's hash and a number that makes it
    unique in the working folder. Two cuts with the same focus settings and length have the same schedule, and
    `sendcmd` hands a command to the first filter of that name, so each use needs a name of its own."""
    h = hashlib.sha256(json.dumps(s.to_json(), sort_keys=True).encode()).hexdigest()[:8]
    n = 0
    while os.path.exists(os.path.join(workdir, f"focus-{h}-{n}{ext}")):
        n += 1
    return f"{h}x{n}"


def _commands(s: Schedule, commands: list[str], value: Callable[[float], str]) -> str:
    """sendcmd lines, one per frame where the value changes, at the frame's own time in the stream. Each of `commands`
    (a filter, its option) is set to the value, and the last line puts every one back to the sharp value at the span's
    end: a filter keeps its last setting, so an effect on part of a cut must not leave the rest of it blurred."""
    lines: list[str] = []
    last: str | None = None
    for k, sigma in enumerate(s.curves["sigma"]):
        v = value(sigma)
        if v != last:
            lines.append(f"{float(s.origin + s.rate.time_of(k)):.6f} " + ", ".join(f"{c} {v}" for c in commands) + ";")
            last = v
    sharp = value(0.0)
    if last != sharp:
        lines.append(f"{float(s.origin + s.duration):.6f} " + ", ".join(f"{c} {sharp}" for c in commands) + ";")
    return "\n".join(lines) + "\n"


def video_filters(s: Schedule, width: int, height: int, workdir: str) -> list[str]:
    """Filters for `s`: the lens zoom, then `gblur` driven frame by frame from a command file written into `workdir`.
    Frames before the effect and after the refocus pass through unchanged."""
    p = _of(s)
    tag = _tag(s, workdir, ".cmd")
    path = os.path.join(workdir, f"focus-{tag.replace('x', '-')}.cmd")
    name = f"gblur@fx{tag}"
    with open(path, "w") as f:
        # `gblur=sigma=0` copies 0 into sigmaV when it is configured and a later `sigma` command does not change it,
        # so both are driven: the blur is the same in both directions.
        f.write(_commands(s, [f"{name} sigma", f"{name} sigmaV"], _sigma_text))
    out: list[str] = []
    if p.zoom > 0:
        out.append(_zoom(s, p))
    return [*out, f"sendcmd=f={_quote(path)}", f"{name}=sigma=0:sigmaV=0"]


def _zoom(s: Schedule, p: FocusParams) -> str:
    """`perspective` taking an ever smaller window of the middle: the same shape as `_shape`'s zoom, written for
    ffmpeg. It is enabled only for the span."""
    a, d = float(s.origin), float(s.duration)
    hold = float(_reach(p, s.duration, s.rate))
    # `on` is the number of this frame among all the filter has been given (enabled or not), counted from 1
    t = f"((on-1)/{float(s.rate.fps):.6f}-{a:.6f})"
    if p.side == "out" and p.lead > 0:
        peak = d - hold
        start = min(p.lead, peak)
        u = f"({peak:.6f}-{t})"
        swing = f"({1 - p.hunt:.6f}+{p.hunt:.6f}*(1+cos(2*PI*{u}/{p.period}))/2)"
        fade = f"clip(({start:.6f}-{u})/{max(min(_FADE, start), 1e-6):.6f},0,1)"
        z = f"if(lte({u},0),1,exp(-{u}/{p.tau})*{swing}*{fade}*{fade}*(3-2*{fade}))"
    elif p.side == "out":
        peak = d - hold
        start = max(0.0, peak - p.ramp)
        x = f"clip(({t}-{start:.6f})/{max(peak - start, 1e-6):.6f},0,1)"
        z = {"smooth": f"{x}*{x}*(3-2*{x})", "linear": x, "ease_in": f"{x}*{x}"}[p.ramp_curve]
    else:
        u = f"max(0,{t}-{hold:.6f})"
        swing = f"({1 - p.hunt:.6f}+{p.hunt:.6f}*(1+cos(2*PI*{u}/{p.period}))/2)"
        z = f"if(lte({t},{hold:.6f}),1,if(lt({u},{_length(p):.6f}),exp(-{u}/{p.tau})*{swing},0))"
    edge = f"(1-1/(1+{p.zoom}*{z}))/2"  # the share of each side left out
    near, far = f"{edge}", f"(1-{edge})"
    gate = f"between(t,{a:.6f},{a + d - 0.000001:.6f})"
    return (
        f"perspective=x0='W*{near}':y0='H*{near}':x1='W*{far}':y1='H*{near}':x2='W*{near}':y2='H*{far}'"
        f":x3='W*{far}':y3='H*{far}':eval=frame:enable='{gate}'"
    )


def audio_filters(s: Schedule, workdir: str) -> list[str]:
    """A low-pass on the cut's own sound that closes as the picture softens, from the same curve."""
    p = _of(s)
    if not p.lowpass:
        return []
    tag = _tag(s, workdir, ".acmd")
    path = os.path.join(workdir, f"focus-{tag.replace('x', '-')}.acmd")
    with open(path, "w") as f:
        f.write(_commands(s, [f"lowpass@fx{tag} frequency"], lambda sg: _cutoff(p, sg)))
    return [f"asendcmd=f={_quote(path)}", f"lowpass@fx{tag}=f=20000"]


def _sigma_text(sigma: float) -> str:
    return f"{sigma:.3f}"


def _cutoff(p: FocusParams, sigma: float) -> str:
    """The low-pass frequency for a blur: 20 kHz when sharp, `lowpass_hz` at the peak, on a log scale between."""
    return f"{20000 * (p.lowpass_hz / 20000) ** min(1.0, sigma / p.peak_sigma):.1f}"


def _quote(path: str) -> str:
    """A path inside a filter option. Normally single-quoted, with a drive letter's colon escaped for Windows. A quote
    cannot be inside quotes, so a path with one is written unquoted with each special character escaped for both
    parsers (the graph's, then the option's: three backslashes), which ffmpeg reads back as the path."""
    path = path.replace("\\", "/")
    if "'" not in path:
        return "'" + path.replace(":", "\\:") + "'"
    return "".join("\\\\\\" + c if c in "':,;[]=" else c for c in path)


def describe() -> dict[str, Any]:
    return {
        "name": NAME,
        "version": VERSION,
        "kinds": ["breath_out", "defocus", "blend", "cut", "breath", "refocus"],
        "schema": [f.to_json() for f in FocusParams.schema()],
    }
