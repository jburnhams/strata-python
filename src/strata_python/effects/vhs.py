"""VHS damage: sync-loss rolls, tearing bands, bursts of static and dropout streaks, with a constant tape softness,
colour bleed, noise and head-switching band under them, and the sound of a tape having a bad moment.

Why it is built as it is (the spike of 2026-12-08, in DEVLOG.md):

- **Events first.** `schedule` places the events from the settings and a seed; `video_filters` and `audio_wav` only read
  them. Nothing random happens at render time, so the same settings, seed and ffmpeg build give the same bytes.
- **Native planes, one filter per event, each gated by its own time window.** The geometry (`geq` on `lum`, `cb`, `cr`)
  never leaves YUV, so a frame outside every event is bit-identical to the input (an RGB round trip changed every frame
  by a level or two) and a clip with a few events costs a few `geq` frames, not a whole `geq` pass (35 against 208 ms a
  frame at 720x576). The constant wear (the `Tape` settings) is the exception: it touches every frame of the span, on purpose.
- **Fractions of the picture.** `geq` gives `W` and `H` as each plane's own size, so every expression is written in
  fractions and a chroma plane moves with the luma. Sizes the settings give in pixels or lines are at the picture's own
  size and scaled when the graph is built.
- **Static is `noise` with an explicit seed per event**, so its grain is the event's and not ffmpeg's default.
"""

from __future__ import annotations

import array
import math
import random
import wave
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from strata_python import mediatime
from strata_python.effects.params import Params, param
from strata_python.effects.schedule import Event, Schedule

NAME = "vhs"
VERSION = 1
KINDS = ("roll", "tear", "static", "dropout")


@dataclass(frozen=True)
class VhsParams(Params):
    ordered = (
        ("roll_min", "roll_max"), ("tear_min", "tear_max"), ("static_min", "static_max"), ("dropout_min", "dropout_max"),
        ("tear_height_min", "tear_height_max"), ("tear_shift_min", "tear_shift_max"),
        ("static_level_min", "static_level_max"),
    )  # fmt: skip

    # --- when
    rate: float = param(
        0.8,
        "Events a second",
        min=0,
        max=10,
        step=0.05,
        unit="/s",
        help="Mean events per second; 0 for none",
        group="When",
    )
    margin: float = param(
        0.3,
        "Quiet at the ends",
        min=0,
        max=10,
        step=0.1,
        unit="s",
        help="No event starts this close to the span's start or end",
        group="When",
    )
    cluster: float = param(
        0.2,
        "Bursts",
        min=0,
        max=0.95,
        step=0.05,
        help="Chance an event follows the last at once, as glitches do",
        group="When",
    )
    roll_weight: float = param(
        1.0,
        "Roll share",
        min=0,
        max=1.5,
        step=0.05,
        help="Relative chance of a sync-loss roll (0 turns rolls off)",
        group="When",
    )
    tear_weight: float = param(
        1.5, "Tear share", min=0, max=1.5, step=0.05, help="Relative chance of a tearing band", group="When"
    )
    static_weight: float = param(
        1.2, "Static share", min=0, max=1.5, step=0.05, help="Relative chance of a burst of static", group="When"
    )
    dropout_weight: float = param(
        0.8, "Dropout share", min=0, max=1.5, step=0.05, help="Relative chance of white dropout streaks", group="When"
    )
    # --- sync-loss roll
    roll_min: float = param(0.5, "Roll shortest", min=0.08, max=5, step=0.05, unit="s", group="Roll")
    roll_max: float = param(0.9, "Roll longest", min=0.08, max=5, step=0.05, unit="s", group="Roll")
    roll_wraps: int = param(
        1,
        "Roll wraps",
        min=1,
        max=6,
        help="Whole times the picture scrolls round; the roll ends back in place",
        group="Roll",
    )
    roll_direction: str = param("random", "Roll direction", choices=("up", "down", "random"), group="Roll")
    roll_bar: float = param(
        14.0,
        "Roll black bar",
        min=0,
        max=120,
        step=1,
        unit="lines",
        help="The dark blanking bar where the picture wraps",
        group="Roll",
    )
    # --- tear
    tear_min: float = param(0.2, "Tear shortest", min=0.04, max=5, step=0.02, unit="s", group="Tear")
    tear_max: float = param(0.5, "Tear longest", min=0.04, max=5, step=0.02, unit="s", group="Tear")
    tear_height_min: float = param(14.0, "Tear band least", min=1, max=400, step=1, unit="lines", group="Tear")
    tear_height_max: float = param(60.0, "Tear band most", min=1, max=400, step=1, unit="lines", group="Tear")
    tear_shift_min: float = param(30.0, "Tear shift least", min=0, max=400, step=1, unit="px", group="Tear")
    tear_shift_max: float = param(110.0, "Tear shift most", min=0, max=400, step=1, unit="px", group="Tear")
    tear_wobble: float = param(
        0.4, "Tear wobble", min=0, max=1, step=0.05, help="How much the shift varies line to line", group="Tear"
    )
    # --- static
    static_min: float = param(0.12, "Static shortest", min=0.04, max=5, step=0.02, unit="s", group="Static")
    static_max: float = param(0.3, "Static longest", min=0.04, max=5, step=0.02, unit="s", group="Static")
    static_level_min: float = param(40.0, "Static least", min=1, max=120, step=1, group="Static")
    static_level_max: float = param(90.0, "Static most", min=1, max=120, step=1, group="Static")
    static_mono: bool = param(False, "Static in black and white", group="Static")
    # --- dropout
    dropout_min: float = param(0.08, "Dropout shortest", min=0.04, max=5, step=0.02, unit="s", group="Dropout")
    dropout_max: float = param(0.25, "Dropout longest", min=0.04, max=5, step=0.02, unit="s", group="Dropout")
    dropout_lines: int = param(6, "Dropout streaks", min=1, max=40, group="Dropout")
    dropout_length: float = param(
        0.25, "Dropout streak length", min=0.02, max=1, step=0.01, help="Share of the picture's width", group="Dropout"
    )
    # --- the tape's constant wear (touches every frame of the span)
    chroma_shift: float = param(
        6.0, "Colour bleed", min=0, max=30, step=0.5, unit="px", help="Chroma smeared sideways", group="Tape"
    )
    softness: float = param(
        0.8, "Softness", min=0, max=4, step=0.1, unit="px", help="Horizontal blur of the picture", group="Tape"
    )
    noise: float = param(6.0, "Tape noise", min=0, max=40, step=1, group="Tape")
    headswitch: float = param(
        6.0,
        "Head-switch band",
        min=0,
        max=30,
        step=1,
        unit="lines",
        help="Bottom lines that wobble sideways",
        group="Tape",
    )
    headswitch_shift: float = param(14.0, "Head-switch shift", min=0, max=80, step=1, unit="px", group="Tape")
    # --- sound
    audio: bool = param(
        True, "Make the sound", help="A stem of the glitch sounds, aligned to the events", group="Sound"
    )
    audio_gain_db: float = param(-12.0, "Sound level", min=-60, max=6, step=1, unit="dB", group="Sound")
    thump_hz: float = param(55.0, "Roll thump", min=20, max=200, step=1, unit="Hz", group="Sound")
    hiss: float = param(0.25, "Static loudness", min=0, max=1, step=0.05, group="Sound")


def schedule(params: VhsParams, seed: int, duration: Fraction, rate: mediatime.Rate) -> Schedule:
    """Place the events over `[0, duration)`. Deterministic in (params, seed, duration, rate); every event starts and ends
    on a frame, inside the margins, in time order and not overlapping."""
    rng = random.Random(seed)  # noqa: S311 (placing glitches, not secrets)
    weights = [params.roll_weight, params.tear_weight, params.static_weight, params.dropout_weight]
    events: list[Event] = []
    total = sum(weights)
    end_limit = duration - mediatime.rational(params.margin)
    t = mediatime.rational(params.margin) + _gap(rng, params.rate)
    while total > 0 and params.rate > 0 and t < end_limit:
        pick = rng.random() * total
        kind = KINDS[-1]
        for k, w in zip(KINDS, weights, strict=True):
            if pick < w:
                kind = k
                break
            pick -= w
        lo, hi = _length(params, kind)
        length = mediatime.rational(round(lo + rng.random() * (hi - lo), 4))
        start = rate.snap(t)
        end = max(start + rate.frame_s, rate.snap(start + length))
        if end > end_limit:
            break
        events.append(_event(params, kind, start, end, rng, len(events), seed))
        t = end + (Fraction(0) if rng.random() < params.cluster else _gap(rng, params.rate))
    return Schedule(NAME, VERSION, seed, rate, duration, params.to_json(), tuple(events))


def _gap(rng: random.Random, per_second: float) -> Fraction:
    if per_second <= 0:
        return Fraction(0)
    return mediatime.rational(round((0.5 + rng.random()) / per_second, 4))


def _length(p: VhsParams, kind: str) -> tuple[float, float]:
    return {
        "roll": (p.roll_min, p.roll_max), "tear": (p.tear_min, p.tear_max),
        "static": (p.static_min, p.static_max), "dropout": (p.dropout_min, p.dropout_max),
    }[kind]  # fmt: skip


def _event(p: VhsParams, kind: str, start: Fraction, end: Fraction, rng: random.Random, index: int, seed: int) -> Event:
    def between(lo: float, hi: float) -> float:
        return round(lo + rng.random() * (hi - lo), 3)

    if kind == "roll":
        d = {"up": -1, "down": 1}.get(p.roll_direction) or (1 if rng.random() < 0.5 else -1)
        return Event(kind, start, end, 1.0, {"wraps": p.roll_wraps, "direction": d, "bar": p.roll_bar})
    if kind == "tear":
        sign = 1 if rng.random() < 0.5 else -1
        h = between(p.tear_height_min, p.tear_height_max)
        # `y` is a share of the picture's height, `height` is in lines, `shift` in pixels
        return Event(kind, start, end, between(0.5, 1.0), {
            "y": between(0.1, 0.8), "height": h, "shift": sign * between(p.tear_shift_min, p.tear_shift_max),
            "wobble": p.tear_wobble,
        })  # fmt: skip
    if kind == "static":
        return Event(kind, start, end, between(0.5, 1.0), {
            "level": between(p.static_level_min, p.static_level_max), "mono": p.static_mono,
            "seed": (seed * 7919 + index) % 2**31,
        })  # fmt: skip
    streaks = [
        {
            "y": between(0.0, 0.98),
            "x": between(0.0, 1 - p.dropout_length),
            "length": between(p.dropout_length * 0.5, p.dropout_length),
        }
        for _ in range(p.dropout_lines)
    ]
    return Event("dropout", start, end, 1.0, {"streaks": streaks})


def _f(x: Fraction) -> str:
    return f"{float(x):.6f}"


def video_filters(s: Schedule, width: int, height: int) -> list[str]:
    """The ffmpeg filters for `s`, for a yuv420p picture of `width` x `height` whose timestamps are the schedule's time.
    Frames outside the events and the constant wear are untouched. Needs `geq`, `noise`, `chromashift` and `gblur`."""
    p = VhsParams.from_json(s.params)
    g: list[str] = []
    tiny = Fraction(1, 1000000)
    for e in s.events:
        gate = f"between(t,{_f(e.start)},{_f(e.end - tiny)})"
        a = e.attrs
        if e.kind == "roll":
            span = float(e.end - e.start)
            u = f"((T-{_f(e.start)})/{span:.6f})"
            off = f"{a['direction']}*{a['wraps']}*H*{u}*{u}*(3-2*{u})"
            src = f"mod(mod(Y+({off}),H)+H,H)"
            bar = a["bar"] / height
            # The blanking bar: the rows just after the wrap, black with neutral colour.
            cond = f"lt({src},{bar:.6f}*H)" if a["direction"] > 0 else f"gt({src},H-{bar:.6f}*H)"
            g.append(
                _geq(f"if({cond},16,lum(X,{src}))", f"if({cond},128,cb(X,{src}))", f"if({cond},128,cr(X,{src}))", gate)
            )
        elif e.kind == "tear":
            y0, h = a["y"], a["height"] / height
            shift = a["shift"] / width * e.intensity
            wob = f"(1-{a['wobble']}+{a['wobble']}*sin(Y/H*{height * 0.9:.3f}+T*50))"
            band = f"between(Y/H,{y0:.5f},{y0 + h:.5f})"
            sx = f"mod(X+{band}*{shift:.6f}*W*{wob}+W,W)"
            g.append(_geq(f"lum({sx},Y)", f"cb({sx},Y)", f"cr({sx},Y)", gate))
        elif e.kind == "static":
            level = max(1, round(a["level"] * e.intensity))
            if a["mono"]:
                g.append(f"noise=c0s={level}:c0f=t+u:c0_seed={a['seed']}:enable='{gate}'")
            else:
                g.append(f"noise=alls={level}:allf=t+u:all_seed={a['seed']}:enable='{gate}'")
        elif e.kind == "dropout":
            hit = "+".join(
                f"between(Y/H,{k['y']:.5f},{k['y'] + 1.5 / height:.5f})*between(X/W,{k['x']:.5f},{k['x'] + k['length']:.5f})"
                for k in a["streaks"]
            )
            g.append(_geq(f"if(gt({hit},0),235,lum(X,Y))", "cb(X,Y)", "cr(X,Y)", gate))
    span_gate = f"between(t,{_f(s.origin)},{_f(s.origin + s.duration - tiny)})"
    if p.headswitch > 0 and p.headswitch_shift > 0:
        band = p.headswitch / height
        sx = f"mod(X+if(gt(Y/H,1-{band:.6f}),{p.headswitch_shift / width:.6f}*W*sin(Y*7+T*31),0)+W,W)"
        g.append(_geq(f"lum({sx},Y)", f"cb({sx},Y)", f"cr({sx},Y)", span_gate))
    if p.chroma_shift > 0:
        sh = round(p.chroma_shift)
        g.append(f"chromashift=cbh={sh}:crh={-sh}:enable='{span_gate}'")
    if p.softness > 0:
        g.append(f"gblur=sigma={p.softness}:sigmaV=0.01:enable='{span_gate}'")
    if p.noise > 0:
        g.append(f"noise=alls={round(p.noise)}:allf=t+u:all_seed={s.seed % 2**31}:enable='{span_gate}'")
    return g


def _geq(lum: str, cb: str, cr: str, gate: str) -> str:
    return f"geq=lum='{lum}':cb='{cb}':cr='{cr}':enable='{gate}'"


def audio_wav(s: Schedule, path: str, sample_rate: int = 48000) -> bool:
    """Write the sound of the events as a mono 16-bit WAV that runs from time 0 of whatever the effect is on to the end
    of the effect (`s.origin + s.duration`), silent before the effect starts, so it mixes in with no delay of its own;
    say whether there is anything to mix (False when the settings turn sound off or there are no events; no file)."""
    p = VhsParams.from_json(s.params)
    if not p.audio or not s.events:
        return False
    n = round((s.origin + s.duration) * sample_rate)
    pcm = array.array("h", bytes(2 * n))
    gain = 10 ** (p.audio_gain_db / 20)
    for i, e in enumerate(s.events):
        rng = random.Random(s.seed * 104729 + i)  # noqa: S311 (the sound of static, not a secret)
        i0 = round(e.start * sample_rate)
        i1 = min(n, round(e.end * sample_rate))
        m = i1 - i0
        if m <= 0 or i0 < 0:
            continue
        phase = 0.0
        for k in range(m):
            tt = k / sample_rate
            if e.kind == "roll":
                f = p.thump_hz * (1 + 0.6 * tt / max(m / sample_rate, 1e-6))
                phase += 2 * math.pi * f / sample_rate
                v = 0.7 * math.sin(phase) * math.exp(-tt * 3) + p.hiss * 0.15 * (rng.random() * 2 - 1)
            elif e.kind == "static":
                v = p.hiss * e.intensity * (rng.random() * 2 - 1)
            elif e.kind == "tear":
                v = 0.3 * e.intensity * (rng.random() * 2 - 1) * min(1.0, tt / 0.004)
            else:
                v = 0.35 * math.sin(2 * math.pi * 3000 * tt) * min(1.0, tt / 0.002) * math.exp(-tt * 40)
            pcm[i0 + k] = max(-32767, min(32767, round(v * gain * 32767)))
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm.tobytes())
    return True


def describe() -> dict[str, Any]:
    return {"name": NAME, "version": VERSION, "kinds": list(KINDS), "schema": [f.to_json() for f in VhsParams.schema()]}
