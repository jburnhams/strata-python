"""VHS damage, from a worn tape to a destroyed one: rolls, tearing, snow, dropouts, creases, line jitter, ghost echoes,
colour that drifts and drops out, pumping levels and stuck frames, several at once; the tape's constant wear under
them; and the sound of it. One `intensity` setting scales how often, how many together and how hard. As a transition
(`transition="out"` on the tail of one cut, `"in"` on the head of the next) the damage climbs until nothing of the
footage can be made out, so the cut can change scene under it.

Why it is built as it is (the spike of 2026-12-08, then a run on real tape the same day, in DEVLOG.md):

- **Events first.** `schedule` places the events from the settings and a seed; `video_filters` and `audio_wav` only read
  them. Per-frame detail (where this frame's dropouts are, how a line jitters) comes from generators seeded by the
  schedule's seed and the frame, so the same settings, seed and ffmpeg build give the same bytes.
- **Damage that overlaps must not cost a pass each.** Everything that moves lines (tear, jitter, wobble, head switching,
  tracking) adds into one displacement map, and everything painted over the picture (snow, streaks, creases, bars)
  into one layer with its mask. Python writes both as small `.y4m` files (a few values a line) and ffmpeg applies them
  with `displace` and `maskedmerge`, so ten faults at once cost what one does.
- **Frames outside every event are the input's, bit for bit** (with the constant wear off): every filter is gated by the
  times it has work, and none of them leaves YUV.
- **Snow is horizontal.** The layer is a quarter of the width and half the height, enlarged, so a grain is a short
  dash on a pair of lines, mostly black and white, as tape noise is.
"""

from __future__ import annotations

import array
import hashlib
import json
import math
import os
import random
import wave
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from strata_python import mediatime
from strata_python.effects.params import Params, param
from strata_python.effects.schedule import Event, Schedule

NAME = "vhs"
VERSION = 3  # 3: heaviness over time, interlacing, scan lines and lower resolution
# 2: intensity, overlapping faults, ghost/colour/luma/jitter/stutter/crease, transitions
KINDS = ("roll", "tear", "static", "dropout", "ghost", "colour", "luma", "jitter", "stutter", "crease")


def _weight(default: float, label: str, help: str) -> Any:
    return param(default, label, min=0, max=1.5, step=0.05, help=help, group="Mix")


@dataclass(frozen=True, kw_only=True)
class VhsParams(Params):
    ordered = (
        ("roll_min", "roll_max"), ("tear_min", "tear_max"), ("static_min", "static_max"), ("dropout_min", "dropout_max"),
        ("tear_height_min", "tear_height_max"), ("tear_shift_min", "tear_shift_max"),
        ("static_level_min", "static_level_max"), ("fault_min", "fault_max"),
    )  # fmt: skip

    # --- when
    intensity: float = param(
        0.5,
        "Intensity",
        min=0,
        max=1,
        step=0.05,
        help="One control for how often faults happen, how many at once and how hard: 0 barely, 1 a destroyed tape. "
        "With a start or end set, this is the middle",
        group="When",
    )
    intensity_start: float = param(
        -1.0,
        "Start heaviness",
        min=-1,
        max=1,
        step=0.05,
        help="Heaviness at the start of the span, easing to the middle; -1 for the same as Intensity; 0 for clean",
        group="Over time",
    )
    intensity_end: float = param(
        -1.0,
        "End heaviness",
        min=-1,
        max=1,
        step=0.05,
        help="Heaviness at the end, eased to from the middle; -1 for the same as Intensity; 0 for clean",
        group="Over time",
    )
    mid_at: float = param(
        0.5, "Middle at", min=0, max=1, step=0.05, help="Where in the span the middle is", group="Over time"
    )
    curve: str = param("smooth", "Easing", choices=("smooth", "linear", "ease_in", "ease_out"), group="Over time")
    rate: float = param(
        0.8,
        "Faults a second",
        min=0,
        max=10,
        step=0.05,
        unit="/s",
        help="Mean bursts per second at middle intensity; 0 for none",
        group="When",
    )
    cluster: float = param(
        0.2,
        "Bursts",
        min=0,
        max=0.95,
        step=0.05,
        help="Chance a burst follows the last at once, as glitches do",
        group="When",
    )
    margin: float = param(
        0.3,
        "Quiet at the ends",
        min=0,
        max=10,
        step=0.1,
        unit="s",
        help="No burst starts this close to the span's start or end",
        group="When",
    )
    transition: str = param(
        "none",
        "Transition",
        choices=("none", "out", "in"),
        help="out: destroy the picture into the end of the span; in: recover from its start",
        group="Transition",
    )
    ramp: float = param(
        1.2,
        "Climb",
        min=0.1,
        max=8,
        step=0.1,
        unit="s",
        help="Side out: how long the damage builds",
        group="Transition",
    )
    ease: float = param(
        2.4,
        "Recovery",
        min=0.1,
        max=12,
        step=0.1,
        unit="s",
        help="Side in: how long the new picture takes to come through, faults leaving one by one",
        group="Transition",
    )
    ease_curve: str = param(
        "smooth",
        "Recovery curve",
        choices=("smooth", "linear", "slow"),
        help="slow: lingers longer",
        group="Transition",
    )
    peak: float = param(
        0.3,
        "Held at the worst",
        min=0,
        max=4,
        step=0.05,
        unit="s",
        help="Nothing of the footage can be made out this long beside the cut",
        group="Transition",
    )
    # --- which faults
    roll_weight: float = _weight(0.7, "Roll share", "Sync-loss rolls (0 turns them off)")
    tear_weight: float = _weight(1.5, "Tear share", "Ragged tracking tears")
    static_weight: float = _weight(1.0, "Static share", "Bursts of snow")
    dropout_weight: float = _weight(1.0, "Dropout share", "Flickering white streaks")
    ghost_weight: float = _weight(0.8, "Ghost share", "Faded echoes beside edges")
    colour_weight: float = _weight(0.8, "Colour share", "Hue drift, lost or blown colour, colour lagging")
    luma_weight: float = _weight(0.6, "Level share", "Brightness pumping")
    jitter_weight: float = _weight(1.0, "Jitter share", "Lines shaking and bending")
    stutter_weight: float = _weight(0.4, "Stutter share", "Stuck frames")
    crease_weight: float = _weight(0.6, "Crease share", "A creased stretch of tape crossing the picture")
    # --- sync-loss roll
    roll_min: float = param(0.4, "Roll shortest", min=0.08, max=5, step=0.05, unit="s", group="Roll")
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
        20.0,
        "Roll bar",
        min=0,
        max=120,
        step=1,
        unit="lines",
        help="The noisy blanking bar where the picture wraps",
        group="Roll",
    )
    # --- tear
    tear_min: float = param(0.2, "Tear shortest", min=0.04, max=5, step=0.02, unit="s", group="Tear")
    tear_max: float = param(0.6, "Tear longest", min=0.04, max=5, step=0.02, unit="s", group="Tear")
    tear_height_min: float = param(20.0, "Tear band least", min=1, max=400, step=1, unit="lines", group="Tear")
    tear_height_max: float = param(90.0, "Tear band most", min=1, max=400, step=1, unit="lines", group="Tear")
    tear_shift_min: float = param(20.0, "Tear shift least", min=0, max=400, step=1, unit="px", group="Tear")
    tear_shift_max: float = param(80.0, "Tear shift most", min=0, max=400, step=1, unit="px", group="Tear")
    tear_wobble: float = param(
        0.4, "Tear raggedness", min=0, max=1, step=0.05, help="How much the shift varies line to line", group="Tear"
    )
    # --- static
    static_min: float = param(0.12, "Static shortest", min=0.04, max=5, step=0.02, unit="s", group="Static")
    static_max: float = param(0.4, "Static longest", min=0.04, max=5, step=0.02, unit="s", group="Static")
    static_level_min: float = param(30.0, "Static least", min=1, max=120, step=1, unit="%", group="Static")
    static_level_max: float = param(65.0, "Static most", min=1, max=120, step=1, unit="%", group="Static")
    static_mono: bool = param(True, "Static in black and white", group="Static")
    # --- dropout
    dropout_min: float = param(0.08, "Dropout shortest", min=0.04, max=5, step=0.02, unit="s", group="Dropout")
    dropout_max: float = param(0.4, "Dropout longest", min=0.04, max=5, step=0.02, unit="s", group="Dropout")
    dropout_lines: int = param(8, "Dropout streaks a frame", min=1, max=80, group="Dropout")
    dropout_length: float = param(
        0.25, "Dropout streak length", min=0.02, max=1, step=0.01, help="Share of the picture's width", group="Dropout"
    )
    # --- the other faults
    fault_min: float = param(0.2, "Fault shortest", min=0.08, max=5, step=0.02, unit="s", group="Faults")
    fault_max: float = param(0.9, "Fault longest", min=0.08, max=5, step=0.02, unit="s", group="Faults")
    ghost_offset: int = param(18, "Ghost distance", min=2, max=24, unit="px", group="Faults")
    ghost_level: float = param(0.55, "Ghost strength", min=0, max=1, step=0.05, group="Faults")
    jitter: float = param(8.0, "Jitter", min=0, max=60, step=1, unit="px", group="Faults")
    hue_swing: float = param(90.0, "Hue drift", min=0, max=180, step=5, unit="deg", group="Faults")
    chroma_lag: float = param(14.0, "Colour lag", min=0, max=60, step=1, unit="px", group="Faults")
    # --- the tape's constant wear (touches every frame of the span)
    chroma_shift: float = param(
        4.0, "Colour bleed", min=0, max=30, step=0.5, unit="px", help="Colour trailing to the right", group="Tape"
    )
    softness: float = param(
        0.8, "Softness", min=0, max=4, step=0.1, unit="px", help="Horizontal blur of the picture", group="Tape"
    )
    noise: float = param(6.0, "Tape noise", min=0, max=40, step=1, group="Tape")
    headswitch: float = param(
        14.0, "Head-switch band", min=0, max=60, step=1, unit="lines", help="Bottom lines pulled aside", group="Tape"
    )
    headswitch_shift: float = param(28.0, "Head-switch shift", min=0, max=127, step=1, unit="px", group="Tape")
    tracking: float = param(
        34.0,
        "Tracking noise",
        min=0,
        max=200,
        step=2,
        unit="lines",
        help="A band of torn, speckled lines along the bottom",
        group="Tape",
    )
    # --- how a tape looks on a screen (every frame of the span)
    detail: float = param(
        0.6,
        "Horizontal detail",
        min=0.1,
        max=1,
        step=0.05,
        help="Share of the picture's width resolved (VHS is near 0.45 of a digital SD frame); 1 for all of it",
        group="Picture",
    )
    lines: int = param(
        0,
        "Vertical lines",
        min=0,
        max=2160,
        step=8,
        unit="lines",
        help="Draw only this many lines and double them up (288 or 240 for one field); 0 for all",
        group="Picture",
    )
    chroma_smear: float = param(
        3.0, "Colour smear", min=0, max=20, step=0.5, unit="px", help="Colour is far softer than light", group="Picture"
    )
    scanlines: float = param(
        0.22, "Scan lines", min=0, max=1, step=0.02, help="How dark the gaps between lines are", group="Picture"
    )
    scanline_spacing: int = param(
        0, "Scan line spacing", min=0, max=16, unit="lines", help="0 chooses from the picture's height", group="Picture"
    )
    interlace: float = param(
        0.6,
        "Interlacing",
        min=0,
        max=1,
        step=0.05,
        help="Alternate lines lag a frame, combing on movement",
        group="Picture",
    )
    field_order: str = param("tff", "Field order", choices=("tff", "bff"), group="Picture")
    field_jitter: float = param(
        1.0, "Field jitter", min=0, max=12, step=0.5, unit="px", help="The two fields shake apart", group="Picture"
    )
    # --- sound
    audio: bool = param(True, "Make the sound", help="Glitch sounds aligned to the events", group="Sound")
    audio_gain_db: float = param(-12.0, "Sound level", min=-60, max=6, step=1, unit="dB", group="Sound")
    audio_follow: bool = param(
        True, "Level follows the tape", help="Louder over loud footage, quieter over quiet", group="Sound"
    )
    thump_hz: float = param(55.0, "Roll thump", min=20, max=200, step=1, unit="Hz", group="Sound")
    hiss: float = param(0.25, "Static loudness", min=0, max=1, step=0.05, group="Sound")
    warble: float = param(
        0.4,
        "Pitch warble",
        min=0,
        max=1,
        step=0.05,
        help="Wow on the pitch of the sounds the effect makes (rolls, jitter, hum)",
        group="Sound",
    )


# --- the schedule ----------------------------------------------------------------------------------------------------


def _smooth(x: float) -> float:
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


#: When each fault of a recovery leaves, as a share of it: the violent ones first, echoes and colour last.
_LEAVES = {
    "roll": 0.2, "crease": 0.3, "static": 0.4, "tear": 0.5, "dropout": 0.62, "jitter": 0.72, "luma": 0.82,
    "ghost": 0.94, "colour": 1.0,
}  # fmt: skip


def _varies(p: VhsParams) -> bool:
    return p.intensity_start >= 0 or p.intensity_end >= 0


def _base(p: VhsParams, t: float, duration: float, frame: float) -> float:
    """The heaviness asked for at `t`: `intensity`, or from the start's to it and on to the end's, eased."""
    if not _varies(p):
        return p.intensity
    last = max(duration - frame, frame)
    middle = p.mid_at * last
    if t <= middle:
        a, b = p.intensity_start, p.intensity
        x = t / middle if middle > 0 else 1.0
    else:
        a, b = p.intensity, p.intensity_end
        x = (t - middle) / (last - middle) if last > middle else 1.0
    a, b = (p.intensity if v < 0 else v for v in (a, b))
    x = min(1.0, max(0.0, x))
    x = {"smooth": _smooth(x), "linear": x, "ease_in": x * x, "ease_out": 1 - (1 - x) ** 2}[p.curve]
    return a + (b - a) * x


def _presence(p: VhsParams, heaviness: float) -> float:
    """How much of everything is there: easing to or from nothing, the faults and the wear fade out together."""
    return min(1.0, heaviness / 0.2) if _varies(p) else 1.0


def _severity(p: VhsParams, t: float, duration: float, frame: float) -> tuple[float, float]:
    """At `t`: how far gone the tape is (`intensity`, climbing to 1 beside a transition's cut) and how much of the
    picture is buried (1: nothing to be made out)."""
    base = _base(p, t, duration, frame)
    if p.transition == "none":
        return base, 0.0
    if p.transition == "out":
        x = _smooth(1 - (duration - frame - t - p.peak) / p.ramp)
        # buried from about two thirds of the way up the climb, wholly at the top
        return base + (1 - base) * x, _smooth((x - 0.45) / 0.55)
    y = min(1.0, max(0.0, (t - p.peak) / p.ease))
    left = {"smooth": 1 - _smooth(y), "linear": 1 - y, "slow": 1 - y * y}[p.ease_curve]
    # the noise thins all the way through the recovery, so the picture comes up under it rather than appearing
    return base + (1 - base) * left, left


def schedule(params: VhsParams, seed: int, duration: Fraction, rate: mediatime.Rate) -> Schedule:
    """Place the faults over `[0, duration)`. Deterministic in (params, seed, duration, rate); every event starts and
    ends on a frame and inside the span; faults of different kinds overlap, one kind never overlaps itself.
    `curves["intensity"]` is how far gone the tape is at each frame and `curves["cover"]` how much of the picture is
    buried (1: nothing to be made out)."""
    p = params
    rng = random.Random(seed)  # noqa: S311 (placing glitches, not secrets)
    n = len(mediatime.Span(Fraction(0), duration).frames(rate))
    d, frame = float(duration), float(rate.frame_s)
    severity = [_severity(p, float(rate.time_of(k)), d, frame) for k in range(n)]
    env = [e for e, _ in severity]
    cover = [c for _, c in severity]
    presence = [max(_presence(p, _base(p, float(rate.time_of(k)), d, frame)), cover[k]) for k in range(n)]
    weights = [getattr(p, f"{k}_weight") for k in KINDS]
    events: list[Event] = []
    busy: dict[str, Fraction] = {}

    # a transition's worst stretch has every fault at once, as one set of its own: bursts keep out of it
    worst = Fraction(0)
    if p.transition != "none":
        length = p.ramp * 0.7 + p.peak if p.transition == "out" else p.ease + p.peak
        worst = min(duration, rate.snap(mediatime.rational(round(length, 4))))
    low = worst if p.transition == "in" else Fraction(0)
    high = duration - worst if p.transition == "out" else duration

    def add(kind: str, start: Fraction, length: float, strength: float, within: tuple[Fraction, Fraction]) -> None:
        start = max(rate.snap(start), busy.get(kind, Fraction(0)), within[0])
        end = min(within[1], max(start + rate.frame_s, rate.snap(start + mediatime.rational(round(length, 4)))))
        if kind == "stutter":
            end = min(end, duration - 3 * rate.frame_s)  # there must be a frame after the stuck ones
        if end - start < rate.frame_s or (strength < 1 and p.transition == "none" and start >= end_limit):
            return
        busy[kind] = end
        events.append(_event(p, kind, start, end, strength, rng, seed * 7919 + len(events)))

    end_limit = duration - mediatime.rational(p.margin)

    def at_frame(t: Fraction) -> int:
        return min(n - 1, rate.frame_at(t))

    def speed_at(t: Fraction) -> float:
        heaviness = env[at_frame(t)] if _varies(p) else p.intensity
        return p.rate * (0.25 + 3 * heaviness**1.5)

    def gap(t: Fraction) -> Fraction:
        """How long to the next burst. Where the heaviness changes, the wait is spent at each moment's own rate: one
        drawn at the quiet start would otherwise leap the heavy middle."""
        if not _varies(p) or p.rate <= 0:
            return _gap(rng, speed_at(t))
        owed = 0.5 + rng.random()
        at = t
        while owed > 0 and at < duration:
            owed -= speed_at(at) * float(rate.frame_s)
            at += rate.frame_s
        return at - t

    t = mediatime.rational(p.margin)
    t += gap(t)
    while sum(weights) > 0 and p.rate > 0 and t < end_limit:
        e = env[at_frame(t)]
        together = 1 + int(rng.random() * (0.5 + 3.5 * e))
        if _varies(p) and rng.random() >= presence[at_frame(t)]:
            together = 0  # fewer bursts where there is little, and none where there is nothing
        for i, kind in enumerate(_pick(rng, weights, together)):
            offset = mediatime.rational(round(rng.random() * 0.15, 4)) if i else Fraction(0)
            lo, hi = _length(p, kind)
            add(kind, min(t + offset, end_limit), lo + rng.random() * (hi - lo), e, (low, high))
        t += rate.frame_s if rng.random() < p.cluster else max(rate.frame_s, gap(t))
    if worst:
        at = high if p.transition == "out" else Fraction(0)
        for kind, weight in zip(KINDS, weights, strict=True):
            if weight <= 0 or kind == "stutter":
                continue
            busy[kind] = Fraction(0)
            if p.transition == "out":
                add(kind, at, float(worst), 1.0, (at, at + worst))
                continue
            before = len(events)
            add(kind, at, p.peak + p.ease * _LEAVES[kind], 1.0, (at, at + worst))
            if len(events) > before:
                events[-1].attrs["leaving"] = True  # its amounts run down to nothing as it goes
    if p.transition != "none":
        edge = duration if p.transition == "out" else Fraction(0)
        events.append(Event("cut", edge, edge, 1.0, {}))
    events.sort(key=lambda e: (e.start, e.end, e.kind))
    return Schedule(
        NAME, VERSION, seed, rate, duration, p.to_json(), tuple(events),
        {
            "intensity": [round(e, 4) for e in env],
            "cover": [round(c, 4) for c in cover],
            "presence": [round(x, 4) for x in presence],
        },
    )  # fmt: skip


def _pick(rng: random.Random, weights: list[float], count: int) -> list[str]:
    left = {k: w for k, w in zip(KINDS, weights, strict=True) if w > 0}
    chosen: list[str] = []
    while left and len(chosen) < count:
        pick = rng.random() * sum(left.values())
        kind = next(iter(left))
        for k, w in left.items():
            kind = k
            if pick < w:
                break
            pick -= w
        chosen.append(kind)
        del left[kind]
    return chosen


def _gap(rng: random.Random, per_second: float) -> Fraction:
    if per_second <= 0:
        return Fraction(0)
    return mediatime.rational(round((0.5 + rng.random()) / per_second, 4))


def _length(p: VhsParams, kind: str) -> tuple[float, float]:
    return {
        "roll": (p.roll_min, p.roll_max), "tear": (p.tear_min, p.tear_max),
        "static": (p.static_min, p.static_max), "dropout": (p.dropout_min, p.dropout_max),
    }.get(kind, (p.fault_min, p.fault_max))  # fmt: skip


def _event(p: VhsParams, kind: str, start: Fraction, end: Fraction, e: float, rng: random.Random, seed: int) -> Event:
    """One fault with everything drawn: `e` is how far gone the tape is there, and `hard` scales its amounts."""

    def between(lo: float, hi: float) -> float:
        return round(lo + rng.random() * (hi - lo), 3)

    def sign() -> int:
        return 1 if rng.random() < 0.5 else -1

    hard = round(0.4 + 1.2 * e, 3)
    attrs: dict[str, Any] = {"seed": seed % 2**31}
    if kind == "roll":
        direction = {"up": -1, "down": 1}.get(p.roll_direction) or sign()
        attrs |= {"wraps": p.roll_wraps, "direction": direction, "bar": p.roll_bar}
    elif kind == "tear":
        attrs |= {
            "y": between(0.05, 0.8), "height": between(p.tear_height_min, p.tear_height_max), "drift": between(-0.3, 0.3),
            "shift": round(sign() * min(127.0, between(p.tear_shift_min, p.tear_shift_max) * hard), 3),
            "wobble": p.tear_wobble,
        }  # fmt: skip
    elif kind == "static":
        level = min(1.0, between(p.static_level_min, p.static_level_max) / 100 * hard)
        attrs |= {"level": round(level, 3), "mono": p.static_mono}
    elif kind == "dropout":
        attrs |= {"count": max(1, round(p.dropout_lines * hard)), "length": p.dropout_length}
    elif kind == "ghost":
        attrs |= {
            "offset": max(2, round(p.ghost_offset * between(0.5, 1.0))),
            "level": round(min(1.0, p.ghost_level * hard), 3),
            "vertical": rng.random() < 0.25,
        }
    elif kind == "colour":
        mode = ("drift", "lost", "blown", "lag")[int(rng.random() * 4)]
        attrs |= {
            "mode": mode, "hue": round(sign() * min(180.0, p.hue_swing * between(0.5, 1.0) * hard), 3),
            "lag": round(sign() * p.chroma_lag * between(0.5, 1.0) * hard, 3), "speed": between(3, 14),
        }  # fmt: skip
    elif kind == "luma":
        attrs |= {"depth": round(between(0.8, 2.5) * hard, 3), "speed": between(8, 30)}
    elif kind == "jitter":
        attrs |= {"amount": round(p.jitter * hard, 3), "speed": between(6, 30)}
    elif kind == "crease":
        attrs |= {
            "y": between(0.0, 0.9), "height": between(6, 26), "drift": sign() * between(0.15, 0.9),
            "shift": sign() * between(10, 60),
        }  # fmt: skip
    return Event(kind, start, end, round(min(1.0, max(0.05, e)), 3), attrs)


# --- what each frame looks like --------------------------------------------------------------------------------------


@dataclass
class _Frame:
    """One frame's damage, in luma lines and pixels: line shifts, the roll, paint and colour."""

    shift: list[float]
    cover: list[float]  # share of the layer over each line
    marks: list[tuple[int, float, float, int, float]]  # line, from and to (shares of width), grey, share
    roll: int = 0
    hue: float = 0.0
    saturation: float = 1.0
    brightness: float = 0.0
    lag: int = 0
    bars: float = 0.0
    colour_noise: bool = False


def _at(curve: list[float], k: int) -> float:
    return curve[min(max(0, k), len(curve) - 1)]


def _remaining(attrs: dict[str, Any], u: float) -> float:
    """How much of a fault is left `u` of the way through it: all of it, unless it is one of a recovery's, leaving."""
    return (1 - u) ** 0.7 if attrs.get("leaving") else 1.0


def _frame(s: Schedule, p: VhsParams, k: int, width: int, height: int, wear: bool) -> _Frame:
    """The damage on frame `k` of the span."""
    t = float(s.rate.time_of(k))
    f = _Frame([0.0] * height, [0.0] * height, [])
    rng = random.Random(s.seed * 1000003 + k)  # noqa: S311
    now = s.rate.time_of((len(mediatime.Span(Fraction(0), s.origin).frames(s.rate)) if s.origin else 0) + k)
    for e in s.events:
        if not e.start <= now < e.end:
            continue
        a = e.attrs
        u = float((now - e.start) / (e.end - e.start))
        mine = random.Random(a["seed"] * 1009 + k)  # noqa: S311
        here = _at(s.curves["presence"], k)
        g = _remaining(a, u) * here
        level = shake = 0.0  # drawn on even lines and held for the odd one below
        if e.kind == "tear":
            h = max(2, round(a["height"]))
            top = round((a["y"] + a["drift"] * u) * height)
            for y in range(max(0, top - 3), min(height, top + h + 3)):
                rel = (y - top + mine.uniform(-3, 3)) / h
                if not 0 <= rel <= 1:
                    continue
                # the shift builds down the band and snaps back, ragged line by line
                f.shift[y] += g * a["shift"] * (rel**1.6 + a["wobble"] * mine.uniform(-0.5, 0.5) * rel)
                f.cover[y] = max(f.cover[y], g * 0.45 * rel**3)
                if mine.random() < g * (0.2 + 0.3 * rel):
                    x = mine.random()
                    f.marks.append((y, x, x + mine.uniform(0.01, 0.12), mine.randint(150, 240), 0.8))
        elif e.kind == "static":
            f.colour_noise = f.colour_noise or not a["mono"]
            for y in range(height):
                if y % 2 == 0:
                    level = g * a["level"] * mine.uniform(0.6, 1.3)
                f.cover[y] = max(f.cover[y], min(1.0, level))
        elif e.kind == "dropout":
            for _ in range(round(g * a["count"])):
                y, x = mine.randrange(height), mine.uniform(-0.05, 1.0)
                length = mine.uniform(0.15, 1.0) * a["length"]
                grey = 235 if mine.random() < 0.8 else 20
                # a bright head and a fading tail, on one or two lines
                for line in range(y, min(height, y + mine.choice((1, 2, 2, 3)))):
                    f.marks.append((line, x, x + length * 0.35, grey, 1.0))
                    f.marks.append((line, x + length * 0.35, x + length * 0.65, grey, 0.65))
                    f.marks.append((line, x + length * 0.65, x + length, grey, 0.3))
        elif e.kind == "jitter":
            amount, speed = g * a["amount"], a["speed"]
            bend = mine.uniform(-1, 1) * amount * 0.6
            for y in range(height):
                if y % 2 == 0:
                    shake = mine.gauss(0, amount * 0.22)
                f.shift[y] += shake + amount * 0.7 * math.sin(y / 37 + t * speed) + bend * (y / height) ** 2
        elif e.kind == "crease":
            h = max(2, round(a["height"]))
            top = round(((a["y"] + a["drift"] * u) % 1.0) * height)
            for y in range(max(0, top), min(height, top + h)):
                middle = 1 - abs((y - top) / h * 2 - 1)
                f.shift[y] += g * (a["shift"] * middle + mine.uniform(-6, 6))
                f.cover[y] = max(f.cover[y], g * 0.85 * middle)
                for _ in range(3):
                    x = mine.random()
                    f.marks.append((y, x, x + mine.uniform(0.01, 0.2), mine.choice((16, 200, 235)), g * middle))
        elif e.kind == "roll" and here >= 0.5:
            # steady, then a bounce as the picture locks again
            lock = min(1.0, u / 0.85)
            bounce = 0.0 if u < 0.85 else 0.05 * math.sin((u - 0.85) / 0.15 * math.pi)
            f.roll = round(a["direction"] * (a["wraps"] * lock + bounce) * height) % height
            bar = round(a["bar"])
            if f.roll and bar:
                seam = height - f.roll
                for y in range(seam - bar // 2, seam + (bar + 1) // 2):
                    line = y % height
                    f.cover[line] = max(f.cover[line], 0.9)
                    f.marks.append((line, 0.0, 1.0, 16 if mine.random() < 0.8 else 90, 0.92))
                    if mine.random() < 0.3:
                        x = mine.random()
                        f.marks.append((line, x, x + mine.uniform(0.02, 0.2), 225, 1.0))
        elif e.kind == "colour":
            wave_ = math.sin(t * a["speed"]) * 0.5 + 0.5
            flicker = -1 if mine.random() < 0.2 else 1
            if a["mode"] == "drift":
                f.hue += g * a["hue"] * wave_ * flicker
            elif a["mode"] == "lost":
                f.saturation *= 1 - g if mine.random() < 0.75 else 1 + 0.6 * g
                f.hue += g * a["hue"] * 0.3
            elif a["mode"] == "blown":
                f.saturation *= 1 + g * (0.8 + 1.4 * wave_)
                f.hue += g * a["hue"] * 0.25 * flicker
            else:
                f.lag += round(g * a["lag"] * (0.6 + 0.4 * wave_) / 2)
        elif e.kind == "luma":
            f.brightness += g * a["depth"] * math.sin(t * a["speed"] + mine.uniform(-0.6, 0.6))
    cover = s.curves["cover"][min(k, len(s.curves["cover"]) - 1)]
    if cover > 0:
        f.bars = cover
        level = shake = 0.0
        for y in range(height):
            if y % 2 == 0:
                level = cover * (1 + (1 - cover) * rng.uniform(-0.8, 0.8))
                shake = rng.gauss(0, 30 * cover)
            f.cover[y] = max(f.cover[y], min(1.0, level))
            f.shift[y] += shake
    if wear:
        here = _at(s.curves["presence"], k)
        # the two fields shake apart, one way on one frame and the other on the next
        if p.field_jitter > 0 and here > 0:
            apart = here * p.field_jitter * (1 if k % 2 else -1) * rng.uniform(0.4, 1.0)
            for y in range(1, height, 2):
                f.shift[y] += apart
        hs = round(p.headswitch * here)
        for y in range(max(0, height - hs), height):
            depth = (y - (height - hs)) / max(1, hs)
            f.shift[y] += here * p.headswitch_shift * (depth + rng.uniform(-0.25, 0.25))
        band = round(p.tracking * here)
        for y in range(max(0, height - band), height):
            depth = (y - (height - band) + 1) / band
            f.shift[y] += rng.gauss(0, 7) * depth**2
            if rng.random() < 0.65 * depth:
                x = rng.uniform(-0.1, 1.0)
                f.marks.append((y, x, x + rng.uniform(0.02, 0.25), rng.randint(120, 235), 0.35 + 0.55 * depth))
    return f


def _paint(s: Schedule, f: _Frame, k: int, lw: int, lh: int, height: int) -> tuple[bytes, bytes]:
    """The layer and its mask for one frame, each as yuv420p planes of `lw` x `lh`."""
    rng = random.Random(s.seed * 15485863 + k)  # noqa: S311
    noise = rng.randbytes(lw * lh)
    luma, mask = bytearray(lw * lh), bytearray(lw * lh)
    tables: dict[int, bytes] = {}
    phase = rng.random() * 6.3
    for row in range(lh):
        y = min(height - 1, row * height // lh)
        mean = 105
        if f.bars:
            mean += int(55 * f.bars * math.sin(row / lh * 14 + k * 0.9) + rng.uniform(-30, 30))
        if mean not in tables:
            tables[mean] = bytes(min(235, max(16, mean + (v - 128) * 3 // 4)) for v in range(256))
        luma[row * lw : (row + 1) * lw] = noise[row * lw : (row + 1) * lw].translate(tables[mean])
        a = round(255 * f.cover[y])
        if a:
            mask[row * lw : (row + 1) * lw] = bytes((a,)) * lw
    for line, x0, x1, grey, share in f.marks:
        row = min(lh - 1, line * lh // height)
        i0, i1 = max(0, int(x0 * lw)), min(lw, int(x1 * lw) + 1)
        if i1 <= i0:
            continue
        span = slice(row * lw + i0, row * lw + i1)
        luma[span] = bytes((grey,)) * (i1 - i0)
        # a mark never uncovers: a faint tail over a buried line leaves the line buried
        under = round(255 * f.cover[min(height - 1, row * height // lh)])
        mask[span] = bytes((max(under, round(255 * share)),)) * (i1 - i0)
    # chroma: neutral, unless colour noise was asked for or the picture is buried, where rows take a cast
    cw, ch = lw // 2, lh // 2
    planes = [bytearray((128,)) * (cw * ch), bytearray((128,)) * (cw * ch)]
    for plane in planes:
        if f.colour_noise:
            plane[:] = rng.randbytes(cw * ch).translate(bytes(88 + v * 80 // 255 for v in range(256)))
        elif f.bars:
            for row in range(0, ch):
                plane[row * cw : (row + 1) * cw] = bytes((128 + int(f.bars * 34 * math.sin(row / 9 + phase)),)) * cw
            phase += 2.1
    cmask = bytearray(cw * ch)
    for row in range(ch):
        cmask[row * cw : (row + 1) * cw] = mask[row * 2 * lw : row * 2 * lw + lw : 2][:cw]
    return bytes(luma) + bytes(planes[0]) + bytes(planes[1]), bytes(mask) + bytes(cmask) + bytes(cmask)


def _maps(f: _Frame, height: int) -> bytes:
    """`displace`'s horizontal map for one frame: 2 pixels wide (it is stretched), 128 is no shift."""

    def code(v: float) -> int:
        return 128 + max(-127, min(127, round(v)))

    luma = bytearray()
    for y in range(height):
        v = code(f.shift[y])
        luma += bytes((v, v))
    chroma = bytes(code(f.shift[y] / 2) for y in range(0, height, 2))
    return bytes(luma) + chroma + chroma


class _Y4m:
    """A raw video file ffmpeg reads with nothing told about it."""

    def __init__(self, path: str, width: int, height: int, rate: mediatime.Rate) -> None:
        self.path = path
        self._file = open(path, "wb")  # noqa: SIM115 (closed by close)
        fps = rate.fps
        self._file.write(
            f"YUV4MPEG2 W{width} H{height} F{fps.numerator}:{fps.denominator} Ip A1:1 C420mpeg2\n".encode()
        )

    def write(self, planes: bytes) -> None:
        self._file.write(b"FRAME\n" + planes)

    def close(self) -> None:
        self._file.close()


def _f(x: Fraction) -> str:
    return f"{float(x):.6f}"


_TINY = Fraction(1, 1000000)
# Every input of a filter that takes several must say the same of its colour, or ffmpeg converts one to match another:
# a map of line shifts "converted" to a colour matrix is a different map. (This labels; it changes no value.)
_TAGS = "setparams=range=tv:colorspace=bt709:color_primaries=bt709:color_trc=bt709"


def _union(spans: list[tuple[Fraction, Fraction]]) -> str:
    """An `enable` expression true inside any of the spans."""
    merged: list[list[Fraction]] = []
    for a, b in sorted(spans):
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return "+".join(f"between(t,{_f(a)},{_f(b - _TINY)})" for a, b in merged) or "0"


def _tag(s: Schedule, workdir: str, ext: str) -> str:
    """A name for this use of the effect: filter labels and files must differ even for two identical schedules."""
    h = hashlib.sha256(json.dumps(s.to_json(), sort_keys=True).encode()).hexdigest()[:8]
    n = 0
    while os.path.exists(os.path.join(workdir, f"vhs-{h}-{n}{ext}")):
        n += 1
    return f"{h}x{n}"


def _quote(path: str) -> str:
    """A path inside a filter option (as `focus` writes one)."""
    path = path.replace("\\", "/")
    if "'" not in path:
        return "'" + path.replace(":", "\\:") + "'"
    return "".join("\\\\\\" + c if c in "':,;[]=" else c for c in path)


def _current(s: Schedule) -> None:
    """ValueError for a schedule made by another version of this effect: its curves are not the ones the filters read."""
    if s.version != VERSION:
        raise ValueError(
            f"a vhs schedule of version {s.version} cannot be rendered by version {VERSION}: make it again with make_schedule"
        )


def video_filters(s: Schedule, width: int, height: int, workdir: str) -> list[str]:
    """The ffmpeg filters for `s`, for a yuv420p picture of `width` x `height` whose timestamps are the schedule's time.
    The displacement and paint files are written into `workdir`. The result is a chain with side branches (`;` and
    labels), to be joined with commas after one input and before one output."""
    _current(s)
    p = VhsParams.from_json(s.params)
    whole = [(s.origin, s.origin + s.duration)]
    spans = {k: [(e.start, e.end) for e in s.events if e.kind == k] for k in KINDS}
    cover = s.curves["cover"]
    buried = [(s.origin + s.rate.time_of(k), s.origin + s.rate.time_of(k + 1)) for k, c in enumerate(cover) if c > 0]
    hs = p.headswitch > 0 and p.headswitch_shift > 0
    wear = hs or p.tracking > 0 or p.field_jitter > 0
    # the frames the wear is on: all of them, except where it is easing from or to nothing
    presence = s.curves["presence"]
    seen = (
        [
            (s.origin + s.rate.time_of(k), min(s.origin + s.duration, s.origin + s.rate.time_of(k + 1)))
            for k, x in enumerate(presence)
            if x > 0.02
        ]
        if _varies(p)
        else whole
    )
    moved = spans["tear"] + spans["jitter"] + spans["crease"] + buried + (seen if wear else [])
    painted = (
        spans["tear"] + spans["static"] + spans["dropout"] + spans["crease"] + spans["roll"] + buried
        + (seen if p.tracking > 0 else [])
    )  # fmt: skip
    coloured = spans["colour"] + spans["luma"]
    screen = p.detail < 1 or p.lines or p.chroma_smear or p.scanlines or p.interlace
    if not (moved or painted or coloured or any(spans.values()) or p.chroma_shift or p.softness or p.noise or screen):
        return []

    tag = _tag(s, workdir, ".colour.cmd")
    base = os.path.join(workdir, f"vhs-{tag.replace('x', '-')}")
    lw, lh = max(4, width // 4) // 2 * 2, max(4, height // 2) // 2 * 2
    first = len(mediatime.Span(Fraction(0), s.origin).frames(s.rate)) if s.origin else 0
    # the frames inside the span, and no more: a side input longer than the picture would lengthen it
    frames = len(mediatime.Span(Fraction(0), s.origin + s.duration).frames(s.rate)) - first
    # only what a filter will read is written: a long edit's wear alone must not fill the disk
    shift_map = _Y4m(f"{base}.map.y4m", 2, height, s.rate) if moved else None
    layer = _Y4m(f"{base}.layer.y4m", lw, lh, s.rate) if painted else None
    mask = _Y4m(f"{base}.mask.y4m", lw, lh, s.rate) if painted else None
    # an echo's strength, a flat 2 x 2 mask a frame: the echo is blended in by it, luma only
    echoes = {i: f"{base}.echo{i}.y4m" for i, e in enumerate(s.events) if e.kind == "ghost"}
    echo_files = {i: _Y4m(path, 2, 2, s.rate) for i, path in echoes.items()}
    # how far the lagging field shows, a mask a frame: every other line, by which field is the older
    interlace_file = _Y4m(f"{base}.interlace.y4m", 2, height, s.rate) if p.interlace > 0 else None
    older = 0 if p.field_order == "tff" else 1
    no_lines = bytes(2 * height + 2 * (height // 2))
    blank_map = bytes((128,)) * (2 * height + 2 * (height // 2))
    blank = bytes(lw * lh) + bytes((128,)) * (lw * lh // 2)
    clear = bytes(lw * lh * 3 // 2)
    colours: list[str] = []
    rolls: list[str] = []
    # strengths that follow the heaviness frame by frame
    eased: dict[str, list[str]] = {"soft": [], "res": [], "scan": [], "shift": [], "smear": [], "noise": []}
    last_eased: dict[str, str] = {}
    last_colour = last_roll = ""
    for y4m in echo_files.values():
        if first:
            y4m.write(bytes(6))
    if interlace_file is not None and first:
        interlace_file.write(no_lines)
    if first:  # one neutral frame, which ffmpeg repeats up to where the effect starts
        if shift_map:
            shift_map.write(blank_map)
        if layer and mask:
            layer.write(blank)
            mask.write(clear)
    for k in range(frames):
        f = _frame(s, p, k, width, height, wear)
        now = s.rate.time_of(first + k)
        for i, y4m in echo_files.items():
            e = s.events[i]
            weight = 0.0
            if e.start <= now < e.end:
                level = e.attrs["level"] * _remaining(e.attrs, float((now - e.start) / (e.end - e.start)))
                weight = 1 - 1 / (1 + 0.8 * level * _at(s.curves["presence"], k))
            y4m.write(bytes((round(255 * weight),) * 4) + bytes(2))
        if interlace_file is not None:
            level = round(255 * p.interlace * _at(s.curves["presence"], k))
            rows = b"".join(bytes((level, level)) if y % 2 == older else bytes(2) for y in range(height))
            half = bytes(level if r % 2 == older else 0 for r in range(height // 2))
            interlace_file.write(rows + half + half)
        if shift_map:
            shift_map.write(_maps(f, height))
        if layer and mask:
            picture, alpha = _paint(s, f, k, lw, lh, height) if (f.marks or any(f.cover)) else (blank, clear)
            layer.write(picture)
            mask.write(alpha)
        hue, sat, bright = f"{f.hue:.2f}", f"{f.saturation:.3f}", f"{max(-10.0, min(10.0, f.brightness)):.3f}"
        at = f"{float(s.origin + s.rate.time_of(k)):.6f}"
        colour = (
            f"hue@h{tag} h {hue}, hue@h{tag} s {sat}, hue@h{tag} b {bright}, "
            f"chromashift@c{tag} cbh {f.lag}, chromashift@c{tag} crh {f.lag}"
        )
        if colour != last_colour:
            colours.append(f"{at} {colour};")
            last_colour = colour
        here, heavy = _at(s.curves["presence"], k), _at(s.curves["intensity"], k)
        for name, command in (
            # softer the heavier it is; at the middle setting, as asked
            (
                "shift",
                f"chromashift@w{tag} cbh {round(p.chroma_shift / 2 * here)}, chromashift@w{tag} crh {round(p.chroma_shift / 2 * here)}",
            ),
            ("smear", f"gblur@m{tag} sigma {max(0.01, p.chroma_smear * here):.3f}"),
            ("noise", f"blend@z{tag} all_opacity {1 - here:.3f}"),
            ("soft", f"gblur@s{tag} sigma {max(0.01, p.softness * here * (0.5 + heavy)):.3f}"),
            ("res", f"blend@l{tag} all_opacity {1 - here:.3f}"),
            ("scan", f"blend@n{tag} all_opacity {1 - here:.3f}"),
        ):
            if command != last_eased.get(name):
                eased[name].append(f"{at} {command};")
                last_eased[name] = command
        roll = f"crop@r{tag} y {f.roll}"
        if roll != last_roll:
            rolls.append(f"{at} {roll};")
            last_roll = roll
    end = f"{float(s.origin + s.duration):.6f}"
    colours.append(
        f"{end} hue@h{tag} h 0, hue@h{tag} s 1, hue@h{tag} b 0, chromashift@c{tag} cbh 0, chromashift@c{tag} crh 0;"
    )
    rolls.append(f"{end} crop@r{tag} y 0;")
    for out in (shift_map, layer, mask, interlace_file, *echo_files.values()):
        if out:
            out.close()
    still = _Y4m(f"{base}.still.y4m", 2, height, s.rate)  # no vertical displacement, ever
    still.write(blank_map)
    still.close()
    for name, lines in (("colour", colours), ("roll", rolls), *eased.items()):
        with open(f"{base}.{name}.cmd", "w") as handle:
            handle.write("\n".join(lines) + "\n")

    def commanded(name: str) -> str:
        # Right before the filters it drives, never further up the chain: a filter that takes several inputs holds frames
        # back, and a command sent past it would land on another frame (and not the same one on every run).
        return f"sendcmd=f={_quote(f'{base}.{name}.cmd')}"

    chain: list[str] = []
    lead = f"tpad=start={first - 1}:start_mode=clone," if first > 1 else ""

    def label(name: str) -> str:
        return f"[{name}{tag}]"

    def branch(main: str, others: list[str], join: str) -> None:
        """End the chain so far, make the side inputs, and join them to it with the filter `join`."""
        sides = "".join(label(f"{main}{i}_") for i in range(len(others)))
        made = ";".join(f"{other},{_TAGS}{label(f'{main}{i}_')}" for i, other in enumerate(others))
        chain.append(f"{_TAGS}{label(f'{main}in')};{made};{label(f'{main}in')}{sides}{join}")

    if spans["stutter"]:
        # the frames inside a stutter are dropped and `fps` fills the gap with the one before
        stuck = "+".join(f"between(t,{_f(a + s.rate.frame_s)},{_f(b - _TINY)})" for a, b in spans["stutter"])
        chain.append(f"select='not({stuck})'")
        chain.append(f"fps={s.rate.fps.numerator}/{s.rate.fps.denominator}")
    if shift_map:
        stretch = f"scale=w={width}:h={height}:flags=neighbor"
        branch(
            "d",
            [f"movie={_quote(shift_map.path)},{lead}{stretch}", f"movie={_quote(still.path)},{stretch}"],
            f"displace=edge=smear:enable='{_union(moved)}'",
        )
    if spans["roll"]:
        chain.append(
            f"split{label('r1')}{label('r2')};{label('r1')}{label('r2')}vstack,{commanded('roll')},"
            f"crop@r{tag}=w={width}:h={height}:x=0:y=0"
        )
    for i, path in echoes.items():
        e = s.events[i]
        off, vertical = e.attrs["offset"] // 2 * 2, e.attrs["vertical"]  # even: chroma is half size
        if vertical:
            echo = f"crop=w=iw:h=ih-{off}:x=0:y=0,pad=w=iw:h=ih+{off}:x=0:y={off},fillborders=top={off}:mode=smear"
        else:
            echo = f"crop=w=iw-{off}:h=ih:x=0:y=0,pad=w=iw+{off}:h=ih:x={off}:y=0,fillborders=left={off}:mode=smear"
        one, two, late, weight = label(f"g{i}a"), label(f"g{i}b"), label(f"g{i}c"), label(f"g{i}m")
        # the echo's strength each frame is a flat mask read beside the picture: no command has to land on the right frame
        chain.append(
            f"{_TAGS},split{one}{two};{two}{echo},{_TAGS}{late};"
            f"movie={_quote(path)},{lead}scale=w={width}:h={height}:flags=neighbor,{_TAGS}{weight};"
            f"{one}{late}{weight}maskedmerge=enable='{_union([(e.start, e.end)])}'"
        )
    if coloured:
        gate = _union(coloured)
        chain.append(commanded("colour"))
        chain.append(f"hue@h{tag}=h=0:s=1:b=0:enable='{gate}'")
        chain.append(f"chromashift@c{tag}=cbh=0:crh=0:enable='{gate}'")
    if layer and mask:
        stretch = f"scale=w={width}:h={height}:flags=bilinear"
        branch(
            "m",
            [
                f"movie={_quote(layer.path)},{lead}{stretch}",
                f"movie={_quote(mask.path)},{lead}scale=w={width}:h={height}:flags=neighbor",
            ],
            f"maskedmerge=enable='{_union(painted)}'",
        )
    gate = _union(seen)
    if p.chroma_shift > 0:
        sh = round(p.chroma_shift / 2)
        chain.append(commanded("shift"))
        chain.append(f"chromashift@w{tag}=cbh={sh}:crh={sh}:enable='{gate}'")
    if p.softness > 0:
        chain.append(commanded("soft"))
        chain.append(f"gblur@s{tag}=sigma={p.softness}:sigmaV=0.01:enable='{gate}'")
    if p.chroma_smear > 0:
        chain.append(commanded("smear"))
        chain.append(f"gblur@m{tag}=sigma={p.chroma_smear}:sigmaV=0.01:planes=6:enable='{gate}'")
    if p.detail < 1 or 0 < p.lines < height:
        # fewer samples across (and, asked, fewer lines, each drawn twice or more), blended in by how much is there
        across = max(2, round(width * p.detail / 2) * 2)
        down = max(2, p.lines // 2 * 2) if 0 < p.lines < height else height
        small = f"scale=w={across}:h={down}:flags=area,scale=w={width}:h={down}:flags=bicubic"
        if down != height:
            small += f",scale=w={width}:h={height}:flags=neighbor"
        one, two, low = label("l1"), label("l2"), label("l3")
        chain.append(
            f"{commanded('res')},{_TAGS},split{one}{two};{two}{small},{_TAGS}{low};{one}{low}"
            f"blend@l{tag}=all_mode=normal:all_opacity=0:enable='{gate}'"
        )
    if interlace_file is not None:
        # one field is a frame behind: movement combs, stillness does not. How far is a mask read beside the picture
        one, two, three = label("i1"), label("i2"), label("i5")
        late, behind, weight = label("i3"), label("i6"), label("i4")
        # the frame before, kept as long as the picture (the extra frame `tpad` adds would lengthen it, and a mask merge
        # has no `shortest`): a blend of the two with nothing of the top, ended by the shorter
        chain.append(
            f"{_TAGS},split=3{one}{two}{three};{two}tpad=start=1:start_mode=clone{late};"
            f"{three}{late}blend=all_mode=normal:all_opacity=0:shortest=1,{_TAGS}{behind};"
            f"movie={_quote(interlace_file.path)},{lead}scale=w={width}:h={height}:flags=neighbor,{_TAGS}{weight};"
            f"{one}{behind}{weight}maskedmerge=enable='{_union(seen)}'"
        )
    if p.scanlines > 0:
        # luma only (a dark line drawn on all three planes would drain the colour), with the light the gaps take given
        # back to the lines, so the picture does not dim
        spacing = p.scanline_spacing or 2 * max(1, round(height / 576))
        spacing = max(2, spacing)
        thick = spacing // 2
        gain = 1 / (1 - p.scanlines * thick / spacing * 0.8)
        lit = f"16+max(0,A-16)*{gain:.4f}"
        mix = f"min(235,if(lt(mod(Y,{spacing}),{thick}),16+max(0,A-16)*{(1 - p.scanlines) * gain:.4f},{lit}))"
        one, two, lined = label("n1"), label("n2"), label("n3")
        chain.append(
            f"{commanded('scan')},split{one}{two};{two}split{label('n4')}{label('n5')};{label('n4')}{label('n5')}"
            f"blend=c0_expr='{mix}':c1_expr='A':c2_expr='A'{lined};{one}{lined}"
            f"blend@n{tag}=all_mode=normal:all_opacity=0:enable='{gate}'"
        )
    if p.noise > 0:
        one, two, grain = label("z1"), label("z2"), label("z3")
        chain.append(
            f"{commanded('noise')},{_TAGS},split{one}{two};"
            f"{two}noise=c0s={round(p.noise)}:c0f=t+u:c0_seed={s.seed % 2**31},{_TAGS}{grain};{one}{grain}"
            f"blend@z{tag}=all_mode=normal:all_opacity=0:enable='{gate}'"
        )
    return chain


# --- sound -----------------------------------------------------------------------------------------------------------


def has_sound(s: Schedule) -> bool:
    """A transition with every fault switched off still buries the picture, and its sound with it."""
    return bool(s.params["audio"]) and (any(e.kind != "cut" for e in s.events) or any(s.curves["cover"]))


def audio_wav(s: Schedule, path: str, sample_rate: int = 48000, level_db: float = 0.0) -> bool:
    """Write the sound of the events as a mono 16-bit WAV that runs from time 0 of whatever the effect is on to the end
    of the effect (`s.origin + s.duration`), silent before the effect starts, so it mixes in with no delay of its own;
    say whether there is anything to mix (False when the settings turn sound off or there are no events; no file).
    `level_db` is added to the settings' level (how loud the footage is, when it is followed)."""
    _current(s)
    p = VhsParams.from_json(s.params)
    if not has_sound(s):
        return False
    n = round((s.origin + s.duration) * sample_rate)
    first_frame = len(mediatime.Span(Fraction(0), s.origin).frames(s.rate)) if s.origin else 0  # the picture's own
    mixed = array.array("f", bytes(4 * n))
    for e in s.events:
        i0 = round(e.start * sample_rate)
        i1 = min(n, round(e.end * sample_rate))
        if e.kind in ("cut", "ghost") or i1 <= i0 or i0 < 0:
            continue
        rng = random.Random(e.attrs["seed"] * 104729)  # noqa: S311 (the sound of static, not a secret)
        strength = e.intensity
        phase = held = 0.0

        def wow(tt: float) -> float:
            """The pitch wobbling about its note, 7 times a second, as deep as `warble` says."""
            return 1 + 0.35 * p.warble * math.sin(2 * math.pi * 7 * tt)

        loop = [rng.random() * 2 - 1 for _ in range(sample_rate // 25)] if e.kind == "stutter" else []
        for k in range(i1 - i0):
            tt = k / sample_rate
            attack = min(1.0, tt / 0.004)
            white = rng.random() * 2 - 1
            if e.kind == "roll":
                phase += 2 * math.pi * p.thump_hz * (1 + 0.6 * tt / ((i1 - i0) / sample_rate)) / sample_rate * wow(tt)
                v = 0.7 * math.sin(phase) * math.exp(-tt * 3) + p.hiss * 0.15 * white
            elif e.kind == "static":
                v = p.hiss * (0.5 + strength) * white
            elif e.kind == "tear":
                held += 0.35 * (white - held)
                v = 0.55 * strength * held * attack
            elif e.kind == "dropout":
                # clicks and short bursts, as the heads lose the tape
                if k % (sample_rate // 50) == 0:
                    held = 1.0 if rng.random() < 0.5 else 0.0
                v = 0.45 * strength * held * white * math.exp(-(k % (sample_rate // 50)) / 90)
            elif e.kind == "jitter":
                v = (
                    0.16
                    * strength
                    * math.copysign(
                        1.0, math.sin(2 * math.pi * 100 * tt + 6 * p.warble * math.sin(2 * math.pi * 7 * tt))
                    )
                    * attack
                )
            elif e.kind == "crease":
                v = 0.4 * strength * white * abs(math.sin(2 * math.pi * 23 * tt))
            elif e.kind == "stutter":
                v = 0.3 * strength * loop[k % len(loop)]
            else:  # colour and level faults: a mains hum that swells
                v = (
                    0.14
                    * strength
                    * math.sin(2 * math.pi * 50 * tt + 4 * p.warble * math.sin(2 * math.pi * 7 * tt))
                    * (0.6 + 0.4 * math.sin(tt * 17))
                    * attack
                )
            frame = int((i0 + k) / sample_rate * float(s.rate.fps)) - first_frame
            mixed[i0 + k] += v * _remaining(e.attrs, k / (i1 - i0)) * _at(s.curves["presence"], frame)
    first = round(s.origin * sample_rate)
    per_frame = sample_rate / float(s.rate.fps)
    rng = random.Random(s.seed * 32452843)  # noqa: S311
    for k, cover in enumerate(s.curves["cover"]):
        if cover > 0:
            for i in range(first + round(k * per_frame), min(n, first + round((k + 1) * per_frame))):
                mixed[i] += 0.8 * cover * (rng.random() * 2 - 1)
    gain = 10 ** ((p.audio_gain_db + level_db) / 20) * 32767
    pcm = array.array("h", (max(-32767, min(32767, round(v * gain))) for v in mixed))
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm.tobytes())
    return True


def audio_filters(s: Schedule, workdir: str) -> list[str]:
    """What happens to the footage's own sound: it is lost as the picture is buried. (It is not pitch-warbled: ffmpeg's
    `vibrato` gives different samples on identical runs on some builds, so a render could not repeat; `warble` is in the
    generated sound instead.)"""
    _current(s)
    p = VhsParams.from_json(s.params)
    if not p.audio:
        return []
    out: list[str] = []
    cover = s.curves["cover"]
    if any(cover):
        tag = _tag(s, workdir, ".acmd")
        path = os.path.join(workdir, f"vhs-{tag.replace('x', '-')}.acmd")
        lines: list[str] = []
        last = ""
        for k, c in enumerate(cover):
            v = f"{max(0.0, 1 - c):.3f}"
            if v != last:
                lines.append(f"{float(s.origin + s.rate.time_of(k)):.6f} volume@v{tag} volume {v};")
                last = v
        lines.append(f"{float(s.origin + s.duration):.6f} volume@v{tag} volume 1;")
        with open(path, "w") as f:
            f.write("\n".join(lines) + "\n")
        out += [f"asendcmd=f={_quote(path)}", f"volume@v{tag}=1:eval=frame"]
    return out


def describe() -> dict[str, Any]:
    return {"name": NAME, "version": VERSION, "kinds": list(KINDS), "schema": [f.to_json() for f in VhsParams.schema()]}
