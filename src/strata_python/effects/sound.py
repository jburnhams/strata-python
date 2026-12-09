"""Sound-only effects, as timeline items of their own: `gain` (mute, duck or lift the sound under it) and `hiss` (steady tape hiss).

Why they exist: a picture effect that comes with sound (the pause, VHS damage) should not hide that sound inside itself. An editor
puts the picture effect and these on the timeline as separate, linked items, so the person can tune the hiss, drop the mute, or
move one above the other. They follow the same shape as every effect here: settings declared once, a schedule (one event for the
stretch), and renderers that only read it. They touch no picture (`video_filters` of an item that has only these is empty).
"""

from __future__ import annotations

import array
import random
import wave
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from strata_python import mediatime
from strata_python.effects.params import Params, param
from strata_python.effects.schedule import Event, Schedule

GAIN = "gain"
HISS = "hiss"
VERSION = 1


@dataclass(frozen=True, kw_only=True)
class GainParams(Params):
    mute: bool = param(
        False, "Mute", help="Silence the sound under this item (the level below is then ignored)", group="Level"
    )
    gain_db: float = param(
        -24.0, "Level change", min=-60, max=12, step=1, unit="dB", help="Quieter (negative) or louder", group="Level"
    )
    fade: float = param(
        0.05, "Fade", min=0, max=5, step=0.05, unit="s", help="How long the change takes at each end", group="Level"
    )


@dataclass(frozen=True, kw_only=True)
class HissParams(Params):
    level_db: float = param(-18.0, "Level", min=-60, max=6, step=1, unit="dB", group="Hiss")
    amount: float = param(
        0.5, "Amount", min=0, max=1, step=0.05, help="Hiss against a quieter hum underneath", group="Hiss"
    )
    bright: float = param(
        0.6, "Brightness", min=0, max=1, step=0.05, help="0 a soft rush, 1 a thin bright hiss", group="Hiss"
    )
    fade: float = param(0.05, "Fade", min=0, max=5, step=0.05, unit="s", group="Hiss")


def _one(effect: str, params: dict[str, Any], seed: int, duration: Fraction, rate: mediatime.Rate) -> Schedule:
    return Schedule(effect, VERSION, seed, rate, duration, params, (Event(effect, Fraction(0), duration, 1.0, {}),), {})


def gain_schedule(p: GainParams, seed: int, duration: Fraction, rate: mediatime.Rate) -> Schedule:
    return _one(GAIN, p.to_json(), seed, duration, rate)


def hiss_schedule(p: HissParams, seed: int, duration: Fraction, rate: mediatime.Rate) -> Schedule:
    return _one(HISS, p.to_json(), seed, duration, rate)


def audio_filters(s: Schedule) -> list[str]:
    """`gain`: one volume expression over the stretch, with fades in and out of the change. `hiss` processes nothing."""
    if s.effect != GAIN:
        return []
    p = GainParams.from_json(s.params)
    a, b = float(s.origin), float(s.origin + s.duration)
    target = 0.0 if p.mute else 10 ** (p.gain_db / 20)
    f = max(p.fade, 1e-3)
    # 1 outside, `target` inside, easing linearly over `fade` seconds at each end (a mute is silent from its first sample on)
    inside = f"min(1,min((t-{a:.6f})/{f:.4f},({b:.6f}-t)/{f:.4f}))"
    return [f"volume=volume='if(between(t,{a:.6f},{b:.6f}),1+({target:.5f}-1)*max(0,{inside}),1)':eval=frame"]


def has_sound(s: Schedule) -> bool:
    """Both processing the sound (a gain) and generating it (hiss) take part in the render's sound pass."""
    return True


def hiss_into(
    mixed: array.array[float], first: int, n: int, amount: float, bright: float, seed: int, rate: int
) -> None:
    """Add steady hiss to `mixed[first:n]`: bright noise (a one-pole filter of white noise) over a faint 50 Hz hum."""
    rng = random.Random(seed * 15485863)  # noqa: S311 (the sound of hiss, not a secret)
    held = 0.0
    k = 0.15 + 0.8 * bright
    for i in range(first, n):
        held += k * ((rng.random() * 2 - 1) - held)
        mixed[i] += amount * 0.5 * held
    if amount < 1:
        import math

        for i in range(first, n):
            mixed[i] += (1 - amount) * 0.02 * math.sin(2 * math.pi * 50 * (i - first) / rate)


def audio_wav(s: Schedule, path: str, sample_rate: int = 48000, level_db: float = 0.0) -> bool:
    """A mono WAV from time 0 to the end of the stretch, silent before it and faded at its ends; False for `gain`."""
    if s.effect != HISS:
        return False
    p = HissParams.from_json(s.params)
    n = round((s.origin + s.duration) * sample_rate)
    first = round(s.origin * sample_rate)
    # Only the stretch is made in memory; the silence before it (a late item would otherwise cost a gigabyte) is written in chunks.
    mixed = array.array("f", bytes(4 * (n - first)))
    hiss_into(mixed, 0, n - first, p.amount, p.bright, s.seed, sample_rate)
    ramp = max(1, round(p.fade * sample_rate))
    gain = 10 ** ((p.level_db + level_db) / 20) * 32767
    last = n - first - 1
    for i in range(n - first):
        mixed[i] *= min(1.0, i / ramp, (last - i) / ramp)
    pcm = array.array("h", (max(-32767, min(32767, round(v * gain))) for v in mixed))
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        silence = bytes(2 * 65536)
        for done in range(0, first, 65536):
            w.writeframes(silence[: 2 * min(65536, first - done)])
        w.writeframes(pcm.tobytes())
    return True
