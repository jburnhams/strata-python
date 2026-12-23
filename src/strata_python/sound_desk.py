"""Marks for the sound mixer board in strata-react (learning-research `sound_desk`): match a tune's speed and loudness,
or change one of the two and keep the other.

Speed is beats a minute, loudness a gain from 0 to 1, each judged on a ratio because that is how it is heard. The
tolerances are a school-task default (a tenth in speed, 3 dB in loudness), not a measured just-noticeable difference.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

from .exercises import Verdict

__all__ = ["Change", "Mix", "check_mix", "check_remix"]

Change = Literal["faster", "slower", "louder", "quieter"]
TEMPO_TOLERANCE = 0.1  # of the target's speed
VOLUME_TOLERANCE_DB = 3.0


@dataclass(frozen=True)
class Mix:
    """A setting of the desk."""

    tempo: float
    volume: float


def _speed(made: float, target: float) -> int:
    """-1 too slow, 0 near enough, 1 too fast."""
    if not (math.isfinite(made) and made > 0 and target > 0):
        raise ValueError("a tempo is a positive number")
    off = made / target - 1
    return 0 if abs(off) <= TEMPO_TOLERANCE + 1e-9 else (1 if off > 0 else -1)


def _loudness(made: float, target: float) -> int:
    if not (math.isfinite(made) and 0 <= made <= 1 and 0 < target <= 1):
        raise ValueError("a volume is from 0 to 1, and a tune to match is not silent")
    if made == 0:
        return -1
    off = 20 * math.log10(made / target)
    return 0 if abs(off) <= VOLUME_TOLERANCE_DB + 1e-9 else (1 if off > 0 else -1)


def check_mix(made: Mix, heard: Mix) -> Verdict:
    """Reproduce what was heard, each control judged on its own: `tempo`, `volume` or `both` is wrong."""
    tempo = _speed(made.tempo, heard.tempo) == 0
    volume = _loudness(made.volume, heard.volume) == 0
    if tempo and volume:
        return Verdict(True, 1.0)
    reason = "both" if not (tempo or volume) else "tempo" if not tempo else "volume"
    return Verdict(False, (tempo + volume) / 2, reason)


def check_remix(made: Mix, before: Mix, change: Change) -> Verdict:
    """Change one thing from `before` and keep the other. `unchanged`, `wrong_way` (the asked one) or `also_changed`."""
    speed, loud = _speed(made.tempo, before.tempo), _loudness(made.volume, before.volume)
    if change in ("faster", "slower"):
        moved, kept, want = speed, loud, 1 if change == "faster" else -1
    else:
        moved, kept, want = loud, speed, 1 if change == "louder" else -1
    score = ((moved == want) + (kept == 0)) / 2
    if moved == want and kept == 0:
        return Verdict(True, 1.0)
    reason = "unchanged" if moved == 0 else "wrong_way" if moved != want else "also_changed"
    return Verdict(False, score, reason)
