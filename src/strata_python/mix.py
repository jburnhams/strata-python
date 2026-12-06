"""Joining tracks into one seamless mix, the way a DJ does: order them so neighbours suit each other, plan each hand-over on the bar
lines, and render it with ffmpeg (strata-tunes needed this; any app that joins audio wants the same answer).

A model finds what is in each track (strata-models' `music-analysis` role: tempo, beat and bar positions, key, loudness, where the
sound starts and ends); this module decides what to do with it and has no model in it, so it is plain arithmetic that tests run on
synthetic tracks:

    tracks = [Analysis.from_json(j) for j in results]            # one per file, same order as `paths`
    order = order_tracks(tracks)                                  # indexes, best path: close tempo, a neighbouring key, a small energy step
    plan = plan_mix([tracks[i] for i in order], MixOptions())     # who plays from where to where, at what speed and gain, and each hand-over
    render(plan, [paths[i] for i in order], "mix.flac")           # one file; no gap, no silence between tracks

Why it is shaped like this:

* **Tempo.** A hand-over is beatmatched only when both tracks can play at one tempo without stretching either further than
  `max_stretch` (6% by default: past that, pitch and timing artefacts are heard). Tracks are grouped into runs that share one playing
  tempo; a run ends where the next track cannot join, and that hand-over is a longer plain crossfade with no beat grid (a DJ's "fade,
  don't mix"). A track at half or double the tempo is folded (70 and 140 BPM are the same groove).
* **Bars.** The incoming track enters on its first bar line and the outgoing one leaves on one of its own, so kicks land together for
  the whole overlap. The overlap is `MixOptions.bars` bars long (8 by default), shortened for a track too short to hold it.
* **Bass swap.** Two kicks at once is mud, so by default the bass of the incoming track enters half-way through the overlap and the
  outgoing bass leaves then; the rest of both fades as an equal-power curve.
* **Level.** Every track is brought to `target_lufs` (gain limited to +-`max_gain_db`) before it is mixed, so a quiet track does not
  vanish into a loud one; the sum goes through a limiter.
* **Order.** The cost between two tracks is the tempo gap (log scale, folded), the distance on the Camelot wheel (same, one step round
  the wheel, or the relative major/minor are the harmonic mixes) and the jump in energy; the path is the cheapest of a nearest-neighbour
  walk from every start improved by 2-opt. It is exact for nothing and fine for a playlist of tens.

Time is float seconds: the bar lines come from an analysis that is itself accurate to a few ms, so the exact `mediatime` rationals would
be false precision here. Standard library only; rendering needs ffmpeg (`media.configure` and `media.tool`)."""

from __future__ import annotations

import math
import os
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

from strata_python import media

__all__ = [
    "Analysis",
    "Handover",
    "MixError",
    "MixOptions",
    "MixPlan",
    "Segment",
    "camelot",
    "camelot_distance",
    "filter_graph",
    "order_tracks",
    "plan_mix",
    "render",
    "transition_cost",
]


class MixError(ValueError):
    """A set of tracks that cannot be mixed (none, or an analysis that is missing what the plan needs)."""


@dataclass(frozen=True)
class Analysis:
    """What the analysis found in one track. Times are seconds in the original file.

    `downbeats` are the bar lines (every fourth beat, the first of a bar); `start_s` and `end_s` are where sound begins and last is heard,
    so leading and trailing silence is never mixed. `energy` is 0..1 (loudness and brightness of the track as a whole); `key` is a Camelot
    code ("8A" is A minor, "8B" C major) or None where no key was found (a drum loop)."""

    duration: float
    bpm: float
    downbeats: tuple[float, ...]
    lufs: float
    start_s: float
    end_s: float
    energy: float = 0.5
    key: str | None = None

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> Analysis:
        """Read the analysis the service sends; fields it adds later are ignored."""
        if "bpm" in data and data["bpm"] is None:
            raise MixError("no steady beat was found in this track, so it cannot be mixed")
        try:
            a = cls(
                duration=float(data["duration"]),
                bpm=float(data["bpm"]),
                downbeats=tuple(float(x) for x in data.get("downbeats", ())),
                lufs=float(data["lufs"]),
                start_s=float(data.get("start_s", 0.0)),
                end_s=float(data.get("end_s", data["duration"])),
                energy=float(data.get("energy", 0.5)),
                key=data.get("key"),
            )
        except (KeyError, TypeError, ValueError) as e:
            raise MixError(f"the analysis lacks what a mix needs ({e!r})") from None
        if not (a.bpm > 0 and a.duration > 0 and a.end_s > a.start_s):
            raise MixError("the analysis has no tempo or no sound")
        return a

    def to_json(self) -> dict[str, Any]:
        d = asdict(self)
        d["downbeats"] = list(self.downbeats)
        return d


# ---- Camelot wheel ------------------------------------------------------------------------------------------------------------------------
_MAJOR = {"C": 8, "G": 9, "D": 10, "A": 11, "E": 12, "B": 1, "F#": 2, "C#": 3, "G#": 4, "D#": 5, "A#": 6, "F": 7}
_FLAT = {"Db": "C#", "Eb": "D#", "Gb": "F#", "Ab": "G#", "Bb": "A#", "Cb": "B"}


def camelot(tonic: str, mode: str) -> str:
    """The Camelot code of a key: ("A", "minor") is "8A", ("C", "major") "8B". Flats are read as sharps."""
    t = _FLAT.get(tonic, tonic)
    if t not in _MAJOR or mode not in ("major", "minor"):
        raise MixError(f"not a key: {tonic} {mode}")
    n = _MAJOR[t]
    if mode == "major":
        return f"{n}B"
    return f"{(n - 3 - 1) % 12 + 1}A"  # the minor key whose relative major is `t`: three steps round the wheel


def camelot_distance(a: str | None, b: str | None) -> int:
    """Steps between two keys on the wheel: 0 same, 1 a neighbour or the relative major/minor, up to 7. An unknown key is 3 from everything,
    which orders it after the compatible ones and before the clashing ones."""
    if a is None or b is None:
        return 3
    na, nb = int(a[:-1]), int(b[:-1])
    ring = abs(na - nb)
    return min(ring, 12 - ring) + (0 if a[-1] == b[-1] else 1)


# ---- order ------------------------------------------------------------------------------------------------------------------------------------
def _fold(bpm: float, to: float) -> float:
    """`bpm` or half or double of it, whichever is nearest `to` on a log scale."""
    return min((bpm * f for f in (0.5, 1.0, 2.0)), key=lambda v: abs(math.log(v / to)))


def transition_cost(a: Analysis, b: Analysis) -> float:
    """How hard going from `a` to `b` is: 0 is a perfect mix. Tempo gap (a 6% gap costs 1), key distance (0 to 7, each 0.3) and the jump in
    energy (a whole range costs 1)."""
    tempo = abs(math.log(_fold(b.bpm, a.bpm) / a.bpm)) / math.log(1.06)
    return tempo + 0.3 * camelot_distance(a.key, b.key) + abs(a.energy - b.energy)


def order_tracks(tracks: Sequence[Analysis], *, first: int | None = None) -> list[int]:
    """Indexes of `tracks` in the order that mixes best. The path opens on its calmer end unless `first` names the start."""
    n = len(tracks)
    if n == 0:
        return []
    cost = [[transition_cost(a, b) for b in tracks] for a in tracks]

    def total(p: Sequence[int]) -> float:
        return sum(cost[p[i]][p[i + 1]] for i in range(len(p) - 1))

    def walk(start: int) -> list[int]:
        path, left = [start], set(range(n)) - {start}
        while left:
            nxt = min(sorted(left), key=lambda j: cost[path[-1]][j])
            path.append(nxt)
            left.discard(nxt)
        return path

    def improve(path: list[int], fixed_first: bool) -> list[int]:
        best = total(path)
        again = True
        while again:
            again = False
            for i in range(1 if fixed_first else 0, n - 1):
                for j in range(i + 1, n):
                    cand = [*path[:i], *reversed(path[i : j + 1]), *path[j + 1 :]]
                    c = total(cand)
                    if c < best - 1e-9:
                        path, best, again = cand, c, True
        return path

    if first is not None:
        if not 0 <= first < n:
            raise MixError(f"there is no track {first}")
        return improve(walk(first), True)
    best = min((improve(walk(s), False) for s in range(n)), key=lambda p: (round(total(p), 9), p))
    # The cost is the same walked either way, so open on the calmer end.
    return best[::-1] if tracks[best[0]].energy > tracks[best[-1]].energy else best


# ---- plan --------------------------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class MixOptions:
    """How to mix. The defaults are a club's: 8 bars, bass swapped, -14 LUFS."""

    bars: int = 8  # the overlap of a beatmatched hand-over, in bars of the playing tempo
    plain_fade_s: float = 8.0  # the crossfade where the tempos are too far apart to match
    max_stretch: float = 0.06  # how far a track may be sped up or slowed down (0.06 is 6%)
    bass_swap: bool = True
    target_lufs: float = -14.0
    max_gain_db: float = 12.0
    min_solo_bars: int = 4  # a track plays alone this long between hand-overs where it can
    final_fade_s: float = 4.0


@dataclass(frozen=True)
class Segment:
    """One track's part of the mix: source seconds `start`..`end` played at `speed` (1.0 is its own tempo), `gain_db` louder, beginning at
    `at` seconds of the mix. `fade_in` and `fade_out` are the lengths (seconds of the mix) of the hand-overs at its two ends."""

    track: int
    start: float
    end: float
    speed: float
    gain_db: float
    at: float
    fade_in: float
    fade_out: float
    bass_swap_in: bool = False
    bass_swap_out: bool = False

    @property
    def length(self) -> float:
        """Seconds this segment lasts in the mix."""
        return (self.end - self.start) / self.speed


@dataclass(frozen=True)
class Handover:
    """The meeting of segment `index` and the next: when it starts and how long, and whether the beats are matched."""

    index: int
    at: float
    seconds: float
    beatmatched: bool


@dataclass(frozen=True)
class MixPlan:
    segments: tuple[Segment, ...]
    handovers: tuple[Handover, ...] = ()
    tempo: dict[int, float] = field(default_factory=dict[int, float])  # segment index -> the tempo it plays at (BPM)

    @property
    def duration(self) -> float:
        """Length of the finished mix in seconds."""
        return max((s.at + s.length for s in self.segments), default=0.0)


def _gain(a: Analysis, o: MixOptions) -> float:
    return max(-o.max_gain_db, min(o.max_gain_db, o.target_lufs - a.lufs))


def _runs(tracks: Sequence[Analysis], o: MixOptions) -> list[tuple[int, int, float]]:
    """Maximal runs of tracks that can share one tempo: (first, last, tempo). The tempo is the middle (geometric) of what every member can
    reach, so none is stretched more than it needs."""
    runs: list[tuple[int, int, float]] = []
    i = 0
    while i < len(tracks):
        lo, hi = tracks[i].bpm / (1 + o.max_stretch), tracks[i].bpm * (1 + o.max_stretch)
        j = i
        ref = tracks[i].bpm
        while j + 1 < len(tracks):
            b = _fold(tracks[j + 1].bpm, ref)
            nlo, nhi = max(lo, b / (1 + o.max_stretch)), min(hi, b * (1 + o.max_stretch))
            if nlo > nhi:
                break
            lo, hi, j = nlo, nhi, j + 1
        runs.append((i, j, math.sqrt(lo * hi)))
        i = j + 1
    return runs


def _bar_at_or_after(t: float, bars: Sequence[float]) -> int | None:
    for k, d in enumerate(bars):
        if d >= t - 0.05:
            return k
    return None


def plan_mix(tracks: Sequence[Analysis], options: MixOptions | None = None) -> MixPlan:
    """The segments and hand-overs that join `tracks` in the order given into one mix with no gap. Raises MixError for no tracks."""
    o = options or MixOptions()
    if not tracks:
        raise MixError("there are no tracks to mix")
    n = len(tracks)
    speed = [1.0] * n
    tempo_of = [t.bpm for t in tracks]
    match = [False] * (n - 1)  # is the hand-over after track i beatmatched
    for first, last, tempo in _runs(tracks, o):
        if last == first:
            continue
        ref = tracks[first].bpm
        for i in range(first, last + 1):
            speed[i] = tempo / _fold(tracks[i].bpm, ref)  # the tempo a listener hears is the folded one times the speed
            tempo_of[i] = tempo
            if i < last:
                match[i] = True
    segs: list[Segment] = []
    overs: list[Handover] = []
    at = 0.0
    start = tracks[0].start_s
    for i, a in enumerate(tracks):
        sp = speed[i]
        fade_in = overs[-1].seconds if overs else 0.0
        if i == n - 1:
            segs.append(Segment(i, start, a.end_s, sp, _gain(a, o), at, fade_in, 0.0, bass_swap_in=_swap_in(overs, o)))
            break
        b = tracks[i + 1]
        found = _matched(a, b, start, fade_in, sp, speed[i + 1], tempo_of[i], o) if match[i] else None
        if found is not None:
            out_at, overlap, kb = found
            segs.append(
                Segment(
                    i,
                    start,
                    out_at + overlap * sp,
                    sp,
                    _gain(a, o),
                    at,
                    fade_in,
                    overlap,
                    _swap_in(overs, o),
                    o.bass_swap,
                )
            )
            at += (out_at - start) / sp
            overs.append(Handover(i, at, overlap, True))
            start = b.downbeats[kb]
            continue
        # A plain crossfade: b's own sound begins as a's last is heard.
        # Never longer than half of what either track has left to play, or the next segment would start before the mix does.
        fade = min(o.plain_fade_s, (a.end_s - start) / sp / 2, (b.end_s - b.start_s) / speed[i + 1] / 2)
        segs.append(Segment(i, start, a.end_s, sp, _gain(a, o), at, fade_in, fade, bass_swap_in=_swap_in(overs, o)))
        at += (a.end_s - start) / sp - fade
        overs.append(Handover(i, at, fade, False))
        start = b.start_s
    return MixPlan(tuple(segs), tuple(overs), {k: tempo_of[s.track] for k, s in enumerate(segs)})


def _swap_in(overs: list[Handover], o: MixOptions) -> bool:
    return bool(overs) and overs[-1].beatmatched and o.bass_swap


def _matched(
    a: Analysis, b: Analysis, start: float, fade_in: float, sp: float, sp_b: float, tempo: float, o: MixOptions
) -> tuple[float, float, int] | None:
    """Where `a` hands over to `b` on the bar lines: (the bar of `a` to leave on, the overlap in seconds of the mix, the bar of `b` to
    enter on), or None when the tracks have no room for it (the caller then crossfades plainly)."""
    kb = _bar_at_or_after(b.start_s, b.downbeats)
    if kb is None:
        return None
    bar = 4 * 60 / tempo
    earliest = _bar_at_or_after(start + (fade_in + o.min_solo_bars * bar) * sp, a.downbeats)
    if earliest is None:
        earliest = _bar_at_or_after(start + fade_in * sp, a.downbeats)
    if earliest is None:
        return None
    room = (b.end_s - b.downbeats[kb]) / sp_b  # what `b` has to play from its entry bar, in seconds of the mix
    overlap = min(o.bars * bar, room)
    while overlap >= 2 * bar:
        fits = [
            d
            for d in a.downbeats[earliest:]
            if d + overlap * sp <= a.end_s + 0.05 and _aligned(a, b, d, kb, overlap, sp, sp_b)
        ]
        if fits:
            return fits[-1], overlap, kb
        overlap /= 2
    return None


def _aligned(a: Analysis, b: Analysis, ka_at: float, kb: int, overlap: float, sp: float, sp_b: float) -> bool:
    """Do the two bar grids keep step over the overlap at their constant speeds? Equal BPM does not say so: tracked grids drift. The
    mean bar length each track has across the window, in mix seconds, must agree within 3%; a window with fewer than two bars on
    either side has nothing to compare and passes."""

    def mean_bar(downbeats: Sequence[float], first: float, seconds: float, speed: float) -> float | None:
        inside = [d for d in downbeats if first - 0.05 <= d <= first + seconds * speed + 0.05]
        if len(inside) < 2:
            return None
        return (inside[-1] - inside[0]) / (len(inside) - 1) / speed

    ma = mean_bar(a.downbeats, ka_at, overlap, sp)
    mb = mean_bar(b.downbeats, b.downbeats[kb], overlap, sp_b)
    return ma is None or mb is None or abs(ma - mb) <= 0.03 * ma


# ---- render ------------------------------------------------------------------------------------------------------------------------------------
_CROSSOVER_HZ = 200


def _atempo(speed: float) -> str:
    """ffmpeg's atempo takes 0.5 to 100; a speed of exactly 1 needs none."""
    return "" if abs(speed - 1.0) < 1e-6 else f"atempo={speed:.6f},"


def _fade(kind: str, start: float, seconds: float) -> str:
    return f"afade=t={kind}:st={start:.4f}:d={max(seconds, 0.001):.4f}:curve=qsin"


def filter_graph(plan: MixPlan, options: MixOptions | None = None) -> str:
    """The ffmpeg `-filter_complex` that cuts, speeds, levels, fades and places every segment, and sums them with a limiter on the end.
    Input `k` is segment `k`'s file; the output label is `[mix]`."""
    o = options or MixOptions()
    parts: list[str] = []
    labels: list[str] = []
    for k, s in enumerate(plan.segments):
        length = s.length
        head = f"[{k}:a]atrim=start={s.start:.4f}:end={s.end:.4f},asetpts=PTS-STARTPTS,{_atempo(s.speed)}volume={s.gain_db:.2f}dB"
        swap = s.bass_swap_in or s.bass_swap_out
        fin = max(s.fade_in, 0.05)
        fout = s.fade_out if s.fade_out > 0 else (o.final_fade_s if k == len(plan.segments) - 1 else 0.0)
        delay = f"adelay={round(s.at * 1000)}:all=1"
        if not swap:
            chain = [head]
            chain.append(_fade("in", 0.0, fin))
            if fout > 0:
                chain.append(_fade("out", max(length - fout, 0.0), fout))
            parts.append(",".join([*chain, delay]) + f"[t{k}]")
        else:
            half_in, half_out = s.fade_in / 2, s.fade_out / 2
            ramp = 0.25  # the bass moves over a quarter second, not as a click
            parts.append(f"{head},asplit=2[lo{k}][hi{k}]")
            lo = [f"[lo{k}]lowpass=f={_CROSSOVER_HZ}"]
            hi = [f"[hi{k}]highpass=f={_CROSSOVER_HZ}", _fade("in", 0.0, fin)]
            if s.bass_swap_in:
                lo.append(_fade("in", half_in, ramp))
            else:
                lo.append(_fade("in", 0.0, fin))  # the plain entry fade the plan asked for, on the bass too
            if s.bass_swap_out:
                lo.append(_fade("out", max(length - s.fade_out + half_out, 0.0), ramp))
            elif fout > 0:
                lo.append(_fade("out", max(length - fout, 0.0), fout))  # no swap out: the bass leaves as the rest does
            if fout > 0:
                hi.append(_fade("out", max(length - fout, 0.0), fout))
            parts.append(",".join(lo) + f"[l{k}]")
            parts.append(",".join(hi) + f"[h{k}]")
            parts.append(f"[l{k}][h{k}]amix=inputs=2:normalize=0:duration=longest,{delay}[t{k}]")
        labels.append(f"[t{k}]")
    parts.append(
        f"{''.join(labels)}amix=inputs={len(labels)}:normalize=0:duration=longest,alimiter=limit=0.89:level=0[mix]"
    )
    return ";".join(parts)


def render(
    plan: MixPlan,
    paths: Sequence[str | os.PathLike[str]],
    out: str | os.PathLike[str],
    *,
    options: MixOptions | None = None,
    progress: Callable[[float], None] | None = None,
    sample_rate: int = 44100,
    timeout: float | None = None,
) -> None:
    """Write the mix to `out` (its extension picks the format: .flac, .wav, .mp3...). `paths[i]` is the file of track `i` of the order the
    plan was made from; `progress(seconds)` is told how much of the mix is written. MediaError if ffmpeg fails."""
    seg_tracks = [s.track for s in plan.segments]
    if any(t >= len(paths) for t in seg_tracks):
        raise MixError("the plan names a track that has no file")
    args: list[str | os.PathLike[str]] = []
    for t in seg_tracks:
        args += ["-i", paths[t]]
    args += ["-filter_complex", filter_graph(plan, options), "-map", "[mix]", "-ar", str(sample_rate), "-ac", "2", out]
    media.ffmpeg(args, progress=progress, timeout=timeout)
