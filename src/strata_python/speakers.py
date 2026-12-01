"""Who spoke when, as data an app keeps, shows and corrects: speaker turns, the label track a person marks them in, and
how far two sets of turns agree.

    from strata_python import speakers
    from strata_python.clients import models as sm

    turns = speakers.from_diarization(sm.diarize("tape.mp4", app="strata-reels"))
    text = speakers.write_labels(turns)                     # an Audacity label track, to correct by ear
    marked, unclear = speakers.read_labels(text)            # the person's corrected track back
    a = speakers.compare(marked, turns, ignore=unclear)     # a.der, a.miss, a.false_alarm, a.confusion, a.mapping

strata-models' `diarize` role answers turns; every app that shows them (strata-reels' tapes, strata-voice's
recordings of several people) needs the same few things around them, so they are here once:

- **Turns** are `(start, end, speaker)` in seconds. Speakers are labels: a model's are anonymous (S1, S2, ...), a
  person's are names. Two turns may overlap: people talk over each other, and a turn is kept whole rather than cut
  where another starts.
- **Label tracks** are Audacity's (File > Export > Labels): `start<TAB>end<TAB>label` a line, a spectral line
  (starting with a backslash) after a label ignored, a point label (start equal to end) ignored. A label that starts
  with `?` marks a stretch nobody could make out: it comes back as `unclear`, which `compare` leaves out.
- **Agreement** is the diarization error rate: missed speech, false alarm and confusion over the reference's speech,
  after mapping the answer's speakers one to one onto the reference's so that they agree for longest (the Hungarian
  method), with overlap scored and no collar, as pyannote, DiariZen and NeMo report theirs. Worked out exactly on the
  turns' edges, not on a frame grid, so an hour's tape is quick. The same number strata-models' eval reports, so a
  screen can say how far a model's answer is from what the person marked, or how far two models are apart.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, cast

UNCLEAR = "?"  # a label that starts with this marks a stretch nobody could make out


@dataclass(frozen=True, order=True)
class Turn:
    start: float
    end: float
    speaker: str

    @property
    def length(self) -> float:
        return self.end - self.start


@dataclass(frozen=True)
class VoiceTotal:
    speaker: str
    seconds: float
    turns: int
    first: float


@dataclass(frozen=True)
class Agreement:
    """How far `hyp` agrees with `ref`: each part is seconds over `ref_s` (the reference's speech, overlap counted per
    speaker), so `der = miss + false_alarm + confusion` and may pass 1. `mapping` is the hypothesis speaker given to
    each reference speaker (a reference speaker with no partner is absent)."""

    ref_s: float
    miss_s: float
    false_alarm_s: float
    confusion_s: float
    mapping: dict[str, str] = field(default_factory=lambda: {})

    def _share(self, x: float) -> float:
        return x / self.ref_s if self.ref_s > 0 else (0.0 if x == 0 else math.inf)

    @property
    def der(self) -> float:
        return self._share(self.miss_s + self.false_alarm_s + self.confusion_s)

    @property
    def miss(self) -> float:
        return self._share(self.miss_s)

    @property
    def false_alarm(self) -> float:
        return self._share(self.false_alarm_s)

    @property
    def confusion(self) -> float:
        return self._share(self.confusion_s)


def tidy(turns: Iterable[Turn], ndigits: int = 3) -> list[Turn]:
    """Turns in time order, times rounded to `ndigits`, and those of no length dropped."""
    out = [Turn(round(t.start, ndigits), round(t.end, ndigits), t.speaker) for t in turns]
    return sorted(t for t in out if t.end > t.start)


def from_diarization(answer: Any) -> list[Turn]:
    """The turns of a `diarize` answer: the service's JSON, or `clients.models.Diarization` (its typed `turns`, which a
    caller may have built or changed, not the JSON it was read from)."""
    if not isinstance(answer, Mapping):
        typed = cast("Iterable[Any]", answer.turns)
        return tidy(Turn(float(t.start), float(t.end), str(t.speaker)) for t in typed)
    items = cast("Sequence[Mapping[str, Any]]", cast("Mapping[str, Any]", answer).get("turns") or [])
    return tidy(Turn(float(t["start"]), float(t["end"]), str(t["speaker"])) for t in items)


def voices(turns: Iterable[Turn]) -> list[VoiceTotal]:
    """Each speaker's seconds, turns and first time, in order of first speech."""
    acc: dict[str, list[float]] = {}
    for t in sorted(turns):
        v = acc.setdefault(t.speaker, [0.0, 0.0, t.start])
        v[0] += t.length
        v[1] += 1
    return [VoiceTotal(k, round(v[0], 3), int(v[1]), v[2]) for k, v in sorted(acc.items(), key=lambda kv: kv[1][2])]


def read_labels(text: str) -> tuple[list[Turn], list[tuple[float, float]]]:
    """An Audacity label track: the turns, and the stretches marked unclear (`?...`). ValueError names the line."""
    turns: list[Turn] = []
    unclear: list[tuple[float, float]] = []
    for n, line in enumerate(text.splitlines(), 1):
        if not line.strip() or line.startswith("\\"):
            continue  # blank, or the frequency range of a spectral label
        parts = line.split("\t")
        if len(parts) < 2:
            raise ValueError(f"line {n}: a label is start<TAB>end<TAB>name")
        try:
            start, end = float(parts[0]), float(parts[1])
        except ValueError:
            raise ValueError(f"line {n}: start and end must be seconds") from None
        name = parts[2].strip() if len(parts) > 2 else ""
        if end <= start:
            continue  # a point label: a note, not a turn
        if name.startswith(UNCLEAR):
            unclear.append((start, end))
        elif not name:
            raise ValueError(f"line {n}: a turn needs a name (or {UNCLEAR} for one nobody could make out)")
        else:
            turns.append(Turn(start, end, name))
    return tidy(turns), sorted(unclear)


def write_labels(turns: Iterable[Turn], unclear: Iterable[tuple[float, float]] = ()) -> str:
    """An Audacity label track of the turns (and the unclear stretches, labelled `?`), in time order."""
    rows = [(t.start, t.end, t.speaker) for t in turns] + [(a, b, UNCLEAR) for a, b in unclear]
    return "".join(f"{a:.3f}\t{b:.3f}\t{name}\n" for a, b, name in sorted(rows))


def _assign(gain: list[list[float]]) -> list[tuple[int, int]]:
    """The one-to-one pairing of rows to columns with the largest total gain (Kuhn-Munkres on the padded square)."""
    rows, cols = len(gain), len(gain[0]) if gain else 0
    n = max(rows, cols)
    if n == 0:
        return []
    top = max((g for r in gain for g in r), default=0.0)
    cost = [[top - (gain[i][j] if i < rows and j < cols else 0.0) for j in range(n)] for i in range(n)]
    u, v, p, way = [0.0] * (n + 1), [0.0] * (n + 1), [0] * (n + 1), [0] * (n + 1)
    for i in range(1, n + 1):
        p[0], j0 = i, 0
        minv, used = [math.inf] * (n + 1), [False] * (n + 1)
        while True:
            used[j0] = True
            i0, delta, j1 = p[j0], math.inf, 0
            for j in range(1, n + 1):
                if not used[j]:
                    c = cost[i0 - 1][j - 1] - u[i0] - v[j]
                    if c < minv[j]:
                        minv[j], way[j] = c, j0
                    if minv[j] < delta:
                        delta, j1 = minv[j], j
            for j in range(n + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while j0:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
    return [(p[j] - 1, j - 1) for j in range(1, n + 1) if p[j] - 1 < rows and j - 1 < cols]


def _pieces(
    ref: Sequence[Turn], hyp: Sequence[Turn], ignore: Sequence[tuple[float, float]]
) -> list[tuple[float, frozenset[str], frozenset[str]]]:
    """The time between consecutive edges, with who speaks in it on each side: (length, ref speakers, hyp speakers).
    One sweep over the edges, so a tape of a thousand turns takes milliseconds."""
    events: list[tuple[float, int, int, str]] = []  # (time, +1/-1, side: 0 ref, 1 hyp, 2 ignore, speaker)
    for side, turns in ((0, ref), (1, hyp)):
        for t in turns:
            events += [(t.start, 1, side, t.speaker), (t.end, -1, side, t.speaker)]
    for a, b in ignore:
        events += [(a, 1, 2, ""), (b, -1, 2, "")]
    events.sort(key=lambda e: e[0])
    live: tuple[dict[str, int], dict[str, int]] = ({}, {})
    ignoring, last = 0, None
    out: list[tuple[float, frozenset[str], frozenset[str]]] = []
    for at, step, side, who in events:
        if last is not None and at > last and not ignoring and (live[0] or live[1]):
            out.append((at - last, frozenset(live[0]), frozenset(live[1])))
        if side == 2:
            ignoring += step
        else:
            n = live[side].get(who, 0) + step
            if n:
                live[side][who] = n
            else:
                live[side].pop(who, None)
        last = at
    return out


def compare(ref: Iterable[Turn], hyp: Iterable[Turn], ignore: Iterable[tuple[float, float]] = ()) -> Agreement:
    """How far `hyp` agrees with `ref` (see the module's docstring), leaving out the `ignore` stretches."""
    pieces = _pieces(list(ref), list(hyp), sorted(ignore))
    rs = sorted({s for _, r, _ in pieces for s in r})
    hs = sorted({s for _, _, h in pieces for s in h})
    together = [[0.0] * len(hs) for _ in rs]
    ri, hi = {s: i for i, s in enumerate(rs)}, {s: i for i, s in enumerate(hs)}
    for d, r, h in pieces:
        for a in r:
            for b in h:
                together[ri[a]][hi[b]] += d
    mapping = {rs[i]: hs[j] for i, j in _assign(together) if together[i][j] > 0} if rs and hs else {}
    ref_s = miss = fa = conf = 0.0
    for d, r, h in pieces:
        right = sum(1 for a in r if mapping.get(a) in h)
        ref_s += d * len(r)
        miss += d * max(0, len(r) - len(h))
        fa += d * max(0, len(h) - len(r))
        conf += d * (min(len(r), len(h)) - right)
    return Agreement(round(ref_s, 6), round(miss, 6), round(fa, 6), round(conf, 6), mapping)
