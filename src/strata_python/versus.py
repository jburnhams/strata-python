"""Race candidates on a person's pairwise votes: say what to compare next, who is out and why, and when to stop.

For judging by eye (stills' arena, a blind evaluation in strata-models): a vote is dear and slow, so clear losers leave
early, only pictures where two candidates visibly differ are shown, and the run ends as soon as the answer is known.
`search.race` is the same idea for candidates scored by a machine, item by item; here the only evidence is "left, right
or same".

    st = state(("a", "b", "c"), votes)                      # votes in the order cast; "same" is winner "tie"
    if not st.finished:
        item, left, right = next_pair(st, items, votes, rng)

A vote is looked at after every answer, so a fixed-sample test would crown false winners. Both rules here are
anytime-valid (Ville's inequality on a mixture likelihood ratio): however often they are looked at, among equal
candidates the chance that any is ever put out is at most `alpha`. "Same" answers say nothing about which is preferred, so elimination reads the other answers only; they count
(as half each way) toward "no difference".

A candidate is out when the evidence that it is not
the preferred one (`_evidence`) passes `candidates / alpha`. A side lean cannot create a winner: sides are
drawn at random for every comparison, so between equals each is still chosen half the time. "No difference that
matters" is declared when every remaining pair's confidence sequence lies within 0.5 ± `margin`.

State is a pure function of the votes, so an undone vote is simply left out. Stdlib only."""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal

Verdict = Literal["winner", "no difference", "out of votes", "out of pictures"]
SCORE = {"a": 1.0, "b": 0.0, "tie": 0.5}
_GRID = 64
_P = [(i + 0.5) / _GRID for i in range(_GRID)]  # the mixture over a preference share, uniform on (0, 1)
_UP = [0.5 + p / 2 for p in _P]  # ... and on (0.5, 1), for "preferred"
LEAD = 4


@dataclass(frozen=True)
class Cast:
    """One answer: `a` was shown left and `b` right; `winner` is "a", "b" or "tie" (anything else is ignored)."""

    item: str
    a: str
    b: str
    winner: str


@dataclass(frozen=True)
class Item:
    """A picture that can be shown. `differs[(x, y)]` (names sorted) is how visibly the two candidates differ on it, in any
    unit (mean colour distance, share of pixels); a pair that is absent is identical there and never shown. `scene` groups
    near-duplicates, so votes spread over scenes."""

    name: str
    differs: Mapping[tuple[str, str], float]
    scene: str = ""


@dataclass(frozen=True)
class Out:
    share: float  # its share against the others' votes (same = half)
    votes: int
    best: str  # who beat it most clearly
    at: int  # the vote that put it out


@dataclass(frozen=True)
class State:
    alive: tuple[str, ...]  # best first
    out: Mapping[str, Out]
    pairs: Mapping[tuple[str, str], tuple[float, int]] = field(default_factory=lambda: {})  # (x, y): x's score, votes
    votes: int = 0
    finished: Verdict | None = None
    winner: str | None = None
    votes_left: int | None = None  # a rough guess, None when there is nothing to go on


def _log_mix(s: float, n: float, grid: Sequence[float], null: float = 0.5) -> float:
    """log of the mixture likelihood ratio of a score `s` out of `n` (fractions allowed: for any score in [0, 1] with mean
    `null` it is still a supermartingale, by convexity) against a share of `null`."""
    terms = [s * math.log(p / null) + (n - s) * math.log((1 - p) / (1 - null)) for p in grid]
    return _log_sum(terms) - math.log(len(terms))


def _log_sum(logs: Sequence[float]) -> float:
    top = max(logs)
    return top + math.log(sum(math.exp(v - top) for v in logs))


def _score(pairs: Mapping[tuple[str, str], tuple[float, int]], x: str, y: str) -> tuple[float, int]:
    if x < y:
        return pairs.get((x, y), (0.0, 0))
    s, n = pairs.get((y, x), (0.0, 0))
    return n - s, n


def _evidence(pairs: Mapping[tuple[str, str], tuple[float, int]], y: str, others: Sequence[str]) -> float:
    """log of the evidence that `y` is not the preferred one: half from the pooled answers of every comparison `y` was in
    (many votes, the strongest when the others are alike), half the mean over `others` of the pairwise evidence (one
    rival far better than the rest). A candidate that beats or equals each other one scores at least half in both, so
    both are supermartingales for it, and so is their average."""
    s, n = _share(pairs, y, [*others, y])
    each = [_log_mix(*_score(pairs, x, y), _UP) for x in others]
    logs = [_log_mix(n - s, n, _UP), _log_sum(each) - math.log(len(each))]
    return _log_sum(logs) - math.log(2)


def _within(pair: tuple[float, int], picks: tuple[float, int], margin: float, alpha: float) -> bool:
    """Whether the pair's mean score (win 1, same half) is shown to lie within 0.5 ± margin: for each edge a bet against
    it (the product of 1 + λ·(score - edge), mixed over the stake λ) has grown past 1 / alpha. Unlike a ratio of coin
    likelihoods this sees that "same" answers do not vary, so agreement is found quickly when most answers are "same"."""
    n = pair[1]
    if n == 0 or not abs(pair[0] / n - 0.5) < margin:
        return False
    won, picked = picks

    def grown(sign: float) -> float:  # +1: against "no more than 0.5 - margin"; -1: against "no less than 0.5 + margin"
        edge = 0.5 - sign * margin
        room = edge if sign > 0 else 1 - edge
        logs = [
            sum(
                k * math.log1p(sign * (p / room) * (x - edge))
                for x, k in zip((1.0, 0.5, 0.0), (won, n - picked, picked - won), strict=True)
            )
            for p in _P
        ]
        return _log_sum(logs) - math.log(len(logs))

    return min(grown(1.0), grown(-1.0)) >= math.log(1 / alpha)


def _share(pairs: Mapping[tuple[str, str], tuple[float, int]], x: str, among: Sequence[str]) -> tuple[float, int]:
    s = n = 0.0
    for y in among:
        if y != x:
            a, b = _score(pairs, x, y)
            s, n = s + a, n + b
    return s, int(n)


def state(
    candidates: Sequence[str],
    votes: Sequence[Cast],
    *,
    alpha: float = 0.05,
    margin: float = 0.10,
    max_votes: int | None = None,
) -> State:
    """Where the race stands after `votes`, replayed in order (who is out stays out). Votes naming other candidates, or
    a candidate already out at that point, still count for the pair's record."""
    race = Race(candidates, alpha=alpha, margin=margin, max_votes=max_votes)
    for v in votes:
        race.add(v)
    return race.state()


class Race:
    """`state`, one vote at a time (a long simulation need not replay)."""

    def __init__(
        self, candidates: Sequence[str], *, alpha: float = 0.05, margin: float = 0.10, max_votes: int | None = None
    ) -> None:
        self.names = list(dict.fromkeys(candidates))
        if len(self.names) < 2:
            raise ValueError("a race needs at least two candidates")
        self.alpha, self.margin, self.max_votes = alpha, margin, max_votes
        self.bar = math.log(len(self.names) / alpha)
        self.pairs: dict[tuple[str, str], tuple[float, int]] = {}
        self.picks: dict[tuple[str, str], tuple[float, int]] = {}  # as `pairs`, without the "same" answers
        self.out: dict[str, Out] = {}
        self.alive = list(self.names)
        self.n = 0
        self.finished: Verdict | None = None

    def add(self, v: Cast) -> None:
        s = SCORE.get(v.winner)
        names, pairs, alive = self.names, self.pairs, self.alive
        if s is None or v.a == v.b or v.a not in names or v.b not in names:
            return
        x, y = sorted((v.a, v.b))
        got, seen = pairs.get((x, y), (0.0, 0))
        pairs[(x, y)] = (got + (s if x == v.a else 1 - s), seen + 1)
        self.n += 1
        if s != 0.5:
            got, seen = self.picks.get((x, y), (0.0, 0))
            self.picks[(x, y)] = (got + (s if x == v.a else 1 - s), seen + 1)
        if self.finished:
            return
        for c in (v.a, v.b):
            others = [o for o in names if o != c]
            if c in alive and len(alive) > 1 and _evidence(self.picks, c, others) >= self.bar:
                best = max((o for o in alive if o != c), key=lambda o: _log_mix(*_score(self.picks, o, c), _UP))
                a, b = _share(pairs, c, names)
                self.out[c] = Out(a / b, b, best, self.n)
                alive.remove(c)
        if len(alive) == 1:
            self.finished = "winner"
        elif all(
            _within(_score(pairs, a, b), _score(self.picks, a, b), self.margin, self.alpha)
            for i, a in enumerate(alive)
            for b in alive[i + 1 :]
        ):
            self.finished = "no difference"
        elif self.max_votes is not None and self.n >= self.max_votes:
            self.finished = "out of votes"

    def state(self, *, guess: bool = True) -> State:
        def strength(c: str) -> float:
            s, m = _share(self.pairs, c, self.alive)
            return (s + 0.5) / (m + 1)

        alive = sorted(self.alive, key=strength, reverse=True)
        left = None
        if guess and not self.finished:
            left = _votes_left(self.pairs, self.picks, alive, self.names, self.bar, self.margin, self.alpha)
            if left is not None and self.max_votes is not None:
                left = min(left, self.max_votes - self.n)
        winner = alive[0] if self.finished == "winner" else None
        return State(tuple(alive), dict(self.out), dict(self.pairs), self.n, self.finished, winner, left)


def _votes_left(
    pairs: Mapping[tuple[str, str], tuple[float, int]],
    picks: Mapping[tuple[str, str], tuple[float, int]],
    alive: Sequence[str],
    names: Sequence[str],
    bar: float,
    margin: float,
    alpha: float,
) -> int | None:
    """For each rival of the leader, the votes to put it out at the preference seen so far, or to call the two the same,
    whichever is nearer: the evidence grows by about the divergence of that share from the boundary, per vote."""
    if not any(n for _, n in pairs.values()):
        return None

    def kl(p: float, q: float) -> float:
        return p * math.log(p / q) + (1 - p) * math.log((1 - p) / (1 - q))

    total = 0.0
    for rival in alive[1:]:
        s, n = _score(pairs, alive[0], rival)
        won, picked = _score(picks, alive[0], rival)
        ways: list[float] = []
        p = min(0.95, (won + 1) / (picked + 2))
        if p > 0.52:  # "same" answers cost a vote each and move nothing
            deficit = bar - math.log(len(names) - 1) - max(0.0, _log_mix(won, picked, _UP))
            ways.append((max(1.0, deficit) / kl(p, 0.5) + 4) * (n + 2) / (picked + 2))
        q = min(0.95, max(0.5, (s + 1) / (n + 2)))
        if q < 0.5 + margin:
            ways.append(max(1.0, math.log(1 / alpha) + 2 - n * kl(q, 0.5 + margin)) / kl(q, 0.5 + margin))
        total += min(ways, default=200.0)
    return round(total)


def order(now: State, rng: random.Random) -> list[tuple[str, str]]:
    """The pairs still worth asking, most wanted first: the one judged least, a pair with the leader counting `LEAD`
    times (it is the leader that must be told apart from the rest)."""
    pairs = [(min(a, b), max(a, b)) for i, a in enumerate(now.alive) for b in now.alive[i + 1 :]]
    return sorted(
        pairs, key=lambda p: ((_score(now.pairs, *p)[1] + 1) / (LEAD if now.alive[0] in p else 1), rng.random())
    )


def next_pair(
    now: State, items: Sequence[Item], votes: Sequence[Cast], rng: random.Random, *, visible: float = 0.0
) -> tuple[str, str, str] | None:
    """(item, left, right) to show, or None when the race is over or nothing is left to show.

    The pair: `order`'s first that has a picture left. The picture: one not yet judged for that pair where the two differ by more
    than `visible`, from the scene judged least, more different pictures being more likely. Sides are random."""
    if now.finished or len(now.alive) < 2:
        return None
    done = {(v.item, *sorted((v.a, v.b))) for v in votes}
    scene = {i.name: i.scene or i.name for i in items}
    used: dict[str, int] = {}
    for v in votes:
        if v.item in scene:
            used[scene[v.item]] = used.get(scene[v.item], 0) + 1
    for x, y in order(now, rng):
        open_ = [i for i in items if i.differs.get((x, y), 0.0) > visible and (i.name, x, y) not in done]
        if not open_:
            continue
        low = min(used.get(i.scene or i.name, 0) for i in open_)
        pool = [i for i in open_ if used.get(i.scene or i.name, 0) == low]
        item = rng.choices(pool, [i.differs[(x, y)] for i in pool])[0]
        left, right = (x, y) if rng.random() < 0.5 else (y, x)
        return item.name, left, right
    return None
