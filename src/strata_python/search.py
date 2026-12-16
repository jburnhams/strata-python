"""Find the best combination of choices without running every combination: simulated annealing over a space, or a race over a list.

The apps compare things that come in combinations: which model authors, which judges, which scores; a prompt, a preset and a
model. A full grid runs every combination on every item. This walks the space instead: a step evaluates one combination on a
few items, and the next step is a *neighbour* (one factor changed), taken when it scores better and, with a probability that
falls as the search cools, even when it scores worse, so the walk wanders at first and settles on the best region later.

    space = Space({"author": ("a", "b", "c"), "judge": ("x", "y")}, valid=lambda p: p["author"] != p["judge"])
    records, trail = anneal(space, items, evaluate, steps=20, cost_weight=2.0, seed=1)
    best = ranking(records, cost_weight=2.0)[0]          # best.point, best.mean, best.cost_per_run, best.gap()

`evaluate(point, items)` is the app's: it runs the combination on those items and returns a `Result` (a score per item, `None`
for an item the run lost to something that is not the combination's fault, such as a service being down; those items are left
out and asked again). It is noisy, so a combination seen again is given more items, never the same item twice. A new
combination first gets a small probe, and only one within `margin` of the best so far is topped up, so a clear loser costs a few
evaluations. What is maximised is the mean score less `cost_weight` times the cost of one run: cost is recorded either way, and
weighed only when asked. `Result.aux` carries a second reading of the same items (for instance the combination's own scorer,
against the reference scorer that decides) and `Record.gap()` says how far apart they are. Stdlib only, deterministic for a seed.

`anneal_subset(size, k, score)` picks the best k of size things (a swap move over `anneal_state`); `anneal_state(start, neighbour, score)` is the same walk over any state with an exact, noiseless score (strata-360's edit plans:
a list of segments, moves that swap a technique or trade a beat, a move that breaks a rule refused); `accept` is the shared
Metropolis rule. `race(points, items, evaluate)` is the other strategy, for a plain list of candidates (a `Space` of one factor is the same thing):
items come in a fixed random order in rungs that double (8, 16, 32 ... all), each rung evaluates only the candidates still in, and
after it a candidate whose interval lies wholly behind the leader's is out. Both strategies share the records, results and
cost bookkeeping, so an app writes one `evaluate` and picks how to search."""

from __future__ import annotations

import dataclasses
import hashlib
import math
import random
from collections.abc import Callable, Collection, Hashable, Mapping, Sequence
from typing import Literal, Protocol, TypeVar

_S = TypeVar("_S")
Point = tuple[Hashable, ...]  # one value per factor, in the space's order


class _Rng(Protocol):
    """What the walks ask of a random generator: `random.Random` and numpy's `Generator` both have it."""

    def random(self) -> float: ...


def accept(delta: float, temperature: float, rng: _Rng) -> bool:
    """The Metropolis rule: always take a move that does not lose, take one that loses `delta` with probability exp(delta / T), and
    never at temperature 0 (a greedy walk). The generator is drawn from only when the move loses, so a walk replays draw for draw."""
    if delta >= 0:
        return True
    return temperature > 0 and rng.random() < math.exp(
        delta / temperature
    )  # at zero it is greedy: a worse move is never taken


def anneal_state(
    start: _S,
    neighbour: Callable[[_S, int, float], _S | None],
    score: Callable[[_S], float],
    *,
    iters: int,
    t0: float = 0.3,
    schedule: Literal["linear", "geometric"] = "linear",
    cooling: float = 0.85,
    floor: float = 1e-3,
    rng: _Rng,
) -> tuple[_S, float]:
    """Simulated annealing over any state with an exact score to maximise. `neighbour(state, step, temperature)` proposes one move, or
    `None` for a proposal that is not allowed (it still uses up the step, as a failed draw does); `score(state)` is computed only
    for a proposal that is allowed. The temperature falls linearly from `t0` to `floor` over `iters` steps, or geometrically by
    `cooling` each step. Returns the best state seen and its score."""
    cur, cur_s = start, score(start)
    best, best_s = cur, cur_s
    for it in range(iters):
        temp = t0 * (1 - it / iters) + floor if schedule == "linear" else max(t0 * cooling**it, floor)
        new = neighbour(cur, it, temp)
        if new is None:
            continue
        ns = score(new)
        if accept(ns - cur_s, temp, rng):
            cur, cur_s = new, ns
            if cur_s > best_s:
                best, best_s = cur, cur_s
    return best, best_s


def anneal_subset(
    size: int,
    k: int,
    score: Callable[[tuple[int, ...]], float],
    *,
    start: Sequence[int] | None = None,
    iters: int,
    t0: float = 0.05,
    rng: random.Random,
) -> tuple[tuple[int, ...], float]:
    """The best `k` of `size` things, by `anneal_state` with a swap move (one chosen thing for one not chosen). The state is the sorted tuple of
    chosen indexes; `score(indexes)` is exact. `start` is where the walk begins (the first `k` when not given). `t0` is on the scale of the
    score's differences: a score in 0..1 takes the small default. Returns the best set seen and its score."""
    if not 0 <= k <= size:
        raise ValueError(f"cannot choose {k} of {size}")
    begin = tuple(sorted(start)) if start is not None else tuple(range(k))
    if len(begin) != k or len(set(begin)) != k or any(not 0 <= i < size for i in begin):
        raise ValueError("start must be k distinct indexes in range")
    if k in (0, size):
        return begin, score(begin)

    def neighbour(s: tuple[int, ...], _step: int, _temp: float) -> tuple[int, ...] | None:
        chosen = set(s)
        out = rng.choice([i for i in range(size) if i not in chosen])
        at = rng.randrange(k)
        return tuple(sorted((*s[:at], out, *s[at + 1 :])))

    return anneal_state(begin, neighbour, score, iters=iters, t0=t0, rng=rng)


@dataclasses.dataclass(frozen=True)
class Space:
    """The factors and their values; `valid` refuses combinations that make no sense (a judge that is the author). It is given the
    point as `{factor: value}`."""

    factors: Mapping[str, Sequence[Hashable]]
    valid: Callable[[dict[str, Hashable]], bool] | None = None

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(self.factors)

    def as_dict(self, p: Point) -> dict[str, Hashable]:
        return dict(zip(self.names, p, strict=True))

    def ok(self, p: Point) -> bool:
        return self.valid is None or self.valid(self.as_dict(p))

    def points(self) -> list[Point]:
        """Every valid combination (the grid the search avoids running)."""
        grid: list[Point] = [()]
        for values in self.factors.values():
            grid = [(*g, v) for g in grid for v in values]
        return [p for p in grid if self.ok(p)]

    def start(self, rng: random.Random) -> Point:
        return rng.choice(self.points())

    def neighbour(self, p: Point, rng: random.Random) -> Point:
        """One factor changed to another value; `p` itself when there is nowhere to go."""
        moves = [
            q
            for i, values in enumerate(self.factors.values())
            for v in values
            if v != p[i] and self.ok(q := (*p[:i], v, *p[i + 1 :]))
        ]
        return rng.choice(moves) if moves else p


@dataclasses.dataclass
class Result:
    """What evaluating a combination on some items gave."""

    values: Mapping[
        Hashable, float | None
    ]  # per item: the score, or None when the run was lost (left out, asked again)
    aux: Mapping[Hashable, float | None] = dataclasses.field(
        default_factory=lambda: {}
    )  # a second reading of the same items
    cost: float = 0.0  # what the combination's own runs cost: what using it costs
    overhead: float = 0.0  # the price of measuring (the reference scorer's calls), not of the combination


@dataclasses.dataclass
class Record:
    """Everything known about one combination."""

    point: Point
    values: dict[Hashable, float] = dataclasses.field(default_factory=lambda: {})
    aux: dict[Hashable, float] = dataclasses.field(default_factory=lambda: {})
    cost: float = 0.0
    overhead: float = 0.0
    runs: int = 0  # runs the cost covers: a lost run costs money too, so it counts here but not in n

    @property
    def n(self) -> int:
        return len(self.values)

    @property
    def mean(self) -> float | None:
        return sum(self.values.values()) / self.n if self.n else None

    @property
    def cost_per_run(self) -> float | None:
        return self.cost / self.runs if self.runs else None

    def value(self, cost_weight: float = 0.0) -> float | None:
        """What the search maximises: the mean score less `cost_weight` times the cost of one run."""
        return None if self.mean is None else self.mean - cost_weight * (self.cost_per_run or 0.0)

    def gap(self) -> float | None:
        """Mean absolute difference between the second reading and the score, on the items that have both (lower is closer)."""
        both = [abs(self.aux[i] - v) for i, v in self.values.items() if i in self.aux]
        return sum(both) / len(both) if both else None

    def add(self, r: Result) -> None:
        self.values.update({i: v for i, v in r.values.items() if v is not None})
        self.aux.update({i: v for i, v in r.aux.items() if v is not None})
        self.cost += r.cost
        self.overhead += r.overhead
        self.runs += len(r.values)


@dataclasses.dataclass
class Step:
    index: int
    point: Point
    items: list[
        Hashable
    ]  # the items this step evaluated (it may add none: a combination seen again that is clearly behind)
    value: float | None
    accepted: bool
    temperature: float
    best: Point | None  # the best combination so far, after this step


Evaluate = Callable[[Point, list[Hashable]], Result]


def anneal(
    space: Space,
    items: Sequence[Hashable],
    evaluate: Evaluate,
    *,
    steps: int = 12,
    probe: int = 4,
    top_up: int = 8,
    margin: float = 0.10,
    cost_weight: float = 0.0,
    t0: float = 0.10,
    cooling: float = 0.85,
    seed: int = 0,
    max_cost: float | None = None,
    log: Callable[[str], None] = lambda _m: None,
) -> tuple[dict[Point, Record], list[Step]]:
    """Simulated annealing over `space`, scoring a combination on items by `evaluate(point, items)`. Returns every combination tried
    with what is known of it, and the steps taken, in order. Stops after `steps` steps, or when the spend (cost and overhead of every
    evaluation) passes `max_cost`. The same seed gives the same walk when `evaluate` is deterministic. `t0` is the starting
    temperature in score units and each step multiplies it by `cooling`."""
    if not space.points():
        raise ValueError("The space has no valid combination.")
    rng = random.Random(seed)  # noqa: S311  (a reproducible walk, not security)
    order = list(items)
    rng.shuffle(
        order
    )  # every combination draws from the same shuffled list, so two of them meet on the same early items
    records: dict[Point, Record] = {}
    trail: list[Step] = []
    current = space.start(rng)
    current_value: float | None = None
    spend = 0.0

    asked: list[Hashable] = []

    def ensure(p: Point, want: int) -> None:
        nonlocal spend
        rec = records.setdefault(p, Record(p))
        # an item a combination lost is asked again: it is "seen" only once it has a score
        todo = [i for i in order if i not in rec.values][: max(0, want - rec.n)]
        if todo:
            r = evaluate(p, todo)
            rec.add(r)
            spend += r.cost + r.overhead
            asked.extend(todo)

    def best_value() -> float | None:
        vs = [v for r in records.values() if (v := r.value(cost_weight)) is not None]
        return max(vs) if vs else None

    for i in range(steps):
        if max_cost is not None and spend >= max_cost:
            log(f"stopping: spent {spend:.3f} of {max_cost:.3f}")
            break
        temp = t0 * cooling**i
        cand = current if i == 0 else space.neighbour(current, rng)
        seen = cand in records
        asked.clear()
        ensure(cand, probe)
        rec = records[cand]
        lead = best_value()
        # a combination clearly behind the best so far is dropped after its probe, and stays dropped when the walk comes back to it; one
        # still in the running gets more items each visit (it firms up the estimate the search stands on)
        if (v := rec.value(cost_weight)) is not None and (lead is None or v >= lead - margin):
            ensure(cand, rec.n + top_up if seen else probe + top_up)
        value = rec.value(cost_weight)
        if i == 0:
            accepted = True
        elif value is None:
            accepted = False  # nothing scored (lost): stay where we are
        elif current_value is None or value >= current_value:
            accepted = True
        else:
            accepted = accept(value - current_value, temp, rng)
        if accepted:
            current, current_value = cand, value
        best = max(
            (r for r in records.values() if r.mean is not None), key=lambda r: r.value(cost_weight) or 0.0, default=None
        )
        trail.append(
            Step(i, cand, [x for x in order if x in rec.values], value, accepted, temp, best.point if best else None)
        )
        log(
            f"step {i + 1}/{steps}: {cand} "
            + (f"value {value:.3f} on {rec.n}" if value is not None else "nothing scored")
            + (" accepted" if accepted else " rejected")
            + f" (T {temp:.3f}, spent {spend:.3f})"
        )
    return records, trail


def ranking(records: Mapping[Point, Record], *, min_n: int = 1, cost_weight: float = 0.0) -> list[Record]:
    """The combinations with at least `min_n` scored items, best value first (more items first on a tie)."""
    return sorted(
        (r for r in records.values() if r.n >= min_n and r.mean is not None),
        key=lambda r: (-(r.value(cost_weight) or 0.0), -r.n),
    )


def rung_sizes(n: int, first: int = 8) -> list[int]:
    """Items per rung, doubling from `first` up to all `n`: [8, 16, 32, 50] for 50 items; one rung when there are no more than `first`."""
    sizes: list[int] = []
    k = min(first, n)
    while k < n:
        sizes.append(k)
        k *= 2
    return [*sizes, n]


def race_order(items: Sequence[Hashable], seed: int = 0) -> list[Hashable]:
    """The items in a fixed pseudo-random order (by a hash of the seed and the item), whatever order they are given in: every rung is a
    random sample, a rerun asks for the same items (their results are cached), and a longer run only adds items."""
    return sorted(items, key=lambda i: hashlib.sha256(f"{seed}:{i}".encode()).hexdigest())


def clearly_behind(
    records: Mapping[Point, Record], keep: Collection[Point] = (), cost_weight: float = 0.0, z: float = 1.96
) -> list[Point]:
    """The combinations whose interval on the value lies wholly behind the leader's (mean less `z` standard errors of the mean, against the
    leader's mean plus `z`); never one in `keep`, and never one with fewer than two scores (nothing to judge it by yet). Cost enters as
    `cost_weight` times the cost of a run, which moves a combination's whole interval, not its width."""
    stat: dict[Point, tuple[float, float]] = {}
    for p, r in records.items():
        v = r.value(cost_weight)
        if v is not None and r.n >= 2:
            m = r.mean or 0.0
            var = sum((x - m) ** 2 for x in r.values.values()) / (r.n - 1)
            stat[p] = (v, z * math.sqrt(var / r.n))
    if not stat:
        return []
    lead = max(stat, key=lambda p: stat[p][0])
    edge = stat[lead][0] - stat[lead][1]
    return [p for p, (v, w) in stat.items() if p != lead and p not in keep and v + w < edge]


def race(
    points: Sequence[Point],
    items: Sequence[Hashable],
    evaluate: Evaluate,
    *,
    first: int = 8,
    keep: Collection[Point] = (),
    behind: Callable[[Mapping[Point, Record]], Collection[Point]] | None = None,
    cost_weight: float = 0.0,
    seed: int = 0,
    log: Callable[[str], None] = lambda _m: None,
) -> tuple[dict[Point, Record], dict[Point, int]]:
    """Race `points` over `items`: rungs that double (8, 16, 32 ... all), each evaluating only the points still in on the items they have no
    score for yet, and after each rung `behind(records of the points still in)` names the ones that are out (default `clearly_behind`;
    an app whose score is not a per-item mean, such as an error rate over a whole set, passes its own). A point in `keep` (the baseline)
    is never dropped. So a loser costs a few items and the survivors get them all. Returns every record and `{dropped point: scores it
    had}`. Results are cached in the records, so calling again with the same arguments evaluates nothing new."""
    order = race_order(items, seed)
    records: dict[Point, Record] = {p: Record(p) for p in points}
    alive = list(points)
    dropped: dict[Point, int] = {}
    sizes = rung_sizes(len(order), first)
    for r, size in enumerate(sizes):
        log(f"rung {r + 1} of {len(sizes)}: {size} items, {len(alive)} candidates")
        for p in alive:
            todo = [i for i in order[:size] if i not in records[p].values]
            if todo:
                records[p].add(evaluate(p, todo))
        if r + 1 == len(sizes):
            break
        out = (
            behind({p: records[p] for p in alive})
            if behind
            else clearly_behind({p: records[p] for p in alive}, keep, cost_weight)
        )
        for p in out:
            if p in keep or p not in alive:
                continue
            dropped[p] = records[p].n
            alive.remove(p)
            log(f"  {p} is clearly behind: dropped after {dropped[p]} items")
    return records, dropped
