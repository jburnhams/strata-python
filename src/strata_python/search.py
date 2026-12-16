"""Find the best combination of choices by simulated annealing, not by running every combination.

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
against the reference scorer that decides) and `Record.gap()` says how far apart they are. Stdlib only, deterministic for a seed."""

from __future__ import annotations

import dataclasses
import math
import random
from collections.abc import Callable, Hashable, Mapping, Sequence

Point = tuple[Hashable, ...]  # one value per factor, in the space's order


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
    items: list[Hashable]  # the items the combination has been scored on so far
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

    def ensure(p: Point, want: int) -> None:
        nonlocal spend
        rec = records.setdefault(p, Record(p))
        # an item a combination lost is asked again: it is "seen" only once it has a score
        todo = [i for i in order if i not in rec.values][: max(0, want - rec.n)]
        if todo:
            r = evaluate(p, todo)
            rec.add(r)
            spend += r.cost + r.overhead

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
            accepted = rng.random() < math.exp((value - current_value) / temp)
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
