"""Choosing: eligibility first, then a fixed scoring rule, with a small uniform slice kept for measuring.

The score is `accept x (fulfilment x (1 + desirability_weight x desirability) - cost_weight x cost)`: worthwhile
engagement, raised by how much the app wants it, so something enjoyable and neutral still scores. Caution lives in the
eligible set (`rules`), not in the weights.

Every pick records its chance exactly: the rule takes the best (or, with a temperature, draws by softmax of the
scores) and the slice draws uniformly from the shortlist, so
a later model can be compared with what was done without guessing how likely it was. A slate is valued as a whole by a
choice model with a "none" option (an item taken with chance `accept` when shown alone), not as the top items summed.
"""

from __future__ import annotations

import itertools
import json
import math
import random
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import replace

from strata_python.recommend.model import (
    Activity,
    Considered,
    Decision,
    Method,
    Mode,
    Offered,
    Presentation,
    Preset,
)

Rules = Mapping[str, Callable[[Activity], bool]]  # name -> whether the activity is allowed
ENUMERATE_UP_TO = 2000  # slates tried one by one; more candidates than this builds the slate greedily
EDGE = 1e-6


def worth(a: Activity, preset: Preset) -> float:
    """What doing it is worth, given it is taken up."""
    wanted = preset.desirability_prior if a.desirability is None else a.desirability
    return a.fulfilment * (1 + preset.desirability_weight * wanted) - preset.cost_weight * a.cost


def _tired(value: float, a: Activity, preset: Preset) -> float:
    """`value` after the discount for what was shown lately: a gain shrinks and a loss grows, so it never helps."""
    keep = math.exp(-preset.fatigue * a.exposure)
    return value * keep if value >= 0 else value / keep


def utility(a: Activity, preset: Preset) -> float:
    """The score: the app's own if it gave one, else acceptance times what doing it is worth, less the discount."""
    if a.utility is not None:
        return a.utility
    return _tired(a.accept * worth(a, preset), a, preset)


def _slate_value(slate: Sequence[Activity], preset: Preset) -> float:
    pull = [p / (1 - p) for p in (min(a.accept, 1 - EDGE) for a in slate)]  # odds against "none"; a sure thing capped
    return sum(w * _taken(a, preset) for w, a in zip(pull, slate, strict=True)) / (1 + sum(pull))


def _taken(a: Activity, preset: Preset) -> float:
    """What a place in a slate is worth if it is taken: the app's own score for it, or the rule's worth, less the
    discount for what was shown lately (the rule's only; an app discounts its own)."""
    return a.utility if a.utility is not None else _tired(worth(a, preset), a, preset)


def decayed_exposure(shown_at: Iterable[float], now: float, half_life_s: float) -> float:
    """How much something has been shown lately: each showing counts 1 when it is just now, a half after `half_life_s`,
    a quarter after two, and so on. Showings in the future (a clock that moved) count as now."""
    if not half_life_s > 0:
        raise ValueError("half_life_s must be positive")
    return sum(0.5 ** (max(0.0, now - t) / half_life_s) for t in shown_at)


def _softmax(values: Sequence[float], temperature: float) -> list[float]:
    top = max(values)
    weights = [math.exp((v - top) / temperature) for v in values]
    total = sum(weights)
    return [w / total for w in weights]


def _spread(pool: Sequence[Activity]) -> dict[str, float]:
    """The slice's chance for each activity: equal for each group, then equal within it."""
    size = Counter(a.group for a in pool)
    return {a.id: 1 / (len(size) * size[a.group]) for a in pool}


def _sample(
    pool: Sequence[Activity], preset: Preset, n: int, rng: random.Random
) -> tuple[list[Activity], list[float], dict[str, float]]:
    """`n` distinct activities drawn one after another: each step is a softmax of the scores of what is left (or the
    best, with no temperature) mixed with the uniform share (by group when there are groups), and a pick makes the rest
    of its group count as shown more (`Preset.group_exposure`). Returns them, each one's chance at its own step, and
    every activity's chance of being the first."""
    left = list(pool)
    taken: Counter[str | None] = Counter()
    picked: list[Activity] = []
    chances: list[float] = []
    first: dict[str, float] = {}
    for step in range(n):
        scores = [
            utility(replace(a, exposure=a.exposure + preset.group_exposure * taken[a.group]), preset)
            if a.utility is None and a.group is not None
            else utility(a, preset)
            for a in left
        ]
        if preset.temperature:
            by_score = _softmax(scores, preset.temperature)
        else:
            by_score = [1.0 if i == scores.index(max(scores)) else 0.0 for i in range(len(left))]
        # The uniform share goes to the best `shortlist` of what is left, as for a single pick (all of it with none).
        best = (
            range(len(left))
            if preset.shortlist is None
            else sorted(range(len(left)), key=lambda i: -scores[i])[: preset.shortlist]
        )
        short = [left[i] for i in best]
        share = (
            _spread(short)
            if any(a.group is not None for a in short)
            else dict.fromkeys((a.id for a in short), 1 / len(short))
        )
        probs = [
            (1 - preset.slice_share) * p + preset.slice_share * share.get(a.id, 0.0)
            for p, a in zip(by_score, left, strict=True)
        ]
        if step == 0:
            first = {a.id: p for a, p in zip(left, probs, strict=True)}
        i = rng.choices(range(len(left)), weights=probs)[0]
        chances.append(probs[i])
        taken[left[i].group] += 1
        picked.append(left.pop(i))
    return picked, chances, first


def _best_slate(ranked: Sequence[Activity], size: int, preset: Preset) -> list[Activity]:
    if math.comb(len(ranked), size) <= ENUMERATE_UP_TO:
        return list(max(itertools.combinations(ranked, size), key=lambda s: _slate_value(s, preset)))
    chosen: list[Activity] = []
    for _ in range(size):  # `ranked` order breaks ties, as max keeps the first
        chosen.append(max((a for a in ranked if a not in chosen), key=lambda a: _slate_value([*chosen, a], preset)))
    return chosen


def decide(
    activities: Sequence[Activity],
    *,
    preset: Preset,
    id: str,
    person: str,
    surface: str,
    at: float,
    rules: Rules | None = None,
    mode: Mode = "single",
    size: int = 1,
    presentation: Presentation = "assigned",
    adaptive: bool = True,
    snapshot: str | None = None,
) -> Decision:
    """What to offer. The same arguments give the same decision: the draws are seeded by the preset and `id`, so make
    `id` name the request (a session and its step), and a retry decides alike.

    `mode` is "single" (one activity), "sample" (`size` distinct activities drawn one after another, each offer's
    `propensity` its chance at its own step: a list that differs from visit to visit), "slate" (`size` shown together to pick from, in a random order) or "rank" (all
    the eligible, best first; `size` is ignored and no slice is drawn, so a list does not reshuffle under a reader).
    `adaptive=False` takes the app's fixed order and uses no desirability or prediction at all: the fallback for when
    personalisation is switched off, which still has to make a good session."""
    if size < 1:
        raise ValueError("size must be at least 1")
    if len({a.id for a in activities}) != len(activities):
        raise ValueError("activity ids must be unique")
    set_aside = {
        a.id: None if a.rest else next((name for name, allows in (rules or {}).items() if not allows(a)), None)
        for a in activities
    }
    return _choose(
        activities,
        set_aside,
        preset=preset,
        id=id,
        person=person,
        surface=surface,
        at=at,
        mode=mode,
        size=1 if mode == "single" else size,
        presentation=presentation,
        adaptive=adaptive,
        snapshot=snapshot,
    )


def _choose(
    activities: Sequence[Activity],
    set_aside: Mapping[str, str | None],
    *,
    preset: Preset,
    id: str,
    person: str,
    surface: str,
    at: float,
    mode: Mode,
    size: int,
    presentation: Presentation,
    adaptive: bool,
    snapshot: str | None,
) -> Decision:
    open_ = [a for a in activities if not a.rest and set_aside[a.id] is None]
    scores = {a.id: utility(a, preset) for a in open_} if adaptive else {}
    if not all(map(math.isfinite, scores.values())):  # huge weights or costs; a softmax of infinities has no chances
        raise ValueError("scores must be finite: check the weights and costs")
    ranked = sorted(open_, key=lambda a: (-scores.get(a.id, 0.0), a.order, a.id))
    rng = random.Random(f"{preset.version}\n{id}")  # noqa: S311 - reproducible on purpose, not secret
    method: Method = "rule" if adaptive else "fixed-order"
    n = len(ranked) if mode == "rank" else min(size, len(ranked))
    chance = dict.fromkeys((a.id for a in ranked), 0.0)
    conditional: list[float] | None = None
    if mode == "rank" or not adaptive:
        picked = ranked[:n]
        chance.update(dict.fromkeys((a.id for a in picked), 1.0))
    elif mode == "sample" and n:
        picked, conditional, first = _sample(ranked, preset, n, rng)
        chance.update(first)
    elif n:
        best = ranked[:1] if mode == "single" else _best_slate(ranked, n, preset)
        short = ranked if preset.shortlist is None else ranked[: max(preset.shortlist, n)]
        spread = _spread(short) if mode == "single" and any(a.group is not None for a in short) else None
        # With a temperature, a single pick is a draw over every eligible activity; else the best, or the best slate.
        drawn = (
            _softmax([scores[a.id] for a in ranked], preset.temperature)
            if mode == "single" and preset.temperature
            else None
        )
        rule = zip(ranked, drawn, strict=True) if drawn else ((a, 1.0) for a in best)
        for a, p in rule:
            chance[a.id] += (1 - preset.slice_share) * p
        for a in short:
            chance[a.id] += preset.slice_share * (spread[a.id] if spread else n / len(short))
        if rng.random() < preset.slice_share:
            method = "uniform-slice"
            picked = rng.choices(short, weights=[spread[a.id] for a in short]) if spread else rng.sample(short, n)
        else:
            picked = rng.choices(ranked, weights=drawn) if drawn else list(best)
        if mode == "slate":
            rng.shuffle(picked)  # so a place on the screen says nothing about the score
    else:
        picked = []
    return Decision(
        id=id,
        person=person,
        surface=surface,
        at=at,
        mode=mode,
        presentation=presentation,
        method=method,
        size=size,
        preset=preset,
        snapshot=snapshot,
        candidates=tuple(
            Considered(
                id=a.id,
                set_aside=set_aside[a.id],
                score=scores.get(a.id),
                accept=a.accept if adaptive else None,
                fulfilment=a.fulfilment if adaptive else None,
                desirability=a.desirability if adaptive else None,
                cost=a.cost if adaptive else None,
                order=a.order,
                rest=a.rest,
                # A copy all the way down, in the log's own shapes: the record keeps what was true when it was decided.
                features=json.loads(json.dumps(dict(a.features))) if adaptive else {},
                group=a.group,
                exposure=a.exposure if adaptive else None,
                own=a.utility is not None,  # also where nothing was scored, so a replay builds it the same
                chance=min(1.0, chance[a.id]) if a.id in chance else None,
            )
            for a in activities
        ),
        offered=tuple(
            Offered(a.id, i, min(1.0, conditional[i] if conditional else chance[a.id])) for i, a in enumerate(picked)
        ),
        rest=tuple(a.id for a in activities if a.rest),
    )


def replay(d: Decision) -> Decision:
    """The decision made again from its own record. Equal to `d` unless the rule has changed since or the record has."""
    activities = [
        Activity(
            id=c.id,
            desirability=c.desirability,
            accept=1.0 if c.accept is None else c.accept,
            fulfilment=1.0 if c.fulfilment is None else c.fulfilment,
            cost=0.0 if c.cost is None else c.cost,
            # An app's own score is taken as logged (a placeholder where nothing was scored); so is any record from before
            # `own` was kept. The rule is made again otherwise.
            utility=(0.0 if c.score is None else c.score) if c.own is not False else None,
            order=c.order,
            rest=c.rest,
            features=c.features,
            group=c.group,
            exposure=c.exposure or 0.0,
        )
        for c in d.candidates
    ]
    again = _choose(
        activities,
        {c.id: c.set_aside for c in d.candidates},
        preset=d.preset,
        id=d.id,
        person=d.person,
        surface=d.surface,
        at=d.at,
        mode=d.mode,
        size=d.size,
        presentation=d.presentation,
        adaptive=d.method != "fixed-order",
        snapshot=d.snapshot,
    )
    # A record from before exposure or `own` was kept has none: leave it so, as it was (neither is an input to a choice
    # made from the logged scores, and an exposure only discounts the rule's score, which was logged discounted).
    return replace(
        again,
        candidates=tuple(
            replace(n, exposure=o.exposure, own=o.own) for n, o in zip(again.candidates, d.candidates, strict=True)
        ),
    )
