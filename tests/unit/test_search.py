"""strata_python.search: annealing over combinations, on made-up scoring functions."""

import random

import pytest

from strata_python import search as S

SPACE = S.Space(
    {"author": ("a1", "a2", "a3"), "judge": ("j1", "j2", "a1"), "scorer": ("s1", "s2")},
    valid=lambda p: p["author"] != p["judge"],
)
ITEMS = [f"item {i}" for i in range(20)]
GOOD = ("a2", "j1", "s1")


def score(p: S.Point) -> float:
    return 0.9 if p == GOOD else 0.5 if p[0] == "a2" else 0.2


def fake(calls: list | None = None):
    def evaluate(p, items):
        if calls is not None:
            calls.append((p, list(items)))
        return S.Result({i: score(p) for i in items}, {i: score(p) + 0.05 for i in items}, cost=0.01 * len(items))

    return evaluate


def test_the_space_lists_only_valid_combinations():
    pts = SPACE.points()
    assert len(pts) == 16  # 18 minus a1 judging itself under each of the two scorers
    assert all(SPACE.ok(p) for p in pts)
    assert ("a1", "a1", "s1") not in pts
    assert SPACE.as_dict(GOOD) == {"author": "a2", "judge": "j1", "scorer": "s1"}
    assert S.Space({"x": (1, 2)}).points() == [(1,), (2,)]  # no rule: every combination


def test_a_neighbour_changes_exactly_one_factor_and_stays_valid():
    rng = random.Random(1)  # noqa: S311
    for _ in range(50):
        p = SPACE.start(rng)
        q = SPACE.neighbour(p, rng)
        assert q != p
        assert SPACE.ok(q)
        assert sum(a != b for a, b in zip(p, q, strict=True)) == 1
    assert S.Space({"a": (1,), "b": (2,)}).neighbour((1, 2), rng) == (1, 2)


def test_a_space_with_no_valid_combination_is_refused():
    with pytest.raises(ValueError, match="no valid combination"):
        S.anneal(S.Space({"a": ("x",), "b": ("x",)}, valid=lambda p: p["a"] != p["b"]), ITEMS, fake())


def test_the_search_converges_on_the_best_combination_without_trying_them_all():
    calls: list = []
    records, trail = S.anneal(SPACE, ITEMS, fake(calls), steps=30, seed=3)
    top = S.ranking(records)[0]
    assert top.point == GOOD
    assert top.mean == pytest.approx(0.9)
    assert len(trail) == 30
    assert trail[-1].best == GOOD
    seen: dict = {}
    for p, items in calls:  # an item is never asked of the same combination twice
        assert not set(items) & seen.setdefault(p, set())
        seen[p].update(items)
    asked = sum(len(items) for _, items in calls)
    assert asked < len(SPACE.points()) * len(ITEMS) / 2  # well under half of what the full grid would evaluate


def test_the_same_seed_gives_the_same_walk():
    a = S.anneal(SPACE, ITEMS, fake(), steps=10, seed=5)[1]
    b = S.anneal(SPACE, ITEMS, fake(), steps=10, seed=5)[1]
    assert [t.point for t in a] == [t.point for t in b]
    assert [t.accepted for t in a] == [t.accepted for t in b]


def test_a_clear_loser_gets_only_its_probe_and_a_contender_gets_more():
    records, _ = S.anneal(SPACE, ITEMS, fake(), steps=25, probe=3, top_up=6, margin=0.1, seed=2)
    behind = [r for r in records.values() if r.mean is not None and r.mean < 0.5 and r.point != GOOD]
    assert behind
    assert all(r.n <= 3 + 6 for r in behind)
    assert records[GOOD].n >= 9


def test_lost_items_are_left_out_and_asked_again():
    asked: list = []

    def evaluate(p, items):
        asked.append(list(items))
        return S.Result({i: None if len(asked) == 1 else 0.5 for i in items})  # the whole first probe lost

    one = S.Space({"a": ("a",)})
    records, trail = S.anneal(one, ITEMS, evaluate, steps=3, probe=2, top_up=2, seed=0)
    r = records[("a",)]
    assert trail[0].value is None
    assert trail[0].accepted  # nothing scored: it is the start all the same
    assert set(asked[0]) <= set(asked[1])
    assert r.n >= 2
    assert r.mean == 0.5


def test_the_search_stops_when_the_spend_is_reached():
    log: list = []
    _, trail = S.anneal(SPACE, ITEMS, fake(), steps=30, probe=4, top_up=4, max_cost=0.2, log=log.append, seed=1)
    assert len(trail) < 30
    assert any("stopping" in m for m in log)


def test_the_gap_is_the_second_readings_distance_from_the_score():
    r = S.Record(GOOD)
    r.add(S.Result({"x": 0.8, "y": 0.4, "z": None}, {"x": 0.9, "y": 0.2, "z": 0.7}, 0.1, 0.02))
    assert r.n == 2
    assert r.mean == pytest.approx(0.6)
    assert r.gap() == pytest.approx(0.15)
    assert (r.cost, r.overhead, r.runs) == (0.1, 0.02, 3)  # the lost run cost money too
    assert S.Record(GOOD).mean is None
    assert S.Record(GOOD).gap() is None
    assert S.Record(GOOD).value() is None
    assert S.ranking({GOOD: S.Record(GOOD)}) == []


def test_a_cost_weight_makes_a_cheaper_slightly_worse_combination_win():
    space = S.Space({"m": ("cheap", "dear")})

    def evaluate(p, items):
        cheap = p == ("cheap",)
        return S.Result(dict.fromkeys(items, 0.80 if cheap else 0.85), cost=(0.001 if cheap else 0.05) * len(items))

    for weight, winner in ((0.0, ("dear",)), (2.0, ("cheap",))):
        records, _ = S.anneal(space, ITEMS, evaluate, steps=6, cost_weight=weight, seed=0)
        assert S.ranking(records, cost_weight=weight)[0].point == winner
    assert records[("dear",)].cost_per_run == pytest.approx(0.05)
    assert records[("dear",)].value(2.0) == pytest.approx(0.85 - 0.1)


def test_rung_sizes_double_up_to_all_the_items():
    assert S.rung_sizes(50) == [8, 16, 32, 50]
    assert S.rung_sizes(8) == [8]
    assert S.rung_sizes(5) == [5]
    assert S.rung_sizes(16) == [8, 16]


def test_the_race_order_is_fixed_per_seed_whatever_order_the_items_come_in():
    a = S.race_order(ITEMS, 0)
    assert a == S.race_order(list(reversed(ITEMS)), 0)
    assert sorted(a) == sorted(ITEMS)
    assert S.race_order(ITEMS, 1) != a


def _record(point, values):
    r = S.Record(point)
    r.add(S.Result(dict(enumerate(values))))
    return r


def test_only_a_point_wholly_behind_the_leader_is_dropped_and_never_a_kept_one():
    lead = _record(("lead",), [0.9, 0.92, 0.88, 0.91])
    close = _record(("close",), [0.85, 0.95, 0.9, 0.88])
    far = _record(("far",), [0.2, 0.25, 0.22, 0.18])
    one = _record(("one",), [0.0])  # a single score: nothing to judge it by
    recs = {r.point: r for r in (lead, close, far, one)}
    assert S.clearly_behind(recs) == [("far",)]
    assert S.clearly_behind(recs, keep=[("far",)]) == []
    assert S.clearly_behind({}) == []


def test_the_race_drops_clear_losers_early_and_gives_the_rest_every_item():
    pts = [("good",), ("ok",), ("bad",), ("worse",)]
    quality = {"good": 0.9, "ok": 0.85, "bad": 0.2, "worse": 0.1}
    asked: list = []

    def evaluate(p, items):
        asked.append((p, len(items)))
        # a little spread across items, so an interval exists
        return S.Result({i: quality[p[0]] + 0.02 * (hash(i) % 3 - 1) / 3 for i in items}, cost=0.001 * len(items))

    records, dropped = S.race(pts, ITEMS, evaluate, keep=[("ok",)], seed=1)
    assert set(dropped) == {("bad",), ("worse",)}
    assert all(n == 8 for n in dropped.values())
    assert [records[p].n for p in pts] == [20, 20, 8, 8]
    again = len(asked)
    S.race(pts, ITEMS, evaluate, keep=[("ok",)], seed=1)
    assert len(asked) > again  # a new call has fresh records: caching lives in the caller's evaluate


def test_the_race_keeps_the_baseline_and_re_asks_items_that_were_lost():
    pts = [("base",), ("a",), ("b",)]
    calls: dict = {}

    def evaluate(p, items):
        calls[p] = calls.get(p, 0) + 1
        lost = p == ("a",) and calls[p] == 1  # the first rung of `a` is lost to a service being down
        return S.Result(dict.fromkeys(items, None if lost else 0.5))

    records, dropped = S.race(pts, ITEMS, evaluate, seed=0)
    assert dropped == {}
    assert records[("a",)].n == 20  # asked again in the next rung, so nothing was lost for good


def test_a_race_takes_the_apps_own_rule_for_who_is_behind():
    pts = [("x",), ("y",), ("z",)]
    _, dropped = S.race(
        pts,
        ITEMS,
        lambda p, items: S.Result(dict.fromkeys(items, 0.5)),
        behind=lambda recs: [p for p in recs if p == ("z",)],
        keep=[("y",)],
    )
    assert dropped == {("z",): 8}


def test_the_metropolis_rule_draws_only_when_a_move_loses():
    class Rng:
        def __init__(self):
            self.draws = 0

        def random(self):
            self.draws += 1
            return 0.5

    r = Rng()
    assert S.accept(0.1, 0.1, r)
    assert S.accept(0.0, 0.1, r)
    assert r.draws == 0
    assert S.accept(-0.01, 0.1, r)  # exp(-0.1) = 0.90 > 0.5
    assert not S.accept(-1.0, 0.1, r)  # exp(-10) is tiny
    assert r.draws == 2


def test_anneal_state_walks_any_state_and_skips_moves_that_are_not_allowed():
    rng = random.Random(4)  # noqa: S311

    def neighbour(x, _it, _temp):
        y = x + rng.choice([-3, -1, 1, 3])
        return None if y < 0 or y > 100 else y  # off the line: refused

    best, best_score = S.anneal_state(10, neighbour, lambda x: -abs(x - 42.0) / 10, iters=600, t0=0.5, rng=rng)
    assert best == 42
    assert best_score == 0.0
    # a geometric schedule works the same way and the temperature is handed to the move
    temps: list = []

    def watch(x, it, temp):
        temps.append((it, temp))
        return x

    S.anneal_state(0, watch, float, iters=4, t0=1.0, schedule="geometric", cooling=0.5, rng=rng)
    assert [t for _, t in temps] == [1.0, 0.5, 0.25, 0.125]
    temps.clear()
    S.anneal_state(0, watch, float, iters=4, t0=1.0, rng=rng)
    assert [round(t, 3) for _, t in temps] == [1.001, 0.751, 0.501, 0.251]
    assert S.anneal_state("a", lambda *_: None, lambda _s: 1.0, iters=3, rng=rng) == ("a", 1.0)


def test_a_zero_temperature_is_a_greedy_walk_and_never_divides_by_zero():
    assert S.accept(0.1, 0.0, random.Random(0))  # noqa: S311
    assert not S.accept(-0.1, 0.0, random.Random(0))  # noqa: S311
    records, trail = S.anneal(SPACE, ITEMS, fake(), steps=12, t0=0.0, seed=1)
    assert len(trail) == 12
    assert S.ranking(records)


def test_a_step_reports_the_items_it_evaluated_not_a_prefix():
    calls: list = []
    _, trail = S.anneal(SPACE, ITEMS, fake(calls), steps=8, probe=3, top_up=2, seed=2)
    by_step = [t.items for t in trail]
    assert all(len(set(x)) == len(x) for x in by_step)
    assert sum(len(x) for x in by_step) == sum(len(items) for _, items in calls)


def _seeded() -> random.Random:
    return random.Random(1)  # noqa: S311 - a seeded search, not security


def test_anneal_subset_finds_the_best_k_and_checks_its_arguments():
    values = [0.1, 0.9, 0.2, 0.8, 0.3, 0.7, 0.05, 0.95]

    def total(s: tuple[int, ...]) -> float:
        return sum(values[i] for i in s) / len(s)

    best, got = S.anneal_subset(8, 3, total, iters=800, rng=_seeded())
    assert best == (1, 3, 7)
    assert got == pytest.approx((0.9 + 0.8 + 0.95) / 3)
    assert S.anneal_subset(8, 3, total, iters=800, rng=_seeded()) == (best, got)  # deterministic
    assert S.anneal_subset(4, 4, total, iters=10, rng=_seeded())[0] == (0, 1, 2, 3)  # nothing to swap
    assert S.anneal_subset(4, 0, lambda s: 0.0, iters=10, rng=_seeded()) == ((), 0.0)
    with pytest.raises(ValueError, match="cannot choose"):
        S.anneal_subset(3, 5, total, iters=1, rng=_seeded())
    with pytest.raises(ValueError, match="distinct"):
        S.anneal_subset(5, 2, total, start=[1, 1], iters=1, rng=_seeded())
