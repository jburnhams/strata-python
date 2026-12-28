"""`strata.maths.path_count@1`: every task, both worked examples, route validity and a 1000-seed sweep."""

# ruff: noqa: S311
from __future__ import annotations

import math
import random
from typing import Any

import pytest
from pydantic import ValidationError

from strata_python.maths import path_count
from strata_python.maths.path_count import (
    PathCountGenerator,
    PathCountGeneratorParams,
    PathCountParams,
    all_routes,
    check_path_count,
    crossing_counts,
    reachable,
    route_length,
)
from strata_python.templates.model import EmptyModel, Step, VerificationContext, Wording

GEN = PathCountGenerator()


def _build(params: PathCountGeneratorParams, seed: int) -> Any:
    return GEN.generate(
        VerificationContext(), params, EmptyModel(), Wording(), Step(label="s", scaffolding="independent"),
        random.Random(seed),
    )  # fmt: skip


def _n(i: str, x: float, y: float, **kw: Any) -> dict[str, Any]:
    return {"id": i, "x": x, "y": y, **kw}


def _e(a: str, b: str, **kw: Any) -> dict[str, Any]:
    return {"a": a, "b": b, **kw}


def _grid22() -> PathCountParams:
    nodes = [_n(f"{c}{r}", 0.1 + 0.4 * c, 0.9 - 0.4 * r) for r in range(3) for c in range(3)]
    edges = [_e(f"{c}{r}", f"{c + 1}{r}") for r in range(3) for c in range(2)]
    edges += [_e(f"{c}{r}", f"{c}{r + 1}") for r in range(2) for c in range(3)]
    return PathCountParams.model_validate(
        {"task": "all-routes", "nodes": nodes, "edges": edges, "starts": ["00"], "goals": ["22"], "monotone": True}
    )


def _walk(moves: str) -> list[str]:
    c = r = 0
    path = ["00"]
    for m in moves:
        c, r = (c + 1, r) if m == "R" else (c, r + 1)
        path.append(f"{c}{r}")
    return path


def test_worked_example_all_routes() -> None:
    p = _grid22()
    six = [_walk(m) for m in ("RRUU", "RURU", "RUUR", "URRU", "URUR", "UURR")]
    assert check_path_count(p, {"paths": six, "total": 6}).correct
    assert check_path_count(p, {"paths": [*six, []], "total": 6}).correct
    five = [r for r in six if r != _walk("URRU")]
    v = check_path_count(p, {"paths": five, "total": 5})
    assert v.reason == "missing_route"
    assert v.score == pytest.approx(5 / 6)
    assert check_path_count(p, {"paths": six, "total": 5}).reason == "wrong_total"
    assert check_path_count(p, {"paths": six}).reason == "no_total"
    assert check_path_count(p, {"paths": [*six, six[0]], "total": 6}).reason == "duplicate_route"
    down = ["00", "01", "11", "10", "20", "21", "22"]
    assert check_path_count(p, {"paths": [down], "total": 1}).reason == "gap"


@pytest.mark.parametrize(("w", "h"), [(1, 1), (2, 2), (3, 2), (4, 3)])
def test_route_count_is_binomial(w: int, h: int) -> None:
    nodes = [_n(f"{c}_{r}", c / w, 1 - r / h) for r in range(h + 1) for c in range(w + 1)]
    edges = [_e(f"{c}_{r}", f"{c + 1}_{r}") for r in range(h + 1) for c in range(w)]
    edges += [_e(f"{c}_{r}", f"{c}_{r + 1}") for r in range(h) for c in range(w + 1)]
    p = PathCountParams.model_validate(
        {
            "task": "all-routes",
            "nodes": nodes,
            "edges": edges,
            "starts": ["0_0"],
            "goals": [f"{w}_{h}"],
            "monotone": True,
            "grids": max(10, math.comb(w + h, w)),
        }
    )
    assert len(all_routes(p)) == math.comb(w + h, w)


def test_worked_example_sum_route() -> None:
    p = PathCountParams.model_validate(
        {
            "task": "sum-route",
            "nodes": [_n("s", 0, 0.5, value=2), _n("a", 0.5, 0.1, value=5), _n("b", 0.5, 0.9, value=4),
                      _n("g", 1, 0.5, value=6)],
            "edges": [_e("s", "a"), _e("a", "g"), _e("s", "b"), _e("b", "g")],
            "starts": ["s"], "goals": ["g"], "target_sum": 13,
        }
    )  # fmt: skip
    assert check_path_count(p, {"paths": [["s", "a", "g"]]}).correct
    assert check_path_count(p, {"paths": [["s", "b", "g"]]}).reason == "wrong_sum"
    assert check_path_count(p, {"paths": [["s", "g"]]}).reason == "gap"
    assert check_path_count(p, {"paths": [["a", "g"]]}).reason == "wrong_end"
    assert check_path_count(p, {"paths": [["s", "a", "s"]]}).reason == "revisit"
    assert check_path_count(p, {"paths": []}).reason == "no_route"


def _fork(task: str, lengths: tuple[float, float], **kw: Any) -> PathCountParams:
    """Two routes s to g by a middle node at the given heights."""
    nodes = [_n("s", 0.1, 0.5), _n("g", 0.9, 0.5), _n("u", 0.5, 0.5 - lengths[0]), _n("d", 0.5, 0.5 + lengths[1])]
    return PathCountParams.model_validate(
        {
            "task": task,
            "nodes": nodes,
            "edges": [_e("s", "u"), _e("u", "g"), _e("s", "d"), _e("d", "g")],
            "routes": [{"id": "r1", "path": ["s", "u", "g"]}, {"id": "r2", "path": ["s", "d", "g"]}],
            **kw,
        }
    )


def test_extreme_and_compare() -> None:
    p = _fork("extreme", (0.0, 0.4))
    assert check_path_count(p, {"choice": ["r1"]}).correct
    assert check_path_count(p, {"choice": ["r2"]}).reason == "wrong_choice"
    assert check_path_count(_fork("extreme", (0.0, 0.4), want="longest"), {"choice": ["r2"]}).correct
    tie = _fork("extreme", (0.3, 0.3))
    assert check_path_count(tie, {"choice": ["r1"]}).correct
    assert check_path_count(tie, {"choice": ["r2"]}).correct
    same = _fork("compare", (0.3, 0.3))
    assert check_path_count(same, {"choice": ["r1", "r2"]}).correct
    assert check_path_count(same, {"choice": ["r1"]}).reason == "are_equal"
    differ = _fork("compare", (0.0, 0.4))
    assert check_path_count(differ, {"choice": ["r1"]}).correct
    assert check_path_count(differ, {"choice": ["r1", "r2"]}).reason == "not_equal"


def test_reach_with_direction_and_islands() -> None:
    p = PathCountParams.model_validate(
        {
            "task": "reach",
            "nodes": [_n("m1", 0, 0), _n("m2", 0, 1), _n("g", 1, 0), _n("x", 1, 1)],
            "edges": [_e("m1", "g"), _e("x", "m2", directed=True)],
            "starts": ["m1", "m2"],
            "goals": ["g"],
        }
    )
    assert reachable(p) == {"m1": True, "m2": False}
    assert check_path_count(p, {"reach": {"m1": True, "m2": False}}).correct
    assert check_path_count(p, {"reach": {"m1": True, "m2": True}}).reason == "wrong_reach"
    assert check_path_count(p, {"reach": {"m1": True}}).reason == "incomplete"
    assert check_path_count(p, {"reach": {"m1": 1, "m2": 0}}).reason == "invalid_value"


def _crossings(**kw: Any) -> PathCountParams:
    # Two equal shortest ways from s to g, with 1 and 2 crossings; a longer way with none.
    return PathCountParams.model_validate(
        {
            "task": "crossings",
            "nodes": [_n("s", 0.1, 0.5, crossing=True), _n("a", 0.3, 0.3, crossing=True), _n("b", 0.7, 0.3, crossing=True),
                      _n("c", 0.3, 0.7, crossing=True), _n("d", 0.7, 0.7), _n("g", 0.9, 0.5, crossing=True),
                      _n("z", 0.5, 0.0)],
            "edges": [_e("s", "a"), _e("a", "b"), _e("b", "g"), _e("s", "c"), _e("c", "d"), _e("d", "g"),
                      _e("s", "z"), _e("z", "g")],
            "starts": ["s"], "goals": ["g"], **kw,
        }
    )  # fmt: skip


def test_crossings_ties_ends_and_traced_route() -> None:
    p = _crossings()
    assert crossing_counts(p) == {1, 2}
    assert check_path_count(p, {"count": 1}).correct
    assert check_path_count(p, {"count": 2}).correct
    assert check_path_count(p, {"count": 0}).reason == "off_by_one"
    # A longer way has no crossings, but the question asks about a shortest one.
    assert check_path_count(p, {"count": 0, "paths": [["s", "z", "g"]]}).reason == "off_by_one"
    assert check_path_count(_crossings(trace=True), {"count": 1}).reason == "no_route"
    assert check_path_count(_crossings(trace=True), {"count": 1, "paths": [["s", "a"]]}).reason == "wrong_end"


def test_rank_closest_and_furthest() -> None:
    base = {
        "task": "rank",
        "nodes": [_n("s", 0, 0), _n("g1", 0.2, 0), _n("g2", 0.5, 0), _n("g3", 1, 0)],
        "edges": [_e("s", "g1"), _e("g1", "g2"), _e("g2", "g3")],
        "starts": ["s"],
        "goals": ["g2", "g1", "g3"],
    }
    assert check_path_count(PathCountParams.model_validate(base), {"choice": ["g1"]}).correct
    far = PathCountParams.model_validate({**base, "want": "longest"})
    assert check_path_count(far, {"choice": ["g3"]}).correct
    assert check_path_count(far, {"choice": ["g1"]}).reason == "wrong_choice"


def test_points_make_a_road_longer() -> None:
    p = _fork("extreme", (0.0, 0.0))
    bent = p.model_copy(update={"edges": (p.edges[0].model_copy(update={"points": ((0.3, 0.0),)}), *p.edges[1:])})
    longer, shorter = route_length(bent, ["s", "u", "g"]), route_length(p, ["s", "u", "g"])
    assert longer is not None
    assert shorter is not None
    assert longer > shorter


@pytest.mark.parametrize(
    "bad",
    [
        {"task": "reach", "nodes": [_n("a", 0, 0), _n("a", 1, 1)], "edges": [_e("a", "a")]},
        {"task": "reach", "nodes": [_n("a", 0, 0), _n("b", 1, 1)], "edges": [_e("a", "c")], "starts": ["a"], "goals": ["b"]},
        {"task": "reach", "nodes": [_n("a", 0, 0), _n("b", 1, 1)], "edges": [_e("a", "b")]},
        {"task": "extreme", "nodes": [_n("a", 0, 0), _n("b", 1, 1)], "edges": [_e("a", "b")]},
        {"task": "sum-route", "nodes": [_n("a", 0, 0, value=1), _n("b", 1, 1, value=1)], "edges": [_e("a", "b")],
         "starts": ["a"], "goals": ["b"], "target_sum": 99},
    ],
)  # fmt: skip
def test_bad_maps(bad: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        PathCountParams.model_validate(bad)


HOSTILE: list[dict[str, Any]] = [
    {},
    {"choice": "r1"},
    {"choice": [1]},
    {"choice": ["r1"] * 99},
    {"count": 10**30},
    {"count": float("nan")},
    {"paths": [["x" * 99]]},
    {"paths": [["s"] * 1000]},
    {"paths": [[]] * 999},
    {"paths": [None]},
    {"reach": []},
]


@pytest.mark.parametrize("response", HOSTILE)
def test_hostile_responses(response: dict[str, Any]) -> None:
    for p in (_grid22(), _crossings(), _fork("extreme", (0.0, 0.4))):
        assert not check_path_count(p, response).correct


@pytest.mark.parametrize("task", ["extreme", "compare", "reach", "crossings", "rank", "all-routes", "sum-route"])
def test_seed_sweep(task: str) -> None:
    params = PathCountGeneratorParams.model_validate({"task": task})
    for seed in range(1000 if task in ("extreme", "sum-route") else 150):
        built = _build(params, seed)
        assert GEN.verify_round(built, built.key) == [], (task, seed)
        samples = GEN.sample_responses(built, built.key)
        for ok in samples.valid:
            assert GEN.check(built.key, ok).correct
        for bad in samples.invalid:
            assert not GEN.check(built.key, bad).correct
        for trap in samples.traps:
            assert GEN.check(built.key, trap.response).reason == trap.misconception
        if seed < 20:
            assert _build(params, seed) == built


def test_random_reach_is_not_read_off_the_layout() -> None:
    angles = [math.radians(d / 2) for d in range(360)]
    for seed in range(300):
        p = path_count._random_reach(random.Random(seed))
        goal = p.goals[0]
        answers = path_count.reachable(p)
        assert sorted(answers.values()) == [False, False, True, True]
        at = {n.id: (n.x, n.y) for n in p.nodes}
        yes = [at[s] for s, ok in answers.items() if ok]
        no = [at[s] for s, ok in answers.items() if not ok]
        for a in angles:  # no ruled line parts the flag and its starts from the others
            first = [x * math.cos(a) + y * math.sin(a) for x, y in (at[goal], *yes)]
            second = [x * math.cos(a) + y * math.sin(a) for x, y in no]
            assert max(first) >= min(second) - 1e-9
        near = [math.dist(at[goal], q) for q in yes]
        far = [math.dist(at[goal], q) for q in no]
        assert min(far) < max(near)
        assert min(near) < max(far)
