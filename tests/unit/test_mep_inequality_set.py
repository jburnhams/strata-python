"""`strata.maths.inequality_set@1`: the spec's worked examples, acceptance checks and edge cases."""

from __future__ import annotations

import itertools
import json
import random
from typing import Any, cast

import pytest
from pydantic import ValidationError

from strata_python.maths.inequality_set import (
    InequalitySetGenerator,
    InequalitySetParams,
    example_response,
    grade_inequality,
    solve,
    true_signs,
)
from strata_python.templates.model import BuiltRound, EmptyModel, Step, VerificationContext, Wording

GEN = InequalitySetGenerator()


def _params(**kw: Any) -> InequalitySetParams:
    return InequalitySetParams.model_validate(kw)


def _c(left: object, op: str, right: object, **kw: Any) -> dict[str, Any]:
    return {"left": left, "op": op, "right": right, **kw}


def _build(p: InequalitySetParams, seed: int = 0) -> BuiltRound:
    step = Step(label="x", scaffolding="independent")
    return GEN.generate(VerificationContext(), p, EmptyModel(), Wording(), step, random.Random(seed))  # noqa: S311


@pytest.mark.parametrize("mode", [None, "any", "all", "signs", "pairs"])
def test_seed_sweep(mode: str | None) -> None:
    p = _params(mode=mode)
    for seed in range(500):
        built = _build(p, seed)
        assert GEN.verify_round(built, built.key) == []
        samples = GEN.sample_responses(built, built.key)
        assert all(GEN.check(built.key, r).correct for r in samples.valid), (seed, built.stimulus)
        assert not any(GEN.check(built.key, r).correct for r in samples.invalid)
        for trap in samples.traps:
            verdict = GEN.check(built.key, trap.response)
            assert not verdict.correct
            assert verdict.reason == trap.misconception
        assert not {"values", "set", "signs", "pairs"} & set(built.stimulus)
        if seed < 20:
            assert _build(p, seed) == built
            json.dumps(built.stimulus)


def test_worked_example_all() -> None:
    p = _params(
        mode="all",
        vars={"n": {"input": "choose"}},
        constraints=[_c(9, "<", "n"), _c("n", "<", 13)],
        domain={"min": 0, "max": 20},
    )
    assert grade_inequality(p, {"set": {"n": [12, 10, 11, 11]}}).verdict.correct
    wrong = grade_inequality(p, {"set": {"n": [9, 10, 11, 12]}})
    assert (wrong.verdict.correct, wrong.extra, wrong.missing) == (False, 1, 0)
    assert wrong.verdict.reason == "boundary_included"
    short = grade_inequality(p, {"set": {"n": [10]}})
    assert (short.missing, short.verdict.reason) == (2, "missing_values")
    assert not grade_inequality(p, {"set": {"n": []}}).verdict.correct


def test_worked_example_any() -> None:
    constraints = [_c(4, ">=", "b"), _c("b", "<=", "c"), _c("a", ">=", "b")]
    p = _params(mode="any", vars={"a": {}, "b": {}, "c": {}}, constraints=constraints)
    assert grade_inequality(p, {"values": {"a": 2, "b": 1, "c": 5}}).verdict.correct
    wrong = grade_inequality(p, {"values": {"a": 3, "b": 5, "c": 6}})
    assert not wrong.verdict.correct
    assert wrong.constraints == (False, True, False)


def _truth(c: dict[str, Any], env: dict[str, int]) -> bool:
    def val(e: Any) -> int:
        if isinstance(e, str):
            return env[e]
        if isinstance(e, int):
            return e
        ((op, (a, b)),) = e.items()
        return val(a) + val(b) if op == "add" else val(a) - val(b)

    left, right = val(c["left"]), val(c["right"])
    return {
        "<": left < right,
        ">": left > right,
        "=": left == right,
        "<=": left <= right,
        ">=": left >= right,
        "!=": left != right,
    }[c["op"]]


def _operand(rng: random.Random, names: list[str]) -> object:
    total = {rng.choice(["add", "sub"]): [rng.choice(names), rng.randint(0, 5)]}
    return rng.choice([*names, rng.randint(0, 10), total])


def test_solver_agrees_with_exhaustive_search() -> None:
    rng = random.Random(1)  # noqa: S311
    solvable = 0
    for _ in range(120):
        names = ["a", "b", "c"][: rng.randint(1, 3)]
        constraints = [
            _c(rng.choice(names), rng.choice(["<", ">", "=", "<=", ">=", "!="]), _operand(rng, names))
            for _ in range(rng.randint(1, 3))
        ]
        kw = {"mode": "any", "vars": {n: {"max": 10} for n in names}, "constraints": constraints}
        envs = [dict(zip(names, c, strict=True)) for c in itertools.product(range(11), repeat=len(names))]
        brute = [env for env in envs if all(_truth(c, env) for c in constraints)]
        if not brute:
            with pytest.raises(ValidationError):
                InequalitySetParams.model_validate(kw)
            continue
        p = InequalitySetParams.model_validate(kw)
        assert solve(p) == brute[0]
        for env in envs:
            assert grade_inequality(p, {"values": env}).verdict.correct == (env in brute)
        solvable += 1
    assert solvable > 40


def test_difference_constraint() -> None:
    p = _params(mode="any", vars={"a": {}, "b": {}}, constraints=[_c("a", ">", "b", by=3)])
    assert grade_inequality(p, {"values": {"a": 3, "b": 0}}).verdict.correct  # zero is allowed
    assert not grade_inequality(p, {"values": {"a": 4, "b": 0}}).verdict.correct
    assert not grade_inequality(p, {"values": {"a": 0, "b": 3}}).verdict.correct


def test_blank_is_not_zero() -> None:
    p = _params(mode="any", vars={"a": {}}, constraints=[_c("a", "<", 4)])
    assert grade_inequality(p, {"values": {"a": 0}}).verdict.correct
    for values in ({}, {"a": None}):
        assert grade_inequality(p, {"values": values}).verdict.reason == "blank"


def test_balance_hidden_number() -> None:
    domain = {"min": 0, "max": 5}
    light = _params(mode="all", vars={"n": {}}, constraints=[_c({"sub": [4, "n"]}, ">", 2)], domain=domain)
    assert example_response(light) == {"set": {"n": [0, 1]}}
    heavy = _params(mode="all", vars={"n": {"max": 4}}, constraints=[_c({"sub": [4, "n"]}, "<", 2)], domain=domain)
    assert example_response(heavy) == {"set": {"n": [3, 4]}}


def test_distinct_rows_parity_and_coloured() -> None:
    p = _params(
        mode="any",
        vars={n: {"max": 3} for n in "abcd"},
        constraints=[_c({"add": ["a", "b"]}, "=", 1), _c({"add": ["c", "d"]}, "=", 1)],
        distinct_rows=[["a", "b"], ["c", "d"]],
    )
    assert grade_inequality(p, {"values": {"a": 0, "b": 1, "c": 1, "d": 0}}).verdict.correct
    assert grade_inequality(p, {"values": {"a": 0, "b": 1, "c": 0, "d": 1}}).verdict.reason == "repeated_row"
    even = _params(mode="any", vars={"a": {"parity": "even"}}, constraints=[_c("a", "<", 5)])
    assert grade_inequality(even, {"values": {"a": 3}}).verdict.reason == "parity"
    col = _params(mode="any", vars={"a": {"coloured_equals": True, "max": 2}}, constraints=[_c(0, "<", "a")])
    assert grade_inequality(col, {"values": {"a": 2}, "coloured": {"a": 2}}).verdict.correct
    assert grade_inequality(col, {"values": {"a": 2}, "coloured": {"a": 1}}).verdict.reason == "colour_mismatch"


def test_accept_needs_distinct_values() -> None:
    p = _params(mode="any", vars={"a": {}}, constraints=[_c("a", "<", 4)], accept=2)
    assert grade_inequality(p, {"values": {"a": [3, 0]}}).verdict.correct
    assert grade_inequality(p, {"values": {"a": [3, 3]}}).verdict.reason == "repeated_value"
    assert not grade_inequality(p, {"values": {"a": [3]}}).verdict.correct
    assert not grade_inequality(p, {"values": {"a": [3, True]}}).verdict.correct
    with pytest.raises(ValidationError):
        _params(mode="any", vars={"a": {"max": 0}}, constraints=[_c("a", "<", 4)], accept=2)


def test_signs() -> None:
    assert true_signs(2, 3) == ["<", "<=", "!="]
    assert true_signs(3, 3) == ["=", "<=", ">="]
    p = _params(mode="signs", stacks=[{"left": 2, "right": 3, "boxes": 3}])
    assert grade_inequality(p, {"signs": [["!=", "<", "<="]]}).verdict.correct
    assert grade_inequality(p, {"signs": [["<", "<", "<="]]}).verdict.reason == "repeated_sign"
    assert grade_inequality(p, {"signs": [["<", None, None]]}).verdict.reason == "blank"
    assert grade_inequality(p, {"signs": [["<", "<=", ">"]]}).verdict.reason == "wrong_sign"


def test_pairs() -> None:
    p = _params(mode="pairs", sum_to=4)
    good = [[a, 4 - a] for a in range(5)]
    assert grade_inequality(p, {"pairs": [*reversed(good), [None, None]]}).verdict.correct
    zero = grade_inequality(p, {"pairs": good[1:-1]})
    assert (zero.verdict.reason, zero.missing) == ("missed_zero", 2)
    assert grade_inequality(p, {"pairs": [*good, [4, 0]]}).verdict.reason == "repeated_pair"
    assert grade_inequality(p, {"pairs": [*good[1:], [1, 4]]}).verdict.reason == "wrong_total"
    assert not grade_inequality(p, {"pairs": [*good, [1, None]]}).verdict.correct


@pytest.mark.parametrize("bad", [True, 2.0, "2", None, [2], float("nan"), 10**100, -1])
def test_non_integers_rejected(bad: object) -> None:
    p = _params(mode="any", vars={"a": {}}, constraints=[_c("a", "<", 4)])
    assert not grade_inequality(p, {"values": {"a": bad}}).verdict.correct


@pytest.mark.parametrize("mode", ["any", "all", "signs", "pairs"])
def test_hostile_responses(mode: str) -> None:
    built = _build(_params(mode=mode), 5)
    key = next(iter(GEN.sample_responses(built, built.key).valid[0]))
    text = '[null, 1, "x", [1], [[1]], [null], {"a": {}}, [[{}, {}]], [["<", {}]], {"n": [true]}]'
    for bad in [*cast("list[object]", json.loads(text)), list(range(5000))]:
        assert not GEN.check(built.key, {key: bad}).correct


_DEEP = {"add": [{"add": [{"add": [{"add": [1, 1]}, 1]}, 1]}, 1]}


@pytest.mark.parametrize(
    "kw",
    [
        {"mode": "any", "vars": {"a": {}}, "constraints": [_c("a", "<", 0)]},
        {"mode": "any", "vars": {"a": {}, "b": {}}, "constraints": [_c("a", "<", "b"), _c("b", "<", "a")]},
        {"mode": "any", "vars": {"a": {}}, "constraints": [_c("z", "<", 1)]},
        {"mode": "any", "vars": {"a": {}}, "constraints": [_c("a", "<", "__import__('os')")]},
        {"mode": "any", "vars": {"a": {}}, "constraints": [_c({"mul": [1, 2]}, "<", "a")]},
        {"mode": "any", "vars": {"a": {}}, "constraints": [_c(_DEEP, "<", "a")]},
        {"mode": "all", "vars": {"a": {}}, "constraints": [_c("a", "<", 5)]},
        {
            "mode": "all",
            "vars": {"a": {}, "b": {}},
            "constraints": [_c("a", "<", "b")],
            "domain": {"min": 0, "max": 5},
        },
        {"mode": "signs", "vars": {"a": {}}},
        {"mode": "pairs", "sum_to": 5, "rows": 2},
        {"vars": {"a": {}}, "constraints": [_c("a", "<", 1)]},
        {"mode": "any", "vars": {"a": {"min": 5, "max": 1}}, "constraints": [_c("a", "<", 1)]},
    ],
)
def test_invalid_params(kw: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        InequalitySetParams.model_validate(kw)
