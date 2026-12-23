# ruff: noqa: RUF001
from __future__ import annotations

import random
from typing import Any

import pytest
from pydantic import ValidationError

from strata_python.maths.feedback import maths_feedback
from strata_python.maths.product_puzzles import (
    ProductPuzzleGenerator,
    ProductPuzzleParams,
    check_product_puzzle,
    example_product_puzzle,
)


def puzzle(**kw: Any) -> ProductPuzzleParams:
    return ProductPuzzleParams.model_validate(kw)


def why(p: ProductPuzzleParams, response: dict[str, Any]) -> str | None:
    return check_product_puzzle(p, response).reason


def ok(p: ProductPuzzleParams) -> None:
    assert check_product_puzzle(p, example_product_puzzle(p)).correct, example_product_puzzle(p)


def times(a: str | int, b: str | int, value: str | int) -> dict[str, Any]:
    return {"terms": [a, b], "ops": ["×"], "value": value}


def test_made_puzzles_pass_their_own_check() -> None:
    gen = ProductPuzzleGenerator()
    for seed in range(100):
        made = gen.question(gen.params_model(), random.Random(seed))  # noqa: S311
        ok(made)
        for response, reason in gen.traps(made):
            assert why(made, response) == reason


def test_pyramid_accepts_every_order() -> None:
    nodes = [{"id": "t", "given": 16}] + [{"id": i} for i in ("m0", "m1", "b0", "b1", "b2")]
    p = puzzle(task="fill", nodes=nodes,
               rules=[times("m0", "m1", "t"), times("b0", "b1", "m0"), times("b1", "b2", "m1")])  # fmt: skip
    ok(p)
    for bottom in ((2, 2, 2), (2, 1, 2), (1, 2, 1)):
        b0, b1, b2 = bottom
        m0, m1 = b0 * b1, b1 * b2
        values = {"m0": m0, "m1": m1, "b0": b0, "b1": b1, "b2": b2}
        assert (why(p, {"values": values}) is None) == (m0 * m1 == 16)
    assert why(p, {"values": {}}) == "incomplete"
    assert why(p, {"values": {"zz": 1}}) == "invalid_value"


def test_factor_tree_symbols_and_division() -> None:
    tree = puzzle(task="fill", nodes=[{"id": "t", "given": 8}, {"id": "a", "min": 2}, {"id": "b", "min": 2}],
                  rules=[times("a", "b", "t")])  # fmt: skip
    assert why(tree, {"values": {"a": 2, "b": 4}}) is None
    assert why(tree, {"values": {"a": 8, "b": 1}}) == "wrong_value"
    same = puzzle(task="fill", nodes=[{"id": "a", "symbol": "x"}, {"id": "b", "symbol": "x"}],
                  rules=[times("a", "b", 16)])  # fmt: skip
    ok(same)
    assert why(same, {"values": {"a": 2, "b": 8}}) == "not_same"
    divide = puzzle(task="fill", nodes=[{"id": "a"}], rules=[{"terms": [12, "a"], "ops": ["÷"], "value": 4}])
    ok(divide)
    assert why(divide, {"values": {"a": 0}}) == "rule_false"


def test_several_values_for_one_box() -> None:
    rule = {"terms": [6, "n", 13], "ops": ["×", "+"], "rel": "<", "value": 55}
    every = puzzle(task="fill", nodes=[{"id": "n"}], rules=[rule], solutions={"need": 7, "all": list(range(7))})
    ok(every)
    assert why(every, {"solutions": [0, 1]}) == "too_few"
    some = puzzle(task="fill", nodes=[{"id": "n"}], rules=[{**rule, "rel": ">"}], solutions={"need": 3})
    assert why(some, {"solutions": [8, 9, 100]}) is None
    assert why(some, {"solutions": [8, 7, 9]}) == "rule_false"
    with pytest.raises(ValidationError, match="do not have"):
        puzzle(task="fill", nodes=[{"id": "n"}], rules=[rule], solutions={"need": 7, "all": [1]})


def test_shapes_on_a_grid() -> None:
    domino = {"id": "d", "cells": [[0, 0], [0, 1]]}
    tall = {"id": "v", "cells": [[0, 0], [1, 0]]}
    p = puzzle(task="shapes", grid=[[3, 8, 5], [8, 2, 12]], shapes=[domino, tall], target=24)
    ok(p)
    placed = {"d": {"at": [0, 0], "numbers": [3, 8]}, "v": {"at": [0, 2], "numbers": [5, 12]}}
    assert why(p, {"placements": placed}) == "wrong_product"
    assert why(p, {"placements": {**placed, "v": placed["d"]}}) == "overlap"
    assert why(p, {"placements": {**placed, "d": {"at": [0, 2], "numbers": []}}}) == "off_grid"
    every = puzzle(task="shapes", grid=[[3, 4, 3]], shapes=[domino], target=12, every=True)
    ok(every)
    assert why(every, {"placements": {"d": [{"at": [0, 0]}]}}) == "not_found"
    assert why(every, {"placements": {"d": [{"at": [0, 0]}, {"at": [0, 1]}]}}) is None


def lattice(target: int, symbols: list[str], **kw: Any) -> ProductPuzzleParams:
    values = {"o": 1, "t": 2, "s": 3, "e": 0}
    nodes = [{"id": f"n{i}", "symbol": s} for i, s in enumerate(symbols)]
    nodes += [{"id": f"k{s}", "symbol": s, "given": v} for s, v in values.items()]
    edges = [[f"n{i}", f"n{i + 1}"] for i in range(len(symbols) - 1)]
    return puzzle(task="route", nodes=nodes, edges=edges, starts=["n0"], goals=[f"n{len(symbols) - 1}"],
                  target=target, **kw)  # fmt: skip


def test_routes_and_no_route() -> None:
    none = lattice(1, ["o", "t", "o"])
    assert why(none, {"no_route": True}) is None
    ok(none)
    some = lattice(6, ["o", "t", "s", "o"])
    ok(some)
    assert why(some, {"no_route": True}) == "there_is_a_way"
    zero = lattice(0, ["o", "e", "o"])
    ok(zero)
    assert why(zero, {"path": ["n0", "n2"], "values": {}}) == "no_path"


def test_a_large_lattice_is_searched_within_its_budget() -> None:
    size = 7
    nodes = [{"id": f"n{r}-{c}", "given": 1 if (r, c) != (6, 6) else 5} for r in range(size) for c in range(size)]
    edges = [[f"n{r}-{c}", f"n{r}-{c + 1}"] for r in range(size) for c in range(size - 1)]
    edges += [[f"n{r}-{c}", f"n{r + 1}-{c}"] for r in range(size - 1) for c in range(size)]
    p = puzzle(task="route", nodes=nodes, edges=edges, starts=["n0-0"], goals=["n6-6"], target=5)
    ok(p)


@pytest.mark.parametrize("junk", [None, 1, "x", [], {}, [[]], {"a": None}, 10**40])
def test_junk_never_raises(junk: Any) -> None:
    made = [
        ProductPuzzleGenerator().question(ProductPuzzleGenerator().params_model(), random.Random(1)),  # noqa: S311
        puzzle(task="shapes", grid=[[1]], shapes=[{"id": "d", "cells": [[0, 0]]}], target=1),
        lattice(6, ["o", "t", "s", "o"]),
    ]
    for p in made:
        for field in ("values", "solutions", "placements", "path", "no_route"):
            key = {"question": p.model_dump(mode="json")}
            for response in ({field: junk}, {field: {"d": junk}}, {field: {"d": {"at": junk}}}, {field: [junk]}):
                assert not check_product_puzzle(p, response).correct
                assert maths_feedback("product_puzzles", key, response)
