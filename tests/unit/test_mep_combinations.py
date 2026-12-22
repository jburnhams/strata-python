from __future__ import annotations

import random
from typing import Any

import pytest
from pydantic import ValidationError

from strata_python.maths.combinations import (
    CombinationsGenerator,
    CombinationsParams,
    check_combinations,
    example_combinations,
    ways,
)
from strata_python.maths.rule_rewrite import RuleRewriteParams, check_rule_rewrite, example_response


def q(**kw: Any) -> CombinationsParams:
    return CombinationsParams.model_validate(kw)


GROUPS = [{"id": "A", "label": "Ann"}, {"id": "B", "label": "Bob"}]


def cards(*values: int) -> list[dict[str, Any]]:
    return [{"id": f"c{v}", "value": v, "art": "card"} for v in values]


@pytest.mark.parametrize("kind", ["share", "pick", "coins", "split", "chain"])
def test_examples_pass_and_traps_fail(kind: str) -> None:
    gen = CombinationsGenerator()
    for seed in range(100):
        made = gen.question(gen.params_model.model_validate({"kind": kind}), random.Random(seed))  # noqa: S311
        assert check_combinations(made, example_combinations(made)).correct, (seed, made)
        for response, reason in gen.traps(made):
            assert check_combinations(made, response).reason == reason, (seed, made)


def test_sharing_balls_counts_different_assignments() -> None:
    share = q(
        kind="share", items=[{"id": i} for i in "rwg"], groups=GROUPS, require=3, given=[{"A": ["r"], "B": ["w", "g"]}]
    )
    one, two, three = {"A": ["w"], "B": ["r", "g"]}, {"A": ["r", "w"], "B": ["g"]}, {"A": [], "B": ["r", "w", "g"]}
    assert check_combinations(share, {"ways": [one, two, three]}).correct
    again = check_combinations(share, {"ways": [one, one, two]})
    assert (again.correct, again.reason) == (False, "too_few")
    printed = {"A": ["r"], "B": ["g", "w"]}
    assert check_combinations(share, {"ways": [one, two, printed]}).reason == "too_few"
    assert check_combinations(share, {"ways": [one, two, {"A": ["w"], "B": ["r"]}]}).reason == "wrong_way"


def test_a_split_that_cannot_be_done_takes_only_that_answer() -> None:
    odd = q(kind="split", items=cards(1, 2, 3, 4, 5), groups=GROUPS, allow_impossible=True)
    assert check_combinations(odd, {"ways": [], "impossible": True}).correct
    assert not check_combinations(odd, {"ways": [{"A": ["c1"], "B": ["c2", "c3", "c4", "c5"]}]}).correct
    even = q(kind="split", items=cards(1, 2, 3, 4), groups=GROUPS, allow_impossible=True, require=5)
    assert check_combinations(even, {"impossible": True}).reason == "possible"
    # Swapping the two groups is the same split, and there is only one.
    assert len(ways(even, 5)) == 1
    assert check_combinations(even, {"ways": [{"A": ["c2", "c3"], "B": ["c1", "c4"]}]}).correct


def test_three_groups_split() -> None:
    three = q(kind="split", items=cards(1, 2, 3, 4, 5, 6), groups=[*GROUPS, {"id": "C", "label": "Cat"}])
    assert check_combinations(three, example_combinations(three)).correct


def test_coins_in_another_order_are_the_same_way() -> None:
    pay = q(kind="coins", target=16, coins=[1, 2, 5, 10], require=3)
    assert check_combinations(pay, {"ways": [[10, 5, 1], [1, 5, 10], [5, 10, 1]]}).reason == "too_few"
    assert check_combinations(pay, {"ways": [[10, 5, 1], [10, 2, 2, 2], [5, 5, 5, 1]]}).correct
    assert check_combinations(pay, {"ways": [[10, 5]]}).reason == "wrong_way"


def test_dominoes_of_one_total_are_different_pieces() -> None:
    tiles = [{"id": f"d{i}", "value": v, "art": "domino"} for i, v in enumerate((8, 7, 8, 7))]
    pick = q(kind="pick", items=tiles, target=15, require=2)
    assert check_combinations(pick, {"ways": [["d0", "d1"], ["d2", "d3"]]}).correct


def test_take_away_chains() -> None:
    down = q(kind="chain", step=2, starts=[3, 7])
    assert check_combinations(down, {"chains": [["3", "-", "2", "=", "1"], ["7", *["-", "2"] * 3, "=", "1"]]}).correct
    short = check_combinations(down, {"chains": [["3", "-", "2", "=", "1"], ["7", *["-", "2"] * 2, "=", "3"]]})
    assert (short.correct, short.score, short.reason) == (False, 0.5, "wrong_chain")
    up = q(kind="chain", step=2, starts=[3, 4], direction="up")
    assert check_combinations(up, {"chains": [["3", "=", "2", "+", "1"], ["4", "=", "2", "+", "2"]]}).correct


def test_bad_questions_and_answers() -> None:
    with pytest.raises(ValidationError, match="no way"):
        q(kind="split", items=cards(1, 2), groups=GROUPS)
    with pytest.raises(ValidationError, match="right one"):
        q(kind="coins", target=3, coins=[2], given=[[2]])
    pay = q(kind="coins", target=4, coins=[2])
    assert check_combinations(pay, {"ways": "x"}).reason == "invalid_value"
    assert check_combinations(pay, {"ways": [], "impossible": True}).reason == "invalid_value"
    assert check_combinations(pay, {"ways": []}).reason == "empty"


def test_a_rule_table_with_several_own_columns_and_an_asked_constant() -> None:
    triple = RuleRewriteParams.model_validate(
        {
            "vars": ["a", "b", "c"],
            "relation": {"type": "triple"},
            "table": [[1, 2, None], [2, 2, None]],
            "own_columns": 3,
        }
    )
    good = example_response(triple)
    assert check_rule_rewrite(triple, good).correct
    for own in ([good["own"][0]] * 3, [[1, 2, 3], *good["own"][1:]]):
        assert check_rule_rewrite(triple, {**good, "own": own}).reason == "own_column"
    total = RuleRewriteParams.model_validate(
        {
            "vars": ["a", "b"],
            "relation": {"type": "sum", "k": 20},
            "table": [[n, None] for n in range(21)],
            "ask_k": True,
        }
    )
    good = example_response(total)
    assert good["k"] == 20
    assert check_rule_rewrite(total, good).correct
    assert check_rule_rewrite(total, {**good, "k": 19}).reason == "wrong_constant"


def test_many_items_of_one_value_do_not_hang_and_own_columns_must_exist() -> None:
    ones = [{"id": f"i{n}", "value": 1} for n in range(30)]
    assert len(ways(q(kind="pick", items=ones, target=15, require=3), 3)) == 1
    table = [[0, None], [1, None], [2, None]]
    base = {"vars": ["a", "b"], "relation": {"type": "sum", "k": 2}, "table": table}
    with pytest.raises(ValidationError, match="not enough columns"):
        RuleRewriteParams.model_validate({**base, "own_columns": 2})
    with pytest.raises(ValidationError, match="authored table"):
        RuleRewriteParams.model_validate({"ask_k": True})
