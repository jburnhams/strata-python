"""`strata.maths.arrow_diagram@1` and `strata.maths.rule_rewrite@1` (spec family-rule-selection-extension)."""

from __future__ import annotations

import json
import random
from typing import Any

import pytest
from pydantic import ValidationError

from strata_python.maths.arrow_diagram import (
    ArrowDiagramGenerator,
    ArrowDiagramParams,
    check_arrow_diagram,
    example_response,
)
from strata_python.maths.rule_rewrite import (
    RuleRewriteGenerator,
    RuleRewriteParams,
    check_form,
    check_rule_rewrite,
)
from strata_python.templates.model import EmptyModel, Step, VerificationContext, Wording

ARROWS = ArrowDiagramGenerator()
RULES = RuleRewriteGenerator()


def _round(gen: ArrowDiagramGenerator | RuleRewriteGenerator, params: Any, seed: int) -> Any:
    step = Step(label="x", scaffolding="independent")
    return gen.generate(VerificationContext(), params, EmptyModel(), Wording(), step, random.Random(seed))  # noqa: S311


@pytest.mark.parametrize("gen", [ARROWS, RULES])
def test_seed_sweep(gen: ArrowDiagramGenerator | RuleRewriteGenerator) -> None:
    params = gen.ParamsModel.model_validate({})
    for seed in range(600):
        built = _round(gen, params, seed)
        assert gen.verify_round(built, built.key) == []
        samples = gen.sample_responses(built, built.key)
        assert all(gen.check(built.key, r).correct for r in samples.valid), (seed, built.stimulus)
        assert not any(gen.check(built.key, r).correct for r in samples.invalid)
        for trap in samples.traps:
            verdict = gen.check(built.key, trap.response)
            assert not verdict.correct
            assert verdict.reason == trap.misconception
        if seed < 20:
            assert _round(gen, params, seed) == built
            json.dumps(built.stimulus)


def test_arrow_worked_example_and_ops() -> None:
    p = ArrowDiagramParams.model_validate(
        {"numbers": [1, 2, 0], "arrows": [[0, 1, None, None], [1, 2, None, None]], "ops": ["+", "\u2212"]}
    )
    assert check_arrow_diagram(p, {"values": [], "labels": [["+", 1], ["\u2212", 2]]}).correct
    assert not check_arrow_diagram(p, {"values": [], "labels": [["+", 1], ["+", 2]]}).correct
    assert check_arrow_diagram(p, {"values": [], "labels": [["\u00d7", 2], ["\u2212", 2]]}).reason == "op_not_allowed"
    assert check_arrow_diagram(p, {"values": [], "labels": [["\u2212", 1], ["\u2212", 2]]}).reason == "reversed_arrow"


def test_arrow_plus_and_minus_zero_and_any_op() -> None:
    p = ArrowDiagramParams.model_validate({"numbers": [3, 3], "arrows": [[0, 1, None, None]]})
    for label in (["+", 0], ["\u2212", 0], ["\u00d7", 1], ["\u00f7", 1]):
        assert check_arrow_diagram(p, {"values": [], "labels": [label]}).correct


def test_arrow_missing_nodes_both_directions() -> None:
    p = ArrowDiagramParams.model_validate({"numbers": [None, 9, None], "arrows": [[0, 1, "+", 4], [1, 2, "\u2212", 2]]})
    assert example_response(p) == {"values": [5, 7], "labels": []}
    assert check_arrow_diagram(p, {"values": [5, None], "labels": []}).reason == "blank"


@pytest.mark.parametrize(
    "kw",
    [
        {"numbers": [1, None], "arrows": [[0, 1, None, None]]},
        {"numbers": [1, 2], "arrows": [[0, 0, "+", 1]]},
        {"numbers": [1, 5], "arrows": [[0, 1, "+", 1]]},
        {"numbers": [2, 6], "arrows": [[0, 1, "\u00d7", 3]], "ops": ["+", "\u2212"]},
        {"numbers": [5, 2], "arrows": [[0, 1, None, None]], "ops": ["+"]},
        {"ops": ["\u00d7"]},
        {"ops": []},
    ],
)
def test_arrow_invalid_params(kw: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        ArrowDiagramParams.model_validate(kw)


_HOSTILE: list[object] = [
    None,
    1,
    {},
    {"values": [], "labels": [["+", True], ["\u2212", 2]]},
    {"values": [], "labels": [["+", 1.0], ["\u2212", 2]]},
    {"values": [], "labels": [[{}, 1], ["\u2212", 2]]},
    {"values": [], "labels": [["+", -1], ["\u2212", 2]]},
    {"values": [1], "labels": []},
    {"values": [], "labels": [["+", 10**99], ["\u2212", 2]]},
]


@pytest.mark.parametrize("response", _HOSTILE)
def test_arrow_hostile(response: object) -> None:
    p = ArrowDiagramParams.model_validate({"numbers": [1, 2, 0], "arrows": [[0, 1, None, None], [1, 2, None, None]]})
    assert not check_arrow_diagram(p, response).correct


SUM = {
    "vars": ["a", "b"],
    "relation": {"type": "sum", "k": 17},
    "forms": 2,
    "table": [[10, None], [None, 3]],
    "given": ["a", "+", "b", "=", "17"],
}
DIFF = {"vars": ["a", "b"], "relation": {"type": "diff", "k": 6}, "table": [[1, None], [None, 9]]}


def _f(text: str) -> list[str]:
    return text.split()


def test_rewrite_worked_example() -> None:
    p = RuleRewriteParams.model_validate(SUM)
    good = {"values": [7, 14], "forms": [_f("b = 17 \u2212 a"), _f("a = 17 \u2212 b")]}
    assert check_rule_rewrite(p, good).correct
    bad = {**good, "forms": [good["forms"][0], _f("a = b \u2212 17")]}
    assert check_rule_rewrite(p, bad).reason == "sign_error"


@pytest.mark.parametrize(
    "form", ["17 \u2212 a = b", "b = 17 \u2212 a", "17 \u2212 b = a", "a = 17 \u2212 b", "17 = b + a", "b + a = 17"]
)
def test_sum_equivalents(form: str) -> None:
    assert check_form(RuleRewriteParams.model_validate(SUM), _f(form)) is None


@pytest.mark.parametrize("form", ["b = a + 6", "a = b - 6", "b \u2212 a = 6", "b \u2212 6 = a", "6 + a = b"])
def test_difference_equivalents(form: str) -> None:
    assert check_form(RuleRewriteParams.model_validate(DIFF), _f(form)) is None


@pytest.mark.parametrize(
    ("form", "why"),
    [
        ("a = a + 0", "identity"),
        ("a = a + 6", "missing_variable"),
        ("a = b + 6", "sign_error"),
        ("b = a + 5", "wrong_constant"),
        ("b = a +", "not_an_equation"),
        ("b a 6 + =", "not_an_equation"),
        ("b = c + 6", "not_an_equation"),
        ("b = a \u00d7 6", "not_an_equation"),
    ],
)
def test_difference_wrong(form: str, why: str) -> None:
    assert check_form(RuleRewriteParams.model_validate(DIFF), _f(form)) == why


def test_repeats_of_given_or_each_other_rejected() -> None:
    p = RuleRewriteParams.model_validate(SUM)
    for repeat in ("b + a = 17", "17 = a + b", "17 \u2212 a = b"):
        response = {"values": [7, 14], "forms": [_f("b = 17 \u2212 a"), _f(repeat)]}
        assert check_rule_rewrite(p, response).reason == "repeated_form"


def test_triple_and_own_column() -> None:
    p = RuleRewriteParams.model_validate(
        {
            "vars": ["a", "b", "c"],
            "relation": {"type": "triple"},
            "table": [[1, 2, None], [None, 2, 5]],
            "forms": 3,
            "own_column": True,
        }
    )
    good = {"values": [3, 3], "own": [4, 4, 8], "forms": [_f("a = c \u2212 b"), _f("b = c \u2212 a"), _f("c = a + b")]}
    assert check_rule_rewrite(p, good).correct
    assert check_rule_rewrite(p, {**good, "own": [4, 4, 9]}).reason == "own_column"
    assert check_rule_rewrite(p, {**good, "own": [-1, 1, 0]}).reason == "own_column"


def test_own_column_any_valid_pair_and_no_negatives() -> None:
    p = RuleRewriteParams.model_validate({**DIFF, "own_column": True, "forms": 1})
    base = {"values": [7, 3], "forms": [_f("b = a + 6")]}
    for own in ([0, 6], [100, 106]):
        assert check_rule_rewrite(p, {**base, "own": own}).correct
    for bad in ([-6, 0], [6, 0], [True, 7], None):
        assert not check_rule_rewrite(p, {**base, "own": bad}).correct


_BAD: list[object] = [None, 1, "x", [1], [[1]], [None, None], [["a"] * 500, []], [[0] * 5, []]]


@pytest.mark.parametrize("bad", _BAD)
def test_rewrite_hostile(bad: object) -> None:
    p = RuleRewriteParams.model_validate(SUM)
    assert not check_rule_rewrite(p, {"values": bad, "forms": bad}).correct
    assert not check_rule_rewrite(p, bad).correct


@pytest.mark.parametrize(
    "kw",
    [
        {**SUM, "table": [[20, None], [1, None]]},
        {**SUM, "forms": 3},
        {**SUM, "vars": ["a", "a"]},
        {**SUM, "table": [[10, 7]]},
        {**SUM, "relation": {"type": "sum"}},
        {"vars": ["a", "b"]},
    ],
)
def test_rewrite_invalid_params(kw: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        RuleRewriteParams.model_validate(kw)
