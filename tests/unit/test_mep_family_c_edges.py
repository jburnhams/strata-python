"""Remaining refusals and malformed responses for the number line, inequality, sequence and arrow generators."""

from __future__ import annotations

from typing import Any, cast

import pytest
from pydantic import BaseModel, ValidationError

from strata_python.maths import arrow_diagram, inequality_set, number_line_marking, rule_rewrite, sequence_rule
from strata_python.maths.arrow_diagram import ArrowDiagramGenerator, ArrowDiagramParams
from strata_python.maths.inequality_set import InequalitySetGenerator, InequalitySetParams, grade_inequality
from strata_python.maths.number_line_marking import (
    NumberLineMarkingGenerator,
    NumberLineMarkingParams,
    grade_number_line,
)
from strata_python.maths.rule_rewrite import RuleRewriteGenerator, RuleRewriteParams, check_rule_rewrite
from strata_python.maths.sequence_rule import SequenceRuleGenerator, SequenceRuleParams, grade_sequence
from strata_python.templates.model import EmptyModel, Generator


@pytest.mark.parametrize(
    "gen",
    [
        NumberLineMarkingGenerator(),
        InequalitySetGenerator(),
        SequenceRuleGenerator(),
        ArrowDiagramGenerator(),
        RuleRewriteGenerator(),
    ],
)
def test_generator_protocol(gen: Generator) -> None:
    params = gen.ParamsModel.model_validate({})
    assert gen.ref.startswith("strata.maths.")
    assert gen.version == 1
    assert gen.DataModel is EmptyModel
    assert gen.ExtensionsModel is EmptyModel
    assert gen.allowed_mechanics == {"encode_compose"}
    assert gen.allowed_scoring == {"verifier_check"}
    assert isinstance(gen.placeholders(params, EmptyModel()), frozenset)


LINE: dict[str, Any] = {"start": 0, "end": 10}


def _cards(*cards: dict[str, Any]) -> list[dict[str, Any]]:
    return [{"id": f"c{i}", "label": "x", **c} for i, c in enumerate(cards)]


LINE_BAD: list[dict[str, Any]] = [
    {"colours": {"a": [1]}},
    {"task": "join-line"},
    {"task": "mark", "lines": [{**LINE, "id": "a"}, {**LINE, "id": "a"}]},
    {"task": "join-point", "lines": [LINE], "cards": [{"id": "a", "label": "x", "value": 1}] * 2},
    {"task": "mark", "lines": [LINE]},
    {"task": "mark", "lines": [{**LINE, "targets": [1, 2], "max_marks": 1}]},
    {"task": "label", "lines": [{**LINE, "labels": list(range(11))}]},
    {"task": "colour", "lines": [LINE], "colours": {"a": [1]}, "palette": ["a"]},
    {"task": "colour", "lines": [LINE], "colours": {"a": [99], "b": [1]}, "palette": ["a", "b"]},
    {"task": "colour", "lines": [LINE], "colours": {"a": [], "b": []}, "palette": ["a", "b"]},
    {"task": "join-point", "lines": [LINE]},
    {"task": "join-point", "lines": [LINE], "cards": _cards({"line": "L1"})},
    {"task": "join-point", "lines": [LINE], "cards": _cards({})},
    {"task": "join-point", "lines": [LINE], "cards": _cards({"value": 99})},
    {"task": "join-line", "lines": [LINE], "cards": _cards({"value": 1})},
    {"task": "join-line", "lines": [LINE], "cards": _cards({"line": "L9"})},
    {"task": "join-line", "lines": [LINE], "cards": _cards({})},
    {"task": "jumps", "lines": [LINE]},
    {"task": "jumps", "lines": [LINE], "jumps": [{"from": 99, "size": 1, "count": 1}]},
    {"task": "jumps", "lines": [LINE], "jumps": [{"from": 0, "size": 1, "count": 11}]},
    {"task": "jumps", "lines": [LINE], "jumps": [{"from": 0, "size": 99, "count": "to-end"}]},
    {"task": "jumps", "lines": [{**LINE, "step": 5}], "jumps": [{"from": 0, "size": 2, "count": "to-end"}]},
]

INEQ_BAD: list[dict[str, Any]] = [
    {"mode": "pairs", "vars": {"a": {}}},
    {"mode": "any", "vars": {"a": {}}},
    {"mode": "any", "constraints": [{"left": 1, "op": "<", "right": 2}]},
    {
        "mode": "all",
        "vars": {"a": {}, "b": {}},
        "constraints": [{"left": "a", "op": "<", "right": 3}],
        "domain": {"min": 0, "max": 3},
    },
    {
        "mode": "all",
        "vars": {"a": {}},
        "constraints": [{"left": "a", "op": "<", "right": 3}],
        "domain": {"min": 3, "max": 0},
    },
    {"mode": "any", "vars": {"a": {}}, "constraints": [{"left": "a", "op": "<", "right": 3}], "distinct_rows": [["z"]]},
]

SEQ_BAD: list[dict[str, Any]] = [
    {"mode": "between", "start": 0, "rule": [{"op": "+", "n": 1}]},
    {"mode": "terms", "start": 5, "rule": [{"op": "\u2212", "n": 1}], "display": "sentences", "shown": 5, "ask": 5},
    {"mode": "terms", "start": 5, "rule": [{"op": "+", "n": 1}], "display": "sentences"},
    {"mode": "terms", "start": 1, "rule": [{"op": "+", "n": 1}], "shown": 1, "ask_step": True},
    {"mode": "terms", "start": 1000, "rule": [{"op": "+", "n": 1}]},
]

PARAMS_BAD: list[tuple[type[BaseModel], dict[str, Any]]] = [
    *((NumberLineMarkingParams, kw) for kw in LINE_BAD),
    *((InequalitySetParams, kw) for kw in INEQ_BAD),
    *((SequenceRuleParams, kw) for kw in SEQ_BAD),
    (ArrowDiagramParams, {"numbers": [1], "arrows": []}),
    (ArrowDiagramParams, {"numbers": [1, 1001], "arrows": [[0, 1, "+", 1]]}),
    (ArrowDiagramParams, {"numbers": [1, None], "arrows": [[0, 1, "+", None]]}),
    (ArrowDiagramParams, {"numbers": [1, None], "arrows": [[0, 1, "\u2212", 2]]}),
    (ArrowDiagramParams, {"numbers": [None, 5], "arrows": [[0, 1, "\u00d7", 2]]}),
    (ArrowDiagramParams, {"numbers": [1000, None], "arrows": [[0, 1, "+", 1]]}),
    (RuleRewriteParams, {"vars": ["a", "b"], "relation": {"type": "sum", "k": 3}, "table": [[1, 2]]}),
    (RuleRewriteParams, {"vars": ["a", "="], "relation": {"type": "sum", "k": 3}, "table": [[1, 2], [2, 1]]}),
    (RuleRewriteParams, {"vars": ["a", "b"], "relation": {"type": "sum", "k": 3}, "table": [[1], [2]]}),
    (RuleRewriteParams, {"vars": ["a", "b"], "relation": {"type": "sum", "k": 3}, "table": [[999, None], [2, 1]]}),
]


@pytest.mark.parametrize(("model", "kw"), PARAMS_BAD)
def test_params_refused(model: type[BaseModel], kw: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        model.model_validate(kw)


def _loads(text: str) -> list[object]:
    import json

    return cast("list[object]", json.loads(text))


def _line(task: str, **kw: Any) -> NumberLineMarkingParams:
    return NumberLineMarkingParams.model_validate({"task": task, "lines": [LINE], **kw})


def test_number_line_malformed_parts() -> None:
    label = _line("label")
    colour = _line("colour", colours={"a": [1], "b": [2]}, palette=["a", "b"])
    join = _line("join-point", cards=_cards({"value": 1}))
    lines = _line("join-line", cards=_cards({"line": "L1"}))
    jumps = _line("jumps", jumps=[{"from": 2, "size": 2, "count": 2}])
    cases: list[tuple[NumberLineMarkingParams, str]] = [
        (label, '[{"labels": [3]}, {"labels": [["a",1,2,3,4,5,6,7,8,9,10]]}]'),
        (colour, '[{"colours": [{"1": 2}]}, {"colours": [3]}]'),
        (
            join,
            '[{"joins": [3]}, {"joins": [{"card": "zz", "value": 1}]}, {"joins": [{"card": "c0", "value": "1"}]},'
            ' {"joins": [], "results": 3}]',
        ),
        (lines, '[{"joins": [{"card": "c0", "line": 2}]}, {"joins": [{"card": "c0", "line": "L9"}]}]'),
        (
            jumps,
            '[{"jumps": [3]}, {"jumps": [[[1]]]}, {"jumps": [[]]}, {"jumps": [[[0, 2]]]},'
            ' {"jumps": [[[2, 5], [5, 6]]]}, {"jumps": [[[2, 4], [4, 6], [6, 8]]]},'
            ' {"jumps": [[[2, 4], [4, 6]]], "landing": "x"}]',
        ),
    ]
    for params, text in cases:
        for response in _loads(text):
            assert not grade_number_line(params, response).verdict.correct, response
        assert not grade_number_line(params, None).verdict.correct


def test_inequality_malformed_parts() -> None:
    coloured = InequalitySetParams.model_validate(
        {"mode": "any", "vars": {"a": {"coloured_equals": True}}, "constraints": [{"left": "a", "op": "<", "right": 3}]}
    )
    everything = InequalitySetParams.model_validate(
        {
            "mode": "all",
            "vars": {"a": {}},
            "constraints": [{"left": "a", "op": "<", "right": 3}],
            "domain": {"min": 0, "max": 5},
        }
    )
    signs = InequalitySetParams.model_validate({"mode": "signs", "stacks": [{"left": 1, "right": 2}]})
    pairs = InequalitySetParams.model_validate({"mode": "pairs", "sum_to": 2})
    cases: list[tuple[InequalitySetParams, str]] = [
        (coloured, '[{"values": {"a": 1}}, {"values": {"a": 1, "z": 1}}, {"values": {"a": 1}, "coloured": 2}]'),
        (
            everything,
            '[{"set": {"z": []}}, {"set": {}}, {"set": {"a": 3}}, {"set": {"a": [1.5]}}, {"set": {"a": [0, 1, 2, 4]}}]',
        ),
        (signs, '[{"signs": [3]}, {"signs": [["~"]]}, {"signs": []}]'),
        (
            pairs,
            '[{"pairs": [[1]]}, {"pairs": [["0", 2]]}, {"pairs": [[0, 2], [1, 1]]},'
            ' {"pairs": [[0, 2], [1, 1], [null, 0]]}]',
        ),
    ]
    for params, text in cases:
        for response in _loads(text):
            assert not grade_inequality(params, response).verdict.correct, response
        assert not grade_inequality(params, 3).verdict.correct


def test_sequence_malformed_parts() -> None:
    until = SequenceRuleParams.model_validate(
        {"mode": "until", "start": 5, "rule": [{"op": "\u2212", "n": 2}], "shown": 1}
    )
    step = SequenceRuleParams.model_validate(
        {"mode": "terms", "start": 1, "rule": [{"op": "+", "n": 1}], "ask_step": True}
    )
    opened = SequenceRuleParams.model_validate(
        {"mode": "open", "start": 1, "rule": [{"op": "\u00d7", "n": 2}], "shown": 3}
    )
    assert grade_sequence(until, {"terms": "x"}).verdict.reason == "invalid_value"
    assert grade_sequence(step, {"terms": [5, 6], "step": [1, 1]}).verdict.reason == "missing_step"
    assert grade_sequence(opened, {"sequences": 3}).verdict.reason == "invalid_value"
    assert grade_sequence(opened, {"sequences": [1, 2, 3]}).verdict.reason == "invalid_value"
    assert grade_sequence(opened, {"sequences": [[1]] * 4}).verdict.reason == "invalid_value"


def test_arrow_and_rewrite_reasons() -> None:
    arrows = ArrowDiagramParams.model_validate({"numbers": [8, 2], "arrows": [[0, 1, None, None]], "ops": ["\u00f7"]})
    assert arrow_diagram.example_response(arrows)["labels"] == [["\u00f7", 4]]
    assert arrow_diagram.check_arrow_diagram(arrows, {"values": [], "labels": [["\u00f7", 3]]}).reason == "wrong_value"
    assert arrow_diagram.check_arrow_diagram(arrows, {"values": [], "labels": [[None, None]]}).reason == "blank"
    times = ArrowDiagramParams.model_validate({"numbers": [2, 8], "arrows": [[0, 1, None, None]], "ops": ["\u00d7"]})
    assert arrow_diagram.example_response(times)["labels"] == [["\u00d7", 4]]
    back = ArrowDiagramParams.model_validate({"numbers": [None, 8], "arrows": [[0, 1, "\u00d7", 2]]})
    assert arrow_diagram.example_response(back)["values"] == [4]
    divide = ArrowDiagramParams.model_validate({"numbers": [None, 4], "arrows": [[0, 1, "\u00f7", 2]]})
    assert arrow_diagram.example_response(divide)["values"] == [8]
    minus = ArrowDiagramParams.model_validate({"numbers": [None, 4], "arrows": [[0, 1, "\u2212", 2]]})
    assert arrow_diagram.example_response(minus)["values"] == [6]
    rules = RuleRewriteParams.model_validate(
        {"vars": ["a", "b"], "relation": {"type": "sum", "k": 5}, "table": [[1, None], [None, 1]], "forms": 1}
    )
    forms = [["b", "=", "5", "\u2212", "a"]]
    assert check_rule_rewrite(rules, {"values": [4, 3], "forms": forms}).reason == "wrong_table"
    assert check_rule_rewrite(rules, {"values": ["4", 4], "forms": forms}).reason == "invalid_value"
    assert check_rule_rewrite(rules, {"values": [4], "forms": forms}).reason == "wrong_length"


def test_modules_export_what_they_name() -> None:
    for module in (arrow_diagram, inequality_set, number_line_marking, rule_rewrite, sequence_rule):
        assert all(hasattr(module, name) for name in module.__all__)
