"""Regressions from review of the MEP maths families: each case once graded wrongly, crashed or could not be answered."""

from __future__ import annotations

import datetime as dt
import random
from typing import Any

import pytest
from pydantic import ValidationError

from strata_python.games import engine
from strata_python.games.engine import GameParams
from strata_python.maths.arrow_diagram import (
    ArrowDiagramParams,
    check_arrow_diagram,
    example_response,
    solve_arrow_diagram,
)
from strata_python.maths.calendar_days import CalendarDaysGenerator, CalendarDaysGeneratorParams, month_span
from strata_python.maths.comparison_count import ComparisonCountGenerator, ComparisonCountGeneratorParams
from strata_python.maths.game_engine import GameEngineGenerator, GameEngineParams
from strata_python.maths.inequality_set import InequalitySetGenerator, InequalitySetParams, grade_inequality
from strata_python.maths.number_line_marking import NumberLineMarkingGenerator, NumberLineMarkingParams
from strata_python.maths.part_whole import (
    PartWholeGenerator,
    PartWholeGeneratorParams,
    PartWholeParams,
    check_part_whole,
)
from strata_python.maths.path_count import PathCountGenerator, PathCountGeneratorParams, PathCountParams
from strata_python.maths.pattern_continue import PatternContinueGenerator, PatternContinueParams, check_pattern
from strata_python.maths.rule_rewrite import RuleRewriteParams
from strata_python.maths.sequence_rule import (
    SequenceRuleGenerator,
    SequenceRuleParams,
    grade_sequence,
)
from strata_python.maths.sequence_rule import example_response as seq_example
from strata_python.templates import verify
from strata_python.templates.model import BuiltRound, EmptyModel, Step, VerificationContext, Wording


def _build(gen: Any, params: Any, seed: int = 0) -> BuiltRound:
    step = Step(label="x", scaffolding="independent")
    return gen.generate(VerificationContext(), params, EmptyModel(), Wording(), step, random.Random(seed))  # noqa: S311


def _sample_issues(gen: Any, built: BuiltRound) -> list[Any]:
    issues: list[Any] = []
    verify._check_sample_responses(gen, built, 0, 0, issues, require_hook=True)  # pyright: ignore[reportPrivateUsage]
    return issues


# ---------------------------------------------------------------- games


@pytest.mark.parametrize("piece", [7, "x" * 40])
def test_refused_piece_still_replays(piece: object) -> None:
    params = GameParams(rules="hedgehog", deck={1: 1})
    game = engine.play(params, [], {"type": "draw"})
    to = game.legal()[0].to
    game = engine.play(params, game.events, {"type": "move", "to": to, "piece": piece})
    assert game.events[-1]["type"] == "illegal"
    assert engine.replay(params, game.events).events == game.events


def test_refused_actions_never_use_up_the_log() -> None:
    params = GameParams(rules="hedgehog", deck={1: 1})
    game = engine.new_game(params)
    game.act({"type": "draw"})
    for _ in range(6000):
        game.act({"type": "move", "to": "nowhere"})
    assert len(game.events) < 20
    game.act(game.choose())
    game.act({"type": "quit"})
    assert engine.replay(params, game.events).quit


def test_a_turn_with_only_refusals_is_not_counted() -> None:
    params = GameParams(rules="hedgehog", deck={1: 1}, score_mode="completion")
    game = engine.new_game(params)
    for _ in range(2):
        game.act(game.choose())
        game.act(game.choose())
    game.act({"type": "draw"})
    game.act({"type": "move", "to": "nowhere"})
    game.act({"type": "quit"})
    assert engine.check_game(params, game.response()).reason == "unscored"


def test_a_stale_action_is_dropped() -> None:
    game = engine.new_game(GameParams(rules="mice"))
    before = list(game.events)
    game.act({"type": "draw", "turn": 9})
    game.act({"type": "draw", "player": "p2"})
    assert game.events == before
    game.act({"type": "draw", "turn": 1, "player": "p1"})
    assert game.events[-1]["type"] == "draw"


@pytest.mark.parametrize(
    ("rules", "variant", "word"), [("hedgehog", "remove", "clear"), ("dog", "plus_one", "add one")]
)
def test_variant_wording(rules: str, variant: str, word: str) -> None:
    params = GameEngineParams(game=GameParams.model_validate({"rules": rules, "variant": variant}))
    assert word in _build(GameEngineGenerator(), params).prompt


def test_a_game_too_short_to_score_verifies_as_neutral() -> None:
    gen = GameEngineGenerator()
    game = GameParams(rules="hedgehog", deck={5: 1}, score_mode="completion")
    built = _build(gen, GameEngineParams(game=game))
    assert gen.sample_responses(built, built.key).neutral
    assert _sample_issues(gen, built) == []


def test_neutral_samples_must_not_be_marked() -> None:
    class Marks(GameEngineGenerator):
        def check(self, key: Any, response: Any) -> Any:
            return engine.Verdict(True, 1.0)

    gen = Marks()
    game = GameParams(rules="hedgehog", deck={5: 1}, score_mode="completion")
    built = _build(GameEngineGenerator(), GameEngineParams(game=game))
    assert any("neutral" in i.message for i in _sample_issues(gen, built))


# ---------------------------------------------------------------- arrow diagrams


@pytest.mark.parametrize("flip", [False, True])
def test_unknown_times_zero_waits_for_another_arrow(flip: bool) -> None:
    arrows: list[Any] = [(0, 1, "\u00d7", 0), (2, 0, "+", 1)]
    assert solve_arrow_diagram([None, 0, 2], arrows[::-1] if flip else arrows) == [3, 0, 2]
    assert solve_arrow_diagram([None, 0], [(0, 1, "\u00d7", 0)]) is None


@pytest.mark.parametrize("op", ["\u00d7", "\u00f7"])
def test_zero_to_zero_has_a_label(op: str) -> None:
    p = ArrowDiagramParams.model_validate({"numbers": [0, 0], "arrows": [[0, 1, None, None]], "ops": [op]})
    assert check_arrow_diagram(p, example_response(p)).correct


@pytest.mark.parametrize("ops", [("\u2212",), ("+",)])
def test_one_operation_random_diagrams(ops: tuple[str, ...]) -> None:
    from strata_python.maths.arrow_diagram import ArrowDiagramGenerator

    gen = ArrowDiagramGenerator()
    for seed in range(500):
        built = _build(gen, ArrowDiagramParams.model_validate({"ops": ops}), seed)
        assert gen.verify_round(built, built.key) == []


# ---------------------------------------------------------------- calendar


@pytest.mark.parametrize(
    ("start", "end", "months"),
    [((1, 31), (2, 1), 0), ((1, 31), (1, 31), 0), ((1, 31), (2, 29), 1), ((1, 15), (3, 31), 2), ((1, 1), (6, 1), 5)],
)
def test_whole_months(start: tuple[int, int], end: tuple[int, int], months: int) -> None:
    assert month_span(dt.date(2024, *start), dt.date(2024, *end)) == months


@pytest.mark.parametrize(
    "question",
    [
        {"op": "days_left", "today": "2024-02-28", "end": "2024-03-01"},
        {"op": "span", "date": "2024-02-28", "end": "2024-03-01"},
        {"op": "group_by_length", "year": 2024},
    ],
)
def test_the_year_is_said_without_a_calendar(question: dict[str, Any]) -> None:
    params = CalendarDaysGeneratorParams.model_validate({"question": question})
    assert "2024" in _build(CalendarDaysGenerator(), params).prompt


def test_open_calendar_question_verifies() -> None:
    gen = CalendarDaysGenerator()
    params = CalendarDaysGeneratorParams.model_validate({"question": {"op": "own_month", "own": "favourite"}})
    assert _sample_issues(gen, _build(gen, params)) == []
    with pytest.raises(ValidationError):
        CalendarDaysGeneratorParams.model_validate(
            {"question": {"op": "order", "items": ["May", "June"], "open": True}}
        )


# ---------------------------------------------------------------- inequalities


def test_false_constant_statement_has_no_solution() -> None:
    with pytest.raises(ValidationError, match="no solution"):
        InequalitySetParams.model_validate(
            {
                "mode": "all",
                "vars": {"n": {}},
                "domain": {"min": 0, "max": 2},
                "constraints": [{"left": "n", "op": ">", "right": 0}, {"left": 1, "op": "=", "right": 2}],
            }
        )


def test_expression_boundary_does_not_crash() -> None:
    p = InequalitySetParams.model_validate(
        {
            "mode": "all",
            "vars": {"n": {}},
            "domain": {"min": 0, "max": 9},
            "constraints": [{"left": "n", "op": "<", "right": {"add": [2, 3]}}],
        }
    )
    assert grade_inequality(p, {"set": {"n": [0, 1, 2, 3, 4]}}).verdict.correct
    assert not grade_inequality(p, {"set": {"n": [0, 1, 2, 3, 4, 5]}}).verdict.correct


def test_distinct_rows_are_stated() -> None:
    p = InequalitySetParams.model_validate(
        {
            "mode": "any",
            "vars": {"a": {"max": 1}, "b": {"max": 1}},
            "constraints": [{"left": "a", "op": "<=", "right": 1}],
            "distinct_rows": [["a"], ["b"]],
        }
    )
    built = _build(InequalitySetGenerator(), p)
    assert "(a) and (b)" in built.prompt
    assert built.stimulus["distinct_rows"] == [["a"], ["b"]]


# ---------------------------------------------------------------- number lines


def test_a_join_must_land_on_the_line() -> None:
    p = NumberLineMarkingParams.model_validate(
        {"task": "join-point", "lines": [{"start": 0, "end": 10}], "cards": [{"id": "a", "label": "a", "pupil": True}]}
    )
    gen = NumberLineMarkingGenerator()
    key = {"params": p.model_dump(mode="json")}
    assert gen.check(key, {"joins": [{"card": "a", "value": 4}], "results": {"a": 4}}).correct
    assert not gen.check(key, {"joins": [{"card": "a", "value": 999}], "results": {"a": 999}}).correct


def test_spare_box_trap_reason_matches() -> None:
    p = NumberLineMarkingParams.model_validate(
        {"task": "label", "lines": [{"start": 0, "end": 3, "labels": [0, 1, 2, 3], "spare": True}]}
    )
    gen = NumberLineMarkingGenerator()
    built = BuiltRound(prompt="", say="", stimulus={}, key={"params": p.model_dump(mode="json")})
    assert _sample_issues(gen, built) == []


# ---------------------------------------------------------------- routes


def _map(task: str, nodes: list[tuple[str, float, float]], edges: list[tuple[str, str]], **kw: Any) -> dict[str, Any]:
    return {
        "task": task,
        "nodes": [{"id": i, "x": x, "y": y} for i, x, y in nodes],
        "edges": [{"a": a, "b": b} for a, b in edges],
        **kw,
    }


def test_crossings_needs_the_first_pair_joined() -> None:
    bad = _map("crossings", [("s0", 0, 0), ("s1", 0, 1), ("g", 1, 1)], [("s1", "g")], starts=["s0", "s1"], goals=["g"])
    with pytest.raises(ValidationError, match="first start"):
        PathCountParams.model_validate(bad)


def test_trace_needs_a_route() -> None:
    bad = _map(
        "extreme",
        [("a", 0, 0), ("b", 1, 0), ("c", 0.5, 1)],
        [("a", "b"), ("a", "c"), ("c", "b")],
        routes=[{"id": "r1", "path": ["a", "b"]}, {"id": "r2", "path": ["a", "c", "b"]}],
        trace=True,
    )
    with pytest.raises(ValidationError, match="trace needs"):
        PathCountParams.model_validate(bad)


def test_trace_does_not_replace_all_routes() -> None:
    p = PathCountParams.model_validate(
        _map(
            "all-routes",
            [("s", 0, 1), ("u", 0, 0), ("r", 1, 1), ("g", 1, 0)],
            [("s", "u"), ("s", "r"), ("u", "g"), ("r", "g")],
            starts=["s"],
            goals=["g"],
            monotone=True,
            trace=True,
        )
    )
    gen = PathCountGenerator()
    assert _sample_issues(gen, _build(gen, PathCountGeneratorParams(question=p))) == []


def test_route_limit() -> None:
    def grid(w: int, h: int) -> dict[str, Any]:
        nodes = [(f"{c}.{r}", c / w, 1 - r / h) for c in range(w + 1) for r in range(h + 1)]
        edges = [(f"{c}.{r}", f"{c + 1}.{r}") for c in range(w) for r in range(h + 1)]
        edges += [(f"{c}.{r}", f"{c}.{r + 1}") for c in range(w + 1) for r in range(h)]
        return _map("all-routes", nodes, edges, starts=["0.0"], goals=[f"{w}.{h}"], monotone=True, grids=48)

    gen = PathCountGenerator()
    p = PathCountParams.model_validate(grid(4, 3))
    assert _sample_issues(gen, _build(gen, PathCountGeneratorParams(question=p))) == []
    with pytest.raises(ValidationError, match="at most"):
        PathCountParams.model_validate(grid(5, 4))


# ---------------------------------------------------------------- patterns


def _pattern(**kw: Any) -> PatternContinueParams:
    return PatternContinueParams.model_validate(kw)


def test_negative_numbers_keep_their_sign() -> None:
    p = _pattern(input="type", growth=[{"step": -1}], rows=[{"unit": [{"token": "1"}], "shown": 2, "ask": 1}])
    assert check_pattern(p, {"rows": [["-1"]]}).correct
    assert check_pattern(p, {"rows": [["\u22121"]]}).correct
    assert check_pattern(p, {"rows": [[-1]]}).correct
    assert not check_pattern(p, {"rows": [["1"]]}).correct


@pytest.mark.parametrize(
    "bad",
    [
        {"input": "type", "growth": [{"times": 100}], "rows": [{"unit": [{"token": "1"}], "shown": 36, "ask": 1}]},
        {
            "input": "type",
            "growth": [{"field": "count", "step": -5}],
            "rows": [{"unit": [{"token": "a", "count": 1}], "shown": 2, "ask": 1}],
        },
        {"input": "type", "growth": [{"step": 1}]},
        {"mode": "strokes", "input": "colour"},
    ],
)
def test_patterns_that_could_not_be_answered(bad: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        _pattern(**bad)


def test_a_token_named_unit_is_not_a_leak() -> None:
    p = _pattern(
        rows=[{"unit": [{"token": "unit"}, {"token": "community"}], "shown": 4, "ask": 2}],
        bank=[{"token": "unit"}, {"token": "community"}],
    )
    gen = PatternContinueGenerator()
    built = _build(gen, p)
    assert gen.verify_round(built, built.key) == []


# ---------------------------------------------------------------- rules and sequences


@pytest.mark.parametrize("change", [{"given": ["a", "+", "b", "=", "18"]}, {"vars": ["a" * 21, "b"]}, {"given": ["a"]}])
def test_rule_rewrite_rejects(change: dict[str, Any]) -> None:
    base: dict[str, Any] = {"vars": ["a", "b"], "relation": {"type": "sum", "k": 17}, "table": [[1, None], [None, 2]]}
    RuleRewriteParams.model_validate({**base, "given": ["17", "=", "b", "+", "a"]})
    with pytest.raises(ValidationError):
        RuleRewriteParams.model_validate({**base, **change})


def _seq(**kw: Any) -> SequenceRuleParams:
    return SequenceRuleParams.model_validate(kw)


def test_between_gets_past_a_doubled_zero() -> None:
    rule = [{"op": "\u00d7", "n": 2}, {"op": "+", "n": 1}]
    assert _seq(mode="between", start=0, rule=rule, low=0, high=5).between_count() == 3
    with pytest.raises(ValidationError, match="never passes"):
        _seq(mode="between", start=0, rule=[{"op": "\u00d7", "n": 2}], low=0, high=5)


def test_until_must_be_answerable() -> None:
    step = [{"op": "\u2212", "n": 1}]
    with pytest.raises(ValidationError, match="at most"):
        _seq(mode="until", start=100, rule=step, shown=1)
    p = _seq(mode="until", start=40, rule=step, shown=1)
    assert grade_sequence(p, seq_example(p)).verdict.correct


def test_until_states_its_minimum() -> None:
    p = _seq(mode="until", start=10, rule=[{"op": "\u2212", "n": 2}], min=5)
    built = _build(SequenceRuleGenerator(), p)
    assert "less than 5" in built.prompt
    assert built.stimulus["min"] == 5


@pytest.mark.parametrize(
    ("start", "rule", "shown", "sequences"),
    [(1, "\u00d7", 1, 3), (1, "+", 4, 1), (0, "+", 1, 2), (9, "\u2212", 2, 2)],
)
def test_open_examples_satisfy_the_checker(start: int, rule: str, shown: int, sequences: int) -> None:
    steps = [{"op": rule, "n": 2 if rule == "\u00d7" else 1}]
    p = _seq(mode="open", start=start, rule=steps, shown=shown, sequences=sequences)
    assert grade_sequence(p, seq_example(p)).verdict.correct


def test_open_with_too_few_ways_is_refused() -> None:
    with pytest.raises(ValidationError, match="different ways"):
        _seq(mode="open", start=1, rule=[{"op": "+", "n": 1}], shown=4)


@pytest.mark.parametrize("rules", ["dog", "difference"])
def test_quitting_a_completion_game_is_not_completing_it(rules: str) -> None:
    params = GameParams.model_validate({"rules": rules, "seed": 2})
    played = engine.example(params, quit_after=8)
    assert played["events"][-1]["type"] == "quit"
    assert engine.check_game(params, played).reason == "unscored"
    assert engine.check_game(params, engine.example(params)).correct


def test_a_draw_out_of_phase_is_ignored_unlogged() -> None:
    game = engine.new_game(GameParams(rules="hedgehog", deck={1: 1}))
    game.act({"type": "draw"})
    before = list(game.events)
    game.act({"type": "draw"})
    game.act({"type": "dance"})
    assert game.events == before


@pytest.mark.parametrize(
    ("whole", "boxes", "right"),
    [(7, [7, None], False), (7, [None, 7], True), (20, [20, None], True), (20, [None, 20], False)],
)
def test_tens_units_boxes_keep_their_place(whole: int, boxes: list[int | None], right: bool) -> None:
    p = PartWholeParams.model_validate({"mode": "tens-units", "whole": whole, "parts": [None, None]})
    assert check_part_whole(p, {"rows": [boxes]}).correct is right


def test_braces_in_labels_and_instructions_are_literal() -> None:
    part = PartWholeParams.model_validate(
        {"mode": "share", "whole": 6, "parts": [None, None], "instruction": "Split }{1}"}
    )
    built = _build(PartWholeGenerator(), PartWholeGeneratorParams(item=part))
    assert built.prompt.startswith("Split }{1}")


def test_braces_in_picture_labels_are_literal() -> None:
    params = ComparisonCountGeneratorParams.model_validate(
        {
            "spec": {
                "items": [{"id": "a", "label": "boat {1}", "count": 3}, {"id": "b", "label": "}", "count": 1}],
                "ask": {"op": "compare", "ids": [["a"], ["b"]], "direction": "more"},
            }
        }
    )
    assert "boat {1}" in _build(ComparisonCountGenerator(), params).prompt
