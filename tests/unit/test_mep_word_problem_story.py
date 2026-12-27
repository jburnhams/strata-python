"""`strata.maths.word_problem_story@1`: the spec's examples and acceptance checks."""

# ruff: noqa: RUF001, PT018
# Real minus signs and compact compound asserts are the point here.

# ruff: noqa: S311
from __future__ import annotations

import random
from typing import Any

import pytest
from pydantic import ValidationError

from strata_python.maths.word_problem_story import (
    StoryGeneratorParams,
    StoryParams,
    WordProblemStoryGenerator,
    accepts,
    build_stimulus,
    check_story,
    count_words,
    example,
    step_feedback,
    step_values,
)
from strata_python.templates.model import EmptyModel, Step, VerificationContext, Wording

GEN = WordProblemStoryGenerator()
KINDS = ("join", "take", "missing", "steps", "split", "equation_choice", "count_model")


def P(**kw: Any) -> StoryParams:
    kw.setdefault("text", ["A story."])
    return StoryParams.model_validate(kw)


def cherries() -> StoryParams:
    return P(
        kind="join",
        text=["Three cherries, then two, then four were eaten.", "How many?"],
        quantities={"a": 3, "b": 2, "c": 4},
        steps=[{"id": "s1", "op": "+", "args": ["a", "b", "c"]}],
        unit="cherries",
    )


def answers(**kw: int) -> dict[str, Any]:
    return {"steps": {k: {"answer": v} for k, v in kw.items()}}


def test_worked_join() -> None:
    p = cherries()
    assert accepts(p, answers(s1=9))
    assert check_story(p, answers(s1=5)).reason == "missed_a_part"
    assert check_story(p, answers(s1=8)).reason == "off_by_one"


def test_worked_split() -> None:
    p = P(
        kind="split",
        split={"total": 14, "fields": ["sue", "bill"], "rules": ["sue = bill + 2"], "columns": 1},
        unit="pennies",
    )
    assert accepts(p, {"columns": [{"sue": 8, "bill": 6}]})
    v = check_story(p, {"columns": [{"sue": 9, "bill": 5}]})
    assert not v.correct and v.reason == "broke_a_rule"
    assert check_story(p, {"columns": [{"sue": 8, "bill": 5}]}).reason == "wrong_total"
    assert example(p) == {"columns": [{"sue": 8, "bill": 6}]}


def test_split_distinct_columns() -> None:
    p = P(kind="split", split={"total": 3, "fields": ["a", "b"], "columns": 2})
    assert accepts(p, {"columns": [{"a": 1, "b": 2}, {"a": 2, "b": 1}]})
    v = check_story(p, {"columns": [{"a": 1, "b": 2}, {"a": 1, "b": 2}]})
    assert v.reason == "repeat" and v.score == 0.5
    assert check_story(p, {"columns": [{"a": 1, "b": 2}]}).reason == "incomplete"
    assert accepts(p, {"columns": [{"a": 0, "b": 3}, {"a": 3, "b": 0}, {"a": 1, "b": 2}]})


def test_split_rules_with_coefficients() -> None:
    p = P(kind="split", split={"total": 9, "fields": ["a", "b"], "rules": ["2*a = b"]})
    assert accepts(p, {"columns": [{"a": 3, "b": 6}]})


@pytest.mark.parametrize("rule", ["a > b", "a = c", "a = b = 1", "__import__ = 1", "a = b * 2", "", "a == b"])
def test_bad_rules(rule: str) -> None:
    with pytest.raises(ValidationError):
        P(kind="split", split={"total": 4, "fields": ["a", "b"], "rules": [rule]})


def two_step() -> StoryParams:
    return P(
        kind="steps",
        quantities={"a": 9, "b": 8, "c": 4},
        steps=[
            {"id": "s1", "op": "+", "args": ["a", "b"], "form": "sentence"},
            {"id": "s2", "op": "-", "args": ["s1", "c"], "form": "sentence"},
        ],
    )


def sentence(left: list[int], op: str, result: int) -> dict[str, Any]:
    return {"left": left, "op": op, "result": result}


def test_sentences_commute_only_for_adding() -> None:
    p = two_step()
    assert accepts(p, {"steps": {"s1": sentence([8, 9], "+", 17), "s2": sentence([17, 4], "-", 13)}})
    v = check_story(p, {"steps": {"s1": sentence([9, 8], "+", 17), "s2": sentence([4, 17], "−", 13)}})
    assert not v.correct and v.score == 0.5


def test_follow_through() -> None:
    p = two_step()
    response = {"steps": {"s1": sentence([9, 8], "+", 16), "s2": sentence([16, 4], "-", 12)}}
    v = check_story(p, response)
    assert v.reason == "follow_through" and v.score == 0.0
    assert step_feedback(p, response) == ["wrong", "follow_through"]


def test_one_line_form() -> None:
    p = P(
        kind="steps",
        quantities={"a": 18, "b": 5, "c": 4, "d": 3},
        steps=[
            {"id": "s1", "op": "-", "args": ["a", "b"], "form": "sentence"},
            {"id": "s2", "op": "-", "args": ["s1", "c", "d"], "form": "sentence"},
        ],
        accept_forms=["18-5-4-3=6"],
    )
    assert step_values(p)["s2"] == 6
    assert accepts(p, {"steps": {"s2": sentence([18, 5, 4, 3], "-", 6)}})
    assert not accepts(p, {"steps": {"s2": sentence([18, 5, 3, 4], "-", 6)}})
    assert accepts(p, {"steps": {"s1": sentence([18, 5], "-", 13), "s2": sentence([13, 4, 3], "-", 6)}})


def test_either_unknown_and_also_accept() -> None:
    p = P(
        kind="missing",
        quantities={"a": 9, "b": 8},
        steps=[{"id": "s1", "op": "-", "args": ["a", "b"], "form": "sentence", "either_unknown": True}],
    )
    assert accepts(p, {"steps": {"s1": sentence([9, 8], "-", 1)}})
    assert accepts(p, {"steps": {"s1": sentence([9, 1], "-", 8)}})
    dogs = P(
        kind="take",
        quantities={"a": 2, "b": 2},
        steps=[{"id": "s1", "op": "-", "args": ["a", "b"], "also_accept": [1]}],
    )
    assert accepts(dogs, answers(s1=0)) and accepts(dogs, answers(s1=1)) and not accepts(dogs, answers(s1=2))


def test_equation_choice_and_count_model() -> None:
    p = P(kind="equation_choice", choices=["3 + 4 = 8", "3 + 4 = 7", "7 − 4 = 2"])
    assert accepts(p, {"choice": 1}) and check_story(p, {"choice": 0}).reason == "wrong_equation"
    for bad in (True, -1, 3, "1", None):
        assert not accepts(p, {"choice": bad})
    named = P(kind="equation_choice", choices=["1 + 2 = 3", "2 + 2 = 4"], answer=1)
    assert accepts(named, {"choice": 1})
    count = P(kind="count_model", answer=3)
    assert accepts(count, answers(s1=3)) and not accepts(count, answers(s1=4))


def test_step_ids_must_be_asked() -> None:
    p = cherries()
    bads: tuple[object, ...] = (
        answers(zz=9),
        answers(s1=9, s2=1),
        {"steps": []},
        {"steps": {"s1": 9}},
        answers(s1=True),
        answers(s1=10**40),
        {},
        None,
    )
    for bad in bads:
        assert not accepts(p, bad)
    hidden = P(
        kind="steps",
        quantities={"a": 1},
        steps=[{"id": "s1", "op": "+", "args": ["a", 1], "ask": False}, {"id": "s2", "op": "+", "args": ["s1", 1]}],
    )
    assert accepts(hidden, answers(s2=3))
    assert not accepts(hidden, answers(s1=2, s2=3))


@pytest.mark.parametrize(
    "bad",
    [
        {"kind": "take", "quantities": {"a": 1, "b": 2}, "steps": [{"id": "s", "op": "-", "args": ["a", "b"]}]},
        {"kind": "join", "level": "reception", "steps": [{"id": "s", "op": "+", "args": [6, 5]}]},
        {"kind": "join", "steps": [{"id": "s", "op": "+", "args": ["q", 1]}]},
        {"kind": "join", "quantities": {"a": 31}, "steps": [{"id": "s", "op": "+", "args": ["a", 0]}]},
        {"kind": "join", "text": ["x" * 121], "steps": [{"id": "s", "op": "+", "args": [1, 1]}]},
        {"kind": "count_model"},
        {"kind": "split"},
        {"kind": "split", "split": {"total": 3, "fields": ["a", "b"], "rules": ["a = b"]}},
        {"kind": "equation_choice", "choices": ["1 + 1 = 2", "2 + 2 = 4"]},
        {"kind": "equation_choice", "choices": ["1 + 1 = 3", "nonsense"]},
    ],
)
def test_invalid_params(bad: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        P(**bad)


def test_count_words_reads_for_zero_one_many() -> None:
    assert count_words(0, "apple") == "no apples"
    assert count_words(1, "child", "children") == "one child"
    assert count_words(2, "child", "children") == "two children"
    assert count_words(27, "duck") == "27 ducks"


def test_generated_sentences_agree_for_one() -> None:
    step = Step(label="s", scaffolding="independent")
    seen: set[str] = set()
    for seed in range(1500):
        built = GEN.generate(
            VerificationContext(), StoryGeneratorParams(), EmptyModel(), Wording(), step, random.Random(seed)
        )
        seen.update(built.stimulus["text"])
    for line in seen:
        assert not line.startswith(("There are one ", "There is no ")), line
        first = line.split()[0]
        assert first[0].isupper() or first[0].isdigit()
    ones = [line for line in seen if line.startswith("One ")]
    assert ones and not any(f" {w} " in f"{line} " for line in ones for w in ("hop", "are", "go", "fly", "swim"))


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("level", ["reception", "y1"])
def test_seed_sweep(kind: str, level: str) -> None:
    params = StoryGeneratorParams.model_validate({"kind": kind, "level": level})
    step = Step(label="s", scaffolding="independent")
    high = 10 if level == "reception" else 20
    for seed in range(300):
        built = GEN.generate(VerificationContext(), params, EmptyModel(), Wording(), step, random.Random(seed))
        item = StoryParams.model_validate(built.key["item"])
        assert all(0 <= v <= high for v in step_values(item).values()), seed
        assert accepts(item, example(item)), seed
        if seed < 100:
            assert GEN.verify_round(built, built.key) == []
            samples = GEN.sample_responses(built, built.key)
            assert all(GEN.check(built.key, v).correct for v in samples.valid)
            assert not any(GEN.check(built.key, v).correct for v in samples.invalid)
            for trap in samples.traps:
                assert GEN.check(built.key, trap.response).reason == trap.misconception
            again = GEN.generate(VerificationContext(), params, EmptyModel(), Wording(), step, random.Random(seed))
            assert again.stimulus == built.stimulus


def test_one_duck_flies_and_braces_stay_literal() -> None:
    from strata_python.maths.word_problem_story import _verb  # pyright: ignore[reportPrivateUsage]

    assert _verb(1, "fly away") == "flies away"
    assert _verb(1, "play on") == "plays on"


def test_literal_operands_are_bounded_and_a_null_step_is_incomplete() -> None:
    base = {"kind": "join", "text": ["A story."], "steps": [{"id": "s1", "op": "+", "args": [1, 2]}]}
    with pytest.raises(ValueError, match="outside"):
        StoryParams.model_validate({**base, "steps": [{"id": "s1", "op": "+", "args": [-1, 2]}]})
    verdict = check_story(StoryParams.model_validate(base), {"steps": {"s1": None}})
    assert verdict.reason == "incomplete"


def test_a_step_can_take_the_counters_away() -> None:
    assert "counters" not in build_stimulus(cherries())
    assert build_stimulus(cherries().model_copy(update={"counters": False}))["counters"] is False


@pytest.mark.parametrize("counters", [True, False])
def test_the_key_says_counters_only_when_off(counters: bool) -> None:
    item = cherries().model_copy(update={"counters": counters})
    gen = GEN
    params = gen.ParamsModel.model_validate({"item": item.model_dump(mode="json")})
    built = gen.generate(
        VerificationContext(),
        params,
        EmptyModel(),
        Wording(),
        Step(label="x", scaffolding="supported"),
        random.Random(1),
    )
    assert built.key["item"].get("counters", True) is counters
    assert ("counters" in built.key["item"]) is not counters
