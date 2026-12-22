"""The rubric marker and `strata.maths.rubric_marker@1` (MEP spec `rubric-marker.md`). The model is the one true
external here, so it is a small fake callable; the real client call has its own test over real HTTP."""

from __future__ import annotations

import json
import random
from typing import Any

import pytest

from strata_python.exercises import Verdict
from strata_python.maths.rubric_marker import BANK, RubricMarkerGenerator, RubricMarkerParams
from strata_python.rubric import (
    Judge,
    RubricParams,
    count_solutions,
    example_rows,
    mark,
    normalise,
    stimulus,
    stored_record,
    strata_models_judge,
    to_verdict,
)
from strata_python.templates.model import EmptyModel, Step, VerificationContext, Wording
from strata_python.testing import FakeModels


def make(**kw: Any) -> RubricParams:
    kw.setdefault("prompt", "What do you think?")
    return RubricParams.model_validate(kw)


def say(text: str, **extra: Any) -> dict[str, Any]:
    return {"input": "text", "text": text, **extra}


P112 = make(
    mode="constraint",
    input="slots",
    slots=[{"id": i, "type": "int", "min": 1, "max": 17} for i in "ybr"],
    constraints=[
        {"equal": ["y", "b"]},
        {"parity": ["y", "b", "r"], "is": "odd"},
        {"sum": ["y", "b", "r"], "is": 17},
        {"distinct": ["y", "b", "r"]},
    ],
)


def rows(*values: tuple[Any, ...], ids: str | tuple[str, ...] = "ybr") -> dict[str, Any]:
    return {"input": "slots", "rows": [dict(zip(ids, v, strict=True)) for v in values]}


def test_worked_example_p112() -> None:
    assert mark(P112, rows((1, 1, 15), (5, 5, 7))).status == "correct"
    wrong = mark(P112, rows((4, 4, 9)))
    assert (wrong.status, wrong.reason) == ("incorrect", "parity")
    assert "parity2" in wrong.unmet
    assert "sum3" in wrong.met
    assert mark(P112, rows((1, 1, 15), (1, 1, 15))).status == "partial"
    assert mark(P112, rows((1, 2, 14))).status == "incorrect"


def test_constraint_values() -> None:
    assert mark(P112, rows(("5", "5", "7"))).status == "correct"
    for bad in (("+5", 5, 7), (5.0, 5, 7), (True, 1, 15), (-1, -1, 19), (0, 0, 17), ("05", 5, 7), (float("nan"), 1, 1)):
        assert mark(P112, rows(bad)).status == "incorrect"
    assert mark(P112, rows((None, None, None), (5, 5, 7))).status == "correct"  # blank rows are ignored
    assert mark(P112, rows((5, 5, ""))).status == "incorrect"
    assert mark(P112, {"input": "slots", "rows": [{"z": 1}]}).reason == "invalid_value"
    assert mark(P112, {"input": "slots", "rows": "x"}).reason == "invalid_value"
    assert mark(P112, {"input": "slots", "rows": [{}] * 31}).reason == "invalid_value"
    assert mark(P112, rows()).status == "incorrect"
    assert mark(P112, {"values": {"y": 5, "b": 5, "r": 7}}).status == "correct"


@pytest.mark.parametrize(
    ("relation", "good", "bad"),
    [
        (["a", "+", "b", "=", 17], (8, 9), (8, 8)),
        (["a", "-", "b", "=", 3], (9, 6), (6, 9)),
        ([10, "-", "a", "+", "b", "=", 12], (1, 3), (3, 1)),  # left to right, no precedence
        (["a", "<", "b"], (1, 2), (2, 2)),
        (["a", "<=", "b"], (2, 2), (3, 2)),
        (["a", ">", "b", ">", 0], (5, 2), (5, 0)),
        (["a", ">=", "b"], (2, 2), (1, 2)),
        ([7, "+", 7, "=", "a", "+", "b"], (7, 7), (7, 6)),
    ],
)
def test_relations(relation: list[Any], good: tuple[int, int], bad: tuple[int, int]) -> None:
    p = make(mode="constraint", input="slots", slots=[{"id": "a"}, {"id": "b"}], constraints=[{"relation": relation}])
    assert mark(p, rows(good, ids="ab")).status == "correct"
    assert mark(p, rows(bad, ids="ab")).status == "incorrect"


def test_op_slot_filled_and_within() -> None:
    p = make(
        mode="constraint",
        input="slots",
        slots=[{"id": "a"}, {"id": "o", "type": "op"}, {"id": "b"}],
        constraints=[{"relation": ["a", "o", "b", "=", 5]}, {"filled": {"min": 2}}],
    )
    assert mark(p, rows((2, "+", 3), (7, "-", 2), ids="aob")).status == "correct"
    assert mark(p, rows((2, "+", 3), ids="aob")).status == "partial"
    assert mark(p, rows((2, "*", 3), (7, "-", 2), ids="aob")).status == "partial"
    w = make(
        mode="constraint",
        input="slots",
        slots=[{"id": "a"}, {"id": "b"}],
        constraints=[{"distinct": ["a", "b"], "within": True}],
    )
    assert mark(w, rows((1, 2), ids="ab")).status == "correct"
    assert mark(w, rows((2, 2), ids="ab")).status == "incorrect"


def test_word_slots_are_compared_normalised() -> None:
    p = make(
        mode="constraint",
        input="slots",
        slots=[{"id": "a", "type": "word"}, {"id": "b", "type": "word"}],
        constraints=[{"distinct": ["a", "b"], "within": True}],
    )
    assert mark(p, rows(("the Cats", "dog"), ids="ab")).status == "correct"
    assert mark(p, rows(("Cats", "cat"), ids="ab")).status == "incorrect"


BAD: list[dict[str, Any]] = [
    {"constraints": [{"relation": ["a", "+", "b"]}]},
    {"constraints": [{"relation": ["a", "=", "__import__('os')"]}]},
    {"constraints": [{"relation": ["a", "*", 2, "=", 4]}]},
    {"constraints": [{"equal": ["zz"]}]},
    {"constraints": [{"parity": ["a"], "is": "prime"}]},
    {"constraints": [{"sum": ["a"]}]},
    {"constraints": [{"filled": {}}]},
    {"constraints": [{"eval": "1"}]},
    {"constraints": []},
    {"slots": [{"id": "a"}, {"id": "a"}]},
]


@pytest.mark.parametrize("bad", BAD)
def test_authoring_errors_are_rejected(bad: dict[str, Any]) -> None:
    base: dict[str, Any] = {"prompt": "p", "mode": "constraint", "slots": [{"id": "a"}, {"id": "b"}]}
    base["constraints"] = [{"equal": ["a", "b"]}]
    with pytest.raises(ValueError, match=r"\w"):
        make(**{**base, **bad})


def test_count_solutions_and_examples() -> None:
    assert count_solutions(P112) == 4  # y=b odd 1..7, r = 17 - 2y
    assert count_solutions(P112, limit=3) == 3
    assert example_rows(P112)
    none = make(mode="constraint", slots=[{"id": "a", "max": 3}], constraints=[{"relation": ["a", ">", 9]}])
    assert count_solutions(none) == 0
    assert example_rows(none) is None
    huge = make(
        mode="constraint",
        slots=[{"id": i, "max": 100} for i in "abcd"],
        constraints=[{"equal": ["a", "b"]}],
    )
    with pytest.raises(ValueError, match="too many"):
        count_solutions(huge)


GREEN = make(mode="accept", accept=[{"value": "green", "synonyms": ["emerald"]}])


@pytest.mark.parametrize(
    ("text", "status"),
    [
        ("Green.", "correct"),
        ("  the green ones!", "correct"),
        ("emerald", "correct"),
        ("greem", "correct"),
        ("red or green", "incorrect"),
        ("not green", "incorrect"),
        ("red", "incorrect"),
        ("gr", "incorrect"),
        ("", "incorrect"),
    ],
)
def test_accept_any(text: str, status: str) -> None:
    assert mark(GREEN, say(text)).status == status


def test_numbers_are_never_fuzzy_and_contradictions_fail() -> None:
    p = make(mode="accept", accept=[{"value": "14"}, {"value": "11"}])
    for text in ("14", "eleven", "it is 11 sweets"):
        assert mark(p, say(text)).status == "correct"
    for text in ("41", "14 or 12", "14 12"):
        assert mark(p, say(text)).status == "incorrect"
    assert mark(p, {"input": "text", "value": 14}).status == "correct"
    assert (
        mark(make(mode="accept", accept=[{"value": "no hat", "synonyms": ["none"]}]), say("no hat")).status == "correct"
    )
    assert (
        mark(make(mode="accept", accept=[{"value": "green"}], reject=["blue"]), say("green blue")).status == "incorrect"
    )


def test_fuzzy_never_crosses_choices_or_speech() -> None:
    p = make(mode="accept", input="text", choices=[], accept=[{"value": "horse"}])
    assert mark(p, say("house")).status == "correct"
    assert mark(p, {"input": "speech", "text": "house", "confidence": 0.9}).status == "incorrect"


def test_choice_input() -> None:
    p = make(mode="accept", input="choice", choices=["adds", "subtracts"], accept=[{"value": "adds"}])
    assert mark(p, {"input": "choice", "selected": ["adds"]}).status == "correct"
    assert mark(p, {"input": "choice", "selected": ["subtracts"]}).status == "incorrect"
    assert mark(p, {"input": "choice", "selected": ["adds", "subtracts"]}).status == "incorrect"
    assert mark(p, {"input": "choice", "selected": ["other"]}).reason == "invalid_value"
    assert mark(p, {"input": "choice", "selected": []}).reason == "blank"
    with pytest.raises(ValueError, match="choices"):
        make(mode="accept", input="choice", choices=["x"])


def test_need_all_and_min() -> None:
    colours = [{"value": c} for c in ("red", "blue", "yellow")]
    every = make(mode="accept", need="all", accept=colours)
    assert mark(every, say("red, blue and yellow")).status == "correct"
    part = mark(every, say("red and blue"))
    assert (part.status, part.unmet) == ("partial", ("yellow",))
    assert mark(every, say("red, blue, yellow, pink")).status == "partial"
    assert mark(every, say("pink")).status == "incorrect"
    two = make(mode="accept", need={"min": 2}, accept=colours)
    assert mark(two, say("red and red")).status == "partial"
    assert mark(two, say("I think red and blue")).status == "correct"


def test_speech_confidence() -> None:
    low = {"input": "speech", "text": "green", "confidence": 0.3}
    assert mark(GREEN, {**low, "attempt": 1}).reason == "say_again"
    assert mark(GREEN, {**low, "attempt": 2}).reason == "offer_choices"
    assert mark(GREEN, {**low, "confidence": "high"}).status == "unsure"
    assert mark(GREEN, {**low, "confidence": float("nan")}).status == "unsure"
    assert mark(GREEN, {**low, "confidence": 0.6}).status == "correct"


def test_open_unscored_completion() -> None:
    assert mark(make(mode="open"), say("anything")).status == "answered"
    assert mark(make(mode="open"), say("  ")).status == "incorrect"
    assert mark(make(mode="open"), {"input": "slots", "rows": [{"a": 1}]}).status == "answered"
    assert mark(make(mode="accept"), say("x")).status == "unscored"
    done = make(mode="completion", input="completion")
    assert mark(done, {"input": "completion", "done": True, "by": "adult"}).status == "answered"
    assert mark(done, {"input": "completion", "done": False, "by": "adult"}).status == "incorrect"
    assert mark(done, {"input": "completion", "done": True, "by": "robot"}).status == "incorrect"


@pytest.mark.parametrize("response", [{}, {"text": 1.5}, {"text": True}, {"text": "x" * 501}, {"text": ["a"]}])
def test_malformed_never_raises(response: dict[str, Any]) -> None:
    assert mark(GREEN, response).status == "incorrect"


EXPLAIN = make(
    prompt="Why will one child have no napkin?",
    mode="explain",
    rubric={
        "criteria": [
            {"id": "c1", "text": "says there are five plates or more plates than napkins"},
            {"id": "c2", "text": "says there are four napkins or one is missing"},
        ],
        "pass": "all",
        "examples": {
            "pass": ["five plates and only four napkins", "one more plate than napkins", "a napkin is missing"],
            "fail": ["because they are white", "I like plates", "yes"],
        },
    },
    hint="Count the plates and the napkins.",
)


def fake(**met: str) -> Judge:
    def judge(prompt: str, schema: dict[str, Any]) -> object:
        assert "criteria" in schema["properties"]
        assert "Why will one child" in prompt
        return {"criteria": [{"id": k, "met": bool(v), "quote": v} for k, v in met.items()]}

    return judge


def test_explain_worked_example() -> None:
    good = mark(EXPLAIN, say("five plates and only four napkins"), judge=fake(c1="five plates", c2="four napkins"))
    assert (good.status, good.marker, good.met) == ("correct", "model", ("c1", "c2"))
    bad = mark(EXPLAIN, say("because they are white"), judge=fake(c1="", c2=""))
    assert bad.status == "incorrect"
    assert bad.feedback == "Count the plates and the napkins."
    part = mark(EXPLAIN, say("five plates"), judge=fake(c1="five plates", c2="four napkins"))
    assert (part.status, part.unmet) == ("partial", ("c2",))  # a quote that is not in the reply does not count


def test_explain_min_pass() -> None:
    data = EXPLAIN.model_dump(by_alias=True)
    data["rubric"]["pass"] = {"min": 1}
    p = RubricParams.model_validate(data)
    assert mark(p, say("five plates"), judge=fake(c1="five plates")).status == "correct"


@pytest.mark.parametrize(
    "answer",
    [None, "nonsense", "[1]", {"criteria": "x"}, {"criteria": [{"id": "c1"}]}, {"other": 1}, 7],
)
def test_model_failure_is_never_incorrect(answer: object) -> None:
    assert mark(EXPLAIN, say("five plates"), judge=lambda _p, _s: answer).status == "answered"


def test_model_exception_and_no_model() -> None:
    def boom(_p: str, _s: dict[str, Any]) -> object:
        raise TimeoutError

    assert mark(EXPLAIN, say("five plates"), judge=boom).status == "answered"
    assert mark(EXPLAIN, say("five plates")).status == "answered"
    assert mark(EXPLAIN, say("I don't know"), judge=boom).status == "incorrect"


def test_json_string_answers_are_read() -> None:
    text = json.dumps(
        {"criteria": [{"id": "c1", "met": True, "quote": "plates"}, {"id": "c2", "met": True, "quote": "napkins"}]}
    )
    assert mark(EXPLAIN, say("plates napkins"), judge=lambda _p, _s: text).status == "correct"


def test_rubric_needs_three_examples_each_way() -> None:
    data = EXPLAIN.model_dump(by_alias=True)
    data["rubric"]["examples"]["fail"] = ["a", "b"]
    with pytest.raises(ValueError, match="at least 3"):
        RubricParams.model_validate(data)


def test_private_leaves_no_text_and_no_model_call() -> None:
    calls: list[str] = []

    def never(prompt: str, _s: dict[str, Any]) -> object:
        calls.append(prompt)  # recorded, not raised: the marker swallows a judge's errors
        return None

    for params in (
        make(mode="private"),
        RubricParams.model_validate({**EXPLAIN.model_dump(by_alias=True), "private": True}),
    ):
        result = mark(params, say("SECRET-ROOM"), judge=never)
        record = stored_record(params, say("SECRET-ROOM"), result)
        assert record == {"status": "answered"}
        assert "SECRET" not in repr(result) + repr(record)
    assert calls == []
    ages = make(
        mode="constraint",
        private=True,
        slots=[{"id": i, "max": 120} for i in ("old", "young", "diff")],
        constraints=[{"relation": ["old", "-", "young", "=", "diff"]}],
    )
    result = mark(ages, rows((9, 4, 5), ids=("old", "young", "diff")))
    assert result.status == "correct"
    assert result.feedback == ""
    assert stored_record(ages, {}, result) == {"status": "correct"}
    assert stored_record(GREEN, say("green"), mark(GREEN, say("green")))["response"]


def test_family_constraints_wrap_family_check() -> None:
    p = make(
        mode="constraint",
        constraints=[{"family": "inequality_set", "params": {"mode": "pairs", "sum_to": 3}}],
    )
    assert mark(p, {"pairs": [[0, 3], [1, 2], [2, 1], [3, 0]]}).status == "correct"
    assert mark(p, {"pairs": [[1, 2]]}).status in ("partial", "incorrect")
    assert mark(p, {"pairs": "x"}).status == "incorrect"
    assert mark(make(mode="constraint", constraints=[{"family": "nope"}]), {}).status == "unscored"


def test_verdicts() -> None:
    assert to_verdict(mark(GREEN, say("green"))).correct
    assert to_verdict(mark(make(mode="open"), say("x"))).reason == "answered"
    assert to_verdict(mark(make(mode="accept"), say("x"))).reason == "review"


def test_stimulus_has_nothing_that_marks() -> None:
    for p in (GREEN, P112, EXPLAIN, make(mode="private")):
        text = json.dumps(stimulus(p))
        for secret in ("green", "emerald", "criteria", "constraints", "sum", "five plates"):
            assert secret not in text
    assert stimulus(P112)["rows"] == 1
    assert stimulus(make(mode="open", scene={"nodes": []}))["scene"] == {"nodes": []}
    assert stimulus(make(mode="completion"))["input"] == "completion"


def test_normalise() -> None:
    assert normalise("The Boxes, buses, ponies & glass!") == ["box", "bus", "pony", "glass"]


def test_real_judge_uses_strata_models_client(fake_models: FakeModels) -> None:
    """The one path through the real client over real HTTP (a stand-in service): shaped as the service takes it."""
    said = {"criteria": [{"id": "c1", "met": True, "quote": "plates"}, {"id": "c2", "met": True, "quote": "napkins"}]}
    fake_models.results["judge-text"] = {"text": "", "json": said}
    result = mark(EXPLAIN, say("five plates four napkins"), judge=strata_models_judge("test-app"))
    assert result.status == "correct"
    job = fake_models.jobs[0]
    assert (job["role"], job["app"]) == ("judge-text", "test-app")
    assert "schema" in job["params"]


def _build(params: RubricMarkerParams, seed: int) -> Any:
    return RubricMarkerGenerator().generate(
        VerificationContext(),
        params,
        EmptyModel(),
        Wording(),
        Step(label="s", scaffolding="independent"),
        random.Random(seed),  # noqa: S311
    )


@pytest.mark.parametrize("bank", sorted(BANK))
def test_bank_sweep(bank: str) -> None:
    gen = RubricMarkerGenerator()
    params = RubricMarkerParams.model_validate({"bank": bank})
    for seed in range(60):
        built = _build(params, seed)
        assert gen.verify_round(built, built.key) == []
        samples = gen.sample_responses(built, built.key)
        assert samples.valid
        assert all(gen.check(built.key, r).correct for r in samples.valid)
        assert not any(gen.check(built.key, r).correct for r in samples.invalid)
        for trap in samples.traps:
            assert gen.check(built.key, trap.response).reason == trap.misconception
        assert _build(params, seed).stimulus == built.stimulus


def test_authored_generation_shuffles_choices_only() -> None:
    choice = make(mode="accept", input="choice", choices=list("abcdef"), accept=[{"value": "a"}])
    params = RubricMarkerParams(rubric=choice)
    orders = {tuple(_build(params, s).stimulus["choices"]) for s in range(20)}
    assert len(orders) > 1
    assert all(sorted(o) == list("abcdef") for o in orders)
    built = _build(params, 1)
    assert RubricMarkerGenerator().verify_round(built, built.key) == []
    explain = _build(RubricMarkerParams(rubric=EXPLAIN), 1)
    assert (
        RubricMarkerGenerator(judge=fake(c1="plates", c2="napkins")).check(explain.key, say("plates napkins")).correct
    )


def test_params_need_exactly_one_source_and_a_solution() -> None:
    with pytest.raises(ValueError, match="exactly one"):
        RubricMarkerParams()
    impossible = make(mode="constraint", slots=[{"id": "a", "max": 3}], constraints=[{"relation": ["a", ">", 9]}])
    with pytest.raises(ValueError, match="no solution"):
        RubricMarkerParams(rubric=impossible)


@pytest.mark.parametrize("need", ["all", {"min": 2}])
@pytest.mark.parametrize("input_", ["text", "choice"])
def test_multi_answer_accept_has_a_scored_sample(need: object, input_: str) -> None:
    extra = {"choices": ["red", "blue", "green"]} if input_ == "choice" else {}
    p = make(mode="accept", input=input_, accept=[{"value": "red"}, {"value": "blue"}], need=need, **extra)
    key = {"params": p.model_dump(mode="json", by_alias=True)}
    gen = RubricMarkerGenerator()
    samples = gen.sample_responses(None, key).valid  # type: ignore[arg-type]
    assert samples
    assert all(gen.check(key, s).correct for s in samples)


def test_sign_of_a_number_answer_counts() -> None:
    p = make(mode="accept", input="number", accept=[{"value": "3"}])
    assert mark(p, {"input": "number", "value": -3}).status == "incorrect"
    assert mark(p, {"input": "number", "value": 3}).status == "correct"
    q = make(mode="accept", input="number", accept=[{"value": "-3"}])
    assert mark(q, {"input": "number", "value": -3}).status == "correct"
    assert mark(q, {"input": "number", "value": 3}).status == "incorrect"
    assert normalise("5-3 twenty-one") == ["5", "3", "20", "1"]


def test_every_family_constraint_is_checked_and_they_do_not_mix() -> None:
    family = {"family": "f"}
    p = make(mode="constraint", constraints=[{**family, "params": {"n": 1}}, {**family, "params": {"n": 2}}])
    result = mark(p, {}, families={"f": lambda params, _r: Verdict(params["n"] == 1, float(params["n"] == 1), "no")})
    assert result.status == "incorrect"
    with pytest.raises(ValueError, match="mixed"):
        make(mode="constraint", slots=[{"id": "a"}], constraints=[family, {"distinct": ["a"]}])


def test_huge_slot_is_refused_before_listing() -> None:
    p = {"mode": "constraint", "slots": [{"id": "a", "max": 10**18}], "constraints": [{"relation": ["a", ">", 1]}]}
    with pytest.raises(ValueError, match="too many"):
        count_solutions(make(**p))


def test_search_finds_rows_that_fit_together() -> None:
    p = make(
        mode="constraint",
        slots=[{"id": i, "min": 0, "max": 1, "rows": 2} for i in "ab"],
        constraints=[{"relation": ["a", "+", "b", "<=", 1]}, {"distinct": ["a"]}, {"distinct": ["b"]}],
    )
    found = example_rows(p)
    assert found is not None
    assert mark(p, {"rows": found}).status == "correct"


@pytest.mark.parametrize(
    "reply",
    [{"criteria": {}}, {"criteria": []}, {"criteria": [{"id": "c1", "met": "yes", "quote": "plates"}]}],
)
def test_malformed_judge_reply_is_answered(reply: object) -> None:
    assert mark(EXPLAIN, say("five plates"), judge=lambda _p, _s: reply).status == "answered"


def test_slots_do_not_bypass_a_scored_question() -> None:
    p = make(mode="accept", accept=[{"value": "green"}])
    assert mark(p, {"input": "slots", "rows": [{}]}).status == "incorrect"
    assert mark(make(mode="open"), {"input": "slots", "rows": [{}]}).status == "answered"


@pytest.mark.parametrize(
    "params",
    [
        make(mode="open"),
        make(mode="private", input="choice", choices=["a", "b"]),
        make(mode="open", input="slots", slots=[{"id": "a"}]),
        make(mode="completion", input="completion"),
        make(mode="accept"),
        EXPLAIN,
    ],
)
def test_unmarked_questions_give_neutral_samples(params: RubricParams) -> None:
    key = {"params": params.model_dump(mode="json", by_alias=True)}
    gen = RubricMarkerGenerator(judge=fake(c1="because"))
    samples = gen.sample_responses(None, key).neutral  # type: ignore[arg-type]
    assert samples
    for sample in samples:
        verdict = gen.check(key, sample)
        assert (verdict.correct, verdict.score) == (False, 0.0)
        assert verdict.reason in ("answered", "review")
