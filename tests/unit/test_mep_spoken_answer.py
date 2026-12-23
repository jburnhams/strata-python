"""MEP `spoken-answer`: turns, teacher confirmation, privacy and transcription."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import pytest

from strata_python.maths.feedback import maths_feedback
from strata_python.maths.spoken_answer import (
    Heard,
    SpokenAnswerGenerator,
    SpokenAnswerParams,
    check_spoken,
    mark_turns,
    spoken_stimulus,
    stored_turns,
    strata_models_hear,
)
from strata_python.templates.model import (
    EmptyModel,
    GeneratorRegistry,
    RoundTemplate,
    VerificationContext,
    Wording,
)
from strata_python.templates.verify import verify_template


def accept(tid: str, value: str, *synonyms: str, **extra: Any) -> dict[str, Any]:
    rubric = {
        "prompt": "q",
        "mode": "accept",
        "input": "speech",
        "accept": [{"value": value, "synonyms": list(synonyms)}],
        **extra,
    }
    return {"id": tid, "say": f"Question {tid}?", "rubric": rubric}


def plain(tid: str, mode: str, **extra: Any) -> dict[str, Any]:
    return {"id": tid, "say": f"Question {tid}?", "rubric": {"prompt": "q", "mode": mode, "input": "speech", **extra}}


def params(*turns: dict[str, Any], **extra: Any) -> SpokenAnswerParams:
    return SpokenAnswerParams.model_validate({"turns": list(turns), **extra})


def said(tid: str, text: str, confidence: float = 0.9, attempt: int = 1) -> dict[str, Any]:
    return {"id": tid, "input": "speech", "text": text, "confidence": confidence, "attempt": attempt}


def adult(tid: str) -> dict[str, Any]:
    return {"id": tid, "input": "completion", "done": True, "by": "adult"}


# The spec's worked example (l025/a01, first row).
WORKED = params(accept("items", "6"), accept("animals", "1", "turtle"), accept("living", "3"))


def statuses(p: SpokenAnswerParams, *turns: dict[str, Any]) -> list[str]:
    return [m.status for m in mark_turns(p, {"turns": list(turns)})]


def test_worked_example_gives_the_stated_statuses() -> None:
    assert statuses(WORKED, said("items", "six"), said("animals", "two"), said("living", "three", 0.4)) == [
        "correct",
        "incorrect",
        "unsure",
    ]
    assert statuses(WORKED, said("animals", "a turtle")) == ["unscored", "correct", "unscored"]


def test_not_being_heard_is_never_wrong() -> None:
    p = params(accept("t", "six", choices=["six", "seven"]), choices_fallback=True)
    for entry, reason in (
        (said("t", ""), "say_again"),
        (said("t", "six", 0.3), "say_again"),
        (said("t", "", attempt=2), "offer_choices"),
    ):
        mark = mark_turns(p, {"turns": [entry]})[0]
        assert (mark.status, mark.reason) == ("unsure", reason)
    off = params(accept("t", "six"))
    assert mark_turns(off, {"turns": [said("t", "", attempt=2)]})[0].reason == "ask_adult"
    chosen = {"id": "t", "input": "choice", "selected": ["six"]}
    assert statuses(p, chosen) == ["correct"]
    assert statuses(off, chosen) == ["unscored"]


def test_transcription_off_every_turn_is_completed_by_an_adult_and_none_is_wrong() -> None:
    p = params(accept("a", "6"), plain("b", "open"), plain("c", "completion"))
    response = {"turns": [adult("a"), adult("b"), adult("c")]}
    assert [m.status for m in mark_turns(p, response)] == ["answered"] * 3
    assert check_spoken(p, response).reason == "answered"
    # A pupil cannot stand in for the transcription, only confirm a physical task.
    pupil = [{**adult("a"), "by": "pupil"}, {**adult("c"), "by": "pupil"}]
    assert statuses(p, *pupil) == ["unscored", "unscored", "answered"]


def test_open_turns_only_answer_or_go_unscored() -> None:
    p = params(plain("o", "open"))
    for entry in (said("o", "I like it"), said("o", ""), said("o", "mm", 0.1), {"id": "o", "input": "speech"}):
        assert statuses(p, entry)[0] in ("answered", "unscored")
    assert statuses(p) == ["unscored"]


def test_nobody_is_zero_only_for_a_count() -> None:
    assert statuses(params(accept("t", "0")), said("t", "nobody")) == ["correct"]
    assert statuses(params(accept("t", "one")), said("t", "none")) == ["incorrect"]


def test_spoken_constraint_takes_one_number() -> None:
    p = params(plain("t", "constraint", slots=[{"id": "n"}], constraints=[{"relation": ["n", ">", 5]}]))
    assert statuses(p, said("t", "I think seven")) == ["correct"]
    assert statuses(p, said("t", "three")) == ["incorrect"]
    assert statuses(p, said("t", "seven or eight")) == ["unsure"]


def test_private_turns_leave_no_text_and_are_not_transcribed() -> None:
    p = params(plain("f", "private"), accept("g", "6"))
    stimulus = spoken_stimulus(p)
    assert stimulus["turns"][0] == {"id": "f", "say": "Question f?", "input": "completion", "private": True}
    response = {"turns": [said("f", "a secret"), said("g", "six")]}
    kept = stored_turns(p, response)
    assert kept[0] == {"id": "f", "status": "answered"}
    assert kept[1]["response"]["text"] == "six"
    assert "secret" not in json.dumps([kept, maths_feedback("spoken_answer", {"params": p.model_dump()}, response)])


def test_feedback_hints_the_first_turn_that_needs_another_go() -> None:
    key = {"params": WORKED.model_dump(mode="json", by_alias=True)}
    found = maths_feedback("spoken_answer", key, {"turns": [said("items", "six"), said("animals", "two")]})
    assert found is not None
    assert (found["message"], [t["status"] for t in found["turns"]]) == (
        "Have another look.",
        ["correct", "incorrect", "unscored"],
    )


def test_stimulus_has_no_key() -> None:
    text = json.dumps(spoken_stimulus(WORKED))
    assert "turtle" not in text
    assert '"accept"' not in text


def test_verdict_counts_closed_turns_only() -> None:
    p = params(accept("a", "6"), accept("b", "1"), plain("o", "open"))
    both = [said("a", "6"), said("b", "1")]
    assert check_spoken(p, {"turns": both}).correct
    half = check_spoken(p, {"turns": [said("a", "6"), said("b", "2"), said("o", "yes")]})
    assert (half.score, half.reason) == (0.5, "partial")
    assert check_spoken(p, {"turns": both[:1]}).reason == "review"


@pytest.mark.parametrize(
    "bad",
    [
        {"turns": [accept("a", "1"), accept("a", "2")]},
        {"turns": [accept("a", "1")], "speaker": "class"},
        {"turns": [plain("c", "completion")], "speaker": "class", "capture": "speech"},
        {"turns": [accept("a", "1")], "cover_after_s": 5},
        {"turns": [plain("a", "open", input="text")]},
        {"turns": [plain("a", "constraint", slots=[{"id": "n"}, {"id": "m"}], constraints=[{"equal": ["n", "m"]}])]},
    ],
)
def test_params_refused(bad: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match=r"."):
        SpokenAnswerParams.model_validate(bad)


def test_generator_round_and_samples() -> None:
    gen = SpokenAnswerGenerator()
    unused: Any = None  # the generator reads no context or step
    built = gen.generate(
        unused,
        WORKED,
        EmptyModel(),
        Wording(),
        unused,
        random.Random(1),  # noqa: S311
    )
    assert built.stimulus["kind"] == "spoken_answer"
    assert not gen.verify_round(built, built.key)
    samples = gen.sample_responses(built, built.key)
    assert gen.check(built.key, samples.valid[0]).correct
    assert gen.check(built.key, samples.neutral[0]).reason == "review"


class Job:
    def __init__(self, result: dict[str, Any] | Exception) -> None:
        self.result, self.paths = result, list[Path]()

    def __call__(self, role: str, job_params: dict[str, Any], app: str, **kwargs: Any) -> dict[str, Any]:
        path = Path(job_params["path"])
        assert path.read_bytes() == b"wav"
        self.paths.append(path)
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


def test_hear_scores_and_deletes_the_audio(monkeypatch: pytest.MonkeyPatch) -> None:
    # strata-models is a true external; the transcript's shape is its client's.
    from strata_python.clients import models

    words = [{"start": 0, "end": 1, "word": " six", "probability": 0.8}]
    job = Job({"segments": [{"start": 0, "end": 1, "text": " six", "words": words}]})
    monkeypatch.setattr(models, "run", job)
    assert strata_models_hear("myapp")(b"wav") == Heard("six", 0.8)
    assert not job.paths[0].exists()
    silent = Job({"segments": [{"start": 0, "end": 1, "text": " you", "no_speech_prob": 0.9, "avg_logprob": -0.1}]})
    monkeypatch.setattr(models, "run", silent)
    assert strata_models_hear("myapp")(b"wav") == Heard("", 0.0)
    monkeypatch.setattr(models, "run", Job(models.Unavailable("down")))
    assert strata_models_hear("myapp")(b"wav") is None


def test_properties_choices_and_stores_of_the_less_common_shapes() -> None:
    pick = accept("p", "cat", input="choice", choices=["cat", "dog"])
    both = accept("b", "red", input="choice", choices=["red", "blue", "green"], need="all")
    p = params(
        pick, both, plain("c", "completion"), scene={"nodes": []}, cover_after_s=5, capture="adult", speaker="pair"
    )
    stimulus = spoken_stimulus(p)
    assert (stimulus["cover_after_s"], stimulus["scene"]) == (5, {"nodes": []})
    assert stimulus["turns"][1]["multiple"] is True
    assert [t["input"] for t in stimulus["turns"]] == ["choice", "choice", "completion"]
    # A completion turn takes nothing but "done", and a malformed entry is a skipped one.
    assert statuses(p, said("c", "done")) == ["unscored"] * 3
    assert [m.status for m in mark_turns(p, {"turns": [3, {"id": 4}]})] == ["unscored"] * 3
    assert check_spoken(p, {"turns": [adult("c")]}).reason == "review"


@pytest.mark.parametrize(
    "turn",
    [
        plain("a", "completion") | {"rubric": {"prompt": "q", "mode": "completion", "scene": {"nodes": []}}},
        plain("a", "constraint", slots=[{"id": "n"}], constraints=[{"family": "part_whole"}]),
    ],
)
def test_more_params_refused(turn: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match=r"."):
        params(turn)


def test_examples_exist_only_where_one_is_surely_right() -> None:
    gen = SpokenAnswerGenerator()

    def valid(*turns: dict[str, Any]) -> int:
        key = {"params": params(*turns).model_dump(mode="json", by_alias=True)}
        unused: Any = None
        return len(gen.sample_responses(unused, key).valid)

    number = plain("n", "constraint", slots=[{"id": "n"}], constraints=[{"relation": ["n", ">", 5]}])
    reason = plain(
        "e",
        "explain",
        rubric={
            "criteria": [{"id": "c", "text": "says more"}],
            "examples": {"pass": ["a", "b", "c"], "fail": ["d", "e", "f"]},
        },
    )
    assert valid(number) == 1
    assert valid(accept("p", "cat", input="choice", choices=["cat", "dog"])) == 1
    assert valid(accept("p", "cat", input="choice", choices=["dog", "cow"])) == 0
    assert valid(reason) == 0
    assert valid(accept("s", "1", need={"min": 2})) == 0
    # Without a judge an explanation is only `answered`, and feedback leaves it to whoever judged it.
    key = {"params": params(reason).model_dump(mode="json", by_alias=True)}
    found = maths_feedback("spoken_answer", key, {"turns": [said("e", "there are more plates")]})
    assert found is not None
    assert found["turns"] == []


@pytest.mark.parametrize("kind", ["text", "number", None, "drawing"])
def test_the_turn_not_the_response_says_how_it_is_answered(kind: str | None) -> None:
    p = params(accept("t", "6"))
    for text in ("", "seven"):
        assert statuses(p, {"id": "t", "input": kind, "text": text, "confidence": 0.1}) == ["unscored"]


def test_an_empty_choice_or_speech_on_a_choice_turn_is_not_wrong() -> None:
    p = params(accept("t", "cat", input="choice", choices=["cat", "dog"]))
    assert statuses(p, {"id": "t", "input": "choice", "selected": []}) == ["unscored"]
    assert statuses(p, said("t", "dog", 0.1)) == ["unscored"]


def test_only_checked_turns_make_a_part_correct() -> None:
    reason = plain(
        "e",
        "explain",
        rubric={
            "criteria": [{"id": "c", "text": "says more"}],
            "examples": {"pass": ["a", "b", "c"], "fail": ["d", "e", "f"]},
        },
    )
    p = params(accept("a", "6"), reason)
    for second in (said("e", "bananas"), adult("e")):
        verdict = check_spoken(p, {"turns": [said("a", "6"), second]})
        assert (verdict.correct, verdict.reason) == (False, "answered")
    key = {"params": p.model_dump(mode="json", by_alias=True)}
    found = maths_feedback("spoken_answer", key, {"turns": [said("a", "6"), said("e", "bananas")]})
    assert found is not None
    assert found["message"] == "Thank you."


def test_feedback_does_not_praise_an_unfinished_part() -> None:
    key = {"params": WORKED.model_dump(mode="json", by_alias=True)}
    found = maths_feedback("spoken_answer", key, {"turns": [said("items", "six")]})
    assert found is not None
    assert found["message"] == "There is another question to answer."


def test_a_class_is_confirmed_by_its_adult() -> None:
    p = params(plain("c", "completion"), speaker="class")
    assert statuses(p, {**adult("c"), "by": "pupil"}) == ["unscored"]
    assert statuses(p, adult("c")) == ["answered"]


def test_a_constraint_turn_cannot_be_chosen() -> None:
    turn = plain(
        "t",
        "constraint",
        input="choice",
        choices=["6", "7"],
        slots=[{"id": "n"}],
        constraints=[{"relation": ["n", ">", 5]}],
    )
    with pytest.raises(ValueError, match="not chosen"):
        params(turn)


@pytest.mark.parametrize(
    "text",
    ["one hundred", "minus three", "-3", "thirty", "seven and a half", "a dozen", "7th", "9" * 5000, "9" * 400, ""],
)
def test_a_number_that_cannot_be_read_whole_is_unsure(text: str) -> None:
    p = params(plain("t", "constraint", slots=[{"id": "n"}], constraints=[{"relation": ["n", ">", 5]}]))
    assert statuses(p, said("t", text)) == ["unsure"]


def test_authored_turns_pass_the_variety_check() -> None:
    registry = GeneratorRegistry()
    registry.register(SpokenAnswerGenerator())
    spec = RoundTemplate.model_validate(
        {
            "schema_version": 1,
            "id": "spoken",
            "role": "practice",
            "title": "Spoken",
            "description": "Say the answer.",
            "icon": {"picture": "abacus"},
            "area": "maths",
            "curriculum": {"skills": [{"skill": "maths.number.add_sub.calculate", "role": "primary"}]},
            "mechanics": {
                "stimulus": {"stage": "spoken_answer", "prompt_modality": "spoken_and_text"},
                "interaction": "encode_compose",
                "scoring": "verifier_check",
                "option_renderer": None,
            },
            "inputs": {"items": {"source": "procedural"}},
            "generator": {
                "ref": "strata.maths.spoken_answer",
                "version": 1,
                "params": {
                    "turns": [{"id": "t1", "say": "Say it.", "rubric": {"prompt": "Say it.", "mode": "completion"}}]
                },
                "data": {},
            },
            "steps": [{"label": "one", "scaffolding": "independent"}],
            "wording": {},
        }
    )
    report = verify_template(spec, registry, VerificationContext(), seeds=60)
    # The bare context knows no skills or input sources, so only what the seed sweep found is of interest.
    swept = [i for i in report.issues if i.stage in ("sweep", "distribution") and i.severity == "error"]
    assert swept == [], swept
