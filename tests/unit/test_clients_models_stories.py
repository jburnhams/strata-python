"""The story-role shortcuts in clients.models against the stand-in service over real HTTP: what each call sends (role,
preset, context), what it returns, how a failed call reads (None, never a pass), and `run_story` end to end."""

import logging

import pytest
from test_stories import GOOD_JUDGE, SPEC, STORY

from strata_python.clients import models as sm
from strata_python.testing import FakeModels

WEAK = dict(STORY, paragraphs=["Pip found a red hat. The hat jumped. It was a good day. Pip saw a bird."])
PATCH = {"changes": [{"where": "story", "before": " Pip saw a bird.", "after": "", "because": "off brief"}]}


@pytest.fixture
def service(fake_models: FakeModels) -> FakeModels:
    def by_preset(params: dict) -> dict:  # type: ignore[type-arg]
        if params["preset"] == "story-judge-v5" and "bird" in str(params["context"]["story"]):
            weak_reading = dict(
                GOOD_JUDGE,
                scores=dict(GOOD_JUDGE["scores"], narrative=1),
                issues=[{"where": "story", "severity": "blocker", "type": "off-brief"}],
            )
            return {"text": "", "json": weak_reading}  # the judge objects to the extra sentence
        answers = {"story-write-v1": WEAK, "story-judge-v5": GOOD_JUDGE, "story-edit-v1": PATCH}
        return {"text": "", "json": answers[params["preset"]]}

    for role in ("write-story", "judge-story", "edit-story"):  # the roles strata-models runs for stories
        fake_models.results[role] = by_preset
    return fake_models


def test_each_call_sends_its_preset_and_context(service: FakeModels) -> None:
    spec = {**SPEC, "_hidden": {"answer": "x"}}
    assert sm.write_story(spec, "flashtap", priority="low") == WEAK
    assert sm.judge_story(SPEC, STORY, "flashtap") == GOOD_JUDGE
    issues = [{"where": "story", "severity": "blocker"}]
    assert sm.edit_story(SPEC, STORY, issues, ["narrative"], "flashtap", model="m") == PATCH
    write, judge, edit = service.jobs
    assert [(j["role"], j["params"]["preset"], j["app"]) for j in service.jobs] == [
        ("write-story", "story-write-v1", "flashtap"),
        ("judge-story", "story-judge-v5", "flashtap"),
        ("edit-story", "story-edit-v1", "flashtap"),
    ]
    assert write["priority"] == "low"
    assert write["params"]["context"] == SPEC  # the spec is the write context, without its hidden fields
    assert write["params"]["max_tokens"] == 3500
    assert "key" not in judge["params"]["context"]["questions"][0]  # the judge is blind to the keys
    assert edit["params"]["context"]["issues"] == issues
    assert edit["params"]["context"]["weakest"] == ["narrative"]
    assert edit["model"] == "m"  # the model the caller chose goes with the job
    assert write["model"] != "m"  # a call without a model gets the role's own


def test_a_failed_or_unusable_call_is_none_and_logged(service: FakeModels, caplog: pytest.LogCaptureFixture) -> None:
    service.fail("out of memory", role="write-story")
    with caplog.at_level(logging.WARNING):
        assert sm.write_story(SPEC, "x") is None
    assert "story-write-v1 call failed" in caplog.text
    service.results["write-story"] = {"text": "not json at all"}
    assert sm.write_story(SPEC, "x") is None
    service.results["write-story"] = {"text": '{"title": "From text"}'}  # no schema, so only the text came back
    assert sm.write_story(SPEC, "x") == {"title": "From text"}
    service.results["write-story"] = {"text": "{}", "json": {}}
    assert sm.write_story(SPEC, "x") is None  # an empty object is no draft and no judge reading
    service.results["write-story"] = {"text": "[1, 2]", "json": [1, 2]}
    assert sm.write_story(SPEC, "x") is None  # a list is not a story
    service.down = True
    assert sm.judge_story(SPEC, STORY, "x") is None


def test_run_story_writes_judges_and_edits(service: FakeModels) -> None:
    run = sm.run_story(SPEC, "flashtap", n=2)
    assert run is not None
    assert run.candidates[0].source == "draft"
    assert run.candidates[0].story == WEAK
    assert run.winner.story == STORY  # the edit removed the extra sentence
    assert [j["params"]["preset"] for j in service.jobs][:3] == ["story-write-v1", "story-judge-v5", "story-edit-v1"]


def test_run_story_without_a_draft_is_none(service: FakeModels) -> None:
    service.fail("no model", role="write-story")
    assert sm.run_story(SPEC, "flashtap") is None


def test_the_timeout_is_passed_to_the_wait(service: FakeModels, caplog: pytest.LogCaptureFixture) -> None:
    service.running_polls = 10_000  # the job never finishes within the caller's time
    with caplog.at_level(logging.WARNING):
        assert sm.write_story(SPEC, "x", timeout=0.2) is None
    assert "story-write-v1 call failed" in caplog.text


def test_run_story_with_a_failed_judge_or_edit_and_with_known_words(service: FakeModels) -> None:
    service.fail("out of memory", role="judge-story")  # the draft's judge call fails: unjudged, never a pass
    run = sm.run_story(SPEC, "flashtap", n=1, known={"pip", "found", "a", "red", "hat", "the", "jumped", "it", "was"})
    assert run is not None
    assert not run.candidates[0].passes
    assert run.candidates[0].judge is None
    assert run.candidates[0].computed["word_list"] is not None  # `known` reached the scoring
    service.fail("no edit", role="edit-story")
    run = sm.run_story(SPEC, "flashtap", n=2)
    assert run is not None
    assert [c.source for c in run.candidates] == ["draft", "edit"]
    assert run.candidates[1].round == 2  # the failed edit call cost round 1 and made no candidate
