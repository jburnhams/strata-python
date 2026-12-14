"""A reading of a story's structure held to the text: the checks that pass and fail, the round kinds it can feed, the
`Story` it makes for `stories.rounds`, and the `describe-story` call end to end against the stand-in service."""

from typing import Any

import pytest

from strata_python.clients import models as sm
from strata_python.stories import (
    StoryError,
    describe_context,
    structure_checks,
    structure_score,
    structure_sentences,
    structure_story,
    structure_supports,
    support,
)
from strata_python.testing import FakeModels

STORY: dict[str, Any] = {
    "title": "The Wet Hen",
    "paragraphs": [
        "Hen had two eggs. She sat in the rain.",
        "Hen was cold because the rain was wet. So she went in the barn.",
    ],
}

READING: dict[str, Any] = {
    "entities": [
        {"id": "hen", "kind": "character", "name": "Hen", "plural": None},
        {"id": "egg", "kind": "object", "name": "egg", "plural": "eggs"},
        {"id": "barn", "kind": "place", "name": "barn", "plural": None},
        {"id": "rain", "kind": "object", "name": "rain", "plural": None},
    ],
    "events": [
        {
            "id": "e1",
            "action": "had",
            "sentence": "s1",
            "actor": "hen",
            "object": "egg",
            "place": None,
            "caption": None,
        },
        {"id": "e2", "action": "sat", "sentence": "s2", "actor": "hen", "object": None, "place": None, "caption": None},
        {
            "id": "e3",
            "action": "was cold",
            "sentence": "s3",
            "actor": "hen",
            "object": None,
            "place": None,
            "caption": None,
        },
        {
            "id": "e4",
            "action": "went",
            "sentence": "s4",
            "actor": "hen",
            "object": None,
            "place": "barn",
            "caption": None,
        },
    ],
    "facts": [{"id": "f1", "kind": "count", "text": "two eggs", "must_say": ["two eggs"], "evidence": ["s1"]}],
    "quantities": [{"id": "n1", "kind": "count", "entity": "egg", "value": 2, "of": None, "sentence": "s1"}],
    "relations": [
        {"id": "r1", "kind": "cause", "a": "e2", "b": "e3", "detail": None},
        {"id": "r2", "kind": "feeling", "a": "hen", "b": "e3", "detail": "cold"},
        {"id": "r3", "kind": "position", "a": "hen", "b": "rain", "detail": "in"},
        {"id": "r4", "kind": "fix", "a": "e3", "b": "e4", "detail": None},
        {"id": "r5", "kind": "change", "a": "hen", "b": "e3", "detail": "wet>cold"},
    ],
    "seeds": [{"fact": "f1", "wrong": ["three eggs", "one egg"]}],
}


def test_the_program_numbers_the_sentences_across_paragraphs() -> None:
    assert [s["id"] for s in structure_sentences(STORY)] == ["s1", "s2", "s3", "s4"]
    assert describe_context(STORY) == {"title": "The Wet Hen", "sentences": structure_sentences(STORY)}


def test_a_reading_that_matches_the_text_passes_every_check() -> None:
    checks, problems = structure_checks(STORY, READING)
    assert problems == []
    assert checks
    assert all(ok for _, ok in checks)
    assert structure_score(STORY, READING) == 1.0


def test_each_way_a_reading_can_disagree_with_the_text_is_named() -> None:
    bad = {
        "entities": [*READING["entities"], {"id": "cow", "kind": "character", "name": "cow", "plural": None}],
        "events": [
            {"id": "e1", "action": "x", "sentence": "s4", "actor": "hen"},
            {"id": "e2", "action": "y", "sentence": "s1", "actor": "ghost"},
            {"id": "e3", "action": "z", "sentence": "s9"},
        ],
        "facts": [{"id": "f1", "kind": "detail", "text": "t", "must_say": ["a moon"], "evidence": ["s7"]}],
        "quantities": [{"id": "n1", "kind": "count", "entity": "egg", "value": 5, "sentence": "s1"}],
        "relations": [
            {"id": "r1", "kind": "cause", "a": "e1", "b": "e2"},
            {"id": "r2", "kind": "feeling", "a": "hen", "b": "e1", "detail": "joyful"},
            {"id": "r3", "kind": "position", "a": "hen", "b": "nowhere", "detail": "under"},
            {"id": "r4", "kind": "fix", "a": "e1", "b": "e1"},
            {"id": "r5", "kind": "fix", "a": "e1", "b": "e2"},
            {"id": "r6", "kind": "fix", "a": "e4", "b": "e1"},
            {"id": "r7", "kind": "change", "a": "ghost", "b": "e1", "detail": "cold"},
            {"id": "r8", "kind": "change", "a": "hen", "b": "e1", "detail": "dry>soaked"},
        ],
        "seeds": [{"fact": "f1", "wrong": ["t"]}, {"fact": "nope", "wrong": ["a", "b"]}],
    }
    _, problems = structure_checks(STORY, bad)
    text = "\n".join(problems)
    for part in (
        "'cow' is not in the story",
        "goes back in the story",
        "'ghost' is not an entity",
        "is in no sentence",
        "must-say 'a moon'",
        "evidence 's7'",
        "does not say the number 5",
        "not a later sentence saying",
        "'joyful' is not a word",
        "links things that are not entities",
        "'under' is not a word",
        "links things that are not two different events",
        "which is not an earlier event",
        "needs an entity and an event",
        "is not 'before>after', two different words",
        "is not two words of the story",
        "two different answers",
        "no fact 'nope'",
    ):
        assert part in text, part
    assert 0 < structure_score(STORY, bad) < 1


def test_quantity_and_seed_edge_cases() -> None:
    def problems_of(**change: Any) -> str:
        reading = {**READING, **change}
        return "\n".join(structure_checks(STORY, reading)[1])

    assert "'ghost' is not an entity" in problems_of(
        quantities=[{"id": "n1", "kind": "count", "entity": "egg", "value": 2, "of": "ghost", "sentence": "s1"}]
    )
    assert "in no sentence 's99'" in problems_of(
        quantities=[{"id": "n1", "kind": "count", "entity": "egg", "value": 2, "sentence": "s99"}]
    )
    digits = {**STORY, "paragraphs": ["Hen had 2 eggs."]}
    two = {
        **READING,
        "events": [],
        "quantities": [{"id": "n", "kind": "count", "entity": "egg", "value": 2.0, "sentence": "s1"}],
    }
    assert not [p for p in structure_checks(digits, two)[1] if p.startswith("count")]  # 2.0 is the 2 the text says
    assert "two different answers" in problems_of(
        seeds=[{"fact": "f1", "wrong": ["two eggs", "one egg"]}]
    )  # the fact itself


def test_an_empty_or_malformed_reading_scores_nothing_and_never_raises() -> None:
    assert structure_score(STORY, None) == 0.0
    assert structure_score(STORY, {}) == 0.0
    junk: dict[str, Any] = {
        "entities": "no",
        "events": [{"id": ["x"], "sentence": {"a": 1}}, 4],
        "facts": [{"id": "f", "evidence": "s1", "must_say": "x"}],
        "relations": [{"kind": "cause", "a": ["e"], "b": 1}],
    }
    structure_checks(STORY, junk)
    assert structure_supports(junk) == dict.fromkeys(structure_supports({}), False)


def test_the_round_kinds_a_reading_can_feed() -> None:
    assert structure_supports(READING) == {
        "order": True,
        "scene": True,
        "feelings": True,
        "cause": True,
        "maths": True,
        "retell": True,
    }
    assert not structure_supports({**READING, "relations": [], "quantities": []})["cause"]
    assert not structure_supports({**READING, "events": READING["events"][:2]})["order"]


def test_a_reading_with_the_text_is_a_story_the_rounds_can_use() -> None:
    story = structure_story(STORY, READING, id="wet-hen", level="first words")
    assert [s.id for s in story.sentences] == ["s1", "s2", "s3", "s4"]
    assert [s.paragraph for s in story.sentences] == ["p1", "p1", "p2", "p2"]
    assert story.entities[0].name == "Hen"
    assert support(story)["cause"]
    assert support(story)["order"]
    hooked = structure_story(
        STORY, {**READING, "hooks": [{"id": "h1", "subject": "maths", "skills": ["maths.add"]}]}, id="h"
    )
    assert [(h.id, h.skills) for h in hooked.hooks] == [("h1", ("maths.add",))]
    with pytest.raises(StoryError):
        structure_story(STORY, {"events": [{"id": "e1", "action": "x", "sentence": "s99"}]}, id="bad")
    with pytest.raises(StoryError):
        structure_story(STORY, {"entities": "no"}, id="bad")


def test_describe_story_sends_the_numbered_sentences_and_returns_the_reading(fake_models: FakeModels) -> None:
    fake_models.results["describe-story"] = {"text": "", "json": READING}
    assert sm.describe_story(STORY, "flashtap", priority="low") == READING
    [job] = fake_models.jobs
    assert (job["role"], job["params"]["preset"], job["app"], job["priority"]) == (
        "describe-story",
        "story-structure-v2",
        "flashtap",
        "low",
    )
    assert job["params"]["max_tokens"] == 6000
    assert job["params"]["context"] == describe_context(STORY)
    assert "questions" not in job["params"]["context"]  # a reading never sees the questions or their keys
