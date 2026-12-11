"""stories: the checks, the score and its gate, patch validation and the best-of-N loop, on a tiny spec. The model calls are the
caller's, so the loop is run with plain functions that stand for the judge and editor; nothing here is mocked from this package."""

import pytest

from strata_python import stories

SPEC = {
    "key_facts": [
        {"id": "f1", "text": "The hat is red.", "must_say": ["red"]},
        {"id": "f2", "text": "The hat jumps.", "must_say": ["jump"]},
    ],
    "limits": {"max_words_per_sentence": 7, "max_sentences": 9, "max_paragraphs": 3, "max_words_per_choice": 4},
    "required_skills": ["cause"],
}


def q(
    id: str, kind: str, skill: str, prompt: str, choices: list[str], key: str, evidence: list[int]
) -> dict[str, object]:
    return {
        "id": id,
        "kind": kind,
        "skill": skill,
        "prompt": prompt,
        "choices": choices,
        "key": key,
        "evidence": evidence,
    }


STORY = {
    "title": "The Hat",
    "paragraphs": ["Pip found a red hat. The hat jumped. It was a good day."],
    "questions": [
        q("q1", "detail", "detail", "What colour was the hat?", ["red", "blue"], "red", [1]),
        q("q2", "gap", "missing-word", "The hat blank.", ["jumped", "sat"], "jumped", [2]),
        q("q3", "order", "order", "Which first?", ["Pip ran", "Pip hid"], "Pip ran", [1, 2]),
        q("q4", "sequence", "sequence", "In order.", ["Pip ran", "Pip hid"], "Pip ran > Pip hid", [1, 2]),
    ],
}


def test_text_helpers():
    assert stories.sentences(["A b. C d!", "E."]) == ["A b.", "C d!", "E."]
    assert stories.numbered(["A b. C d!", "E."]) == ["[1] A b. [2] C d!", "[3] E."]
    assert stories.norm("  Pip, found It! ") == "pip found it"
    assert stories.same_answer("sequence", "A > B.", "a>b")
    assert stories.same_answer("detail", "Red.", "red")
    assert not stories.same_answer("detail", "red", "blue")


def test_sounds_alike_by_spelling():
    assert stories.sounds_alike("a hat", "a cat")
    assert stories.sounds_alike("red", "bed")
    assert not stories.sounds_alike("red", "blue")
    assert not stories.sounds_alike("hat", "hat")
    assert not stories.sounds_alike("", "x")


def test_word_score_is_left_out_without_a_list():
    assert stories.word_score(SPEC, STORY, None) == (None, [])
    score, unk = stories.word_score(SPEC, STORY, {"pip", "found", "a", "hat", "the", "it", "was", "good", "day"})
    assert score is not None
    assert 0 < score < 1
    assert "pip" not in unk
    assert stories.stem_ok("jumped", {"jump"})
    assert stories.stem_ok("hopping", {"hop"})
    assert stories.stem_ok("flies", {"fly"})
    assert not stories.stem_ok("zebra", {"jump"})


def test_code_checks_find_each_kind_of_problem():
    assert stories.code_checks(SPEC, STORY) == []
    bad = dict(
        STORY,
        paragraphs=["Pip found a hat that was on a long walk to see the nice cookie. It was nice."],
        questions=[
            q("q1", "detail", "detail", "x", ["a hat", "a cat", "The big long worded choice here"], "nope", [1]),
            q("q2", "sequence", "sequence", "x", ["a", "b"], "a > c", [1]),
            q("q3", "detail", "detail", "x", ["a bat", "It sat."], "a bat", [1]),
        ],
    )
    text = " | ".join(m for _w, m in stories.code_checks(SPEC, bad))
    for needle in (
        "key fact f1",
        "sentence 1 has",
        "choice too long",
        "key is not among",
        "not an ordering",
        "sound alike",
        "not alike in form",
        "American form: cookie",
    ):
        assert needle in text


def test_limits_on_sentence_and_paragraph_counts():
    spec = dict(SPEC, limits={"max_sentences": 1, "max_paragraphs": 1})
    text = " ".join(
        m
        for _w, m in stories.code_checks(
            spec, dict(STORY, paragraphs=["Pip found a red hat. The hat jumped.", "Again."])
        )
    )
    assert "3 sentences" in text
    assert "too many paragraphs" in text


def test_computed_scores_and_the_gate():
    comp = stories.computed_scores(SPEC, STORY)
    assert comp["key_facts"] == 1.0
    assert comp["word_list"] is None
    assert comp["british"] == 1.0
    assert (comp["skills"] or 0) < 1.0  # no cause question, as the spec requires
    total, parts = stories.composite(comp, None)
    assert 0.5 < total <= 1
    assert "word_list" not in parts
    comp2 = stories.computed_scores(SPEC, dict(STORY, paragraphs=["Pip found a hat."]))
    assert comp2["key_facts"] == 0.0
    assert stories.composite(comp2, None)[0] < total - 0.2
    assert stories.composite({}, None)[0] == 0.0
    assert stories.computed_scores(SPEC, STORY, {"pip"})["word_list"] is not None


JUDGE = {
    "answers": [
        {"id": "q1", "choice": "Red", "sentence": 1, "needs_inference": False},
        {"id": "q2", "choice": "sat", "sentence": 2, "needs_inference": True},
    ],
    "key_facts": [{"id": "f1", "stated": True, "sentence": 1}, {"id": "f2", "stated": False, "sentence": None}],
    "reading_level": {"estimate": "Reception", "fits": True},
    "scores": {
        "answerable": 5,
        "distractors": 3,
        "vocabulary": 5,
        "brevity": 4,
        "listening_only": 5,
        "brief_fidelity": 4,
        "narrative": 3,
        "subject_hook": None,
    },
    "issues": [],
}


def test_judged_scores_and_the_full_composite():
    js = stories.judged_scores(STORY, JUDGE)
    assert js["blind_answers"] == pytest.approx(0.25)
    assert js["evidence_stated"] == pytest.approx(0.25)
    assert js["distractor_quality"] == pytest.approx(0.5)
    assert js["subject_hook"] is None
    assert js["reading_level"] == pytest.approx(1.0)
    assert all(v is None for v in stories.judged_scores(STORY, None).values())
    total, parts = stories.composite(stories.computed_scores(SPEC, STORY), js)
    assert 0 < total < 1
    assert "subject_hook" not in parts
    assert "blind_answers" in parts


def test_weakest_names_the_categories_losing_most():
    comp = {"key_facts": 0.0, "length": 1.0, "word_list": None, "skills": 0.5, "distractor_form": 1.0, "british": 1.0}
    assert stories.weakest(comp, {"narrative": 0.0, "blind_answers": 1.0}, k=2) == ["key_facts", "narrative"]
    assert stories.weakest(comp, None, k=5) == ["key_facts", "skills"]


def test_apply_patch_and_its_validation():
    ok = {"changes": [{"where": "story", "before": "It was a good day.", "after": "It was fun.", "because": "shorter"}]}
    new, errs = stories.apply_patch(SPEC, STORY, ok)
    assert errs == []
    assert "It was fun." in new["paragraphs"][0]
    assert "good day" in STORY["paragraphs"][0]
    cases = {
        "not found exactly once": {"where": "story", "before": "nope", "after": "x", "because": "b"},
        "empty before or reason": {"where": "story", "before": "The hat", "after": "x", "because": ""},
        "adds new content": {
            "where": "story",
            "before": "The hat jumped.",
            "after": "The hat jumped. Then Pip ran to the big green hill.",
            "because": "b",
        },
        "removed without a reviewer issue": {
            "where": "story",
            "before": "It was a good day.",
            "after": "",
            "because": "b",
        },
        "bad where": {"where": "q9.prompt", "before": "a", "after": "b", "because": "b"},
        "not present": {"where": "q1.choices", "before": "green", "after": "x", "because": "b"},
        "key fact f1": {"where": "story", "before": "red ", "after": "", "because": "b"},
        "American form": {"where": "story", "before": "good day", "after": "cookie day", "because": "b"},
        "before not found exactly once": {"where": "q2.prompt", "before": "zzz", "after": "x", "because": "b"},
    }
    for needle, ch in cases.items():
        _n, errs = stories.apply_patch(SPEC, STORY, {"changes": [ch]})
        assert any(needle in e for e in errs), (needle, errs)
    named = {"changes": [{"where": "story", "before": " It was a good day.", "after": "", "because": "b"}]}
    assert stories.apply_patch(SPEC, STORY, named, issues=[{"where": "story"}])[1] == []
    both = {
        "changes": [
            {"where": "q1.choices", "before": "red", "after": "scarlet", "because": "b"},
            {"where": "q1.key", "before": "red", "after": "scarlet", "because": "b"},
        ]
    }
    new, errs = stories.apply_patch(SPEC, STORY, both)
    assert errs == []
    assert new["questions"][0]["key"] == "scarlet"
    seq = {
        "changes": [
            {"where": "q4.choices", "before": "Pip hid", "after": "Pip hopped", "because": "b"},
            {"where": "q2.prompt", "before": "The hat", "after": "The red hat", "because": "b"},
        ],
        "evidence_updates": [{"id": "q2", "evidence": [2]}],
    }
    new, errs = stories.apply_patch(SPEC, STORY, seq)
    assert errs == []
    assert "Pip hopped" in new["questions"][3]["key"]


def test_evidence_follows_a_split_sentence_and_loss_is_an_error():
    split = {
        "changes": [
            {
                "where": "story",
                "before": "It was a good day.",
                "after": "It was good. It was a day.",
                "because": "split",
            }
        ]
    }
    new, errs = stories.apply_patch(SPEC, STORY, split)
    assert errs == []
    assert new["questions"][0]["evidence"] == [1]
    lost = {
        "changes": [
            {
                "where": "story",
                "before": "Pip found a red hat.",
                "after": "Pip got it. It was red.",
                "because": "reword",
            }
        ]
    }
    assert any("evidence lost" in e for e in stories.apply_patch(SPEC, STORY, lost)[1])


def test_what_models_see_hides_keys_and_private_fields():
    ctx = stories.blind_context(dict(SPEC, _hidden=1), STORY)
    assert "_hidden" not in ctx["spec"]
    assert all("key" not in x and "evidence" not in x for x in ctx["questions"])
    assert ctx["story"] == ["[1] Pip found a red hat. [2] The hat jumped. [3] It was a good day."]
    e = stories.edit_context(SPEC, STORY, [{"where": "q1"}], ["narrative"])
    assert e["issues"] == [{"where": "q1"}]
    assert e["weakest"] == ["narrative"]
    assert "weakest" not in stories.edit_context(SPEC, STORY, [])


def test_blockers_are_the_judges_blockers_plus_code_problems():
    judge = {"issues": [{"where": "q1", "severity": "blocker"}, {"where": "q2", "severity": "minor"}]}
    out = stories.blockers(judge, [("story", "too long")])
    assert [i["where"] for i in out] == ["q1", "story"]
    assert out[1]["type"] == "code-check"
    assert stories.blockers(None, []) == []


GOOD_JUDGE = {
    "answers": [
        {
            "id": q["id"],
            "choice": q["key"].split(" > ")[0] if q["kind"] != "sequence" else q["key"],
            "needs_inference": False,
        }
        for q in STORY["questions"]
    ],
    "key_facts": [{"id": "f1", "stated": True}, {"id": "f2", "stated": True}],
    "reading_level": {"fits": True},
    "scores": {"vocabulary": 5, "brief_fidelity": 5, "narrative": 5, "distractors": 5, "listening_only": 5},
    "issues": [],
}


def test_best_of_n_keeps_every_candidate_and_picks_the_best():
    weak = dict(STORY, paragraphs=["Pip found a red hat. The hat jumped. It was a good day. Pip saw a bird."])
    seen: list[list[str]] = []

    def judge(s: dict[str, object]) -> dict[str, object]:
        return (
            GOOD_JUDGE
            if s == STORY
            else dict(
                GOOD_JUDGE,
                scores=dict(GOOD_JUDGE["scores"], narrative=1),
                issues=[{"where": "story", "severity": "blocker", "type": "x"}],
            )
        )

    def edit(s: dict[str, object], issues: list[dict[str, object]], weakest: list[str]) -> dict[str, object]:
        seen.append(weakest)
        return {"changes": [{"where": "story", "before": " Pip saw a bird.", "after": "", "because": "off brief"}]}

    run = stories.best_of_n(SPEC, weak, judge, edit, n=3)
    assert run.candidates[0].source == "draft"
    assert run.candidates[0].parent is None
    assert not run.candidates[0].passes
    assert run.winner.story == STORY
    assert run.winner.parent == 0
    assert run.winner.round == 1
    assert run.winner.passes
    assert run.winner.total >= run.candidates[0].total
    assert run.winner.patch is not None
    assert len(run.candidates) == 2  # stops: passing and high
    assert seen
    assert isinstance(seen[0], list)


def test_best_of_n_stops_when_edits_fail_and_keeps_the_draft():
    bad_patch = {"changes": [{"where": "story", "before": "zzz", "after": "x", "because": "b"}]}
    spec = dict(
        SPEC, required_skills=["cause", "inference", "x"]
    )  # a low computed total, so the loop does not stop on a good score
    run = stories.best_of_n(spec, STORY, lambda s: None, lambda s, i, w: bad_patch, n=5)
    assert run.best == 0
    assert len(run.candidates) == 3  # the draft, then two rejected patches
    assert run.candidates[1].source == "rejected"
    assert run.candidates[1].patch_errors
    assert run.candidates[1].story == STORY
    none = stories.best_of_n(spec, STORY, lambda s: None, lambda s, i, w: None, n=5)
    assert none.best == 0
    assert len(none.candidates) == 1


def test_a_manual_change_is_scored_like_any_candidate():
    c = stories.score_candidate(SPEC, STORY, GOOD_JUDGE, round=2, parent=1, source="manual")
    assert c.source == "manual"
    assert c.passes
    assert (
        c.total
        > stories.score_candidate(SPEC, dict(STORY, paragraphs=["Pip found a hat."]), None, round=3, parent=1).total
    )
