"""The story store on real SQLite files and a real throwaway Postgres: runs kept whole, scores appended, rescored with no model call, the automatic pick."""

from __future__ import annotations

import copy
import os
from collections.abc import Iterator

import pytest
from sqlalchemy import MetaData

import strata_python.db as db
from strata_python.db import guard, testserver
from strata_python.db.scratch import scratch_database
from strata_python.db.testing import scratch_engine
from strata_python.stories import DEFAULT_SCORING, best_of_n
from strata_python.stories.store import StoredCandidate, StoryStore, story_tables
from strata_python.tasks import Conflict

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
        q(
            "q4",
            "sequence",
            "sequence",
            "In order.",
            ["Pip ran", "Pip hid", "Pip sat"],
            "Pip ran > Pip hid > Pip sat",
            [1, 2],
        ),
    ],
}
WEAK = dict(STORY, paragraphs=["Pip found a red hat. The hat jumped. It was a good day. Pip saw a bird."])
GOOD = {
    "answers": [
        {"id": x["id"], "choice": x["key"], "needs_inference": False}  # type: ignore[index]
        for x in STORY["questions"]  # type: ignore[attr-defined]
    ],
    "key_facts": [{"id": "f1", "stated": True}, {"id": "f2", "stated": True}],
    "reading_level": {"fits": True},
    "scores": {"vocabulary": 5, "brief_fidelity": 5, "narrative": 5, "distractors": 5, "listening_only": 5},
    "issues": [],
}
FLAWED = dict(GOOD, issues=[{"where": "story", "severity": "blocker", "type": "x"}])
POOR = dict(GOOD, scores=dict.fromkeys(GOOD["scores"], 1))  # type: ignore[attr-defined]
CUT = {"changes": [{"where": "story", "before": " Pip saw a bird.", "after": "", "because": "off brief"}]}


PG = os.environ.get("STRATA_TEST_PG") == "1" or (os.name != "nt" and os.geteuid() != 0 and testserver.available())
PG = PG or bool(os.environ.get(guard.TEST_ADMIN_URL))
BACKENDS = ["sqlite", pytest.param("postgres", marks=pytest.mark.skipif(not PG, reason="no throwaway Postgres"))]


@pytest.fixture(params=BACKENDS)
def store(request: pytest.FixtureRequest) -> Iterator[StoryStore]:
    meta = MetaData(naming_convention=db.NAMING_CONVENTION)
    tables = story_tables(meta)
    ticks = iter(range(1000, 100000))
    with scratch_database(request.param == "postgres") as url:
        engine = scratch_engine(url)
        meta.create_all(engine)
        try:
            yield StoryStore(engine, tables, clock=lambda: float(next(ticks)))
        finally:
            engine.dispose()


def run_one() -> object:
    return best_of_n(SPEC, WEAK, lambda s: GOOD if s == STORY else FLAWED, lambda s, i, w: CUT, n=3)


def test_a_story_is_created_once_and_a_retry_gets_the_first(store: StoryStore) -> None:
    s = store.create("s1", SPEC, band="reception")
    assert (s.status, s.band, s.chosen, s.auto) == ("draft", "reception", None, None)
    assert store.create("s1", copy.deepcopy(SPEC), band="reception") == s
    with pytest.raises(Conflict):
        store.create("s1", dict(SPEC, required_skills=[]))
    with pytest.raises(Conflict):
        store.create("s1", SPEC, band="year1")  # the same brief with another band is not a retry
    store.set_status("s1", "review")
    assert store.create("s1", SPEC, band="reception").status == "review"  # a retry after the status moved on
    with pytest.raises(ValueError, match="status"):
        store.create("s2", SPEC, status="nope")
    with pytest.raises(KeyError):
        store.get("missing")
    assert [x.id for x in store.find(status="review")] == ["s1"]
    assert store.find(band="year1") == []
    with pytest.raises(ValueError, match="status"):
        store.set_status("s1", "nope")


def test_a_run_is_kept_whole_with_parents_as_ids(store: StoryStore) -> None:
    store.create("s1", SPEC)
    result = best_of_n(SPEC, WEAK, lambda s: GOOD if s == STORY else FLAWED, lambda s, i, w: CUT, n=3)
    ids = store.save_run(
        "s1", result, n=3, cost=0.5, weights="v1", judge_role="judge-story", judge_preset="story-judge-v5"
    )
    cands = store.candidates("s1")
    assert [c.id for c in cands] == ids
    assert [c.source for c in cands] == [c.source for c in result.candidates]
    assert cands[0].parent is None
    assert cands[1].parent == ids[0]
    assert cands[1].patch == CUT
    assert cands[1].story == STORY
    sc = cands[1].score
    assert sc is not None
    assert sc.weights == "v1"
    assert sc.judge_role == "judge-story"
    assert sc.judge_preset == "story-judge-v5"
    assert sc.total == pytest.approx(result.candidates[1].total)
    assert sc.judge == GOOD
    assert store.get("s1").auto == ids[result.best]
    (run,) = store.runs("s1")
    assert (run.story_id, run.n, run.status, run.cost) == ("s1", 3, "done", 0.5)
    with pytest.raises(KeyError):
        store.save_run("nope", result, n=3)


def test_a_rejected_edit_is_kept_with_its_errors(store: StoryStore) -> None:
    store.create("s1", SPEC)
    bad = {"changes": [{"where": "story", "before": "zzz", "after": "x", "because": "b"}]}
    result = best_of_n(dict(SPEC, required_skills=["cause", "x"]), STORY, lambda s: None, lambda s, i, w: bad, n=5)
    store.save_run("s1", result, n=5)
    rejected = [c for c in store.candidates("s1") if c.source == "rejected"]
    assert rejected
    assert rejected[0].patch_errors
    assert store.eligible_best("s1") is None  # nothing was judged
    assert store.get("s1").auto is None  # the run's own best is unjudged, so it is not the pick
    # a rejected copy with a high judged total still never wins
    store.rejudge("s1", rejected[0].id, GOOD)
    mine = store.add_manual("s1", STORY, judge_reading=POOR)
    top = store.candidates("s1")
    assert top[[c.id for c in top].index(rejected[0].id)].score.total > top[-1].score.total  # type: ignore[union-attr]
    assert store.eligible_best("s1") == mine


def test_a_manual_story_is_scored_like_any_other_and_may_be_judged(store: StoryStore) -> None:
    store.create("s1", SPEC)
    first = store.add_manual("s1", STORY)
    second = store.add_manual("s1", STORY, judge_reading=GOOD, parent=first, weights="v1", judge_role="person")
    a, b = store.candidates("s1")
    assert (a.id, a.source, a.round, a.score and a.score.judged_ok) == (first, "manual", 0, False)
    assert (b.id, b.round, b.parent) == (second, 1, first)
    assert a.score is not None
    assert b.score is not None
    assert b.score.judged_ok
    assert b.score.total > a.score.total
    with pytest.raises(KeyError):
        store.add_manual("s1", STORY, parent=999)
    assert store.eligible_best("s1") == second


def test_rejudge_adds_a_score_and_keeps_the_old(store: StoryStore) -> None:
    store.create("s1", SPEC)
    cid = store.add_manual("s1", STORY)
    new = store.rejudge("s1", cid, GOOD, judge_role="judge-story")
    history = store.scores(cid)
    assert len(history) == 2
    assert history[0].judge is None
    assert history[1] == new
    assert new.judge_role == "judge-story"
    assert store.candidates("s1")[0].score == new
    with pytest.raises(KeyError):
        store.rejudge("s1", 999, GOOD)


def test_rescore_uses_the_stored_reading_and_new_weights(store: StoryStore) -> None:
    store.create("s1", SPEC)
    cid = store.add_manual("s1", STORY, judge_reading=GOOD, weights="v1", judge_role="judge-story")
    before = store.scores(cid)[0]
    heavy = copy.deepcopy(DEFAULT_SCORING)
    heavy["judged"]["narrative"] = 5.0
    (after,) = store.rescore("s1", cfg=heavy, weights="v2")
    assert after.weights == "v2"
    assert after.judge == GOOD  # the reading carried over: no model call
    assert after.judge_role == "judge-story"
    assert after.judged == before.judged
    assert after.total != before.total
    assert len(store.scores(cid)) == 2
    (same,) = store.rescore("s1", candidate=cid, weights="v3")
    assert same.total == pytest.approx(before.total)


def test_the_automatic_pick_needs_a_judge_and_prefers_every_key_fact(store: StoryStore) -> None:
    store.create("s1", SPEC)
    unjudged = store.add_manual("s1", STORY)  # first, and scoring higher than the judged ones below
    full = store.add_manual("s1", STORY, judge_reading=POOR)
    missing = dict(STORY, paragraphs=["Pip found a hat. It was a good day."])
    lacking = store.add_manual("s1", missing, judge_reading=dict(GOOD, key_facts=[]))
    scores = {c.id: c.score for c in store.candidates("s1")}
    assert scores[unjudged].total > scores[full].total  # type: ignore[union-attr]
    lacking_score = scores[lacking]
    assert lacking_score is not None
    assert (lacking_score.computed["key_facts"] or 0.0) < 1.0
    assert store.eligible_best("s1") == full
    assert store.refresh_auto("s1") == full
    assert store.get("s1").auto == full


def test_rescore_gives_every_candidate_the_same_known_words(store: StoryStore) -> None:
    store.create("s1", SPEC)
    ids = [store.add_manual("s1", STORY, judge_reading=GOOD) for _ in range(3)]
    scored = store.rescore("s1", known=iter(["pip", "hat", "red"]))
    assert [x.candidate for x in scored] == ids
    assert len({x.computed["word_list"] for x in scored}) == 1


def test_the_pick_falls_back_when_no_candidate_has_every_key_fact_and_ties_go_to_the_earlier(store: StoryStore) -> None:
    store.create("s1", SPEC)
    missing = dict(STORY, paragraphs=["Pip found a hat. It was a good day."])
    a = store.add_manual("s1", missing, judge_reading=GOOD)
    store.add_manual("s1", missing, judge_reading=GOOD)
    assert store.eligible_best("s1") == a


def test_a_person_chooses_and_the_choice_is_checked(store: StoryStore) -> None:
    store.create("s1", SPEC)
    store.create("s2", SPEC)
    mine = store.add_manual("s1", STORY)
    other = store.add_manual("s2", STORY)
    store.choose("s1", mine)
    assert store.get("s1").chosen == mine
    with pytest.raises(KeyError):
        store.choose("s1", other)
    store.choose("s1", None)
    assert store.get("s1").chosen is None
    assert store.get("s1").auto is None  # a choice never moves the machine's pick


def test_a_run_for_the_story_keeps_the_persons_choice(store: StoryStore) -> None:
    store.create("s1", SPEC)
    mine = store.add_manual("s1", STORY)
    store.choose("s1", mine)
    store.save_run("s1", run_one(), n=3)  # type: ignore[arg-type]
    s = store.get("s1")
    assert s.chosen == mine
    assert s.auto is not None


def test_rejudge_and_a_whole_story_rescore_repick_auto_but_one_candidate_does_not(store: StoryStore) -> None:
    store.create("s1", SPEC)
    a = store.add_manual("s1", STORY, judge_reading=POOR)
    b = store.add_manual("s1", STORY)
    store.refresh_auto("s1")
    assert store.get("s1").auto == a
    store.rejudge("s1", b, GOOD)
    assert store.get("s1").auto == b
    store.rejudge("s1", a, GOOD)  # now equal: the earlier wins
    assert store.get("s1").auto == a
    store.choose("s1", b)
    store.rescore("s1", candidate=b, weights="v2")
    assert store.get("s1").auto == a
    heavy = copy.deepcopy(DEFAULT_SCORING)
    store.rejudge("s1", a, POOR)
    store.rescore("s1", cfg=heavy, weights="v3")
    assert store.get("s1").auto == b


def test_a_missing_story_is_a_key_error_for_every_write(store: StoryStore) -> None:
    with pytest.raises(KeyError):
        store.rescore("nope")
    with pytest.raises(KeyError):
        store.rejudge("nope", 1, GOOD)
    with pytest.raises(KeyError):
        store.refresh_auto("nope")
    with pytest.raises(KeyError):
        store.add_manual("nope", STORY)
    with pytest.raises(KeyError):
        store.choose("nope", None)
    with pytest.raises(KeyError):
        store.set_status("nope", "review")
    with pytest.raises(KeyError):
        store.runs("nope")


def test_a_judged_manual_story_becomes_the_pick(store: StoryStore) -> None:
    store.create("s1", SPEC)
    a = store.add_manual("s1", STORY, judge_reading=POOR)
    assert store.get("s1").auto == a
    b = store.add_manual("s1", STORY, judge_reading=GOOD)
    assert store.get("s1").auto == b
    store.add_manual("s1", STORY)  # unjudged: never the pick
    assert store.get("s1").auto == b


def test_stories_page_by_cursor_with_their_best_score(store: StoryStore) -> None:
    for i in range(5):
        store.create(f"s{i}", SPEC, band="reception" if i % 2 == 0 else "year1")
    store.save_run("s0", run_one(), n=3, weights="v1")  # type: ignore[arg-type]
    rows, nxt = store.page(limit=2)
    assert [r.story.id for r in rows] == ["s0", "s1"]
    assert nxt is not None
    assert rows[0].candidates == 4
    assert rows[0].best is not None
    assert rows[1].candidates == 0
    assert rows[1].best is None
    rows, nxt = store.page(limit=2, after=nxt)
    assert [r.story.id for r in rows] == ["s2", "s3"]
    store.create("s5", SPEC)  # added while a person pages: neither repeated nor lost
    assert nxt is not None
    rows, nxt = store.page(limit=2, after=nxt)
    assert [r.story.id for r in rows] == ["s4", "s5"]
    assert nxt is None
    assert [r.story.id for r in store.page(band="year1")[0]] == ["s1", "s3"]
    with pytest.raises(ValueError, match="cursor"):
        store.page(after="nope|x")


def test_marks_are_one_per_target_and_cleared(store: StoryStore) -> None:
    store.create("s1", SPEC)
    store.set_mark("s1", "round:gap", "flag", "the gap word is too easy")
    store.set_mark("s1", "round:gap", "ok")
    store.set_mark("s1", "question:q1", "fix", "two answers fit")
    assert [(m.target, m.mark, m.note) for m in store.marks("s1")] == [
        ("round:gap", "ok", ""),
        ("question:q1", "fix", "two answers fit"),
    ]
    assert store.clear_mark("s1", "round:gap")
    assert not store.clear_mark("s1", "round:gap")
    with pytest.raises(ValueError, match="mark"):
        store.set_mark("s1", "round:gap", "great")
    with pytest.raises(ValueError, match="target"):
        store.set_mark("s1", " ", "ok")
    with pytest.raises(KeyError):
        store.set_mark("nope", "story", "ok")


def test_a_deleted_candidate_leaves_view_and_the_picks(store: StoryStore) -> None:
    store.create("s1", SPEC)
    ran = store.save_run("s1", run_one(), n=3, weights="v1")  # type: ignore[arg-type]
    assert ran is not None
    auto = store.get("s1").auto
    assert auto is not None
    store.choose("s1", auto)
    before = len(store.candidates("s1"))
    store.delete_candidate("s1", auto)
    now = store.get("s1")
    assert len(store.candidates("s1")) == before - 1
    assert now.chosen is None
    assert now.auto != auto  # re-picked from the rest
    with pytest.raises(KeyError):
        store.choose("s1", auto)
    with pytest.raises(KeyError):
        store.delete_candidate("s1", auto)  # already gone


def test_the_pick_compares_only_readings_of_the_newest_judge_preset(store: StoryStore) -> None:
    store.create("s1", SPEC)
    old = store.add_manual(
        "s1", STORY, judge_reading=GOOD, judge_preset="story-judge-v1"
    )  # a lenient old reading, high total
    new = store.add_manual("s1", STORY, judge_reading=POOR, judge_preset="story-judge-v5")
    totals = {c.id: c.score.total for c in store.candidates("s1") if c.score}
    assert totals[old] > totals[new]  # unlike readings: v1's total is higher, but it is not comparable with v5's
    assert store.eligible_best("s1") == new
    assert store.candidates("s1")[0].score.judge_preset == "story-judge-v1"  # type: ignore[union-attr]
    # re-judging the old one with v5 brings it back into the comparison
    store.rejudge("s1", old, GOOD, judge_preset="story-judge-v5")
    assert store.eligible_best("s1") == old


def test_readings_with_no_recorded_preset_compare_as_before(store: StoryStore) -> None:
    store.create("s1", SPEC)
    store.add_manual("s1", STORY, judge_reading=POOR)
    best = store.add_manual("s1", STORY, judge_reading=GOOD)
    assert store.eligible_best("s1") == best
    # a recorded preset outranks readings that record none
    other = store.add_manual("s1", STORY, judge_reading=POOR, judge_preset="story-judge-v5")
    assert store.eligible_best("s1") == other


def test_rejudge_all_reads_every_candidate_again_and_repicks(store: StoryStore) -> None:
    store.create("s1", SPEC)
    a = store.add_manual("s1", STORY, judge_reading=GOOD, judge_preset="story-judge-v1")
    b = store.add_manual("s1", STORY, judge_reading=POOR, judge_preset="story-judge-v1")
    seen: list[int] = []

    def judge(cand: StoredCandidate) -> dict[str, object]:
        seen.append(cand.id)
        return POOR if cand.id == a else GOOD

    scores = store.rejudge_all("s1", judge, judge_role="judge-story", judge_preset="story-judge-v5")
    assert seen == [a, b]
    assert len(scores) == 2
    assert all(s.judge_preset == "story-judge-v5" and s.judge_role == "judge-story" for s in scores)
    assert store.get("s1").auto == b
    # rescore keeps the stored reading's preset
    (kept, _) = store.rescore("s1", weights="v2")
    assert kept.judge_preset == "story-judge-v5"


def test_a_rescore_does_not_change_which_preset_is_newest(store: StoryStore) -> None:
    store.create("s1", SPEC)
    old = store.add_manual("s1", STORY, judge_reading=GOOD, judge_preset="story-judge-v1")
    new = store.add_manual("s1", STORY, judge_reading=POOR, judge_preset="story-judge-v5")
    store.rescore("s1", weights="v2")  # writes a row for the v5 candidate first, then (last) one that copies v1
    assert store.eligible_best("s1") == new
    assert store.get("s1").auto == new
    assert old != new


def test_rejudge_all_takes_a_one_shot_known_and_skips_a_candidate_deleted_meanwhile(store: StoryStore) -> None:
    store.create("s1", SPEC)
    a = store.add_manual("s1", STORY, judge_reading=GOOD)
    b = store.add_manual("s1", STORY, judge_reading=GOOD)
    c = store.add_manual("s1", STORY, judge_reading=GOOD)

    def judge(cand: StoredCandidate) -> dict[str, object]:
        if cand.id == a:
            store.delete_candidate("s1", b)  # another writer, during the slow judge calls
        return GOOD

    scores = store.rejudge_all("s1", judge, known=iter(["pip", "hat"]), judge_preset="story-judge-v5")
    assert [s.candidate for s in scores] == [a, c]
    assert scores[0].computed == scores[1].computed  # both saw the same word list
