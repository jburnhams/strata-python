"""The story review routes served by a real uvicorn on a loopback port (`live_app`), over a real SQLite database, a
real queue and real HTTP requests."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager
from typing import Any

import pytest
from fastapi import Depends, FastAPI, HTTPException, Request
from sqlalchemy import MetaData

import strata_python.db as db
from strata_python import web
from strata_python.db.scratch import scratch_database
from strata_python.db.testing import scratch_engine
from strata_python.stories import best_of_n
from strata_python.stories.store import StoryStore, story_tables
from strata_python.stories.web import EDIT_JOB, add_stories
from strata_python.tasks.queue import Queue, jobs_table

# the same fixtures as test_stories_store.py (test modules do not import each other)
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
CUT = {"changes": [{"where": "story", "before": " Pip saw a bird.", "after": "", "because": "off brief"}]}

Live = Callable[[FastAPI], AbstractContextManager[str]]


@pytest.fixture
def parts() -> Iterator[tuple[StoryStore, Queue]]:
    meta = MetaData(naming_convention=db.NAMING_CONVENTION)
    tables = story_tables(meta)
    jobs = jobs_table(meta)
    with scratch_database(False) as url:
        engine = scratch_engine(url)
        meta.create_all(engine)
        try:
            yield StoryStore(engine, tables), Queue(engine, jobs)
        finally:
            engine.dispose()


def call(base: str, method: str, path: str, body: Any = None, token: str | None = None) -> tuple[int, Any]:
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(base + path, data=data, method=method)
    req.add_header("content-type", "application/json")
    if token:
        req.add_header("authorization", token)
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.loads(r.read() or b"null")
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"null")


def login(request: Request) -> None:
    if request.headers.get("authorization") != "let-me-in":
        raise HTTPException(401, "sign in first")


def make_app(store: StoryStore, queue: Queue | None) -> FastAPI:
    app = FastAPI()
    web.add_error_handlers(app)
    add_stories(app, store=lambda: store, queue=None if queue is None else lambda: queue, dependencies=[Depends(login)])
    return app


def test_review_a_story_from_list_to_approval(live_app: Live, parts: tuple[StoryStore, Queue]) -> None:
    store, queue = parts
    for i in range(3):
        store.create(f"s{i}", SPEC, band="reception")
    run = best_of_n(SPEC, WEAK, lambda s: GOOD if s == STORY else FLAWED, lambda s, i, w: CUT, n=3)
    store.save_run("s0", run, n=3, weights="v1")
    with live_app(make_app(store, queue)) as base:
        t = "let-me-in"
        assert call(base, "GET", "/api/stories")[0] == 401  # the app's login guards every route
        code, page = call(base, "GET", "/api/stories?limit=2", token=t)
        assert code == 200
        assert [x["id"] for x in page["items"]] == ["s0", "s1"]
        assert page["items"][0]["candidates"] == 4
        assert page["items"][0]["best"] is not None
        assert page["items"][1]["best"] is None
        code, rest = call(base, "GET", f"/api/stories?after={page['next']}", token=t)
        assert [x["id"] for x in rest["items"]] == ["s2"]
        assert call(base, "GET", "/api/stories?status=bogus", token=t)[0] == 400

        code, one = call(base, "GET", "/api/stories/s0", token=t)
        assert code == 200
        assert one["spec"] == SPEC
        cands = one["candidate_list"]
        assert cands[0]["round"] == 0
        assert cands[0]["judged"] is True
        assert call(base, "GET", "/api/stories/nope", token=t)[0] == 404

        pick = cands[0]["id"]
        _, chosen = call(base, "POST", "/api/stories/s0/choose", {"candidate": pick}, t)
        assert chosen["chosen"] == pick
        assert call(base, "POST", "/api/stories/s0/choose", {"candidate": 9999}, t)[0] == 404

        edited = dict(STORY, title="A better hat")
        code, added = call(base, "POST", "/api/stories/s0/candidates", {"story": edited, "parent": pick}, t)
        assert code == 200
        mine = added["candidate_list"][-1]
        assert (mine["source"], mine["parent"], mine["story"]["title"]) == ("manual", pick, "A better hat")
        assert mine["total"] is not None

        _, marked = call(base, "PUT", "/api/stories/s0/marks/round:gap", {"mark": "flag", "note": "easy"}, t)
        assert [(m["target"], m["mark"]) for m in marked["marks"]] == [("round:gap", "flag")]
        assert call(base, "PUT", "/api/stories/s0/marks/round:gap", {"mark": "great"}, t)[0] == 400
        _, cleared = call(base, "DELETE", "/api/stories/s0/marks/round:gap", token=t)
        assert cleared["marks"] == []

        _, gone = call(base, "DELETE", f"/api/stories/s0/candidates/{mine['id']}", token=t)
        assert mine["id"] not in [c["id"] for c in gone["candidate_list"]]

        code, job = call(base, "POST", "/api/stories/s0/edits", {"notes": "make the hat bluer"}, t)
        assert code == 200
        assert job["kind"] == EDIT_JOB
        assert job["domain"] == "story:s0"
        queued = queue.get(int(job["id"]))
        assert queued is not None
        assert queued.options == {"story": "s0", "candidate": pick, "notes": "make the hat bluer"}
        assert call(base, "POST", "/api/stories/nope/edits", {"notes": "x"}, t)[0] == 404

        _, done = call(base, "POST", "/api/stories/s0/status", {"status": "approved"}, t)
        assert done["status"] == "approved"
        assert call(base, "POST", "/api/stories/s0/status", {"status": "bogus"}, t)[0] == 400
        assert [x["id"] for x in call(base, "GET", "/api/stories?status=approved", token=t)[1]["items"]] == ["s0"]


def test_the_edit_route_is_left_out_without_a_queue_and_the_schema_builds(parts: tuple[StoryStore, Queue]) -> None:
    store, queue = parts
    paths = make_app(store, None).openapi()["paths"]
    assert "/api/stories/{story}/edits" not in paths
    full = make_app(store, queue).openapi()["paths"]
    assert "/api/stories/{story}/edits" in full
    assert "delete" in full["/api/stories/{story}/candidates/{candidate}"]
