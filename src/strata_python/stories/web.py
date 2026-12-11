"""The story review routes, the same in every app, so one review screen in strata-react serves them all. Needs the db
extra and the web extras.

    add_stories(app, store=lambda: STORIES_STORE, queue=lambda: QUEUE, dependencies=[Depends(login)])

    GET    /api/stories?status=&band=&after=&limit=     Page[StorySummary]: level, status, the best score, candidate count
    GET    /api/stories/{id}                            StoryDetail: the brief, every candidate with its latest score, marks
    POST   /api/stories/{id}/choose                     body {candidate}: a person's pick (null clears it)
    POST   /api/stories/{id}/candidates                 body {story, parent?}: a person's edit, scored, as a new candidate
    POST   /api/stories/{id}/edits                      body {candidate?, notes}: queue a model edit (job kind `EDIT_JOB`)
    POST   /api/stories/{id}/status                     body {status}
    PUT    /api/stories/{id}/marks/{target}             body {mark, note}: review mark on a round, question or the story
    DELETE /api/stories/{id}/marks/{target}
    DELETE /api/stories/{id}/candidates/{candidate}     take a candidate out of view (soft)

Why it is shaped so: the same style as `tasks.web.add_jobs` and `workflow.web.add_workflow` (a router, lazily opened
store, `contracts.ApiModel` answers, a `Page` with a cursor). Who may call is the app's: pass `dependencies` (a
login check) and they guard every route. A missing story or candidate is a KeyError (404) and a bad status or mark a
ValueError (400) through `web.add_error_handlers`. The edit route only queues the job (`options`: story, candidate,
notes); the handler that runs the `edit-story` role is the app's, since which weights and known words apply is too.
`add_stories(..., queue=None)` leaves the route out."""

from __future__ import annotations

import datetime
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Annotated, Any

from fastapi import APIRouter, FastAPI, Query
from fastapi.params import Depends
from pydantic import BaseModel

from strata_python.contracts import ApiModel, Page, Task, utc
from strata_python.stories.store import STATUSES, Mark, StoredCandidate, StoredStory, StoryRow, StoryStore

if TYPE_CHECKING:
    from strata_python.tasks.queue import Queue

__all__ = [
    "EDIT_JOB",
    "CandidateOut",
    "MarkOut",
    "StoryDetail",
    "StorySummary",
    "add_stories",
]

EDIT_JOB = "stories.edit"
Json = dict[str, Any]


class MarkOut(ApiModel):
    target: str
    mark: str
    note: str
    at: datetime.datetime


class CandidateOut(ApiModel):
    """One candidate: the story, where it came from and its latest score (None while unscored)."""

    id: int
    run: int | None
    round: int
    parent: int | None
    source: str
    story: Json
    patch: Json | None
    patch_errors: list[str]
    at: datetime.datetime
    total: float | None
    judged: bool
    parts: dict[str, float]
    issues: list[Json]


class StorySummary(ApiModel):
    id: str
    band: str
    status: str
    chosen: int | None
    auto: int | None
    candidates: int
    best: float | None  # the total of the candidate in force: the person's pick, else the machine's
    updated: datetime.datetime


class StoryDetail(StorySummary):
    spec: Json
    candidate_list: list[CandidateOut]
    marks: list[MarkOut]


class Choice(BaseModel):
    candidate: int | None = None


class NewCandidate(BaseModel):
    story: Json
    parent: int | None = None


class EditRequest(BaseModel):
    candidate: int | None = None
    notes: str = ""


class StatusChange(BaseModel):
    status: str


class MarkBody(BaseModel):
    mark: str
    note: str = ""


def _time(at: float) -> datetime.datetime:
    t = utc(at)
    assert t is not None  # noqa: S101 - a stored time is never None
    return t


def _summary(st: StoredStory, candidates: int, best: float | None) -> StorySummary:
    return StorySummary(
        id=st.id, band=st.band, status=st.status, chosen=st.chosen, auto=st.auto, candidates=candidates, best=best,
        updated=_time(st.updated),
    )  # fmt: skip


def _row(r: StoryRow) -> StorySummary:
    return _summary(r.story, r.candidates, r.best)


def _candidate(c: StoredCandidate) -> CandidateOut:
    s = c.score
    return CandidateOut(
        id=c.id, run=c.run, round=c.round, parent=c.parent, source=c.source, story=c.story, patch=c.patch,
        patch_errors=c.patch_errors, at=_time(c.at), total=None if s is None else s.total,
        judged=s is not None and s.judged_ok, parts={} if s is None else s.parts, issues=[] if s is None else s.issues,
    )  # fmt: skip


def _mark(m: Mark) -> MarkOut:
    return MarkOut(target=m.target, mark=m.mark, note=m.note, at=_time(m.at))


def add_stories(
    app: FastAPI,
    *,
    store: Callable[[], StoryStore],
    queue: Callable[[], Queue] | None = None,
    dependencies: Sequence[Depends] | None = None,
    cfg: Callable[[], dict[str, Any] | None] | None = None,
    known: Callable[[str], Sequence[str] | None] | None = None,
    weights: str = "",
    prefix: str = "/api/stories",
) -> APIRouter:
    """Add the routes (above) to `app`; the router. `store` is a function so a database opened lazily works. A
    person's edit is scored like any candidate: `cfg()` gives the scoring weights (default `DEFAULT_SCORING`),
    `known(story_id)` the words the reader knows, `weights` the name the score is filed under."""
    r = APIRouter(prefix=prefix, tags=["stories"], dependencies=list(dependencies or ()))

    def detail(sid: str) -> StoryDetail:
        s = store()
        st = s.get(sid)
        cands = s.candidates(sid)
        force = st.chosen if st.chosen is not None else st.auto
        best = next((c.score.total for c in cands if c.id == force and c.score), None)
        base = _summary(st, len(cands), best)
        return StoryDetail(
            **base.model_dump(), spec=st.spec, candidate_list=[_candidate(c) for c in cands],
            marks=[_mark(m) for m in s.marks(sid)],
        )  # fmt: skip

    @r.get("", response_model=Page[StorySummary])
    def list_stories(  # pyright: ignore[reportUnusedFunction]
        status: str | None = None,
        band: str | None = None,
        after: str | None = None,
        limit: Annotated[int, Query(ge=1, le=200)] = 50,
    ) -> Page[StorySummary]:
        if status is not None and status not in STATUSES:
            raise ValueError(f"status is one of {', '.join(STATUSES)}")
        rows, nxt = store().page(status=status, band=band, after=after, limit=limit)
        return Page[StorySummary](items=[_row(x) for x in rows], next=nxt)

    @r.get("/{story}")
    def get_story(story: str) -> StoryDetail:  # pyright: ignore[reportUnusedFunction]
        return detail(story)

    @r.post("/{story}/choose")
    def choose(story: str, body: Choice) -> StoryDetail:  # pyright: ignore[reportUnusedFunction]
        store().choose(story, body.candidate)
        return detail(story)

    @r.post("/{story}/candidates")
    def add_candidate(story: str, body: NewCandidate) -> StoryDetail:  # pyright: ignore[reportUnusedFunction]
        store().add_manual(
            story, body.story, parent=body.parent, known=None if known is None else known(story),
            cfg=None if cfg is None else cfg(), weights=weights,
        )  # fmt: skip
        return detail(story)

    @r.post("/{story}/status")
    def set_status(story: str, body: StatusChange) -> StoryDetail:  # pyright: ignore[reportUnusedFunction]
        store().set_status(story, body.status)
        return detail(story)

    @r.put("/{story}/marks/{target}")
    def put_mark(story: str, target: str, body: MarkBody) -> StoryDetail:  # pyright: ignore[reportUnusedFunction]
        store().set_mark(story, target, body.mark, body.note)
        return detail(story)

    @r.delete("/{story}/marks/{target}")
    def delete_mark(story: str, target: str) -> StoryDetail:  # pyright: ignore[reportUnusedFunction]
        store().clear_mark(story, target)
        return detail(story)

    @r.delete("/{story}/candidates/{candidate}")
    def delete_candidate(story: str, candidate: int) -> StoryDetail:  # pyright: ignore[reportUnusedFunction]
        store().delete_candidate(story, candidate)
        return detail(story)

    if queue is not None:

        @r.post("/{story}/edits")
        def request_edit(story: str, body: EditRequest) -> Task:  # pyright: ignore[reportUnusedFunction]
            st = store().get(story)  # 404 for a story the app does not have
            cand = body.candidate if body.candidate is not None else (st.chosen or st.auto)
            q = queue()
            jid = q.enqueue(
                EDIT_JOB, {"story": story, "candidate": cand, "notes": body.notes}, domain=f"story:{story}",
                dedupe=True,
            )  # fmt: skip
            job = q.get(jid)
            assert job is not None  # noqa: S101 - just enqueued
            return job.to_task()

    app.include_router(r)
    return r
