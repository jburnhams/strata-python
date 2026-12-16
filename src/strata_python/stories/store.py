"""Stories and their candidates, kept: every draft, edit and manual story with every scoring of it. Needs the db extra.

    # models.py: part of the app's models, so its migrations create them
    from strata_python.stories.store import story_tables
    STORIES = story_tables(Base.metadata)

    store = StoryStore(engine, STORIES)
    store.create("s1", spec, band="reception")
    store.save_run("s1", best_of_n(spec, draft, judge, edit), n=3, cost=0.04, weights="v1")
    store.add_manual("s1", story, judge_reading=reading)       # scored like any other candidate
    store.rescore("s1", cfg=new_weights, weights="v2")         # from the stored readings, no model call
    store.choose("s1", store.eligible_best("s1"))

Why it is shaped so (issue #200, Flashtap's story workflow):
- A candidate is immutable (its story, patch, parent and round never change) and a score is append-only: a judge
  reading is expensive and a change of weights is cheap, so a re-judge or a rescore adds a row and the history of
  "what did this story score under which weights" stays. Only the story row moves (status, the chosen candidate, the
  automatic pick).
- `rescore` reads the stored judge reading back and runs the same pure scoring (`checks.score_candidate`), so no model
  call is made and the numbers cannot drift from what a fresh run would give.
- `eligible_best` is the automatic pick: only judged candidates (an unjudged one has no reading, never a pass), no
  `rejected` copies (they repeat their parent), and when any candidate has every key fact only those compete, so a
  story missing a fact never wins on a high total. A tie goes to the earlier candidate. A person's `choose` is
  separate and wins: `story.chosen` is the person's, `story.auto` the machine's.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from sqlalchemy import (
    Column,
    Float,
    Index,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    delete,
    func,
    insert,
    select,
    update,
)
from sqlalchemy.engine import Connection, Engine, Row
from sqlalchemy.exc import IntegrityError

from strata_python.stories.checks import BestOfN, Candidate, Json, Source, score_candidate
from strata_python.tasks import Conflict

STATUSES = ("draft", "review", "approved", "retired")
MARKS = ("ok", "flag", "fix")


@dataclass(frozen=True)
class Tables:
    stories: Table
    candidates: Table
    scores: Table
    runs: Table
    marks: Table


def story_tables(metadata: MetaData, prefix: str = "story") -> Tables:
    stories = Table(
        f"{prefix}_stories",
        metadata,
        Column("id", String(120), primary_key=True),
        Column("spec", Text, nullable=False),  # the brief as JSON
        Column("band", String(60), nullable=False, default=""),
        Column("status", String(20), nullable=False, default="draft"),
        Column("chosen", Integer, nullable=True),  # a person's pick (candidate id)
        Column("auto", Integer, nullable=True),  # the best run's pick (candidate id)
        Column("at", Float, nullable=False),
        Column("updated", Float, nullable=False),
        Index(f"ix_{prefix}_stories_status", "status", "band"),
    )
    candidates = Table(
        f"{prefix}_candidates",
        metadata,
        Column("id", Integer, primary_key=True, autoincrement=True),
        Column("story", String(120), nullable=False),
        Column("run", Integer, nullable=True),
        Column("round", Integer, nullable=False),
        Column("parent", Integer, nullable=True),  # candidate id
        Column("source", String(20), nullable=False),
        Column("data", Text, nullable=False),  # the story as JSON
        Column("patch", Text, nullable=True),
        Column("patch_errors", Text, nullable=False, default="[]"),
        Column("at", Float, nullable=False),
        Column("deleted", Float, nullable=True),  # when a person removed it from view (soft: its scores stay)
        Index(f"ix_{prefix}_candidates_story", "story", "round"),
    )
    scores = Table(
        f"{prefix}_scores",
        metadata,
        Column("id", Integer, primary_key=True, autoincrement=True),
        Column("candidate", Integer, nullable=False),
        Column("weights", String(60), nullable=False, default=""),  # which scoring config made it
        Column("judge", Text, nullable=True),  # the reading, None when unjudged
        Column("judge_role", String(200), nullable=False, default=""),  # who judged: a role/preset
        # the judge preset that made the reading (`story-judge-v5`): readings of different presets are not comparable, so the
        # automatic pick only sets a reading beside readings of the same one. NULL on rows from before this column and when unknown.
        Column("judge_preset", String(200), nullable=True),
        Column("computed", Text, nullable=False),
        Column("judged", Text, nullable=False),
        Column("total", Float, nullable=False),
        Column("parts", Text, nullable=False),
        Column("issues", Text, nullable=False),
        Column("at", Float, nullable=False),
        Index(f"ix_{prefix}_scores_candidate", "candidate", "id"),
    )
    runs = Table(
        f"{prefix}_runs",
        metadata,
        Column("id", Integer, primary_key=True, autoincrement=True),
        Column("story", String(120), nullable=False),
        Column("n", Integer, nullable=False),
        Column("status", String(20), nullable=False, default="done"),
        Column("cost", Float, nullable=False, default=0.0),
        Column("at", Float, nullable=False),
        Index(f"ix_{prefix}_runs_story", "story"),
    )
    marks = Table(
        f"{prefix}_marks",
        metadata,
        Column("story", String(120), primary_key=True),
        Column("target", String(120), primary_key=True),  # what was reviewed: "round:gap", "question:q1", "story"
        Column("mark", String(20), nullable=False),
        Column("note", Text, nullable=False, default=""),
        Column("at", Float, nullable=False),
    )
    return Tables(stories, candidates, scores, runs, marks)


@dataclass(frozen=True)
class StoredScore:
    id: int
    candidate: int
    weights: str
    judge: Json | None
    judge_role: str
    judge_preset: str | None
    computed: dict[str, float | None]
    judged: dict[str, float | None]
    total: float
    parts: dict[str, float]
    issues: list[Json]
    at: float

    @property
    def judged_ok(self) -> bool:
        return self.judge is not None


@dataclass(frozen=True)
class StoredCandidate:
    id: int
    story_id: str
    run: int | None
    round: int
    parent: int | None
    source: Source
    story: Json
    patch: Json | None
    patch_errors: list[str]
    at: float
    score: StoredScore | None  # the latest


@dataclass(frozen=True)
class StoredRun:
    id: int
    story_id: str
    n: int
    status: str
    cost: float
    at: float


@dataclass(frozen=True)
class StoredStory:
    id: str
    spec: Json
    band: str
    status: str
    chosen: int | None
    auto: int | None
    at: float
    updated: float


@dataclass(frozen=True)
class Mark:
    """A person's review mark on a part of a story (a round kind, a question, the whole): `mark` is one of `MARKS`."""

    story: str
    target: str
    mark: str
    note: str
    at: float


@dataclass(frozen=True)
class StoryRow:
    """One line of a story list: the story row, its candidate count and the total of the candidate in force (the
    person's `chosen`, else `auto`), None when that is not scored."""

    story: StoredStory
    candidates: int
    best: float | None


def _dumps(v: object) -> str:
    return json.dumps(v, sort_keys=True, ensure_ascii=False)


def _first(key: Sequence[Any] | None) -> int:
    """The new row's integer id (an insert on these tables always has one)."""
    if not key:
        raise RuntimeError("insert returned no primary key")
    return int(key[0])


def _score(r: Row[Any]) -> StoredScore:
    return StoredScore(
        int(r.id),
        int(r.candidate),
        str(r.weights),
        None if r.judge is None else json.loads(r.judge),
        str(r.judge_role),
        None if r.judge_preset is None else str(r.judge_preset),
        json.loads(r.computed),
        json.loads(r.judged),
        float(r.total),
        json.loads(r.parts),
        json.loads(r.issues),
        float(r.at),
    )


class StoryStore:
    def __init__(self, engine: Engine, tables: Tables, *, clock: Callable[[], float] | None = None) -> None:
        self.engine = engine
        self.t = tables
        self._clock = clock  # a test's clock; the wall clock otherwise

    def _time(self) -> float:
        return time.time() if self._clock is None else self._clock()

    # ---- stories ------------------------------------------------------------------------------------------------------------------------
    def create(self, id: str, spec: Json, *, band: str = "", status: str = "draft") -> StoredStory:
        """Add a story with its brief. A retry with the same brief returns the stored row; another brief is a `Conflict`."""
        if status not in STATUSES:
            raise ValueError(f"status is one of {', '.join(STATUSES)}")
        now = self._time()
        try:
            with self.engine.begin() as c:
                c.execute(
                    insert(self.t.stories).values(
                        id=id, spec=_dumps(spec), band=band, status=status, at=now, updated=now
                    )
                )
        except IntegrityError:
            have = self.get(id)
            # the status moves on (`set_status`), so a retry after it must still get the row: only brief and band identify
            if (have.spec, have.band) != (json.loads(_dumps(spec)), band):
                raise Conflict(f"story {id!r} exists with a different brief or band") from None
            return have
        return self.get(id)

    def get(self, id: str) -> StoredStory:
        with self.engine.connect() as c:
            return self._story(c, id)

    def _story(self, c: Connection, id: str) -> StoredStory:
        r = c.execute(select(self.t.stories).where(self.t.stories.c.id == id)).first()
        if r is None:
            raise KeyError(f"no story {id!r}")
        return StoredStory(
            str(r.id), json.loads(r.spec), str(r.band), str(r.status), r.chosen, r.auto, float(r.at), float(r.updated)
        )

    def set_status(self, id: str, status: str) -> None:
        if status not in STATUSES:
            raise ValueError(f"status is one of {', '.join(STATUSES)}")
        with self.engine.begin() as c:
            self._story(c, id)
            c.execute(
                update(self.t.stories).where(self.t.stories.c.id == id).values(status=status, updated=self._time())
            )

    def find(self, *, status: str | None = None, band: str | None = None) -> list[StoredStory]:
        q = select(self.t.stories.c.id).order_by(self.t.stories.c.at, self.t.stories.c.id)
        if status is not None:
            q = q.where(self.t.stories.c.status == status)
        if band is not None:
            q = q.where(self.t.stories.c.band == band)
        with self.engine.connect() as c:
            return [self._story(c, str(i)) for i in c.execute(q).scalars()]

    def page(
        self, *, status: str | None = None, band: str | None = None, after: str | None = None, limit: int = 50
    ) -> tuple[list[StoryRow], str | None]:
        """A page of stories in the order they were made, a cursor (`after`, the `next` of the last page) so rows added
        meanwhile neither repeat nor vanish. Returns the rows and the next cursor (None on the last page)."""
        t = self.t.stories
        q = select(t.c.id, t.c.at).order_by(t.c.at, t.c.id).limit(limit + 1)
        if status is not None:
            q = q.where(t.c.status == status)
        if band is not None:
            q = q.where(t.c.band == band)
        if after is not None:
            try:
                at, _, sid = after.partition("|")
                q = q.where((t.c.at > float(at)) | ((t.c.at == float(at)) & (t.c.id > sid)))
            except ValueError:
                raise ValueError("after is not a cursor this list gave") from None
        with self.engine.connect() as c:
            got = c.execute(q).all()
            more = len(got) > limit
            rows: list[StoryRow] = []
            for r in got[:limit]:
                st = self._story(c, str(r.id))
                cands = self._candidates(c, st.id)
                force = st.chosen if st.chosen is not None else st.auto
                best = next((x.score.total for x in cands if x.id == force and x.score), None)
                rows.append(StoryRow(st, len(cands), best))
        last = got[limit - 1] if more else None
        return rows, None if last is None else f"{float(last.at)!r}|{last.id}"

    # ---- review marks -------------------------------------------------------------------------------------------------------------------
    def set_mark(self, story: str, target: str, mark: str, note: str = "") -> Mark:
        """Mark `target` of the story (one mark per target; a second replaces the first)."""
        if mark not in MARKS:
            raise ValueError(f"a mark is one of {', '.join(MARKS)}")
        if not target.strip():
            raise ValueError("a mark needs a target")
        t = self.t.marks
        now = self._time()
        with self.engine.begin() as c:
            self._hold(c, story)
            c.execute(delete(t).where(t.c.story == story, t.c.target == target))
            c.execute(insert(t).values(story=story, target=target, mark=mark, note=note, at=now))
        return Mark(story, target, mark, note, now)

    def clear_mark(self, story: str, target: str) -> bool:
        with self.engine.begin() as c:
            self._hold(c, story)
            t = self.t.marks
            return bool(c.execute(delete(t).where(t.c.story == story, t.c.target == target)).rowcount)

    def marks(self, story: str) -> list[Mark]:
        t = self.t.marks
        with self.engine.connect() as c:
            self._story(c, story)
            rows = c.execute(select(t).where(t.c.story == story).order_by(t.c.at, t.c.target)).all()
        return [Mark(str(r.story), str(r.target), str(r.mark), str(r.note), float(r.at)) for r in rows]

    # ---- candidates and scores ----------------------------------------------------------------------------------------------------------
    def _add_candidate(
        self,
        c: Connection,
        story: str,
        cand: Candidate,
        *,
        run: int | None,
        parent: int | None,
        weights: str,
        judge_role: str,
        judge_preset: str | None,
        now: float,
    ) -> int:
        key = c.execute(
            insert(self.t.candidates).values(
                story=story,
                run=run,
                round=cand.round,
                parent=parent,
                source=cand.source,
                data=_dumps(cand.story),
                patch=None if cand.patch is None else _dumps(cand.patch),
                patch_errors=_dumps(cand.patch_errors),
                at=now,
            )
        ).inserted_primary_key
        cid = _first(key)
        self._add_score(c, cid, cand, weights=weights, judge_role=judge_role, judge_preset=judge_preset, now=now)
        return cid

    def _add_score(
        self,
        c: Connection,
        candidate: int,
        cand: Candidate,
        *,
        weights: str,
        judge_role: str,
        judge_preset: str | None,
        now: float,
    ) -> None:
        c.execute(
            insert(self.t.scores).values(
                candidate=candidate,
                weights=weights,
                judge=None if cand.judge is None else _dumps(cand.judge),
                judge_role=judge_role,
                judge_preset=judge_preset,
                computed=_dumps(cand.computed),
                judged=_dumps(cand.judged),
                total=cand.total,
                parts=_dumps(cand.parts),
                issues=_dumps(cand.issues),
                at=now,
            )
        )

    def save_run(
        self,
        story: str,
        result: BestOfN,
        *,
        n: int,
        cost: float = 0.0,
        weights: str = "",
        judge_role: str = "",
        judge_preset: str | None = None,
        status: str = "done",
    ) -> list[int]:
        """Keep a `best_of_n` result: every candidate (rejected edits too) with its first score, and the story's `auto` re-picked.
        Returns the candidate ids in the result's order; `parent` indexes are turned into ids."""
        now = self._time()
        with self.engine.begin() as c:
            self._hold(c, story)
            run = _first(
                c.execute(
                    insert(self.t.runs).values(story=story, n=n, status=status, cost=cost, at=now)
                ).inserted_primary_key
            )
            ids: list[int] = []
            for cand in result.candidates:
                parent = None if cand.parent is None else ids[cand.parent]
                ids.append(
                    self._add_candidate(
                        c,
                        story,
                        cand,
                        run=run,
                        parent=parent,
                        weights=weights,
                        judge_role=judge_role,
                        judge_preset=judge_preset,
                        now=now,
                    )
                )
            # the story's pick is the eligible best across everything kept, not the run's own `best` (which may be unjudged)
            c.execute(
                update(self.t.stories)
                .where(self.t.stories.c.id == story)
                .values(auto=self._eligible(c, story), updated=now)
            )
        return ids

    def add_manual(
        self,
        story: str,
        text: Json,
        *,
        judge_reading: Json | None = None,
        parent: int | None = None,
        known: Iterable[str] | None = None,
        cfg: Mapping[str, Any] | None = None,
        weights: str = "",
        judge_role: str = "",
        judge_preset: str | None = None,
    ) -> int:
        """Add a person's story as a candidate, scored like any other (`source="manual"`): the code half always, the judged half when a reading is given."""
        now = self._time()
        with self.engine.begin() as c:
            self._hold(c, story)  # round numbers are read below: one writer at a time
            row = self._story(c, story)
            depth = (
                c.execute(
                    select(self.t.candidates.c.round)
                    .where(self.t.candidates.c.story == story)
                    .order_by(self.t.candidates.c.round.desc())
                )
                .scalars()
                .first()
            )
            if parent is not None:
                self._candidate_row(c, story, parent)
            cand = score_candidate(
                row.spec,
                text,
                judge_reading,
                round=0 if depth is None else int(depth) + 1,
                parent=None,
                known=known,
                cfg=cfg,
                source="manual",
            )
            cid = self._add_candidate(
                c,
                story,
                cand,
                run=None,
                parent=parent,
                weights=weights,
                judge_role=judge_role,
                judge_preset=judge_preset,
                now=now,
            )
            self._repick(c, story)  # a judged manual story may now be the best
            return cid

    def _candidate_row(self, c: Connection, story: str, id: int) -> Row[Any]:
        r = c.execute(select(self.t.candidates).where(self.t.candidates.c.id == id)).first()
        if r is None or r.story != story or r.deleted is not None:
            raise KeyError(f"story {story!r} has no candidate {id}")
        return r

    def rejudge(
        self,
        story: str,
        candidate: int,
        judge_reading: Json | None,
        *,
        known: Iterable[str] | None = None,
        cfg: Mapping[str, Any] | None = None,
        weights: str = "",
        judge_role: str = "",
        judge_preset: str | None = None,
    ) -> StoredScore:
        """Add a new score for a candidate from a fresh judge reading; the earlier scores stay. `auto` is re-picked.
        Pass the `judge_preset` that made the reading: the pick compares only readings of the newest preset."""
        with self.engine.begin() as c:  # the score and the re-pick land together or not at all
            self._hold(c, story)
            score = self._rescore(
                c, story, candidate, judge_reading, True, known, cfg, weights, judge_role, judge_preset
            )
            self._repick(c, story)
        return score

    def rejudge_all(
        self,
        story: str,
        judge: Callable[[StoredCandidate], Json | None],
        *,
        known: Iterable[str] | None = None,
        cfg: Mapping[str, Any] | None = None,
        weights: str = "",
        judge_role: str = "",
        judge_preset: str | None = None,
    ) -> list[StoredScore]:
        """Read every candidate of the story again with `judge` (given the stored candidate, it returns the reading, None for
        unjudged), after a judge preset changes: the automatic pick only compares readings of one preset, so a story re-judged
        piecemeal has candidates that sit out until each is read. The readings are all made first (a model call must not hold a
        database transaction open), then every score and the one re-pick land together. A rejected copy is skipped (it is never
        picked). Returns the new scores in candidate order."""
        words = None if known is None else list(known)  # an iterator would be spent by the first candidate
        readings = {x.id: judge(x) for x in self.candidates(story) if x.source != "rejected"}
        out: list[StoredScore] = []
        with self.engine.begin() as c:
            self._hold(c, story)
            # the readings were made outside the lock: a candidate deleted meanwhile is skipped, not allowed to discard the rest
            for cand in self._candidates(c, story):
                if cand.id in readings:
                    out.append(
                        self._rescore(
                            c, story, cand.id, readings[cand.id], True, words, cfg, weights, judge_role, judge_preset
                        )
                    )
            self._repick(c, story)
        return out

    def rescore(
        self,
        story: str,
        *,
        cfg: Mapping[str, Any] | None = None,
        weights: str = "",
        known: Iterable[str] | None = None,
        candidate: int | None = None,
    ) -> list[StoredScore]:
        """Score again under other weights from each candidate's stored reading: no model call. Every candidate of the story (then `auto` is re-picked), or just `candidate` (`auto` is left: totals under
        different weights are not comparable, so rescore the whole story after changing weights)."""
        words = None if known is None else list(known)  # an iterator would be spent by the first candidate
        with self.engine.begin() as c:
            self._hold(c, story)
            ids = [candidate] if candidate is not None else [x.id for x in self._candidates(c, story)]
            out = [self._rescore(c, story, i, None, False, words, cfg, weights, None, None) for i in ids]
            if candidate is None:
                self._repick(c, story)  # new weights move every total, so the pick may change
        return out

    def _rescore(
        self,
        c: Connection,
        story: str,
        candidate: int,
        reading: Json | None,
        fresh: bool,
        known: Iterable[str] | None,
        cfg: Mapping[str, Any] | None,
        weights: str,
        judge_role: str | None,
        judge_preset: str | None,
    ) -> StoredScore:
        now = self._time()
        spec = self._story(c, story).spec
        row = self._candidate_row(c, story, candidate)
        last = self._latest(c, candidate)
        judge = reading if fresh else (None if last is None else last.judge)
        role = judge_role if judge_role is not None else ("" if last is None else last.judge_role)
        cand = score_candidate(
            spec,
            json.loads(row.data),
            judge,
            round=int(row.round),
            parent=None,
            known=known,
            cfg=cfg,
            source=row.source,
        )
        # a fresh reading is the new preset's (None when the caller does not say); rescoring keeps the stored reading, so its preset
        preset = judge_preset if fresh else (None if last is None else last.judge_preset)
        self._add_score(c, candidate, cand, weights=weights, judge_role=role, judge_preset=preset, now=now)
        latest = self._latest(c, candidate)
        if latest is None:
            raise RuntimeError("the score just added is missing")
        return latest

    def _latest(self, c: Connection, candidate: int) -> StoredScore | None:
        r = c.execute(
            select(self.t.scores)
            .where(self.t.scores.c.candidate == candidate)
            .order_by(self.t.scores.c.id.desc())
            .limit(1)
        ).first()
        return None if r is None else _score(r)

    def scores(self, candidate: int) -> list[StoredScore]:
        """Every scoring of a candidate, oldest first."""
        with self.engine.connect() as c:
            return [
                _score(r)
                for r in c.execute(
                    select(self.t.scores).where(self.t.scores.c.candidate == candidate).order_by(self.t.scores.c.id)
                )
            ]

    def candidates(self, story: str) -> list[StoredCandidate]:
        """The story's candidates in the order they were made, each with its latest score."""
        with self.engine.connect() as c:
            return self._candidates(c, story)

    def _candidates(self, c: Connection, story: str) -> list[StoredCandidate]:
        rows = c.execute(
            select(self.t.candidates)
            .where(self.t.candidates.c.story == story, self.t.candidates.c.deleted.is_(None))
            .order_by(self.t.candidates.c.id)
        ).all()
        return [
            StoredCandidate(
                int(r.id),
                str(r.story),
                r.run,
                int(r.round),
                r.parent,
                r.source,
                json.loads(r.data),
                None if r.patch is None else json.loads(r.patch),
                json.loads(r.patch_errors),
                float(r.at),
                self._latest(c, int(r.id)),
            )
            for r in rows
        ]

    def delete_candidate(self, story: str, candidate: int) -> None:
        """Take a candidate out of view (soft: it and its scores stay in the table). A person's pick of it is cleared
        and `auto` is re-picked from the rest. KeyError when it is not this story's (or already gone)."""
        with self.engine.begin() as c:
            self._hold(c, story)
            self._candidate_row(c, story, candidate)
            c.execute(update(self.t.candidates).where(self.t.candidates.c.id == candidate).values(deleted=self._time()))
            t = self.t.stories
            c.execute(update(t).where(t.c.id == story, t.c.chosen == candidate).values(chosen=None))
            self._repick(c, story)

    def runs(self, story: str) -> list[StoredRun]:
        """The story's `best_of_n` runs, in the order they were saved."""
        t = self.t.runs
        with self.engine.connect() as c:
            self._story(c, story)
            rows = c.execute(select(t).where(t.c.story == story).order_by(t.c.id)).all()
        return [StoredRun(int(r.id), str(r.story), int(r.n), str(r.status), float(r.cost), float(r.at)) for r in rows]

    # ---- picking ------------------------------------------------------------------------------------------------------------------------
    def eligible_best(self, story: str) -> int | None:
        """The automatic pick under the latest scores: judged candidates only, never a `rejected` copy, and only those with every key fact
        when any has them; the highest total, the earlier on a tie. None when nothing is judged. Totals from different judge presets
        are not comparable, so when any judged candidate records its preset only those read by the newest one (the preset that
        first appears latest in the story's scores, so a rescore, which copies a reading's preset, never changes it) compete; one read by an older preset, or by none recorded, sits out until it is judged again
        (`rejudge`, `rejudge_all`)."""
        with self.engine.connect() as c:
            return self._eligible(c, story)

    def _eligible(self, c: Connection, story: str) -> int | None:
        pool = [x for x in self._candidates(c, story) if x.score and x.score.judged_ok and x.source != "rejected"]
        rows = [(x.id, x.score) for x in pool if x.score is not None]
        newest = self._newest_preset(c, story)
        if newest is not None and any(r[1].judge_preset == newest for r in rows):
            rows = [r for r in rows if r[1].judge_preset == newest]
        whole = [r for r in rows if r[1].computed.get("key_facts", 1.0) in (None, 1.0)]
        best: tuple[int, StoredScore] | None = None
        for r in whole or rows:
            if best is None or r[1].total > best[1].total:
                best = r
        return None if best is None else best[0]

    def _newest_preset(self, c: Connection, story: str) -> str | None:
        """The judge preset that came into use last in this story: the one whose first score row has the highest id. A rescore copies
        a reading's preset, so it never introduces one; only a fresh reading by a new preset moves this."""
        sc, ca = self.t.scores, self.t.candidates
        first = (
            select(sc.c.judge_preset, func.min(sc.c.id).label("first"))
            .join(ca, ca.c.id == sc.c.candidate)
            .where(ca.c.story == story, ca.c.deleted.is_(None), sc.c.judge_preset.is_not(None), sc.c.judge.is_not(None))
            .group_by(sc.c.judge_preset)
            .order_by(func.min(sc.c.id).desc())
            .limit(1)
        )
        r = c.execute(first).first()
        return None if r is None else str(r.judge_preset)

    def refresh_auto(self, story: str) -> int | None:
        """Set the story's `auto` to `eligible_best` (after a rescore or a rejudge) and return it."""
        with self.engine.begin() as c:
            self._hold(c, story)
            return self._repick(c, story)

    def _hold(self, c: Connection, story: str) -> None:
        """Lock the story row until this transaction ends (KeyError when there is none), so two writers that re-pick `auto`
        run one after the other and the second sees the first's scores. An UPDATE that changes nothing: a row lock on
        Postgres, the write lock on SQLite, which has no SELECT FOR UPDATE (as `recommend.store` does)."""
        t = self.t.stories
        if not c.execute(update(t).where(t.c.id == story).values(id=t.c.id)).rowcount:
            raise KeyError(f"no story {story!r}")

    def _repick(self, c: Connection, story: str) -> int | None:
        pick = self._eligible(c, story)
        c.execute(update(self.t.stories).where(self.t.stories.c.id == story).values(auto=pick, updated=self._time()))
        return pick

    def choose(self, story: str, candidate: int | None) -> None:
        """A person's pick (None clears it); the candidate must be this story's."""
        with self.engine.begin() as c:
            self._story(c, story)
            if candidate is not None:
                self._candidate_row(c, story, candidate)
            c.execute(
                update(self.t.stories)
                .where(self.t.stories.c.id == story)
                .values(chosen=candidate, updated=self._time())
            )
