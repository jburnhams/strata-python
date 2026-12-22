"""Captured speech and ink: kept, rated by a grown-up, never auto-scored. Needs the db extra (`strata-python[db]`).

    # models.py: part of the app's models, so its migrations create them
    from strata_python.captures.store import capture_tables
    CAPTURES = capture_tables(Base.metadata)

    store = CaptureStore(engine, CAPTURES, data_dir / "captures")
    store.put("c1", learner="l1", task="say-hello", kind="speech", data=wav, keep_days=30)
    store.rate("c1", rater="grown-up", score=2, note="clear")
    store.add_verdict("c1", source="strata-models:transcribe", verdict={"text": "hello", "wer": 0.0})

Why it is shaped so (Flashtap, 2026-12-08: "capture-only speech and ink"):
- A child's voice and handwriting are personal data, so the bytes live in files under `root` (never in git, never in a
  table) with a row to index them, and every capture can go: `delete` removes the file and keeps a tombstone row (who,
  what task, when it went, no content) so a retried upload does not bring it back; `delete_learner` and `purge_expired`
  (a `keep_days` set at `put`) are the retention rules.
- Nothing here scores a capture. A rating is a grown-up's (`score` is theirs to define, `rater` says who); a model's
  verdict (strata-models' judge roles, later) is stored beside it as JSON, with its `source`, and never replaces a
  rating: several of either may exist and the app decides which counts.
- A retried upload (the outbox sends a write until it is answered) lands once: `put` is keyed on the client's id and
  compares a content hash, so the same bytes are a duplicate (the stored row comes back) and other bytes are a
  `Conflict` (409). Checks happen before anything is written.
- A file is checked for what it claims to be (a WAV has a RIFF header; ink is a JSON list of strokes, each a list of
  `[x, y, t]` points, or a whole `strata.ink` recording, `ink_recording`) and for a size limit, so a client cannot park arbitrary files here. A capture's file name is its
  id, which must be a safe name, so no path the client sends reaches the file system.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

from sqlalchemy import Column, Float, Index, Integer, MetaData, String, Table, Text, insert, select, update
from sqlalchemy.engine import Engine, Row
from sqlalchemy.exc import IntegrityError

from strata_python.ink_recording import InkRecording
from strata_python.tasks import Conflict

Kind = Literal["speech", "ink"]
KINDS: tuple[Kind, ...] = ("speech", "ink")
DAY = 86400.0
SAFE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,119}")
EXT = {"speech": "wav", "ink": "json"}


@dataclass(frozen=True)
class Tables:
    captures: Table
    ratings: Table
    verdicts: Table


def capture_tables(metadata: MetaData, prefix: str = "capture") -> Tables:
    captures = Table(
        f"{prefix}_captures",
        metadata,
        Column("id", String(120), primary_key=True),  # the client's id
        Column("learner", String(200), nullable=False),
        Column("task", String(200), nullable=False),
        Column("kind", String(20), nullable=False),
        Column("sha256", String(64), nullable=False),
        Column("size", Integer, nullable=False),
        Column("at", Float, nullable=False),
        Column("expires", Float, nullable=True),
        Column("deleted", Float, nullable=True),  # set when the file went: a tombstone, no content
        Index(f"ix_{prefix}_captures_learner", "learner", "at"),
        Index(f"ix_{prefix}_captures_task", "task"),
    )
    ratings = Table(
        f"{prefix}_ratings",
        metadata,
        Column("id", Integer, primary_key=True, autoincrement=True),
        Column("capture", String(120), nullable=False),
        Column("rater", String(200), nullable=False),
        Column("score", Integer, nullable=False),
        Column("note", Text, nullable=False, default=""),
        Column("at", Float, nullable=False),
        Index(f"ix_{prefix}_ratings_capture", "capture"),
    )
    verdicts = Table(
        f"{prefix}_verdicts",
        metadata,
        Column("id", Integer, primary_key=True, autoincrement=True),
        Column("capture", String(120), nullable=False),
        Column("source", String(200), nullable=False),  # "strata-models:transcribe", a rubric name, ...
        Column("data", Text, nullable=False),  # the verdict as JSON
        Column("at", Float, nullable=False),
        Index(f"ix_{prefix}_verdicts_capture", "capture"),
    )
    return Tables(captures, ratings, verdicts)


@dataclass(frozen=True)
class Capture:
    id: str
    learner: str
    task: str
    kind: Kind
    size: int
    at: float
    expires: float | None
    deleted: float | None


@dataclass(frozen=True)
class Rating:
    capture: str
    rater: str
    score: int
    note: str
    at: float


@dataclass(frozen=True)
class Verdict:
    capture: str
    source: str
    data: Mapping[str, Any]
    at: float


def _capture(r: Row[Any]) -> Capture:
    return Capture(str(r.id), str(r.learner), str(r.task), r.kind, int(r.size), float(r.at), r.expires, r.deleted)


def check_data(kind: str, data: bytes) -> None:
    """Refuse bytes that are not what `kind` says: a WAV (RIFF/WAVE) or ink (a JSON list of strokes of `[x, y, t]`, or
    a `strata.ink` recording)."""
    if kind == "speech":
        if len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
            raise ValueError("a speech capture is a WAV file")
        return
    if kind != "ink":
        raise ValueError(f"unknown capture kind {kind!r}")
    try:
        strokes: object = json.loads(data)
    except ValueError as e:
        raise ValueError("ink is a JSON list of strokes") from e
    if isinstance(strokes, dict):
        try:
            InkRecording.model_validate(strokes)
        except ValueError as e:
            raise ValueError("ink that is an object is a strata.ink recording") from e
        return
    if not _strokes(strokes):
        raise ValueError("ink is a non-empty list of strokes, each a list of [x, y, t] points")


def _strokes(value: object) -> bool:
    if not isinstance(value, list) or not value:
        return False
    for stroke in cast("list[object]", value):
        if not isinstance(stroke, list) or not stroke:
            return False
        for point in cast("list[object]", stroke):
            if not isinstance(point, list) or len(cast("list[object]", point)) != 3:
                return False
            if not all((isinstance(v, int | float) and not isinstance(v, bool)) for v in cast("list[object]", point)):
                return False
    return True


class CaptureStore:
    def __init__(self, engine: Engine, tables: Tables, root: str | Path, *, max_bytes: int = 20_000_000) -> None:
        self.engine = engine
        self.t = tables
        self.root = Path(root)
        self.max_bytes = max_bytes

    def _file(self, id: str, kind: str) -> Path:
        return self.root / f"{id}.{EXT[kind]}"

    def put(
        self,
        id: str,
        *,
        learner: str,
        task: str,
        kind: Kind,
        data: bytes,
        keep_days: float | None = None,
        now: float | None = None,
    ) -> tuple[Capture, bool]:
        """Keep a capture once. Returns it and whether it was a duplicate of the stored one. Same id and same bytes:
        the stored row, nothing written. Same id, other bytes or other owner: `Conflict`. Bad bytes, a bad id or too
        many bytes: `ValueError`."""
        if not SAFE_ID.fullmatch(id):
            raise ValueError("a capture id is letters, digits and - _ . only, and starts with a letter or digit")
        if len(data) > self.max_bytes:
            raise ValueError(f"a capture may be at most {self.max_bytes} bytes")
        check_data(kind, data)
        digest = hashlib.sha256(data).hexdigest()
        at = time.time() if now is None else now
        expires = None if keep_days is None else at + keep_days * DAY
        with self.engine.begin() as c:
            old = c.execute(select(self.t.captures).where(self.t.captures.c.id == id)).first()
            if old is not None:
                if (old.sha256, old.learner, old.task, old.kind) != (digest, learner, task, kind):
                    raise Conflict(f"capture {id} already holds something else", id)
                return _capture(old), True
            self.root.mkdir(parents=True, exist_ok=True)
            # File first under a temp name, row second, rename last: a failed insert (or a concurrent put of the
            # same id losing the race) never leaves or clobbers a file the row does not own.
            tmp = self.root / f".{id}.{os.getpid()}.{threading.get_ident()}.tmp"
            final = self._file(id, kind)
            try:
                tmp.write_bytes(data)
                try:
                    c.execute(
                        insert(self.t.captures).values(
                            id=id,
                            learner=learner,
                            task=task,
                            kind=kind,
                            sha256=digest,
                            size=len(data),
                            at=at,
                            expires=expires,
                            deleted=None,
                        )
                    )
                except IntegrityError:
                    tmp.unlink(missing_ok=True)
                    raise Conflict(f"capture {id} was stored by another request at the same time", id) from None
                os.replace(tmp, final)
            except BaseException:
                tmp.unlink(missing_ok=True)
                raise
        return Capture(id, learner, task, kind, len(data), at, expires, None), False

    def get(self, id: str) -> Capture | None:
        with self.engine.connect() as c:
            row = c.execute(select(self.t.captures).where(self.t.captures.c.id == id)).first()
        return None if row is None else _capture(row)

    def path_of(self, id: str) -> Path | None:
        """The file of a capture still held, or None (unknown, or deleted)."""
        cap = self.get(id)
        if cap is None or cap.deleted is not None:
            return None
        path = self._file(id, cap.kind)
        return path if path.is_file() else None

    def held(
        self, *, learner: str | None = None, task: str | None = None, unrated: bool = False, limit: int = 100
    ) -> list[Capture]:
        """Captures still held, newest first; `unrated` keeps those no grown-up has rated, for a queue to work through."""
        q = select(self.t.captures).where(self.t.captures.c.deleted.is_(None))
        if learner is not None:
            q = q.where(self.t.captures.c.learner == learner)
        if task is not None:
            q = q.where(self.t.captures.c.task == task)
        if unrated:
            q = q.where(~self.t.captures.c.id.in_(select(self.t.ratings.c.capture)))
        with self.engine.connect() as c:
            return [_capture(r) for r in c.execute(q.order_by(self.t.captures.c.at.desc()).limit(limit))]

    def rate(self, id: str, *, rater: str, score: int, note: str = "", now: float | None = None) -> Rating:
        """A grown-up's rating of a held capture (`score` is theirs to define). `KeyError` if it is not held."""
        if self.path_of(id) is None:
            raise KeyError(id)
        at = time.time() if now is None else now
        with self.engine.begin() as c:
            c.execute(insert(self.t.ratings).values(capture=id, rater=rater, score=score, note=note, at=at))
        return Rating(id, rater, score, note, at)

    def ratings(self, id: str) -> list[Rating]:
        with self.engine.connect() as c:
            rows = c.execute(select(self.t.ratings).where(self.t.ratings.c.capture == id).order_by(self.t.ratings.c.id))
            return [Rating(str(r.capture), str(r.rater), int(r.score), str(r.note), float(r.at)) for r in rows]

    def add_verdict(self, id: str, *, source: str, verdict: Mapping[str, Any], now: float | None = None) -> Verdict:
        """A model's verdict on a held capture, beside any ratings; it never replaces one. `KeyError` if not held."""
        if self.path_of(id) is None:
            raise KeyError(id)
        at = time.time() if now is None else now
        with self.engine.begin() as c:
            c.execute(insert(self.t.verdicts).values(capture=id, source=source, data=json.dumps(dict(verdict)), at=at))
        return Verdict(id, source, dict(verdict), at)

    def verdicts(self, id: str) -> list[Verdict]:
        with self.engine.connect() as c:
            rows = c.execute(
                select(self.t.verdicts).where(self.t.verdicts.c.capture == id).order_by(self.t.verdicts.c.id)
            )
            return [Verdict(str(r.capture), str(r.source), json.loads(r.data), float(r.at)) for r in rows]

    def delete(self, id: str, *, now: float | None = None) -> bool:
        """Remove a capture's file and keep a tombstone (so a retried upload cannot bring it back). Ratings and
        verdicts go with it. False if it was not held."""
        cap = self.get(id)
        if cap is None or cap.deleted is not None:
            return False
        at = time.time() if now is None else now
        # Tombstone first, file second: a crash between leaves an orphan file nothing reads, never a live row
        # pointing at a missing file.
        with self.engine.begin() as c:
            c.execute(update(self.t.captures).where(self.t.captures.c.id == id).values(deleted=at))
            c.execute(self.t.ratings.delete().where(self.t.ratings.c.capture == id))
            c.execute(self.t.verdicts.delete().where(self.t.verdicts.c.capture == id))
        self._file(id, cap.kind).unlink(missing_ok=True)
        return True

    def delete_learner(self, learner: str, *, now: float | None = None) -> int:
        """Delete everything held for a learner (a grown-up's request, or a learner leaving); how many went."""
        return sum(self.delete(c.id, now=now) for c in self.held(learner=learner, limit=1_000_000))

    def purge_expired(self, *, now: float | None = None) -> int:
        """Delete captures past their `keep_days`; run it from a daily job. How many went."""
        at = time.time() if now is None else now
        q = select(self.t.captures.c.id).where(self.t.captures.c.deleted.is_(None), self.t.captures.c.expires <= at)
        with self.engine.connect() as c:
            ids = [str(r.id) for r in c.execute(q)]
        return sum(self.delete(i, now=at) for i in ids)
