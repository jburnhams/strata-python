"""The decision log and the model snapshots in the app's database. Needs the db extra (`strata-python[db]`).

    # models.py: part of the app's models, so its migrations create them
    from strata_python.recommend.store import recommend_tables
    RECOMMEND = recommend_tables(Base.metadata)

    log = DecisionLog(engine, RECOMMEND)

Two speeds: a nightly job reads the day's decisions and events (`decisions`, `events`), fits whatever the app fits and
replans, and writes it all as one `save_snapshot`; at request time the app reads `latest_snapshot`, makes its
activities from it and the session so far, and passes the snapshot's version to `decide`.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from sqlalchemy import (
    Column,
    ColumnElement,
    Float,
    Index,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    delete,
    insert,
    select,
    update,
)
from sqlalchemy.engine import Connection, Engine, Row
from sqlalchemy.exc import IntegrityError

from strata_python.recommend.model import Decision
from strata_python.tasks import Conflict


@dataclass(frozen=True)
class Tables:
    decisions: Table
    events: Table
    snapshots: Table


def recommend_tables(metadata: MetaData, prefix: str = "recommend") -> Tables:
    decisions = Table(
        f"{prefix}_decisions",
        metadata,
        Column("id", String(200), primary_key=True),
        Column("person", String(200), nullable=False),
        Column("surface", String(100), nullable=False),
        Column("at", Float, nullable=False),
        Column("data", Text, nullable=False),  # the whole Decision as JSON
        Index(f"ix_{prefix}_decisions_person", "person", "at"),
        Index(f"ix_{prefix}_decisions_at", "at"),
    )
    events = Table(
        f"{prefix}_events",
        metadata,
        Column("id", Integer, primary_key=True, autoincrement=True),
        Column("key", String(200), nullable=True, unique=True),  # the client's id, so a retried send lands once
        Column("decision", String(200), nullable=False),
        Column("name", String(100), nullable=False),  # seen, accepted, refused, fulfilled, override, ...
        Column("activity", String(200), nullable=True),  # None: about the whole offer, as "none taken" is
        Column("value", Float, nullable=True),
        Column("censored", Integer, nullable=False, default=0),  # cut off before the answer was known
        Column("at", Float, nullable=False),
        Index(f"ix_{prefix}_events_decision", "decision"),
        Index(f"ix_{prefix}_events_name", "name", "at"),  # what was offered lately, what was seen lately
    )
    snapshots = Table(
        f"{prefix}_snapshots",
        metadata,
        Column("version", String(200), primary_key=True),
        Column("at", Float, nullable=False),
        Column("data", Text, nullable=False),
    )
    return Tables(decisions, events, snapshots)


@dataclass(frozen=True)
class Event:
    decision: str
    name: str
    activity: str | None
    value: float | None
    censored: bool
    at: float


@dataclass(frozen=True)
class Snapshot:
    version: str
    at: float
    data: Mapping[str, Any]


def _event(r: Row[Any]) -> Event:
    return Event(str(r.decision), str(r.name), r.activity, r.value, bool(r.censored), float(r.at))


class DecisionLog:
    def __init__(self, engine: Engine, tables: Tables) -> None:
        self.engine = engine
        self.t = tables

    def record(self, d: Decision) -> Decision:
        """Store the decision before it is shown. An id already stored returns what was stored, so a retried request
        shows what the first one did; the same id for another person or surface is a `Conflict`."""
        try:
            with self.engine.begin() as c:
                c.execute(
                    insert(self.t.decisions).values(
                        id=d.id, person=d.person, surface=d.surface, at=d.at, data=d.to_json()
                    )
                )
            return d
        except IntegrityError:
            old = self.get(d.id)
            if old is None:
                raise
            if (old.person, old.surface) != (d.person, d.surface):
                raise Conflict(f"decision {d.id} is already recorded for another request", d.id) from None
            return old

    def get(self, id: str) -> Decision | None:
        with self.engine.connect() as c:
            text = c.execute(select(self.t.decisions.c.data).where(self.t.decisions.c.id == id)).scalar()
        return None if text is None else Decision.from_json(text)

    def decisions(self, since: float = 0.0, person: str | None = None) -> list[Decision]:
        t = self.t.decisions
        q = select(t.c.data).where(t.c.at >= since).order_by(t.c.at, t.c.id)
        if person is not None:
            q = q.where(t.c.person == person)
        with self.engine.connect() as c:
            return [Decision.from_json(x) for x in c.execute(q).scalars()]

    def observe(
        self,
        decision: str,
        name: str,
        *,
        at: float,
        activity: str | None = None,
        value: float | None = None,
        censored: bool = False,
        key: str | None = None,
    ) -> None:
        """What happened after a decision, appended and never rewritten. With `key`, a second send of the same event
        changes nothing, and the same key with other contents is a `Conflict`."""
        row = Event(decision, name, activity, value, censored, at)
        t = self.t.events
        try:
            with self.engine.begin() as c:
                # Held until the event is in, so `forget` cannot delete the decision under it and leave the event.
                if not self._hold(c, self.t.decisions.c.id == decision):
                    raise KeyError(f"no decision {decision}")
                c.execute(
                    insert(t).values(
                        key=key,
                        decision=decision,
                        name=name,
                        activity=activity,
                        value=value,
                        censored=int(censored),
                        at=at,
                    )
                )
        except IntegrityError:
            with self.engine.connect() as c:
                old = c.execute(select(t).where(t.c.key == key)).first() if key is not None else None
            if old is None:
                raise
            if _event(old) != row:
                raise Conflict(f"event {key} is already recorded with different contents", key) from None

    def _hold(self, c: Connection, where: ColumnElement[bool]) -> int:
        """Lock the matching decisions until this transaction ends, and say how many. An UPDATE that changes nothing:
        a row lock on Postgres, and the write lock on SQLite, which has no SELECT FOR UPDATE."""
        t = self.t.decisions
        return c.execute(update(t).where(where).values(id=t.c.id)).rowcount

    def events(self, decision: str | None = None, since: float = 0.0) -> list[Event]:
        t = self.t.events
        q = select(t).where(t.c.at >= since).order_by(t.c.at, t.c.id)
        if decision is not None:
            q = q.where(t.c.decision == decision)
        with self.engine.connect() as c:
            return [_event(r) for r in c.execute(q).all()]

    def forget(self, person: str) -> int:
        """Delete everything logged about a person; returns how many decisions went. Snapshots are the app's to
        rebuild: they may hold what was learnt from them."""
        d, e = self.t.decisions, self.t.events
        with self.engine.begin() as c:
            self._hold(c, d.c.person == person)  # waits for events being written, which the next delete then sees
            ids = list(c.execute(select(d.c.id).where(d.c.person == person)).scalars())
            for i in range(0, len(ids), 500):
                c.execute(delete(e).where(e.c.decision.in_(ids[i : i + 500])))
                c.execute(delete(d).where(d.c.id.in_(ids[i : i + 500])))
            return len(ids)

    def save_snapshot(self, version: str, data: Mapping[str, Any], *, at: float) -> None:
        """One night's models and plans, as one version. A version is written once (`IntegrityError` on a second)."""
        with self.engine.begin() as c:
            c.execute(
                insert(self.t.snapshots).values(version=version, at=at, data=json.dumps(dict(data), allow_nan=False))
            )

    def latest_snapshot(self) -> Snapshot | None:
        s = self.t.snapshots
        with self.engine.connect() as c:
            r = c.execute(select(s).order_by(s.c.at.desc(), s.c.version.desc()).limit(1)).first()
        return None if r is None else Snapshot(str(r.version), float(r.at), json.loads(r.data))
