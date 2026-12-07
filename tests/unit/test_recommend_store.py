"""The decision log and snapshots, on real SQLite files and a real throwaway Postgres."""

from __future__ import annotations

import os
import threading
from collections.abc import Iterator

import pytest
from sqlalchemy import MetaData, event
from sqlalchemy.exc import IntegrityError

import strata_python.db as db
from strata_python.db import guard, testserver
from strata_python.db.scratch import scratch_database
from strata_python.db.testing import scratch_engine
from strata_python.recommend import Activity, Decision, Preset, decide
from strata_python.recommend.store import DecisionLog, Event, Snapshot, recommend_tables
from strata_python.tasks import Conflict

PG = os.environ.get("STRATA_TEST_PG") == "1" or (os.name != "nt" and os.geteuid() != 0 and testserver.available())
PG = PG or bool(os.environ.get(guard.TEST_ADMIN_URL))
BACKENDS = ["sqlite", pytest.param("postgres", marks=pytest.mark.skipif(not PG, reason="no throwaway Postgres"))]


@pytest.fixture(params=BACKENDS)
def log(request: pytest.FixtureRequest) -> Iterator[DecisionLog]:
    meta = MetaData(naming_convention=db.NAMING_CONVENTION)
    tables = recommend_tables(meta)
    with scratch_database(request.param == "postgres") as url:
        engine = scratch_engine(url)
        meta.create_all(engine)
        try:
            yield DecisionLog(engine, tables)
        finally:
            engine.dispose()


def made(id: str, person: str = "p1", at: float = 10.0, activity: str = "a") -> Decision:
    return decide([Activity(activity)], preset=Preset("v"), id=id, person=person, surface="play", at=at)


def test_a_retried_request_gets_the_first_decision_back(log: DecisionLog) -> None:
    first = log.record(made("s:0"))
    assert log.record(made("s:0", at=11.0, activity="b")) == first
    assert log.get("s:0") == first
    assert log.get("s:9") is None
    with pytest.raises(Conflict):
        log.record(made("s:0", person="p2"))


def test_decisions_are_read_oldest_first_since_a_time_and_by_person(log: DecisionLog) -> None:
    for d in (made("b", at=20.0), made("a", at=10.0), made("c", person="p2", at=30.0)):
        log.record(d)
    assert [d.id for d in log.decisions()] == ["a", "b", "c"]
    assert [d.id for d in log.decisions(since=20.0)] == ["b", "c"]
    assert [d.id for d in log.decisions(person="p1")] == ["a", "b"]


def test_events_are_appended_once_per_key(log: DecisionLog) -> None:
    log.record(made("s:0"))
    log.record(made("s:1"))
    log.observe("s:0", "seen", at=11.0, activity="a", key="k1")
    log.observe("s:0", "seen", at=11.0, activity="a", key="k1")  # the same send again
    log.observe("s:0", "fulfilled", at=12.0, activity="a", value=1.0)
    log.observe("s:1", "refused", at=13.0, censored=True)
    assert log.events("s:0") == [
        Event("s:0", "seen", "a", None, False, 11.0),
        Event("s:0", "fulfilled", "a", 1.0, False, 12.0),
    ]
    assert [e.name for e in log.events(since=12.0)] == ["fulfilled", "refused"]
    with pytest.raises(Conflict):
        log.observe("s:0", "refused", at=11.0, key="k1")
    with pytest.raises(KeyError):
        log.observe("nope", "seen", at=1.0)


def test_forgetting_a_person_removes_their_decisions_and_events(log: DecisionLog) -> None:
    log.record(made("s:0"))
    log.record(made("t:0", person="p2"))
    log.observe("s:0", "seen", at=11.0)
    log.observe("t:0", "seen", at=12.0)
    assert log.forget("p1") == 1
    assert [d.id for d in log.decisions()] == ["t:0"]
    assert [e.decision for e in log.events()] == ["t:0"]


@pytest.mark.parametrize("first", ["observe", "forget"])
def test_forgetting_while_an_event_arrives_leaves_nothing_behind(log: DecisionLog, first: str) -> None:
    log.record(made("s:0"))
    held, release = threading.Event(), threading.Event()
    problems: list[BaseException] = []

    def pause(conn: object, cursor: object, statement: str, *rest: object) -> None:
        # The first writer stops just after taking its lock, with the other one started behind it.
        if threading.current_thread().name == first and statement.startswith("UPDATE"):
            held.set()
            assert release.wait(10)

    def observe() -> None:
        try:
            log.observe("s:0", "seen", at=11.0)
        except KeyError as e:
            problems.append(e)

    event.listen(log.engine, "after_cursor_execute", pause)
    work = {"observe": observe, "forget": lambda: log.forget("p1")}
    second = "forget" if first == "observe" else "observe"
    a, b = (threading.Thread(target=work[n], name=n) for n in (first, second))
    try:
        a.start()
        assert held.wait(10)
        b.start()
        b.join(0.5)
        assert b.is_alive()  # it waits for the first
    finally:
        release.set()
        a.join(20)
        b.join(20)
        event.remove(log.engine, "after_cursor_execute", pause)
    assert log.events() == []
    assert log.decisions() == []
    assert len(problems) == (1 if first == "forget" else 0)  # an event for a forgotten decision is refused


def test_the_latest_snapshot_is_read_and_a_version_is_written_once(log: DecisionLog) -> None:
    assert log.latest_snapshot() is None
    log.save_snapshot("night-2", {"zone": ["counting"]}, at=200.0)
    log.save_snapshot("night-1", {}, at=100.0)
    assert log.latest_snapshot() == Snapshot("night-2", 200.0, {"zone": ["counting"]})
    with pytest.raises(IntegrityError):
        log.save_snapshot("night-2", {}, at=300.0)
