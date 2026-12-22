"""Captured speech and ink on real SQLite files and real files in tmp_path."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import pytest
from sqlalchemy import MetaData

import strata_python.db as db
from strata_python.captures.store import Capture, CaptureStore, Kind, capture_tables, check_data
from strata_python.db.scratch import scratch_database
from strata_python.db.testing import scratch_engine
from strata_python.tasks import Conflict

WAV = b"RIFF\x24\x00\x00\x00WAVEfmt " + b"\x00" * 20
INK = json.dumps([[[0, 0, 0], [1, 2, 30]], [[5, 5, 100.5]]]).encode()


@pytest.fixture
def store(tmp_path: Path) -> Iterator[CaptureStore]:
    meta = MetaData(naming_convention=db.NAMING_CONVENTION)
    tables = capture_tables(meta)
    with scratch_database(False) as url:
        engine = scratch_engine(url)
        meta.create_all(engine)
        try:
            yield CaptureStore(engine, tables, tmp_path / "caps", max_bytes=1000)
        finally:
            engine.dispose()


def put(
    store: CaptureStore,
    id: str = "c1",
    *,
    learner: str = "l1",
    task: str = "hello",
    kind: Kind = "speech",
    data: bytes = WAV,
    keep_days: float | None = None,
    now: float | None = None,
) -> tuple[Capture, bool]:
    return store.put(id, learner=learner, task=task, kind=kind, data=data, keep_days=keep_days, now=now)


def test_a_capture_is_kept_once_and_a_retry_gets_the_first(store: CaptureStore) -> None:
    cap, dup = store.put("c1", learner="l1", task="hello", kind="speech", data=WAV, now=10.0)
    assert not dup
    assert cap.size == len(WAV)
    assert cap.expires is None
    path = store.path_of("c1")
    assert path is not None
    assert path.read_bytes() == WAV
    again, dup = store.put("c1", learner="l1", task="hello", kind="speech", data=WAV, now=99.0)
    assert dup
    assert again == cap
    with pytest.raises(Conflict):
        store.put("c1", learner="l1", task="hello", kind="speech", data=WAV + b"x")
    with pytest.raises(Conflict):
        store.put("c1", learner="l2", task="hello", kind="speech", data=WAV)
    assert store.get("nope") is None
    assert store.path_of("nope") is None


def test_what_is_kept_is_checked(store: CaptureStore) -> None:
    for bad in ["../x", "", "a b", "-a", "C:evil", "a:b", "a.wav:stream"]:
        with pytest.raises(ValueError, match="id"):
            put(store, bad)
    with pytest.raises(ValueError, match="at most"):
        put(store, data=b"RIFF" * 400)
    with pytest.raises(ValueError, match="WAV"):
        put(store, data=b"nope")
    with pytest.raises(ValueError, match="WAV"):
        check_data("speech", b"RIFF\x00\x00\x00\x00AVI ")
    check_data("ink", INK)
    for bad_ink in [b"not json", b"[]", b"[[]]", b"[[[1,2]]]", b'[[["a",2,3]]]', b"[[[true,2,3]]]", b'{"a":1}']:
        with pytest.raises(ValueError, match="ink"):
            check_data("ink", bad_ink)
    with pytest.raises(ValueError, match="unknown"):
        check_data("video", b"")
    cap, _ = put(store, "k1", kind="ink", data=INK)
    kept = store.path_of("k1")
    assert kept is not None
    assert kept.suffix == ".json"
    assert cap.kind == "ink"


def test_ratings_and_verdicts_sit_side_by_side(store: CaptureStore) -> None:
    put(store)
    store.rate("c1", rater="grown-up", score=2, note="clear", now=5.0)
    store.add_verdict("c1", source="strata-models:transcribe", verdict={"text": "hello", "wer": 0.0}, now=6.0)
    store.add_verdict("c1", source="rubric", verdict={"ok": True})
    assert [(r.rater, r.score, r.note) for r in store.ratings("c1")] == [("grown-up", 2, "clear")]
    assert [v.source for v in store.verdicts("c1")] == ["strata-models:transcribe", "rubric"]
    assert store.verdicts("c1")[0].data == {"text": "hello", "wer": 0.0}
    with pytest.raises(KeyError):
        store.rate("nope", rater="g", score=1)
    with pytest.raises(KeyError):
        store.add_verdict("nope", source="s", verdict={})


def test_listing_filters_and_the_unrated_queue(store: CaptureStore) -> None:
    put(store, "a", now=1.0)
    put(store, "b", learner="l2", task="count", now=2.0)
    put(store, "c", now=3.0)
    assert [c.id for c in store.held()] == ["c", "b", "a"]
    assert [c.id for c in store.held(learner="l1")] == ["c", "a"]
    assert [c.id for c in store.held(task="count")] == ["b"]
    store.rate("c", rater="g", score=1)
    assert [c.id for c in store.held(unrated=True, limit=5)] == ["b", "a"]


def test_delete_leaves_a_tombstone_no_retry_can_undo(store: CaptureStore) -> None:
    put(store, now=1.0)
    store.rate("c1", rater="g", score=1)
    path = store.path_of("c1")
    assert store.delete("c1", now=9.0)
    assert path is not None
    assert not path.exists()
    assert store.path_of("c1") is None
    assert store.ratings("c1") == []
    gone = store.get("c1")
    assert gone is not None
    assert gone.deleted == 9.0
    assert not store.delete("c1")
    assert not store.delete("nope")
    _again, dup = put(store, now=50.0)
    assert dup
    assert store.path_of("c1") is None
    assert store.held() == []
    with pytest.raises(KeyError):
        store.rate("c1", rater="g", score=1)


def test_retention_by_learner_and_by_age(store: CaptureStore) -> None:
    put(store, "a", keep_days=1, now=0.0)
    put(store, "b", keep_days=10, now=0.0)
    put(store, "c", now=0.0)
    put(store, "d", learner="l2", now=0.0)
    assert store.purge_expired(now=86400.0 * 2) == 1
    assert {c.id for c in store.held()} == {"b", "c", "d"}
    assert store.delete_learner("l1") == 2
    assert {c.id for c in store.held()} == {"d"}


def test_a_failed_insert_leaves_no_file(store: CaptureStore, monkeypatch: pytest.MonkeyPatch) -> None:
    import os

    def boom(*_a: object) -> None:
        raise OSError("disk")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError, match="disk"):
        put(store)
    monkeypatch.undo()
    assert not list((store.root).glob("*"))


def test_delete_removes_the_file_after_the_tombstone(store: CaptureStore) -> None:
    put(store)
    path = store.path_of("c1")
    assert path is not None
    assert store.delete("c1")
    assert not path.exists()
    assert store.path_of("c1") is None


def test_an_ink_capture_may_be_a_pen_recording() -> None:
    recording = {
        "format": "strata.ink",
        "version": 1,
        "sheet": {"width": 100, "height": 60},
        "device": {"dpr": 2, "unitsPerPx": 0.5},
        "startedAt": 0,
        "events": [],
    }
    check_data("ink", json.dumps(recording).encode())
    with pytest.raises(ValueError, match=r"strata\.ink"):
        check_data("ink", json.dumps({**recording, "version": 2}).encode())
    stroke = {"seq": 1, "t": 0, "type": "stroke", "pointer": "pen", "tool": "draw", "ink": "black", "width": 2}
    for bad in [{"format": "other"}, {"events": [{**stroke, "end": "up", "samples": []}]}]:
        with pytest.raises(ValueError, match=r"strata\.ink"):
            check_data("ink", json.dumps({**recording, **bad}).encode())
