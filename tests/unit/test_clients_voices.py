"""strata_python.clients.voices against a scripted server over real HTTP."""

from __future__ import annotations

import pytest

from strata_python.clients import voices as vs

CLIP = {
    "id": 11,
    "app": "strata-voice",
    "ref": "take:42",
    "path": "/data/take42.flac",
    "clip_start": 0.0,
    "clip_end": 4.5,
    "duration_s": 4.5,
    "taken_at": 1700000000.0,
    "source_kind": "studio",
    "metadata": {"session": "s1"},
    "identity_id": 7,
    "status": "confirmed",
    "model": "titanet-large",
}


@pytest.fixture
def server(http_server, monkeypatch):
    monkeypatch.setenv("STRATA_MODELS_URL", http_server.url)
    return http_server


def test_index_and_read_clips(server):
    server.route("POST", "/api/voices/clips", CLIP)
    server.route("GET", "/api/voices/clips/11", CLIP)
    server.route("GET", "/api/voices/clips", {"items": [CLIP], "next": None})

    c = vs.index(
        "strata-voice",
        "take:42",
        "/data/take42.flac",
        clip=(0.0, 4.5),
        duration_s=4.5,
        source_kind="studio",
        metadata={"session": "s1"},
    )
    body = server.requests[0].json()
    assert body["app"] == "strata-voice"
    assert body["ref"] == "take:42"
    assert body["clip"] == [0.0, 4.5]
    assert body["source_kind"] == "studio"
    assert (c.id, c.identity_id, c.status, c.model) == (11, 7, "confirmed", "titanet-large")

    assert vs.clip(11).ref == "take:42"
    found = vs.find_clip("strata-voice", "take:42")
    assert found is not None
    assert found.id == 11
    assert list(vs.clips(app="strata-voice", identity_id=7)) == [c]


def test_find_clip_none_when_missing(server):
    server.route("GET", "/api/voices/clips", {"items": [], "next": None})
    assert vs.find_clip("strata-voice", "missing") is None


def test_search_identify_assign_undo_and_identity_voices(server):
    server.route(
        "POST",
        "/api/voices/search",
        {"hits": [{"clip": CLIP, "distance": 0.12, "similarity": 0.88}], "model": "titanet-large"},
    )
    server.route(
        "POST",
        "/api/voices/identify",
        {
            "matches": [{"identity_id": 7, "name": "Alice", "similarity": 0.86, "distance": 0.14, "clips": 3}],
            "model": "titanet-large",
        },
    )
    server.route("POST", "/api/voices/assign", {"batch": 99})
    server.route("POST", "/api/voices/batches/99/undo", {"ok": True})
    server.route("GET", "/api/identities/7/voices", {"identity_id": 7, "items": [CLIP]})

    hits = vs.search(app="strata-reels", path="/data/S1.flac", clip=(1.0, 4.0), k=5, named=True)
    assert len(hits) == 1
    assert hits[0].clip.id == 11
    assert hits[0].similarity == pytest.approx(0.88)

    matches = vs.identify(app="strata-reels", path="/data/S1.flac", k=3, min_similarity=0.5)
    assert len(matches) == 1
    assert (matches[0].identity_id, matches[0].name, matches[0].clips) == (7, "Alice", 3)

    batch = vs.assign([11], 7, app="strata-reels", status="confirmed", source="human", confidence=0.86)
    assert batch == 99
    vs.undo(batch)

    iv = vs.identity_voices(7)
    assert len(iv) == 1
    assert iv[0].id == 11
