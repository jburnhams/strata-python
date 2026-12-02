"""Client for strata-models' shared voice store: one database of voice clips, speaker embeddings and speaker
identities for every app, linked to the same `identities` table as `clients.faces`. Standard library only.

    from strata_python.clients import voices as vs

    clip = vs.index("strata-voice", "take:42", "/data/take42.flac", source_kind="studio")
    batch = vs.assign([clip.id], person.id, app="strata-voice")
    matches = vs.identify(app="strata-reels", path="/data/S1.flac", k=5)
"""

from __future__ import annotations

import os
import urllib.parse
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, cast

from strata_python.clients import models

Json = dict[str, Any]
Status = Literal["confirmed", "rejected", "suggested"]
SourceKind = Literal["studio", "diarized", "separated", "raw"]


def _q(**params: object) -> str:
    pairs: list[tuple[str, str]] = []
    for k, v in params.items():
        if v is None:
            continue
        values: list[object] = list(cast("Iterable[object]", v)) if isinstance(v, (list, tuple)) else [v]
        for x in values:
            pairs.append((k, str(x).lower() if isinstance(x, bool) else str(x)))
    return ("?" + urllib.parse.urlencode(pairs)) if pairs else ""


def _list(v: object) -> list[Any]:
    return list(cast("Iterable[Any]", v)) if isinstance(v, (list, tuple)) else []


def _dict(v: object) -> Json:
    return dict(cast("Mapping[str, Any]", v)) if isinstance(v, dict) else {}


def _opt_float(d: Json, key: str) -> float | None:
    v = d.get(key)
    return None if v is None else float(v)


def _opt_int(d: Json, key: str) -> int | None:
    v = d.get(key)
    return None if v is None else int(v)


def _opt_str(d: Json, key: str) -> str | None:
    v = d.get(key)
    return None if v is None else str(v)


@dataclass(frozen=True)
class StoredVoiceClip:
    """One voice clip in the shared voice store and its latest non-undone identity assignment (if any)."""

    id: int
    app: str
    ref: str
    path: str | None
    clip_start: float | None = None
    clip_end: float | None = None
    duration_s: float | None = None
    taken_at: float | None = None
    source_kind: str | None = None
    metadata: Json = field(default_factory=lambda: {})
    identity_id: int | None = None
    status: str | None = None
    model: str | None = None
    raw: Json = field(default_factory=lambda: {}, repr=False)

    @classmethod
    def from_json(cls, d: Json) -> StoredVoiceClip:
        return cls(
            id=int(d["id"]),
            app=str(d["app"]),
            ref=str(d["ref"]),
            path=_opt_str(d, "path"),
            clip_start=_opt_float(d, "clip_start"),
            clip_end=_opt_float(d, "clip_end"),
            duration_s=_opt_float(d, "duration_s"),
            taken_at=_opt_float(d, "taken_at"),
            source_kind=_opt_str(d, "source_kind"),
            metadata=_dict(d.get("metadata")),
            identity_id=_opt_int(d, "identity_id"),
            status=_opt_str(d, "status"),
            model=_opt_str(d, "model"),
            raw=d,
        )


@dataclass(frozen=True)
class VoiceHit:
    """One nearest-neighbour voice clip returned by `search`."""

    clip: StoredVoiceClip
    distance: float
    similarity: float
    raw: Json = field(default_factory=lambda: {}, repr=False)

    @classmethod
    def from_json(cls, d: Json) -> VoiceHit:
        dist = float(d["distance"])
        sim = float(d["similarity"]) if d.get("similarity") is not None else 1.0 - dist
        return cls(StoredVoiceClip.from_json(_dict(d["clip"])), dist, sim, d)


@dataclass(frozen=True)
class VoiceIdentityMatch:
    """One candidate person returned by `identify`, scored against their confirmed voice centroid."""

    identity_id: int
    name: str | None
    similarity: float
    distance: float
    clips: int
    raw: Json = field(default_factory=lambda: {}, repr=False)

    @classmethod
    def from_json(cls, d: Json) -> VoiceIdentityMatch:
        sim = float(d["similarity"])
        dist = float(d["distance"]) if d.get("distance") is not None else 1.0 - sim
        return cls(
            identity_id=int(d["identity_id"]),
            name=_opt_str(d, "name"),
            similarity=sim,
            distance=dist,
            clips=int(d.get("clips") or 0),
            raw=d,
        )


def index(
    app: str,
    ref: str,
    path: str,
    *,
    clip: tuple[float, float] | None = None,
    duration_s: float | None = None,
    taken_at: float | None = None,
    source_kind: str | None = None,
    metadata: Mapping[str, Any] | None = None,
    embedding: Sequence[float] | None = None,
    model: str | None = None,
    priority: models.Priority = "normal",
    timeout: float = 300.0,
) -> StoredVoiceClip:
    """Embed and store one voice clip (`ref` is the app's unique key for it). Idempotent on `(app, ref)`: indexing
    the same `ref` again when an embedding for `model` already exists returns the stored clip without running a job."""
    body: Json = {
        "app": app,
        "ref": ref,
        "path": os.path.abspath(path),
        "clip": None if clip is None else [float(clip[0]), float(clip[1])],
        "duration_s": duration_s,
        "taken_at": taken_at,
        "source_kind": source_kind,
        "metadata": None if metadata is None else dict(metadata),
        "embedding": None if embedding is None else [float(x) for x in embedding],
        "model": model,
        "priority": priority,
    }
    return StoredVoiceClip.from_json(models.request("POST", "/api/voices/clips", body, timeout=timeout))


def clip(clip_id: int) -> StoredVoiceClip:
    """Fetch one stored voice clip by id."""
    return StoredVoiceClip.from_json(models.request("GET", f"/api/voices/clips/{int(clip_id)}"))


def clips(
    app: str | None = None,
    *,
    identity_id: int | None = None,
    source_kind: str | None = None,
    page: int = 200,
) -> Iterator[StoredVoiceClip]:
    """Iterate stored voice clips, newest first."""
    before: object = None
    while True:
        d = models.request(
            "GET",
            "/api/voices/clips"
            + _q(app=app, identity_id=identity_id, source_kind=source_kind, limit=page, before=before),
        )
        yield from (StoredVoiceClip.from_json(c) for c in _list(d.get("items")))
        before = d.get("next")
        if not before:
            return


def find_clip(app: str, ref: str) -> StoredVoiceClip | None:
    """Return the clip `app` indexed as `ref`, or None."""
    items = _list(models.request("GET", "/api/voices/clips" + _q(app=app, ref=ref)).get("items"))
    return StoredVoiceClip.from_json(items[0]) if items else None


def search(
    *,
    app: str,
    clip_id: int | None = None,
    embedding: Sequence[float] | None = None,
    path: str | None = None,
    clip: tuple[float, float] | None = None,
    k: int = 10,
    named: bool | None = None,
    max_distance: float | None = None,
    model: str | None = None,
    timeout: float = 300.0,
) -> list[VoiceHit]:
    """Nearest stored voice clips to `clip_id`, `embedding`, or `path` (+ optional `clip` span)."""
    body: Json = {
        "app": app,
        "clip_id": clip_id,
        "embedding": None if embedding is None else [float(x) for x in embedding],
        "path": None if path is None else os.path.abspath(path),
        "clip": None if clip is None else [float(clip[0]), float(clip[1])],
        "k": k,
        "named": named,
        "max_distance": max_distance,
        "model": model,
    }
    d = models.request("POST", "/api/voices/search", body, timeout=timeout)
    return [VoiceHit.from_json(h) for h in _list(d.get("hits"))]


def identify(
    *,
    app: str,
    clip_id: int | None = None,
    embedding: Sequence[float] | None = None,
    path: str | None = None,
    clip: tuple[float, float] | None = None,
    k: int = 5,
    min_similarity: float | None = None,
    model: str | None = None,
    timeout: float = 300.0,
) -> list[VoiceIdentityMatch]:
    """Rank known identities by cosine similarity between the query voice and each identity's confirmed voice
    centroid."""
    body: Json = {
        "app": app,
        "clip_id": clip_id,
        "embedding": None if embedding is None else [float(x) for x in embedding],
        "path": None if path is None else os.path.abspath(path),
        "clip": None if clip is None else [float(clip[0]), float(clip[1])],
        "k": k,
        "min_similarity": min_similarity,
        "model": model,
    }
    d = models.request("POST", "/api/voices/identify", body, timeout=timeout)
    return [VoiceIdentityMatch.from_json(m) for m in _list(d.get("matches"))]


def assign(
    clip_ids: Sequence[int],
    identity_id: int | None,
    *,
    app: str,
    status: Status = "confirmed",
    source: str = "human",
    confidence: float | None = None,
    note: str | None = None,
) -> int:
    """Record that these voice clips belong to (or, `rejected`, do not belong to) `identity_id`, as one undoable
    batch; returns the batch id."""
    body: Json = {
        "clip_ids": [int(c) for c in clip_ids],
        "identity_id": identity_id,
        "app": app,
        "status": status,
        "source": source,
        "confidence": confidence,
        "note": note,
    }
    return int(models.request("POST", "/api/voices/assign", body)["batch"])


def undo(batch_id: int) -> None:
    """Undo a voice assignment batch."""
    models.request("POST", f"/api/voices/batches/{int(batch_id)}/undo", {})


def identity_voices(identity_id: int, *, status: Status = "confirmed", limit: int = 200) -> list[StoredVoiceClip]:
    """Voice clips assigned to `identity_id` (default confirmed)."""
    d = models.request("GET", f"/api/identities/{int(identity_id)}/voices" + _q(status=status, limit=limit))
    return [StoredVoiceClip.from_json(c) for c in _list(d.get("items"))]
