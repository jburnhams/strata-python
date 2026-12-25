"""Client for strata-etch's library of illustrations, diagrams and maps: standard library only, so every app gets it
with `strata-python` and no extra install.

    from strata_python.clients import etch

    meta = etch.meta("map:uk-countries")
    svg = etch.svg("cow")
    png = etch.png("bat (animal)", size=128)
    etch.source_meta("noto:red-apple").shows  # {"colour": "red", "state": "whole"}
    snap = etch.manifest(look="flat")
    req = etch.request("diagram:plant-parts", spec={"kind": "diagram", "labels": ["leaf", "stem"]})

The service URL is `STRATA_ETCH_URL` (default `http://127.0.0.1:8376`), read on each call. Errors are `Rejected`
(4xx) and `Unavailable` (down or 5xx), re-exported from `strata_python.client`. Every result shape keeps the whole
decoded answer in `raw`, so fields added by a newer server stay accessible before this client knows their names."""

from __future__ import annotations

import time
import urllib.parse
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, cast

from strata_python.client import Json, Rejected, ServiceClient, Unavailable, env_url

DEFAULT_URL = "http://127.0.0.1:8376"
ENV_URL = env_url("STRATA_ETCH_URL", DEFAULT_URL)

__all__ = [
    "DEFAULT_URL",
    "ENV_URL",
    "EtchClient",
    "Manifest",
    "ManifestItem",
    "PictureMeta",
    "PictureRegion",
    "PictureRequest",
    "Rejected",
    "Unavailable",
    "available",
    "manifest",
    "meta",
    "png",
    "request",
    "source_meta",
    "svg",
]


def _empty_json() -> Json:
    return {}


def _no_facts() -> dict[str, str]:
    return {}


def _opt_str(d: Json, key: str) -> str | None:
    v = d.get(key)
    return None if v is None else str(v)


def _opt_int(d: Json, key: str) -> int | None:
    v = d.get(key)
    return None if v is None else int(v)


def _opt_float(d: Json, key: str) -> float | None:
    v = d.get(key)
    return None if v is None else float(v)


def _opt_dict(d: Json, key: str) -> Json | None:
    v = d.get(key)
    return dict(cast("Mapping[str, Any]", v)) if isinstance(v, dict) else None


def _encode_name(name: str) -> str:
    return urllib.parse.quote(name, safe=":")


def _picture_endpoint(name: str, *, meta: bool = False) -> tuple[str, dict[str, object]]:
    # A slash-bearing name ending `/meta` is ambiguous with the metadata suffix after ASGI decodes the path.
    # Query values preserve every character and avoid proxies that reject percent-encoded slashes.
    if "/" in name:
        return ("/api/v1/picture/meta" if meta else "/api/v1/picture"), {"name": name}
    path = f"/api/v1/pictures/{_encode_name(name)}"
    return (path + "/meta" if meta else path), {}


@dataclass(frozen=True)
class PictureRegion:
    """One named interactive region on a picture in normalised `0..1` coordinates (`polygon`, `rect` or `circle`)."""

    id: str
    label: str
    shape: str
    points: tuple[tuple[float, float], ...] | None = None
    x0: float | None = None
    y0: float | None = None
    x1: float | None = None
    y1: float | None = None
    x: float | None = None
    y: float | None = None
    r: float | None = None
    raw: Json = field(default_factory=_empty_json, repr=False)

    @classmethod
    def from_json(cls, d: Json) -> PictureRegion:
        raw_pts = d.get("points")
        points: tuple[tuple[float, float], ...] | None = None
        if isinstance(raw_pts, (list, tuple)):
            pts = cast("Iterable[Iterable[Any]]", raw_pts)
            points = tuple((float(p[0]), float(p[1])) for p in (tuple(item) for item in pts))
        return cls(
            id=str(d["id"]),
            label=str(d.get("label", "")),
            shape=str(d["shape"]),
            points=points,
            x0=_opt_float(d, "x0"),
            y0=_opt_float(d, "y0"),
            x1=_opt_float(d, "x1"),
            y1=_opt_float(d, "y1"),
            x=_opt_float(d, "x"),
            y=_opt_float(d, "y"),
            r=_opt_float(d, "r"),
            raw=d,
        )


@dataclass(frozen=True)
class PictureMeta:
    """Metadata returned by `GET /api/v1/pictures/{name}/meta`.

    `shows` is what can be seen in this drawing (`colour`, `state`, `part`, `doing`), in the form
    `scene_questions.Moment.shows` takes for a node. A fact that is absent is not known, never "no": do not ask a
    learner about it, and do not offer the picture as a wrong answer to a question about it."""

    picture_id: int
    name: str
    heading: str
    kind: str
    look: str
    svg_sha256: str
    spec_version: int | None
    regions: tuple[PictureRegion, ...] | None
    alt: str
    licence: str
    attribution: str
    raw: Json = field(default_factory=_empty_json, repr=False)
    # After `raw` so a positional construction keeps its meaning; the defaults are what an older server leaves out.
    concept_id: int | None = None  # strata-taxonomy's id: the same thing in every app
    source_ref: str = ""  # where an import came from: "noto:red-apple"
    tags: tuple[str, ...] = ()
    shows: Mapping[str, str] = field(default_factory=_no_facts)

    @classmethod
    def from_json(cls, d: Json) -> PictureMeta:
        raw_regions = d.get("regions")
        regions: tuple[PictureRegion, ...] | None = None
        if isinstance(raw_regions, (list, tuple)):
            regions = tuple(PictureRegion.from_json(cast("Json", item)) for item in cast("Iterable[Any]", raw_regions))
        return cls(
            picture_id=int(d["picture_id"]),
            name=str(d["name"]),
            heading=str(d.get("heading", "")),
            kind=str(d.get("kind", "illustration")),
            look=str(d["look"]),
            svg_sha256=str(d["svg_sha256"]),
            spec_version=_opt_int(d, "spec_version"),
            regions=regions,
            alt=str(d.get("alt", "")),
            licence=str(d.get("licence", "")),
            attribution=str(d.get("attribution", "")),
            raw=d,
            concept_id=_opt_int(d, "concept_id"),
            source_ref=str(d.get("source_ref") or ""),
            tags=tuple(str(t) for t in cast("Iterable[Any]", d.get("tags") or ())),
            shows={k: str(v) for k, v in (_opt_dict(d, "shows") or {}).items() if v is not None},
        )


@dataclass(frozen=True)
class ManifestItem:
    """One approved picture inside a content-addressed manifest snapshot."""

    name: str
    heading: str
    kind: str
    svg_sha256: str
    regions_hash: str
    raw: Json = field(default_factory=_empty_json, repr=False)

    @classmethod
    def from_json(cls, d: Json) -> ManifestItem:
        return cls(
            name=str(d["name"]),
            heading=str(d.get("heading", "")),
            kind=str(d.get("kind", "illustration")),
            svg_sha256=str(d["svg_sha256"]),
            regions_hash=str(d.get("regions_hash", "")),
            raw=d,
        )


@dataclass(frozen=True)
class Manifest:
    """Content-addressed snapshot returned by `GET /api/v1/manifest`."""

    manifest_hash: str
    look: str
    items: tuple[ManifestItem, ...]
    raw: Json = field(default_factory=_empty_json, repr=False)

    @classmethod
    def from_json(cls, d: Json) -> Manifest:
        raw_items = cast("Iterable[Any]", d.get("items") or ())
        return cls(
            manifest_hash=str(d["manifest_hash"]),
            look=str(d["look"]),
            items=tuple(ManifestItem.from_json(cast("Json", item)) for item in raw_items),
            raw=d,
        )


@dataclass(frozen=True)
class PictureRequest:
    """A picture request row returned by `POST /api/v1/requests`."""

    id: int
    name: str
    audience: str | None
    note: str
    created: str
    state: str
    picture_id: int | None
    spec: Json | None
    raw: Json = field(default_factory=_empty_json, repr=False)

    @classmethod
    def from_json(cls, d: Json) -> PictureRequest:
        return cls(
            id=int(d["id"]),
            name=str(d["name"]),
            audience=_opt_str(d, "audience"),
            note=str(d.get("note", "")),
            created=str(d.get("created", "")),
            state=str(d.get("state", "open")),
            picture_id=_opt_int(d, "picture_id"),
            spec=_opt_dict(d, "spec"),
            raw=d,
        )


class EtchClient:
    """Typed client around `ServiceClient` for strata-etch's `/api/v1/` contract."""

    def __init__(
        self,
        base_url: str | Callable[[], str] = ENV_URL,
        *,
        app: str | None = None,
        timeout: float = 30,
        retries: int = 2,
        backoff_s: float = 0.5,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._http = ServiceClient(
            base_url,
            app=app,
            timeout=timeout,
            retries=retries,
            backoff_s=backoff_s,
            sleep=sleep,
        )

    def url(self) -> str:
        return self._http.url()

    def health(self, timeout: float = 2.0) -> Json:
        return self._http.health(timeout=timeout)

    def available(self, timeout: float = 2.0) -> bool:
        return self._http.available(timeout=timeout)

    def meta(self, name: str, *, look: str | None = None) -> PictureMeta:
        path, params = _picture_endpoint(name, meta=True)
        if look is not None:
            params["look"] = look
        data = cast("Json", self._http.get(path, params=params))
        return PictureMeta.from_json(data)

    def source_meta(self, source_ref: str) -> PictureMeta:
        """The approved picture imported as `source_ref` (`noto:red-apple`), for an app that still names pictures so."""
        data = cast("Json", self._http.get(f"/api/v1/sources/{_encode_name(source_ref)}/meta"))
        return PictureMeta.from_json(data)

    def svg(self, name: str, *, look: str | None = None) -> bytes:
        path, params = _picture_endpoint(name)
        params["format"] = "svg"
        if look is not None:
            params["look"] = look
        data, _ = self._http.get_bytes(
            path,
            params=params,
            accept="image/svg+xml",
        )
        return data

    def png(self, name: str, *, look: str | None = None, size: int = 256) -> bytes:
        path, params = _picture_endpoint(name)
        params.update({"format": "png", "size": size})
        if look is not None:
            params["look"] = look
        data, _ = self._http.get_bytes(
            path,
            params=params,
            accept="image/png",
        )
        return data

    def manifest(self, *, look: str | None = None) -> Manifest:
        params = {"look": look} if look is not None else None
        data = cast("Json", self._http.get("/api/v1/manifest", params=params))
        return Manifest.from_json(data)

    def request(
        self,
        name: str,
        *,
        audience: str | None = None,
        note: str = "",
        spec: Mapping[str, Any] | None = None,
    ) -> PictureRequest:
        body: Json = {"name": name, "audience": audience, "note": note}
        if spec is not None:
            body["spec"] = dict(spec)
        data = cast("Json", self._http.post("/api/v1/requests", body))
        return PictureRequest.from_json(data)


def available(*, timeout: float = 2.0, app: str | None = None) -> bool:
    return EtchClient(app=app).available(timeout=timeout)


def meta(name: str, *, look: str | None = None, app: str | None = None) -> PictureMeta:
    return EtchClient(app=app).meta(name, look=look)


def source_meta(source_ref: str, *, app: str | None = None) -> PictureMeta:
    return EtchClient(app=app).source_meta(source_ref)


def svg(name: str, *, look: str | None = None, app: str | None = None) -> bytes:
    return EtchClient(app=app).svg(name, look=look)


def png(name: str, *, look: str | None = None, size: int = 256, app: str | None = None) -> bytes:
    return EtchClient(app=app).png(name, look=look, size=size)


def manifest(*, look: str | None = None, app: str | None = None) -> Manifest:
    return EtchClient(app=app).manifest(look=look)


def request(
    name: str,
    *,
    audience: str | None = None,
    note: str = "",
    spec: Mapping[str, Any] | None = None,
    app: str | None = None,
) -> PictureRequest:
    return EtchClient(app=app).request(name, audience=audience, note=note, spec=spec)
