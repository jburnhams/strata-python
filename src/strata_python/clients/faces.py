"""Client for strata-models' face store: one database of faces, embeddings and people for every app. Standard library
only, like `clients.models`, whose service URL (STRATA_MODELS_URL) and errors it shares.

    from strata_python.clients import faces as fs

    img = fs.index("bright-horizons", "photo:123", "/data/p.jpg", tags=["nursery"])  # detect, embed, store (idempotent)
    hits = fs.search(app="bright-horizons", face_id=img.faces[0].id, k=10)           # every app's faces, but opt-in tags
    hits = fs.search(app="strata-stills", path="/x.jpg", tags=["strata-stills"])     # only faces from these tags
    person = fs.create_identity(app="strata-360", app_fields={"name": "Me"}, app_ref="me")
    batch = fs.assign([f.id for f in img.faces[:1]], person.id, app="strata-360")    # confirmed, undoable as a batch
    groups = fs.cluster(app="bright-horizons", tags=["nursery"], include=["nursery"])  # unnamed faces, grouped

What strata-models owns: the faces, their embeddings (one per model, so a better model is a backfill), people
(`identities`: one per person across every app, with each app's own `fields` laid over the global ones when that app
reads), the decisions about which face is whom (`assign`, append-only, undone by batch), clustering, merge suggestions,
face crops and a medium copy of every indexed picture. What stays in the app: what a match means for it (auto-approve
thresholds, review screens' workflow, consent).

Tags: every picture carries its app's name as a tag, plus any the app adds. `search` and `cluster` cover every tag
by default except tags marked opt-in (`set_tag(tag, opt_in=True)`, e.g. other people's children), which are searched
only when named in `include` (an opt-in tag set with `share_named=True` still lends its confirmed faces to every
search); `tags` narrows to pictures with any of those tags."""

from __future__ import annotations

import calendar
import datetime
import math
import re
import urllib.parse
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, cast

from strata_python.clients import models

Json = dict[str, Any]
Status = Literal["confirmed", "rejected", "suggested"]
Box = tuple[float, float, float, float]

CAPTURE_TYPES: tuple[str, ...] = (
    "born_digital",
    "scan_print",
    "scan_negative",
    "rephotographed",
    "video_frame",
    "derivative",
    "generated",
)
DATE_PRECISIONS: tuple[str, ...] = ("second", "day", "month", "year", "circa")
PARTIAL_DATE_PRECISIONS: tuple[str, ...] = ("day", "month", "year", "circa")
DATE_SOURCES: tuple[str, ...] = ("exif", "human", "inferred")
RELATIONS: tuple[str, ...] = ("sibling", "twin", "parent", "child")
AGE_SOURCES: tuple[str, ...] = ("human", "model")
AGE_BANDS: tuple[tuple[str, float, float], ...] = (
    ("0-5", 0.0, 6.0),
    ("6-12", 6.0, 13.0),
    ("13-19", 13.0, 20.0),
    ("20-39", 20.0, 40.0),
    ("40-59", 40.0, 60.0),
    ("60+", 60.0, 200.0),
)

_PARTIAL_DATE_RE = re.compile(r"^(\d{4})(?:-(\d{2})(?:-(\d{2}))?)?$")


def _anniversary(year: int, month: int, day: int) -> datetime.datetime:
    return datetime.datetime(year, month, min(day, calendar.monthrange(year, month)[1]), tzinfo=datetime.UTC)


def age_at(birth_date: str | None, taken_at: float | None) -> float | None:
    """Chronological age in years from a partial ISO `birth_date` (`YYYY`, `YYYY-MM`, or `YYYY-MM-DD`) and a Unix
    timestamp `taken_at`, computed from completed calendar anniversaries plus the fractional remainder between
    anniversaries. Uses mid-year (Jul 1) for year-only and mid-month (15th) for month-only dates. Returns `None` if
    either is missing/unparseable or if `taken_at` precedes birth by more than one calendar year."""
    if not birth_date or taken_at is None:
        return None
    m = _PARTIAL_DATE_RE.match(birth_date.strip())
    if not m:
        return None
    year = int(m.group(1))
    month = int(m.group(2)) if m.group(2) else 7
    day = int(m.group(3)) if m.group(3) else (15 if m.group(2) else 1)
    try:
        birth_dt = datetime.datetime(year, month, day, tzinfo=datetime.UTC)
        taken_dt = datetime.datetime.fromtimestamp(float(taken_at), tz=datetime.UTC)
    except (ValueError, OSError, OverflowError):
        return None
    if taken_dt < birth_dt:
        if taken_dt < _anniversary(year - 1, month, day):
            return None
        return 0.0
    completed = taken_dt.year - year
    prev_anniv = _anniversary(year + completed, month, day)
    if taken_dt < prev_anniv:
        completed -= 1
        prev_anniv = _anniversary(year + completed, month, day)
    next_anniv = _anniversary(year + completed + 1, month, day)
    frac = (taken_dt - prev_anniv).total_seconds() / (next_anniv - prev_anniv).total_seconds()
    return completed + frac


def age_band(years: float | None) -> str | None:
    """Map chronological `years` into the standard F7 age band (`0-5`, `6-12`, `13-19`, `20-39`, `40-59`, `60+`)."""
    if years is None or years < 0.0:
        return None
    for label, lo, hi in AGE_BANDS:
        if lo <= years < hi:
            return label
    return AGE_BANDS[-1][0]


def face_geometry(
    box: Sequence[float], kps: Sequence[Sequence[float]] | None = None
) -> tuple[float, float, float | None]:
    """Native pixel size `(width_px, height_px, iod_px)` from an upright bounding box and 5-point landmarks (`kps[0]`
    and `kps[1]` are the eyes; `iod_px` is None when fewer than two 2D landmarks are present)."""
    w = max(0.0, float(box[2]) - float(box[0])) if len(box) >= 4 else 0.0
    h = max(0.0, float(box[3]) - float(box[1])) if len(box) >= 4 else 0.0
    iod: float | None = None
    if kps and len(kps) >= 2 and len(kps[0]) >= 2 and len(kps[1]) >= 2:
        iod = math.hypot(float(kps[1][0]) - float(kps[0][0]), float(kps[1][1]) - float(kps[0][1]))
    return w, h, iod


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine similarity in `[-1, 1]` between two equal-length embeddings (0.0 if either has zero norm)."""
    if len(a) != len(b) or not a:
        raise ValueError(f"embeddings must be non-empty and equal length (got {len(a)} and {len(b)})")
    dot = sum(float(x) * float(y) for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(float(x) * float(x) for x in a))
    nb = math.sqrt(sum(float(y) * float(y) for y in b))
    return dot / (na * nb) if na > 0.0 and nb > 0.0 else 0.0


@dataclass(frozen=True)
class FaceIdentityMetrics:
    """Untouched-judge face reconstruction metrics (visual-research D23):
    `id_truth` (similarity to held-out sharp truth), `id_copy` (max similarity to conditioning references, copy-paste
    check), `sibling_margin` (`id_truth` minus max similarity to same-sex relatives), and `id_input` (degraded input
    similarity to truth, the floor)."""

    id_truth: float
    id_copy: float | None = None
    sibling_margin: float | None = None
    id_input: float | None = None


def face_identity_metrics(
    pred: Sequence[float],
    truth: Sequence[float],
    *,
    refs: Sequence[Sequence[float]] = (),
    siblings: Sequence[Sequence[float]] = (),
    degraded: Sequence[float] | None = None,
) -> FaceIdentityMetrics:
    """Compute D23 untouched-judge identity metrics from embeddings produced by the same judge model."""
    id_truth = cosine_similarity(pred, truth)
    id_copy = max(cosine_similarity(pred, r) for r in refs) if refs else None
    sibling_margin = (id_truth - max(cosine_similarity(pred, s) for s in siblings)) if siblings else None
    id_input = cosine_similarity(degraded, truth) if degraded is not None else None
    return FaceIdentityMetrics(id_truth=id_truth, id_copy=id_copy, sibling_margin=sibling_margin, id_input=id_input)


def validate_partial_date(value: str, precision: str | None = None) -> tuple[str, str]:
    """Validate an ISO partial date (`YYYY`, `YYYY-MM`, or `YYYY-MM-DD`) and its precision (`day`, `month`, `year`, or
    `circa`). Returns `(normalised_date, precision)` or raises ValueError."""
    raw = value.strip()
    m = _PARTIAL_DATE_RE.match(raw)
    if not m:
        raise ValueError(f"invalid partial date {value!r}: expected YYYY, YYYY-MM or YYYY-MM-DD")
    y_s, mo_s, d_s = m.groups()
    y = int(y_s)
    if not (1 <= y <= 9999):
        raise ValueError(f"year out of range in {value!r}")
    if mo_s is not None:
        mo = int(mo_s)
        if not (1 <= mo <= 12):
            raise ValueError(f"month out of range in {value!r}")
        if d_s is not None:
            datetime.date(y, mo, int(d_s))  # validates day for the month and leap years
            inferred = "day"
        else:
            inferred = "month"
    else:
        inferred = "year"
    if precision is None or precision == "":
        return raw, inferred
    if precision not in PARTIAL_DATE_PRECISIONS:
        raise ValueError(f"invalid date precision {precision!r}: expected one of {PARTIAL_DATE_PRECISIONS}")
    if precision != "circa" and precision != inferred:
        raise ValueError(f"date {raw!r} has {inferred} format, which does not match precision {precision!r}")
    return raw, precision


def _partial_date_bounds(raw: str) -> tuple[datetime.date, datetime.date]:
    parts = [int(p) for p in raw.split("-")]
    if len(parts) == 1:
        return datetime.date(parts[0], 1, 1), datetime.date(parts[0], 12, 31)
    if len(parts) == 2:
        return datetime.date(parts[0], parts[1], 1), datetime.date(
            parts[0], parts[1], calendar.monthrange(parts[0], parts[1])[1]
        )
    d = datetime.date(parts[0], parts[1], parts[2])
    return d, d


def _validate_dated_field(out: Json, prefix: str) -> str | None:
    date_key, prec_key, src_key = f"{prefix}_date", f"{prefix}_precision", f"{prefix}_source"
    raw_date = out.get(date_key)
    raw_prec = out.get(prec_key)
    cleaned_date: str | None = None
    if raw_date is None or raw_date == "":
        if raw_prec is not None and raw_prec != "":
            raise ValueError(f"{prec_key} requires {date_key}")
        out.pop(date_key, None)
        out.pop(prec_key, None)
    else:
        if not isinstance(raw_date, str):
            raise ValueError(f"{date_key} must be a string")
        if raw_prec is not None and not isinstance(raw_prec, str):
            raise ValueError(f"{prec_key} must be a string")
        d, p = validate_partial_date(raw_date, raw_prec)
        out[date_key] = d
        out[prec_key] = p
        cleaned_date = d

    raw_src = out.get(src_key)
    if raw_src is None or raw_src == "":
        out.pop(src_key, None)
    else:
        if not isinstance(raw_src, str) or raw_src not in DATE_SOURCES:
            raise ValueError(f"invalid {src_key} {raw_src!r}: expected one of {DATE_SOURCES}")
    return cleaned_date


def validate_identity_fields(fields: Mapping[str, Any]) -> Json:
    """Validate the shared profile keys in an identity's `fields` (`birth_date`, `birth_precision`, `birth_source`,
    `death_date`, `death_precision`, `death_source`, `relatives`, `consent`), leaving any other keys untouched.
    Returns a cleaned copy."""
    out: Json = dict(fields)
    birth = _validate_dated_field(out, "birth")
    death = _validate_dated_field(out, "death")
    if birth is not None and death is not None and _partial_date_bounds(birth)[0] > _partial_date_bounds(death)[1]:
        raise ValueError(f"death_date {death!r} cannot be before birth_date {birth!r}")

    if "relatives" in out:
        rels = out["relatives"]
        if rels is None:
            out.pop("relatives", None)
        else:
            if not isinstance(rels, list):
                raise ValueError("relatives must be a list")
            cleaned: list[Json] = []
            seen: set[tuple[int, str]] = set()
            for item in cast("list[Any]", rels):
                if not isinstance(item, dict):
                    raise ValueError("each relative must be an object with identity_id and relation")
                d = cast("Json", item)
                rid = d.get("identity_id")
                rel = d.get("relation")
                if isinstance(rid, bool) or not isinstance(rid, int) or rid <= 0:
                    raise ValueError(f"invalid relative identity_id {rid!r}")
                if not isinstance(rel, str) or rel not in RELATIONS:
                    raise ValueError(f"invalid relation {rel!r}: expected one of {RELATIONS}")
                key = (rid, rel)
                if key not in seen:
                    seen.add(key)
                    cleaned.append({"identity_id": rid, "relation": rel})
            out["relatives"] = cleaned

    if "consent" in out:
        consent = out["consent"]
        if consent is None:
            out.pop("consent", None)
        else:
            if not isinstance(consent, dict):
                raise ValueError("consent must be an object")
            cd = dict(cast("Json", consent))
            if "allow_compose" in cd and not isinstance(cd["allow_compose"], bool):
                raise ValueError("consent.allow_compose must be a boolean")
            out["consent"] = cd

    return out


def _q(**params: object) -> str:
    """A query string of the params that are set (lists repeat the key)."""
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


@dataclass(frozen=True)
class StoredFace:
    """A face in the store: its box in the original picture's upright pixels, and whom it is assigned to (the newest
    decision that was not undone; None when nobody yet)."""

    id: int
    image_id: int
    box: Box
    det_score: float
    kps: list[list[float]] = field(default_factory=lambda: [])
    pose: list[float] = field(default_factory=lambda: [])
    identity_id: int | None = None
    status: str | None = None
    raw: Json = field(default_factory=lambda: {}, repr=False)
    width_px: float = field(default=0.0, kw_only=True)
    height_px: float = field(default=0.0, kw_only=True)
    iod_px: float | None = field(default=None, kw_only=True)

    @classmethod
    def from_json(cls, d: Json) -> StoredFace:
        b = [float(x) for x in _list(d.get("box"))]
        kps = [[float(c) for c in _list(p)] for p in _list(d.get("kps"))]
        w_calc, h_calc, iod_calc = face_geometry(b, kps)
        w = float(d["width_px"]) if d.get("width_px") is not None else w_calc
        h = float(d["height_px"]) if d.get("height_px") is not None else h_calc
        iod = float(d["iod_px"]) if d.get("iod_px") is not None else iod_calc
        return cls(
            id=int(d["id"]),
            image_id=int(d["image_id"]),
            box=(b[0], b[1], b[2], b[3]),
            det_score=float(d.get("det_score") or 0.0),
            kps=kps,
            pose=[float(x) for x in _list(d.get("pose"))],
            identity_id=None if d.get("identity_id") is None else int(d["identity_id"]),
            status=d.get("status"),
            width_px=w,
            height_px=h,
            iod_px=iod,
            raw=d,
        )


@dataclass(frozen=True)
class IndexedImage:
    """A picture an app indexed: where its original is (`path`, `url`), its tags, and the faces found in it."""

    id: int
    app: str
    ref: str
    path: str | None
    url: str | None
    tags: list[str]
    width: int
    height: int
    faces: list[StoredFace]
    raw: Json = field(default_factory=lambda: {}, repr=False)
    taken_at: float | None = field(default=None, kw_only=True)
    capture_type: str | None = field(default=None, kw_only=True)
    taken_precision: str | None = field(default=None, kw_only=True)
    taken_source: str | None = field(default=None, kw_only=True)

    @classmethod
    def from_json(cls, d: Json) -> IndexedImage:
        return cls(
            id=int(d["id"]),
            app=str(d["app"]),
            ref=str(d["ref"]),
            path=d.get("path"),
            url=d.get("url"),
            tags=[str(t) for t in _list(d.get("tags"))],
            width=int(d.get("width") or 0),
            height=int(d.get("height") or 0),
            faces=[StoredFace.from_json(f) for f in _list(d.get("faces"))],
            taken_at=None if d.get("taken_at") is None else float(d["taken_at"]),
            capture_type=d.get("capture_type"),
            taken_precision=d.get("taken_precision"),
            taken_source=d.get("taken_source"),
            raw=d,
        )


@dataclass(frozen=True)
class Hit:
    face: StoredFace
    distance: float
    app: str
    ref: str
    raw: Json = field(default_factory=lambda: {}, repr=False)

    @classmethod
    def from_json(cls, d: Json) -> Hit:
        return cls(StoredFace.from_json(_dict(d["face"])), float(d["distance"]), str(d["app"]), str(d["ref"]), d)


@dataclass(frozen=True)
class Identity:
    """One person. `fields` is what the asking app sees (the global fields with its own laid over them), `name` the
    same for the name; `global_fields` and `apps` (app -> its own fields and its key for the person) are the parts."""

    id: int
    name: str | None
    fields: Json
    global_fields: Json
    apps: dict[str, Json]
    merged_into: int | None
    faces: int
    raw: Json = field(default_factory=lambda: {}, repr=False)

    @classmethod
    def from_json(cls, d: Json) -> Identity:
        return cls(
            id=int(d["id"]),
            name=d.get("name"),
            fields=_dict(d.get("fields")),
            global_fields=_dict(d.get("global_fields")),
            apps={str(k): _dict(v) for k, v in _dict(d.get("apps")).items()},
            merged_into=None if d.get("merged_into") is None else int(d["merged_into"]),
            faces=int(d.get("faces") or 0),
            raw=d,
        )


@dataclass(frozen=True)
class Cluster:
    faces: list[int]
    size: int
    raw: Json = field(default_factory=lambda: {}, repr=False)

    @classmethod
    def from_json(cls, d: Json) -> Cluster:
        f = [int(x) for x in _list(d.get("faces"))]
        return cls(f, int(d.get("size") or len(f)), d)


@dataclass(frozen=True)
class Suggested:
    """The known person a group of tracks looks like, and the share of its nearest confirmed faces that are theirs."""

    identity_id: int
    name: str | None
    share: float


@dataclass(frozen=True)
class TrackGroup:
    """Tracks (the app's keys) that look like one person, and who that may be (`group_tracks`)."""

    tracks: list[str]
    size: int
    suggested: Suggested | None = None
    raw: Json = field(default_factory=lambda: {}, repr=False)

    @classmethod
    def from_json(cls, d: Json) -> TrackGroup:
        keys = [str(k) for k in _list(d.get("tracks"))]
        s = d.get("suggested")
        who = None
        if isinstance(s, dict):
            s = cast("Json", s)
            who = Suggested(int(s["identity_id"]), s.get("name"), float(s.get("share") or 0.0))
        return cls(keys, int(d.get("size") or len(keys)), who, d)


@dataclass(frozen=True)
class TrackGroups:
    """`group_tracks`' answer: the groups, and the tracks left out because none of their faces is over the bar."""

    groups: list[TrackGroup]
    hidden: list[str]
    model: str | None = None

    @classmethod
    def from_json(cls, d: Json) -> TrackGroups:
        return cls(
            [TrackGroup.from_json(_dict(g)) for g in _list(d.get("groups"))],
            [str(k) for k in _list(d.get("hidden"))],
            d.get("model"),
        )


@dataclass(frozen=True)
class MergeSuggestion:
    a: int
    b: int
    distance: float
    raw: Json = field(default_factory=lambda: {}, repr=False)

    @classmethod
    def from_json(cls, d: Json) -> MergeSuggestion:
        return cls(int(d["a"]), int(d["b"]), float(d["distance"]), d)


def index(
    app: str,
    ref: str,
    path: str,
    *,
    tags: Sequence[str] = (),
    url: str | None = None,
    taken_at: float | None = None,
    capture_type: str | None = None,
    taken_precision: str | None = None,
    taken_source: str | None = None,
    priority: models.Priority = "low",
    det_thresh: float | None = None,
    faces: Sequence[Mapping[str, Any]] | None = None,
    model: str | None = None,
    width: int | None = None,
    height: int | None = None,
    timeout: float = 600,
) -> IndexedImage:
    """Detect, embed and store the faces of one picture (`ref` is the app's own key for it: a sha256, a photo id,
    `clip:frame`). Indexing the same `ref` again with the same model settings answers the stored picture without a
    job. `faces` gives detections already made (an import of embeddings made with `model`, boxes in the picture's own
    pixels), and then no job runs; `width` and `height` are the picture's, read from the file when not given."""
    body: Json = {
        "app": app,
        "ref": ref,
        "path": path,
        "url": url,
        "tags": list(tags),
        "taken_at": taken_at,
        "priority": priority,
        "det_thresh": det_thresh,
        "faces": None if faces is None else [dict(f) for f in faces],
        "model": model,
        "width": width,
        "height": height,
    }
    if capture_type is not None:
        body["capture_type"] = capture_type
    if taken_precision is not None:
        body["taken_precision"] = taken_precision
    if taken_source is not None:
        body["taken_source"] = taken_source
    return IndexedImage.from_json(models.request("POST", "/api/faces/images", body, timeout=timeout))


def image(image_id: int) -> IndexedImage:
    return IndexedImage.from_json(models.request("GET", f"/api/faces/images/{int(image_id)}"))


def images(app: str | None = None, *, tag: str | None = None, page: int = 500) -> Iterator[IndexedImage]:
    """Every picture `app` indexed (only those carrying `tag`, when given), newest first, with their faces and whom
    each is assigned to: read a page at a time, so a long list is not held at once."""
    before: object = None
    while True:
        d = models.request("GET", "/api/faces/images" + _q(app=app, tag=tag, limit=page, before=before))
        yield from (IndexedImage.from_json(i) for i in _list(d.get("items")))
        before = d.get("next")
        if not before:
            return


def find_image(app: str, ref: str) -> IndexedImage | None:
    """The picture `app` indexed as `ref`, or None."""
    items = _list(models.request("GET", "/api/faces/images" + _q(app=app, ref=ref)).get("items"))
    return IndexedImage.from_json(items[0]) if items else None


def save_embeddings(
    model: str,
    items: Sequence[Mapping[str, Any]],
    *,
    settings_hash: str | None = None,
    timeout: float = 120,
) -> int:
    """Upsert embeddings (and optional quality `norm`) for existing faces under `model` (`POST /api/faces/embeddings`).
    Each item is `{face_id, embedding, norm?}`. Returns the number of saved embeddings."""
    body: Json = {
        "model": model,
        "items": [dict(it) for it in items],
        "settings_hash": settings_hash,
    }
    return int(models.request("POST", "/api/faces/embeddings", body, timeout=timeout)["saved"])


def search(
    *,
    app: str,
    face_id: int | None = None,
    embedding: Sequence[float] | None = None,
    path: str | None = None,
    k: int = 20,
    tags: Sequence[str] | None = None,
    include: Sequence[str] = (),
    named: bool | None = None,
    max_distance: float | None = None,
) -> list[Hit]:
    """The faces nearest one face (`face_id`), an embedding, or the largest face in a picture (`path`), closest
    first. `named` True or False keeps only faces with or without a confirmed person."""
    body = {
        "app": app,
        "face_id": face_id,
        "embedding": None if embedding is None else list(embedding),
        "path": path,
        "k": k,
        "tags": None if tags is None else list(tags),
        "include": list(include),
        "named": named,
        "max_distance": max_distance,
    }
    return [Hit.from_json(h) for h in _list(models.request("POST", "/api/faces/search", body).get("hits"))]


def cluster(
    *,
    app: str,
    tags: Sequence[str] | None = None,
    include: Sequence[str] = (),
    threshold: float | None = None,
    min_size: int = 2,
    limit: int = 5000,
    min_score: float | None = None,
) -> list[Cluster]:
    """Faces with no confirmed person, grouped (average linkage on cosine distance, `threshold` from the service's
    default for the model when None), largest group first. `limit` caps how many faces are grouped (the newest)."""
    body = {
        "app": app,
        "tags": None if tags is None else list(tags),
        "include": list(include),
        "threshold": threshold,
        "min_size": min_size,
        "limit": limit,
        "min_score": min_score,
    }
    return [Cluster.from_json(c) for c in _list(models.request("POST", "/api/faces/cluster", body).get("clusters"))]


def group_tracks(
    tracks: Mapping[str, Sequence[float]],
    *,
    app: str,
    faces: Mapping[str, Sequence[int]] | None = None,
    apart: Iterable[tuple[str, str]] = (),
    threshold: float | None = None,
    tags: Sequence[str] | None = None,
    include: Sequence[str] = (),
    model: str | None = None,
) -> TrackGroups:
    """A video's face tracks (key -> the track's embedding, `models.FaceTracks`) grouped into people, largest group
    first, never two tracks `apart` (seen in the same frame) in one group; each group with the known person the
    confirmed faces nearest it agree on (`suggested`), searched in `tags` and `include` as `search` does. `faces`
    names each track's stills as stored (`index`): a track none of whose faces is over the store's bar is answered in
    `hidden`, not grouped. Nothing is stored: the app keeps its tracks and indexes their stills to have them named."""
    body = {
        "app": app,
        "tracks": [
            {"key": str(k), "embedding": [float(x) for x in v], "faces": [int(f) for f in (faces or {}).get(k, ())]}
            for k, v in tracks.items()
        ],
        "apart": [[str(a), str(b)] for a, b in apart],
        "threshold": threshold,
        "tags": None if tags is None else list(tags),
        "include": list(include),
        "model": model,
    }
    return TrackGroups.from_json(models.request("POST", "/api/faces/group-tracks", body))


def identities(*, app: str | None = None, q: str | None = None, limit: int = 200) -> list[Identity]:
    d = models.request("GET", "/api/identities" + _q(app=app, q=q, limit=limit))
    return [Identity.from_json(i) for i in _list(d.get("items"))]


def identity(identity_id: int, *, app: str | None = None) -> Identity:
    """One person as `app` sees it (a merged one answers the identity it was merged into)."""
    return Identity.from_json(models.request("GET", f"/api/identities/{int(identity_id)}" + _q(app=app)))


def create_identity(
    *,
    name: str | None = None,
    fields: Mapping[str, Any] | None = None,
    app: str | None = None,
    app_fields: Mapping[str, Any] | None = None,
    app_ref: str | None = None,
) -> Identity:
    body = {
        "name": name,
        "fields": dict(fields or {}),
        "app": app,
        "app_fields": None if app_fields is None else dict(app_fields),
        "app_ref": app_ref,
    }
    return Identity.from_json(models.request("POST", "/api/identities", body))


def update_identity(identity_id: int, *, name: str | None = None, fields: Mapping[str, Any] | None = None) -> Identity:
    """Change the global name or fields (fields are merged in; a None value removes that field)."""
    body = {"name": name, "fields": None if fields is None else dict(fields)}
    return Identity.from_json(models.request("PATCH", f"/api/identities/{int(identity_id)}", body))


def set_app_fields(identity_id: int, app: str, fields: Mapping[str, Any], *, app_ref: str | None = None) -> Identity:
    """Replace `app`'s own fields for this person (they override the global fields when `app` reads), and its key
    for the person (`app_ref`: a bright-horizons child id, strata-360's `me`)."""
    body = {"fields": dict(fields), "app_ref": app_ref}
    return Identity.from_json(
        models.request("PUT", f"/api/identities/{int(identity_id)}/apps/{urllib.parse.quote(app, safe='')}", body)
    )


def find_identity(app: str, app_ref: str) -> Identity | None:
    """The person `app` knows as `app_ref`, or None."""
    items = _list(models.request("GET", "/api/identities" + _q(app=app, app_ref=app_ref)).get("items"))
    return Identity.from_json(items[0]) if items else None


def assign(
    face_ids: Sequence[int],
    identity_id: int | None,
    *,
    app: str,
    status: Status = "confirmed",
    source: str = "human",
    confidence: float | None = None,
    note: str | None = None,
) -> int:
    """Record that these faces are (or, `rejected`, are not) this person, as one batch; returns the batch id for
    `undo`. `identity_id` None with `rejected` says a face is not a face at all."""
    body = {
        "face_ids": [int(f) for f in face_ids],
        "identity_id": identity_id,
        "app": app,
        "status": status,
        "source": source,
        "confidence": confidence,
        "note": note,
    }
    return int(models.request("POST", "/api/faces/assign", body)["batch"])


def undo(batch_id: int) -> None:
    models.request("POST", f"/api/faces/batches/{int(batch_id)}/undo", {})


def merge(identity_id: int, into: int, *, app: str) -> Identity:
    """Merge one person into another (a person decides: the service never merges on its own). Undone by `unmerge`."""
    return Identity.from_json(
        models.request("POST", f"/api/identities/{int(identity_id)}/merge", {"into": int(into), "app": app})
    )


def unmerge(identity_id: int) -> Identity:
    return Identity.from_json(models.request("POST", f"/api/identities/{int(identity_id)}/unmerge", {}))


def not_same(a: int, b: int) -> None:
    """Two people a person has said are different: never suggested for a merge again."""
    models.request("POST", "/api/identities/not-same", {"a": int(a), "b": int(b)})


@dataclass(frozen=True)
class DoubtfulFace:
    """A confirmed face that looks doubtful (`check`): far from the centre of the person's faces (`distance`, cosine), or nearer another
    person's centre (`margin` above 0, with that person in `closer_to`; `margin` is None when nobody else had enough faces to compare)."""

    face: StoredFace
    distance: float
    margin: float | None
    closer_to: int | None

    @classmethod
    def from_json(cls, d: Json) -> DoubtfulFace:
        return cls(
            face=StoredFace.from_json(d),
            distance=float(d.get("distance") or 0.0),
            margin=None if d.get("margin") is None else float(d["margin"]),
            closer_to=None if d.get("closer_to") is None else int(d["closer_to"]),
        )


def merge_suggestions(*, limit: int = 50) -> list[MergeSuggestion]:
    d = models.request("GET", "/api/identities/merge-suggestions" + _q(limit=limit))
    return [MergeSuggestion.from_json(s) for s in _list(d.get("items"))]


def check(identity_id: int, *, limit: int = 48, timeout: float = 60) -> list[DoubtfulFace]:
    """A person's confirmed faces that look doubtful, the most doubtful first (`GET /api/identities/{id}/check`; strata-models 2026-12-16).
    Nothing is changed: reject a face with `assign(..., status="rejected")`."""
    d = models.request("GET", f"/api/identities/{int(identity_id)}/check" + _q(limit=limit), timeout=timeout)
    return [DoubtfulFace.from_json(f) for f in _list(d.get("items"))]


def set_tag(tag: str, *, opt_in: bool, share_named: bool | None = None) -> None:
    """Marks a tag opt-in or not. `share_named` (strata-models 2026-11-28) lets an opt-in tag's faces that a person confirmed
    for someone count in every search all the same (its other faces stay out); None leaves it as it was."""
    body: dict[str, bool] = {"opt_in": opt_in}
    if share_named is not None:
        body["share_named"] = share_named
    models.request("PUT", f"/api/faces/tags/{urllib.parse.quote(tag, safe='')}", body)


def tags() -> list[Json]:
    """Every tag with its picture count and whether it is opt-in."""
    return [_dict(t) for t in _list(models.request("GET", "/api/faces/tags").get("items"))]


def crop_url(face_id: int, px: int = 160, pad: float = 1.6) -> str:
    """Where a face's crop is served (a cached WebP), for an app's own page to show."""
    return f"{models.url()}/api/faces/{int(face_id)}/crop" + _q(px=px, pad=pad)


def picture_url(image_id: int) -> str:
    """Where the stored medium copy of an indexed picture is served (1600 px WebP), to show a face in its picture."""
    return f"{models.url()}/api/faces/images/{int(image_id)}/picture"


@dataclass(frozen=True)
class SelectedReference:
    """One reference face chosen by `select_references` (`POST /api/identities/{id}/references`) for reference-guided
    face restoration (C4): quality, native inter-ocular distance, age gap from the target, and normalised weight."""

    face_id: int
    image_id: int
    path: str | None
    taken_at: float | None
    age_gap_years: float | None
    norm: float | None
    iod_px: float | None
    score: float
    weight: float
    pose: list[float] = field(default_factory=lambda: [])
    box: list[float] = field(default_factory=lambda: [])
    kps: list[list[float]] = field(default_factory=lambda: [])
    raw: Json = field(default_factory=lambda: {}, repr=False, compare=False)

    @classmethod
    def from_json(cls, d: Json) -> SelectedReference:
        kps = [[float(v) for v in cast("Sequence[Any]", p)] for p in cast("list[Any]", d.get("kps") or [])]
        return cls(
            face_id=int(d["face_id"]),
            image_id=int(d["image_id"]),
            path=str(d["path"]) if d.get("path") is not None else None,
            taken_at=float(d["taken_at"]) if d.get("taken_at") is not None else None,
            age_gap_years=float(d["age_gap_years"]) if d.get("age_gap_years") is not None else None,
            norm=float(d["norm"]) if d.get("norm") is not None else None,
            iod_px=float(d["iod_px"]) if d.get("iod_px") is not None else None,
            score=float(d.get("score") or 0.0),
            weight=float(d.get("weight") or 0.0),
            pose=[float(x) for x in cast("Sequence[Any]", d.get("pose") or [])],
            box=[float(x) for x in cast("Sequence[Any]", d.get("box") or [])],
            kps=kps,
            raw=d,
        )


@dataclass(frozen=True)
class ReferenceBundle:
    """Result of `select_references`: whether composition is allowed by identity consent (`allowed`, `reason`) and the
    ranked, deduplicated, pose-diverse reference faces."""

    identity_id: int
    allowed: bool
    reason: str | None
    references: list[SelectedReference]
    target_taken_at: float | None = None
    raw: Json = field(default_factory=lambda: {}, repr=False, compare=False)

    @classmethod
    def from_json(cls, d: Json) -> ReferenceBundle:
        return cls(
            identity_id=int(d["identity_id"]),
            allowed=bool(d.get("allowed", True)),
            reason=str(d["reason"]) if d.get("reason") is not None else None,
            references=[SelectedReference.from_json(_dict(r)) for r in _list(d.get("references"))],
            target_taken_at=float(d["target_taken_at"]) if d.get("target_taken_at") is not None else None,
            raw=d,
        )


def select_references(
    identity_id: int,
    *,
    target_taken_at: float | None = None,
    k: int = 5,
    max_age_gap_years: float | None = None,
    min_iod_px: float | None = None,
    min_norm: float | None = None,
    exclude_image_ids: Sequence[int] = (),
    exclude_refs: Sequence[str] = (),
    exclude_day_window_s: float | None = None,
    tags: Sequence[str] | None = None,
    include: Sequence[str] = (),
    timeout: float = 60,
) -> ReferenceBundle:
    """Select verified, consent-checked, deduplicated, age- and pose-weighted reference faces for `identity_id`
    (`POST /api/identities/{identity_id}/references`)."""
    body: Json = {"k": int(k)}
    if target_taken_at is not None:
        body["target_taken_at"] = float(target_taken_at)
    if max_age_gap_years is not None:
        body["max_age_gap_years"] = float(max_age_gap_years)
    if min_iod_px is not None:
        body["min_iod_px"] = float(min_iod_px)
    if min_norm is not None:
        body["min_norm"] = float(min_norm)
    if exclude_image_ids:
        body["exclude_image_ids"] = [int(i) for i in exclude_image_ids]
    if exclude_refs:
        body["exclude_refs"] = [str(r) for r in exclude_refs]
    if exclude_day_window_s is not None:
        body["exclude_day_window_s"] = float(exclude_day_window_s)
    if tags is not None:
        body["tags"] = list(tags)
    if include:
        body["include"] = list(include)
    return ReferenceBundle.from_json(
        models.request("POST", f"/api/identities/{int(identity_id)}/references", body, timeout=timeout)
    )


def set_face_ages(
    items: Sequence[Mapping[str, Any]],
    *,
    app: str,
    timeout: float = 60,
) -> int:
    """Record append-only age assertions or model guesses on existing faces (`POST /api/faces/ages`).
    Each item is `{face_id, age_years, age_min?, age_max?, source?: 'human'|'model', model?, confidence?, note?}`.
    Human confirmations take precedence over model guesses. Returns the number of saved assertions."""
    body: Json = {"app": app, "items": [dict(it) for it in items]}
    return int(models.request("POST", "/api/faces/ages", body, timeout=timeout)["saved"])
