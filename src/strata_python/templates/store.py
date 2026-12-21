"""SQLAlchemy Core tables and immutable versioned store for DB-backed round templates (`strata-python[db]`).

Runtime templates live in the app database, not Git: `round_templates` holds the mutable lifecycle pointer
(`status`, `live_version`), `round_template_versions` stores append-only revisions with SHA-256 `content_hash`, and
`input_snapshots` pins upstream exports (`curriculum_bundle`, `etch_manifest`, `wordlist:*`, etc.)."""

from __future__ import annotations

import datetime
import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, cast

from sqlalchemy import (
    Column,
    DateTime,
    ForeignKey,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    func,
    insert,
    select,
    update,
)
from sqlalchemy.engine import Engine, Row

from strata_python.templates.model import STATUSES, RoundTemplate, TemplateAuthor, TemplateStatus
from strata_python.templates.overlay import (
    OverlayKind,
    TemplateOverlay,
    overlay_content_hash,
    overlay_manifest,
    overlay_manifest_hash,
)
from strata_python.templates.verify import content_hash


def _utc(dt: datetime.datetime) -> datetime.datetime:
    return dt.replace(tzinfo=datetime.UTC) if dt.tzinfo is None else dt.astimezone(datetime.UTC)


def _now() -> datetime.datetime:
    return datetime.datetime.now(datetime.UTC)


@dataclass(frozen=True)
class TemplateTables:
    templates: Table
    versions: Table
    snapshots: Table


def templates_tables(metadata: MetaData, prefix: str = "round") -> TemplateTables:
    """Create `{prefix}_templates`, `{prefix}_template_versions`, and `input_snapshots` tables on `metadata`."""
    tpl_name = f"{prefix}_templates"
    ver_name = f"{prefix}_template_versions"
    snap_name = "input_snapshots" if prefix == "round" else f"{prefix}_input_snapshots"

    templates = Table(
        tpl_name,
        metadata,
        Column("id", String(120), primary_key=True),
        Column("status", String(16), nullable=False),
        Column("live_version", Integer, nullable=True),
        Column("latest_version", Integer, nullable=False),
        Column("created_at", DateTime(timezone=True), nullable=False),
        Column("updated_at", DateTime(timezone=True), nullable=False),
        Column("note", String(300), nullable=False, default=""),
    )
    versions = Table(
        ver_name,
        metadata,
        Column("template_id", String(120), ForeignKey(f"{tpl_name}.id", ondelete="CASCADE"), primary_key=True),
        Column("version", Integer, primary_key=True),
        Column("content_hash", String(64), nullable=False),
        Column("spec", Text, nullable=False),
        Column("author", String(24), nullable=False),
        Column("author_run_id", String(64), nullable=True),
        Column("review_summary", Text, nullable=True),
        Column("created_at", DateTime(timezone=True), nullable=False),
    )
    snapshots = Table(
        snap_name,
        metadata,
        Column("source", String(40), primary_key=True),
        Column("version_hash", String(64), primary_key=True),
        Column("fetched_at", DateTime(timezone=True), nullable=False),
        Column("meta", Text, nullable=False),
        Column("payload", Text, nullable=False),
    )
    return TemplateTables(templates, versions, snapshots)


@dataclass(frozen=True)
class StoredTemplate:
    id: str
    status: TemplateStatus
    live_version: int | None
    latest_version: int
    created_at: datetime.datetime
    updated_at: datetime.datetime
    note: str


@dataclass(frozen=True)
class StoredVersion:
    template_id: str
    version: int
    content_hash: str
    spec: RoundTemplate
    author: str
    author_run_id: str | None
    review_summary: dict[str, Any] | None
    created_at: datetime.datetime


@dataclass(frozen=True)
class StoredSnapshot:
    source: str
    version_hash: str
    fetched_at: datetime.datetime
    meta: dict[str, Any]
    payload: Any


def _row_template(r: Row[Any]) -> StoredTemplate:
    return StoredTemplate(
        id=str(r.id),
        status=cast("TemplateStatus", str(r.status)),
        live_version=None if r.live_version is None else int(r.live_version),
        latest_version=int(r.latest_version),
        created_at=_utc(r.created_at),
        updated_at=_utc(r.updated_at),
        note=str(r.note),
    )


def _row_version(r: Row[Any]) -> StoredVersion:
    return StoredVersion(
        template_id=str(r.template_id),
        version=int(r.version),
        content_hash=str(r.content_hash),
        spec=RoundTemplate.model_validate_json(str(r.spec)),
        author=str(r.author),
        author_run_id=None if r.author_run_id is None else str(r.author_run_id),
        review_summary=None if r.review_summary is None else cast("dict[str, Any]", json.loads(str(r.review_summary))),
        created_at=_utc(r.created_at),
    )


def _row_snapshot(r: Row[Any]) -> StoredSnapshot:
    return StoredSnapshot(
        source=str(r.source),
        version_hash=str(r.version_hash),
        fetched_at=_utc(r.fetched_at),
        meta=cast("dict[str, Any]", json.loads(str(r.meta))),
        payload=json.loads(str(r.payload)),
    )


class TemplateStore:
    """Append-only versioned store over `TemplateTables`, compatible with SQLite and Postgres."""

    def __init__(self, engine: Engine, tables: TemplateTables) -> None:
        self.engine = engine
        self.t = tables

    def save_version(
        self,
        spec: RoundTemplate,
        *,
        author: TemplateAuthor = "human",
        author_run_id: str | None = None,
        review_summary: Mapping[str, Any] | None = None,
        note: str | None = None,
        at: datetime.datetime | None = None,
    ) -> StoredVersion:
        """Append the next immutable revision for `spec.id`."""
        now = _utc(at) if at is not None else _now()
        digest = content_hash(spec)
        spec_json = spec.model_dump_json()
        summary_json = None if review_summary is None else json.dumps(dict(review_summary), sort_keys=True)
        with self.engine.begin() as c:
            row = c.execute(select(self.t.templates).where(self.t.templates.c.id == spec.id)).first()
            if row is None:
                version = 1
                c.execute(
                    insert(self.t.templates).values(
                        id=spec.id,
                        status="draft",
                        live_version=None,
                        latest_version=version,
                        created_at=now,
                        updated_at=now,
                        note=note or "",
                    )
                )
            else:
                if row.status == "retired":
                    raise ValueError(f"Template {spec.id!r} is retired and cannot accept new revisions.")
                version = int(row.latest_version) + 1
                values: dict[str, Any] = {"latest_version": version, "updated_at": now}
                if note is not None:
                    values["note"] = note
                c.execute(update(self.t.templates).where(self.t.templates.c.id == spec.id).values(**values))
            c.execute(
                insert(self.t.versions).values(
                    template_id=spec.id,
                    version=version,
                    content_hash=digest,
                    spec=spec_json,
                    author=author,
                    author_run_id=author_run_id,
                    review_summary=summary_json,
                    created_at=now,
                )
            )
        return StoredVersion(
            template_id=spec.id,
            version=version,
            content_hash=digest,
            spec=spec,
            author=author,
            author_run_id=author_run_id,
            review_summary=None if review_summary is None else dict(review_summary),
            created_at=now,
        )

    def get_template(self, template_id: str) -> StoredTemplate | None:
        with self.engine.connect() as c:
            row = c.execute(select(self.t.templates).where(self.t.templates.c.id == template_id)).first()
        return None if row is None else _row_template(row)

    def list_templates(self, *, status: TemplateStatus | None = None) -> list[StoredTemplate]:
        stmt = select(self.t.templates).order_by(self.t.templates.c.id)
        if status is not None:
            stmt = stmt.where(self.t.templates.c.status == status)
        with self.engine.connect() as c:
            return [_row_template(r) for r in c.execute(stmt)]

    def get_version(self, template_id: str, version: int) -> StoredVersion | None:
        with self.engine.connect() as c:
            row = c.execute(
                select(self.t.versions).where(
                    self.t.versions.c.template_id == template_id,
                    self.t.versions.c.version == version,
                )
            ).first()
        return None if row is None else _row_version(row)

    def list_versions(self, template_id: str) -> list[StoredVersion]:
        with self.engine.connect() as c:
            rows = c.execute(
                select(self.t.versions)
                .where(self.t.versions.c.template_id == template_id)
                .order_by(self.t.versions.c.version)
            )
            return [_row_version(r) for r in rows]

    def publish(
        self,
        template_id: str,
        version: int,
        *,
        review_summary: Mapping[str, Any] | None = None,
        note: str | None = None,
        at: datetime.datetime | None = None,
    ) -> StoredTemplate:
        """Promote `version` to `live_version` and mark the template `live`."""
        now = _utc(at) if at is not None else _now()
        with self.engine.begin() as c:
            tpl = c.execute(select(self.t.templates).where(self.t.templates.c.id == template_id)).first()
            if tpl is None:
                raise KeyError(f"Unknown template {template_id!r}.")
            if tpl.status == "retired":
                raise ValueError(f"Template {template_id!r} is retired and cannot be published.")
            ver = c.execute(
                select(self.t.versions).where(
                    self.t.versions.c.template_id == template_id,
                    self.t.versions.c.version == version,
                )
            ).first()
            if ver is None:
                raise KeyError(f"Template {template_id!r} has no version {version}.")
            values: dict[str, Any] = {"status": "live", "live_version": version, "updated_at": now}
            if note is not None:
                values["note"] = note
            c.execute(update(self.t.templates).where(self.t.templates.c.id == template_id).values(**values))
            if review_summary is not None and ver.review_summary is None:
                c.execute(
                    update(self.t.versions)
                    .where(
                        self.t.versions.c.template_id == template_id,
                        self.t.versions.c.version == version,
                    )
                    .values(review_summary=json.dumps(dict(review_summary), sort_keys=True))
                )
            updated = c.execute(select(self.t.templates).where(self.t.templates.c.id == template_id)).one()
        return _row_template(updated)

    def set_status(
        self,
        template_id: str,
        status: TemplateStatus,
        *,
        note: str | None = None,
        at: datetime.datetime | None = None,
    ) -> StoredTemplate:
        """Move a template's lifecycle status (`draft`, `reviewed`, `live`, `retired`)."""
        if status not in STATUSES:
            raise ValueError(f"Template status must be one of {', '.join(STATUSES)}; not {status!r}.")
        now = _utc(at) if at is not None else _now()
        with self.engine.begin() as c:
            tpl = c.execute(select(self.t.templates).where(self.t.templates.c.id == template_id)).first()
            if tpl is None:
                raise KeyError(f"Unknown template {template_id!r}.")
            if tpl.status == "retired" and status != "retired":
                raise ValueError(f"Template {template_id!r} is retired and cannot change status.")
            if status == "live" and tpl.live_version is None:
                raise ValueError(f"Template {template_id!r} has no live_version; call publish() first.")
            values: dict[str, Any] = {"status": status, "updated_at": now}
            if note is not None:
                values["note"] = note
            c.execute(update(self.t.templates).where(self.t.templates.c.id == template_id).values(**values))
            updated = c.execute(select(self.t.templates).where(self.t.templates.c.id == template_id)).one()
        return _row_template(updated)

    def save_snapshot(
        self,
        source: str,
        version_hash: str,
        meta: Mapping[str, Any],
        payload: Any,
        *,
        at: datetime.datetime | None = None,
    ) -> StoredSnapshot:
        """Store an immutable input snapshot; repeat writes for the same `(source, version_hash)` return existing."""
        now = _utc(at) if at is not None else _now()
        with self.engine.begin() as c:
            existing = c.execute(
                select(self.t.snapshots).where(
                    self.t.snapshots.c.source == source,
                    self.t.snapshots.c.version_hash == version_hash,
                )
            ).first()
            if existing is not None:
                return _row_snapshot(existing)
            c.execute(
                insert(self.t.snapshots).values(
                    source=source,
                    version_hash=version_hash,
                    fetched_at=now,
                    meta=json.dumps(dict(meta), sort_keys=True),
                    payload=json.dumps(payload, sort_keys=True),
                )
            )
        return StoredSnapshot(
            source=source, version_hash=version_hash, fetched_at=now, meta=dict(meta), payload=payload
        )

    def get_snapshot(self, source: str, version_hash: str) -> StoredSnapshot | None:
        with self.engine.connect() as c:
            row = c.execute(
                select(self.t.snapshots).where(
                    self.t.snapshots.c.source == source,
                    self.t.snapshots.c.version_hash == version_hash,
                )
            ).first()
        return None if row is None else _row_snapshot(row)

    def latest_snapshot(self, source: str) -> StoredSnapshot | None:
        with self.engine.connect() as c:
            row = c.execute(
                select(self.t.snapshots)
                .where(self.t.snapshots.c.source == source)
                .order_by(self.t.snapshots.c.fetched_at.desc(), self.t.snapshots.c.version_hash.desc())
                .limit(1)
            ).first()
        return None if row is None else _row_snapshot(row)

    def export_release(
        self,
        release_id: str,
        *,
        app_version: str = "",
        created_at: datetime.datetime | None = None,
        include_drafts: bool = False,
    ) -> dict[str, Any]:
        """Export template versions and the latest snapshot per source as a portable D1/R2 bundle.

        When `include_drafts=False` (the default), exports only `live` templates with a `live_version`.
        When `include_drafts=True`, exports all non-retired templates (`live`, `reviewed`, `draft`), preserving
        `status`, `live_version`, and any newer unpublished `draft_versions` on live templates."""
        ts = _utc(created_at) if created_at is not None else _now()
        with self.engine.connect() as c:
            if include_drafts:
                rows = c.execute(
                    select(
                        self.t.templates.c.id,
                        self.t.templates.c.status,
                        self.t.templates.c.live_version,
                        self.t.templates.c.latest_version,
                    )
                    .where(self.t.templates.c.status != "retired")
                    .order_by(self.t.templates.c.id)
                ).all()
            else:
                rows = c.execute(
                    select(
                        self.t.templates.c.id,
                        self.t.templates.c.status,
                        self.t.templates.c.live_version,
                        self.t.templates.c.latest_version,
                    )
                    .where(self.t.templates.c.status == "live", self.t.templates.c.live_version.is_not(None))
                    .order_by(self.t.templates.c.id)
                ).all()
            templates_out: list[dict[str, Any]] = []
            for tid, status, live_ver, latest_ver in rows:
                target_ver = int(live_ver) if status == "live" and live_ver is not None else int(latest_ver)
                vr = c.execute(
                    select(self.t.versions).where(
                        self.t.versions.c.template_id == tid,
                        self.t.versions.c.version == target_ver,
                    )
                ).one()
                entry: dict[str, Any] = {
                    "template_id": str(vr.template_id),
                    "version": int(vr.version),
                    "content_hash": str(vr.content_hash),
                    "spec": json.loads(str(vr.spec)),
                }
                if include_drafts:
                    entry["status"] = str(status)
                    entry["live_version"] = None if live_ver is None else int(live_ver)
                    if status == "live" and live_ver is not None and int(latest_ver) > int(live_ver):
                        draft_rows = c.execute(
                            select(self.t.versions)
                            .where(
                                self.t.versions.c.template_id == tid,
                                self.t.versions.c.version > int(live_ver),
                            )
                            .order_by(self.t.versions.c.version)
                        ).all()
                        if draft_rows:
                            entry["draft_versions"] = [
                                {
                                    "version": int(dr.version),
                                    "content_hash": str(dr.content_hash),
                                    "spec": json.loads(str(dr.spec)),
                                }
                                for dr in draft_rows
                            ]
                templates_out.append(entry)
            sources = [str(s) for s in c.scalars(select(func.distinct(self.t.snapshots.c.source))).all()]
            snaps_out: dict[str, dict[str, Any]] = {}
            for src in sorted(sources):
                sr = c.execute(
                    select(self.t.snapshots)
                    .where(self.t.snapshots.c.source == src)
                    .order_by(self.t.snapshots.c.fetched_at.desc(), self.t.snapshots.c.version_hash.desc())
                    .limit(1)
                ).one()
                snaps_out[src] = {
                    "version_hash": str(sr.version_hash),
                    "meta": json.loads(str(sr.meta)),
                    "payload": json.loads(str(sr.payload)),
                }
        return {
            "release_id": release_id,
            "created_at": ts.isoformat(),
            "app_version": app_version,
            "templates": templates_out,
            "input_snapshots": snaps_out,
        }


@dataclass(frozen=True)
class OverlayTables:
    overlays: Table
    versions: Table


def overlay_tables(metadata: MetaData, prefix: str = "template") -> OverlayTables:
    """Create `{prefix}_overlays` and `{prefix}_overlay_versions` tables on `metadata`."""
    ov_name = f"{prefix}_overlays"
    ver_name = f"{prefix}_overlay_versions"
    overlays = Table(
        ov_name,
        metadata,
        Column("id", String(120), primary_key=True),
        Column("overlay_kind", String(24), nullable=False),
        Column("status", String(16), nullable=False),
        Column("live_version", Integer, nullable=True),
        Column("latest_version", Integer, nullable=False),
        Column("primary_skill", Text, nullable=True, index=True),
        Column("created_at", DateTime(timezone=True), nullable=False),
        Column("updated_at", DateTime(timezone=True), nullable=False),
        Column("note", String(300), nullable=False, default=""),
    )
    versions = Table(
        ver_name,
        metadata,
        Column("overlay_id", String(120), ForeignKey(f"{ov_name}.id", ondelete="CASCADE"), primary_key=True),
        Column("version", Integer, primary_key=True),
        Column("content_hash", String(64), nullable=False),
        Column("spec", Text, nullable=False),
        Column("affordances", Text, nullable=False),
        Column("skills", Text, nullable=False),
        Column("author", String(24), nullable=False),
        Column("author_run_id", String(64), nullable=True),
        Column("review_summary", Text, nullable=True),
        Column("created_at", DateTime(timezone=True), nullable=False),
    )
    return OverlayTables(overlays, versions)


@dataclass(frozen=True)
class StoredOverlay:
    id: str
    overlay_kind: OverlayKind
    status: TemplateStatus
    live_version: int | None
    latest_version: int
    primary_skill: str | None
    created_at: datetime.datetime
    updated_at: datetime.datetime
    note: str


@dataclass(frozen=True)
class StoredOverlayVersion:
    overlay_id: str
    version: int
    content_hash: str
    spec: TemplateOverlay
    affordances: tuple[str, ...]
    skills: tuple[dict[str, Any], ...]
    author: str
    author_run_id: str | None
    review_summary: dict[str, Any] | None
    created_at: datetime.datetime


def _row_overlay(r: Row[Any]) -> StoredOverlay:
    return StoredOverlay(
        id=str(r.id),
        overlay_kind=cast("OverlayKind", str(r.overlay_kind)),
        status=cast("TemplateStatus", str(r.status)),
        live_version=None if r.live_version is None else int(r.live_version),
        latest_version=int(r.latest_version),
        primary_skill=None if r.primary_skill is None else str(r.primary_skill),
        created_at=_utc(r.created_at),
        updated_at=_utc(r.updated_at),
        note=str(r.note),
    )


def _row_overlay_version(r: Row[Any]) -> StoredOverlayVersion:
    return StoredOverlayVersion(
        overlay_id=str(r.overlay_id),
        version=int(r.version),
        content_hash=str(r.content_hash),
        spec=TemplateOverlay.model_validate_json(str(r.spec)),
        affordances=tuple(str(a) for a in json.loads(str(r.affordances))),
        skills=tuple(cast("dict[str, Any]", s) for s in json.loads(str(r.skills))),
        author=str(r.author),
        author_run_id=None if r.author_run_id is None else str(r.author_run_id),
        review_summary=None if r.review_summary is None else cast("dict[str, Any]", json.loads(str(r.review_summary))),
        created_at=_utc(r.created_at),
    )


class OverlayStore:
    """Append-only versioned store over `OverlayTables`, compatible with SQLite and Postgres."""

    def __init__(self, engine: Engine, tables: OverlayTables) -> None:
        self.engine = engine
        self.t = tables

    def save_version(
        self,
        spec: TemplateOverlay,
        *,
        author: TemplateAuthor = "human",
        author_run_id: str | None = None,
        review_summary: Mapping[str, Any] | None = None,
        note: str | None = None,
        at: datetime.datetime | None = None,
    ) -> StoredOverlayVersion:
        """Append the next immutable revision for `spec.id`."""
        now = _utc(at) if at is not None else _now()
        digest = overlay_content_hash(spec)
        primary_skill = next((s.skill for s in spec.skills if s.role == "primary"), None)
        affordances_json = json.dumps(list(spec.affordances))
        skills_list = [s.model_dump(mode="json") for s in spec.skills]
        skills_json = json.dumps(skills_list)
        summary_json = None if review_summary is None else json.dumps(dict(review_summary), sort_keys=True)
        with self.engine.begin() as c:
            row = c.execute(select(self.t.overlays).where(self.t.overlays.c.id == spec.id)).first()
            if row is None:
                version = 1
                c.execute(
                    insert(self.t.overlays).values(
                        id=spec.id,
                        overlay_kind=spec.overlay_kind,
                        status="draft",
                        live_version=None,
                        latest_version=version,
                        primary_skill=primary_skill,
                        created_at=now,
                        updated_at=now,
                        note=note or "",
                    )
                )
            else:
                if row.status == "retired":
                    raise ValueError(f"Overlay {spec.id!r} is retired and cannot accept new revisions.")
                if str(row.overlay_kind) != spec.overlay_kind:
                    raise ValueError(
                        f"Overlay {spec.id!r} has kind {row.overlay_kind!r}, cannot save {spec.overlay_kind!r}."
                    )
                expected_latest = int(row.latest_version)
                version = expected_latest + 1
                values: dict[str, Any] = {
                    "latest_version": version,
                    "updated_at": now,
                }
                if row.status != "live":
                    values["primary_skill"] = primary_skill
                if note is not None:
                    values["note"] = note
                res = c.execute(
                    update(self.t.overlays)
                    .where(
                        self.t.overlays.c.id == spec.id,
                        self.t.overlays.c.status != "retired",
                        self.t.overlays.c.overlay_kind == spec.overlay_kind,
                        self.t.overlays.c.latest_version == expected_latest,
                    )
                    .values(**values)
                )
                if res.rowcount != 1:
                    latest_row = c.execute(select(self.t.overlays).where(self.t.overlays.c.id == spec.id)).first()
                    if latest_row is not None and latest_row.status == "retired":
                        raise ValueError(f"Overlay {spec.id!r} is retired and cannot accept new revisions.")
                    if latest_row is not None and str(latest_row.overlay_kind) != spec.overlay_kind:
                        raise ValueError(
                            f"Overlay {spec.id!r} has kind {latest_row.overlay_kind!r}, cannot save {spec.overlay_kind!r}."
                        )
                    raise ValueError(f"Overlay {spec.id!r} changed concurrently; retry save_version().")
            c.execute(
                insert(self.t.versions).values(
                    overlay_id=spec.id,
                    version=version,
                    content_hash=digest,
                    spec=spec.model_dump_json(),
                    affordances=affordances_json,
                    skills=skills_json,
                    author=author,
                    author_run_id=author_run_id,
                    review_summary=summary_json,
                    created_at=now,
                )
            )
        return StoredOverlayVersion(
            overlay_id=spec.id,
            version=version,
            content_hash=digest,
            spec=spec,
            affordances=spec.affordances,
            skills=tuple(skills_list),
            author=author,
            author_run_id=author_run_id,
            review_summary=None if review_summary is None else dict(review_summary),
            created_at=now,
        )

    def get_overlay(self, overlay_id: str) -> StoredOverlay | None:
        with self.engine.connect() as c:
            row = c.execute(select(self.t.overlays).where(self.t.overlays.c.id == overlay_id)).first()
        return None if row is None else _row_overlay(row)

    def list_overlays(
        self,
        *,
        overlay_kind: OverlayKind | None = None,
        status: TemplateStatus | None = None,
        primary_skill: str | None = None,
    ) -> list[StoredOverlay]:
        stmt = select(self.t.overlays).order_by(self.t.overlays.c.id)
        if overlay_kind is not None:
            stmt = stmt.where(self.t.overlays.c.overlay_kind == overlay_kind)
        if status is not None:
            stmt = stmt.where(self.t.overlays.c.status == status)
        if primary_skill is not None:
            stmt = stmt.where(self.t.overlays.c.primary_skill == primary_skill)
        with self.engine.connect() as c:
            return [_row_overlay(r) for r in c.execute(stmt)]

    def get_version(self, overlay_id: str, version: int) -> StoredOverlayVersion | None:
        with self.engine.connect() as c:
            row = c.execute(
                select(self.t.versions).where(
                    self.t.versions.c.overlay_id == overlay_id,
                    self.t.versions.c.version == version,
                )
            ).first()
        return None if row is None else _row_overlay_version(row)

    def list_versions(self, overlay_id: str) -> list[StoredOverlayVersion]:
        with self.engine.connect() as c:
            rows = c.execute(
                select(self.t.versions)
                .where(self.t.versions.c.overlay_id == overlay_id)
                .order_by(self.t.versions.c.version)
            )
            return [_row_overlay_version(r) for r in rows]

    def publish(
        self,
        overlay_id: str,
        version: int,
        *,
        review_summary: Mapping[str, Any] | None = None,
        note: str | None = None,
        at: datetime.datetime | None = None,
    ) -> StoredOverlay:
        """Promote `version` to `live_version` and mark the overlay `live`."""
        now = _utc(at) if at is not None else _now()
        with self.engine.begin() as c:
            ov = c.execute(select(self.t.overlays).where(self.t.overlays.c.id == overlay_id)).first()
            if ov is None:
                raise KeyError(f"Unknown overlay {overlay_id!r}.")
            if ov.status == "retired":
                raise ValueError(f"Overlay {overlay_id!r} is retired and cannot be published.")
            ver = c.execute(
                select(self.t.versions).where(
                    self.t.versions.c.overlay_id == overlay_id,
                    self.t.versions.c.version == version,
                )
            ).first()
            if ver is None:
                raise KeyError(f"Overlay {overlay_id!r} has no version {version}.")
            spec = TemplateOverlay.model_validate_json(str(ver.spec))
            primary_skill = next((s.skill for s in spec.skills if s.role == "primary"), None)
            values: dict[str, Any] = {
                "status": "live",
                "live_version": version,
                "primary_skill": primary_skill,
                "updated_at": now,
            }
            if note is not None:
                values["note"] = note
            res = c.execute(
                update(self.t.overlays)
                .where(
                    self.t.overlays.c.id == overlay_id,
                    self.t.overlays.c.status != "retired",
                )
                .values(**values)
            )
            if res.rowcount != 1:
                raise ValueError(f"Overlay {overlay_id!r} is retired and cannot be published.")
            if review_summary is not None and ver.review_summary is None:
                c.execute(
                    update(self.t.versions)
                    .where(
                        self.t.versions.c.overlay_id == overlay_id,
                        self.t.versions.c.version == version,
                        self.t.versions.c.review_summary.is_(None),
                    )
                    .values(review_summary=json.dumps(dict(review_summary), sort_keys=True))
                )
            updated = c.execute(select(self.t.overlays).where(self.t.overlays.c.id == overlay_id)).one()
        return _row_overlay(updated)

    def set_status(
        self,
        overlay_id: str,
        status: TemplateStatus,
        *,
        note: str | None = None,
        at: datetime.datetime | None = None,
    ) -> StoredOverlay:
        """Move an overlay's lifecycle status (`draft`, `reviewed`, `live`, `retired`)."""
        if status not in STATUSES:
            raise ValueError(f"Overlay status must be one of {', '.join(STATUSES)}; not {status!r}.")
        now = _utc(at) if at is not None else _now()
        with self.engine.begin() as c:
            ov = c.execute(select(self.t.overlays).where(self.t.overlays.c.id == overlay_id)).first()
            if ov is None:
                raise KeyError(f"Unknown overlay {overlay_id!r}.")
            if ov.status == "retired" and status != "retired":
                raise ValueError(f"Overlay {overlay_id!r} is retired and cannot change status.")
            if status == "live" and ov.live_version is None:
                raise ValueError(f"Overlay {overlay_id!r} has no live_version; call publish() first.")
            target_version = (
                int(ov.live_version) if status == "live" and ov.live_version is not None else int(ov.latest_version)
            )
            ver = c.execute(
                select(self.t.versions.c.spec).where(
                    self.t.versions.c.overlay_id == overlay_id,
                    self.t.versions.c.version == target_version,
                )
            ).first()
            primary_skill: str | None = None
            if ver is not None:
                spec = TemplateOverlay.model_validate_json(str(ver.spec))
                primary_skill = next((s.skill for s in spec.skills if s.role == "primary"), None)
            values: dict[str, Any] = {"status": status, "primary_skill": primary_skill, "updated_at": now}
            if note is not None:
                values["note"] = note
            where_clauses: list[Any] = [self.t.overlays.c.id == overlay_id]
            if status != "retired":
                where_clauses.append(self.t.overlays.c.status != "retired")
            if status == "live":
                where_clauses.append(self.t.overlays.c.live_version.is_not(None))
                where_clauses.append(self.t.overlays.c.live_version == target_version)
            else:
                where_clauses.append(self.t.overlays.c.latest_version == target_version)
            res = c.execute(update(self.t.overlays).where(*where_clauses).values(**values))
            if res.rowcount != 1:
                latest_row = c.execute(select(self.t.overlays).where(self.t.overlays.c.id == overlay_id)).first()
                if latest_row is not None and latest_row.status == "retired" and status != "retired":
                    raise ValueError(f"Overlay {overlay_id!r} is retired and cannot change status.")
                if status == "live" and latest_row is not None and latest_row.live_version is None:
                    raise ValueError(f"Overlay {overlay_id!r} has no live_version; call publish() first.")
                raise ValueError(f"Overlay {overlay_id!r} changed concurrently; retry set_status().")
            updated = c.execute(select(self.t.overlays).where(self.t.overlays.c.id == overlay_id)).one()
        return _row_overlay(updated)

    def export_manifest(
        self, overlay_kind: OverlayKind, *, status: TemplateStatus = "live"
    ) -> tuple[dict[str, Any], str]:
        """Return `(manifest, version_hash)` for overlays of `overlay_kind` ready to pin in `input_snapshots`."""
        pairs: list[tuple[TemplateOverlay, int]] = []
        with self.engine.connect() as c:
            rows = c.execute(
                select(self.t.overlays.c.id, self.t.overlays.c.live_version, self.t.overlays.c.latest_version)
                .where(self.t.overlays.c.overlay_kind == overlay_kind, self.t.overlays.c.status == status)
                .order_by(self.t.overlays.c.id)
            ).all()
            for oid, live_ver, latest_ver in rows:
                target_ver = live_ver if status == "live" else latest_ver
                if target_ver is None:
                    continue
                vr = c.execute(
                    select(self.t.versions).where(
                        self.t.versions.c.overlay_id == oid,
                        self.t.versions.c.version == target_ver,
                    )
                ).one()
                pairs.append((TemplateOverlay.model_validate_json(str(vr.spec)), int(vr.version)))
        manifest = overlay_manifest(pairs)
        return manifest, overlay_manifest_hash(manifest)

    def export_overlays(self, *, include_drafts: bool = False) -> list[dict[str, Any]]:
        """Export overlay versions for a portable bundle.

        When `include_drafts=False` (the default), exports only `live` overlays with a `live_version`.
        When `include_drafts=True`, exports all non-retired overlays (`live`, `reviewed`, `draft`), preserving
        `status`, `live_version`, and any newer unpublished `draft_versions` on live overlays."""
        with self.engine.connect() as c:
            if include_drafts:
                rows = c.execute(
                    select(
                        self.t.overlays.c.id,
                        self.t.overlays.c.status,
                        self.t.overlays.c.live_version,
                        self.t.overlays.c.latest_version,
                    )
                    .where(self.t.overlays.c.status != "retired")
                    .order_by(self.t.overlays.c.id)
                ).all()
            else:
                rows = c.execute(
                    select(
                        self.t.overlays.c.id,
                        self.t.overlays.c.status,
                        self.t.overlays.c.live_version,
                        self.t.overlays.c.latest_version,
                    )
                    .where(self.t.overlays.c.status == "live", self.t.overlays.c.live_version.is_not(None))
                    .order_by(self.t.overlays.c.id)
                ).all()
            out: list[dict[str, Any]] = []
            for oid, status, live_ver, latest_ver in rows:
                target_ver = int(live_ver) if status == "live" and live_ver is not None else int(latest_ver)
                vr = c.execute(
                    select(self.t.versions).where(
                        self.t.versions.c.overlay_id == oid,
                        self.t.versions.c.version == target_ver,
                    )
                ).one()
                entry: dict[str, Any] = {
                    "id": str(vr.overlay_id),
                    "version": int(vr.version),
                    "content_hash": str(vr.content_hash),
                    "spec": json.loads(str(vr.spec)),
                }
                if include_drafts:
                    entry["status"] = str(status)
                    entry["live_version"] = None if live_ver is None else int(live_ver)
                    if status == "live" and live_ver is not None and int(latest_ver) > int(live_ver):
                        draft_rows = c.execute(
                            select(self.t.versions)
                            .where(
                                self.t.versions.c.overlay_id == oid,
                                self.t.versions.c.version > int(live_ver),
                            )
                            .order_by(self.t.versions.c.version)
                        ).all()
                        if draft_rows:
                            entry["draft_versions"] = [
                                {
                                    "version": int(dr.version),
                                    "content_hash": str(dr.content_hash),
                                    "spec": json.loads(str(dr.spec)),
                                }
                                for dr in draft_rows
                            ]
                out.append(entry)
        return out
