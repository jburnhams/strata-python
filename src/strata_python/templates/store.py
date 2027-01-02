"""SQLAlchemy Core tables and immutable versioned store for DB-backed round templates (`strata-python[db]`).

Runtime templates live in the app database, not Git: `round_templates` holds the mutable lifecycle pointer
(`status`, `live_version`), `round_template_versions` stores append-only revisions with SHA-256 `content_hash`, and
`input_snapshots` pins upstream exports (`curriculum_bundle`, `etch_manifest`, `wordlist:*`, etc.)."""

from __future__ import annotations

import datetime
import json
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, TypeGuard, cast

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


def _is_strict_int(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def _parse_json_dict(raw: Any) -> dict[str, Any] | None:
    if raw is None:
        return None
    return cast("dict[str, Any]", json.loads(str(raw)))


def _eq_nullable(col: Any, value: Any) -> Any:
    return col.is_(None) if value is None else (col == value)


def _primary_skill_from_overlay_spec(raw_spec: Any) -> str | None:
    spec = TemplateOverlay.model_validate_json(str(raw_spec))
    return next((s.skill for s in spec.skills if s.role == "primary"), None)


def _start_trial_row(
    engine: Engine,
    main_table: Table,
    ver_table: Table,
    ver_fk_col: str,
    label: str,
    item_id: str,
    version: int,
    *,
    meta: Mapping[str, Any] | None = None,
    note: str | None = None,
    at: datetime.datetime | None = None,
) -> Row[Any]:
    now = _utc(at) if at is not None else _now()
    with engine.begin() as c:
        row = c.execute(select(main_table).where(main_table.c.id == item_id)).first()
        if row is None:
            raise KeyError(f"Unknown {label.lower()} {item_id!r}.")
        if row.status == "retired":
            raise ValueError(f"{label} {item_id!r} is retired and cannot enter trial.")
        ver = c.execute(
            select(ver_table).where(ver_table.c[ver_fk_col] == item_id, ver_table.c.version == version)
        ).first()
        if ver is None:
            raise KeyError(f"{label} {item_id!r} has no version {version}.")
        if row.status == "live" and row.live_version == version:
            raise ValueError(f"{label} {item_id!r} version {version} is already live.")
        # Refinements to already-live items keep status='live' so live_version continues serving uninterrupted.
        # Keep the store-owned rollback target on already-live rows; promote_trial is what updates prior_live_version.
        new_status: TemplateStatus = "live" if row.status == "live" and row.live_version is not None else "trial"
        existing_meta = _parse_json_dict(row.trial_meta) or {}
        new_meta: dict[str, Any] = dict(meta) if meta is not None else {}
        new_meta.setdefault("stage", "calibration")
        new_meta.setdefault("started_at", now.isoformat())
        new_meta.setdefault("run_id", uuid.uuid4().hex)
        existing_prior = existing_meta.get("prior_live_version")
        supplied_prior = new_meta.get("prior_live_version")
        if row.live_version is not None:
            if _is_strict_int(existing_prior) and existing_prior >= 1:
                new_meta["prior_live_version"] = existing_prior
            elif _is_strict_int(supplied_prior) and supplied_prior >= 1:
                new_meta["prior_live_version"] = supplied_prior
            else:
                new_meta["prior_live_version"] = None
        else:
            new_meta["prior_live_version"] = None
        values: dict[str, Any] = {
            "status": new_status,
            "trial_version": version,
            "trial_meta": json.dumps(new_meta, sort_keys=True),
            "updated_at": now,
        }
        if note is not None:
            values["note"] = note
        res = c.execute(
            update(main_table)
            .where(
                main_table.c.id == item_id,
                main_table.c.status != "retired",
                main_table.c.status == row.status,
                _eq_nullable(main_table.c.live_version, row.live_version),
                _eq_nullable(main_table.c.trial_version, row.trial_version),
            )
            .values(**values)
        )
        if res.rowcount != 1:
            raise ValueError(f"{label} {item_id!r} changed concurrently; retry start_trial().")
        return c.execute(select(main_table).where(main_table.c.id == item_id)).one()


def _update_trial_meta_row(
    engine: Engine,
    main_table: Table,
    label: str,
    item_id: str,
    meta: Mapping[str, Any],
    *,
    expected_version: int | None = None,
    at: datetime.datetime | None = None,
) -> Row[Any]:
    now = _utc(at) if at is not None else _now()
    with engine.begin() as c:
        row = c.execute(select(main_table).where(main_table.c.id == item_id)).first()
        if row is None:
            raise KeyError(f"Unknown {label.lower()} {item_id!r}.")
        if row.status == "retired":
            raise ValueError(f"{label} {item_id!r} is retired and cannot update trial_meta.")
        if row.trial_version is None:
            raise ValueError(f"{label} {item_id!r} has no active trial_version.")
        if expected_version is not None and int(row.trial_version) != expected_version:
            raise ValueError(f"{label} {item_id!r} trial_version is {row.trial_version}, expected {expected_version}.")
        existing_meta = _parse_json_dict(row.trial_meta) or {}
        merged_meta = dict(existing_meta)
        merged_meta.update(meta)
        # Store-owned rollback and run-identity fields cannot be dropped by telemetry updates.
        for key in ("prior_live_version", "run_id", "started_at"):
            if key in existing_meta:
                merged_meta[key] = existing_meta[key]
        res = c.execute(
            update(main_table)
            .where(
                main_table.c.id == item_id,
                main_table.c.status != "retired",
                main_table.c.trial_version == row.trial_version,
                _eq_nullable(main_table.c.trial_meta, row.trial_meta),
            )
            .values(trial_meta=json.dumps(merged_meta, sort_keys=True), updated_at=now)
        )
        if res.rowcount != 1:
            raise ValueError(f"{label} {item_id!r} changed concurrently; retry update_trial_meta().")
        return c.execute(select(main_table).where(main_table.c.id == item_id)).one()


def _promote_trial_row(
    engine: Engine,
    main_table: Table,
    ver_table: Table,
    ver_fk_col: str,
    label: str,
    item_id: str,
    *,
    review_summary: Mapping[str, Any] | None = None,
    expected_version: int | None = None,
    expected_run_id: str | None = None,
    note: str | None = None,
    at: datetime.datetime | None = None,
    is_overlay: bool = False,
) -> Row[Any]:
    now = _utc(at) if at is not None else _now()
    with engine.begin() as c:
        row = c.execute(select(main_table).where(main_table.c.id == item_id)).first()
        if row is None:
            raise KeyError(f"Unknown {label.lower()} {item_id!r}.")
        if row.status == "retired":
            raise ValueError(f"{label} {item_id!r} is retired and cannot be promoted.")
        if row.trial_version is None:
            raise ValueError(f"{label} {item_id!r} has no active trial_version.")
        target_ver = int(row.trial_version)
        if expected_version is not None and target_ver != expected_version:
            raise ValueError(f"{label} {item_id!r} trial_version is {target_ver}, expected {expected_version}.")
        merged_meta = _parse_json_dict(row.trial_meta) or {}
        current_run_id = merged_meta.get("run_id")
        if expected_run_id is not None and current_run_id != expected_run_id:
            raise ValueError(f"{label} {item_id!r} trial run_id is {current_run_id!r}, expected {expected_run_id!r}.")
        ver = c.execute(
            select(ver_table).where(ver_table.c[ver_fk_col] == item_id, ver_table.c.version == target_ver)
        ).first()
        if ver is None:
            raise KeyError(f"{label} {item_id!r} has no version {target_ver}.")
        prior_live = None if row.live_version is None else int(row.live_version)
        merged_meta["prior_live_version"] = prior_live
        merged_meta["promoted_version"] = target_ver
        merged_meta["promoted_at"] = now.isoformat()
        values: dict[str, Any] = {
            "status": "live",
            "live_version": target_ver,
            "trial_version": None,
            "trial_meta": json.dumps(merged_meta, sort_keys=True),
            "updated_at": now,
        }
        if is_overlay:
            values["primary_skill"] = _primary_skill_from_overlay_spec(ver.spec)
        if note is not None:
            values["note"] = note
        res = c.execute(
            update(main_table)
            .where(
                main_table.c.id == item_id,
                main_table.c.status != "retired",
                main_table.c.trial_version == target_ver,
                _eq_nullable(main_table.c.trial_meta, row.trial_meta),
                _eq_nullable(main_table.c.live_version, row.live_version),
            )
            .values(**values)
        )
        if res.rowcount != 1:
            raise ValueError(f"{label} {item_id!r} changed concurrently; retry promote_trial().")
        if review_summary is not None and ver.review_summary is None:
            c.execute(
                update(ver_table)
                .where(
                    ver_table.c[ver_fk_col] == item_id,
                    ver_table.c.version == target_ver,
                    ver_table.c.review_summary.is_(None),
                )
                .values(review_summary=json.dumps(dict(review_summary), sort_keys=True))
            )
        return c.execute(select(main_table).where(main_table.c.id == item_id)).one()


def _quarantine_trial_row(
    engine: Engine,
    main_table: Table,
    label: str,
    item_id: str,
    *,
    reason: str,
    meta: Mapping[str, Any] | None = None,
    expected_version: int | None = None,
    expected_run_id: str | None = None,
    note: str | None = None,
    at: datetime.datetime | None = None,
) -> Row[Any]:
    now = _utc(at) if at is not None else _now()
    with engine.begin() as c:
        row = c.execute(select(main_table).where(main_table.c.id == item_id)).first()
        if row is None:
            raise KeyError(f"Unknown {label.lower()} {item_id!r}.")
        if row.status == "retired":
            raise ValueError(f"{label} {item_id!r} is retired and cannot be quarantined.")
        if row.trial_version is None and row.status != "trial":
            raise ValueError(f"{label} {item_id!r} has no active trial to quarantine.")
        if expected_version is not None and row.trial_version != expected_version:
            raise ValueError(f"{label} {item_id!r} trial_version is {row.trial_version}, expected {expected_version}.")
        merged_meta = _parse_json_dict(row.trial_meta) or {}
        current_run_id = merged_meta.get("run_id")
        if expected_run_id is not None and current_run_id != expected_run_id:
            raise ValueError(f"{label} {item_id!r} trial run_id is {current_run_id!r}, expected {expected_run_id!r}.")
        new_status: TemplateStatus = "live" if row.live_version is not None else "draft"
        if meta is not None:
            merged_meta.update(meta)
        merged_meta["quarantined_version"] = None if row.trial_version is None else int(row.trial_version)
        merged_meta["quarantine_reason"] = reason
        merged_meta["quarantined_at"] = now.isoformat()
        values: dict[str, Any] = {
            "status": new_status,
            "trial_version": None,
            "trial_meta": json.dumps(merged_meta, sort_keys=True),
            "updated_at": now,
        }
        if note is not None:
            values["note"] = note
        res = c.execute(
            update(main_table)
            .where(
                main_table.c.id == item_id,
                main_table.c.status != "retired",
                main_table.c.status == row.status,
                _eq_nullable(main_table.c.live_version, row.live_version),
                _eq_nullable(main_table.c.trial_version, row.trial_version),
                _eq_nullable(main_table.c.trial_meta, row.trial_meta),
            )
            .values(**values)
        )
        if res.rowcount != 1:
            raise ValueError(f"{label} {item_id!r} changed concurrently; retry quarantine_trial().")
        return c.execute(select(main_table).where(main_table.c.id == item_id)).one()


def _rollback_live_row(
    engine: Engine,
    main_table: Table,
    ver_table: Table,
    ver_fk_col: str,
    label: str,
    item_id: str,
    *,
    version: int | None = None,
    expected_live_version: int | None = None,
    note: str | None = None,
    at: datetime.datetime | None = None,
    is_overlay: bool = False,
) -> Row[Any]:
    now = _utc(at) if at is not None else _now()
    with engine.begin() as c:
        row = c.execute(select(main_table).where(main_table.c.id == item_id)).first()
        if row is None:
            raise KeyError(f"Unknown {label.lower()} {item_id!r}.")
        if row.status == "retired":
            raise ValueError(f"{label} {item_id!r} is retired and cannot be rolled back.")
        if row.live_version is None:
            raise ValueError(f"{label} {item_id!r} has no live_version to roll back.")
        old_live = int(row.live_version)
        if expected_live_version is not None and old_live != expected_live_version:
            raise ValueError(f"{label} {item_id!r} live_version is {old_live}, expected {expected_live_version}.")
        existing_meta = _parse_json_dict(row.trial_meta) or {}
        if version is None:
            prior = existing_meta.get("prior_live_version")
            if not _is_strict_int(prior) or prior < 1:
                raise ValueError(f"{label} {item_id!r} has no recorded prior_live_version to roll back to.")
            target_ver = prior
        else:
            target_ver = version
        ver = c.execute(
            select(ver_table).where(ver_table.c[ver_fk_col] == item_id, ver_table.c.version == target_ver)
        ).first()
        if ver is None:
            raise KeyError(f"{label} {item_id!r} has no version {target_ver}.")
        merged_meta = dict(existing_meta)
        merged_meta["prior_live_version"] = old_live
        merged_meta["rolled_back_from"] = old_live
        merged_meta["rolled_back_to"] = target_ver
        merged_meta["rolled_back_at"] = now.isoformat()
        values: dict[str, Any] = {
            "status": "live",
            "live_version": target_ver,
            "trial_meta": json.dumps(merged_meta, sort_keys=True),
            "updated_at": now,
        }
        if row.trial_version == target_ver:
            values["trial_version"] = None
        if is_overlay:
            values["primary_skill"] = _primary_skill_from_overlay_spec(ver.spec)
        if note is not None:
            values["note"] = note
        res = c.execute(
            update(main_table)
            .where(
                main_table.c.id == item_id,
                main_table.c.status != "retired",
                main_table.c.live_version == old_live,
                _eq_nullable(main_table.c.trial_version, row.trial_version),
            )
            .values(**values)
        )
        if res.rowcount != 1:
            raise ValueError(f"{label} {item_id!r} changed concurrently; retry rollback_live().")
        return c.execute(select(main_table).where(main_table.c.id == item_id)).one()


def _export_version_target(status: str, live_ver: int | None, trial_ver: int | None, latest_ver: int) -> int:
    if status == "live" and live_ver is not None:
        return live_ver
    if status == "trial" and trial_ver is not None:
        return trial_ver
    return latest_ver


def _extra_export_versions(trial_int: int | None, parsed_meta: dict[str, Any] | None, target_ver: int) -> list[int]:
    """Return sorted deduplicated versions `< target_ver` referenced by trial or rollback pointers."""
    refs: set[int] = set()
    if trial_int is not None and trial_int < target_ver:
        refs.add(trial_int)
    if parsed_meta is not None:
        prior = parsed_meta.get("prior_live_version")
        if _is_strict_int(prior) and 1 <= prior < target_ver:
            refs.add(prior)
    return sorted(refs)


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
        Column("trial_version", Integer, nullable=True),
        Column("trial_meta", Text, nullable=True),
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
    trial_version: int | None = None
    trial_meta: dict[str, Any] | None = None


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
        trial_version=None if r.trial_version is None else int(r.trial_version),
        trial_meta=_parse_json_dict(r.trial_meta),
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
                if author_run_id is not None:
                    v = self.t.versions
                    mine = c.execute(
                        select(v)
                        .where(v.c.template_id == spec.id, v.c.author_run_id == author_run_id)
                        .order_by(v.c.version.desc())
                    ).first()
                    # This run's newest revision already holds this content: a retry. Content the run went back to
                    # after saving something else is a new revision. Another author's later save does not make it one:
                    # a late retry must not put the run's draft back over an edit made since.
                    if mine is not None and mine.content_hash == digest:
                        return _row_version(mine)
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
            existing_meta = _parse_json_dict(tpl.trial_meta) or {}
            if tpl.live_version is not None and int(tpl.live_version) != version:
                existing_meta["prior_live_version"] = int(tpl.live_version)
                values["trial_meta"] = json.dumps(existing_meta, sort_keys=True)
            if tpl.trial_version == version:
                values["trial_version"] = None
            if note is not None:
                values["note"] = note
            res = c.execute(
                update(self.t.templates)
                .where(
                    self.t.templates.c.id == template_id,
                    self.t.templates.c.status != "retired",
                    _eq_nullable(self.t.templates.c.live_version, tpl.live_version),
                    _eq_nullable(self.t.templates.c.trial_version, tpl.trial_version),
                )
                .values(**values)
            )
            if res.rowcount != 1:
                raise ValueError(f"Template {template_id!r} changed concurrently; retry publish().")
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

    def start_trial(
        self,
        template_id: str,
        version: int,
        *,
        meta: Mapping[str, Any] | None = None,
        note: str | None = None,
        at: datetime.datetime | None = None,
    ) -> StoredTemplate:
        """Start a canary trial for `version`, keeping `status='live'` for refinements to already-live templates."""
        return _row_template(
            _start_trial_row(
                self.engine,
                self.t.templates,
                self.t.versions,
                "template_id",
                "Template",
                template_id,
                version,
                meta=meta,
                note=note,
                at=at,
            )
        )

    def update_trial_meta(
        self,
        template_id: str,
        meta: Mapping[str, Any],
        *,
        expected_version: int | None = None,
        at: datetime.datetime | None = None,
    ) -> StoredTemplate:
        """Atomically replace `trial_meta` for an active trial."""
        return _row_template(
            _update_trial_meta_row(
                self.engine,
                self.t.templates,
                "Template",
                template_id,
                meta,
                expected_version=expected_version,
                at=at,
            )
        )

    def promote_trial(
        self,
        template_id: str,
        *,
        review_summary: Mapping[str, Any] | None = None,
        expected_version: int | None = None,
        expected_run_id: str | None = None,
        note: str | None = None,
        at: datetime.datetime | None = None,
    ) -> StoredTemplate:
        """Promote the active `trial_version` to `live_version`, retaining `prior_live_version` for rollback."""
        return _row_template(
            _promote_trial_row(
                self.engine,
                self.t.templates,
                self.t.versions,
                "template_id",
                "Template",
                template_id,
                review_summary=review_summary,
                expected_version=expected_version,
                expected_run_id=expected_run_id,
                note=note,
                at=at,
            )
        )

    def quarantine_trial(
        self,
        template_id: str,
        *,
        reason: str,
        meta: Mapping[str, Any] | None = None,
        expected_version: int | None = None,
        expected_run_id: str | None = None,
        note: str | None = None,
        at: datetime.datetime | None = None,
    ) -> StoredTemplate:
        """Pull back an active trial to `draft` (unpublished) or clear `trial_version` (keeping `live_version` live)."""
        return _row_template(
            _quarantine_trial_row(
                self.engine,
                self.t.templates,
                "Template",
                template_id,
                reason=reason,
                meta=meta,
                expected_version=expected_version,
                expected_run_id=expected_run_id,
                note=note,
                at=at,
            )
        )

    def rollback_live(
        self,
        template_id: str,
        *,
        version: int | None = None,
        expected_live_version: int | None = None,
        note: str | None = None,
        at: datetime.datetime | None = None,
    ) -> StoredTemplate:
        """Roll back `live_version` to `version` (or the recorded `prior_live_version` in `trial_meta`).

        Versionless rollback swaps `prior_live_version` with the displaced live revision; pass explicit `version` and
        `expected_live_version` when retries must be idempotent."""
        return _row_template(
            _rollback_live_row(
                self.engine,
                self.t.templates,
                self.t.versions,
                "template_id",
                "Template",
                template_id,
                version=version,
                expected_live_version=expected_live_version,
                note=note,
                at=at,
            )
        )

    def set_status(
        self,
        template_id: str,
        status: TemplateStatus,
        *,
        note: str | None = None,
        at: datetime.datetime | None = None,
    ) -> StoredTemplate:
        """Move a template's lifecycle status (`draft`, `reviewed`, `trial`, `live`, `retired`)."""
        if status not in STATUSES:
            raise ValueError(f"Template status must be one of {', '.join(STATUSES)}; not {status!r}.")
        now = _utc(at) if at is not None else _now()
        with self.engine.begin() as c:
            tpl = c.execute(select(self.t.templates).where(self.t.templates.c.id == template_id)).first()
            if tpl is None:
                raise KeyError(f"Unknown template {template_id!r}.")
            if tpl.status == "retired" and status != "retired":
                raise ValueError(f"Template {template_id!r} is retired and cannot change status.")
            if status == "trial" and tpl.trial_version is None:
                raise ValueError(f"Template {template_id!r} has no trial_version; call start_trial() first.")
            if status == "live" and tpl.live_version is None:
                raise ValueError(f"Template {template_id!r} has no live_version; call publish() first.")
            values: dict[str, Any] = {"status": status, "updated_at": now}
            if status in ("retired", "draft", "reviewed"):
                values["trial_version"] = None
            if note is not None:
                values["note"] = note
            res = c.execute(
                update(self.t.templates)
                .where(
                    self.t.templates.c.id == template_id,
                    self.t.templates.c.status == tpl.status,
                    _eq_nullable(self.t.templates.c.live_version, tpl.live_version),
                    _eq_nullable(self.t.templates.c.trial_version, tpl.trial_version),
                )
                .values(**values)
            )
            if res.rowcount != 1:
                raise ValueError(f"Template {template_id!r} changed concurrently; retry set_status().")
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
        When `include_drafts=True`, exports all non-retired templates (`live`, `trial`, `reviewed`, `draft`),
        preserving `status`, `live_version`, `trial_version`, `trial_meta`, and any extra unpublished `draft_versions`."""
        ts = _utc(created_at) if created_at is not None else _now()
        with self.engine.connect() as c:
            if include_drafts:
                rows = c.execute(
                    select(
                        self.t.templates.c.id,
                        self.t.templates.c.status,
                        self.t.templates.c.live_version,
                        self.t.templates.c.latest_version,
                        self.t.templates.c.trial_version,
                        self.t.templates.c.trial_meta,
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
                        self.t.templates.c.trial_version,
                        self.t.templates.c.trial_meta,
                    )
                    .where(self.t.templates.c.status == "live", self.t.templates.c.live_version.is_not(None))
                    .order_by(self.t.templates.c.id)
                ).all()
            templates_out: list[dict[str, Any]] = []
            for tid, status, live_ver, latest_ver, trial_ver, trial_meta in rows:
                live_int = None if live_ver is None else int(live_ver)
                trial_int = None if trial_ver is None else int(trial_ver)
                target_ver = _export_version_target(str(status), live_int, trial_int, int(latest_ver))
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
                    parsed_meta = _parse_json_dict(trial_meta)
                    entry["status"] = str(status)
                    entry["live_version"] = live_int
                    entry["trial_version"] = trial_int
                    entry["trial_meta"] = parsed_meta
                    extra_rows = c.execute(
                        select(self.t.versions)
                        .where(
                            self.t.versions.c.template_id == tid,
                            self.t.versions.c.version > target_ver,
                        )
                        .order_by(self.t.versions.c.version)
                    ).all()
                    ref_versions = _extra_export_versions(trial_int, parsed_meta, target_ver)
                    if ref_versions:
                        ref_rows = c.execute(
                            select(self.t.versions)
                            .where(
                                self.t.versions.c.template_id == tid,
                                self.t.versions.c.version.in_(ref_versions),
                            )
                            .order_by(self.t.versions.c.version)
                        ).all()
                        extra_rows = [*ref_rows, *extra_rows]
                    if extra_rows:
                        entry["draft_versions"] = [
                            {
                                "version": int(dr.version),
                                "content_hash": str(dr.content_hash),
                                "spec": json.loads(str(dr.spec)),
                            }
                            for dr in extra_rows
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
        Column("trial_version", Integer, nullable=True),
        Column("trial_meta", Text, nullable=True),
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
    trial_version: int | None = None
    trial_meta: dict[str, Any] | None = None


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
        trial_version=None if r.trial_version is None else int(r.trial_version),
        trial_meta=_parse_json_dict(r.trial_meta),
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
                if author_run_id is not None:
                    v = self.t.versions
                    mine = c.execute(
                        select(v)
                        .where(v.c.overlay_id == spec.id, v.c.author_run_id == author_run_id)
                        .order_by(v.c.version.desc())
                    ).first()
                    # This run's newest revision already holds this content: a retry. Content the run went back to
                    # after saving something else is a new revision. Another author's later save does not make it one:
                    # a late retry must not put the run's draft back over an edit made since.
                    if mine is not None and mine.content_hash == digest:
                        return _row_overlay_version(mine)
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
            existing_meta = _parse_json_dict(ov.trial_meta) or {}
            if ov.live_version is not None and int(ov.live_version) != version:
                existing_meta["prior_live_version"] = int(ov.live_version)
                values["trial_meta"] = json.dumps(existing_meta, sort_keys=True)
            if ov.trial_version == version:
                values["trial_version"] = None
            if note is not None:
                values["note"] = note
            res = c.execute(
                update(self.t.overlays)
                .where(
                    self.t.overlays.c.id == overlay_id,
                    self.t.overlays.c.status != "retired",
                    _eq_nullable(self.t.overlays.c.live_version, ov.live_version),
                    _eq_nullable(self.t.overlays.c.trial_version, ov.trial_version),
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

    def start_trial(
        self,
        overlay_id: str,
        version: int,
        *,
        meta: Mapping[str, Any] | None = None,
        note: str | None = None,
        at: datetime.datetime | None = None,
    ) -> StoredOverlay:
        """Start a canary trial for `version`, keeping `status='live'` for refinements to already-live overlays."""
        return _row_overlay(
            _start_trial_row(
                self.engine,
                self.t.overlays,
                self.t.versions,
                "overlay_id",
                "Overlay",
                overlay_id,
                version,
                meta=meta,
                note=note,
                at=at,
            )
        )

    def update_trial_meta(
        self,
        overlay_id: str,
        meta: Mapping[str, Any],
        *,
        expected_version: int | None = None,
        at: datetime.datetime | None = None,
    ) -> StoredOverlay:
        """Atomically replace `trial_meta` for an active overlay trial."""
        return _row_overlay(
            _update_trial_meta_row(
                self.engine,
                self.t.overlays,
                "Overlay",
                overlay_id,
                meta,
                expected_version=expected_version,
                at=at,
            )
        )

    def promote_trial(
        self,
        overlay_id: str,
        *,
        review_summary: Mapping[str, Any] | None = None,
        expected_version: int | None = None,
        expected_run_id: str | None = None,
        note: str | None = None,
        at: datetime.datetime | None = None,
    ) -> StoredOverlay:
        """Promote the active `trial_version` to `live_version`, retaining `prior_live_version` for rollback."""
        return _row_overlay(
            _promote_trial_row(
                self.engine,
                self.t.overlays,
                self.t.versions,
                "overlay_id",
                "Overlay",
                overlay_id,
                review_summary=review_summary,
                expected_version=expected_version,
                expected_run_id=expected_run_id,
                note=note,
                at=at,
                is_overlay=True,
            )
        )

    def quarantine_trial(
        self,
        overlay_id: str,
        *,
        reason: str,
        meta: Mapping[str, Any] | None = None,
        expected_version: int | None = None,
        expected_run_id: str | None = None,
        note: str | None = None,
        at: datetime.datetime | None = None,
    ) -> StoredOverlay:
        """Pull back an active overlay trial to `draft` (unpublished) or clear `trial_version` (keeping `live_version`)."""
        return _row_overlay(
            _quarantine_trial_row(
                self.engine,
                self.t.overlays,
                "Overlay",
                overlay_id,
                reason=reason,
                meta=meta,
                expected_version=expected_version,
                expected_run_id=expected_run_id,
                note=note,
                at=at,
            )
        )

    def rollback_live(
        self,
        overlay_id: str,
        *,
        version: int | None = None,
        expected_live_version: int | None = None,
        note: str | None = None,
        at: datetime.datetime | None = None,
    ) -> StoredOverlay:
        """Roll back `live_version` to `version` (or the recorded `prior_live_version` in `trial_meta`)."""
        return _row_overlay(
            _rollback_live_row(
                self.engine,
                self.t.overlays,
                self.t.versions,
                "overlay_id",
                "Overlay",
                overlay_id,
                version=version,
                expected_live_version=expected_live_version,
                note=note,
                at=at,
                is_overlay=True,
            )
        )

    def set_status(
        self,
        overlay_id: str,
        status: TemplateStatus,
        *,
        note: str | None = None,
        at: datetime.datetime | None = None,
    ) -> StoredOverlay:
        """Move an overlay's lifecycle status (`draft`, `reviewed`, `trial`, `live`, `retired`)."""
        if status not in STATUSES:
            raise ValueError(f"Overlay status must be one of {', '.join(STATUSES)}; not {status!r}.")
        now = _utc(at) if at is not None else _now()
        with self.engine.begin() as c:
            ov = c.execute(select(self.t.overlays).where(self.t.overlays.c.id == overlay_id)).first()
            if ov is None:
                raise KeyError(f"Unknown overlay {overlay_id!r}.")
            if ov.status == "retired" and status != "retired":
                raise ValueError(f"Overlay {overlay_id!r} is retired and cannot change status.")
            if status == "trial" and ov.trial_version is None:
                raise ValueError(f"Overlay {overlay_id!r} has no trial_version; call start_trial() first.")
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
            if status in ("retired", "draft", "reviewed"):
                values["trial_version"] = None
            if note is not None:
                values["note"] = note
            where_clauses: list[Any] = [
                self.t.overlays.c.id == overlay_id,
                self.t.overlays.c.status == ov.status,
                _eq_nullable(self.t.overlays.c.live_version, ov.live_version),
                _eq_nullable(self.t.overlays.c.trial_version, ov.trial_version),
            ]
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
        When `include_drafts=True`, exports all non-retired overlays (`live`, `trial`, `reviewed`, `draft`),
        preserving `status`, `live_version`, `trial_version`, `trial_meta`, and any extra unpublished `draft_versions`."""
        with self.engine.connect() as c:
            if include_drafts:
                rows = c.execute(
                    select(
                        self.t.overlays.c.id,
                        self.t.overlays.c.status,
                        self.t.overlays.c.live_version,
                        self.t.overlays.c.latest_version,
                        self.t.overlays.c.trial_version,
                        self.t.overlays.c.trial_meta,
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
                        self.t.overlays.c.trial_version,
                        self.t.overlays.c.trial_meta,
                    )
                    .where(self.t.overlays.c.status == "live", self.t.overlays.c.live_version.is_not(None))
                    .order_by(self.t.overlays.c.id)
                ).all()
            out: list[dict[str, Any]] = []
            for oid, status, live_ver, latest_ver, trial_ver, trial_meta in rows:
                live_int = None if live_ver is None else int(live_ver)
                trial_int = None if trial_ver is None else int(trial_ver)
                target_ver = _export_version_target(str(status), live_int, trial_int, int(latest_ver))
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
                    parsed_meta = _parse_json_dict(trial_meta)
                    entry["status"] = str(status)
                    entry["live_version"] = live_int
                    entry["trial_version"] = trial_int
                    entry["trial_meta"] = parsed_meta
                    extra_rows = c.execute(
                        select(self.t.versions)
                        .where(
                            self.t.versions.c.overlay_id == oid,
                            self.t.versions.c.version > target_ver,
                        )
                        .order_by(self.t.versions.c.version)
                    ).all()
                    ref_versions = _extra_export_versions(trial_int, parsed_meta, target_ver)
                    if ref_versions:
                        ref_rows = c.execute(
                            select(self.t.versions)
                            .where(
                                self.t.versions.c.overlay_id == oid,
                                self.t.versions.c.version.in_(ref_versions),
                            )
                            .order_by(self.t.versions.c.version)
                        ).all()
                        extra_rows = [*ref_rows, *extra_rows]
                    if extra_rows:
                        entry["draft_versions"] = [
                            {
                                "version": int(dr.version),
                                "content_hash": str(dr.content_hash),
                                "spec": json.loads(str(dr.spec)),
                            }
                            for dr in extra_rows
                        ]
                out.append(entry)
        return out
