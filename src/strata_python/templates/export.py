"""Portable D1/R2 `release.json` bundle export and import over `TemplateStore`.

Type-only dependency on `TemplateStore` so callers without `[db]` stay lightweight. App-specific policies (asset
manifest lookup, non-personalized voice-line allowlists, and extra picture extraction) are passed as optional hooks."""

from __future__ import annotations

import datetime
from collections.abc import Callable, Collection, Iterable, Mapping
from typing import TYPE_CHECKING, Any, cast

from strata_python.templates.api import verification_summary
from strata_python.templates.model import (
    EtchAsset,
    GeneratorRegistry,
    RoundTemplate,
    TemplateAuthor,
    VerificationContext,
)
from strata_python.templates.verify import content_hash, verify_template

if TYPE_CHECKING:
    from strata_python.templates.store import TemplateStore


def export_release_bundle(
    store: TemplateStore,
    *,
    release_id: str | None = None,
    release_prefix: str = "release",
    app_version: str = "",
    asset_lookup: Mapping[str, EtchAsset] | None = None,
    voice_clips: Mapping[str, str] | None = None,
    allowed_voice_lines: Collection[str] | None = None,
    extra_pictures: Callable[[Mapping[str, Any]], Iterable[str]] | None = None,
    etch_key_prefix: str = "etch",
    voice_key_prefix: str = "voice",
    created_at: datetime.datetime | None = None,
) -> dict[str, Any]:
    """Export live templates, latest snapshots, referenced assets, and allowlisted voice manifest.

    `voice_manifest` is fail-closed: entries are emitted only when both `voice_clips` and `allowed_voice_lines` are
    supplied, so personalized speech lines containing learner details can never leak by default."""
    ts = (
        (created_at.replace(tzinfo=datetime.UTC) if created_at.tzinfo is None else created_at.astimezone(datetime.UTC))
        if created_at is not None
        else datetime.datetime.now(datetime.UTC)
    )
    rid = release_id or f"{release_prefix}-{ts.strftime('%Y%m%dT%H%M%SZ')}"
    bundle = store.export_release(rid, app_version=app_version, created_at=ts)

    assets = asset_lookup or {}
    used_pictures: set[str] = set()
    for tpl_entry in cast("list[dict[str, Any]]", bundle["templates"]):
        spec = cast("dict[str, Any]", tpl_entry["spec"])
        icon = spec.get("icon")
        if isinstance(icon, Mapping):
            icon_map = cast("Mapping[str, Any]", icon)
            if icon_map.get("picture"):
                used_pictures.add(str(icon_map["picture"]))
        inputs = spec.get("inputs")
        if isinstance(inputs, Mapping):
            for inp in cast("Mapping[str, Any]", inputs).values():
                if isinstance(inp, Mapping):
                    inp_map = cast("Mapping[str, Any]", inp)
                    if inp_map.get("picture"):
                        used_pictures.add(str(inp_map["picture"]))
        if extra_pictures is not None:
            for pic in extra_pictures(spec):
                if pic:
                    used_pictures.add(str(pic))

    bundle["etch_assets"] = [
        {
            "name": name,
            "look": assets[name].look if name in assets else "",
            "svg_sha256": assets[name].svg_sha256 if name in assets else "",
            "r2_key": f"{etch_key_prefix}/{name}.svg",
        }
        for name in sorted(used_pictures)
    ]

    voice_manifest: dict[str, str] = {}
    if voice_clips is not None and allowed_voice_lines is not None:
        allowed = set(allowed_voice_lines)
        for line, rel_file in sorted(voice_clips.items()):
            if line in allowed:
                voice_manifest[line] = f"{voice_key_prefix}/{rel_file}"
    bundle["voice_manifest"] = voice_manifest
    return bundle


def import_release_bundle(
    store: TemplateStore,
    bundle_data: Mapping[str, Any],
    *,
    registry: GeneratorRegistry | None = None,
    context_factory: Callable[[], VerificationContext] | None = None,
    snapshot_validator: Callable[[str, str, Mapping[str, Any], Any], None] | None = None,
    seeds: int | None = None,
    publish: bool = True,
    author: TemplateAuthor = "migration",
    note: str = "imported release",
) -> dict[str, Any]:
    """Import snapshots and template revisions sequentially from a portable release bundle.

    Entries are persisted one at a time (not in a single cross-template transaction). Rejects `seeds < 1`. Computes the
    canonical SHA-256 digest from `spec` (never trusting an unverified template hash) and skips entries already
    matching the live revision without appending a revision or moving either pointer. Generic `input_snapshots` hashes
    are stored as given unless `snapshot_validator(source, version_hash, meta, payload)` verifies them (for example
    via `strata_python.templates.etch`). Retired destination templates whose spec differs from the live revision are
    left untouched and reported in `failed` rather than aborting mid-import. When `publish=True`, runs destination
    `publish`-mode verification before promoting live; failures stay staged and are listed in `failed`."""
    if seeds is not None and seeds < 1:
        raise ValueError(f"seeds must be at least 1, got {seeds}")
    if publish and (registry is None or context_factory is None):
        raise ValueError("registry and context_factory are required when publish=True")

    snaps_imported = 0
    for source, raw_snap in cast("Mapping[str, Mapping[str, Any]]", bundle_data.get("input_snapshots", {})).items():
        version_hash = str(raw_snap["version_hash"])
        meta = cast("Mapping[str, Any]", raw_snap.get("meta", {}))
        payload = raw_snap.get("payload", {})
        if snapshot_validator is not None:
            snapshot_validator(source, version_hash, meta, payload)
        store.save_snapshot(source, version_hash, meta, payload)
        snaps_imported += 1

    # Build verification context after snapshots are saved so newly imported snapshots are visible.
    ctx = context_factory() if publish and context_factory is not None else None
    tpls_imported = 0
    tpls_skipped = 0
    published = 0
    staged = 0
    failed: list[str] = []

    for entry in cast("list[Mapping[str, Any]]", bundle_data.get("templates", [])):
        spec = RoundTemplate.model_validate(entry["spec"])
        digest = content_hash(spec)
        existing = store.get_template(spec.id)
        if existing is not None and existing.live_version is not None:
            live = store.get_version(spec.id, existing.live_version)
            if live is not None and live.content_hash == digest:
                tpls_skipped += 1
                continue
        if existing is not None and existing.status == "retired":
            failed.append(spec.id)
            continue
        if existing is not None:
            latest = store.get_version(spec.id, existing.latest_version)
            if latest is not None and latest.content_hash == digest:
                target_version = latest.version
                tpls_skipped += 1
            else:
                target_version = store.save_version(spec, author=author, note=note).version
                tpls_imported += 1
        else:
            target_version = store.save_version(spec, author=author, note=note).version
            tpls_imported += 1

        if publish and ctx is not None and registry is not None:
            stored = store.get_version(spec.id, target_version)
            if stored is None:
                raise RuntimeError(f"Saved version {spec.id}@{target_version} could not be reloaded.")
            report = verify_template(stored.spec, registry, ctx, mode="publish", seeds=seeds)
            if report.ok:
                store.publish(spec.id, target_version, review_summary=verification_summary(report), note=note)
                published += 1
            else:
                staged += 1
                failed.append(spec.id)
        else:
            staged += 1

    return {
        "snapshots": snaps_imported,
        "templates": tpls_imported,
        "skipped": tpls_skipped,
        "published": published,
        "staged": staged,
        "failed": failed,
    }
