"""Portable D1/R2 `release.json` bundle export and import over `TemplateStore` (and optional `OverlayStore`).

Type-only dependency on `TemplateStore`/`OverlayStore` so callers without `[db]` stay lightweight. App-specific policies
(asset manifest lookup, non-personalized voice-line allowlists, extra picture extraction, and custom verification hooks)
are passed as optional hooks."""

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
    VerificationReport,
)
from strata_python.templates.overlay import TemplateOverlay, overlay_content_hash
from strata_python.templates.verify import content_hash, verify_template

if TYPE_CHECKING:
    from strata_python.templates.store import OverlayStore, TemplateStore

_EXPORTABLE_STATUSES = frozenset({"draft", "reviewed", "trial", "live"})


def _collect_pictures(
    spec: Mapping[str, Any],
    used_pictures: set[str],
    extra_pictures: Callable[[Mapping[str, Any]], Iterable[str]] | None,
) -> None:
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
    include_drafts: bool = False,
    overlay_store: OverlayStore | None = None,
) -> dict[str, Any]:
    """Export templates, latest snapshots, referenced assets, allowlisted voice manifest, and optional overlays.

    When `include_drafts=False` (the default), exports only `live` templates (and only `live` overlays when
    `overlay_store` is provided), matching the Worker release-bundle contract. When `include_drafts=True`, exports all
    non-retired templates and overlays with their `status`, `live_version`, and any newer unpublished `draft_versions`.

    `voice_manifest` is fail-closed: entries are emitted only when both `voice_clips` and `allowed_voice_lines` are
    supplied, so personalized speech lines containing learner details can never leak by default."""
    ts = (
        (created_at.replace(tzinfo=datetime.UTC) if created_at.tzinfo is None else created_at.astimezone(datetime.UTC))
        if created_at is not None
        else datetime.datetime.now(datetime.UTC)
    )
    rid = release_id or f"{release_prefix}-{ts.strftime('%Y%m%dT%H%M%SZ')}"
    bundle = store.export_release(rid, app_version=app_version, created_at=ts, include_drafts=include_drafts)

    assets = asset_lookup or {}
    used_pictures: set[str] = set()
    for tpl_entry in cast("list[dict[str, Any]]", bundle["templates"]):
        _collect_pictures(cast("Mapping[str, Any]", tpl_entry["spec"]), used_pictures, extra_pictures)
        for dv in cast("list[Mapping[str, Any]]", tpl_entry.get("draft_versions", ())):
            _collect_pictures(cast("Mapping[str, Any]", dv["spec"]), used_pictures, extra_pictures)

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

    if overlay_store is not None:
        exported_overlays = overlay_store.export_overlays(include_drafts=include_drafts)
        if exported_overlays:
            bundle["overlays"] = exported_overlays
    return bundle


def _validate_status(raw_status: Any, *, kind: str, item_id: str) -> str | None:
    if raw_status is not None and raw_status not in _EXPORTABLE_STATUSES:
        raise ValueError(f"Unsupported {kind} status {raw_status!r} for {item_id!r}.")
    return None if raw_status is None else str(raw_status)


def _validate_trial_fields(
    entry: Mapping[str, Any], *, kind: str, item_id: str
) -> tuple[int | None, dict[str, Any] | None]:
    raw_ver = entry.get("trial_version")
    if raw_ver is not None and (isinstance(raw_ver, bool) or not isinstance(raw_ver, int) or raw_ver < 1):
        raise ValueError(f"Unsupported {kind} trial_version {raw_ver!r} for {item_id!r}.")
    raw_meta = entry.get("trial_meta")
    if raw_meta is not None and not isinstance(raw_meta, Mapping):
        raise ValueError(f"Unsupported {kind} trial_meta for {item_id!r}: expected object or null.")
    return (
        None if raw_ver is None else int(raw_ver),
        None if raw_meta is None else dict(cast("Mapping[str, Any]", raw_meta)),
    )


def _strict_pos_int(raw: Any) -> int | None:
    if isinstance(raw, int) and not isinstance(raw, bool) and raw >= 1:
        return int(raw)
    return None


def _resolve_trial_digest(
    entry: Mapping[str, Any],
    trial_ver: int,
    primary_digest: str,
    draft_digests: Mapping[int, str],
    *,
    kind: str,
    item_id: str,
) -> str:
    entry_ver = _strict_pos_int(entry.get("version"))
    if entry_ver is not None and entry_ver == trial_ver:
        return primary_digest
    if trial_ver in draft_digests:
        return draft_digests[trial_ver]
    raise ValueError(f"Unresolved {kind} trial_version {trial_ver} for {item_id!r}.")


def _translate_trial_meta(
    trial_meta: dict[str, Any] | None,
    src_ver_to_dst_ver: Mapping[int, int],
) -> dict[str, Any] | None:
    if trial_meta is None:
        return None
    out = dict(trial_meta)
    if "prior_live_version" in out:
        src_prior = _strict_pos_int(out["prior_live_version"])
        if src_prior is not None and src_prior in src_ver_to_dst_ver:
            out["prior_live_version"] = src_ver_to_dst_ver[src_prior]
        else:
            out.pop("prior_live_version", None)
    return out


def _import_overlays(
    overlay_store: OverlayStore,
    parsed_overlays: Iterable[
        tuple[
            TemplateOverlay,
            str,
            int | None,
            int | None,
            list[tuple[int | None, TemplateOverlay]],
            str | None,
            dict[str, Any] | None,
        ]
    ],
    *,
    publish: bool,
    author: TemplateAuthor,
    note: str,
) -> dict[str, Any]:
    imported = 0
    skipped = 0
    published = 0
    staged = 0
    failed: list[str] = []

    for (
        ov_spec,
        target_status,
        src_primary_ver,
        src_trial_ver,
        draft_specs,
        trial_digest,
        trial_meta,
    ) in parsed_overlays:
        ov_digest = overlay_content_hash(ov_spec)
        existing = overlay_store.get_overlay(ov_spec.id)
        if existing is not None and existing.status == "retired":
            failed.append(ov_spec.id)
            continue

        existing_versions = overlay_store.list_versions(ov_spec.id)
        target_version: int | None = None
        if target_status == "live":
            already_live = False
            if existing is not None and existing.live_version is not None:
                live = overlay_store.get_version(ov_spec.id, existing.live_version)
                if live is not None and live.content_hash == ov_digest:
                    already_live = True
                    skipped += 1
                    target_version = live.version
            if not already_live:
                if existing is not None:
                    latest = overlay_store.get_version(ov_spec.id, existing.latest_version)
                    if latest is not None and latest.content_hash == ov_digest:
                        target_version = latest.version
                        skipped += 1
                    else:
                        target_version = overlay_store.save_version(ov_spec, author=author, note=note).version
                        imported += 1
                else:
                    target_version = overlay_store.save_version(ov_spec, author=author, note=note).version
                    imported += 1
                if publish:
                    overlay_store.publish(ov_spec.id, target_version, note=note)
                    published += 1
                else:
                    staged += 1
        else:
            if existing is not None:
                match = (
                    next((v for v in existing_versions if v.content_hash == ov_digest), None)
                    if target_status == "trial"
                    else overlay_store.get_version(ov_spec.id, existing.latest_version)
                )
                if match is not None and match.content_hash == ov_digest:
                    target_version = match.version
                    skipped += 1
                else:
                    target_version = overlay_store.save_version(ov_spec, author=author, note=note).version
                    imported += 1
                if target_status == "reviewed" and existing.status == "draft":
                    overlay_store.set_status(ov_spec.id, "reviewed", note=note)
            else:
                target_version = overlay_store.save_version(ov_spec, author=author, note=note).version
                imported += 1
                if target_status == "reviewed":
                    overlay_store.set_status(ov_spec.id, "reviewed", note=note)
            staged += 1

        all_versions = overlay_store.list_versions(ov_spec.id)
        digest_to_ver: dict[str, int] = {}
        for v in all_versions:
            digest_to_ver.setdefault(v.content_hash, v.version)
        src_ver_to_dst_ver: dict[int, int] = {}
        if src_primary_ver is not None and target_version is not None:
            src_ver_to_dst_ver[src_primary_ver] = target_version

        dst_live_ver = target_version if target_status == "live" else None
        distinct_trial_src = src_trial_ver is not None and target_status == "live" and src_primary_ver != src_trial_ver
        if draft_specs:
            for src_ver, dv_spec in draft_specs:
                dv_digest = overlay_content_hash(dv_spec)
                needs_distinct = (
                    distinct_trial_src
                    and src_ver == src_trial_ver
                    and dst_live_ver is not None
                    and dv_digest == ov_digest
                )
                if needs_distinct:
                    alt = next(
                        (v for v in all_versions if v.content_hash == dv_digest and v.version != dst_live_ver),
                        None,
                    )
                    if alt is not None:
                        skipped += 1
                        if src_ver is not None:
                            src_ver_to_dst_ver[src_ver] = alt.version
                        continue
                    saved_dv = overlay_store.save_version(dv_spec, author=author, note=note)
                    all_versions.append(saved_dv)
                    if src_ver is not None:
                        src_ver_to_dst_ver[src_ver] = saved_dv.version
                    imported += 1
                    continue
                if dv_digest in digest_to_ver:
                    skipped += 1
                    if src_ver is not None:
                        src_ver_to_dst_ver[src_ver] = digest_to_ver[dv_digest]
                    continue
                saved_dv = overlay_store.save_version(dv_spec, author=author, note=note)
                all_versions.append(saved_dv)
                digest_to_ver[dv_digest] = saved_dv.version
                if src_ver is not None:
                    src_ver_to_dst_ver[src_ver] = saved_dv.version
                imported += 1

        translated_meta = _translate_trial_meta(trial_meta, src_ver_to_dst_ver)
        trial_target: int | None = None
        if src_trial_ver is not None and src_trial_ver in src_ver_to_dst_ver:
            trial_target = src_ver_to_dst_ver[src_trial_ver]
        elif trial_digest is not None and trial_digest in digest_to_ver:
            trial_target = digest_to_ver[trial_digest]
        elif target_status == "trial" and src_trial_ver is None:
            trial_target = target_version

        if trial_target is not None:
            current = overlay_store.get_overlay(ov_spec.id)
            can_start = current is not None and (
                (target_status == "trial" and current.live_version is None)
                or (target_status == "live" and current.status == "live" and current.live_version != trial_target)
            )
            # Keep destination trial progress when re-importing the same active trial version.
            if can_start and current is not None and current.trial_version != trial_target:
                overlay_store.start_trial(ov_spec.id, trial_target, meta=translated_meta, note=note)

    return {
        "overlays": imported,
        "overlays_skipped": skipped,
        "overlays_published": published,
        "overlays_staged": staged,
        "overlays_failed": failed,
    }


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
    overlay_store: OverlayStore | None = None,
    verify_fn: Callable[[RoundTemplate, GeneratorRegistry, VerificationContext, int | None], VerificationReport]
    | None = None,
) -> dict[str, Any]:
    """Import snapshots, optional overlays, and template revisions sequentially from a portable release bundle.

    Entries are persisted one at a time (not in a single cross-template transaction). Rejects `seeds < 1`. Computes the
    canonical SHA-256 digest from `spec` (never trusting an unverified template hash) and skips entries already
    matching the live revision without appending a revision or moving either pointer. Generic `input_snapshots` hashes
    are stored as given unless `snapshot_validator(source, version_hash, meta, payload)` verifies them (for example
    via `strata_python.templates.etch`). Retired destination templates (or overlays) whose spec differs from the live
    revision are left untouched and reported in `failed` (or `overlays_failed`) rather than aborting mid-import.

    Entries marked `status: "draft"`, `"reviewed"`, or `"trial"` are **never** auto-published even when `publish=True`;
    `trial_version` and `trial_meta` are restored for `"trial"` entries and for `"live"` refinements whose trial spec
    is present in `draft_versions`. When re-importing an already-active `trial_version`, destination `trial_meta`
    progress takes precedence and is left untouched. `prior_live_version` is translated through destination revision
    numbers (never copied as a raw source-local integer). Explicit unresolved `trial_version` references fail during
    pre-validation before any snapshots or revisions are written. Entries marked `status: "live"` (or legacy entries
    omitting `status`) run destination `publish`-mode verification before promoting live when `publish=True`; failures
    stay staged and are listed in `failed`. Overlay entries without an explicit `status` default to `"draft"` so they
    are never auto-published."""
    if seeds is not None and seeds < 1:
        raise ValueError(f"seeds must be at least 1, got {seeds}")
    raw_templates = cast("list[Mapping[str, Any]]", bundle_data.get("templates", []))
    needs_publish = publish and any(e.get("status") in (None, "live") for e in raw_templates)
    if needs_publish and (registry is None or context_factory is None):
        raise ValueError("registry and context_factory are required when publish=True")

    # Pre-validate all template and overlay entries before writing any snapshots or revisions.
    parsed_templates: list[
        tuple[
            RoundTemplate,
            str | None,
            int | None,
            int | None,
            list[tuple[int | None, RoundTemplate]],
            str | None,
            dict[str, Any] | None,
        ]
    ] = []
    for entry in raw_templates:
        spec = RoundTemplate.model_validate(entry["spec"])
        raw_status = _validate_status(entry.get("status"), kind="template", item_id=spec.id)
        trial_ver, trial_meta = _validate_trial_fields(entry, kind="template", item_id=spec.id)
        src_primary_ver = _strict_pos_int(entry.get("version"))
        draft_specs: list[tuple[int | None, RoundTemplate]] = []
        draft_digests: dict[int, str] = {}
        for dv in cast("list[Mapping[str, Any]]", entry.get("draft_versions", ())):
            dv_spec = RoundTemplate.model_validate(dv["spec"])
            src_ver_int = _strict_pos_int(dv.get("version"))
            draft_specs.append((src_ver_int, dv_spec))
            if src_ver_int is not None:
                draft_digests[src_ver_int] = content_hash(dv_spec)
        trial_digest = (
            _resolve_trial_digest(
                entry,
                trial_ver,
                content_hash(spec),
                draft_digests,
                kind="template",
                item_id=spec.id,
            )
            if trial_ver is not None
            else None
        )
        parsed_templates.append((spec, raw_status, src_primary_ver, trial_ver, draft_specs, trial_digest, trial_meta))

    parsed_overlays: list[
        tuple[
            TemplateOverlay,
            str,
            int | None,
            int | None,
            list[tuple[int | None, TemplateOverlay]],
            str | None,
            dict[str, Any] | None,
        ]
    ] = []
    if overlay_store is not None:
        for ov_entry in cast("list[Mapping[str, Any]]", bundle_data.get("overlays", [])):
            ov_spec = TemplateOverlay.model_validate(ov_entry["spec"])
            raw_ov_status = _validate_status(ov_entry.get("status"), kind="overlay", item_id=ov_spec.id)
            # Legacy overlay entries without an explicit status stay staged as draft (never auto-published).
            target_ov_status = "draft" if raw_ov_status is None else raw_ov_status
            ov_trial_ver, ov_trial_meta = _validate_trial_fields(ov_entry, kind="overlay", item_id=ov_spec.id)
            ov_src_primary_ver = _strict_pos_int(ov_entry.get("version"))
            ov_draft_specs: list[tuple[int | None, TemplateOverlay]] = []
            ov_draft_digests: dict[int, str] = {}
            for dv in cast("list[Mapping[str, Any]]", ov_entry.get("draft_versions", ())):
                dv_spec = TemplateOverlay.model_validate(dv["spec"])
                src_ver_int = _strict_pos_int(dv.get("version"))
                ov_draft_specs.append((src_ver_int, dv_spec))
                if src_ver_int is not None:
                    ov_draft_digests[src_ver_int] = overlay_content_hash(dv_spec)
            ov_trial_digest = (
                _resolve_trial_digest(
                    ov_entry,
                    ov_trial_ver,
                    overlay_content_hash(ov_spec),
                    ov_draft_digests,
                    kind="overlay",
                    item_id=ov_spec.id,
                )
                if ov_trial_ver is not None
                else None
            )
            parsed_overlays.append(
                (
                    ov_spec,
                    target_ov_status,
                    ov_src_primary_ver,
                    ov_trial_ver,
                    ov_draft_specs,
                    ov_trial_digest,
                    ov_trial_meta,
                )
            )

    snaps_imported = 0
    for source, raw_snap in cast("Mapping[str, Mapping[str, Any]]", bundle_data.get("input_snapshots", {})).items():
        version_hash = str(raw_snap["version_hash"])
        meta = cast("Mapping[str, Any]", raw_snap.get("meta", {}))
        payload = raw_snap.get("payload", {})
        if snapshot_validator is not None:
            snapshot_validator(source, version_hash, meta, payload)
        store.save_snapshot(source, version_hash, meta, payload)
        snaps_imported += 1

    overlay_counts: dict[str, Any] | None = None
    if overlay_store is not None:
        overlay_counts = _import_overlays(
            overlay_store,
            parsed_overlays,
            publish=publish,
            author=author,
            note=note,
        )

    # Build verification context after snapshots and overlays are saved so newly imported rows are visible.
    ctx = context_factory() if needs_publish and context_factory is not None else None
    tpls_imported = 0
    tpls_skipped = 0
    published = 0
    staged = 0
    failed: list[str] = []

    for spec, raw_status, src_primary_ver, src_trial_ver, draft_specs, trial_digest, trial_meta in parsed_templates:
        digest = content_hash(spec)
        is_live_entry = raw_status is None or raw_status == "live"
        existing = store.get_template(spec.id)
        if existing is not None and existing.status == "retired":
            failed.append(spec.id)
            continue

        existing_versions = store.list_versions(spec.id)
        target_version: int | None = None
        if is_live_entry:
            already_live = False
            if existing is not None and existing.live_version is not None:
                live = store.get_version(spec.id, existing.live_version)
                if live is not None and live.content_hash == digest:
                    already_live = True
                    target_version = live.version
                    tpls_skipped += 1
            if not already_live:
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
                    if verify_fn is not None:
                        report = verify_fn(stored.spec, registry, ctx, seeds)
                    else:
                        report = verify_template(stored.spec, registry, ctx, mode="publish", seeds=seeds)
                    if report.ok:
                        store.publish(spec.id, target_version, review_summary=verification_summary(report), note=note)
                        published += 1
                    else:
                        staged += 1
                        failed.append(spec.id)
                else:
                    staged += 1
        else:
            # Draft / reviewed / trial entry: never auto-publish even when `publish=True`.
            if existing is not None:
                match = (
                    next((v for v in existing_versions if v.content_hash == digest), None)
                    if raw_status == "trial"
                    else store.get_version(spec.id, existing.latest_version)
                )
                if match is not None and match.content_hash == digest:
                    target_version = match.version
                    tpls_skipped += 1
                else:
                    target_version = store.save_version(spec, author=author, note=note).version
                    tpls_imported += 1
                if raw_status == "reviewed" and existing.status == "draft":
                    store.set_status(spec.id, "reviewed", note=note)
            else:
                target_version = store.save_version(spec, author=author, note=note).version
                tpls_imported += 1
                if raw_status == "reviewed":
                    store.set_status(spec.id, "reviewed", note=note)
            staged += 1

        all_versions = store.list_versions(spec.id)
        digest_to_ver: dict[str, int] = {}
        for v in all_versions:
            digest_to_ver.setdefault(v.content_hash, v.version)
        src_ver_to_dst_ver: dict[int, int] = {}
        if src_primary_ver is not None and target_version is not None:
            src_ver_to_dst_ver[src_primary_ver] = target_version

        dst_live_ver = target_version if is_live_entry else None
        distinct_trial_src = src_trial_ver is not None and is_live_entry and src_primary_ver != src_trial_ver
        if draft_specs:
            for src_ver, dv_spec in draft_specs:
                dv_digest = content_hash(dv_spec)
                needs_distinct = (
                    distinct_trial_src and src_ver == src_trial_ver and dst_live_ver is not None and dv_digest == digest
                )
                if needs_distinct:
                    alt = next(
                        (v for v in all_versions if v.content_hash == dv_digest and v.version != dst_live_ver),
                        None,
                    )
                    if alt is not None:
                        tpls_skipped += 1
                        if src_ver is not None:
                            src_ver_to_dst_ver[src_ver] = alt.version
                        continue
                    saved_dv = store.save_version(dv_spec, author=author, note=note)
                    all_versions.append(saved_dv)
                    if src_ver is not None:
                        src_ver_to_dst_ver[src_ver] = saved_dv.version
                    tpls_imported += 1
                    continue
                if dv_digest in digest_to_ver:
                    tpls_skipped += 1
                    if src_ver is not None:
                        src_ver_to_dst_ver[src_ver] = digest_to_ver[dv_digest]
                    continue
                saved_dv = store.save_version(dv_spec, author=author, note=note)
                all_versions.append(saved_dv)
                digest_to_ver[dv_digest] = saved_dv.version
                if src_ver is not None:
                    src_ver_to_dst_ver[src_ver] = saved_dv.version
                tpls_imported += 1

        translated_meta = _translate_trial_meta(trial_meta, src_ver_to_dst_ver)
        trial_target: int | None = None
        if src_trial_ver is not None and src_trial_ver in src_ver_to_dst_ver:
            trial_target = src_ver_to_dst_ver[src_trial_ver]
        elif trial_digest is not None and trial_digest in digest_to_ver:
            trial_target = digest_to_ver[trial_digest]
        elif raw_status == "trial" and src_trial_ver is None:
            trial_target = target_version

        if trial_target is not None:
            current = store.get_template(spec.id)
            can_start = current is not None and (
                (raw_status == "trial" and current.live_version is None)
                or (is_live_entry and current.status == "live" and current.live_version != trial_target)
            )
            # Keep destination trial progress when re-importing the same active trial version.
            if can_start and current is not None and current.trial_version != trial_target:
                store.start_trial(spec.id, trial_target, meta=translated_meta, note=note)

    result: dict[str, Any] = {
        "snapshots": snaps_imported,
        "templates": tpls_imported,
        "skipped": tpls_skipped,
        "published": published,
        "staged": staged,
        "failed": failed,
    }
    if overlay_counts is not None:
        result.update(overlay_counts)
    return result
