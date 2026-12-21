"""Capture, persist and replay content-addressed strata-etch assets for round templates.

`EtchAssetSnapshots` uses the real `clients.etch.EtchClient` and the existing `[db]` `TemplateStore`; it is neither a
second client nor another store. A capture contains the selected names, the complete upstream manifest, full region
geometry and the actual SVG/PNG bytes (base64 in JSON). Replay never fetches a live URL: `PinnedEtchSnapshot.svg()` /
`png()` return the bytes whose SHA-256 was checked while decoding, and `verification_context()` supplies full regions.

The module imports SQLAlchemy only for type checking, so decoding an exported payload remains available without the
`[db]` extra. Capturing and loading require a real `TemplateStore`.
"""

from __future__ import annotations

import base64
import binascii
import datetime
import hashlib
import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Annotated, Any, Literal, Self, cast

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from strata_python.clients.etch import EtchClient, ManifestItem, PictureMeta
from strata_python.templates.model import EtchAsset, VerificationContext, all_snapshot_pins

if TYPE_CHECKING:
    from strata_python.templates.store import StoredSnapshot, TemplateStore

ETCH_SNAPSHOT_SOURCE = "etch_manifest"
ETCH_SNAPSHOT_SCHEMA_VERSION = 1
ETCH_SNAPSHOT_KIND = "etch_asset_snapshot"
_SHA256 = r"^[0-9a-f]{64}$"
_MANIFEST_HASH = r"^[0-9a-f]{16,64}$"
_RAW_ICON_PREFIXES = ("noto:", "lucide:")
_NUMERIC_NAME = re.compile(r"^[+-]?\d+$")

Sha256 = Annotated[str, Field(pattern=_SHA256)]
Coordinate = Annotated[float, Field(ge=0, le=1)]


class EtchSnapshotError(ValueError):
    """A selector, upstream answer, stored payload or portable export is not a valid pinned Etch snapshot."""


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class _Raw(_Strict):
    # `raw` transport envelopes deliberately retain fields introduced by a newer Etch server. The typed snapshot
    # fields around them remain strict; these two models are the compatibility boundary, not an arbitrary payload bag.
    model_config = ConfigDict(extra="allow", frozen=True, strict=True)


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _payload_hash(payload: EtchSnapshotPayload) -> str:
    return _sha256(_canonical(payload.model_dump(mode="json")).encode("utf-8"))


def _check_name(name: str) -> str:
    if not name or name.strip() != name:
        raise EtchSnapshotError(f"Etch picture names must be non-empty and trimmed; got {name!r}.")
    if name.lower().startswith(_RAW_ICON_PREFIXES) or _NUMERIC_NAME.fullmatch(name):
        raise EtchSnapshotError(f"Etch asset reference {name!r} is not a descriptive picture name.")
    return name


def _names(names: Iterable[str]) -> tuple[str, ...]:
    if isinstance(names, str):
        raise EtchSnapshotError("Pass an iterable of descriptive Etch names, not one bare string.")
    # Sorting and deduplicating make re-capturing the same logical selection content-idempotent.
    return tuple(sorted({_check_name(name) for name in names}))


def _decode_binary(label: str, encoded: str, expected_sha256: str, *, kind: Literal["SVG", "PNG"]) -> bytes:
    prefix = f"{kind}: "
    try:
        data = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError(f"{prefix}{label} is not canonical base64.") from exc
    if not data:
        raise ValueError(f"{prefix}{label} is empty.")
    if base64.b64encode(data).decode("ascii") != encoded:
        # Pad bits and excess padding otherwise let two different canonical payloads encode the same bytes.
        raise ValueError(f"{prefix}{label} is not canonical base64.")
    actual = _sha256(data)
    if actual != expected_sha256:
        raise ValueError(f"{prefix}{label} SHA-256 mismatch: expected {expected_sha256}, got {actual}.")
    return data


def _region_id(region: EtchSnapshotRegion | str) -> str:
    return region if isinstance(region, str) else region.id


class EtchSnapshotRegion(_Strict):
    """Polygon/rectangle/circle geometry shared by stored snapshots and the quiz verifier."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=False)

    id: str = Field(min_length=1)
    label: str = ""
    shape: Literal["polygon", "rect", "circle"]
    points: tuple[tuple[Coordinate, Coordinate], ...] | None = None
    x0: Coordinate | None = None
    y0: Coordinate | None = None
    x1: Coordinate | None = None
    y1: Coordinate | None = None
    x: Coordinate | None = None
    y: Coordinate | None = None
    r: Annotated[float, Field(gt=0, le=1)] | None = None

    @model_validator(mode="after")
    def check_geometry(self) -> Self:
        groups: dict[str, tuple[bool, tuple[Any, ...]]] = {
            "polygon": (self.points is not None, (self.x0, self.y0, self.x1, self.y1, self.x, self.y, self.r)),
            "rect": (
                all(v is not None for v in (self.x0, self.y0, self.x1, self.y1)),
                (self.points, self.x, self.y, self.r),
            ),
            "circle": (
                all(v is not None for v in (self.x, self.y, self.r)),
                (self.points, self.x0, self.y0, self.x1, self.y1),
            ),
        }
        present, forbidden = groups[self.shape]
        if not present or any(v is not None for v in forbidden):
            raise ValueError(f"{self.shape} region {self.id!r} has missing geometry or fields for another shape.")
        if self.shape == "polygon" and self.points is not None and len(self.points) < 3:
            raise ValueError(f"Polygon region {self.id!r} needs at least three points.")
        if self.shape == "rect":
            if self.x0 is None or self.y0 is None or self.x1 is None or self.y1 is None:
                raise ValueError(f"Rectangle region {self.id!r} is incomplete.")
            if self.x0 >= self.x1 or self.y0 >= self.y1:
                raise ValueError(f"Rectangle region {self.id!r} needs x0 < x1 and y0 < y1.")
        return self


class EtchSnapshotManifestItem(_Raw):
    name: str = Field(min_length=1)
    heading: str = ""
    kind: str = "illustration"
    svg_sha256: Sha256
    regions_hash: str = ""


class EtchSnapshotManifest(_Raw):
    manifest_hash: str = Field(pattern=_MANIFEST_HASH)
    look: str = Field(min_length=1)
    items: tuple[EtchSnapshotManifestItem, ...]


class EtchSnapshotSource(_Strict):
    manifest_hash: str = Field(pattern=_MANIFEST_HASH)
    source_commit: str | None = None
    service_version: str | None = None


class EtchSnapshotAsset(_Strict):
    name: str = Field(min_length=1)
    heading: str = ""
    kind: str = Field(min_length=1)
    look: str = Field(min_length=1)
    svg_sha256: Sha256
    regions_hash: str = ""
    spec_version: int | None = Field(default=None, ge=1)
    # Full dictionaries are canonical. Legacy ID strings and `{id: region}` objects decode for existing stores, but a
    # new capture always writes complete regions from Etch metadata.
    regions: tuple[str | EtchSnapshotRegion, ...] = ()
    alt: str = ""
    licence: str = ""
    attribution: str = ""
    metadata: dict[str, Any]
    svg: str
    png: str
    png_sha256: Sha256

    @field_validator("regions", mode="before")
    @classmethod
    def stored_region_object(cls, value: Any) -> Any:
        if isinstance(value, list | tuple):
            items: list[Any] = list(cast("Iterable[Any]", value))
            return tuple(
                region if isinstance(region, str) else EtchSnapshotRegion.model_validate(region) for region in items
            )
        if not isinstance(value, dict):
            return value
        value = cast("dict[str, Any]", value)
        out: list[str | EtchSnapshotRegion] = []
        for region_id, raw in value.items():
            if isinstance(raw, str):
                # Old stores sometimes used `{region_id: label}`. Keep the public ID, not an invented rectangle.
                out.append(region_id)
            elif isinstance(raw, dict):
                item: dict[str, Any] = dict(cast("dict[str, Any]", raw))
                if "id" in item and item["id"] != region_id:
                    raise ValueError(f"Stored region key {region_id!r} disagrees with its id {item['id']!r}.")
                item.setdefault("id", region_id)
                out.append(EtchSnapshotRegion.model_validate(item))
            else:
                return value
        return tuple(out)

    @field_validator("metadata", mode="before")
    @classmethod
    def stored_authoritative_metadata(cls, value: Any) -> Any:
        # The public template contract is descriptive names, even though older Etch v1 responses include a DB ID.
        if isinstance(value, dict):
            return {key: item for key, item in cast("dict[str, Any]", value).items() if key != "picture_id"}
        return value

    @model_validator(mode="after")
    def check_content(self) -> Self:
        _check_name(self.name)
        for key, value in (
            ("name", self.name),
            ("heading", self.heading),
            ("kind", self.kind),
            ("look", self.look),
            ("svg_sha256", self.svg_sha256),
            ("regions_hash", self.regions_hash),
            ("spec_version", self.spec_version),
            ("alt", self.alt),
            ("licence", self.licence),
            ("attribution", self.attribution),
        ):
            if key not in self.metadata or self.metadata[key] != value:
                raise ValueError(f"Asset metadata field {key!r} is missing or disagrees with the pinned value.")
        authoritative_regions = self.metadata.get("regions")
        normalized_metadata = () if authoritative_regions is None else self.stored_region_object(authoritative_regions)
        if not isinstance(normalized_metadata, tuple):
            raise ValueError(f"Asset metadata for {self.name!r} must include its full regions object or null.")
        raw_regions = cast("tuple[Any, ...]", normalized_metadata)
        if self.regions != raw_regions:
            raise ValueError(f"Asset regions for {self.name!r} disagree with the authoritative metadata.")
        ids = [_region_id(region) for region in self.regions]
        if any(not region_id for region_id in ids) or len(set(ids)) != len(ids):
            raise ValueError(f"Picture {self.name!r} has empty or duplicate region IDs.")
        return self

    def verification_asset(self) -> EtchAsset:
        return EtchAsset(
            name=self.name,
            look=self.look,
            svg_sha256=self.svg_sha256,
            regions=tuple(
                region if isinstance(region, str) else region.model_dump(mode="json", exclude_none=True)
                for region in self.regions
            ),
        )


class EtchSnapshotPayload(_Strict):
    schema_version: Literal[1]
    kind: Literal["etch_asset_snapshot"]
    look: str = Field(min_length=1)
    png_size: int = Field(ge=1)
    source: EtchSnapshotSource
    manifest: EtchSnapshotManifest
    assets: dict[str, EtchSnapshotAsset] = Field(min_length=1)

    @model_validator(mode="after")
    def check_manifest_and_selection(self) -> Self:
        if self.look.strip() != self.look or self.manifest.look != self.look:
            raise ValueError("Snapshot look must be trimmed and exactly match the captured manifest look.")
        if self.source.manifest_hash != self.manifest.manifest_hash:
            raise ValueError("Source provenance disagrees with manifest.manifest_hash.")
        manifest_items: dict[str, ManifestItem | EtchSnapshotManifestItem] = {}
        for item in self.manifest.items:
            if item.name in manifest_items:
                raise ValueError(f"Manifest contains duplicate picture name {item.name!r}.")
            manifest_items[item.name] = item
        for name, asset in self.assets.items():
            _check_name(name)
            if asset.name != name or asset.look != self.look:
                raise ValueError(f"Asset key {name!r} disagrees with its name or the snapshot look.")
            item = manifest_items.get(name)
            if item is None:
                raise ValueError(f"Selected picture {name!r} is absent from the captured manifest.")
            if (item.heading, item.kind, item.svg_sha256, item.regions_hash) != (
                asset.heading,
                asset.kind,
                asset.svg_sha256,
                asset.regions_hash,
            ):
                raise ValueError(f"Picture {name!r} disagrees with its manifest item.")
        return self


class EtchSnapshotMeta(_Strict):
    schema_version: Literal[1]
    kind: Literal["etch_asset_snapshot"]
    look: str = Field(min_length=1)
    png_size: int = Field(ge=1)
    manifest_hash: str = Field(pattern=_MANIFEST_HASH)
    names: tuple[str, ...] = Field(min_length=1)


class _Export(_Strict):
    version_hash: Sha256
    meta: dict[str, Any]
    payload: dict[str, Any]


def _meta_for(payload: EtchSnapshotPayload) -> EtchSnapshotMeta:
    return EtchSnapshotMeta(
        schema_version=ETCH_SNAPSHOT_SCHEMA_VERSION,
        kind=ETCH_SNAPSHOT_KIND,
        look=payload.look,
        png_size=payload.png_size,
        manifest_hash=payload.manifest.manifest_hash,
        names=tuple(sorted(payload.assets)),
    )


def _validate(model: type[BaseModel], value: Any, label: str) -> Any:
    try:
        # JSON validation gives tuples strict, portable array handling in both live captures and decoded releases.
        return model.model_validate_json(_canonical(value))
    except (ValidationError, ValueError, TypeError) as exc:
        raise EtchSnapshotError(f"Invalid {label}: {exc}") from exc


def decode(
    payload: Mapping[str, Any],
    *,
    version_hash: str | None = None,
    meta: Mapping[str, Any] | None = None,
    fetched_at: datetime.datetime | None = None,
) -> PinnedEtchSnapshot:
    """Strictly decode a payload and verify every binary digest and, when supplied, its immutable version hash."""
    parsed = cast("EtchSnapshotPayload", _validate(EtchSnapshotPayload, payload, "Etch snapshot payload"))
    actual_hash = _payload_hash(parsed)
    if version_hash is not None and actual_hash != version_hash:
        raise EtchSnapshotError(f"Snapshot version_hash mismatch: expected {version_hash}, got {actual_hash}.")
    expected_meta = _meta_for(parsed)
    if meta is not None:
        given_meta = cast("EtchSnapshotMeta", _validate(EtchSnapshotMeta, meta, "Etch snapshot metadata"))
        if given_meta != expected_meta:
            raise EtchSnapshotError("Snapshot metadata does not match its immutable payload.")
    svg: dict[str, bytes] = {}
    png: dict[str, bytes] = {}
    try:
        for name, asset in parsed.assets.items():
            svg[name] = _decode_binary(f"{name}.svg", asset.svg, asset.svg_sha256, kind="SVG")
            png[name] = _decode_binary(f"{name}.png", asset.png, asset.png_sha256, kind="PNG")
    except ValueError as exc:
        raise EtchSnapshotError(str(exc)) from exc
    assets = {name: asset.verification_asset() for name, asset in parsed.assets.items()}
    return PinnedEtchSnapshot(
        version_hash=actual_hash,
        payload=parsed,
        meta=expected_meta,
        assets=MappingProxyType(assets),
        fetched_at=fetched_at,
        _svg=MappingProxyType(svg),
        _png=MappingProxyType(png),
    )


@dataclass(frozen=True)
class PinnedEtchSnapshot:
    """A validated immutable replay, never a reference to a mutable Etch endpoint."""

    version_hash: str
    payload: EtchSnapshotPayload
    meta: EtchSnapshotMeta
    assets: Mapping[str, EtchAsset]
    fetched_at: datetime.datetime | None = None
    _svg: Mapping[str, bytes] = field(default_factory=dict[str, bytes], repr=False)
    _png: Mapping[str, bytes] = field(default_factory=dict[str, bytes], repr=False)

    @property
    def source(self) -> str:
        return ETCH_SNAPSHOT_SOURCE

    @property
    def look(self) -> str:
        return self.payload.look

    @property
    def png_size(self) -> int:
        return self.payload.png_size

    @property
    def source_commit(self) -> str | None:
        return self.payload.source.source_commit

    def asset(self, name: str) -> EtchAsset:
        try:
            return self.assets[name]
        except KeyError:
            raise KeyError(f"Picture {name!r} is not in pinned snapshot {self.version_hash}.") from None

    def svg(self, name: str) -> bytes:
        """The exact pinned SVG bytes; no live URL is consulted."""
        self.asset(name)
        return self._svg[name]

    def png(self, name: str, *, size: int | None = None) -> bytes:
        """The exact pinned PNG bytes; requesting an unpinned size is an error, not a live render."""
        self.asset(name)
        if size is not None and size != self.png_size:
            raise ValueError(f"Snapshot pins PNG size {self.png_size}, not {size}.")
        return self._png[name]

    def verification_context(self, base: VerificationContext | None = None) -> VerificationContext:
        """Compose this pin without losing base assets or silently replacing a different same-name asset."""
        current = base or VerificationContext()
        current_assets = current.etch_assets or {}
        for name, asset in self.assets.items():
            existing = current_assets.get(name)
            if existing is not None and existing != asset:
                raise EtchSnapshotError(
                    f"Cannot compose Etch snapshots: picture {name!r} has a different look, digest or region content."
                )
        pins = all_snapshot_pins(current)
        pins[ETCH_SNAPSHOT_SOURCE] = tuple(sorted({*pins.get(ETCH_SNAPSHOT_SOURCE, ()), self.version_hash}))
        return replace(
            current,
            # Only the identical verification identity is idempotent; replacing another look or digest is ambiguous.
            etch_assets=MappingProxyType({**current_assets, **self.assets}),
            input_sources=current.input_sources | {ETCH_SNAPSHOT_SOURCE},
            snapshots={**current.snapshots, ETCH_SNAPSHOT_SOURCE: self.version_hash},
            snapshot_pins=MappingProxyType(pins),
        )

    def export(self) -> dict[str, Any]:
        """The exact `input_snapshots.etch_manifest` entry used by `TemplateStore.export_release` and R2 bundles."""
        return {
            "version_hash": self.version_hash,
            "meta": self.meta.model_dump(mode="json"),
            "payload": self.payload.model_dump(mode="json"),
        }


def _provenance(manifest_hash: str, health: Mapping[str, Any], raw_manifest: Mapping[str, Any]) -> dict[str, Any]:
    commit = health.get("commit")
    if not isinstance(commit, str) or not commit:
        commit = next(
            (
                raw_manifest[key]
                for key in ("source_commit", "commit", "git_commit")
                if isinstance(raw_manifest.get(key), str) and raw_manifest[key]
            ),
            None,
        )
    version = health.get("version")
    return {
        "manifest_hash": manifest_hash,
        "source_commit": commit,
        "service_version": version if isinstance(version, str) and version else None,
    }


def _manifest_item(items: tuple[ManifestItem, ...]) -> dict[str, ManifestItem]:
    by_name: dict[str, ManifestItem] = {}
    for item in items:
        if item.name in by_name:
            raise EtchSnapshotError(f"Etch manifest returned duplicate picture name {item.name!r}.")
        by_name[item.name] = item
    return by_name


def _capture_asset(
    client: EtchClient,
    item: ManifestItem,
    *,
    look: str,
    png_size: int,
    require_regions: bool,
) -> dict[str, Any]:
    name = item.name
    meta: PictureMeta = client.meta(name, look=look)
    if meta.name != name or meta.look != look:
        raise EtchSnapshotError(f"Etch metadata for {name!r} does not exactly match the selected name and look.")
    # The manifest is the fallback for absent catalogue fields, but explicit stale metadata still fails.
    heading = meta.heading if "heading" in meta.raw else item.heading
    kind = meta.kind if "kind" in meta.raw else item.kind
    if (
        ("heading" in meta.raw and meta.heading != item.heading)
        or ("kind" in meta.raw and meta.kind != item.kind)
        or meta.svg_sha256 != item.svg_sha256
    ):
        raise EtchSnapshotError(f"Etch metadata for {name!r} changed after the manifest was captured.")
    svg = client.svg(name, look=look)
    actual_svg_hash = _sha256(svg)
    if actual_svg_hash != item.svg_sha256 or actual_svg_hash != meta.svg_sha256:
        raise EtchSnapshotError(
            f"SVG SHA-256 mismatch for {name!r}: manifest {item.svg_sha256}, actual {actual_svg_hash}."
        )
    png = client.png(name, look=look, size=png_size)
    if not png:
        raise EtchSnapshotError(f"Etch returned an empty PNG for {name!r}.")
    regions = [] if meta.regions is None else [dict(region.raw) for region in meta.regions]
    if require_regions and not regions:
        raise EtchSnapshotError(f"Etch picture {name!r} has no regional image metadata for a hotspot template.")
    metadata = dict(meta.raw)
    upstream_regions_hash = metadata.get("regions_hash")
    if upstream_regions_hash is not None and upstream_regions_hash != item.regions_hash:
        raise EtchSnapshotError(f"Etch regions_hash for {name!r} disagrees with the captured manifest.")
    # meta.raw may omit regions_hash and defaulted fields; the typed client is authoritative for those defaults.
    # IDs are an internal database concern; every public reference and lookup key stays the descriptive name.
    metadata.pop("picture_id", None)
    metadata.update(
        name=meta.name,
        heading=heading,
        kind=kind,
        look=meta.look,
        svg_sha256=actual_svg_hash,
        regions_hash=item.regions_hash,
        spec_version=meta.spec_version,
        regions=regions,
        alt=meta.alt,
        licence=meta.licence,
        attribution=meta.attribution,
    )
    return {
        "name": name,
        "heading": heading,
        "kind": kind,
        "look": meta.look,
        "svg_sha256": actual_svg_hash,
        "regions_hash": item.regions_hash,
        "spec_version": meta.spec_version,
        "regions": regions,
        "alt": meta.alt,
        "licence": meta.licence,
        "attribution": meta.attribution,
        "metadata": metadata,
        "svg": base64.b64encode(svg).decode("ascii"),
        "png": base64.b64encode(png).decode("ascii"),
        "png_sha256": _sha256(png),
    }


def _portable_release_entry(snapshots: Mapping[str, Any]) -> Mapping[str, Any]:
    """Narrow a transport dictionary once; pyright otherwise propagates its untyped Mapping item through playback."""
    entry = snapshots.get(ETCH_SNAPSHOT_SOURCE)
    if not isinstance(entry, Mapping):
        raise EtchSnapshotError(f"Release input_snapshots.{ETCH_SNAPSHOT_SOURCE} entry must be an object.")
    return cast("Mapping[str, Any]", entry)


class EtchAssetSnapshots:
    """Reusable capture/replay adapter over one real `EtchClient` and the existing `TemplateStore`."""

    def __init__(self, store: TemplateStore) -> None:
        self.store = store

    def capture(
        self,
        client: EtchClient,
        names: Iterable[str],
        *,
        look: str | None = None,
        png_size: int = 256,
        require_regions: bool = False,
        at: datetime.datetime | None = None,
    ) -> PinnedEtchSnapshot:
        """Fetch the selected names once, reject mixed/unapproved content, then save one immutable snapshot."""
        selected = _names(names)
        if not selected:
            raise EtchSnapshotError("Select at least one descriptive Etch picture name.")
        if look is not None and (not look or look.strip() != look):
            raise EtchSnapshotError("Etch look must be a non-empty trimmed string or None for the service default.")
        if isinstance(png_size, bool) or png_size < 1:
            raise EtchSnapshotError("PNG size must be a positive integer.")
        health = client.health()
        manifest = client.manifest(look=look)
        if look is not None and manifest.look != look:
            raise EtchSnapshotError(f"Etch look {look!r} is unavailable; manifest fell back to {manifest.look!r}.")
        pinned_look = manifest.look
        if not pinned_look or pinned_look.strip() != pinned_look:
            raise EtchSnapshotError(f"Etch manifest returned invalid look {pinned_look!r}.")
        items = _manifest_item(manifest.items)
        missing = [name for name in selected if name not in items]
        if missing:
            raise EtchSnapshotError(f"Etch manifest does not approve selected names: {', '.join(missing)}.")
        payload = {
            "schema_version": ETCH_SNAPSHOT_SCHEMA_VERSION,
            "kind": ETCH_SNAPSHOT_KIND,
            "look": pinned_look,
            "png_size": png_size,
            "source": _provenance(manifest.manifest_hash, health, manifest.raw),
            "manifest": dict(manifest.raw),
            "assets": {
                name: _capture_asset(
                    client, items[name], look=pinned_look, png_size=png_size, require_regions=require_regions
                )
                for name in selected
            },
        }
        candidate = decode(payload)
        stored = self.store.save_snapshot(
            ETCH_SNAPSHOT_SOURCE,
            candidate.version_hash,
            candidate.meta.model_dump(mode="json"),
            candidate.payload.model_dump(mode="json"),
            at=at,
        )
        # `save_snapshot` idempotently returns the original row. Decode that row, not the newer candidate, so even a
        # future store bug can never make the caller believe immutable bytes were silently replaced.
        return self._decode_stored(stored)

    def load(self, version_hash: str) -> PinnedEtchSnapshot:
        """Load an exact immutable version; resolving a current/live name is intentionally not replay."""
        stored = self.store.get_snapshot(ETCH_SNAPSHOT_SOURCE, version_hash)
        if stored is None:
            raise KeyError(f"Unknown {ETCH_SNAPSHOT_SOURCE} snapshot {version_hash!r}.")
        return self._decode_stored(stored)

    def import_snapshot(
        self, exported: Mapping[str, Any], *, at: datetime.datetime | None = None
    ) -> PinnedEtchSnapshot:
        """Validate and import one portable `input_snapshots.etch_manifest` entry without fetching Etch."""
        entry = cast("_Export", _validate(_Export, exported, "portable Etch snapshot"))
        candidate = decode(entry.payload, version_hash=entry.version_hash, meta=entry.meta)
        stored = self.store.save_snapshot(
            ETCH_SNAPSHOT_SOURCE,
            candidate.version_hash,
            candidate.meta.model_dump(mode="json"),
            candidate.payload.model_dump(mode="json"),
            at=at,
        )
        return self._decode_stored(stored)

    def import_release(self, release: Mapping[str, Any], *, at: datetime.datetime | None = None) -> PinnedEtchSnapshot:
        """Import only this adapter's entry from a generic `TemplateStore.export_release` / R2 bundle."""
        raw_snapshots: object = release.get("input_snapshots")
        if not isinstance(raw_snapshots, Mapping):
            raise EtchSnapshotError(f"Release has no input_snapshots.{ETCH_SNAPSHOT_SOURCE} entry.")
        snapshots: Mapping[str, Any] = cast("Mapping[str, Any]", raw_snapshots)
        entry = _portable_release_entry(snapshots)
        return self.import_snapshot(entry, at=at)

    @staticmethod
    def _decode_stored(stored: StoredSnapshot) -> PinnedEtchSnapshot:
        raw_payload = stored.payload
        if not isinstance(raw_payload, dict):
            raise EtchSnapshotError("Stored Etch snapshot payload must be an object.")
        return decode(
            cast("Mapping[str, Any]", raw_payload),
            version_hash=stored.version_hash,
            meta=stored.meta,
            fetched_at=stored.fetched_at,
        )


__all__ = [
    "ETCH_SNAPSHOT_KIND",
    "ETCH_SNAPSHOT_SCHEMA_VERSION",
    "ETCH_SNAPSHOT_SOURCE",
    "EtchAssetSnapshots",
    "EtchSnapshotAsset",
    "EtchSnapshotError",
    "EtchSnapshotManifest",
    "EtchSnapshotManifestItem",
    "EtchSnapshotMeta",
    "EtchSnapshotPayload",
    "EtchSnapshotRegion",
    "EtchSnapshotSource",
    "PinnedEtchSnapshot",
    "decode",
]
