"""Portable Etch pins: real HTTP to one store, a JSON release, then another SQLite store with no live client."""

from __future__ import annotations

import base64
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest
from conftest import LOOK, NAME, OTHER, PNG, REGIONS, SLASH_META_NAME, SLASH_NAME, SVG, EtchFixture
from conftest import open_template_store as store_at

from strata_python.clients.etch import EtchClient
from strata_python.templates.etch import ETCH_SNAPSHOT_SOURCE, EtchAssetSnapshots, EtchSnapshotError
from strata_python.templates.model import EtchAsset, VerificationContext
from strata_python.templates.store import TemplateStore


def test_etch_release_survives_live_approval_change(
    etch_client: EtchClient, etch_store: TemplateStore, etch_service: EtchFixture, tmp_path: Path
) -> None:
    adapter = EtchAssetSnapshots(etch_store)
    pinned = adapter.capture(etch_client, [NAME, NAME], look=LOOK, png_size=128)
    release = etch_store.export_release("portable", app_version="1.0")
    assert release["input_snapshots"][ETCH_SNAPSHOT_SOURCE]["version_hash"] == pinned.version_hash
    original = pinned.export()

    # An approval later disappears and the asset develops in live Etch. The release still resolves no URL.
    etch_service.names = []
    etch_service.regions[NAME] = []
    etch_service.svg[NAME] = SVG.replace(b"circle", b"ellipse")
    carried = json.loads(json.dumps(release).encode())  # The ordinary JSON/R2 transport boundary, without R2 deps.
    replay = EtchAssetSnapshots(store_at(tmp_path / "replay.sqlite")).import_release(carried)
    assert replay.export() == original
    assert replay.svg(NAME) == SVG
    assert replay.png(NAME) == PNG
    assert replay.asset(NAME).region("waxing") == REGIONS[0]
    assert replay.payload.assets[NAME].licence == "Example Licence"
    # A caller keeps its other assets and snapshot bindings when composing an immutable pinned context.
    existing = EtchAsset(name="existing-picture", regions=("legacy-region",))
    context = VerificationContext(
        etch_assets={existing.name: existing},
        input_sources={"an_existing_source"},
        snapshots={"an_existing_source": "abc"},
    )
    loaded = replay.verification_context(base=context)
    assert loaded.snapshots == {"an_existing_source": "abc", ETCH_SNAPSHOT_SOURCE: pinned.version_hash}
    assert loaded.etch_assets == {existing.name: existing, NAME: replay.asset(NAME)}
    assert loaded.etch_assets[NAME].regions[0]["shape"] == "polygon"

    # Two real snapshots compose without discarding either picture or unrelated source pins.
    # Restore only the second approval; no new request was needed to replay or compose the first snapshot above.
    etch_service.names = [OTHER]
    second = EtchAssetSnapshots(etch_store).capture(etch_client, [OTHER], look=LOOK, png_size=128)
    combined = second.verification_context(loaded)
    assert combined.etch_assets == {
        existing.name: existing,
        NAME: replay.asset(NAME),
        OTHER: second.asset(OTHER),
    }
    assert combined.snapshots["an_existing_source"] == "abc"
    assert combined.snapshot_pins["an_existing_source"] == ("abc",)
    assert combined.snapshot_pins[ETCH_SNAPSHOT_SOURCE] == tuple(sorted((pinned.version_hash, second.version_hash)))
    assert replay.verification_context(loaded).etch_assets == loaded.etch_assets

    # A different look under the same descriptive name cannot silently replace its pinned content.
    etch_service.names = [NAME]
    etch_service.svg_hash[NAME] = hashlib.sha256(etch_service.svg[NAME]).hexdigest()
    etch_service.look = etch_service.manifest_look = "other-look"
    conflicting = EtchAssetSnapshots(etch_store).capture(etch_client, [NAME], look="other-look", png_size=128)
    with pytest.raises(EtchSnapshotError, match=rf"{NAME}.*different look"):
        conflicting.verification_context(loaded)
    conflicting_asset = replace(replay.asset(NAME), regions=("changed-region",))
    with pytest.raises(EtchSnapshotError, match=rf"{NAME}.*region content"):
        replay.verification_context(replace(loaded, etch_assets={NAME: conflicting_asset}))
    assert loaded.etch_assets == {existing.name: existing, NAME: replay.asset(NAME)}


def test_slashed_names_use_real_client_fallback_and_replay_offline(
    etch_client: EtchClient, etch_store: TemplateStore, etch_service: EtchFixture, tmp_path: Path
) -> None:
    names = (SLASH_NAME, SLASH_META_NAME)
    pinned = EtchAssetSnapshots(etch_store).capture(etch_client, names, look=LOOK, png_size=128)
    assert pinned.meta.names == tuple(sorted(names))
    for name in names:
        assert pinned.svg(name) == SVG
        assert pinned.png(name) == PNG
        assert pinned.payload.assets[name].svg_sha256 == hashlib.sha256(SVG).hexdigest()
        assert pinned.payload.assets[name].png_sha256 == hashlib.sha256(PNG).hexdigest()
        assert pinned.payload.assets[name].metadata["name"] == name
        assert pinned.asset(name).region("waxing") == REGIONS[0]
    expected_routes = [
        route
        for name in names
        for route in (
            ("meta", "/api/v1/picture/meta", name),
            ("svg", "/api/v1/picture", name),
            ("png", "/api/v1/picture", name),
        )
    ]
    assert sorted(etch_service.routes) == sorted(expected_routes)

    release = etch_store.export_release("slashes", app_version="1.0")
    original = pinned.export()
    etch_service.names = []
    for name in names:
        etch_service.svg[name] = SVG + name.encode()
        etch_service.regions[name] = []
    carried = json.loads(json.dumps(release).encode())
    replay = EtchAssetSnapshots(store_at(tmp_path / "slashes.sqlite")).import_release(carried)
    assert replay.export() == original
    for name in names:
        assert replay.svg(name) == SVG
        assert replay.png(name) == PNG
        assert replay.asset(name).region("waxing") == REGIONS[0]


@pytest.mark.parametrize(("kind", "corrupted"), [("svg", SVG + b"changed"), ("png", PNG + b"changed")])
def test_release_import_validates_binaries_before_writing(
    etch_client: EtchClient, etch_store: TemplateStore, tmp_path: Path, kind: str, corrupted: bytes
) -> None:
    EtchAssetSnapshots(etch_store).capture(etch_client, [NAME], look=LOOK, png_size=128)
    release = etch_store.export_release("portable", app_version="1.0")
    entry = release["input_snapshots"][ETCH_SNAPSHOT_SOURCE]
    entry["payload"]["assets"][NAME][kind] = base64.b64encode(corrupted).decode("ascii")
    # Recomputing the outer hash ensures rejection comes from binary validation, not merely the outer hash check.
    canonical = json.dumps(
        entry["payload"], sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")
    entry["version_hash"] = hashlib.sha256(canonical).hexdigest()
    target = store_at(tmp_path / f"corrupt-{kind}.sqlite")
    with pytest.raises(EtchSnapshotError, match=rf"{kind.upper()}:.*SHA-256 mismatch"):
        EtchAssetSnapshots(target).import_release(release)
    assert target.latest_snapshot(ETCH_SNAPSHOT_SOURCE) is None
