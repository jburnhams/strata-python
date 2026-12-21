"""Portable Etch pins: real HTTP to one store, a JSON release, then another SQLite store with no live client."""

from __future__ import annotations

import json
from pathlib import Path

from conftest import LOOK, NAME, PNG, REGIONS, SVG, EtchFixture
from conftest import open_template_store as store_at

from strata_python.clients.etch import EtchClient
from strata_python.templates.etch import ETCH_SNAPSHOT_SOURCE, EtchAssetSnapshots
from strata_python.templates.model import VerificationContext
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
    # A caller can provide a populated VerificationContext without losing its existing snapshot bindings.
    context = VerificationContext(snapshots={"an_existing_source": "abc"})
    loaded = replay.verification_context(base=context)
    assert loaded.snapshots == {"an_existing_source": "abc", ETCH_SNAPSHOT_SOURCE: pinned.version_hash}
    assert loaded.etch_assets is not None
    assert loaded.etch_assets[NAME].regions[0]["shape"] == "polygon"
