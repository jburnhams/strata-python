"""Pinned Etch assets: real local HTTP, real client, actual bytes and SQLite; no alternate client."""

from __future__ import annotations

import base64
import hashlib
import json
import random
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from conftest import LOOK, NAME, OTHER, PNG, REGIONS, SVG, EtchFixture, open_template_store
from pydantic import ValidationError
from sqlalchemy import select

from strata_python.client import Rejected
from strata_python.clients.etch import EtchClient
from strata_python.templates import (
    BuiltRound,
    EmptyModel,
    GeneratorRegistry,
    RoundTemplate,
    SampleResponses,
    Step,
    Wording,
    verify_template,
)
from strata_python.templates.etch import (
    ETCH_SNAPSHOT_SOURCE,
    EtchAssetSnapshots,
    EtchSnapshotError,
    EtchSnapshotRegion,
    PinnedEtchSnapshot,
    decode,
)
from strata_python.templates.model import EtchAsset, Verdict, VerificationContext
from strata_python.templates.store import TemplateStore


def open_store(path: Path) -> TemplateStore:
    return open_template_store(path)


@pytest.fixture
def client(etch_client: EtchClient) -> EtchClient:
    return etch_client


@pytest.fixture
def store(etch_store: TemplateStore) -> TemplateStore:
    return etch_store


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def all_snapshots(store: TemplateStore) -> list[Any]:
    with store.engine.connect() as connection:
        return list(connection.execute(select(store.t.snapshots)))


def capture(client: EtchClient, store: TemplateStore, names: tuple[str, ...] = (NAME,)) -> PinnedEtchSnapshot:
    return EtchAssetSnapshots(store).capture(client, names, look=LOOK, png_size=128)


def test_capture_replay_idempotent_only_from_pinned_bytes(
    client: EtchClient, store: TemplateStore, etch_service: EtchFixture
) -> None:
    adapter = EtchAssetSnapshots(store)
    assert all_snapshots(store) == []
    snapshot = adapter.capture(client, [NAME, NAME, NAME], look=LOOK, png_size=128)

    assert snapshot.look == LOOK
    assert snapshot.png_size == 128
    assert snapshot.source_commit == "fixture-commit"
    assert snapshot.meta.names == (NAME,)
    assert snapshot.svg(NAME) == SVG
    assert snapshot.png(NAME, size=128) == PNG
    assert snapshot.asset(NAME).region_ids == ("waxing", "full")
    assert snapshot.asset(NAME).region("waxing") == {**REGIONS[0]}
    assert snapshot.asset(NAME).look == LOOK
    assert snapshot.asset(NAME).svg_sha256 == sha(SVG)
    assert snapshot.payload.manifest.items[1].svg_sha256 == sha(SVG)
    assert "picture_id" not in json.dumps(snapshot.export())
    assert snapshot.payload.assets[NAME].metadata["spec_version"] == 3
    assert snapshot.payload.assets[NAME].metadata["look"] == LOOK
    assert snapshot.payload.assets[NAME].licence == "Example Licence"
    assert snapshot.payload.assets[NAME].attribution == "Example attribution"
    assert snapshot.verification_context().snapshots == {ETCH_SNAPSHOT_SOURCE: snapshot.version_hash}
    assert snapshot.verification_context().snapshot_pins[ETCH_SNAPSHOT_SOURCE] == (snapshot.version_hash,)

    # The set is canonical and fetch/save are content idempotent, including persisted fetched_at.
    before = len(etch_service.requests)
    same = adapter.capture(client, [NAME], look=LOOK, png_size=128)
    assert same.export() == snapshot.export()
    assert len(etch_service.requests) == before + 3  # Recheck meta, SVG and PNG, retaining one immutable row.
    assert same.fetched_at == snapshot.fetched_at
    assert len(all_snapshots(store)) == 1

    # Deliberately no second client needed: this replay has no live client or URL at all.
    assert adapter.load(snapshot.version_hash).svg(NAME) == SVG
    assert adapter.load(snapshot.version_hash).png(NAME) == PNG
    with pytest.raises(ValueError, match="pins PNG size 128"):
        snapshot.png(NAME, size=256)
    with pytest.raises(KeyError, match="not in pinned snapshot"):
        snapshot.svg(OTHER)
    with pytest.raises(TypeError):
        snapshot.assets[NAME] = EtchAsset(name=OTHER)  # type: ignore[index]


def test_live_approval_change_does_not_mutate_or_reload_old_pin(
    client: EtchClient, store: TemplateStore, etch_service: EtchFixture
) -> None:
    adapter = EtchAssetSnapshots(store)
    before = capture(client, store)
    original = before.export()
    etch_service.names = [OTHER]
    etch_service.svg[NAME] = SVG.replace(b"circle", b"ellipse")
    etch_service.regions[NAME] = [REGIONS[1]]
    with pytest.raises(EtchSnapshotError, match="does not approve"):
        capture(client, store)

    after = adapter.load(before.version_hash)
    assert after.export() == original
    assert after.svg(NAME) == SVG
    assert after.asset(NAME).region_ids == ("waxing", "full")


def test_portable_release_round_trip_fresh_sqlite_and_full_region_context(
    client: EtchClient, store: TemplateStore, tmp_path: Path
) -> None:
    first = capture(client, store)
    stored = store.get_snapshot(ETCH_SNAPSHOT_SOURCE, first.version_hash)
    assert stored is not None
    release = store.export_release("release-1", app_version="1.0")
    entry = release["input_snapshots"][ETCH_SNAPSHOT_SOURCE]
    assert entry["version_hash"] == first.version_hash  # type: ignore[index]
    assert entry["payload"] == first.export()["payload"]  # type: ignore[index]

    fresh = open_store(tmp_path / "fresh.sqlite")
    # The portable release is transport-neutral JSON: this is how a generic R2 release upload/download can retain
    # the snapshot without an adapter-specific object store or a live Etch URL.
    carried = json.loads(json.dumps(release).encode())
    imported = EtchAssetSnapshots(fresh).import_release(carried)
    assert imported.export() == first.export()
    assert imported.svg(NAME) == SVG
    assert imported.png(NAME) == PNG
    ctx = imported.verification_context(VerificationContext(snapshots={"curriculum_bundle": "hash1"}))
    assert ctx.etch_assets is not None
    assert ctx.etch_assets[NAME].region("waxing") == REGIONS[0]
    assert ctx.snapshots[ETCH_SNAPSHOT_SOURCE] == first.version_hash
    template = RoundTemplate.model_validate(
        {
            "id": "pinned_regions",
            "role": "practice",
            "title": "Replay pinned regions",
            "description": "The real verifier uses imported geometry, not a live Etch URL.",
            "icon": {"picture": NAME, "look": LOOK},
            "area": "geography",
            "curriculum": {},
            "mechanics": {"stimulus": {}, "interaction": "hotspot_tap", "scoring": "verifier_check"},
            "inputs": {"map": {"source": ETCH_SNAPSHOT_SOURCE, "picture": NAME, "look": LOOK}},
            "generator": {"ref": RegionalGenerator.ref, "version": RegionalGenerator.version, "params": {}, "data": {}},
            "wording": {"prompt": "Tap a labelled region."},
            "steps": [
                {"label": "Supported", "scaffolding": "supported"},
                {"label": "Independent", "scaffolding": "independent"},
            ],
            "scheduling": {},
        }
    )
    registry = GeneratorRegistry()
    registry.register(RegionalGenerator())
    report = verify_template(template, registry, ctx, seeds=12)
    assert report.ok, report.issues
    assert report.snapshot_pins == {
        "curriculum_bundle": ("hash1",),
        ETCH_SNAPSHOT_SOURCE: (first.version_hash,),
    }
    other = capture(client, store, (OTHER,))
    combined = other.verification_context(ctx)
    combined_report = verify_template(template, registry, combined, seeds=12)
    assert combined_report.ok, combined_report.issues
    assert combined.etch_assets.keys() == {NAME, OTHER}
    assert combined_report.snapshots[ETCH_SNAPSHOT_SOURCE] == other.version_hash
    assert combined_report.snapshot_pins[ETCH_SNAPSHOT_SOURCE] == tuple(
        sorted((first.version_hash, other.version_hash))
    )
    assert combined_report.snapshot_pins["curriculum_bundle"] == ("hash1",)
    assert other.verification_context(combined).snapshot_pins == combined.snapshot_pins
    assert ctx.etch_assets[NAME].regions
    assert all(isinstance(region, dict) for region in ctx.etch_assets[NAME].regions)
    second_store = open_store(tmp_path / "second.sqlite")
    assert EtchAssetSnapshots(second_store).import_snapshot(first.export()).export() == first.export()


def test_context_merges_base_assets_and_unrelated_sources(client: EtchClient, store: TemplateStore) -> None:
    pinned = capture(client, store)
    base_asset = EtchAsset(name="existing-picture", regions=("legacy-region",))
    base = VerificationContext(
        etch_assets={base_asset.name: base_asset},
        input_sources={"existing-source"},
        snapshots={"existing-source": "existing-hash"},
    )
    combined = pinned.verification_context(base)
    assert combined.etch_assets == {base_asset.name: base_asset, NAME: pinned.asset(NAME)}
    assert combined.etch_assets is not None
    assert combined.etch_assets[base_asset.name].region("legacy-region") is None
    assert combined.etch_assets[NAME].region("waxing") == REGIONS[0]
    assert combined.input_sources == {"existing-source", ETCH_SNAPSHOT_SOURCE}
    assert combined.snapshots == {"existing-source": "existing-hash", ETCH_SNAPSHOT_SOURCE: pinned.version_hash}
    assert combined.snapshot_pins == {
        "existing-source": ("existing-hash",),
        ETCH_SNAPSHOT_SOURCE: (pinned.version_hash,),
    }
    with pytest.raises(TypeError):
        combined.etch_assets[NAME] = pinned.asset(NAME)  # type: ignore[index]
    with pytest.raises(TypeError):
        combined.snapshot_pins[ETCH_SNAPSHOT_SOURCE] = ("invented",)  # type: ignore[index]
    assert base.snapshots == {"existing-source": "existing-hash"}
    assert base.snapshot_pins == {}
    assert base.etch_assets == {base_asset.name: base_asset}


def test_context_rejects_ambiguous_duplicate_asset_names_without_mutating_base(
    client: EtchClient, store: TemplateStore
) -> None:
    pinned = capture(client, store)
    base = pinned.verification_context()
    for original in (
        replace(pinned.asset(NAME), look="other"),
        replace(pinned.asset(NAME), svg_sha256="0" * 64),
        replace(pinned.asset(NAME), regions=("legacy-region",)),
    ):
        conflicting = replace(base, etch_assets={NAME: original})
        with pytest.raises(EtchSnapshotError, match=rf"{NAME}.*different look, digest or region content"):
            pinned.verification_context(conflicting)

    # Repeated composition of the exact same verification identity is idempotent and does not alter the base.
    combined = pinned.verification_context(base)
    assert combined.etch_assets == base.etch_assets
    assert combined.snapshots == base.snapshots
    assert base.etch_assets == {NAME: pinned.asset(NAME)}


def test_capture_normalizes_sparse_meta_from_typed_real_client(
    client: EtchClient, etch_service: EtchFixture, store: TemplateStore
) -> None:
    etch_service.minimal_meta = True
    pinned = capture(client, store)
    asset = pinned.payload.assets[NAME]
    assert asset.regions_hash == f"regions:{NAME}:v1"
    assert asset.spec_version is None
    assert (asset.alt, asset.licence, asset.attribution) == ("", "", "")
    assert asset.metadata["regions_hash"] == asset.regions_hash
    assert asset.metadata["spec_version"] is None
    assert asset.metadata["look"] == LOOK
    assert (asset.heading, asset.kind) == ("Moon phases", "illustration")
    assert (asset.metadata["heading"], asset.metadata["kind"]) == (asset.heading, asset.kind)
    assert "picture_id" not in asset.metadata
    assert pinned.svg(NAME) == SVG
    assert pinned.png(NAME) == PNG


@pytest.mark.parametrize("field", ["heading", "kind", "svg_sha256"])
def test_capture_still_rejects_explicit_sparse_meta_disagreement(
    client: EtchClient, etch_service: EtchFixture, store: TemplateStore, field: str
) -> None:
    etch_service.minimal_meta = True
    etch_service.meta_extra[field] = "different"
    with pytest.raises(EtchSnapshotError, match=r"does not exactly match|changed after"):
        capture(client, store)


def payload(client: EtchClient, store: TemplateStore) -> dict[str, Any]:
    return capture(client, store).export()["payload"]


def test_decode_validates_digests_hash_meta_shape_and_extra_fields(client: EtchClient, store: TemplateStore) -> None:
    raw = payload(client, store)
    original = decode(raw)
    assert decode(raw).export() == original.export()
    assert (
        decode(raw, version_hash=original.version_hash, meta=original.meta.model_dump()).version_hash
        == original.version_hash
    )
    with pytest.raises(EtchSnapshotError, match="version_hash mismatch"):
        decode(raw, version_hash="0" * 64)

    mutations = [
        ("svg_sha256", "0" * 64, "disagrees|SHA-256|version_hash"),
        ("png_sha256", "0" * 64, "SHA-256"),
        ("png", "not base64!", "base64"),
        ("svg", base64.b64encode(SVG + b" changed").decode(), "SHA-256"),
        ("regions", [{"id": "one"}, {"id": "one"}], "Invalid Etch snapshot payload"),
        ("regions", [{"id": "a", "shape": "rect", "x0": 0, "unfinished": True}], "Extra inputs"),
        ("regions", [{"id": "a", "shape": "polygon", "points": [[0, 0], [1, 1]]}], "at least three"),
        ("regions", [{"id": "a", "shape": "rect", "x0": 0, "y0": 0, "x1": -1, "y1": 1}], "Input should be"),
        ("look", "other", "look.*disagrees|disagrees.*look"),
        ("spec_version", 0, "greater than"),
        ("unknown", 1, "Extra inputs"),
    ]
    for key, value, expected in mutations:
        broken = json.loads(json.dumps(raw))
        broken["assets"][NAME][key] = value
        if key == "regions":
            broken["assets"][NAME]["metadata"]["regions"] = value
        elif key == "look":
            broken["assets"][NAME]["metadata"]["look"] = value
        with pytest.raises(ValueError, match=expected):
            decode(broken)
    for key, value in (("schema_version", 2), ("kind", "other"), ("new_top_level", 1)):
        broken = json.loads(json.dumps(raw))
        broken[key] = value
        with pytest.raises(EtchSnapshotError, match=r"schema_version|kind|new_top_level"):
            decode(broken)
    bad_meta = original.meta.model_dump(mode="json")
    bad_meta["names"] = [OTHER]  # type: ignore[index]
    with pytest.raises(EtchSnapshotError, match="metadata does not match"):
        decode(raw, meta=bad_meta)
    with pytest.raises(EtchSnapshotError, match=r"version_hash|Invalid portable"):
        EtchAssetSnapshots(store).import_snapshot({"version_hash": original.version_hash, "payload": raw})


@pytest.mark.parametrize("encoded", ["3x==", "3w==="])
def test_decode_rejects_noncanonical_base64_pad_bits_and_padding(
    client: EtchClient, store: TemplateStore, encoded: str
) -> None:
    broken = json.loads(json.dumps(payload(client, store)))
    broken["assets"][NAME]["png"] = encoded
    broken["assets"][NAME]["png_sha256"] = hashlib.sha256(b"\xdf").hexdigest()
    with pytest.raises(ValueError, match="canonical base64"):
        decode(broken)


class RegionalGenerator:
    """A concrete protocol fixture that drives the real verifier with the imported regional image."""

    ref = "demo.pinned_regions"
    version = 1
    ParamsModel = EmptyModel
    DataModel = EmptyModel
    ExtensionsModel = EmptyModel
    allowed_mechanics = frozenset({"hotspot_tap"})
    allowed_scoring = frozenset({"verifier_check"})

    def placeholders(self, params: EmptyModel, data: EmptyModel) -> frozenset[str]:
        return frozenset()

    def generate(
        self,
        ctx: VerificationContext,
        params: EmptyModel,
        data: EmptyModel,
        wording: Wording,
        step: Step,
        rng: random.Random,
    ) -> BuiltRound:
        assert ctx.etch_assets is not None
        assert ctx.etch_assets[NAME].region("waxing") == REGIONS[0]
        value = rng.randint(1, 5)
        return BuiltRound(prompt=f"Tap a region ({value}).", key={"value": value}, answer="waxing")

    def sample_responses(self, built: BuiltRound, key: Mapping[str, Any]) -> SampleResponses:
        return SampleResponses(valid=({"value": key["value"]},), invalid=({"value": -1},))

    def check(self, key: Mapping[str, Any], response: Mapping[str, Any]) -> Verdict:
        ok = response.get("value") == key["value"]
        return Verdict(ok, float(ok))


def test_legacy_region_id_accepted_still_has_explicit_missing_geometry() -> None:
    legacy = EtchAsset(name="legacy-image", regions=("one",))
    assert legacy.region_ids == ("one",)
    assert legacy.region("one") is None
    mapped = EtchAsset(name="mapped-image", regions={"one": dict(REGIONS[0])})
    assert mapped.region("one") == dict(REGIONS[0])


def test_binary_png_corruption_reaches_the_png_digest_check(client: EtchClient, store: TemplateStore) -> None:
    raw = payload(client, store)
    raw["assets"][NAME]["png"] = base64.b64encode(PNG + b"x").decode()
    with pytest.raises(EtchSnapshotError, match=r"PNG.*SHA-256"):
        decode(raw)


def test_legacy_stored_regions_object_keeps_full_geometry(client: EtchClient, store: TemplateStore) -> None:
    raw = payload(client, store)
    keyed = {region["id"]: {key: value for key, value in region.items() if key != "id"} for region in REGIONS}
    raw["assets"][NAME]["regions"] = keyed
    raw["assets"][NAME]["metadata"]["regions"] = keyed
    legacy = decode(raw)
    assert legacy.asset(NAME).region("waxing") == REGIONS[0]
    exported_regions = legacy.export()["payload"]["assets"][NAME]["regions"]
    assert {region["id"] for region in exported_regions} == {"waxing", "full"}
    assert decode(legacy.export()["payload"]).export() == legacy.export()

    labels = {region["id"]: region["label"] for region in REGIONS}
    raw["assets"][NAME]["regions"] = labels
    raw["assets"][NAME]["metadata"]["regions"] = labels
    labels_only = decode(raw).asset(NAME)
    assert labels_only.region_ids == ("full", "waxing")  # Canonical keyed-object order, no invented geometry.
    assert labels_only.region("full") is None


def test_strict_region_validation_examples() -> None:
    assert EtchSnapshotRegion(**REGIONS[0]).points == ((0.2, 0.1), (0.8, 0.1), (0.5, 0.8))
    with pytest.raises(ValidationError, match="another shape"):
        EtchSnapshotRegion(id="bad", shape="circle", x=0.5, y=0.5, r=0.1, x0=0)


def test_selectors_look_and_png_size_errors(client: EtchClient, store: TemplateStore) -> None:
    adapter = EtchAssetSnapshots(store)
    for name in ("noto:abcd", "lucide:moon", "42", " map:moon-phases ", ""):
        with pytest.raises(EtchSnapshotError, match=r"descriptive|non-empty"):
            adapter.capture(client, [name])
    with pytest.raises(EtchSnapshotError, match="bare string"):
        adapter.capture(client, NAME)
    with pytest.raises(EtchSnapshotError, match="at least one"):
        adapter.capture(client, [])
    with pytest.raises(ValueError, match="PNG size"):
        adapter.capture(client, [NAME], png_size=0)
    with pytest.raises(EtchSnapshotError, match="unapproved-name"):
        adapter.capture(client, ["unapproved-name"], look=LOOK)
    assert all_snapshots(store) == []


def test_exact_missing_look_and_metadata_name_or_look_mismatch(
    client: EtchClient, store: TemplateStore, etch_service: EtchFixture
) -> None:
    with pytest.raises(EtchSnapshotError, match="manifest fell back"):
        EtchAssetSnapshots(store).capture(client, [NAME], look="missing", png_size=128)
    etch_service.look = "other"
    with pytest.raises(EtchSnapshotError, match="exactly match"):
        capture(client, store)


def test_svg_manifest_mismatch_empty_asset_and_missing_png_refused(
    client: EtchClient, store: TemplateStore, etch_service: EtchFixture
) -> None:
    etch_service.svg[NAME] = SVG + b"changed"
    with pytest.raises(EtchSnapshotError, match="SVG SHA-256 mismatch"):
        capture(client, store)
    etch_service.svg[NAME] = SVG
    etch_service.svg_hash[NAME] = "0" * 64
    with pytest.raises(EtchSnapshotError, match=r"changed after the manifest|SVG SHA-256 mismatch"):
        capture(client, store)
    etch_service.svg_hash[NAME] = sha(SVG)
    etch_service.png[NAME] = b""
    with pytest.raises(EtchSnapshotError, match="empty PNG"):
        capture(client, store)
    etch_service.png[NAME] = PNG
    etch_service.png_size = 256
    with pytest.raises(Rejected, match="png 128"):
        capture(client, store)


def test_missing_regions_are_rejected_only_for_a_regional_snapshot(
    client: EtchClient, store: TemplateStore, etch_service: EtchFixture
) -> None:
    etch_service.regions[NAME] = None
    with pytest.raises(EtchSnapshotError, match="no regional image metadata"):
        EtchAssetSnapshots(store).capture(client, [NAME], look=LOOK, png_size=128, require_regions=True)
    snapshot = capture(client, store)
    assert snapshot.asset(NAME).regions == ()
    assert len(all_snapshots(store)) == 1


def test_import_rejects_bad_release_and_tampered_hash(client: EtchClient, store: TemplateStore) -> None:
    adapter = EtchAssetSnapshots(store)
    exported = capture(client, store).export()
    with pytest.raises(EtchSnapshotError, match="no input_snapshots"):
        adapter.import_release({})
    with pytest.raises(EtchSnapshotError, match="must be an object"):
        adapter.import_release({"input_snapshots": {ETCH_SNAPSHOT_SOURCE: "url"}})
    exported["version_hash"] = "0" * 64
    with pytest.raises(EtchSnapshotError, match="version_hash mismatch"):
        adapter.import_snapshot(exported)
    with pytest.raises(KeyError, match="Unknown etch_manifest"):
        adapter.load("0" * 64)
    assert store.get_snapshot(ETCH_SNAPSHOT_SOURCE, exported["version_hash"]) is None
