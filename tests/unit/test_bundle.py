import json
import struct

import pytest
from pydantic import ValidationError

from strata_python.bundle import (
    BUNDLE_MAGIC,
    BUNDLE_MEDIA_TYPE,
    BUNDLE_VERSION,
    MAX_BUNDLE_PATHS,
    BundleEntry,
    BundleItemMeta,
    BundleManifest,
    BundleRequest,
    pack_bundle,
    unpack_bundle,
    validate_bundle_path,
)


def test_round_trip_mixed_statuses_and_headers() -> None:
    entries = [
        BundleEntry(
            path="/api/v1/models/fox/model.glb?variant=shopper",
            status=200,
            content_type="model/gltf-binary",
            body=b"glTF\x02\x00\x00\x00",
            headers={"Cache-Control": "public, max-age=300", "X-Etch-Sha256": "abc"},
        ),
        BundleEntry(
            path="/api/v1/models/missing/model.glb",
            status=404,
            content_type="application/json",
            body=b'{"detail":"Not found"}',
        ),
        BundleEntry(
            path="/api/v1/sounds/best.wav?name=fox&action=cheer",
            status=200,
            content_type="audio/wav",
            body=b"RIFF\x00\x00\x00\x00WAVE",
            headers={"X-Etch-Sound-Id": "42"},
        ),
    ]
    raw = pack_bundle(entries)
    assert raw[:4] == BUNDLE_MAGIC
    assert BUNDLE_MEDIA_TYPE == "application/x-strata-bundle"
    decoded = unpack_bundle(raw)
    assert decoded == [
        BundleEntry(
            path=e.path,
            status=e.status,
            content_type=e.content_type,
            body=e.body,
            headers=dict(e.headers),
        )
        for e in entries
    ]


def test_empty_bundle_and_omitted_headers() -> None:
    assert unpack_bundle(pack_bundle([])) == []
    raw = _frame(
        json.dumps(
            {
                "version": BUNDLE_VERSION,
                "items": [{"path": "/api/v1/a", "status": 200, "content_type": "text/plain", "offset": 0, "length": 2}],
            }
        ).encode(),
        b"hi",
    )
    assert unpack_bundle(raw) == [
        BundleEntry(path="/api/v1/a", status=200, content_type="text/plain", body=b"hi", headers={})
    ]


def test_pack_limits_and_validation() -> None:
    entry = BundleEntry(path="/api/v1/a", status=200, content_type="application/octet-stream", body=b"12345")
    with pytest.raises(ValueError, match="max_bytes"):
        pack_bundle([entry], max_bytes=4)
    with pytest.raises(ValueError, match="max_bytes"):
        pack_bundle([entry], max_bytes=20)
    with pytest.raises(ValueError, match="non-empty string"):
        pack_bundle([BundleEntry(path="", status=200, content_type="text/plain", body=b"")])
    for bad_status in (99, 600, True, 200.5):
        bad = BundleEntry(path="/api/v1/a", status=bad_status, content_type="text/plain", body=b"")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="Invalid HTTP status"):
            pack_bundle([bad])


def test_unpack_limits_and_overlap_checks() -> None:
    entry = BundleEntry(path="/api/v1/a", status=200, content_type="text/plain", body=b"12345")
    raw = pack_bundle([entry])
    with pytest.raises(ValueError, match="max_bytes"):
        unpack_bundle(raw, max_bytes=4)
    with pytest.raises(ValueError, match="max_items"):
        unpack_bundle(raw, max_items=0)
    overlap = _frame(
        json.dumps(
            {
                "version": BUNDLE_VERSION,
                "items": [
                    {"path": "/a", "status": 200, "content_type": "x", "offset": 0, "length": 4},
                    {"path": "/b", "status": 200, "content_type": "x", "offset": 0, "length": 4},
                ],
            }
        ).encode(),
        b"abcd",
    )
    with pytest.raises(ValueError, match="sequential and non-overlapping"):
        unpack_bundle(overlap)


def _frame(header: bytes, payload: bytes = b"") -> bytes:
    return struct.pack(">4sI", BUNDLE_MAGIC, len(header)) + header + payload


@pytest.mark.parametrize(
    ("raw", "match"),
    [
        (b"short", "truncated"),
        (b"NOPE\x00\x00\x00\x00", "magic"),
        (struct.pack(">4sI", BUNDLE_MAGIC, 50) + b"{}", "header length"),
        (_frame(b"\xff\xfe"), "UTF-8 JSON"),
        (_frame(b"[]"), "JSON object"),
        (_frame(json.dumps({"version": 2, "items": []}).encode()), "Unsupported bundle version"),
        (_frame(json.dumps({"version": True, "items": []}).encode()), "Unsupported bundle version"),
        (_frame(json.dumps({"version": 1.0, "items": []}).encode()), "Unsupported bundle version"),
        (_frame(json.dumps({"version": BUNDLE_VERSION, "items": {}}).encode()), "must be a list"),
        (_frame(json.dumps({"version": BUNDLE_VERSION, "items": [1]}).encode()), "JSON object"),
        (
            _frame(
                json.dumps(
                    {
                        "version": BUNDLE_VERSION,
                        "items": [{"path": "", "status": 200, "content_type": "x", "offset": 0, "length": 0}],
                    }
                ).encode()
            ),
            "non-empty string",
        ),
        (
            _frame(
                json.dumps(
                    {
                        "version": BUNDLE_VERSION,
                        "items": [{"path": "/a", "status": True, "content_type": "x", "offset": 0, "length": 0}],
                    }
                ).encode()
            ),
            "status",
        ),
        (
            _frame(
                json.dumps(
                    {
                        "version": BUNDLE_VERSION,
                        "items": [{"path": "/a", "status": 99, "content_type": "x", "offset": 0, "length": 0}],
                    }
                ).encode()
            ),
            "status",
        ),
        (
            _frame(
                json.dumps(
                    {
                        "version": BUNDLE_VERSION,
                        "items": [{"path": "/a", "status": 600, "content_type": "x", "offset": 0, "length": 0}],
                    }
                ).encode()
            ),
            "status",
        ),
        (
            _frame(
                json.dumps(
                    {
                        "version": BUNDLE_VERSION,
                        "items": [{"path": "/a", "status": 200, "content_type": 5, "offset": 0, "length": 0}],
                    }
                ).encode()
            ),
            "content_type",
        ),
        (
            _frame(
                json.dumps(
                    {
                        "version": BUNDLE_VERSION,
                        "items": [{"path": "/a", "status": 200, "content_type": "x", "offset": -1, "length": 0}],
                    }
                ).encode()
            ),
            "offset",
        ),
        (
            _frame(
                json.dumps(
                    {
                        "version": BUNDLE_VERSION,
                        "items": [{"path": "/a", "status": 200, "content_type": "x", "offset": 0, "length": True}],
                    }
                ).encode()
            ),
            "length",
        ),
        (
            _frame(
                json.dumps(
                    {
                        "version": BUNDLE_VERSION,
                        "items": [{"path": "/a", "status": 200, "content_type": "x", "offset": 0, "length": 4}],
                    }
                ).encode(),
                b"ab",
            ),
            "exceeds payload",
        ),
        (
            _frame(
                json.dumps(
                    {
                        "version": BUNDLE_VERSION,
                        "items": [
                            {
                                "path": "/a",
                                "status": 200,
                                "content_type": "x",
                                "offset": 0,
                                "length": 0,
                                "headers": [],
                            }
                        ],
                    }
                ).encode()
            ),
            "headers",
        ),
        (
            _frame(
                json.dumps(
                    {
                        "version": BUNDLE_VERSION,
                        "items": [
                            {
                                "path": "/a",
                                "status": 200,
                                "content_type": "x",
                                "offset": 0,
                                "length": 0,
                                "headers": {"k": 1},
                            }
                        ],
                    }
                ).encode()
            ),
            "headers",
        ),
    ],
)
def test_unpack_rejects_corrupt_bundles(raw: bytes, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        unpack_bundle(raw)


def test_validate_bundle_path_and_models() -> None:
    ok = "/api/v1/models/fox/model.glb?variant=shopper"
    assert validate_bundle_path(ok) == ok
    for hex_ok in [
        "/api/v1/models/cake/model.glb?colour.sponge=%23e8c48d&colour.icing=%23ff5500",
        "/api/v1/models/cake/model.glb?colour=%2523ff5500",
    ]:
        assert validate_bundle_path(hex_ok) == hex_ok
    for bad in [
        "",
        "/api/models/1/model.glb",
        "/api/v1/models/../secret",
        "/api/v1/%2e%2e/secret",
        "/api/v1/%2E%2E/secret",
        "/api/v1/.%2e/secret",
        "/api/v1/%252e%252e/secret",
        "/api/v1/models/fox%00.glb",
        "/api/v1/models/fox%0d%0a",
        "/api/v1/models/a\\b",
        "/api/v1/models/fox#inst=1",
        "/api/v1/models/cake/model.glb?colour=#ff5500",
        "/api/v1/models/cake%231/model.glb",
        "/api/v1/models/cake/model.glb?colour=%2e%2e",
        "/api/v1/models/cake/model.glb?colour=%5cbad",
        "/api/v1/models/cake/model.glb?colour=%0a",
        "/api/v1/models/cake/model.glb?colour=%7f",
        "/api/v1/models/fox\n",
        "/api/v1/" + "a" * 600,
    ]:
        with pytest.raises(ValueError, match=r"bundle path|Bundle path|control character"):
            validate_bundle_path(bad)
    assert BundleRequest(paths=[ok]).paths == [ok]
    with pytest.raises(ValidationError):
        BundleRequest(paths=[])
    with pytest.raises(ValidationError):
        BundleRequest(paths=[ok] * (MAX_BUNDLE_PATHS + 1))
    with pytest.raises(ValidationError):
        BundleManifest(version=2)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        BundleItemMeta(path="", status=200, content_type="x", offset=0, length=0)
    assert (
        BundleManifest(items=[BundleItemMeta(path=ok, status=200, content_type="x", offset=0, length=0)]).version == 1
    )
