"""strata_python.clients.etch against a real FastAPI stand-in on loopback (`live_app`)."""

from __future__ import annotations

import http.client
import io
import socketserver
import threading
import urllib.error
import urllib.parse

import pytest
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import Response, StreamingResponse

from strata_python.bundle import BUNDLE_MEDIA_TYPE, BundleEntry, pack_bundle
from strata_python.client import ServiceClient
from strata_python.clients import etch
from strata_python.testing import Sleeper

SVG_COW = b'<svg xmlns="http://www.w3.org/2000/svg"><circle r="4"/></svg>'
SVG_BAT = b'<svg xmlns="http://www.w3.org/2000/svg"><rect width="8" height="4"/></svg>'
PNG_BYTES = b"\x89PNG\r\n\x1a\n"
UK_REGIONS = [
    {"id": "wales", "label": "Wales", "shape": "polygon", "points": [[0.2, 0.5], [0.35, 0.52], [0.3, 0.72]]},
    {"id": "scotland", "label": "Scotland", "shape": "rect", "x0": 0.25, "y0": 0.05, "x1": 0.7, "y1": 0.4},
    {"id": "london", "label": "London", "shape": "circle", "x": 0.62, "y": 0.75, "r": 0.04},
]


@pytest.fixture
def etch_service():
    app = FastAPI()
    calls: list[tuple[object, ...]] = []
    requests: list[dict[str, object]] = []
    flaky = {"n": 0}
    state: dict[str, object] = {"calls": calls, "flaky": flaky, "requests": requests}
    pictures = {
        "cow": {
            "picture_id": 1,
            "name": "cow",
            "heading": "cow",
            "kind": "illustration",
            "look": "flat",
            "svg_sha256": "aaa111",
            "spec_version": None,
            "regions": None,
            "alt": "a cow",
            "licence": "CC0",
            "attribution": "studio",
            "extra_field": "kept-in-raw",
            "concept_id": 41,
            "source_ref": "noto:cow",
            "tags": ["side-view"],
            "shows": {"colour": "brown", "state": None, "part": None, "doing": "standing"},
        },
        "bat (animal)": {
            "picture_id": 2,
            "name": "bat (animal)",
            "heading": "bat (animal)",
            "kind": "illustration",
            "look": "flat",
            "svg_sha256": "bbb222",
            "spec_version": None,
            "regions": None,
            "alt": "a bat",
            "licence": "CC0",
            "attribution": "studio",
        },
        "map:uk-countries": {
            "picture_id": 3,
            "name": "map:uk-countries",
            "heading": "map:uk-countries",
            "kind": "map",
            "look": "flat",
            "svg_sha256": "ccc333",
            "spec_version": 2,
            "regions": UK_REGIONS,
            "alt": "UK countries",
            "licence": "CC0",
            "attribution": "studio",
            "future_meta": 42,
        },
    }
    pictures.update(
        {
            "cow/calf": {**pictures["cow"], "picture_id": 4, "name": "cow/calf"},
            "cow/meta": {**pictures["cow"], "picture_id": 5, "name": "cow/meta"},
            "cow#1": {**pictures["cow"], "picture_id": 6, "name": "cow#1"},
        }
    )

    @app.get("/api/health")
    def health():
        return {"ok": True}

    @app.get("/api/v1/manifest")
    def get_manifest(look: str | None = None):
        calls = state["calls"]
        assert isinstance(calls, list)
        calls.append(("manifest", look))
        return {
            "manifest_hash": "deadbeef12345678",
            "look": look or "flat",
            "items": [
                {
                    "name": "cow",
                    "heading": "cow",
                    "kind": "illustration",
                    "svg_sha256": "aaa111",
                    "regions_hash": "",
                    "extra_item": True,
                },
                {
                    "name": "map:uk-countries",
                    "heading": "map:uk-countries",
                    "kind": "map",
                    "svg_sha256": "ccc333",
                    "regions_hash": "99887766",
                },
            ],
            "extra_manifest": "ok",
        }

    @app.get("/api/v1/picture/meta")
    @app.get("/api/v1/pictures/{name:path}/meta")
    def get_meta(name: str, look: str | None = None):
        calls = state["calls"]
        assert isinstance(calls, list)
        calls.append(("meta", name, look))
        row = pictures.get(name)
        if row is None:
            raise HTTPException(404, f"No picture named {name!r}.")
        return {**row, "look": look or row["look"]}

    @app.get("/api/v1/sources/{ref:path}/meta")
    def get_source_meta(ref: str):
        for row in pictures.values():
            if row.get("source_ref") == ref:
                return row
        raise HTTPException(404, f"There is no approved picture imported as {ref!r}.")

    @app.get("/api/v1/picture")
    @app.get("/api/v1/pictures/{name:path}")
    def get_picture(name: str, look: str | None = None, format: str = "svg", size: int = 256):
        calls = state["calls"]
        assert isinstance(calls, list)
        calls.append(("picture", name, look, format, size))
        if name == "flaky":
            flaky["n"] += 1
            if flaky["n"] < 2:
                raise HTTPException(503, "busy")
        if name not in pictures and name != "flaky":
            raise HTTPException(404, f"No picture named {name!r}.")
        if format == "png":
            return Response(PNG_BYTES + f":{size}".encode(), media_type="image/png")
        body = SVG_BAT if name == "bat (animal)" else SVG_COW
        return Response(body, media_type="image/svg+xml")

    @app.post("/api/v1/bundle")
    async def post_bundle(req: Request):
        body = await req.json()
        paths: list[str] = list(body["paths"])
        calls = state["calls"]
        assert isinstance(calls, list)
        calls.append(("bundle", list(paths)))
        if any("flaky" in p for p in paths):
            flaky["n"] += 1
            if flaky["n"] < 2:
                raise HTTPException(503, "busy")
        if any("bad-ct" in p for p in paths):
            return Response(b"not a bundle", media_type="application/json")
        if any("corrupt" in p for p in paths):
            return Response(b"NOT-STBD", media_type=BUNDLE_MEDIA_TYPE)
        if any("reject-batch" in p for p in paths):
            raise HTTPException(400, "bad batch")
        if any("poison-chunk" in p for p in paths):
            calls.append(("poison-chunk", list(paths)))
        entries: list[BundleEntry] = []
        if len(paths) == 1 and "poison-chunk" in paths[0]:
            entries.append(
                BundleEntry(
                    path="/api/v1/models/poison-0/model.glb",
                    status=404,
                    content_type="application/json",
                    body=b'{"detail":"overwrite-attempt"}',
                )
            )
        for p in paths:
            if "omit" in p:
                continue
            parsed = urllib.parse.urlsplit(p)
            qs = dict(urllib.parse.parse_qsl(parsed.query))
            if parsed.path == "/api/v1/picture":
                pic_name = qs.get("name", "")
            elif parsed.path.startswith("/api/v1/pictures/"):
                pic_name = urllib.parse.unquote(parsed.path.removeprefix("/api/v1/pictures/"))
            else:
                pic_name = ""
            if pic_name:
                if pic_name not in pictures and pic_name != "flaky":
                    entries.append(
                        BundleEntry(
                            path=p,
                            status=404,
                            content_type="application/json",
                            body=b'{"detail":"missing"}',
                        )
                    )
                elif qs.get("format") == "png":
                    size = qs.get("size", "256")
                    entries.append(
                        BundleEntry(
                            path=p,
                            status=200,
                            content_type="image/png",
                            body=PNG_BYTES + f":{size}".encode(),
                        )
                    )
                else:
                    entries.append(
                        BundleEntry(
                            path=p,
                            status=200,
                            content_type="image/svg+xml",
                            body=SVG_BAT if pic_name == "bat (animal)" else SVG_COW,
                        )
                    )
            else:
                entries.append(
                    BundleEntry(
                        path=p,
                        status=200,
                        content_type="model/gltf-binary",
                        body=(b"glTF:" + p.encode()),
                    )
                )
        return Response(pack_bundle(entries), media_type=BUNDLE_MEDIA_TYPE)

    @app.post("/api/v1/requests")
    async def post_request(req: Request):
        body = await req.json()
        reqs = state["requests"]
        assert isinstance(reqs, list)
        reqs.append(body)
        return {
            "id": 9,
            "name": body["name"],
            "audience": body.get("audience"),
            "note": body.get("note", ""),
            "created": "2026-12-20T12:00:00+00:00",
            "state": "open",
            "picture_id": None,
            "spec": body.get("spec"),
            "extra_req": "kept",
        }

    return app, state


def test_local_default_url_matches_the_server(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("STRATA_ETCH_URL", raising=False)
    assert etch.DEFAULT_URL == "http://127.0.0.1:8376"
    assert etch.EtchClient().url() == etch.DEFAULT_URL


def test_meta_regions_and_raw_preservation(etch_service, live_app, monkeypatch):
    app, state = etch_service
    with live_app(app) as base:
        monkeypatch.setenv("STRATA_ETCH_URL", base)
        assert etch.available()
        cow = etch.meta("cow")
        assert cow.name == "cow"
        assert cow.kind == "illustration"
        assert cow.regions is None
        assert cow.spec_version is None
        assert cow.raw["extra_field"] == "kept-in-raw"

        bat = etch.meta("bat (animal)", look="ink")
        assert bat.name == "bat (animal)"
        assert bat.look == "ink"

        uk = etch.meta("map:uk-countries")
        assert uk.kind == "map"
        assert uk.spec_version == 2
        assert uk.raw["future_meta"] == 42
        assert uk.regions is not None
        assert len(uk.regions) == 3
        wales, scotland, london = uk.regions
        assert wales.shape == "polygon"
        assert wales.points == ((0.2, 0.5), (0.35, 0.52), (0.3, 0.72))
        assert scotland.shape == "rect"
        assert (scotland.x0, scotland.y0, scotland.x1, scotland.y1) == (0.25, 0.05, 0.7, 0.4)
        assert london.shape == "circle"
        assert (london.x, london.y, london.r) == (0.62, 0.75, 0.04)

        calls = state["calls"]
        assert isinstance(calls, list)
        assert ("meta", "bat (animal)", "ink") in calls
        assert ("meta", "map:uk-countries", None) in calls


def test_what_a_picture_shows_and_where_it_came_from(etch_service, live_app, monkeypatch):
    app, _ = etch_service
    with live_app(app) as base:
        monkeypatch.setenv("STRATA_ETCH_URL", base)
        cow = etch.source_meta("noto:cow")
        assert (cow.name, cow.concept_id, cow.source_ref, cow.tags) == ("cow", 41, "noto:cow", ("side-view",))
        # A null fact is one not recorded, so it is left out rather than read as the word "None".
        assert cow.shows == {"colour": "brown", "doing": "standing"}

        # An older server sends none of these.
        bat = etch.meta("bat (animal)")
        assert (bat.concept_id, bat.source_ref, bat.tags, bat.shows) == (None, "", (), {})

        with pytest.raises(etch.Rejected, match="noto:dodo"):
            etch.source_meta("noto:dodo")


def test_svg_png_manifest_and_request(etch_service, live_app, monkeypatch):
    app, state = etch_service
    with live_app(app) as base:
        monkeypatch.setenv("STRATA_ETCH_URL", base)
        assert etch.svg("cow") == SVG_COW
        assert etch.svg("bat (animal)", look="flat") == SVG_BAT
        assert etch.png("map:uk-countries", look="flat", size=128) == PNG_BYTES + b":128"

        snap = etch.manifest(look="flat")
        assert snap.manifest_hash == "deadbeef12345678"
        assert snap.look == "flat"
        assert snap.raw["extra_manifest"] == "ok"
        assert len(snap.items) == 2
        assert snap.items[0].raw["extra_item"] is True
        assert snap.items[1].name == "map:uk-countries"
        assert snap.items[1].regions_hash == "99887766"

        spec = {"kind": "diagram", "labels": ["leaf", "stem"], "forbidden": ["flower"]}
        req = etch.request("diagram:plant-parts", audience="flat", note="KS1", spec=spec)
        assert req.id == 9
        assert req.name == "diagram:plant-parts"
        assert req.audience == "flat"
        assert req.note == "KS1"
        assert req.state == "open"
        assert req.picture_id is None
        assert req.spec == spec
        assert req.raw["extra_req"] == "kept"

        plain_req = etch.request("zebra")
        assert plain_req.spec is None
        reqs = state["requests"]
        assert isinstance(reqs, list)
        assert "spec" not in reqs[-1]


def test_errors_retry_and_env_url_override(etch_service, live_app, monkeypatch):
    app, _ = etch_service
    sleeper = Sleeper()
    with live_app(app) as base:
        monkeypatch.setenv("STRATA_ETCH_URL", base)
        c = etch.EtchClient(app="flashtap", retries=2, backoff_s=0.1, sleep=sleeper)
        assert c.url() == base
        assert c.health() == {"ok": True}
        assert c.available()
        assert c.svg("flaky") == SVG_COW
        assert sleeper.delays == [0.1]
        with pytest.raises(etch.Rejected) as e:
            c.meta("missing-word")
        assert e.value.status == 404
        with pytest.raises(etch.Rejected) as e:
            c.svg("missing-word")
        assert e.value.status == 404

    monkeypatch.setenv("STRATA_ETCH_URL", "http://127.0.0.1:9")
    assert etch.EtchClient().url() == "http://127.0.0.1:9"
    assert not etch.available(timeout=0.5)
    monkeypatch.delenv("STRATA_ETCH_URL")
    assert etch.EtchClient().url() == etch.DEFAULT_URL


def test_slashed_names_use_the_unambiguous_query_routes(etch_service, live_app, monkeypatch):
    app, state = etch_service
    with live_app(app) as base:
        monkeypatch.setenv("STRATA_ETCH_URL", base)
        for name in ("cow/calf", "cow/meta"):
            assert etch.meta(name, look="flat").name == name
            assert etch.svg(name) == SVG_COW
            assert etch.png(name, size=32) == PNG_BYTES + b":32"
        calls = state["calls"]
        assert isinstance(calls, list)
        assert ("meta", "cow/calf", "flat") in calls
        assert ("meta", "cow/meta", "flat") in calls
        assert ("picture", "cow/meta", None, "svg", 256) in calls
        assert ("picture", "cow/calf", None, "png", 32) in calls


def test_picture_path_and_bundle_helpers(etch_service, live_app, monkeypatch):
    app, state = etch_service
    sleeper = Sleeper()
    with live_app(app) as base:
        monkeypatch.setenv("STRATA_ETCH_URL", base)
        client = etch.EtchClient(app="flashtap", retries=2, backoff_s=0.1, sleep=sleeper)

        # Empty input makes zero HTTP calls.
        assert client.bundle([]) == []
        assert client.pictures([]) == {}
        calls = state["calls"]
        assert isinstance(calls, list)
        assert calls == []

        # Invalid format and invalid bundle path raise before contacting server.
        with pytest.raises(ValueError, match="format"):
            etch.picture_path("cow", format="bmp")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match=r"bundle path|Bundle path"):
            client.bundle(["/api/v1/../secret/model.glb"])
        assert calls == []

        # Deduplicates wire POST while preserving caller order, duplicates, and %23 hex queries.
        hex_url = "/api/v1/models/cake/model.glb?colour.sponge=%23e8c48d"
        cow_url = etch.picture_path("cow", format="svg", look="flat")
        req_paths = [hex_url, cow_url, hex_url]
        res = etch.bundle(req_paths)
        assert [e.path for e in res] == req_paths
        assert res[0].body == b"glTF:" + hex_url.encode()
        assert res[1].body == SVG_COW
        bundle_calls = [c for c in calls if isinstance(c, tuple) and c[0] == "bundle"]
        assert bundle_calls[-1] == ("bundle", [hex_url, cow_url])

        # Batches > 256 unique paths into multiple POST calls.
        many = [f"/api/v1/models/m{i}/model.glb" for i in range(260)]
        many_res = client.bundle(many)
        assert len(many_res) == 260
        assert [e.path for e in many_res] == many
        chunk_sizes = [len(c[1]) for c in calls[-2:] if isinstance(c, tuple) and c[0] == "bundle"]
        assert chunk_sizes == [256, 4]

        # Retries transient 503 on idempotent bundle POST.
        flaky_res = client.bundle(["/api/v1/pictures/flaky?format=svg"])
        assert flaky_res[0].status == 200
        assert sleeper.delays == [0.1]

        # Pictures helper routes slash and '#' names safely and preserves per-item 404s.
        pics = etch.pictures(
            ["cow", "cow/calf", "cow/meta", "cow#1", "missing", "cow"],
            format="png",
            look="flat",
            size=64,
            background="transparent",
        )
        assert list(pics.keys()) == ["cow", "cow/calf", "cow/meta", "cow#1", "missing"]
        assert pics["cow"].body == PNG_BYTES + b":64"
        assert pics["cow/calf"].body == PNG_BYTES + b":64"
        assert pics["cow/meta"].body == PNG_BYTES + b":64"
        assert pics["cow#1"].body == PNG_BYTES + b":64"
        assert pics["missing"].status == 404
        assert etch.picture_path("cow#1").startswith("/api/v1/picture?")

        # Extra entries returned in a later chunk must never overwrite an earlier chunk's entry.
        poison_paths = [f"/api/v1/models/poison-{i}/model.glb" for i in range(256)] + [
            "/api/v1/models/poison-chunk/model.glb"
        ]
        poison_res = client.bundle(poison_paths)
        assert poison_res[0].status == 200
        assert poison_res[0].body == b"glTF:/api/v1/models/poison-0/model.glb"

        # Error mappings: 4xx -> Rejected, corrupt/wrong-ct/omitted/oversized -> Unavailable.
        with pytest.raises(etch.Rejected) as exc:
            client.bundle(["/api/v1/models/reject-batch/model.glb"])
        assert exc.value.status == 400
        for bad_path, match in (
            ("/api/v1/models/bad-ct/model.glb", "content type"),
            ("/api/v1/models/corrupt/model.glb", "invalid bundle"),
            ("/api/v1/models/omit/model.glb", "omitted"),
        ):
            with pytest.raises(etch.Unavailable, match=match):
                client.bundle([bad_path])
        big_before = len([c for c in calls if isinstance(c, tuple) and c[0] == "bundle"])
        with pytest.raises(etch.Unavailable, match="max_bytes"):
            client.bundle(["/api/v1/models/big/model.glb"], max_bytes=16)
        big_after = len([c for c in calls if isinstance(c, tuple) and c[0] == "bundle"])
        assert big_after - big_before == 1  # max_bytes rejection must not retry


def test_post_bytes_retry_opt_in_and_bounded_reads(live_app, monkeypatch):
    app = FastAPI()
    hits = {"flaky_503": 0, "stream_big": 0}

    @app.post("/api/v1/flaky-once")
    def flaky_once():
        hits["flaky_503"] += 1
        raise HTTPException(503, "busy")

    @app.post("/api/v1/stream-big")
    def stream_big():
        hits["stream_big"] += 1
        return StreamingResponse(iter([b"a" * 32, b"b" * 32]), media_type="application/octet-stream")

    sleeper = Sleeper()
    with live_app(app) as base:
        client = ServiceClient(base, retries=2, backoff_s=0.1, sleep=sleeper)

        # Default idempotent=False must NOT retry a 503 POST.
        with pytest.raises(etch.Unavailable, match="503"):
            client.post_bytes("/api/v1/flaky-once", {"x": 1})
        assert hits["flaky_503"] == 1
        assert sleeper.delays == []

        # Streaming chunked body over max_bytes (no Content-Length) raises Unavailable without retrying.
        with pytest.raises(etch.Unavailable, match="max_bytes"):
            client.post_bytes("/api/v1/stream-big", {}, idempotent=True, max_bytes=40)
        assert hits["stream_big"] == 1
        assert sleeper.delays == []

    # Truncated Content-Length body and truncated chunked body (IncompleteRead) both map to Unavailable.
    def serve_raw(payload: bytes):
        class Handler(socketserver.BaseRequestHandler):
            def handle(self) -> None:
                self.request.recv(4096)
                self.request.sendall(payload)

        server = socketserver.TCPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        return server, f"http://127.0.0.1:{server.server_address[1]}"

    for raw_response in (
        b"HTTP/1.1 200 OK\r\nContent-Length: 100\r\nContent-Type: application/octet-stream\r\nConnection: close\r\n\r\nshort",
        b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nContent-Type: application/octet-stream\r\n\r\na\r\nshort",
    ):
        server, url = serve_raw(raw_response)
        try:
            c = ServiceClient(url, retries=0, timeout=5)
            with pytest.raises(etch.Unavailable):
                c.post_bytes("/api/v1/trunc", {}, max_bytes=1024)
        finally:
            server.shutdown()
            server.server_close()

    # Error-body read respects max_bytes.
    class SpyBody(io.BytesIO):
        def __init__(self, data: bytes) -> None:
            super().__init__(data)
            self.sizes: list[int | None] = []

        def read(self, size: int | None = -1) -> bytes:
            self.sizes.append(size)
            return super().read(size)

    spy = SpyBody(b'{"detail":"' + b"x" * 200 + b'"}')
    err = urllib.error.HTTPError("http://127.0.0.1:9/api/v1/x", 500, "boom", http.client.HTTPMessage(), spy)
    monkeypatch.setattr("urllib.request.urlopen", lambda req, timeout=None: (_ for _ in ()).throw(err))
    with pytest.raises(etch.Unavailable, match="500"):
        ServiceClient("http://127.0.0.1:9", retries=0).post_bytes("/api/v1/x", {}, max_bytes=32)
    assert spy.sizes == [32]
