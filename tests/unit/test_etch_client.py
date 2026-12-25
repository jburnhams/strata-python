"""strata_python.clients.etch against a real FastAPI stand-in on loopback (`live_app`)."""

from __future__ import annotations

import pytest
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import Response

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
