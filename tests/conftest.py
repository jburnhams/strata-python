"""Load the library's own pytest plugins (see addopts in pyproject.toml for why they are not loaded through their entry points here)."""

from __future__ import annotations

import base64
import hashlib
import json
import textwrap
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI, Request
from sqlalchemy import MetaData, create_engine
from sqlalchemy.engine import Engine
from starlette.responses import Response

from strata_python.clients.etch import EtchClient
from strata_python.templates.store import TemplateStore, templates_tables

pytest_plugins = ["strata_python.pytest_plugin", "strata_python.db.pytest_plugin"]

PYPROJECT = textwrap.dedent(
    """
    [project]
    name = "tiny"
    version = "0"
    requires-python = ">=3.11"
    [tool.ruff]
    line-length = 120
    [tool.pyright]
    include = ["src"]
    typeCheckingMode = "strict"
    [tool.pytest.ini_options]
    addopts = "-p no:randomly"
    [tool.coverage.run]
    source = ["src"]
    """
)


@pytest.fixture
def tiny_project(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "tests" / "unit").mkdir(parents=True)
    (tmp_path / "pyproject.toml").write_text(PYPROJECT)
    (tmp_path / "src" / "tiny.py").write_text("def add(a: int, b: int) -> int:\n    return a + b\n")
    (tmp_path / "tests" / "unit" / "test_tiny.py").write_text(
        'import sys\n\nsys.path.insert(0, "src")\nfrom tiny import add\n\n\ndef test_add():\n    assert add(1, 2) == 3\n'
    )
    return tmp_path


# Small service responses used by both snapshot test suites. Requests still go over a real socket through EtchClient;
# these are only the external Etch service's local HTTP fixture, never a replacement client or production service.
ETCH_NAME = "map:moon-phases"
ETCH_OTHER_NAME = "city-neighborhood"
ETCH_SLASH_NAME = "map:moon/phases/waxing"
ETCH_SLASH_META_NAME = "map:moon/phases/meta"
ETCH_REGIONAL_NAMES = (ETCH_NAME, ETCH_SLASH_NAME, ETCH_SLASH_META_NAME)
ETCH_LOOK = "storybook"
ETCH_SVG = b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10"><circle cx="5" cy="5" r="4"/></svg>'
ETCH_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
)
ETCH_REGIONS = [
    {"id": "waxing", "label": "Waxing crescent", "shape": "polygon", "points": [[0.2, 0.1], [0.8, 0.1], [0.5, 0.8]]},
    {"id": "full", "label": "Full moon", "shape": "circle", "x": 0.7, "y": 0.7, "r": 0.1},
]


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _json(payload: Any, *, status: int = 200) -> Response:
    return Response(json.dumps(payload), status_code=status, media_type="application/json")


def _not_found(detail: str) -> Response:
    return _json({"type": "about:blank", "title": "Not Found", "detail": detail}, status=404)


class EtchServiceFixture:
    """A real local v1-shaped HTTP service, including mutable approval for the immutability test."""

    def __init__(self) -> None:
        self.look = ETCH_LOOK
        self.manifest_look = ETCH_LOOK
        self.png_size = 128
        self.names = [ETCH_OTHER_NAME, *ETCH_REGIONAL_NAMES]
        self.svg = dict.fromkeys(ETCH_REGIONAL_NAMES, ETCH_SVG)
        self.svg[ETCH_OTHER_NAME] = ETCH_SVG.replace(b"circle", b"rect")
        self.png = dict.fromkeys(self.names, ETCH_PNG)
        self.svg_hash = {name: _sha(svg) for name, svg in self.svg.items()}
        self.regions: dict[str, list[dict[str, Any]] | None] = {
            name: [{**region} for region in ETCH_REGIONS] if name in ETCH_REGIONAL_NAMES else [] for name in self.names
        }
        self.meta_extra: dict[str, Any] = {}
        self.minimal_meta = False
        self.requests: list[str] = []
        self.routes: list[tuple[str, str, str | None]] = []

    def app(self) -> FastAPI:
        app = FastAPI()
        app.get("/api/health")(self.health)
        app.get("/api/v1/health")(self.health)
        app.get("/api/v1/manifest")(self.manifest)
        app.get("/api/v1/picture/meta")(self.picture_meta)
        app.get("/api/v1/pictures/{name}/meta")(self.picture_meta)
        app.get("/api/v1/picture")(self.picture)
        app.get("/api/v1/pictures/{name}")(self.picture)
        return app

    def health(self) -> Response:
        return _json({"ok": True, "service": "etch-test", "version": "v1", "commit": "fixture-commit"})

    def manifest(self, look: str | None = None) -> Response:
        return _json(
            {
                "manifest_hash": self.manifest_hash(look or self.manifest_look),
                "look": self.manifest_look,
                "items": [self.item(name) for name in self.names],
            }
        )

    def _approved(self, name: str) -> bool:
        self.requests.append(name)
        return name in self.names

    def picture_meta(self, request: Request, name: str, look: str | None = None) -> Response:
        self.routes.append(("meta", request.url.path, request.query_params.get("name")))
        return _json(self.meta(name)) if self._approved(name) else _not_found(name)

    def picture(self, request: Request, name: str, format: str, size: int = 0, look: str | None = None) -> Response:
        self.routes.append((format, request.url.path, request.query_params.get("name")))
        if not self._approved(name) or (look is not None and look != self.look):
            return _not_found(name)
        if format == "svg":
            return Response(self.svg[name], media_type="image/svg+xml")
        if format == "png" and size == self.png_size:
            return Response(self.png[name], media_type="image/png")
        return _not_found(f"{name} {format} {size}")

    def manifest_hash(self, look: str) -> str:
        return _sha(json.dumps([look, self.names, self.svg_hash], sort_keys=True).encode())[:32]

    def item(self, name: str) -> dict[str, str]:
        return {
            "name": name,
            "heading": "Moon phases" if name in ETCH_REGIONAL_NAMES else "Neighborhood",
            "kind": "illustration",
            "svg_sha256": self.svg_hash[name],
            "regions_hash": f"regions:{name}:v1",
        }

    def meta(self, name: str) -> dict[str, Any]:
        if self.minimal_meta:
            return {
                "picture_id": 7 if name == ETCH_NAME else 8,
                "name": name,
                "look": self.look,
                "svg_sha256": self.svg_hash[name],
                "regions": self.regions[name],
                **self.meta_extra,
            }
        return {
            **self.item(name),
            "picture_id": 7 if name == ETCH_NAME else 8,
            "look": self.look,
            "spec_version": 3,
            "regions": self.regions[name],
            "alt": "Two labelled moon shapes" if name in ETCH_REGIONAL_NAMES else "Houses and trees",
            "licence": "Example Licence",
            "attribution": "Example attribution",
            **self.meta_extra,
        }


@pytest.fixture
def etch_service() -> EtchServiceFixture:
    return EtchServiceFixture()


@pytest.fixture
def etch_client(etch_service: Any, live_app: Any) -> Iterator[EtchClient]:
    service: EtchServiceFixture = etch_service
    with live_app(service.app()) as url:
        yield EtchClient(base_url=url.rstrip("/"))


EtchFixture = EtchServiceFixture
NAME = ETCH_NAME
OTHER = ETCH_OTHER_NAME
SLASH_NAME = ETCH_SLASH_NAME
SLASH_META_NAME = ETCH_SLASH_META_NAME
LOOK = ETCH_LOOK
SVG = ETCH_SVG
PNG = ETCH_PNG
REGIONS = ETCH_REGIONS


def open_template_store(path: Path) -> TemplateStore:
    """A real SQLite store for a snapshot export/import round trip."""
    engine: Engine = create_engine(f"sqlite+pysqlite:///{path}")
    metadata = MetaData()
    tables = templates_tables(metadata)
    metadata.create_all(engine)
    return TemplateStore(engine, tables)


@pytest.fixture
def etch_store(tmp_path: Path) -> Iterator[TemplateStore]:
    stored = open_template_store(tmp_path / "source.sqlite")
    try:
        yield stored
    finally:
        stored.engine.dispose()
