"""Tests for `strata_python.openapi_types` and its CLI `strata-py-types`."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from strata_python import openapi_types
from strata_python.testing import assert_openapi_types_current

TAXONOMY_SCHEMA = Path(__file__).parents[1] / "schemas" / "strata-taxonomy.openapi.json"
GENERATED_TAXONOMY = Path(__file__).parents[2] / "src" / "strata_python" / "clients" / "_taxonomy_types.py"


def test_generated_taxonomy_types_are_current() -> None:
    assert_openapi_types_current(TAXONOMY_SCHEMA, GENERATED_TAXONOMY, prefix="/api/v1")


def test_cli_generates_and_checks(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    schema = {
        "openapi": "3.1.0",
        "info": {"title": "demo", "version": "1.0.0"},
        "paths": {
            "/api/v1/items": {
                "post": {
                    "operationId": "create_item",
                    "parameters": [{"name": "dry_run", "in": "query", "schema": {"type": "boolean"}}],
                    "requestBody": {
                        "content": {"application/json": {"schema": {"$ref": "#/components/schemas/class"}}}
                    },
                    "responses": {
                        "201": {
                            "content": {
                                "application/json": {
                                    "schema": {"type": "array", "items": {"$ref": "#/components/schemas/Item-Out"}}
                                }
                            }
                        }
                    },
                }
            },
            "/internal/skip": {"get": {"responses": {"200": {}}}},
        },
        "components": {
            "schemas": {
                "class": {
                    "type": "object",
                    "required": ["from"],
                    "properties": {
                        "from": {"const": "a"},
                        "flag": {"type": "boolean"},
                        "tags": {"type": "array", "items": {"type": "string"}},
                        "meta": {"type": "object", "additionalProperties": {"type": "integer"}},
                        "raw": {"type": "object"},
                        "pair": {"type": "array", "prefixItems": [{"type": "integer"}, {"type": "string"}]},
                        "nested": {"allOf": [{"$ref": "#/components/schemas/Item-Out"}]},
                        "empty": {"type": "null"},
                        "any": {},
                        "kind": {"enum": ["x", "y"]},
                    },
                },
                "Item-Out": {"type": "object", "properties": {"id": {"type": "integer"}}},
                "Unused": {"type": "object", "properties": {"unused": {"type": "string"}}},
            }
        },
    }
    schema_file = tmp_path / "openapi.json"
    schema_file.write_text(json.dumps(schema), encoding="utf-8")
    out_file = tmp_path / "types.py"

    assert openapi_types.main([str(schema_file), "-o", str(out_file), "--prefix", "/api/v1"]) == 0
    code = out_file.read_text(encoding="utf-8")
    assert "class_" in code
    assert "Item_Out" in code
    assert "Unused" not in code
    assert '"/api/v1/items"' in code
    assert '"/internal/skip"' not in code
    assert "tuple[int, str]" in code
    assert openapi_types.main([str(schema_file), "-o", str(out_file), "--prefix", "/api/v1", "--check"]) == 0

    out_file.write_text("stale\n", encoding="utf-8")
    assert openapi_types.main([str(schema_file), "-o", str(out_file), "--prefix", "/api/v1", "--check"]) == 1
    assert "out of date" in capsys.readouterr().err

    bad = tmp_path / "bad.json"
    bad.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="not an OpenAPI"):
        openapi_types.load_openapi(bad)
