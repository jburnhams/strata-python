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


def test_handles_collisions_reserved_names_array_types_forward_refs_mangling_and_escaping(tmp_path: Path) -> None:
    import importlib.util

    evil_key = 'x": (1 / 0, str)[1], "y'
    schema = {
        "openapi": "3.1.0",
        "info": {"title": "edge", "version": "1.0.0"},
        "paths": {},
        "components": {
            "schemas": {
                "A-B": {"type": "array", "items": {"$ref": "#/components/schemas/Z_Item"}},
                "A_B": {"type": "object", "properties": {"__kind": {"type": ["string", "null"]}}},
                "TypedDict": {"type": "object", "properties": {"ok": {"type": "boolean"}}},
                "Evil": {
                    "type": "object",
                    "properties": {
                        evil_key: {"type": "string"},
                        "from": {"$ref": "#/components/schemas/Z_Item"},
                    },
                },
                "Z_Item": {"type": "object", "properties": {"id": {"type": "integer"}}},
            }
        },
    }
    code = openapi_types.generate_types(schema)
    # Unique collision-safe names and reserved-name avoidance.
    assert "A_B = list[" in code
    assert "A_B_2 = TypedDict(" in code
    assert "class TypedDict_2(TypedDict):" in code
    # Forward-ref strings in alias and functional TypedDict execute cleanly on import.
    assert '"Z_Item"' in code
    # Array-valued type normalized to union.
    assert "str | None" in code
    # Malicious property key is safely string-escaped, not executed.
    assert "1 / 0" not in code or '"x\\": (1 / 0' in code

    mod_path = tmp_path / "edge_types.py"
    mod_path.write_text(code, encoding="utf-8")
    spec = importlib.util.spec_from_file_location("edge_types_test", mod_path)
    assert spec is not None
    assert spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert "__kind" in mod.A_B_2.__annotations__
    assert evil_key in mod.Evil.__annotations__
