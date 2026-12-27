"""Generate deterministic Python `TypedDict`s, `Literal` enums, and endpoint metadata from an OpenAPI schema.

Standard library only.

    strata-py-types web/openapi.json -o src/myapp/clients/_api_types.py --prefix /api/v1
    strata-py-types web/openapi.json -o src/myapp/clients/_api_types.py --prefix /api/v1 --check

The output is byte-for-byte deterministic so CI can run `--check` (or call
`strata_python.testing.assert_openapi_types_current`) to fail immediately whenever an upstream service schema moves.
"""

from __future__ import annotations

import argparse
import json
import keyword
import os
import re
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

_NON_IDENT = re.compile(r"[^A-Za-z0-9_]")
_HTTP_METHODS = ("get", "post", "put", "patch", "delete", "head", "options")
_RESERVED_NAMES = frozenset({"Any", "Literal", "NotRequired", "TypedDict", "ENDPOINTS"})

__all__ = ["generate_types", "load_openapi", "main"]


def load_openapi(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Read and validate an OpenAPI JSON file from disk."""
    p = Path(path)
    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "openapi" not in data:
        raise ValueError(f"{p} is not an OpenAPI JSON document.")
    return cast("dict[str, Any]", data)


def _ident(name: str) -> str:
    clean = _NON_IDENT.sub("_", name).strip("_") or "Schema"
    if clean[0].isdigit():
        clean = f"S_{clean}"
    if keyword.iskeyword(clean):
        clean = f"{clean}_"
    return clean


def _ref_name(ref: str) -> str | None:
    prefix = "#/components/schemas/"
    return ref[len(prefix) :] if ref.startswith(prefix) else None


def _collect_refs(node: Any, out: set[str]) -> None:
    if isinstance(node, Mapping):
        mapping = cast("Mapping[str, Any]", node)
        ref = mapping.get("$ref")
        if isinstance(ref, str) and (name := _ref_name(ref)):
            out.add(name)
        for v in mapping.values():
            _collect_refs(v, out)
    elif isinstance(node, list):
        for item in cast("list[Any]", node):
            _collect_refs(item, out)


def _reachable_schemas(schema: Mapping[str, Any], prefix: str) -> list[str]:
    components = cast("Mapping[str, Any]", schema.get("components") or {})
    schemas = cast("Mapping[str, Any]", components.get("schemas") or {})
    if not prefix:
        return sorted(schemas)
    paths = cast("Mapping[str, Any]", schema.get("paths") or {})
    seeds: set[str] = set()
    for path, ops in paths.items():
        if not path.startswith(prefix):
            continue
        _collect_refs(ops, seeds)
    visited: set[str] = set()
    queue = sorted(seeds)
    while queue:
        name = queue.pop(0)
        if name in visited or name not in schemas:
            continue
        visited.add(name)
        nested: set[str] = set()
        _collect_refs(schemas[name], nested)
        for nxt in sorted(nested):
            if nxt not in visited:
                queue.append(nxt)
    return sorted(visited)


def _double_repr(value: Any) -> str:
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    return repr(value)


def _literal_expr(values: Sequence[Any], indent: str = "    ") -> str:
    parts = [_double_repr(v) for v in values]
    one_line = f"Literal[{', '.join(parts)}]"
    if len(one_line) <= 95:
        return one_line
    inner = ",\n".join(f"{indent}        {p}" for p in parts)
    return f"Literal[\n{inner},\n{indent}    ]"


def _build_name_map(selected: Sequence[str]) -> dict[str, str]:
    used: set[str] = set(_RESERVED_NAMES)
    mapping: dict[str, str] = {}
    for name in selected:
        base = _ident(name)
        candidate = base
        idx = 2
        while candidate in used:
            candidate = f"{base}_{idx}"
            idx += 1
        used.add(candidate)
        mapping[name] = candidate
    return mapping


def _is_valid_class_field(name: str) -> bool:
    if not name.isidentifier() or keyword.iskeyword(name):
        return False
    return not (name.startswith("__") and not name.endswith("__"))


def _type_expr(
    node: Mapping[str, Any],
    *,
    name_map: Mapping[str, str] | None = None,
    defer_refs: bool = False,
) -> str:
    ref = node.get("$ref")
    if isinstance(ref, str) and (name := _ref_name(ref)):
        target = name_map.get(name, _ident(name)) if name_map is not None else _ident(name)
        return _double_repr(target) if defer_refs else target
    if "const" in node:
        return f"Literal[{_double_repr(node['const'])}]"
    enum_vals = node.get("enum")
    if isinstance(enum_vals, list) and enum_vals:
        return _literal_expr(cast("list[Any]", enum_vals))
    for union_key in ("anyOf", "oneOf"):
        raw_union = node.get(union_key)
        if isinstance(raw_union, list) and raw_union:
            options: list[str] = []
            for item in cast("list[Any]", raw_union):
                expr = (
                    _type_expr(cast("Mapping[str, Any]", item), name_map=name_map, defer_refs=defer_refs)
                    if isinstance(item, Mapping)
                    else "Any"
                )
                if expr not in options:
                    options.append(expr)
            return " | ".join(options)
    if "allOf" in node and isinstance(node["allOf"], list):
        members = cast("list[Any]", node["allOf"])
        if len(members) == 1 and isinstance(members[0], Mapping):
            return _type_expr(cast("Mapping[str, Any]", members[0]), name_map=name_map, defer_refs=defer_refs)
    kind = node.get("type")
    if isinstance(kind, list) and kind:
        options = []
        for sub in cast("list[Any]", kind):
            expr = _type_expr({**node, "type": sub}, name_map=name_map, defer_refs=defer_refs)
            if expr not in options:
                options.append(expr)
        return " | ".join(options)
    if kind == "string":
        return "str"
    if kind == "integer":
        return "int"
    if kind == "number":
        return "float"
    if kind == "boolean":
        return "bool"
    if kind == "null":
        return "None"
    if kind == "array":
        prefix_items = node.get("prefixItems")
        if isinstance(prefix_items, list) and prefix_items:
            inner = ", ".join(
                _type_expr(cast("Mapping[str, Any]", it), name_map=name_map, defer_refs=defer_refs)
                if isinstance(it, Mapping)
                else "Any"
                for it in cast("list[Any]", prefix_items)
            )
            return f"tuple[{inner}]"
        items = node.get("items")
        if isinstance(items, Mapping):
            inner = _type_expr(cast("Mapping[str, Any]", items), name_map=name_map, defer_refs=defer_refs)
            if "\n" in inner:
                return f"list[\n        {inner}\n    ]"
            return f"list[{inner}]"
        return "list[Any]"
    if kind == "object":
        addl = node.get("additionalProperties")
        if isinstance(addl, Mapping):
            val_expr = _type_expr(cast("Mapping[str, Any]", addl), name_map=name_map, defer_refs=defer_refs)
            return f"dict[str, {val_expr}]"
        return "dict[str, Any]"
    return "Any"


def _schema_from_content(container: Mapping[str, Any] | None) -> str | None:
    if not isinstance(container, Mapping):
        return None
    content = container.get("content")
    if not isinstance(content, Mapping):
        return None
    json_media = cast("Mapping[str, Any]", content).get("application/json")
    if not isinstance(json_media, Mapping):
        return None
    sch = cast("Mapping[str, Any]", json_media).get("schema")
    if not isinstance(sch, Mapping):
        return None
    sch_map = cast("Mapping[str, Any]", sch)
    ref = sch_map.get("$ref")
    if isinstance(ref, str) and (name := _ref_name(ref)):
        return name
    if sch_map.get("type") == "array" and isinstance(sch_map.get("items"), Mapping):
        item_ref = cast("Mapping[str, Any]", sch_map["items"]).get("$ref")
        if isinstance(item_ref, str) and (item_name := _ref_name(item_ref)):
            return f"list[{item_name}]"
    return None


def _response_schema(op: Mapping[str, Any]) -> str | None:
    responses = op.get("responses")
    if not isinstance(responses, Mapping):
        return None
    resp_map = cast("Mapping[str, Any]", responses)
    for code in ("200", "201", "202"):
        if code in resp_map and isinstance(resp_map[code], Mapping):
            found = _schema_from_content(cast("Mapping[str, Any]", resp_map[code]))
            if found is not None:
                return found
    return None


def _endpoints(schema: Mapping[str, Any], prefix: str) -> dict[tuple[str, str], dict[str, Any]]:
    paths = cast("Mapping[str, Any]", schema.get("paths") or {})
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for path in sorted(paths):
        if prefix and not path.startswith(prefix):
            continue
        raw_ops = paths[path]
        if not isinstance(raw_ops, Mapping):
            continue
        ops = cast("Mapping[str, Any]", raw_ops)
        for method in _HTTP_METHODS:
            raw_op = ops.get(method)
            if not isinstance(raw_op, Mapping):
                continue
            op = cast("Mapping[str, Any]", raw_op)
            params: list[str] = []
            raw_params = op.get("parameters")
            if isinstance(raw_params, list):
                for p in cast("list[Any]", raw_params):
                    if isinstance(p, Mapping):
                        pm = cast("Mapping[str, Any]", p)
                        if pm.get("in") == "query" and isinstance(pm.get("name"), str):
                            params.append(str(pm["name"]))
            out[(method.upper(), path)] = {
                "operation_id": str(op.get("operationId") or ""),
                "response_schema": _response_schema(op),
                "request_schema": _schema_from_content(cast("Mapping[str, Any] | None", op.get("requestBody"))),
                "query_params": sorted(params),
            }
    return out


def _render_typed_dict(name: str, definition: Mapping[str, Any], *, name_map: Mapping[str, str]) -> list[str]:
    cls_name = name_map[name]
    props_raw = definition.get("properties")
    if not isinstance(props_raw, Mapping) or not props_raw:
        return [f"{cls_name} = {_type_expr(definition, name_map=name_map, defer_refs=True)}"]
    props = cast("Mapping[str, Any]", props_raw)
    required = {str(r) for r in cast("list[Any]", definition.get("required") or [])}
    valid_idents = all(_is_valid_class_field(k) for k in props)
    lines: list[str] = []
    if valid_idents:
        lines.append(f"class {cls_name}(TypedDict):")
        for prop_name in sorted(props):
            prop_def = props[prop_name]
            expr = (
                _type_expr(cast("Mapping[str, Any]", prop_def), name_map=name_map, defer_refs=False)
                if isinstance(prop_def, Mapping)
                else "Any"
            )
            if prop_name not in required:
                expr = f"NotRequired[{expr}]"
            lines.append(f"    {prop_name}: {expr}")
    else:
        entries: list[str] = []
        for prop_name in sorted(props):
            prop_def = props[prop_name]
            expr = (
                _type_expr(cast("Mapping[str, Any]", prop_def), name_map=name_map, defer_refs=True)
                if isinstance(prop_def, Mapping)
                else "Any"
            )
            if prop_name not in required:
                expr = f"NotRequired[{expr}]"
            entries.append(f"        {_double_repr(prop_name)}: {expr},")
        lines.append(f'{cls_name} = TypedDict("{cls_name}", {{')
        lines.extend(entries)
        lines.append("    })")
    return lines


def generate_types(schema: Mapping[str, Any], *, prefix: str = "", source_label: str = "") -> str:
    """Emit deterministic Python `TypedDict`s and `ENDPOINTS` metadata for an OpenAPI document."""
    components = cast("Mapping[str, Any]", schema.get("components") or {})
    schemas = cast("Mapping[str, Any]", components.get("schemas") or {})
    selected = _reachable_schemas(schema, prefix)
    name_map = _build_name_map(selected)
    endpoints = _endpoints(schema, prefix)

    origin = f" ({source_label})" if source_label else ""
    lines: list[str] = [
        f'"""Generated by strata-py-types{origin}. Do not edit by hand.',
        "",
        "Regenerate with `strata-py-types <openapi.json> -o <this file>`.",
        '"""',
        "",
        "from __future__ import annotations",
        "",
        "from typing import Any, Literal, NotRequired, TypedDict",
        "",
        "",
    ]

    for name in selected:
        raw_def = schemas[name]
        if not isinstance(raw_def, Mapping):
            continue
        lines.extend(_render_typed_dict(name, cast("Mapping[str, Any]", raw_def), name_map=name_map))
        lines.append("")
        lines.append("")

    lines.append("ENDPOINTS: dict[tuple[str, str], dict[str, Any]] = {")
    for (method, path), meta in endpoints.items():
        q_items = [_double_repr(p) for p in meta["query_params"]]
        q_one = f"[{', '.join(q_items)}]"
        if len(q_one) <= 95:
            query_block = f'        "query_params": {q_one},'
        else:
            q_lines = ",\n".join(f"            {p}" for p in q_items)
            query_block = f'        "query_params": [\n{q_lines},\n        ],'
        lines.extend(
            [
                f"    ({_double_repr(method)}, {_double_repr(path)}): {{",
                f'        "operation_id": {_double_repr(meta["operation_id"])},',
                f'        "response_schema": {_double_repr(meta["response_schema"])},',
                f'        "request_schema": {_double_repr(meta["request_schema"])},',
                query_block,
                "    },",
            ]
        )
    lines.append("}")
    lines.append("")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="strata-py-types", description="Generate Python TypedDicts from OpenAPI JSON."
    )
    parser.add_argument("schema", help="Path to OpenAPI JSON file.")
    parser.add_argument("-o", "--output", required=True, help="Output Python module path.")
    parser.add_argument("--prefix", default="", help="Only include routes and schemas under this path prefix.")
    parser.add_argument("--check", action="store_true", help="Exit 1 if output file differs instead of writing.")
    args = parser.parse_args(argv)

    schema_path = Path(args.schema)
    out_path = Path(args.output)
    rendered = generate_types(load_openapi(schema_path), prefix=args.prefix)

    if args.check:
        current = out_path.read_text(encoding="utf-8") if out_path.is_file() else None
        if current != rendered:
            prefix_arg = f" --prefix {args.prefix}" if args.prefix else ""
            state = "missing" if current is None else "out of date"
            print(
                f"{out_path} is {state}: run `strata-py-types {schema_path} -o {out_path}{prefix_arg}`",
                file=sys.stderr,
            )
            return 1
        return 0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(rendered, encoding="utf-8")
    return 0
