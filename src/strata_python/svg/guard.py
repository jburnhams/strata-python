"""Untrusted SVG safety validator and structural complexity measure."""

import gzip
import re
import xml.etree.ElementTree as ET

from strata_python.contracts import ApiModel

_FORBIDDEN_TAGS = frozenset({"script", "foreignobject", "iframe", "object", "embed"})
_PRIMITIVE_TAGS = frozenset({"line", "circle", "ellipse", "rect", "polygon", "polyline"})
_PATH_CMD_RE = re.compile(r"[MmZzLlHhVvCcSsQqTtAa]")
_EXTERNAL_URL_RE = re.compile(r"^\s*(?:https?:|file:|javascript:)", re.IGNORECASE)
_MAX_DEPTH = 64


class SvgValidationError(ValueError):
    """Raised when an SVG fails safety, XML well-formedness, or pure-vector checks."""


class SvgComplexity(ApiModel):
    """Structural and serialised complexity measurements for one SVG document."""

    svg_bytes: int
    gzip_bytes: int
    element_count: int
    path_count: int
    primitive_count: int
    segment_count: int
    group_count: int
    def_count: int
    use_count: int
    clip_mask_count: int


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1].lower()


def validate_and_measure_svg(svg: str, *, pure_vector: bool = True) -> SvgComplexity:
    """Validate an untrusted SVG string and return its `SvgComplexity` measurements.

    Rejects XML parse errors, non-`<svg>` roots, scripts, `on*` event handlers, `<foreignObject>`,
    external URLs (`http:`, `https:`, `file:`, `javascript:`), embedded `<image>` when `pure_vector=True`,
    and excessive nesting depth.
    """
    raw = svg.encode("utf-8")
    try:
        root = ET.fromstring(svg)  # noqa: S314 - untrusted SVG is validated and never executed
    except ET.ParseError as e:
        raise SvgValidationError(f"Malformed SVG XML: {e}") from e

    if _local_name(root.tag) != "svg":
        raise SvgValidationError(f"Expected <svg> root element, got <{_local_name(root.tag)}>.")

    counts = {
        "element": 0,
        "path": 0,
        "primitive": 0,
        "segment": 0,
        "group": 0,
        "def": 0,
        "use": 0,
        "clip_mask": 0,
    }

    def walk(el: ET.Element, depth: int) -> None:
        if depth > _MAX_DEPTH:
            raise SvgValidationError(f"SVG nesting exceeds maximum depth of {_MAX_DEPTH}.")
        name = _local_name(el.tag)
        if name in _FORBIDDEN_TAGS:
            raise SvgValidationError(f"Forbidden SVG element <{name}>.")
        if pure_vector and name == "image":
            raise SvgValidationError("Embedded <image> is forbidden in pure-vector mode.")

        for attr, val in el.attrib.items():
            attr_name = _local_name(attr)
            if attr_name.startswith("on"):
                raise SvgValidationError(f"Forbidden SVG event handler attribute '{attr_name}'.")
            if attr_name in ("href", "src") and _EXTERNAL_URL_RE.match(val):
                raise SvgValidationError(f"External reference forbidden in '{attr_name}'.")
            if "url(http" in val.lower() or "javascript:" in val.lower():
                raise SvgValidationError(f"External or script reference forbidden in '{attr_name}'.")

        counts["element"] += 1
        if name == "path":
            counts["path"] += 1
            counts["segment"] += len(_PATH_CMD_RE.findall(el.attrib.get("d", "")))
        elif name in _PRIMITIVE_TAGS:
            counts["primitive"] += 1
            counts["segment"] += 1
        elif name == "g":
            counts["group"] += 1
        elif name == "defs":
            counts["def"] += 1
        elif name == "use":
            counts["use"] += 1
        elif name in ("clippath", "mask"):
            counts["clip_mask"] += 1

        for child in el:
            walk(child, depth + 1)

    walk(root, 0)
    return SvgComplexity(
        svg_bytes=len(raw),
        gzip_bytes=len(gzip.compress(raw, compresslevel=6, mtime=0)),
        element_count=counts["element"],
        path_count=counts["path"],
        primitive_count=counts["primitive"],
        segment_count=counts["segment"],
        group_count=counts["group"],
        def_count=counts["def"],
        use_count=counts["use"],
        clip_mask_count=counts["clip_mask"],
    )
