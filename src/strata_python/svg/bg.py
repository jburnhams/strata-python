"""Stdlib-only helper for removing a leading full-canvas background `<rect>` from an SVG."""

import math
import re

_ROOT_SVG_RE = re.compile(r"^(?:\s*(?:<\?xml[^>]*\?>|<!--[\s\S]*?-->))*\s*<svg\b([^>]*)>", re.IGNORECASE)
_LEAD_RECT_RE = re.compile(r"^((?:\s|<!--[\s\S]*?-->)*)<rect\b([^>]*?)(?:/>|>\s*</rect>)", re.IGNORECASE)
_ATTR_RE = re.compile(r"""([a-zA-Z_:][\w:.-]*)\s*=\s*(?:"([^"]*)"|'([^']*)')""")


def _parse_attrs(raw: str) -> dict[str, str]:
    return {m.group(1).lower(): m.group(2) if m.group(2) is not None else m.group(3) for m in _ATTR_RE.finditer(raw)}


def _parse_length(value: str | None) -> float | None:
    if not value:
        return None
    cleaned = value.strip()
    if cleaned.lower().endswith("px"):
        cleaned = cleaned[:-2].strip()
    try:
        parsed = float(cleaned)
    except ValueError:
        return None
    return parsed if math.isfinite(parsed) else None


def _is_axis_aligned_at(attrs: dict[str, str], name: str, expected: float) -> bool:
    if name not in attrs:
        return abs(expected) < 0.01
    parsed = _parse_length(attrs[name])
    return parsed is not None and abs(parsed - expected) < 0.01


def _is_zero_or_absent(attrs: dict[str, str], name: str) -> bool:
    if name not in attrs:
        return True
    parsed = _parse_length(attrs[name])
    return parsed is not None and parsed == 0


def _has_inline_stroke_or_transform(style: str) -> bool:
    for decl in style.split(";"):
        if ":" not in decl:
            continue
        prop, val = decl.split(":", 1)
        key = prop.strip().lower()
        clean_val = val.strip().lower()
        if key == "transform" and clean_val and clean_val != "none":
            return True
        if key == "stroke" and clean_val and clean_val != "none":
            return True
    return False


def _is_full_canvas_bg_rect(
    attrs: dict[str, str], origin_x: float, origin_y: float, canvas_w: float | None, canvas_h: float | None
) -> bool:
    if attrs.get("data-bg") == "1":
        return True
    if attrs.get("transform", "").strip():
        return False
    if _has_inline_stroke_or_transform(attrs.get("style", "")):
        return False
    if not _is_zero_or_absent(attrs, "rx") or not _is_zero_or_absent(attrs, "ry"):
        return False
    stroke = attrs.get("stroke", "").strip().lower()
    if stroke and stroke != "none":
        return False
    if not _is_axis_aligned_at(attrs, "x", origin_x) or not _is_axis_aligned_at(attrs, "y", origin_y):
        return False
    raw_w = attrs.get("width", "").strip()
    raw_h = attrs.get("height", "").strip()
    w_num = _parse_length(raw_w)
    h_num = _parse_length(raw_h)
    w_ok = raw_w == "100%" or (
        canvas_w is not None and canvas_w > 0 and w_num is not None and abs(w_num - canvas_w) < 0.01
    )
    h_ok = raw_h == "100%" or (
        canvas_h is not None and canvas_h > 0 and h_num is not None and abs(h_num - canvas_h) < 0.01
    )
    return w_ok and h_ok


def strip_svg_background(svg: str) -> str:
    """Remove a leading full-canvas background `<rect>` (`data-bg="1"` or unstroked, unrounded, untransformed full-viewport fill)."""
    root = _ROOT_SVG_RE.match(svg)
    if root is None:
        return svg
    root_attrs = _parse_attrs(root.group(1))
    vb_raw = [p for p in re.split(r"[\s,]+", root_attrs.get("viewbox", "").strip()) if p]
    vb_nums = [_parse_length(p) for p in vb_raw] if len(vb_raw) == 4 else []
    has_vb = len(vb_nums) == 4 and all(n is not None for n in vb_nums)
    origin_x = vb_nums[0] if has_vb and vb_nums[0] is not None else 0.0
    origin_y = vb_nums[1] if has_vb and vb_nums[1] is not None else 0.0
    canvas_w = vb_nums[2] if has_vb else _parse_length(root_attrs.get("width"))
    canvas_h = vb_nums[3] if has_vb else _parse_length(root_attrs.get("height"))
    head = svg[: root.end()]
    tail = svg[root.end() :]
    lead = _LEAD_RECT_RE.match(tail)
    if lead is None or not _is_full_canvas_bg_rect(_parse_attrs(lead.group(2)), origin_x, origin_y, canvas_w, canvas_h):
        return svg
    return head + lead.group(1) + tail[lead.end() :]
