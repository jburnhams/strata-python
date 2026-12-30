"""Compact binary framing for batched read-only HTTP asset responses (`application/x-strata-bundle`).

Wire format:
  - 4 bytes magic: ``b"STBD"``
  - 4 bytes unsigned big-endian integer: UTF-8 JSON header length
  - UTF-8 JSON manifest: ``{"version": 1, "items": [{"path", "status", "content_type", "offset", "length", "headers"}]}``
  - Concatenated raw item bodies (zero base64 overhead); each item's ``offset`` is relative to the start of the payload.
"""

from __future__ import annotations

import json
import struct
import urllib.parse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal, cast

from pydantic import BaseModel, Field

from strata_python.contracts import ApiModel

BUNDLE_MAGIC = b"STBD"
BUNDLE_VERSION = 1
BUNDLE_MEDIA_TYPE = "application/x-strata-bundle"
DEFAULT_MAX_BUNDLE_BYTES = 128 * 1024 * 1024
MAX_BUNDLE_PATHS = 256
_HEADER_STRUCT = struct.Struct(">4sI")


class BundleRequest(BaseModel):
    """Request body for bulk asset bundle endpoints."""

    paths: list[str] = Field(min_length=1, max_length=MAX_BUNDLE_PATHS)


class BundleItemMeta(ApiModel):
    """Header descriptor for one packed asset entry."""

    path: str = Field(min_length=1)
    status: int = Field(ge=100, le=599)
    content_type: str
    offset: int = Field(ge=0)
    length: int = Field(ge=0)
    headers: dict[str, str] = Field(default_factory=dict[str, str])


class BundleManifest(ApiModel):
    """JSON manifest stored immediately after the 8-byte binary framing header."""

    version: Literal[1] = BUNDLE_VERSION
    items: list[BundleItemMeta] = Field(default_factory=list[BundleItemMeta])


@dataclass(frozen=True, slots=True)
class BundleEntry:
    """One HTTP response packed into or unpacked from a strata asset bundle."""

    path: str
    status: int
    content_type: str
    body: bytes
    headers: Mapping[str, str] = field(default_factory=dict[str, str])


def _is_strict_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _unquote_fully(text: str, *, rounds: int = 3) -> str:
    current = text
    for _ in range(rounds):
        decoded = urllib.parse.unquote(current)
        if decoded == current:
            break
        current = decoded
    return current


def _has_forbidden_chars(text: str, *, allow_hash: bool = False) -> bool:
    if ".." in text or "\\" in text:
        return True
    if not allow_hash and "#" in text:
        return True
    return any(ord(ch) < 32 or ord(ch) == 127 for ch in text)


def validate_bundle_path(path: str, *, prefix: str = "/api/v1/", max_length: int = 512) -> str:
    """Validate a bundle item path so callers cannot escape the read-only API prefix."""
    if not path or len(path) > max_length:
        raise ValueError("Invalid bundle path length.")
    if not path.startswith(prefix):
        raise ValueError(f"Bundle path must start with {prefix!r}.")
    if _has_forbidden_chars(path):
        raise ValueError("Invalid bundle path characters.")
    parts = urllib.parse.urlsplit(path)
    if parts.scheme or parts.netloc or parts.fragment:
        raise ValueError("Bundle path must be a relative path without fragment.")
    decoded_path = _unquote_fully(parts.path)
    decoded_query = _unquote_fully(parts.query)
    if not decoded_path.startswith(prefix):
        raise ValueError(f"Bundle path must start with {prefix!r}.")
    if _has_forbidden_chars(decoded_path) or _has_forbidden_chars(decoded_query, allow_hash=True):
        raise ValueError("Invalid encoded bundle path characters.")
    return path


def pack_bundle(entries: Sequence[BundleEntry], *, max_bytes: int = DEFAULT_MAX_BUNDLE_BYTES) -> bytes:
    """Serialize response entries into a single ``STBD`` binary bundle."""
    items: list[dict[str, object]] = []
    chunks: list[bytes] = []
    offset = 0
    for entry in entries:
        if not entry.path:
            raise ValueError("Bundle entry 'path' must be a non-empty string.")
        if not _is_strict_int(entry.status) or not 100 <= entry.status <= 599:
            raise ValueError(f"Invalid HTTP status {entry.status!r} for bundle item {entry.path!r}.")
        body = bytes(entry.body)
        length = len(body)
        items.append(
            {
                "path": entry.path,
                "status": entry.status,
                "content_type": entry.content_type,
                "offset": offset,
                "length": length,
                "headers": {str(k): str(v) for k, v in entry.headers.items()},
            }
        )
        chunks.append(body)
        offset += length
        if offset > max_bytes:
            raise ValueError(f"Bundle payload exceeded max_bytes ({max_bytes}).")
    manifest = json.dumps({"version": BUNDLE_VERSION, "items": items}, separators=(",", ":")).encode("utf-8")
    total = _HEADER_STRUCT.size + len(manifest) + offset
    if total > max_bytes:
        raise ValueError(f"Bundle exceeded max_bytes ({max_bytes}).")
    return _HEADER_STRUCT.pack(BUNDLE_MAGIC, len(manifest)) + manifest + b"".join(chunks)


def unpack_bundle(
    data: bytes,
    *,
    max_bytes: int = DEFAULT_MAX_BUNDLE_BYTES,
    max_items: int = MAX_BUNDLE_PATHS,
) -> list[BundleEntry]:
    """Decode and strictly validate an ``STBD`` binary bundle."""
    raw = bytes(data)
    if len(raw) < _HEADER_STRUCT.size:
        raise ValueError("Bundle is truncated before header.")
    magic, header_len = _HEADER_STRUCT.unpack_from(raw, 0)
    if magic != BUNDLE_MAGIC:
        raise ValueError("Invalid bundle magic header.")
    payload_start = _HEADER_STRUCT.size + header_len
    if payload_start > len(raw):
        raise ValueError("Bundle header length exceeds buffer size.")
    try:
        decoded = json.loads(raw[_HEADER_STRUCT.size : payload_start].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("Bundle header is not valid UTF-8 JSON.") from exc
    if not isinstance(decoded, dict):
        raise ValueError("Bundle manifest must be a JSON object.")
    manifest = cast("dict[str, object]", decoded)
    version = manifest.get("version")
    if not _is_strict_int(version) or version != BUNDLE_VERSION:
        raise ValueError(f"Unsupported bundle version: {version!r}.")
    raw_items = manifest.get("items")
    if not isinstance(raw_items, list):
        raise ValueError("Bundle manifest 'items' must be a list.")
    item_list = cast("list[object]", raw_items)
    if len(item_list) > max_items:
        raise ValueError(f"Bundle item count exceeded max_items ({max_items}).")
    payload_len = len(raw) - payload_start
    expected_offset = 0
    total_decoded = 0
    out: list[BundleEntry] = []
    for candidate in item_list:
        if not isinstance(candidate, dict):
            raise ValueError("Bundle item must be a JSON object.")
        raw_item = cast("dict[str, object]", candidate)
        path = raw_item.get("path")
        status = raw_item.get("status")
        content_type = raw_item.get("content_type")
        offset = raw_item.get("offset")
        length = raw_item.get("length")
        raw_headers = raw_item.get("headers", {})
        if not isinstance(path, str) or not path:
            raise ValueError("Bundle item 'path' must be a non-empty string.")
        if not _is_strict_int(status) or not 100 <= cast("int", status) <= 599:
            raise ValueError(f"Invalid bundle item status: {status!r}.")
        if not isinstance(content_type, str):
            raise ValueError("Bundle item 'content_type' must be a string.")
        if not _is_strict_int(offset) or cast("int", offset) < 0:
            raise ValueError("Bundle item 'offset' must be a non-negative integer.")
        if not _is_strict_int(length) or cast("int", length) < 0:
            raise ValueError("Bundle item 'length' must be a non-negative integer.")
        item_offset = cast("int", offset)
        item_length = cast("int", length)
        if item_offset != expected_offset:
            raise ValueError("Bundle items must be sequential and non-overlapping.")
        if item_offset + item_length > payload_len:
            raise ValueError("Bundle item byte range exceeds payload length.")
        total_decoded += item_length
        if total_decoded > max_bytes:
            raise ValueError(f"Bundle decoded bytes exceeded max_bytes ({max_bytes}).")
        if not isinstance(raw_headers, dict):
            raise ValueError("Bundle item 'headers' must map strings to strings.")
        headers = cast("dict[object, object]", raw_headers)
        clean_headers: dict[str, str] = {}
        for k, v in headers.items():
            if not isinstance(k, str) or not isinstance(v, str):
                raise ValueError("Bundle item 'headers' must map strings to strings.")
            clean_headers[k] = v
        start = payload_start + item_offset
        expected_offset = item_offset + item_length
        out.append(
            BundleEntry(
                path=path,
                status=cast("int", status),
                content_type=content_type,
                body=raw[start : start + item_length],
                headers=clean_headers,
            )
        )
    return out
