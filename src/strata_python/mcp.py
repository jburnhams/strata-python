"""Shared Streamable HTTP Model Context Protocol (MCP) client and FastAPI server helpers.

Implements the MCP Streamable HTTP transport (`2026-07-28`, backward-compatible with `2025-11-25` and
`2025-03-26`) including the **`io.modelcontextprotocol/tasks`** extension for long-running operations
(`tools/call` task augmentation -> `CreateTaskResult`, `tasks/get`, `tasks/result`, `tasks/list`,
`tasks/cancel`, and tool-level `execution.taskSupport`: `"optional" | "required" | "forbidden"`).

Design conventions (per `prompts/agent-design/`):
- Tool results return a single `TextContent` block (`tool_ok` / `tool_err`), never `structuredContent`
  or `resource_link`, with actionable `isError: true` recovery messages on domain/parameter failures.
- Server endpoints enforce a localhost `Origin` allowlist (`403`) and `Content-Type: application/json`
  (`415`) per the MCP Streamable HTTP DNS-rebinding / CSRF security requirements.
"""

from __future__ import annotations

import http.client
import inspect
import json
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal, cast
from urllib.parse import urlparse

from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ValidationError
from starlette.concurrency import run_in_threadpool

from strata_python.mcp_auth import McpAuthError, OAuthClient

MCP_PROTOCOL_VERSION = "2026-07-28"
SUPPORTED_PROTOCOL_VERSIONS = ("2026-07-28", "2025-11-25", "2025-03-26")
# Proposed to a server that speaks neither 2026-07-28 nor anything better: the newest version before it (2025-11-25).
LEGACY_PROTOCOL_VERSION = "2025-11-25"
TASKS_EXTENSION = "io.modelcontextprotocol/tasks"
# 2026-07-28 moves protocol version, client info and capabilities into each request's `_meta`, and the server's
# identity into each result's `_meta`.
META_PROTOCOL_VERSION = "io.modelcontextprotocol/protocolVersion"
META_CLIENT_INFO = "io.modelcontextprotocol/clientInfo"
META_CLIENT_CAPABILITIES = "io.modelcontextprotocol/clientCapabilities"
META_SERVER_INFO = "io.modelcontextprotocol/serverInfo"
JSONRPC_METHOD_NOT_FOUND = -32601
JSONRPC_UNSUPPORTED_PROTOCOL_VERSION = -32022
TASK_TERMINAL_STATUSES = frozenset({"completed", "failed", "cancelled"})
MAX_MCP_DESCRIPTION_CHARS = 4096
DEFAULT_TASK_TTL_MS = 600_000
DEFAULT_POLL_INTERVAL_MS = 1000
_ALLOWED_ORIGIN_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})

TaskSupport = Literal["forbidden", "optional", "required"]
TaskStatus = Literal["working", "input_required", "completed", "failed", "cancelled"]


def _as_dict(value: Any) -> dict[str, Any] | None:
    return cast(dict[str, Any], value) if isinstance(value, dict) else None


def _as_list(value: Any) -> list[Any] | None:
    return cast(list[Any], value) if isinstance(value, list) else None


def _read_error_body(exc: urllib.error.HTTPError) -> str:
    """The first 300 characters of an error response body. A body that cannot be read becomes part of the message,
    not an exception: the caller is inside the McpError boundary and must stay there."""
    try:
        return exc.read().decode("utf-8", errors="replace")[:300]
    except (OSError, http.client.HTTPException) as read_exc:
        return f"(error body unreadable: {read_exc})"


class McpError(RuntimeError):
    """Raised when an MCP transport or JSON-RPC protocol error occurs."""


class McpSignInError(McpError):
    """Signing in for the MCP client failed. Discovery must not treat it as "older server" and fall back."""


class McpRpcError(McpError):
    """A JSON-RPC error the server answered with, carrying its `code` and `data` so a caller can act on them."""

    def __init__(self, message: str, *, code: int | None, data: Any = None) -> None:
        super().__init__(message)
        self.code = code
        self.data = data


@dataclass(frozen=True)
class McpToolInfo:
    """Normalized metadata for a tool advertised by an MCP server."""

    name: str
    description: str
    input_schema: dict[str, Any] = field(default_factory=lambda: {"type": "object", "properties": {}})
    task_support: TaskSupport = "forbidden"
    annotations: dict[str, Any] | None = None

    def to_wire(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "name": self.name,
            "description": self.description[:MAX_MCP_DESCRIPTION_CHARS],
            "inputSchema": self.input_schema,
        }
        if self.task_support != "forbidden":
            out["execution"] = {"taskSupport": self.task_support}
        if self.annotations:
            out["annotations"] = dict(self.annotations)
        return out

    @classmethod
    def from_wire(cls, raw: dict[str, Any]) -> McpToolInfo:
        name = str(raw.get("name") or "").strip()
        if not name:
            raise McpError("MCP tool entry is missing 'name'.")
        desc = str(raw.get("description") or "").strip()
        if len(desc) > MAX_MCP_DESCRIPTION_CHARS:
            desc = desc[: MAX_MCP_DESCRIPTION_CHARS - 1] + "…"
        schema = _as_dict(raw.get("inputSchema"))
        input_schema: dict[str, Any] = dict(schema) if schema is not None else {"type": "object", "properties": {}}
        execution = _as_dict(raw.get("execution"))
        ts_raw = execution.get("taskSupport") if execution is not None else None
        task_support: TaskSupport = ts_raw if ts_raw in ("forbidden", "optional", "required") else "forbidden"
        ann = _as_dict(raw.get("annotations"))
        return cls(
            name=name,
            description=desc,
            input_schema=input_schema,
            task_support=task_support,
            annotations=dict(ann) if ann is not None else None,
        )


@dataclass(frozen=True)
class McpTask:
    """Durable handle for a long-running MCP Task (`io.modelcontextprotocol/tasks` / `2025-11-25`)."""

    task_id: str
    status: TaskStatus
    created_at: str | None = None
    last_updated_at: str | None = None
    ttl: int | None = None
    poll_interval: int | None = None
    status_message: str | None = None
    result: dict[str, Any] | None = None
    input_requests: dict[str, Any] | list[dict[str, Any]] | None = None

    def to_wire(self, *, include_result: bool = True) -> dict[str, Any]:
        out: dict[str, Any] = {"taskId": self.task_id, "status": self.status}
        if self.created_at is not None:
            out["createdAt"] = self.created_at
        if self.last_updated_at is not None:
            out["lastUpdatedAt"] = self.last_updated_at
        if self.ttl is not None:
            out["ttl"] = self.ttl
        if self.poll_interval is not None:
            out["pollInterval"] = self.poll_interval
        if self.status_message is not None:
            out["statusMessage"] = self.status_message
        if self.input_requests is not None:
            out["inputRequests"] = self.input_requests
        if include_result and self.result is not None:
            out["result"] = self.result
        return out

    @classmethod
    def from_wire(cls, raw: dict[str, Any]) -> McpTask:
        # Handle both bare Task object (tasks/get) and CreateTaskResult wrapper ({"task": {...}}).
        nested = _as_dict(raw.get("task"))
        obj: dict[str, Any] = nested if nested is not None else raw
        task_id = str(obj.get("taskId") or "").strip()
        status_raw = str(obj.get("status") or "").strip()
        if not task_id or status_raw not in ("working", "input_required", "completed", "failed", "cancelled"):
            raise McpError(f"Malformed MCP task payload: {raw!r}")
        poll_raw = obj.get("pollInterval", obj.get("pollIntervalMs"))
        ttl_raw = obj.get("ttl")
        res_raw = _as_dict(obj.get("result"))
        raw_reqs_dict = _as_dict(obj.get("inputRequests"))
        raw_reqs_list = _as_list(obj.get("inputRequests"))
        input_reqs: dict[str, Any] | list[dict[str, Any]] | None
        if raw_reqs_dict is not None:
            input_reqs = dict(raw_reqs_dict)
        elif raw_reqs_list is not None:
            input_reqs = [dict(d) for item in raw_reqs_list if (d := _as_dict(item)) is not None]
        else:
            input_reqs = None
        return cls(
            task_id=task_id,
            status=status_raw,
            created_at=str(obj["createdAt"]) if obj.get("createdAt") is not None else None,
            last_updated_at=str(obj["lastUpdatedAt"]) if obj.get("lastUpdatedAt") is not None else None,
            ttl=int(ttl_raw) if isinstance(ttl_raw, (int, float)) else None,
            poll_interval=int(poll_raw) if isinstance(poll_raw, (int, float)) else None,
            status_message=str(obj["statusMessage"]) if obj.get("statusMessage") is not None else None,
            result=dict(res_raw) if res_raw is not None else None,
            input_requests=input_reqs,
        )


def tool_ok(text: str) -> dict[str, Any]:
    """Build a single-TextContent-block MCP tool success payload."""
    return {"content": [{"type": "text", "text": text}], "isError": False}


def tool_err(text: str) -> dict[str, Any]:
    """Build an actionable single-TextContent-block MCP tool error payload."""
    return {"content": [{"type": "text", "text": text}], "isError": True}


def rpc_ok(req_id: Any, result: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def rpc_err(req_id: Any, code: int, message: str, *, data: dict[str, Any] | None = None) -> dict[str, Any]:
    err: dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        err["data"] = data
    return {"jsonrpc": "2.0", "id": req_id, "error": err}


def origin_allowed(origin: str | None, *, extra_hosts: tuple[str, ...] = ()) -> bool:
    """Validate browser Origin against local loopback hosts per MCP Streamable HTTP security requirements."""
    if not origin:
        return True
    parsed = urlparse(origin.strip())
    allowed = _ALLOWED_ORIGIN_HOSTS | frozenset(extra_hosts)
    return parsed.scheme in ("http", "https") and parsed.hostname in allowed


def is_json_content_type(content_type: str | None) -> bool:
    media = (content_type or "").split(";", 1)[0].strip().lower()
    return media == "application/json"


def _is_task_result(res: dict[str, Any]) -> bool:
    """True for both 2026-07-28 flat (`resultType == 'task'`) and 2025-11-25 wrapped (`{'task': {...}}`) task results."""
    return res.get("resultType") == "task" or isinstance(res.get("task"), dict)


def input_requests_of(res: dict[str, Any]) -> list[dict[str, Any]] | None:
    """The requests of a 2026-07-28 input-required result (`resultType == 'input_required'`), else None.

    A keyed (dict) `inputRequests` becomes a list with each key added as `key`, so callers see one shape.
    """
    if res.get("resultType") != "input_required":
        return None
    raw: Any = res.get("inputRequests")
    if isinstance(raw, dict):
        keyed = cast(dict[str, Any], raw)
        return [{"key": str(k), **(_as_dict(v) or {})} for k, v in keyed.items()]
    return [item for item in (_as_dict(x) for x in (_as_list(raw) or [])) if item is not None]


def input_cancelled_result(requests: list[dict[str, Any]]) -> dict[str, Any]:
    """The tool result for input nobody answered: an error saying the call may have done part of its work.

    The request is cancelled, never shown to the model or waited on, so an unattended run cannot hang on it.
    The call may have run partly before the server asked, so the result says not to treat it as finished.
    `inputCancelled` lets the caller tell this case apart from an ordinary error.
    """
    keys = ", ".join(str(r.get("key", "?")) for r in requests) or "none"
    text = (
        f"The MCP server asked for input ({keys}), which no one answered, so the request was cancelled. "
        "The call may have done part of its work; do not assume it finished."
    )
    return {**tool_err(text), "inputCancelled": True}


def _read_sse_response(resp: Any, req_id: int) -> dict[str, Any]:
    """Incrementally read a text/event-stream response until the matching JSON-RPC id arrives."""
    event_data: list[str] = []
    while True:
        raw_line = resp.readline()
        if not raw_line:
            break
        line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
        if line.startswith("data:"):
            event_data.append(line[5:].lstrip())
            continue
        if line == "" and event_data:
            chunk = "\n".join(event_data).strip()
            event_data.clear()
            if not chunk or chunk == "[DONE]":
                continue
            try:
                raw_parsed = json.loads(chunk)
            except json.JSONDecodeError as exc:
                raise McpError(f"Invalid JSON in MCP SSE event: {exc}") from exc
            parsed = _as_dict(raw_parsed)
            if parsed is not None and parsed.get("id") == req_id:
                return parsed
    if event_data:
        chunk = "\n".join(event_data).strip()
        if chunk and chunk != "[DONE]":
            try:
                raw_parsed = json.loads(chunk)
            except json.JSONDecodeError as exc:
                raise McpError(f"Invalid JSON in MCP SSE event: {exc}") from exc
            parsed = _as_dict(raw_parsed)
            if parsed is not None and parsed.get("id") == req_id:
                return parsed
    raise McpError(f"MCP SSE stream ended without a JSON-RPC response matching id={req_id}.")


class McpHttpClient:
    """Stdlib-only Streamable HTTP MCP client supporting `2026-07-28`, `2025-11-25`, and `2025-03-26` + Tasks."""

    def __init__(
        self,
        url: str,
        *,
        timeout: float = 30.0,
        headers: dict[str, str] | None = None,
        client_name: str = "strata-python",
        client_version: str = "0.3",
        auth: OAuthClient | None = None,
    ) -> None:
        if not url.startswith(("http://", "https://")):
            raise McpError(f"Unsupported MCP URL scheme (expected http:// or https://): {url!r}")
        self.url = url
        self.timeout = float(timeout)
        self.headers = dict(headers or {})
        # OAuth sign-in (mcp_auth): the bearer is added per request, and a 401 triggers one re-sign-in and retry.
        self.auth = auth
        self.client_name = client_name
        self.client_version = client_version
        self.session_id: str | None = None
        self.protocol_version: str | None = None
        self.server_capabilities: dict[str, Any] = {}
        self.server_info: dict[str, Any] = {}
        self._initialized = False
        # True once negotiated to 2026-07-28: no handshake, and every request carries its version in `_meta`.
        self._stateless = False
        self._tools_listed = False
        self._next_id = 1
        self._tools_cache: dict[str, McpToolInfo] = {}

    @property
    def supports_tasks(self) -> bool:
        """True if the server advertised either `io.modelcontextprotocol/tasks` or `2025-11-25` `tasks`."""
        exts = self.server_capabilities.get("extensions")
        if isinstance(exts, dict) and TASKS_EXTENSION in exts:
            return True
        tasks_cap = self.server_capabilities.get("tasks")
        return isinstance(tasks_cap, dict)

    def _build_headers(self, extra: dict[str, str] | None = None, *, token: str | None = None) -> dict[str, str]:
        hdrs = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            **self.headers,
        }
        if self.session_id:
            hdrs["Mcp-Session-Id"] = self.session_id
        if self.protocol_version:
            hdrs["MCP-Protocol-Version"] = self.protocol_version
        if self.auth is not None and token is None:
            # Only a token already in hand goes out. Otherwise the request is sent bare: the 401 that comes back carries
            # the WWW-Authenticate challenge (resource metadata and scope), and the sign-in is made from that challenge.
            try:
                token = self.auth.peek_access_token()
            except McpAuthError as exc:
                # Callers catch McpError for every failure of this client, so a failed sign-in must arrive as one too.
                raise McpSignInError(f"MCP sign-in failed: {exc}") from exc
        if token is not None:
            hdrs["Authorization"] = f"Bearer {token}"
        if extra:
            hdrs.update(extra)
        return hdrs

    def _notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        payload: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            payload["params"] = params
        # A notification has no 401 retry, so a token that is expired or about to be is renewed here instead of going
        # out missing. That is the one request that cannot be recovered after the fact.
        token: str | None = None
        if self.auth is not None:
            try:
                token = self.auth.renew_access_token()
            except McpAuthError as exc:
                raise McpSignInError(f"MCP sign-in failed: {exc}") from exc
        req = urllib.request.Request(  # noqa: S310 - scheme validated in __init__
            self.url,
            data=json.dumps(payload).encode("utf-8"),
            headers=self._build_headers(token=token),
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:  # noqa: S310
                sid = resp.headers.get("Mcp-Session-Id")
                if sid:
                    self.session_id = sid
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError) as exc:
            raise McpError(f"MCP notification {method!r} failed: {exc}") from exc

    def _post_once(self, method: str, req_id: int, payload: dict[str, Any], extra: dict[str, str]) -> Any:
        """One POST. A 401 with an OAuth client signs in again and retries once; a second 401 is the server refusing us."""
        # The token the sign-in just produced, if any: the retry sends it as is, since a token that is fresh but close to
        # expiry would be refused by peek_access_token and the retry would go out with no token at all.
        retry_token: str | None = None
        for attempt in (1, 2):
            req = urllib.request.Request(  # noqa: S310 - scheme validated in __init__
                self.url,
                data=json.dumps(payload).encode("utf-8"),
                headers=self._build_headers(extra, token=retry_token),
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:  # noqa: S310
                    sid = resp.headers.get("Mcp-Session-Id")
                    if sid:
                        self.session_id = sid
                    ctype = (resp.headers.get("Content-Type") or "").lower()
                    if "text/event-stream" in ctype:
                        return _read_sse_response(resp, req_id)
                    raw = resp.read().decode("utf-8", errors="replace")
                    try:
                        return json.loads(raw)
                    except json.JSONDecodeError as exc:
                        raise McpError(f"Invalid JSON from MCP server on {method!r}: {exc}") from exc
            except urllib.error.HTTPError as exc:
                challenge = exc.headers.get("WWW-Authenticate")
                # A 401 is recovered from its headers alone. The body is read only for the error message, or for a 403
                # whose challenge does not name the scope: a slow or broken body must not stop the recovery.
                if self.auth is not None and attempt == 1 and exc.code == 401:
                    try:
                        retry_token = self.auth.handle_unauthorized(challenge)
                    except McpAuthError as auth_exc:
                        raise McpSignInError(f"MCP sign-in failed on {method!r}: {auth_exc}") from auth_exc
                    continue
                body = _read_error_body(exc)
                # 403 insufficient_scope is a token with too little scope: a sign-in asks for the scope the challenge
                # names (step-up, RFC 6750 section 3.1).
                scope_refused = exc.code == 403 and (
                    "insufficient_scope" in (challenge or "") or "insufficient_scope" in body
                )
                if self.auth is not None and attempt == 1 and scope_refused:
                    try:
                        retry_token = self.auth.handle_unauthorized(challenge, insufficient_scope=True)
                    except McpAuthError as auth_exc:
                        raise McpSignInError(f"MCP sign-in failed on {method!r}: {auth_exc}") from auth_exc
                    continue
                raise McpError(f"MCP HTTP {exc.code} on {method!r}: {body}") from exc
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                raise McpError(f"MCP transport error on {method!r}: {exc}") from exc
        raise McpError(f"MCP {method!r} still unauthorized after signing in again.")

    def _rpc(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        req_id = self._next_id
        self._next_id += 1
        if self._stateless:
            params = {
                **(params or {}),
                "_meta": {**self._request_meta(), **(_as_dict((params or {}).get("_meta")) or {})},
            }
        payload: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if params is not None:
            payload["params"] = params
        # SEP-2243 (2026-07-28): routing headers mirror the body. `Mcp-Method` is on every request, and `Mcp-Name` on
        # tools/call, whose body names the tool. Older protocols do not define them, so they are sent only when stateless.
        extra: dict[str, str] = {}
        if self._stateless:
            extra["Mcp-Method"] = method
            tool_name = (params or {}).get("name")
            if method == "tools/call" and isinstance(tool_name, str):
                extra["Mcp-Name"] = tool_name
        envelope = self._post_once(method, req_id, payload, extra)

        env = _as_dict(envelope)
        if env is None:
            raise McpError(f"Unexpected MCP response type on {method!r}: {type(envelope).__name__}")
        if "error" in env and env["error"] is not None:
            err = _as_dict(env["error"])
            msg = err.get("message") if err is not None else str(env["error"])
            code = err.get("code") if err is not None else None
            data = err.get("data") if err is not None else None
            raise McpRpcError(f"MCP error ({code}) on {method!r}: {msg}", code=code, data=data)
        result = _as_dict(env.get("result"))
        if result is None:
            raise McpError(f"MCP response on {method!r} missing object 'result'.")
        return result

    def _request_meta(self) -> dict[str, Any]:
        """The per-request `_meta` a 2026-07-28 client sends: its version, identity and capabilities."""
        return {
            META_PROTOCOL_VERSION: MCP_PROTOCOL_VERSION,
            META_CLIENT_INFO: {"name": self.client_name, "version": self.client_version},
            META_CLIENT_CAPABILITIES: {
                "extensions": {TASKS_EXTENSION: {}},
                "tasks": {"requests": {"tools": {"call": {}}}},
            },
        }

    def _discover(self) -> tuple[list[str], dict[str, Any] | None]:
        """Ask `server/discover` which versions the server speaks (2026-07-28 MUSTs it).

        Returns the offered versions and the discover result when the server answered it, else `None`. A server
        that does not know the method (-32601) or refuses 2026-07-28 (-32022, which lists what it does speak) is
        not an error: the caller falls back to the `initialize` handshake. Any other failure falls back too, since
        a server that refuses discover may still speak an older protocol.
        """
        self.protocol_version = MCP_PROTOCOL_VERSION
        self._stateless = True
        try:
            res = self._rpc("server/discover", {})
        except McpRpcError as exc:
            self._stateless = False
            self.protocol_version = None
            if exc.code == JSONRPC_UNSUPPORTED_PROTOCOL_VERSION:
                listed: Any = (_as_dict(exc.data) or {}).get("supported")
                return _version_strings(listed), None
            return [], None
        except McpSignInError:
            raise  # a failed sign-in is not a protocol answer: falling back would just sign in again
        except McpError:
            # Any other failure (an HTTP 400 that refuses the 2026 version header, a transport error) also falls back:
            # a server that rejects discover may still speak an older protocol, and if it does not, the handshake fails.
            self._stateless = False
            self.protocol_version = None
            return [], None
        offered = _version_strings(res.get("supportedVersions"))
        if MCP_PROTOCOL_VERSION not in offered:
            # Discover answered, but with older versions only: fall back to the handshake without 2026 metadata or header.
            self._stateless = False
            self.protocol_version = None
        return offered, res

    def initialize(self) -> dict[str, Any]:
        """Negotiate the protocol version, preferring 2026-07-28 and accepting an older server.

        2026-07-28 has no handshake: `server/discover` says what the server speaks, and if that includes 2026-07-28
        every request carries its version in `_meta`. Otherwise (an older server, or one without discover) the
        client sends `initialize`, proposing the newest version it speaks that the server offered, else 2025-11-25,
        and adopts the version the server answers with.
        """
        offered, discovered = self._discover()
        if discovered is not None and MCP_PROTOCOL_VERSION in offered:
            caps = _as_dict(discovered.get("capabilities"))
            self.server_capabilities = dict(caps) if caps is not None else {}
            meta = _as_dict(discovered.get("_meta")) or {}
            info = _as_dict(meta.get(META_SERVER_INFO))
            self.server_info = dict(info) if info is not None else {}
            self._initialized = True
            return discovered
        proposal = next(
            (v for v in SUPPORTED_PROTOCOL_VERSIONS if v in offered and v != MCP_PROTOCOL_VERSION),
            LEGACY_PROTOCOL_VERSION,
        )
        result = self._rpc(
            "initialize",
            {
                "protocolVersion": proposal,
                "capabilities": {
                    "extensions": {TASKS_EXTENSION: {}},
                    "tasks": {"requests": {"tools": {"call": {}}}},
                },
                "clientInfo": {"name": self.client_name, "version": self.client_version},
            },
        )
        ver = result.get("protocolVersion")
        self.protocol_version = str(ver) if isinstance(ver, str) and ver else proposal
        caps = _as_dict(result.get("capabilities"))
        self.server_capabilities = dict(caps) if caps is not None else {}
        info = _as_dict(result.get("serverInfo"))
        self.server_info = dict(info) if info is not None else {}
        self._initialized = True
        self._notify("notifications/initialized")
        return result

    def ensure_initialized(self) -> None:
        if not self._initialized:
            self.initialize()

    def list_tools(self) -> list[McpToolInfo]:
        """List all tools advertised by the server (following cursor pagination)."""
        self.ensure_initialized()
        tools: list[McpToolInfo] = []
        cursor: str | None = None
        seen_cursors: set[str] = set()
        while True:
            params = {"cursor": cursor} if cursor else {}
            res = self._rpc("tools/list", params)
            raw_tools = _as_list(res.get("tools") if res.get("tools") is not None else [])
            if raw_tools is None:
                raise McpError("MCP tools/list 'tools' field is not a list.")
            for item in raw_tools:
                item_dict = _as_dict(item)
                if item_dict is not None:
                    info = McpToolInfo.from_wire(item_dict)
                    tools.append(info)
                    self._tools_cache[info.name] = info
            nxt = res.get("nextCursor")
            if not isinstance(nxt, str) or not nxt or nxt in seen_cursors:
                break
            seen_cursors.add(nxt)
            cursor = nxt
        self._tools_listed = True
        return tools

    def start_task(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        *,
        ttl_ms: int = DEFAULT_TASK_TTL_MS,
    ) -> McpTask:
        """Invoke a tool as a durable MCP Task, returning the initial `McpTask` handle immediately."""
        self.ensure_initialized()
        params: dict[str, Any] = {
            "name": name,
            "arguments": dict(arguments or {}),
            "task": {"ttl": int(ttl_ms)},
            "_meta": {TASKS_EXTENSION: {"ttl": int(ttl_ms)}},
        }
        res = self._rpc("tools/call", params)
        if not _is_task_result(res):
            raise McpError(f"Server did not return a task handle for task-augmented tools/call {name!r}.")
        return McpTask.from_wire(res)

    def get_task(self, task_id: str) -> McpTask:
        """Poll `tasks/get` for a task's current status (and final result when completed under `2026-07-28`)."""
        self.ensure_initialized()
        res = self._rpc("tasks/get", {"taskId": task_id})
        return McpTask.from_wire(res)

    def get_task_result(self, task_id: str) -> dict[str, Any]:
        """Retrieve a completed task's `CallToolResult` via `tasks/result`."""
        self.ensure_initialized()
        return self._rpc("tasks/result", {"taskId": task_id})

    def list_tasks(self, *, cursor: str | None = None) -> tuple[list[McpTask], str | None]:
        """List tasks known to the server via `tasks/list`."""
        self.ensure_initialized()
        res = self._rpc("tasks/list", {"cursor": cursor} if cursor else {})
        raw = _as_list(res.get("tasks") if res.get("tasks") is not None else []) or []
        tasks = [McpTask.from_wire(d) for item in raw if (d := _as_dict(item)) is not None]
        nxt = res.get("nextCursor")
        return tasks, nxt if isinstance(nxt, str) and nxt else None

    def update_task(
        self,
        task_id: str,
        input_responses: dict[str, Any],
    ) -> McpTask:
        """Supply keyed `inputResponses` to an `input_required` task via `tasks/update`."""
        self.ensure_initialized()
        nested = _as_dict(input_responses.get("inputResponses")) if len(input_responses) == 1 else None
        responses = dict(nested) if nested is not None else dict(input_responses)
        res = self._rpc("tasks/update", {"taskId": task_id, "inputResponses": responses})
        return McpTask.from_wire(res)

    def cancel_task(self, task_id: str) -> McpTask:
        """Request cooperative cancellation of a task via `tasks/cancel`."""
        self.ensure_initialized()
        res = self._rpc("tasks/cancel", {"taskId": task_id})
        return McpTask.from_wire(res)

    def wait_for_task(
        self,
        task: McpTask,
        *,
        max_wait_s: float | None = None,
        on_input_required: Callable[[McpTask], dict[str, Any] | None] | None = None,
    ) -> dict[str, Any]:
        """Poll `tasks/get` respecting `pollInterval` until terminal, returning the `CallToolResult`.

        When a task transitions to `input_required`, invokes `on_input_required(task)` and sends the reply
        via `tasks/update` if provided; otherwise immediately returns an actionable error surfacing the
        pending `inputRequests` instead of polling until timeout.
        """
        budget = max_wait_s if max_wait_s is not None else max(self.timeout, 300.0)
        deadline = time.monotonic() + max(float(budget), 0.0)
        current = task
        while current.status not in TASK_TERMINAL_STATUSES:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise McpError(f"MCP task {current.task_id!r} timed out after {budget:g}s (status={current.status!r}).")
            if current.status == "input_required":
                if on_input_required is not None:
                    reply = on_input_required(current)
                    if reply is not None:
                        current = self.update_task(current.task_id, reply)
                        continue
                reqs = json.dumps(current.input_requests or [])
                return tool_err(
                    f"MCP task {current.task_id!r} requires input (inputRequests={reqs}); respond via tasks/update."
                )
            interval_s = (current.poll_interval or DEFAULT_POLL_INTERVAL_MS) / 1000.0
            sleep_s = max(interval_s, 0.05)
            if sleep_s >= remaining:
                time.sleep(remaining)
                raise McpError(f"MCP task {current.task_id!r} timed out after {budget:g}s (status={current.status!r}).")
            time.sleep(sleep_s)
            current = self.get_task(current.task_id)

        if current.status == "completed":
            if current.result is not None:
                return current.result
            return self.get_task_result(current.task_id)
        if current.status == "cancelled":
            return tool_err(f"MCP task {current.task_id!r} was cancelled.")
        if current.result is not None and "content" in current.result:
            return current.result
        msg = current.status_message or f"MCP task {current.task_id!r} failed."
        return tool_err(msg)

    def call_tool(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        *,
        use_task: bool | None = None,
        task_ttl_ms: int = DEFAULT_TASK_TTL_MS,
        poll_until_done: bool = True,
        max_wait_s: float | None = None,
        on_input_required: Callable[[list[dict[str, Any]]], dict[str, Any] | None] | None = None,
    ) -> dict[str, Any]:
        """Call a tool on the server, automatically using MCP Tasks when supported and requested.

        If `use_task` is `None` (default), task augmentation is enabled automatically when the server
        advertises task support and the tool's `execution.taskSupport` is `"optional"` or `"required"`.

        When the server answers with input requests instead of a result, `on_input_required(requests)` may return
        answers, which reissue the call once with `inputResponses`. Returning `None` (or no callback at all) cancels
        the request: the result is an error marked `inputCancelled`, never a wait for a person. The caller decides
        whether a tool may be reissued at all (only idempotent or read-only tools, since the server may have acted).
        """
        self.ensure_initialized()
        if use_task is None and self.supports_tasks and name not in self._tools_cache and not self._tools_listed:
            self.list_tools()
        cached = self._tools_cache.get(name)
        should_use_task = (
            bool(use_task)
            if use_task is not None
            else (self.supports_tasks and cached is not None and cached.task_support in ("optional", "required"))
        )
        params: dict[str, Any] = {"name": name, "arguments": dict(arguments or {})}
        if should_use_task:
            params["task"] = {"ttl": int(task_ttl_ms)}
            params["_meta"] = {TASKS_EXTENSION: {"ttl": int(task_ttl_ms)}}

        res = self._rpc("tools/call", params)
        requests = input_requests_of(res)
        if requests is not None:
            answers = on_input_required(requests) if on_input_required is not None else None
            if answers is None:
                return input_cancelled_result(requests)
            # The spec (2026-07-28 MRTR, client requirement 2) says the retry MUST echo the server's requestState
            # exactly when the input-required result carries one, and MUST NOT include it otherwise.
            retry_params: dict[str, Any] = {**params, "inputResponses": answers}
            if "requestState" in res:
                retry_params["requestState"] = res["requestState"]
            res = self._rpc("tools/call", retry_params)
            # One reissue only: a second request for input is cancelled, not answered again.
            requests = input_requests_of(res)
            if requests is not None:
                return input_cancelled_result(requests)
        if _is_task_result(res):
            task = McpTask.from_wire(res)
            if not poll_until_done:
                return res
            return self.wait_for_task(task, max_wait_s=max_wait_s)
        return res


ToolHandler = Callable[[dict[str, Any]], dict[str, Any]]
TaskStarter = Callable[[dict[str, Any], int], McpTask]
TaskGetter = Callable[[str], McpTask | None]
TaskResultGetter = Callable[[str], dict[str, Any] | None]
TaskLister = Callable[[str | None], tuple[list[McpTask], str | None]]
TaskUpdater = Callable[[str, dict[str, Any]], McpTask | None]
TaskCanceller = Callable[[str], McpTask | None]


@dataclass
class _RegisteredTool:
    info: McpToolInfo
    handler: ToolHandler
    task_starter: TaskStarter | None = None


def _version_strings(value: Any) -> list[str]:
    """The protocol versions in a JSON list, ignoring anything that is not a string."""
    if not isinstance(value, list):
        return []
    return [v for v in cast(list[Any], value) if isinstance(v, str)]


def _format_result(result: dict[str, Any], *, protocol_version: str) -> dict[str, Any]:
    """Attach `resultType: 'complete'` for 2026-07-28 responses unless already discriminated (e.g. `resultType: 'task'`)."""
    if protocol_version == MCP_PROTOCOL_VERSION and "resultType" not in result:
        return {"resultType": "complete", **result}
    return result


class McpServer:
    """Reusable FastAPI Streamable HTTP MCP server (`2026-07-28` + `io.modelcontextprotocol/tasks`)."""

    def __init__(
        self,
        *,
        name: str,
        version: str,
        extra_origin_hosts: tuple[str, ...] = (),
    ) -> None:
        self.name = name
        self.version = version
        self.extra_origin_hosts = extra_origin_hosts
        self._tools: dict[str, _RegisteredTool] = {}
        self._get_task: TaskGetter | None = None
        self._get_task_result: TaskResultGetter | None = None
        self._list_tasks: TaskLister | None = None
        self._update_task: TaskUpdater | None = None
        self._cancel_task: TaskCanceller | None = None

    def register_tool(
        self,
        name: str,
        description: str,
        input_schema: dict[str, Any],
        handler: ToolHandler,
        *,
        task_support: TaskSupport = "forbidden",
        task_starter: TaskStarter | None = None,
        annotations: dict[str, Any] | None = None,
    ) -> None:
        info = McpToolInfo(
            name=name,
            description=description,
            input_schema=input_schema,
            task_support=task_support,
            annotations=annotations,
        )
        self._tools[name] = _RegisteredTool(info=info, handler=handler, task_starter=task_starter)

    def tool(
        self,
        name: str | None = None,
        *,
        description: str | None = None,
        input: type[BaseModel] | None = None,
        errors: tuple[type[BaseException], ...] = (ValueError,),
        annotations: dict[str, Any] | None = None,
    ) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        """Register a function as a synchronous tool, so an app writes the function and not the protocol. `input` is a
        pydantic model: its JSON schema is the tool's `inputSchema`, the arguments are validated into it (a bad one is
        an actionable `isError` sentence naming the field, never an exception), and the function is called with the
        model (no argument when there is no `input`). The function returns the text to answer (one `TextContent`
        block) or a ready `tool_ok`/`tool_err` dict; an exception in `errors` (a `ValueError` by default, the app's
        "refused" sentence) becomes `tool_err(str(e))`. The name is the function's and the description its docstring
        unless given. Returns the function unchanged, so it stays callable and testable on its own."""

        def register(fn: Callable[..., Any]) -> Callable[..., Any]:
            tool_name = name or getattr(fn, "__name__", "tool")
            text = description if description is not None else inspect.getdoc(fn)
            if not text:
                raise ValueError(f"tool {tool_name!r} needs a description or a docstring")
            schema: dict[str, Any] = {"type": "object", "properties": {}}
            if input is not None:
                schema = {k: v for k, v in input.model_json_schema().items() if k != "title"}

            def handler(args: dict[str, Any]) -> dict[str, Any]:
                try:
                    parsed = input.model_validate(args) if input is not None else None
                except ValidationError as e:
                    why = "; ".join(f"{'.'.join(map(str, x['loc'])) or 'arguments'}: {x['msg']}" for x in e.errors())
                    return tool_err(f"Invalid arguments ({why}). Fix them and call the tool again.")
                try:
                    out = fn() if parsed is None else fn(parsed)
                except errors as e:
                    return tool_err(str(e))
                return cast("dict[str, Any]", out) if isinstance(out, dict) else tool_ok(str(out))

            self.register_tool(tool_name, text, schema, handler, annotations=annotations)
            return fn

        return register

    def set_task_backend(
        self,
        *,
        get_task: TaskGetter,
        get_task_result: TaskResultGetter | None = None,
        list_tasks: TaskLister | None = None,
        update_task: TaskUpdater | None = None,
        cancel_task: TaskCanceller | None = None,
    ) -> None:
        """Wire durable task lookup/result/list/update/cancel callbacks for `io.modelcontextprotocol/tasks`."""
        self._get_task = get_task
        self._get_task_result = get_task_result
        self._list_tasks = list_tasks
        self._update_task = update_task
        self._cancel_task = cancel_task

    @property
    def has_tasks(self) -> bool:
        return self._get_task is not None and any(t.task_starter is not None for t in self._tools.values())

    def _capabilities(self) -> dict[str, Any]:
        caps: dict[str, Any] = {"tools": {"listChanged": False}}
        if self.has_tasks:
            caps["extensions"] = {TASKS_EXTENSION: {}}
            tasks_cap: dict[str, Any] = {"requests": {"tools": {"call": {}}}}
            if self._list_tasks is not None:
                tasks_cap["list"] = {}
            if self._cancel_task is not None:
                tasks_cap["cancel"] = {}
            caps["tasks"] = tasks_cap
        return caps

    def _wants_task(self, params: dict[str, Any]) -> tuple[bool, int]:
        raw_task = _as_dict(params.get("task"))
        if raw_task is not None:
            ttl = raw_task.get("ttl")
            return True, int(ttl) if isinstance(ttl, (int, float)) and ttl > 0 else DEFAULT_TASK_TTL_MS
        meta = _as_dict(params.get("_meta"))
        if meta is not None and TASKS_EXTENSION in meta:
            ext_val = _as_dict(meta[TASKS_EXTENSION])
            ttl = ext_val.get("ttl") if ext_val is not None else None
            return True, int(ttl) if isinstance(ttl, (int, float)) and ttl > 0 else DEFAULT_TASK_TTL_MS
        return False, DEFAULT_TASK_TTL_MS

    def _dispatch_tool_call(
        self, params: dict[str, Any], *, protocol_version: str = MCP_PROTOCOL_VERSION
    ) -> dict[str, Any]:
        name = str(params.get("name") or "").strip()
        reg = self._tools.get(name)
        if reg is None:
            known = ", ".join(self._tools)
            return tool_err(f"Unknown tool {name!r}. Available tools: {known}.")

        raw_args = params.get("arguments")
        if raw_args is None:
            args: dict[str, Any] = {}
        elif (args_dict := _as_dict(raw_args)) is not None:
            args = args_dict
        else:
            return tool_err("Tool arguments must be a JSON object.")

        wants_task, ttl_ms = self._wants_task(params)
        if wants_task:
            if reg.task_starter is not None and reg.info.task_support in ("optional", "required"):
                task = reg.task_starter(args, ttl_ms)
                wire = task.to_wire(include_result=False)
                # 2026-07-28 ext-tasks uses flat payload with resultType='task'; 2025-11-25 wraps under {'task': ...}.
                if protocol_version == "2025-11-25":
                    return {"task": wire}
                return {"resultType": "task", **wire}
            if reg.info.task_support == "forbidden":
                return tool_err(f"Tool {name!r} does not support task-augmented execution.")
        elif reg.info.task_support == "required":
            return tool_err(
                f"Tool {name!r} requires task-augmented execution (pass `task` or `_meta[{TASKS_EXTENSION!r}]`)."
            )

        return reg.handler(args)

    def mount(self, app: FastAPI, *, path: str = "/mcp") -> None:
        """Mount the Streamable HTTP MCP JSON-RPC 2.0 endpoint on `app`."""

        @app.post(path)
        async def post_mcp(request: Request) -> Response:
            origin = request.headers.get("origin")
            if not origin_allowed(origin, extra_hosts=self.extra_origin_hosts):
                return JSONResponse(
                    status_code=403,
                    content=rpc_err(None, -32000, f"Forbidden Origin: {origin!r}. Only localhost origins are allowed."),
                )

            if not is_json_content_type(request.headers.get("content-type")):
                return JSONResponse(
                    status_code=415,
                    content=rpc_err(None, -32700, "Unsupported Media Type: expected 'application/json'."),
                )

            raw = await request.body()
            try:
                raw_payload = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                return JSONResponse(status_code=400, content=rpc_err(None, -32700, f"Parse error: {exc}"))

            payload = _as_dict(raw_payload)
            if payload is None or payload.get("jsonrpc") != "2.0" or not isinstance(payload.get("method"), str):
                req_id = payload.get("id") if payload is not None else None
                return JSONResponse(
                    status_code=400,
                    content=rpc_err(req_id, -32600, "Invalid JSON-RPC 2.0 request object."),
                )

            method: str = payload["method"]
            req_id = payload.get("id")
            params = _as_dict(payload.get("params")) or {}

            if "id" not in payload or req_id is None:
                return Response(status_code=202)

            req_proto = (request.headers.get("mcp-protocol-version") or "").strip()
            if req_proto and req_proto not in SUPPORTED_PROTOCOL_VERSIONS:
                return JSONResponse(
                    status_code=400,
                    content=rpc_err(
                        req_id,
                        -32022,
                        f"Unsupported MCP-Protocol-Version {req_proto!r}. "
                        f"Supported versions: {', '.join(SUPPORTED_PROTOCOL_VERSIONS)}.",
                        data={"supported": list(SUPPORTED_PROTOCOL_VERSIONS)},
                    ),
                )
            proto = req_proto or MCP_PROTOCOL_VERSION

            if method == "initialize":
                client_ver = params.get("protocolVersion")
                ver = (
                    client_ver
                    if isinstance(client_ver, str) and client_ver in SUPPORTED_PROTOCOL_VERSIONS
                    else MCP_PROTOCOL_VERSION
                )
                return JSONResponse(
                    content=rpc_ok(
                        req_id,
                        _format_result(
                            {
                                "protocolVersion": ver,
                                "capabilities": self._capabilities(),
                                "serverInfo": {"name": self.name, "version": self.version},
                            },
                            protocol_version=ver,
                        ),
                    )
                )

            if method == "ping":
                return JSONResponse(content=rpc_ok(req_id, _format_result({}, protocol_version=proto)))

            if method == "server/discover":
                # 2026-07-28's up-front version selection: the versions this server speaks, its capabilities and its
                # identity in `_meta`. Any client can ask, whatever version it will speak afterwards.
                return JSONResponse(
                    content=rpc_ok(
                        req_id,
                        _format_result(
                            {
                                "supportedVersions": list(SUPPORTED_PROTOCOL_VERSIONS),
                                "capabilities": self._capabilities(),
                                "_meta": {META_SERVER_INFO: {"name": self.name, "version": self.version}},
                            },
                            protocol_version=MCP_PROTOCOL_VERSION,
                        ),
                    )
                )

            if method == "tools/list":
                return JSONResponse(
                    content=rpc_ok(
                        req_id,
                        _format_result(
                            {"tools": [t.info.to_wire() for t in self._tools.values()]},
                            protocol_version=proto,
                        ),
                    )
                )

            if method == "tools/call":
                name = params.get("name")
                if not isinstance(name, str) or not name.strip():
                    return JSONResponse(content=rpc_err(req_id, -32602, "tools/call requires string 'name'."))
                result = await run_in_threadpool(self._dispatch_tool_call, params, protocol_version=proto)
                return JSONResponse(content=rpc_ok(req_id, _format_result(result, protocol_version=proto)))

            if method == "tasks/get":
                if self._get_task is None:
                    return JSONResponse(
                        content=rpc_err(req_id, -32601, "Tasks extension is not enabled on this server.")
                    )
                task_id = params.get("taskId")
                if not isinstance(task_id, str) or not task_id.strip():
                    return JSONResponse(content=rpc_err(req_id, -32602, "tasks/get requires string 'taskId'."))
                task = await run_in_threadpool(self._get_task, task_id.strip())
                if task is None:
                    return JSONResponse(content=rpc_err(req_id, -32602, f"Unknown taskId: {task_id!r}"))
                return JSONResponse(
                    content=rpc_ok(req_id, _format_result(task.to_wire(include_result=True), protocol_version=proto))
                )

            if method == "tasks/result":
                if self._get_task is None:
                    return JSONResponse(
                        content=rpc_err(req_id, -32601, "Tasks extension is not enabled on this server.")
                    )
                task_id = params.get("taskId")
                if not isinstance(task_id, str) or not task_id.strip():
                    return JSONResponse(content=rpc_err(req_id, -32602, "tasks/result requires string 'taskId'."))
                tid = task_id.strip()
                if self._get_task_result is not None:
                    res = await run_in_threadpool(self._get_task_result, tid)
                else:
                    task = await run_in_threadpool(self._get_task, tid)
                    res = task.result if task is not None else None
                if res is None:
                    return JSONResponse(content=rpc_err(req_id, -32602, f"Result not available for taskId: {tid!r}"))
                return JSONResponse(content=rpc_ok(req_id, _format_result(res, protocol_version=proto)))

            if method == "tasks/list":
                if self._list_tasks is None:
                    return JSONResponse(content=rpc_err(req_id, -32601, "tasks/list is not enabled on this server."))
                cursor = params.get("cursor")
                cursor_str = cursor if isinstance(cursor, str) and cursor else None
                tasks, next_cursor = await run_in_threadpool(self._list_tasks, cursor_str)
                body: dict[str, Any] = {"tasks": [t.to_wire(include_result=False) for t in tasks]}
                if next_cursor:
                    body["nextCursor"] = next_cursor
                return JSONResponse(content=rpc_ok(req_id, _format_result(body, protocol_version=proto)))

            if method == "tasks/update":
                if self._update_task is None:
                    return JSONResponse(content=rpc_err(req_id, -32601, "tasks/update is not enabled on this server."))
                task_id = params.get("taskId")
                if not isinstance(task_id, str) or not task_id.strip():
                    return JSONResponse(content=rpc_err(req_id, -32602, "tasks/update requires string 'taskId'."))
                task = await run_in_threadpool(self._update_task, task_id.strip(), params)
                if task is None:
                    return JSONResponse(content=rpc_err(req_id, -32602, f"Unknown taskId: {task_id!r}"))
                return JSONResponse(
                    content=rpc_ok(req_id, _format_result(task.to_wire(include_result=True), protocol_version=proto))
                )

            if method == "tasks/cancel":
                if self._cancel_task is None:
                    return JSONResponse(content=rpc_err(req_id, -32601, "tasks/cancel is not enabled on this server."))
                task_id = params.get("taskId")
                if not isinstance(task_id, str) or not task_id.strip():
                    return JSONResponse(content=rpc_err(req_id, -32602, "tasks/cancel requires string 'taskId'."))
                task = await run_in_threadpool(self._cancel_task, task_id.strip())
                if task is None:
                    return JSONResponse(content=rpc_err(req_id, -32602, f"Unknown taskId: {task_id!r}"))
                return JSONResponse(
                    content=rpc_ok(req_id, _format_result(task.to_wire(include_result=False), protocol_version=proto))
                )

            return JSONResponse(content=rpc_err(req_id, -32601, f"Method not found: {method!r}"))
