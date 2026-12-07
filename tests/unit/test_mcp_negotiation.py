"""Version negotiation: prefer 2026-07-28 (stateless, `server/discover`), accept an older server.

Three real HTTP servers, each speaking one of the shapes a client meets: a 2026-07-28 server that answers discover, a
2025-era server that does not know discover (-32601), and a server that refuses 2026-07-28 and lists an older version
(-32022 with `data.supported`). The recorded requests show what the client actually put on the wire.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from strata_python import mcp


def _serve(mode: str) -> tuple[ThreadingHTTPServer, list[dict[str, Any]]]:
    recorded: list[dict[str, Any]] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send(self, obj: dict[str, Any]) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or "0")).decode("utf-8"))
            # Each recorded body carries the request's lowercased headers, so a test can check the SEP-2243 routing headers.
            recorded.append({**body, "_headers": {k.lower(): v for k, v in self.headers.items()}})
            req_id = body.get("id")
            if req_id is None:  # notifications/initialized
                self.send_response(202)
                self.end_headers()
                return
            method, params = body.get("method"), body.get("params") or {}
            if method == "server/discover":
                if mode in ("stateless", "older_discover"):
                    self._send(
                        mcp.rpc_ok(
                            req_id,
                            {
                                "resultType": "complete",
                                "supportedVersions": (
                                    ["2025-11-25"] if mode == "older_discover" else ["2026-07-28", "2025-11-25"]
                                ),
                                "capabilities": {"tools": {"listChanged": False}},
                                "_meta": {mcp.META_SERVER_INFO: {"name": "fake", "version": "1"}},
                            },
                        )
                    )
                elif mode == "http400":
                    # The shape the suite's tools_call server uses: refuses the 2026 header with an HTTP 400.
                    self.send_response(400)
                    raw = json.dumps(mcp.rpc_err(req_id, -32000, "Bad Request: Unsupported protocol version")).encode()
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                elif mode == "refuses":
                    self._send(
                        mcp.rpc_err(
                            req_id,
                            mcp.JSONRPC_UNSUPPORTED_PROTOCOL_VERSION,
                            "Unsupported protocol version",
                            data={"supported": ["2025-03-26"], "requested": "2026-07-28"},
                        )
                    )
                else:
                    self._send(mcp.rpc_err(req_id, mcp.JSONRPC_METHOD_NOT_FOUND, "Method not found"))
                return
            if method == "initialize":
                # An older server answers with the version the client proposed when it is one it speaks.
                asked = params.get("protocolVersion")
                ver = asked if asked in ("2025-11-25", "2025-03-26") else "2025-11-25"
                self._send(
                    mcp.rpc_ok(
                        req_id,
                        {
                            "protocolVersion": ver,
                            "capabilities": {"tools": {"listChanged": False}},
                            "serverInfo": {"name": "fake", "version": "1"},
                        },
                    )
                )
                return
            if method == "tools/call":
                self._send(mcp.rpc_ok(req_id, {"content": [{"type": "text", "text": "ok"}]}))
                return
            self._send(mcp.rpc_err(req_id, mcp.JSONRPC_METHOD_NOT_FOUND, f"no method {method}"))

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, recorded


def _run(mode: str) -> tuple[mcp.McpHttpClient, list[dict[str, Any]], dict[str, Any]]:
    server, recorded = _serve(mode)
    try:
        client = mcp.McpHttpClient(f"http://127.0.0.1:{server.server_address[1]}/mcp", timeout=5.0)
        client.initialize()
        result = client.call_tool("anything", {})
    finally:
        server.shutdown()
    return client, recorded, result


def test_a_2026_server_is_negotiated_stateless_with_no_handshake_and_meta_on_each_request() -> None:
    client, recorded, result = _run("stateless")
    assert [r["method"] for r in recorded] == ["server/discover", "tools/call"]  # no initialize, no initialized
    assert client.protocol_version == "2026-07-28"
    assert client.server_info == {"name": "fake", "version": "1"}
    assert result["content"] == [{"type": "text", "text": "ok"}]
    meta = recorded[1]["params"]["_meta"]
    assert meta[mcp.META_PROTOCOL_VERSION] == "2026-07-28"
    assert meta[mcp.META_CLIENT_INFO]["name"] == "strata-python"
    assert mcp.TASKS_EXTENSION in meta[mcp.META_CLIENT_CAPABILITIES]["extensions"]


def test_a_server_without_discover_gets_the_initialize_handshake_proposing_2025_11_25() -> None:
    client, recorded, result = _run("legacy")
    assert [r["method"] for r in recorded] == [
        "server/discover",
        "initialize",
        "notifications/initialized",
        "tools/call",
    ]
    assert recorded[1]["params"]["protocolVersion"] == "2025-11-25"
    assert client.protocol_version == "2025-11-25"
    assert "_meta" not in recorded[3]["params"]  # the older protocol carries no per-request meta
    assert result["content"] == [{"type": "text", "text": "ok"}]


def test_a_server_that_refuses_2026_proposes_the_older_version_it_lists() -> None:
    client, recorded, _ = _run("refuses")
    assert recorded[1]["method"] == "initialize"
    assert recorded[1]["params"]["protocolVersion"] == "2025-03-26"
    assert client.protocol_version == "2025-03-26"


def test_our_own_server_is_negotiated_stateless_end_to_end(live_app: Any) -> None:
    # The reusable server answers server/discover and runs a tool for a stateless client with no handshake.
    from fastapi import FastAPI

    srv = mcp.McpServer(name="neg-srv", version="2")
    srv.register_tool(
        "echo",
        "Echo back text.",
        {"type": "object", "properties": {"text": {"type": "string"}}},
        lambda args: mcp.tool_ok(f"echo:{args.get('text', '')}"),
        task_support="forbidden",
    )
    app = FastAPI()
    srv.mount(app)
    with live_app(app) as base:
        client = mcp.McpHttpClient(f"{base}/mcp", timeout=5.0)
        client.initialize()
        res = client.call_tool("echo", {"text": "hi"})
    assert client.protocol_version == "2026-07-28"
    assert client.server_info == {"name": "neg-srv", "version": "2"}
    assert res["content"] == [{"type": "text", "text": "echo:hi"}]


def test_a_400_on_discover_falls_back_to_the_handshake_not_an_error() -> None:
    client, recorded, result = _run("http400")
    assert [r["method"] for r in recorded][:2] == ["server/discover", "initialize"]
    assert client.protocol_version == "2025-11-25"
    assert result["content"] == [{"type": "text", "text": "ok"}]


def test_stateless_requests_carry_the_sep_2243_routing_headers() -> None:
    _, recorded, _ = _run("stateless")
    assert recorded[0]["_headers"]["mcp-method"] == "server/discover"
    assert recorded[1]["_headers"]["mcp-method"] == "tools/call"
    assert recorded[1]["_headers"]["mcp-name"] == "anything"
    assert recorded[1]["_headers"]["mcp-protocol-version"] == "2026-07-28"


def test_older_protocols_send_no_sep_2243_headers() -> None:
    _, recorded, _ = _run("legacy")
    assert "mcp-method" not in recorded[3]["_headers"]
    assert recorded[3]["_headers"]["mcp-protocol-version"] == "2025-11-25"


def test_discover_listing_only_older_versions_falls_back_with_no_2026_metadata_or_header() -> None:
    client, recorded, result = _run("older_discover")
    assert [r["method"] for r in recorded] == [
        "server/discover",
        "initialize",
        "notifications/initialized",
        "tools/call",
    ]
    assert "_meta" not in recorded[1]["params"]  # the handshake carries no 2026 per-request meta
    assert "mcp-protocol-version" not in recorded[1]["_headers"]  # ...and no 2026 header
    assert "_meta" not in recorded[3]["params"]  # the older protocol's later calls stay plain
    assert client.protocol_version == "2025-11-25"
    assert result["content"] == [{"type": "text", "text": "ok"}]
