"""MCP input requests on `tools/call`: cancelled by default, answered by a responder with one reissue.

A server that needs input returns `resultType: 'input_required'` instead of a result (2026-07-28). Nobody is watching
an unattended run, so the default is to cancel rather than wait (the call may have done part of its work, which the
error text says). A responder may answer; the call is then reissued once with `inputResponses`.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from strata_python import mcp


def _serve(always_ask: bool, request_state: str | None = None) -> tuple[ThreadingHTTPServer, list[dict[str, Any]]]:
    """A real local MCP server whose `ask` tool asks for input until it is given `inputResponses`.

    `always_ask` makes it ask even after an answer, to test the single reissue. `request_state` is returned with each
    input request, as the spec allows, so the client's echo on the retry can be checked. Every `tools/call` is recorded.
    """
    calls: list[dict[str, Any]] = []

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
            method, req_id, params = body.get("method"), body.get("id"), body.get("params") or {}
            if req_id is None:  # notifications/initialized
                self.send_response(202)
                self.end_headers()
                return
            if method == "initialize":
                self._send(
                    mcp.rpc_ok(
                        req_id,
                        {
                            "protocolVersion": mcp.MCP_PROTOCOL_VERSION,
                            "capabilities": {"tools": {}},
                            "serverInfo": {"name": "fake", "version": "1"},
                        },
                    )
                )
                return
            if method == "tools/call":
                calls.append(params)
                answered = "inputResponses" in params
                if answered and not always_ask:
                    result: dict[str, Any] = {"content": [{"type": "text", "text": "done"}]}
                else:
                    result = {
                        "resultType": "input_required",
                        "inputRequests": {"confirm": {"method": "elicitation/create", "message": "Sure?"}},
                    }
                    if request_state is not None:
                        result["requestState"] = request_state
                self._send(mcp.rpc_ok(req_id, result))
                return
            self._send(mcp.rpc_err(req_id, -32601, f"no method {method}"))

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, calls


def _client(server: ThreadingHTTPServer) -> mcp.McpHttpClient:
    return mcp.McpHttpClient(f"http://127.0.0.1:{server.server_address[1]}/mcp", timeout=5.0)


def test_unanswered_input_request_is_cancelled_and_never_reissued() -> None:
    server, calls = _serve(always_ask=False)
    try:
        res = _client(server).call_tool("ask", {"q": 1})
    finally:
        server.shutdown()
    assert res["isError"] is True
    assert res["inputCancelled"] is True
    text = res["content"][0]["text"]
    assert "confirm" in text
    assert "cancelled" in text
    assert "may have done part of its work" in text
    assert len(calls) == 1  # the request was cancelled, not answered, so the call ran once


def test_responder_answers_and_the_call_is_reissued_once_with_the_answers() -> None:
    server, calls = _serve(always_ask=False)
    seen: list[list[dict[str, Any]]] = []

    def responder(requests: list[dict[str, Any]]) -> dict[str, Any]:
        seen.append(requests)
        return {"confirm": {"action": "accept"}}

    try:
        res = _client(server).call_tool("ask", {"q": 1}, on_input_required=responder)
    finally:
        server.shutdown()
    assert res["content"] == [{"type": "text", "text": "done"}]
    assert "isError" not in res
    assert seen == [[{"key": "confirm", "method": "elicitation/create", "message": "Sure?"}]]
    assert len(calls) == 2
    assert calls[1]["inputResponses"] == {"confirm": {"action": "accept"}}
    assert "requestState" not in calls[1]  # the server sent none, so the retry must not carry one


def test_retry_echoes_the_servers_request_state_exactly() -> None:
    # 2026-07-28 MRTR, client requirement 2: echo the exact requestState when the input_required result has one.
    server, calls = _serve(always_ask=False, request_state="opaque-token-7")

    def responder(requests: list[dict[str, Any]]) -> dict[str, Any]:
        return {"confirm": {"action": "accept"}}

    try:
        res = _client(server).call_tool("ask", {"q": 1}, on_input_required=responder)
    finally:
        server.shutdown()
    assert res["content"] == [{"type": "text", "text": "done"}]
    assert len(calls) == 2
    assert calls[1]["requestState"] == "opaque-token-7"
    assert calls[1]["inputResponses"] == {"confirm": {"action": "accept"}}


def test_a_second_request_after_an_answer_is_cancelled_not_answered_again() -> None:
    server, calls = _serve(always_ask=True)
    answered: list[int] = []

    def responder(requests: list[dict[str, Any]]) -> dict[str, Any]:
        answered.append(1)
        return {"confirm": {"action": "accept"}}

    try:
        res = _client(server).call_tool("ask", {"q": 1}, on_input_required=responder)
    finally:
        server.shutdown()
    assert res["inputCancelled"] is True
    assert len(answered) == 1
    assert len(calls) == 2


def test_input_requests_of_reads_both_shapes_and_ignores_other_results() -> None:
    keyed = {"resultType": "input_required", "inputRequests": {"a": {"method": "x"}}}
    listed = {"resultType": "input_required", "inputRequests": [{"key": "b", "method": "y"}]}
    assert mcp.input_requests_of(keyed) == [{"key": "a", "method": "x"}]
    assert mcp.input_requests_of(listed) == [{"key": "b", "method": "y"}]
    assert mcp.input_requests_of({"resultType": "complete", "content": []}) is None
    assert mcp.input_requests_of({"content": []}) is None
