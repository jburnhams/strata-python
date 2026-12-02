"""Unit tests for `strata_python.mcp`: Streamable HTTP MCP 2026-07-28 + `io.modelcontextprotocol/tasks`."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from strata_python import mcp


def _make_server(*, with_tasks: bool = True) -> tuple[FastAPI, mcp.McpServer, dict[str, dict[str, Any]]]:
    app = FastAPI()
    srv = mcp.McpServer(name="test-srv", version="1.0")
    tasks: dict[str, dict[str, Any]] = {}
    counter = {"n": 0}

    srv.register_tool(
        "echo",
        "Echo back text synchronously.",
        {"type": "object", "properties": {"text": {"type": "string"}}},
        lambda args: mcp.tool_ok(f"echo:{args.get('text', '')}"),
        task_support="forbidden",
    )

    def _slow_sync(args: dict[str, Any]) -> dict[str, Any]:
        return mcp.tool_ok(f"sync:{args.get('x', 0)}")

    def _start_slow(args: dict[str, Any], ttl_ms: int) -> mcp.McpTask:
        counter["n"] += 1
        tid = f"task-{counter['n']}"
        mode = str(args.get("mode") or "ok")
        tasks[tid] = {
            "polls": 0,
            "mode": mode,
            "x": args.get("x", 0),
            "ttl": ttl_ms,
            "cancelled": False,
        }
        return mcp.McpTask(
            task_id=tid,
            status="working",
            created_at="2026-12-02T00:00:00Z",
            ttl=ttl_ms,
            poll_interval=50,
        )

    srv.register_tool(
        "slow_optional",
        "Long-running model job supporting MCP Tasks.",
        {"type": "object", "properties": {"x": {"type": "integer"}, "mode": {"type": "string"}}},
        _slow_sync,
        task_support="optional" if with_tasks else "forbidden",
        task_starter=_start_slow if with_tasks else None,
        annotations={"readOnlyHint": True},
    )

    if with_tasks:
        srv.register_tool(
            "slow_required",
            "Always runs as an MCP Task.",
            {"type": "object", "properties": {"x": {"type": "integer"}}},
            _slow_sync,
            task_support="required",
            task_starter=_start_slow,
        )

        def _get_task(tid: str) -> mcp.McpTask | None:
            st = tasks.get(tid)
            if st is None:
                return None
            if st["cancelled"]:
                return mcp.McpTask(task_id=tid, status="cancelled", ttl=st["ttl"])
            st["polls"] += 1
            if st["mode"] == "hang":
                return mcp.McpTask(task_id=tid, status="working", ttl=st["ttl"], poll_interval=50)
            if st["polls"] < 2:
                return mcp.McpTask(
                    task_id=tid,
                    status="working",
                    ttl=st["ttl"],
                    poll_interval=50,
                    status_message="still running",
                )
            if st["mode"] == "fail":
                return mcp.McpTask(
                    task_id=tid,
                    status="failed",
                    ttl=st["ttl"],
                    status_message="gpu oom",
                )
            if st["mode"] == "legacy_2025":
                return mcp.McpTask(task_id=tid, status="completed", ttl=st["ttl"])
            return mcp.McpTask(
                task_id=tid,
                status="completed",
                ttl=st["ttl"],
                result=mcp.tool_ok(f"done:{st['x']}"),
            )

        def _get_result(tid: str) -> dict[str, Any] | None:
            st = tasks.get(tid)
            if st is None or st["polls"] < 2:
                return None
            return mcp.tool_ok(f"result:{st['x']}")

        def _list_tasks(cursor: str | None) -> tuple[list[mcp.McpTask], str | None]:
            items = [mcp.McpTask(task_id=tid, status="working") for tid in sorted(tasks)]
            return items, None

        def _cancel_task(tid: str) -> mcp.McpTask | None:
            st = tasks.get(tid)
            if st is None:
                return None
            st["cancelled"] = True
            return mcp.McpTask(task_id=tid, status="cancelled", ttl=st["ttl"])

        srv.set_task_backend(
            get_task=_get_task,
            get_task_result=_get_result,
            list_tasks=_list_tasks,
            cancel_task=_cancel_task,
        )

    srv.mount(app)
    return app, srv, tasks


def _rpc(client: TestClient, method: str, params: dict[str, Any] | None = None, req_id: int | None = 1):
    body: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
    if req_id is not None:
        body["id"] = req_id
    if params is not None:
        body["params"] = params
    return client.post("/mcp", json=body)


def test_mcp_server_security_lifecycle_and_tasks() -> None:
    app, _srv, _tasks = _make_server(with_tasks=True)
    client = TestClient(app)

    # Origin & Content-Type guards
    r = client.post(
        "/mcp",
        json={"jsonrpc": "2.0", "id": 1, "method": "ping"},
        headers={"Origin": "https://evil.example"},
    )
    assert r.status_code == 403
    r = client.post("/mcp", content=b'{"jsonrpc":"2.0","id":1,"method":"ping"}', headers={"Content-Type": "text/plain"})
    assert r.status_code == 415
    r = client.post(
        "/mcp",
        json={"jsonrpc": "2.0", "id": 1, "method": "ping"},
        headers={"Origin": "http://localhost:5173"},
    )
    assert r.status_code == 200
    assert r.json()["result"] == {"resultType": "complete"}

    # Explicitly unsupported MCP-Protocol-Version -> -32022 before dispatch
    r = client.post(
        "/mcp",
        json={"jsonrpc": "2.0", "id": 1, "method": "ping"},
        headers={"MCP-Protocol-Version": "1999-01-01"},
    )
    assert r.status_code == 400
    assert r.json()["error"]["code"] == -32022
    assert mcp.MCP_PROTOCOL_VERSION in r.json()["error"]["data"]["supported"]

    # Parse & envelope errors
    assert client.post("/mcp", content=b"{bad", headers={"Content-Type": "application/json"}).status_code == 400
    assert client.post("/mcp", json={"foo": "bar"}).status_code == 400

    # initialize negotiates 2026-07-28 and advertises io.modelcontextprotocol/tasks
    r = _rpc(client, "initialize", {"protocolVersion": "2026-07-28"})
    res = r.json()["result"]
    assert res["protocolVersion"] == "2026-07-28"
    assert mcp.TASKS_EXTENSION in res["capabilities"]["extensions"]
    assert "tasks" in res["capabilities"]

    # notifications/initialized -> 202 empty body
    r = _rpc(client, "notifications/initialized", req_id=None)
    assert r.status_code == 202
    assert r.content == b""

    # tools/list includes execution.taskSupport
    tools = _rpc(client, "tools/list", req_id=2).json()["result"]["tools"]
    by_name = {t["name"]: t for t in tools}
    assert "execution" not in by_name["echo"]
    assert by_name["slow_optional"]["execution"] == {"taskSupport": "optional"}
    assert by_name["slow_required"]["execution"] == {"taskSupport": "required"}

    # Sync call works on echo & slow_optional (2026 includes resultType='complete'; legacy omits it)
    assert _rpc(client, "tools/call", {"name": "echo", "arguments": {"text": "hi"}}).json()["result"] == {
        "resultType": "complete",
        **mcp.tool_ok("echo:hi"),
    }
    legacy_echo = client.post(
        "/mcp",
        json={
            "jsonrpc": "2.0",
            "id": 10,
            "method": "tools/call",
            "params": {"name": "echo", "arguments": {"text": "hi"}},
        },
        headers={"MCP-Protocol-Version": "2025-11-25"},
    ).json()["result"]
    assert legacy_echo == mcp.tool_ok("echo:hi")
    assert _rpc(client, "tools/call", {"name": "slow_optional", "arguments": {"x": 7}}).json()["result"] == {
        "resultType": "complete",
        **mcp.tool_ok("sync:7"),
    }
    assert _rpc(client, "tools/call", {"name": "slow_required", "arguments": {"x": 7}}).json()["result"]["isError"]
    assert _rpc(client, "tools/call", {"name": "echo", "arguments": {"text": "hi"}, "task": {"ttl": 5000}}).json()[
        "result"
    ]["isError"]

    # Task-augmented call via _meta[TASKS_EXTENSION] returns flat 2026-07-28 resultType='task' handle
    started = _rpc(
        client,
        "tools/call",
        {
            "name": "slow_optional",
            "arguments": {"x": 42},
            "_meta": {mcp.TASKS_EXTENSION: {"ttl": 30000}},
        },
    ).json()["result"]
    assert started["resultType"] == "task"
    tid = started["taskId"]
    assert started["status"] == "working"

    # Legacy 2025-11-25 peer receives wrapped {'task': {...}} payload
    legacy_started = client.post(
        "/mcp",
        json={
            "jsonrpc": "2.0",
            "id": 9,
            "method": "tools/call",
            "params": {"name": "slow_optional", "arguments": {"x": 1}, "task": {"ttl": 5000}},
        },
        headers={"MCP-Protocol-Version": "2025-11-25"},
    ).json()["result"]
    assert legacy_started["task"]["status"] == "working"

    # Poll tasks/get: poll 1 working, poll 2 completed with embedded result
    t1 = _rpc(client, "tasks/get", {"taskId": tid}).json()["result"]
    assert t1["status"] == "working"
    t2 = _rpc(client, "tasks/get", {"taskId": tid}).json()["result"]
    assert t2["status"] == "completed"
    assert t2["result"] == mcp.tool_ok("done:42")

    # tasks/result & tasks/list & tasks/cancel
    assert _rpc(client, "tasks/result", {"taskId": tid}).json()["result"] == {
        "resultType": "complete",
        **mcp.tool_ok("result:42"),
    }
    listed = _rpc(client, "tasks/list").json()["result"]["tasks"]
    assert tid in [t["taskId"] for t in listed]
    cancelled = _rpc(client, "tasks/cancel", {"taskId": tid}).json()["result"]
    assert cancelled["status"] == "cancelled"

    # Error branches
    assert _rpc(client, "unknown/method").json()["error"]["code"] == -32601
    assert _rpc(client, "tools/call", {"arguments": {}}).json()["error"]["code"] == -32602
    assert _rpc(client, "tools/call", {"name": "nope"}).json()["result"]["isError"]
    assert _rpc(client, "tools/call", {"name": "echo", "arguments": ["bad"]}).json()["result"]["isError"]
    assert _rpc(client, "tasks/get", {}).json()["error"]["code"] == -32602
    assert _rpc(client, "tasks/get", {"taskId": "missing"}).json()["error"]["code"] == -32602
    assert _rpc(client, "tasks/result", {}).json()["error"]["code"] == -32602
    assert _rpc(client, "tasks/result", {"taskId": "missing"}).json()["error"]["code"] == -32602
    assert _rpc(client, "tasks/cancel", {}).json()["error"]["code"] == -32602
    assert _rpc(client, "tasks/cancel", {"taskId": "missing"}).json()["error"]["code"] == -32602


def test_mcp_server_without_tasks_returns_method_not_found() -> None:
    app, _srv, _tasks = _make_server(with_tasks=False)
    client = TestClient(app)
    res = _rpc(client, "initialize", {"protocolVersion": "1999-01-01"}).json()["result"]
    assert res["protocolVersion"] == mcp.MCP_PROTOCOL_VERSION
    assert "extensions" not in res["capabilities"]
    assert _rpc(client, "tasks/get", {"taskId": "t1"}).json()["error"]["code"] == -32601
    assert _rpc(client, "tasks/result", {"taskId": "t1"}).json()["error"]["code"] == -32601
    assert _rpc(client, "tasks/list").json()["error"]["code"] == -32601
    assert _rpc(client, "tasks/cancel", {"taskId": "t1"}).json()["error"]["code"] == -32601


def test_mcp_http_client_real_http_tasks_sse_and_errors() -> None:
    """Exercise McpHttpClient over real local HTTP with pagination, Tasks (2026 + 2025), SSE, and errors."""
    state: dict[str, Any] = {"polls": {}, "cancelled": set(), "initialized_notified": False}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or "0")
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            method = body.get("method")
            req_id = body.get("id")
            params = body.get("params") or {}

            if req_id is None:
                if method == "notifications/initialized":
                    state["initialized_notified"] = True
                self.send_response(202)
                self.send_header("Mcp-Session-Id", "sess-1")
                self.end_headers()
                return

            if method == "initialize":
                self._send_json(
                    mcp.rpc_ok(
                        req_id,
                        {
                            "protocolVersion": mcp.MCP_PROTOCOL_VERSION,
                            "capabilities": {
                                "tools": {},
                                "extensions": {mcp.TASKS_EXTENSION: {}},
                                "tasks": {"requests": {"tools": {"call": {}}}, "list": {}, "cancel": {}},
                            },
                            "serverInfo": {"name": "fake", "version": "1"},
                        },
                    ),
                    session_id="sess-1",
                )
                return

            if method == "tools/list":
                cursor = params.get("cursor")
                if not cursor:
                    self._send_json(
                        mcp.rpc_ok(
                            req_id,
                            {
                                "tools": [
                                    {
                                        "name": "fast",
                                        "description": "Fast sync tool",
                                        "inputSchema": {"type": "object", "properties": {}},
                                    }
                                ],
                                "nextCursor": "p2",
                            },
                        )
                    )
                else:
                    self._send_json(
                        mcp.rpc_ok(
                            req_id,
                            {
                                "tools": [
                                    {
                                        "name": "slow_gpu",
                                        "description": "Slow GPU tool" + ("x" * 5000),
                                        "inputSchema": {"type": "object", "properties": {}},
                                        "execution": {"taskSupport": "optional"},
                                    },
                                    {
                                        "name": "sse_tool",
                                        "description": "SSE tool",
                                        "inputSchema": {"type": "object", "properties": {}},
                                    },
                                ]
                            },
                        )
                    )
                return

            if method == "tools/call":
                name = params.get("name")
                args = params.get("arguments") or {}
                if name == "sse_tool":
                    payload = json.dumps(mcp.rpc_ok(req_id, mcp.tool_ok("from-sse"))).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    self.wfile.write(b"event: message\ndata: " + payload + b"\n\n")
                    return
                if name == "slow_gpu" and ("task" in params or mcp.TASKS_EXTENSION in (params.get("_meta") or {})):
                    mode = args.get("mode", "ok")
                    tid = f"t-{mode}"
                    state["polls"][tid] = 0
                    task_obj = {"taskId": tid, "status": "working", "pollInterval": 50, "ttl": 60000}
                    if mode == "legacy":
                        self._send_json(mcp.rpc_ok(req_id, {"task": task_obj}))
                    else:
                        self._send_json(mcp.rpc_ok(req_id, {"resultType": "task", **task_obj}))
                    return
                self._send_json(mcp.rpc_ok(req_id, mcp.tool_ok(f"sync:{name}")))
                return

            if method == "tasks/get":
                tid = params["taskId"]
                if tid in state["cancelled"]:
                    self._send_json(mcp.rpc_ok(req_id, {"taskId": tid, "status": "cancelled"}))
                    return
                if tid == "t-need-input":
                    self._send_json(
                        mcp.rpc_ok(
                            req_id,
                            {
                                "taskId": tid,
                                "status": "input_required",
                                "inputRequests": {"req-1": {"prompt": "confirm?"}},
                            },
                        )
                    )
                    return
                state["polls"][tid] = state["polls"].get(tid, 0) + 1
                if tid.startswith("t-hang"):
                    self._send_json(mcp.rpc_ok(req_id, {"taskId": tid, "status": "working", "pollInterval": 50}))
                    return
                if state["polls"][tid] < 2:
                    self._send_json(mcp.rpc_ok(req_id, {"taskId": tid, "status": "working", "pollInterval": 50}))
                    return
                if tid == "t-fail":
                    self._send_json(mcp.rpc_ok(req_id, {"taskId": tid, "status": "failed", "statusMessage": "boom"}))
                    return
                if tid == "t-legacy":
                    self._send_json(mcp.rpc_ok(req_id, {"taskId": tid, "status": "completed"}))
                    return
                self._send_json(
                    mcp.rpc_ok(req_id, {"taskId": tid, "status": "completed", "result": mcp.tool_ok("gpu-done")})
                )
                return

            if method == "tasks/result":
                self._send_json(mcp.rpc_ok(req_id, mcp.tool_ok("legacy-result")))
                return

            if method == "tasks/list":
                self._send_json(
                    mcp.rpc_ok(req_id, {"tasks": [{"taskId": k, "status": "working"} for k in state["polls"]]})
                )
                return

            if method == "tasks/update":
                tid = params["taskId"]
                responses = params.get("inputResponses")
                if not isinstance(responses, dict) or "req-1" not in responses:
                    self._send_json(mcp.rpc_err(req_id, -32602, "expected keyed inputResponses object"))
                    return
                self._send_json(
                    mcp.rpc_ok(
                        req_id,
                        {"taskId": tid, "status": "completed", "result": mcp.tool_ok("updated-ok")},
                    )
                )
                return

            if method == "tasks/cancel":
                tid = params["taskId"]
                state["cancelled"].add(tid)
                self._send_json(mcp.rpc_ok(req_id, {"taskId": tid, "status": "cancelled"}))
                return

            self._send_json(mcp.rpc_err(req_id, -32601, "not found"))

        def _send_json(self, obj: dict[str, Any], *, session_id: str | None = None) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            if session_id:
                self.send_header("Mcp-Session-Id", session_id)
            self.end_headers()
            self.wfile.write(raw)

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    try:
        client = mcp.McpHttpClient(f"http://127.0.0.1:{port}/mcp", timeout=5.0)
        tools = client.list_tools()
        assert [x.name for x in tools] == ["fast", "slow_gpu", "sse_tool"]
        assert state["initialized_notified"] is True
        assert client.session_id == "sess-1"
        assert client.supports_tasks is True
        assert len(tools[1].description) == mcp.MAX_MCP_DESCRIPTION_CHARS
        assert tools[1].task_support == "optional"

        # Fresh client calling call_tool() directly discovers execution.taskSupport before invoking
        fresh = mcp.McpHttpClient(f"http://127.0.0.1:{port}/mcp", timeout=5.0)
        assert fresh.call_tool("slow_gpu", {"mode": "ok"}) == mcp.tool_ok("gpu-done")

        # Auto task augmentation on slow_gpu (2026 embedded result)
        assert client.call_tool("slow_gpu", {"mode": "ok"}) == mcp.tool_ok("gpu-done")
        # Legacy 2025 fallback via tasks/result
        assert client.call_tool("slow_gpu", {"mode": "legacy"}) == mcp.tool_ok("legacy-result")
        # Failed task -> actionable tool_err
        fail_res = client.call_tool("slow_gpu", {"mode": "fail"})
        assert fail_res["isError"] is True
        assert "boom" in fail_res["content"][0]["text"]
        # SSE response
        assert client.call_tool("sse_tool", {}) == mcp.tool_ok("from-sse")
        # Sync fast tool
        assert client.call_tool("fast", {}) == mcp.tool_ok("sync:fast")
        # Explicit start_task + list_tasks + cancel_task + wait_for_task(cancelled)
        handle = client.start_task("slow_gpu", {"mode": "hang"})
        listed, nxt = client.list_tasks()
        assert any(item.task_id == handle.task_id for item in listed)
        assert nxt is None
        cancelled = client.cancel_task(handle.task_id)
        assert cancelled.status == "cancelled"
        assert client.wait_for_task(cancelled)["isError"] is True
        # poll_until_done=False returns flat 2026-07-28 task result immediately
        raw_handle = client.call_tool("slow_gpu", {"mode": "hang2"}, poll_until_done=False)
        assert raw_handle["resultType"] == "task"
        assert raw_handle["taskId"] == "t-hang2"
        # input_required without handler surfaces inputRequests immediately instead of timing out
        need_in = client.start_task("slow_gpu", {"mode": "need-input"})
        surfaced = client.wait_for_task(need_in, max_wait_s=5.0)
        assert surfaced["isError"] is True
        assert "confirm?" in surfaced["content"][0]["text"]
        # input_required with on_input_required handler sends keyed tasks/update inputResponses and completes
        need_in2 = client.start_task("slow_gpu", {"mode": "need-input"})
        completed = client.wait_for_task(
            need_in2,
            max_wait_s=5.0,
            on_input_required=lambda task: {
                k: {"action": "accept"} for k in (task.input_requests if isinstance(task.input_requests, dict) else {})
            },
        )
        assert completed == mcp.tool_ok("updated-ok")

        # Timeout on hanging task
        hang = client.start_task("slow_gpu", {"mode": "hang2"})
        with pytest.raises(mcp.McpError, match="timed out"):
            client.wait_for_task(hang, max_wait_s=0.06)
        # RPC error -> McpError
        with pytest.raises(mcp.McpError, match="not found"):
            client._rpc("no/such/method")
        # start_task on a tool that returns sync result -> McpError
        with pytest.raises(mcp.McpError, match="did not return a task handle"):
            client.start_task("fast", {})
    finally:
        httpd.shutdown()
        httpd.server_close()

    # HTTP 500 & invalid JSON response -> McpError
    class ErrHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or "0")
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            if body.get("method") == "bad_json":
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b"{not-json")
                return
            if body.get("method") == "bad_env":
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b"[]")
                return
            self.send_response(500)
            self.end_headers()
            self.wfile.write(b"internal boom")

    err_srv = ThreadingHTTPServer(("127.0.0.1", 0), ErrHandler)
    err_port = err_srv.server_address[1]
    threading.Thread(target=err_srv.serve_forever, daemon=True).start()
    try:
        ec = mcp.McpHttpClient(f"http://127.0.0.1:{err_port}/mcp", timeout=2.0)
        with pytest.raises(mcp.McpError, match="MCP HTTP 500"):
            ec._rpc("initialize")
        with pytest.raises(mcp.McpError, match="Invalid JSON"):
            ec._rpc("bad_json")
        with pytest.raises(mcp.McpError, match="Unexpected MCP response type"):
            ec._rpc("bad_env")
        with pytest.raises(mcp.McpError, match="MCP notification"):
            ec._notify("notifications/initialized", {"a": 1})
    finally:
        err_srv.shutdown()
        err_srv.server_close()

    # Invalid URL scheme and closed port -> McpError
    with pytest.raises(mcp.McpError, match="Unsupported MCP URL scheme"):
        mcp.McpHttpClient("file:///etc/passwd")
    with pytest.raises(mcp.McpError):
        mcp.McpHttpClient(f"http://127.0.0.1:{port}/mcp", timeout=1.0).initialize()


def test_mcp_wire_and_sse_edge_cases() -> None:
    import io

    with pytest.raises(mcp.McpError, match="missing 'name'"):
        mcp.McpToolInfo.from_wire({})
    with pytest.raises(mcp.McpError, match="Malformed MCP task"):
        mcp.McpTask.from_wire({"taskId": "", "status": "bogus"})

    # SSE multi-event with [DONE], non-matching id raises McpError, trailing data with matching id succeeds
    s1 = io.BytesIO(b'data: [DONE]\n\ndata: {"jsonrpc":"2.0","id":99,"result":{}}\n\n')
    with pytest.raises(mcp.McpError, match="matching id=1"):
        mcp._read_sse_response(s1, 1)
    s2 = io.BytesIO(b'data: {"jsonrpc":"2.0","id":1,"result":{"ok":true}}')
    assert mcp._read_sse_response(s2, 1)["result"] == {"ok": True}
    with pytest.raises(mcp.McpError, match="without a JSON-RPC"):
        mcp._read_sse_response(io.BytesIO(b"\n"), 1)
    with pytest.raises(mcp.McpError, match="Invalid JSON"):
        mcp._read_sse_response(io.BytesIO(b"data: {bad\n\n"), 1)

    # Server tasks/result fallback when get_task_result is omitted + HTTP 500/invalid JSON in client
    app = FastAPI()
    srv = mcp.McpServer(name="min", version="1")
    srv.register_tool(
        "t",
        "desc",
        {"type": "object"},
        lambda a: mcp.tool_ok("ok"),
        task_support="optional",
        task_starter=lambda a, ttl: mcp.McpTask("t1", "working"),
    )
    srv.set_task_backend(
        get_task=lambda tid: (
            mcp.McpTask(tid, "completed", result=mcp.tool_ok("embedded"), input_requests=[{"id": "q1"}])
            if tid == "t1"
            else None
        ),
        update_task=lambda tid, params: (
            mcp.McpTask(tid, "completed", result=mcp.tool_ok("updated")) if tid == "t1" else None
        ),
    )
    srv.mount(app)
    c = TestClient(app)
    assert _rpc(c, "tasks/result", {"taskId": "t1"}).json()["result"] == {
        "resultType": "complete",
        **mcp.tool_ok("embedded"),
    }
    assert _rpc(c, "tasks/update", {"taskId": "t1", "inputResponses": []}).json()["result"]["status"] == "completed"
    assert _rpc(c, "tasks/update", {}).json()["error"]["code"] == -32602
    assert _rpc(c, "tasks/update", {"taskId": "missing"}).json()["error"]["code"] == -32602


def test_a_function_becomes_a_tool_with_its_schema_validation_and_refusals() -> None:
    from pydantic import BaseModel, Field

    class Args(BaseModel):
        text: str
        times: int = Field(default=1, ge=1, le=3)

    app = FastAPI()
    srv = mcp.McpServer(name="t", version="1")

    @srv.tool(annotations={"readOnlyHint": True}, input=Args)
    def shout(args: Args) -> str:
        """Repeat the text loudly."""
        if args.text == "no":
            raise ValueError("That text is refused. Send another.")
        return (args.text.upper() + " ") * args.times

    @srv.tool("ping", description="Answer pong.")
    def _ping() -> dict[str, Any]:
        return mcp.tool_ok("pong")

    @srv.tool(errors=(KeyError,))
    def lookup() -> str:
        """Look something up."""
        raise KeyError("missing")

    srv.mount(app)
    assert shout(Args(text="a")) == "A "  # unchanged, callable on its own
    client = TestClient(app)

    def rpc(method: str, params: dict[str, Any]) -> dict[str, Any]:
        r = client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params})
        assert r.status_code == 200
        return r.json()["result"]

    tools = {t["name"]: t for t in rpc("tools/list", {})["tools"]}
    assert set(tools) == {"shout", "ping", "lookup"}
    assert tools["shout"]["description"] == "Repeat the text loudly."
    assert tools["shout"]["inputSchema"]["required"] == ["text"]
    assert "title" not in tools["shout"]["inputSchema"]
    assert tools["shout"]["annotations"] == {"readOnlyHint": True}

    def call(name: str, **arguments: Any) -> dict[str, Any]:
        return rpc("tools/call", {"name": name, "arguments": arguments})

    assert call("shout", text="hi", times=2)["content"][0]["text"] == "HI HI "
    bad = call("shout", times=9)
    assert bad["isError"] is True
    assert "text: Field required" in bad["content"][0]["text"]
    assert "times: Input should be less than or equal to 3" in bad["content"][0]["text"]
    assert call("shout", text="no") == {"resultType": "complete", **mcp.tool_err("That text is refused. Send another.")}
    assert call("ping")["content"][0]["text"] == "pong"
    assert call("lookup")["isError"] is True
    with pytest.raises(ValueError, match="needs a description"):
        srv.tool()(lambda: "x")
