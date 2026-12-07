"""Drives `McpHttpClient` for the official MCP conformance suite's client scenarios.

The suite (`@modelcontextprotocol/conformance`, run by `scripts/mcp-conformance`) starts its own test server, appends
its URL to this command and names the scenario in `MCP_CONFORMANCE_SCENARIO`. This script does what each scenario
asks of a client and exits non-zero on any error, so the suite records the failure.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from strata_python import mcp, mcp_auth

# The suite's redirect URI for an auth scenario: its authorization server sends the code here.
_REDIRECT_URI = "http://127.0.0.1:9/callback"
# The suite's own client metadata URL. Where the server supports client ID metadata documents, the suite checks that
# the authorization request names this exact URL as its client_id.
_CLIENT_METADATA_URL = "https://conformance-test.local/client-metadata.json"


def main() -> int:
    url = sys.argv[-1]
    scenario = os.environ.get("MCP_CONFORMANCE_SCENARIO", "")
    if scenario.startswith("auth/"):
        return _auth_scenario(url, scenario)
    client = mcp.McpHttpClient(url, timeout=30.0, client_name="strata-python-conformance")
    client.initialize()
    if scenario == "tools_call":
        tools = client.list_tools()
        if not any(t.name == "add_numbers" for t in tools):
            print(f"expected the add_numbers tool, got {[t.name for t in tools]}", file=sys.stderr)
            return 1
        result = client.call_tool("add_numbers", {"a": 1, "b": 2})
        if result.get("isError"):
            print(f"add_numbers failed: {result}", file=sys.stderr)
            return 1
        # The suite's server answers with exactly this text. Checking it catches a client that drops or corrupts
        # the tool result, which a bare "not an error" check would pass.
        texts = [b.get("text") for b in result.get("content") or [] if isinstance(b, dict)]
        if "The sum of 1 and 2 is 3" not in texts:
            print(f"add_numbers returned the wrong content: {result}", file=sys.stderr)
            return 1
    if scenario == "sep-2322-client-request-state":
        # The suite's MRTR server asks for input on two tools and answers the retry with a plain result. The
        # responder answers each request, so the client reissues the call and the suite can check requestState echo,
        # omission, the id, and that another call does not reuse the first one's state.
        for name in ("test_mrtr_echo_state", "test_mrtr_no_state", "test_mrtr_unrelated", "test_mrtr_no_result_type"):
            result = client.call_tool(name, {}, on_input_required=_answer_all)
            if result.get("isError"):
                print(f"{name} failed: {result}", file=sys.stderr)
                return 1
    return 0


def _auth_scenario(url: str, scenario: str) -> int:
    """Signs in through the suite's authorization server, then checks the protected server accepts the session.

    With a pre-registered client in MCP_CONFORMANCE_CONTEXT the client uses it; without one it registers dynamically
    (RFC 7591) and keeps the issued client ID in its store. Client ID metadata documents are not wired up yet.
    """
    context = json.loads(os.environ.get("MCP_CONFORMANCE_CONTEXT") or "{}")
    client_id = context.get("client_id") if isinstance(context.get("client_id"), str) else None
    store = mcp_auth.TokenStore(Path(tempfile.mkdtemp(prefix="strata-conformance-")) / "tokens.json")
    oauth = mcp_auth.OAuthClient(
        url,
        client_id=client_id,
        redirect_uri=_REDIRECT_URI,
        redirect_handler=_follow_once,
        store=store,
        timeout=30.0,
        client_secret=context.get("client_secret") if isinstance(context.get("client_secret"), str) else None,
        client_metadata_url=_CLIENT_METADATA_URL,
    )
    client = mcp.McpHttpClient(url, timeout=30.0, client_name="strata-python-conformance", auth=oauth)
    try:
        client.initialize()
        if scenario.startswith("auth/scope-"):
            return _scope_scenario(client, scenario)
    except mcp.McpError as exc:
        # The retry-limit scenario keeps refusing the scope on purpose. The client must give up after its limit, and
        # that refusal is the outcome the scenario checks, so it is reported and the run ends cleanly.
        if scenario == "auth/scope-retry-limit":
            print(f"{scenario}: refused after the client's retry limit: {exc}", file=sys.stderr)
            return 0
        raise
    return 0


def _scope_scenario(client: mcp.McpHttpClient, scenario: str) -> int:
    """Calls a tool, so the server can refuse the token's scope (403 insufficient_scope) and the client steps up."""
    tools = client.list_tools()
    if not tools:
        print(f"{scenario}: the server lists no tools to call", file=sys.stderr)
        return 1
    client.call_tool(tools[0].name, {})
    return 0


def _follow_once(auth_url: str) -> str:
    """What a browser does with the authorization URL: one request, then report where it was sent. No cookies."""

    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *args: Any, **kwargs: Any) -> None:
            return None

    opener = urllib.request.build_opener(NoRedirect)
    try:
        opener.open(auth_url, timeout=30)
    except urllib.error.HTTPError as exc:
        if exc.code in (301, 302, 303, 307, 308):
            return str(exc.headers["Location"])
        raise
    raise RuntimeError("the authorization endpoint did not redirect")


def _answer_all(requests: list[dict[str, Any]]) -> dict[str, Any] | None:
    """A responder that answers every request, so the reissue path runs. The suite checks what comes back, not the answer."""
    return {str(r["key"]): {"action": "accept", "content": {"confirmed": True}} for r in requests}


if __name__ == "__main__":
    sys.exit(main())
