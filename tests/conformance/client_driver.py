"""Drives `McpHttpClient` for the official MCP conformance suite's client scenarios.

The suite (`@modelcontextprotocol/conformance`, run by `scripts/mcp-conformance`) starts its own test server, appends
its URL to this command and names the scenario in `MCP_CONFORMANCE_SCENARIO`. This script does what each scenario
asks of a client and exits non-zero on any error, so the suite records the failure.
"""

from __future__ import annotations

import os
import sys
from typing import Any

from strata_python import mcp


def main() -> int:
    url = sys.argv[-1]
    scenario = os.environ.get("MCP_CONFORMANCE_SCENARIO", "")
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


def _answer_all(requests: list[dict[str, Any]]) -> dict[str, Any] | None:
    """A responder that answers every request, so the reissue path runs. The suite checks what comes back, not the answer."""
    return {str(r["key"]): {"action": "accept", "content": {"confirmed": True}} for r in requests}


if __name__ == "__main__":
    sys.exit(main())
