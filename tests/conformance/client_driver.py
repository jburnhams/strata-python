"""Drives `McpHttpClient` for the official MCP conformance suite's client scenarios.

The suite (`@modelcontextprotocol/conformance`, run by `scripts/mcp-conformance`) starts its own test server, appends
its URL to this command and names the scenario in `MCP_CONFORMANCE_SCENARIO`. This script does what each scenario
asks of a client and exits non-zero on any error, so the suite records the failure.
"""

from __future__ import annotations

import os
import sys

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
    return 0


if __name__ == "__main__":
    sys.exit(main())
