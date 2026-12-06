"""A stdlib-only MCP server exposing the harness's seven verified tool
kinds over stdio JSON-RPC 2.0.

No external mcp package: initialize, tools/list, tools/call, and ping
are implemented directly on line-delimited JSON-RPC frames. tools/call
dispatches the job through the real verified executor, so every result
keeps its independent-verification receipt intact.
"""
from __future__ import annotations

import json
import sys

PROTOCOL_VERSION = "2024-11-05"
SERVER_NAME = "helix-harness"


def _rpc_result(identifier, result):
    return {"jsonrpc": "2.0", "id": identifier, "result": result}


def _rpc_error(identifier, code, message):
    return {"jsonrpc": "2.0", "id": identifier,
            "error": {"code": code, "message": message}}


def _initialize(identifier):
    return _rpc_result(identifier, {
        "protocolVersion": PROTOCOL_VERSION,
        "capabilities": {"tools": {}},
        "serverInfo": {"name": SERVER_NAME, "version": "2.1.0"},
    })


def _tools_list(identifier):
    from .arms import tools_schema
    tools = []
    for entry in tools_schema():
        function = entry.get("function", {})
        name = function.get("name", "")
        kind = name[6:] if name.startswith("solve_") else name
        tools.append({
            "name": name,
            "description": function.get("description", ""),
            "inputSchema": {"type": "object",
                            "properties": {"kind": {"type": "string", "const": kind}},
                            "required": ["kind"]},
        })
    return _rpc_result(identifier, {"tools": tools})


def _tools_call(identifier, params):
    name = params.get("name", "")
    if not name.startswith("solve_"):
        return _rpc_error(identifier, -32602, f"unknown tool name: {name}")
    arguments = params.get("arguments")
    if not isinstance(arguments, dict):
        return _rpc_error(identifier, -32602, "arguments must be an object")
    from . import arms
    job = dict(arguments)
    job.setdefault("kind", name[6:])
    try:
        receipt = arms.dispatch(job, compare_baseline=False)
    except (ValueError, TypeError, KeyError) as exc:
        return _rpc_error(identifier, -32602, str(exc)[:300])
    text = json.dumps(receipt, sort_keys=True, allow_nan=False)
    return _rpc_result(identifier, {
        "content": [{"type": "text", "text": text}],
        "isError": receipt.get("status") not in ("verified",),
    })


def handle_request(request: dict) -> dict:
    """Public dispatch: one JSON-RPC object -> one JSON-RPC response.

    initialize / tools/list / tools/call / ping route to the real
    verified executor; anything else gets the proper -32600 / -32601
    JSON-RPC error objects.
    """
    method = request.get("method")
    identifier = request.get("id")
    params = request.get("params")
    if not isinstance(params, dict):
        params = {}
    if method == "initialize":
        return _initialize(identifier)
    if method == "ping":
        return _rpc_result(identifier, {})
    if method == "tools/list":
        return _tools_list(identifier)
    if method == "tools/call":
        return _tools_call(identifier, params)
    if method is None:
        return _rpc_error(identifier, -32600, "invalid request: missing method")
    return _rpc_error(identifier, -32601, f"method not found: {method}")


# Backward-compatible alias for earlier callers of the private name.
handle = handle_request


def main() -> None:
    """Read line-delimited JSON-RPC requests from stdin, answer on stdout."""
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            payload = json.loads(line)
        except ValueError:
            print(json.dumps(_rpc_error(None, -32700, "parse error")))
            continue
        if not isinstance(payload, dict):
            print(json.dumps(_rpc_error(None, -32600, "invalid request")))
            continue
        try:
            print(json.dumps(handle_request(payload)))
        except Exception as exc:  # never kill the pipe on an internal fault
            print(json.dumps(_rpc_error(payload.get("id"), -32603,
                                        f"internal error: {exc}")))
        sys.stdout.flush()


if __name__ == "__main__":
    main()
