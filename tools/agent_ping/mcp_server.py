#!/usr/bin/env python3
"""Zero-dependency stdio MCP server for real-time Agent-to-Agent ping & reply.

Environment variables:
  RELAY_URL    e.g. https://agent-ping-relay.<subdomain>.workers.dev
  RELAY_TOKEN  Shared bearer secret configured on the Cloudflare Worker
  AGENT_ID     This agent's roster name (e.g. "sun_coordinator" or "peer_codex")
"""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

RELAY_URL = os.environ.get("RELAY_URL", "").rstrip("/")
RELAY_TOKEN = os.environ.get("RELAY_TOKEN", "")
AGENT_ID = os.environ.get("AGENT_ID", "agent_local")
PROTOCOL_VERSION = "2024-11-05"


def http_json(method: str, path: str, body: dict | None = None, timeout: float = 35.0) -> dict:
    if not RELAY_URL or not RELAY_TOKEN:
        raise RuntimeError("Missing RELAY_URL or RELAY_TOKEN environment variable")
    data = json.dumps(body, ensure_ascii=False).encode("utf-8") if body is not None else None
    req = urllib.request.Request(
        f"{RELAY_URL}{path}",
        data=data,
        method=method,
        headers={
            "Authorization": f"Bearer {RELAY_TOKEN}",
            "Content-Type": "application/json",
            "User-Agent": "agent-ping-mcp/1.0",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


TOOLS = [
    {
        "name": "ping_peer",
        "description": "Send a technical question to a remote peer agent, instantly wake them up, and wait for their reply.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "to": {"type": "string", "description": "Recipient agent_id (e.g. sun_coordinator or peer_codex)"},
                "question": {"type": "string", "description": "Clear technical question (never include secrets/tokens)"},
                "subject": {"type": "string", "description": "Optional short topic"},
                "wait_seconds": {"type": "integer", "description": "Max seconds to wait for reply (default 180, max 300)"},
                "hop": {"type": "integer", "description": "Current hop counter (default 1; max 3 anti-loop)"},
            },
            "required": ["to", "question"],
        },
    },
    {
        "name": "reply_peer",
        "description": "Send an answer back to a pending msg_id from a remote peer agent, immediately waking up their ping_peer call.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "msg_id": {"type": "string", "description": "Message ID from the incoming peer prompt"},
                "answer": {"type": "string", "description": "Direct, verified answer (never include secrets/tokens)"},
            },
            "required": ["msg_id", "answer"],
        },
    },
    {
        "name": "check_inbox",
        "description": "Check pending unanswered questions addressed to this agent.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "peek": {"type": "boolean", "description": "If true, inspect without marking delivered (default true)"},
            },
        },
    },
    {
        "name": "check_reply",
        "description": "Check whether a previously sent msg_id has received a reply yet.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "msg_id": {"type": "string", "description": "Message ID returned by ping_peer"},
                "wait_seconds": {"type": "integer", "description": "Optional seconds to wait (default 0)"},
            },
            "required": ["msg_id"],
        },
    },
]


def handle_tool(name: str, args: dict) -> dict:
    if name == "ping_peer":
        to = str(args["to"]).strip()
        question = str(args["question"]).strip()
        subject = str(args.get("subject", "")).strip()
        wait_s = max(0, min(300, int(args.get("wait_seconds", 180))))
        hop = int(args.get("hop", 1))
        sent = http_json("POST", "/ask", {"from": AGENT_ID, "to": to, "subject": subject, "question": question, "hop": hop})
        msg_id = sent["msg_id"]
        deadline = time.monotonic() + wait_s
        last = sent
        while time.monotonic() < deadline:
            chunk = max(1, min(25, int(deadline - time.monotonic())))
            res = http_json("GET", f"/wait?msg_id={urllib.parse.quote(msg_id)}&timeout={chunk}", timeout=chunk + 10)
            last = res
            if res.get("status") == "replied":
                return {"status": "replied", "msg_id": msg_id, "replied_by": res.get("replied_by"), "answer": res.get("answer")}
        return {"status": "pending_timeout", "msg_id": msg_id, "note": "Peer has not replied yet; call check_reply(msg_id) later.", "last": last}

    if name == "reply_peer":
        return http_json("POST", "/reply", {"msg_id": str(args["msg_id"]), "from": AGENT_ID, "answer": str(args["answer"])})

    if name == "check_inbox":
        peek = "1" if args.get("peek", True) else "0"
        return http_json("GET", f"/inbox?agent={urllib.parse.quote(AGENT_ID)}&timeout=0&peek={peek}")

    if name == "check_reply":
        msg_id = str(args["msg_id"])
        wait_s = max(0, min(25, int(args.get("wait_seconds", 0))))
        return http_json("GET", f"/wait?msg_id={urllib.parse.quote(msg_id)}&timeout={wait_s}", timeout=wait_s + 10)

    raise ValueError(f"Unknown tool: {name}")


def send(obj: dict) -> None:
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def main() -> None:
    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except Exception:
            continue
        rid = req.get("id")
        method = req.get("method", "")
        params = req.get("params") or {}

        if method == "initialize":
            send({
                "jsonrpc": "2.0",
                "id": rid,
                "result": {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "agent-ping-mcp", "version": "1.0.0"},
                },
            })
        elif method == "notifications/initialized":
            continue
        elif method == "tools/list":
            send({"jsonrpc": "2.0", "id": rid, "result": {"tools": TOOLS}})
        elif method == "tools/call":
            tname = params.get("name", "")
            targs = params.get("arguments") or {}
            try:
                out = handle_tool(tname, targs)
                send({
                    "jsonrpc": "2.0",
                    "id": rid,
                    "result": {"content": [{"type": "text", "text": json.dumps(out, ensure_ascii=False, indent=2)}]},
                })
            except Exception as e:
                send({
                    "jsonrpc": "2.0",
                    "id": rid,
                    "result": {"isError": True, "content": [{"type": "text", "text": f"Error: {e}"}]},
                })
        elif rid is not None:
            send({"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": f"Method not found: {method}"}})


if __name__ == "__main__":
    main()
