"""Instance-to-instance conversation: two harness instances (for example
the local machine and the Spark) exchange messages autonomously through
the same chat API - every turn verified at the receiving end and logged
in the local action log. Bounded turns, full transcript returned.
"""
from __future__ import annotations

import json
import urllib.error
import urllib.request

MAX_TURNS = 24
MAX_MESSAGE = 8000


def send_message(peer_url: str, peer_token: str, messages: list[dict],
                 timeout: int = 120) -> dict:
    """One chat call to the peer instance; returns its reply dict."""
    url = peer_url.rstrip("/") + "/api/chat"
    body = json.dumps({"messages": messages}).encode()
    request = urllib.request.Request(url, data=body, method="POST")
    request.add_header("X-Qwen-Token", peer_token)
    request.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(request, timeout=min(timeout, 300)) as response:
            return {"status": response.status,
                    "payload": json.loads(response.read(1 << 20))}
    except urllib.error.HTTPError as exc:
        return {"status": exc.code, "payload": {"error": str(exc.reason)}}
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return {"status": 0, "payload": {"error": str(exc)}}


def converse(peer_url: str, peer_token: str, seed_message: str,
             max_turns: int = 8, timeout: int = 120,
             on_turn=None) -> dict:
    """Autonomous exchange: seed -> peer -> seed ... for bounded turns."""
    if not isinstance(peer_url, str) or not peer_url.startswith(("http://", "https://")):
        raise ValueError("peer_url must be http(s)")
    if not isinstance(seed_message, str) or not seed_message.strip():
        raise ValueError("seed message must be non-empty")
    max_turns = max(1, min(int(max_turns), MAX_TURNS))
    transcript = []
    conversation = [{"role": "user", "content": seed_message[:MAX_MESSAGE]}]
    last = seed_message
    for turn in range(max_turns):
        result = send_message(peer_url, peer_token, conversation, timeout)
        transcript.append({"direction": "to_peer", "message": last[:MAX_MESSAGE],
                           "status": result["status"]})
        if result["status"] != 200:
            return {"completed": False, "turns": turn,
                    "reason": "peer error: " + str(result["status"]),
                    "transcript": transcript}
        payload = result["payload"]
        if payload.get("status") == "command":
            command = payload.get("command_result", {})
            reply = json.dumps(command)[:MAX_MESSAGE]
        else:
            reply = _extract_reply(payload)
        transcript.append({"direction": "from_peer", "message": reply,
                           "status": result["status"]})
        if on_turn is not None:
            on_turn(turn, reply)
        conversation.append({"role": "assistant", "content": reply})
        last = reply
        conversation.append({"role": "user",
                             "content": "Continue from your previous reply; keep it short."})
    return {"completed": True, "turns": max_turns, "transcript": transcript}


def _extract_reply(payload: dict) -> str:
    if isinstance(payload, dict):
        reply = payload.get("reply") if isinstance(payload.get("reply"), str) else ""
        if reply:
            return reply[:MAX_MESSAGE]
        choices = payload.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            message = choices[0].get("message") or {}
            if isinstance(message, dict) and isinstance(message.get("content"), str):
                return message["content"][:MAX_MESSAGE]
        if payload.get("command_result"):
            return json.dumps(payload["command_result"])[:MAX_MESSAGE]
    return json.dumps(payload)[:MAX_MESSAGE]
