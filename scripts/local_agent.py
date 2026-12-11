#!/usr/bin/env python3
"""Call the user's LOCAL model (Qwen4-35B-A3B) from a shell and print the answer.

Built for Claude Haiku subagents that only have shell/file tools. Usage:

    python scripts/local_agent.py "Summarise this in 3 bullets" --file notes.md
    python scripts/local_agent.py - < prompt.txt          # long prompts via stdin

Backend order (first success wins, failures are recorded in the receipt):
  1. HELIX router   POST {router}/v1/messages   (model "helix-local"),
     default http://127.0.0.1:8787, env HELIX_LOCAL_AGENT_ROUTER, skip with --no-router.
  2. Direct OpenAI-compatible backends POST {base}/v1/chat/completions,
     default http://127.0.0.1:8000,http://192.168.68.63:8091,
     env HELIX_LOCAL_AGENT_BACKENDS (comma-separated) or --backends.

Output is an UNVERIFIED local draft: the calling agent must check it before use.
Stdout is the answer only (use --json for a full receipt). Exit codes:
0 ok, 2 usage error, 3 every backend failed (details on stderr).

Pure Python stdlib. No keys are needed for local backends; if HELIX_INFERENCE_API_KEY
is set it is sent as ``x-api-key`` to a loopback router only, and never printed or
stored in receipts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Shape translation lives in the bridge; this script only does transport + failover.
from qwen_learning.anthropic_bridge import (  # noqa: E402
    anthropic_to_openai_request,
    openai_to_anthropic_response,
)

DEFAULT_ROUTER = "http://127.0.0.1:8787"
DEFAULT_BACKENDS = "http://127.0.0.1:8000,http://192.168.68.63:8091"
DEFAULT_MODEL = "qwen4-35b-a3b"
ROUTER_MODEL = "helix-local"
DEFAULT_TIMEOUT = 900.0
MAX_FILE_BYTES = 400 * 1024

ENV_BACKENDS = "HELIX_LOCAL_AGENT_BACKENDS"
ENV_ROUTER = "HELIX_LOCAL_AGENT_ROUTER"
ENV_API_KEY = "HELIX_INFERENCE_API_KEY"

EXIT_OK = 0
EXIT_USAGE = 2
EXIT_ALL_FAILED = 3

_UNSET: Any = object()  # sentinel: "use env var / built-in default"
_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)

# Local backends must never go through an HTTP(S)_PROXY from the environment.
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class LocalAgentError(RuntimeError):
    """Raised when every backend fails. ``attempts`` lists ``{url, error}`` dicts."""

    def __init__(self, message: str, attempts: list[dict[str, str]]) -> None:
        super().__init__(message)
        self.attempts = attempts


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _split_csv(value: str | None) -> list[str]:
    return [p.strip().rstrip("/") for p in (value or "").split(",") if p.strip()]


def _split_think(content: str) -> tuple[str, str]:
    """Return ``(answer, thinking)`` after removing ``<think>`` blocks from content."""
    thoughts = [m.strip() for m in _THINK_RE.findall(content)]
    answer = _THINK_RE.sub("", content)
    # Qwen templates often pre-open <think> in the prompt, so only "</think>" appears.
    if "</think>" in answer.lower():
        idx = answer.lower().index("</think>")
        thoughts.append(answer[:idx].strip())
        answer = answer[idx + len("</think>"):]
    elif "<think>" in answer.lower():
        # Unclosed block (truncated generation): everything after it is thinking.
        idx = answer.lower().index("<think>")
        thoughts.append(answer[idx + len("<think>"):].strip())
        answer = answer[:idx]
    return answer.strip(), "\n\n".join(t for t in thoughts if t)


def _is_loopback(url: str) -> bool:
    return url.split("://", 1)[-1].split("/", 1)[0].rsplit(":", 1)[0] in ("127.0.0.1", "localhost", "[::1]")


def _post_json(url: str, body: dict[str, Any], headers: dict[str, str], timeout: float) -> dict[str, Any]:
    data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    hdrs = {"Content-Type": "application/json", **headers}
    req = urllib.request.Request(url, data=data, method="POST", headers=hdrs)
    try:
        with _OPENER.open(req, timeout=timeout) as resp:
            raw = resp.read()
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", "replace").strip()[:200]
        except Exception:  # pragma: no cover - best effort only
            pass
        raise RuntimeError(f"HTTP {exc.code}" + (f": {detail}" if detail else "")) from None
    try:
        obj = json.loads(raw)
    except ValueError as exc:
        raise RuntimeError(f"malformed JSON response: {exc}") from None
    if not isinstance(obj, dict):
        raise RuntimeError("malformed response: JSON body is not an object")
    return obj


def _call_backend(
    mode: str, url: str, anth_req: dict[str, Any], model: str, timeout: float
) -> tuple[str, str, int, int, str]:
    """One attempt. Returns (text, thinking, in_tok, out_tok, stop_reason).

    ``anth_req`` is an Anthropic-shaped request (the single request format). The router
    gets it as-is; direct backends get ``anthropic_to_openai_request(anth_req)`` and the
    reply is mapped back with ``openai_to_anthropic_response``, so one parser serves both.
    max_tokens=0 is omitted by the bridge itself (repo convention).
    """
    if mode == "router":
        headers = {"anthropic-version": "2023-06-01"}
        key = os.environ.get(ENV_API_KEY)
        if key and _is_loopback(url):
            headers["x-api-key"] = key
        msg = _post_json(url + "/v1/messages", anth_req, headers, timeout)
    else:
        oa_req = anthropic_to_openai_request(anth_req, local_model=model)
        oa_resp = _post_json(url + "/v1/chat/completions", oa_req, {}, timeout)
        if not isinstance(oa_resp.get("choices"), list) or not oa_resp["choices"]:
            raise RuntimeError("malformed response: missing choices")
        msg = openai_to_anthropic_response(oa_resp, requested_model=model)

    blocks = msg.get("content")
    if not isinstance(blocks, list):
        raise RuntimeError("malformed response: missing content list")
    texts = [str(b.get("text") or "") for b in blocks if isinstance(b, dict) and b.get("type") == "text"]
    thoughts = [str(b.get("thinking") or "") for b in blocks if isinstance(b, dict) and b.get("type") == "thinking"]
    answer, inline = _split_think("".join(texts))
    thoughts.append(inline)
    usage = msg.get("usage") if isinstance(msg.get("usage"), dict) else {}
    return (
        answer,
        "\n\n".join(t.strip() for t in thoughts if t.strip()),
        int(usage.get("input_tokens") or 0),
        int(usage.get("output_tokens") or 0),
        str(msg.get("stop_reason") or ""),
    )


def ask_local(
    prompt: str,
    *,
    system: str | None = None,
    max_tokens: int = 0,
    backends: list[str] | None = None,
    router: str | None = _UNSET,
    timeout: float = DEFAULT_TIMEOUT,
    model: str = DEFAULT_MODEL,
    show_thinking: bool = False,
) -> dict[str, Any]:
    """Send ``prompt`` to the local model and return a receipt dict.

    ``router``: unset -> env ``HELIX_LOCAL_AGENT_ROUTER`` or the default router;
    ``None`` -> skip the router. ``backends``: None -> env
    ``HELIX_LOCAL_AGENT_BACKENDS`` or the defaults. ``max_tokens=0`` means unbounded
    (field omitted from the request). Raises ``LocalAgentError`` if all backends fail.

    Receipt keys: text, backend, mode ("router"|"direct"), latency_s, input_tokens,
    output_tokens, prompt_sha256 (of ``prompt``), response_sha256 (of ``text``),
    attempts ([{url, error}]), model, stop_reason, plus ``thinking`` only when
    ``show_thinking`` is true. Keys/credentials are never included.
    """
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a non-empty string")
    if max_tokens < 0:
        raise ValueError("max_tokens must be >= 0 (0 = unbounded)")

    if router is _UNSET:
        router = os.environ.get(ENV_ROUTER) or DEFAULT_ROUTER
    if backends is None:
        backends = _split_csv(os.environ.get(ENV_BACKENDS) or DEFAULT_BACKENDS)
    else:
        backends = [b.strip().rstrip("/") for b in backends if b and b.strip()]

    plan: list[tuple[str, str]] = []
    if router:
        plan.append(("router", router.strip().rstrip("/")))
    plan.extend(("direct", b) for b in backends)
    if not plan:
        raise ValueError("no backends configured (router disabled and no direct backends)")

    anth_req: dict[str, Any] = {
        "model": ROUTER_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
    }
    if system:
        anth_req["system"] = system
    if max_tokens > 0:
        anth_req["max_tokens"] = max_tokens

    attempts: list[dict[str, str]] = []
    for mode, url in plan:
        t0 = time.monotonic()
        try:
            text, thinking, tin, tout, stop = _call_backend(mode, url, anth_req, model, timeout)
        except Exception as exc:  # connection error, timeout, HTTP error, bad JSON
            reason = getattr(exc, "reason", None)
            msg = str(exc) or type(exc).__name__
            if reason is not None:
                msg = f"{type(exc).__name__}: {reason}"
            attempts.append({"url": url, "error": msg})
            continue
        receipt: dict[str, Any] = {
            "text": text,
            "backend": url,
            "mode": mode,
            "latency_s": round(time.monotonic() - t0, 3),
            "input_tokens": tin,
            "output_tokens": tout,
            "prompt_sha256": _sha256(prompt),
            "response_sha256": _sha256(text),
            "attempts": attempts,
            "model": ROUTER_MODEL if mode == "router" else model,
            "stop_reason": stop,
        }
        if show_thinking:
            receipt["thinking"] = thinking
        return receipt

    detail = "; ".join(f"{a['url']}: {a['error']}" for a in attempts)
    raise LocalAgentError(f"all {len(attempts)} backend(s) failed: {detail}", attempts)


def _fence_for(content: str) -> str:
    longest = max((len(m) for m in re.findall(r"`+", content)), default=0)
    return "`" * max(3, longest + 1)


def _read_stdin() -> str:
    buf = getattr(sys.stdin, "buffer", None)
    if buf is not None:
        return buf.read().decode("utf-8-sig", "replace")
    return sys.stdin.read()


def _build_prompt(prompt: str, files: list[str]) -> str:
    parts = [prompt.strip()] if prompt.strip() else []
    total = 0
    for name in files:
        path = Path(name)
        try:
            data = path.read_bytes()
        except OSError as exc:
            raise ValueError(f"cannot read --file {name}: {exc.strerror or exc}") from None
        total += len(data)
        if total > MAX_FILE_BYTES:
            raise ValueError(
                f"--file contents exceed the {MAX_FILE_BYTES // 1024} KB limit (stopped at {name}); "
                "trim or split the input"
            )
        content = data.decode("utf-8-sig", "replace")
        fence = _fence_for(content)
        parts.append(f"### File: {name}\n{fence}\n{content.rstrip()}\n{fence}")
    return "\n\n".join(parts)


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="local_agent.py",
        description="Send a prompt to the local Qwen model and print the answer (unverified draft!).",
    )
    ap.add_argument("prompt", nargs="?", default=None, help="Prompt text; omit or use '-' to read stdin.")
    ap.add_argument("--system", default=None, help="Optional system prompt.")
    ap.add_argument("--file", action="append", default=[], metavar="PATH",
                    help="Append a file's contents to the prompt (repeatable; 400 KB total cap).")
    ap.add_argument("--max-tokens", type=int, default=0, help="Max output tokens; 0 (default) = unbounded.")
    grp = ap.add_mutually_exclusive_group()
    grp.add_argument("--router", default=None, metavar="URL",
                     help=f"Router URL (env {ENV_ROUTER}; default {DEFAULT_ROUTER}).")
    grp.add_argument("--no-router", action="store_true", help="Skip the router, use direct backends only.")
    ap.add_argument("--backends", default=None, metavar="CSV",
                    help=f"Direct OpenAI-compatible backends (env {ENV_BACKENDS}; default {DEFAULT_BACKENDS}).")
    ap.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT, help="Per-backend timeout in seconds (default 900).")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="Model name for direct backends.")
    ap.add_argument("--json", action="store_true", help="Print the full receipt as JSON instead of just the answer.")
    ap.add_argument("--show-thinking", action="store_true", help="Include the model's reasoning (receipt 'thinking').")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = _build_parser()
    try:
        args = ap.parse_args(argv)
    except SystemExit as exc:  # argparse: 0 for --help, 2 for usage errors
        return int(exc.code) if isinstance(exc.code, int) else EXIT_USAGE

    def usage_error(msg: str) -> int:
        print(f"local_agent: error: {msg}", file=sys.stderr)
        return EXIT_USAGE

    if args.max_tokens < 0:
        return usage_error("--max-tokens must be >= 0")
    if args.timeout <= 0:
        return usage_error("--timeout must be > 0")

    prompt = args.prompt
    if prompt is None or prompt == "-":
        is_tty = bool(getattr(sys.stdin, "isatty", lambda: False)())
        if is_tty and not args.file:
            return usage_error("no prompt given (pass PROMPT, '-' with piped stdin, or --file)")
        prompt = "" if is_tty else _read_stdin()
    try:
        full_prompt = _build_prompt(prompt, args.file)
    except ValueError as exc:
        return usage_error(str(exc))
    if not full_prompt.strip():
        return usage_error("prompt is empty")

    router: Any = None if args.no_router else (args.router if args.router else _UNSET)
    backends = _split_csv(args.backends) if args.backends is not None else None
    if args.no_router and backends is None and not _split_csv(os.environ.get(ENV_BACKENDS) or DEFAULT_BACKENDS):
        return usage_error("no backends configured")

    try:
        receipt = ask_local(
            full_prompt,
            system=args.system,
            max_tokens=args.max_tokens,
            backends=backends,
            router=router,
            timeout=args.timeout,
            model=args.model,
            show_thinking=args.show_thinking,
        )
    except LocalAgentError as exc:
        print("local_agent: all backends failed:", file=sys.stderr)
        for a in exc.attempts:
            print(f"  - {a['url']}: {a['error']}", file=sys.stderr)
        return EXIT_ALL_FAILED
    except ValueError as exc:
        return usage_error(str(exc))

    if args.json:
        print(json.dumps(receipt, ensure_ascii=False, indent=2))
    else:
        if args.show_thinking and receipt.get("thinking"):
            print(f"<thinking>\n{receipt['thinking']}\n</thinking>\n")
        print(receipt["text"])
        if not receipt["text"].strip():
            print(
                f"local_agent: warning: empty answer (stop_reason={receipt['stop_reason'] or 'unknown'}); "
                "try a larger --max-tokens or --show-thinking",
                file=sys.stderr,
            )
    return EXIT_OK


def _setup_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
        except Exception:
            pass


if __name__ == "__main__":
    _setup_stdio()
    raise SystemExit(main())
