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

Interns (the supported way for agents to use the local model): add ``--intern``. That
selects no router, backends from env HELIX_INTERN_BACKENDS (default http://127.0.0.1:18091,
the Spark tunnel), --max-tokens 2048, --timeout 300, and a cross-process lock in the temp
dir (env HELIX_INTERN_LOCK overrides the path) so only ONE intern request runs at a time;
others wait up to --timeout, then exit 3. Thinking is OFF by default for interns
(chat_template_kwargs.enable_thinking=false; override with --intern-thinking on); an empty answer
that stopped on the token limit is retried once with max_tokens doubled (cap 8192).

Output is an UNVERIFIED local draft: the calling agent must check it before use.
Stdout is the answer only (use --json for a full receipt). Exit codes:
0 ok, 2 usage error, 3 every backend failed (details on stderr).

Pure Python stdlib. No keys are needed for local backends; if HELIX_INFERENCE_API_KEY
is set it is sent as ``x-api-key`` to a loopback router only, and never printed or
stored in receipts.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Transport, shapes, <think> splitting, failover and receipts live in the ONE inference
# backend contract (qwen_learning/inference_backend.py); this script is only CLI glue.
from qwen_learning.inference_backend import (  # noqa: E402
    AllBackendsFailed,
    AnthropicMessagesHTTPBackend,
    BackendPool,
    ChatRequest,
    OpenAICompatHTTPBackend,
    ROUTER_MODEL,
    sha256_text as _sha256,
    split_csv_urls as _split_csv,
    split_think as _split_think,
)

DEFAULT_ROUTER = "http://127.0.0.1:8787"
DEFAULT_BACKENDS = "http://127.0.0.1:8000,http://192.168.68.63:8091"
DEFAULT_MODEL = "qwen4-35b-a3b"
DEFAULT_TIMEOUT = 900.0
MAX_FILE_BYTES = 400 * 1024

ENV_BACKENDS = "HELIX_LOCAL_AGENT_BACKENDS"
ENV_ROUTER = "HELIX_LOCAL_AGENT_ROUTER"
ENV_API_KEY = "HELIX_INFERENCE_API_KEY"

# --intern preset: local-model interns hit ONLY the Spark tunnel, one request at a time.
ENV_INTERN_BACKENDS = "HELIX_INTERN_BACKENDS"
ENV_INTERN_LOCK = "HELIX_INTERN_LOCK"
DEFAULT_INTERN_BACKENDS = "http://127.0.0.1:18091"
INTERN_MAX_TOKENS = 2048
INTERN_TIMEOUT = 300.0
RETRY_MAX_TOKENS_CAP = 8192  # empty-and-truncated answers are retried once, doubling max_tokens up to this

EXIT_OK = 0
EXIT_USAGE = 2
EXIT_ALL_FAILED = 3

_UNSET: Any = object()  # sentinel: "use env var / built-in default"


class LocalAgentError(AllBackendsFailed):
    """Raised when every backend fails. ``attempts`` lists ``{url, error}`` dicts."""


class InternLockTimeout(RuntimeError):
    """Another intern request held the lock for the whole wait budget."""


def _intern_lock_path() -> Path:
    override = os.environ.get(ENV_INTERN_LOCK)
    return Path(override) if override else Path(tempfile.gettempdir()) / "helix_intern_request.lock"


@contextlib.contextmanager
def intern_lock(timeout: float, path: Path | None = None, poll: float = 0.1):
    """Cross-process exclusive lock (OS file lock: released automatically if the holder dies).

    Waits up to ``timeout`` seconds, then raises ``InternLockTimeout``.
    """
    lock_path = path or _intern_lock_path()
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(lock_path), os.O_RDWR | os.O_CREAT, 0o666)
    locked = False
    try:
        if os.name == "nt":
            import msvcrt

            def _try() -> bool:
                try:
                    os.lseek(fd, 0, os.SEEK_SET)
                    msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                    return True
                except OSError:
                    return False

            def _release() -> None:
                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            def _try() -> bool:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    return True
                except OSError:
                    return False

            def _release() -> None:
                fcntl.flock(fd, fcntl.LOCK_UN)

        deadline = time.monotonic() + max(0.0, timeout)
        while not _try():
            if time.monotonic() >= deadline:
                raise InternLockTimeout(
                    f"another intern request still holds {lock_path} after {timeout:g}s"
                )
            time.sleep(poll)
        locked = True
        yield lock_path
    finally:
        if locked:
            try:
                _release()
            except OSError:  # pragma: no cover
                pass
        os.close(fd)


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
    thinking: bool | None = None,
    retry_empty_length: bool = False,
) -> dict[str, Any]:
    """Send ``prompt`` to the local model and return a receipt dict.

    ``router``: unset -> env ``HELIX_LOCAL_AGENT_ROUTER`` or the default router;
    ``None`` -> skip the router. ``backends``: None -> env
    ``HELIX_LOCAL_AGENT_BACKENDS`` or the defaults. ``max_tokens=0`` means unbounded
    (field omitted from the request). Raises ``LocalAgentError`` if all backends fail.

    Receipt keys: text, backend, mode ("router"|"direct"), latency_s, input_tokens,
    output_tokens, prompt_sha256 (of ``prompt``), response_sha256 (of ``text``),
    attempts ([{url, error}]), model, stop_reason, request_sha256, tool_calls /
    prefill_tps / decode_tps when present, ``max_tokens_retry`` ({from, to}) when the
    empty-answer retry fired, plus ``thinking`` only when
    ``show_thinking`` is true. Keys/credentials are never included.

    ``thinking``: None -> server default; False/True -> ``chat_template_kwargs.enable_thinking``.
    ``retry_empty_length``: if the answer is empty and the model stopped on the token limit,
    retry ONCE with ``max_tokens`` doubled (capped at ``RETRY_MAX_TOKENS_CAP``), noting it on stderr.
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

    plan: list[Any] = []
    if router:
        plan.append(AnthropicMessagesHTTPBackend(router, model=ROUTER_MODEL, timeout=timeout))
    plan.extend(OpenAICompatHTTPBackend(b, model=model, timeout=timeout) for b in backends)
    if not plan:
        raise ValueError("no backends configured (router disabled and no direct backends)")

    pool = BackendPool(plan)

    def _chat(limit: int):
        request = ChatRequest.from_prompt(prompt, system=system, max_tokens=limit, thinking=thinking)
        try:
            return pool.chat(request)
        except AllBackendsFailed as exc:
            raise LocalAgentError(str(exc), exc.attempts) from None

    receipt = _chat(max_tokens)
    retry: dict[str, int] | None = None
    if (
        retry_empty_length
        and not receipt.text.strip()
        and receipt.stop_reason in ("max_tokens", "length")
        and 0 < max_tokens < RETRY_MAX_TOKENS_CAP
    ):
        bigger = min(max_tokens * 2, RETRY_MAX_TOKENS_CAP)
        print(
            f"local_agent: empty answer at max_tokens={max_tokens} (stop_reason={receipt.stop_reason}); "
            f"retrying once with max_tokens={bigger}",
            file=sys.stderr,
        )
        retry = {"from": max_tokens, "to": bigger}
        receipt = _chat(bigger)
    out = receipt.to_dict(include_thinking=show_thinking)
    if retry:
        out["max_tokens_retry"] = retry
    return out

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
    ap.add_argument("--max-tokens", type=int, default=None,
                    help="Max output tokens; 0 = unbounded (default 0; 2048 with --intern).")
    grp = ap.add_mutually_exclusive_group()
    grp.add_argument("--router", default=None, metavar="URL",
                     help=f"Router URL (env {ENV_ROUTER}; default {DEFAULT_ROUTER}).")
    grp.add_argument("--no-router", action="store_true", help="Skip the router, use direct backends only.")
    ap.add_argument("--backends", default=None, metavar="CSV",
                    help=f"Direct OpenAI-compatible backends (env {ENV_BACKENDS}; default {DEFAULT_BACKENDS}).")
    ap.add_argument("--timeout", type=float, default=None,
                    help="Per-backend timeout in seconds (default 900; 300 with --intern, also the lock wait).")
    ap.add_argument("--intern-thinking", choices=["on", "off"], default=None,
                    help="With --intern: Qwen thinking mode (default off, so the token budget goes to the answer).")
    ap.add_argument("--intern", action="store_true",
                    help=f"Local-model intern preset: no router; backends from env {ENV_INTERN_BACKENDS} or "
                         f"{DEFAULT_INTERN_BACKENDS}; --max-tokens {INTERN_MAX_TOKENS}; --timeout {INTERN_TIMEOUT:g}; "
                         "one request at a time across processes (lock file in the temp dir).")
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

    if args.intern:
        if args.router:
            return usage_error("--intern never uses the router")
        args.no_router = True
        if args.backends is None:
            args.backends = os.environ.get(ENV_INTERN_BACKENDS) or DEFAULT_INTERN_BACKENDS
        if args.max_tokens is None:
            args.max_tokens = INTERN_MAX_TOKENS
        if args.timeout is None:
            args.timeout = INTERN_TIMEOUT
    elif args.intern_thinking is not None:
        return usage_error("--intern-thinking requires --intern")
    thinking: bool | None = (args.intern_thinking == "on") if args.intern else None
    if args.max_tokens is None:
        args.max_tokens = 0
    if args.timeout is None:
        args.timeout = DEFAULT_TIMEOUT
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

    def _run() -> dict[str, Any]:
        return ask_local(
            full_prompt,
            system=args.system,
            max_tokens=args.max_tokens,
            backends=backends,
            router=router,
            timeout=args.timeout,
            model=args.model,
            show_thinking=args.show_thinking,
            thinking=thinking,
            retry_empty_length=args.intern,
        )

    try:
        if args.intern:
            with intern_lock(args.timeout):
                receipt = _run()
        else:
            receipt = _run()
    except InternLockTimeout as exc:
        print(f"local_agent: {exc}", file=sys.stderr)
        return EXIT_ALL_FAILED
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
