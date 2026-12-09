"""Optional loopback web interface. It never manages the upstream model process."""

import hmac
import json
import os
import queue
import secrets
import socket
import sqlite3
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, urlsplit


from .client import MAX_PROMPT_CHARS
from .research_scheduler import ResearchBusy, ResearchScheduler

MAX_BODY_BYTES = 8388608  # 8 MiB so 4 MiB voice audio survives base64 JSON inflation
MAX_INGEST_BODY_BYTES = 24 * 1024 * 1024  # 24 MiB JSON body for up to 16 MiB audio/video uploads on /api/omni/ingest
import re as _re
_CHAT_ID_RE = _re.compile(r"^[A-Za-z0-9_-]{1,64}$")
# A chat message is a command only when it starts (after any leading spaces)
# with a slash and a lower-case word. A file path or a fraction also starts
# with a slash, and those are ordinary messages for the model.
_COMMAND_RE = _re.compile(r"\s*/[a-z]+(?:\s|$)")


def _env_context_tokens():
    """HELIX_MODEL_MAX_CONTEXT_TOKENS or 0 (off). The honest chars/4
    estimate drives the widened caps; the measured /tokenize budget in
    client.py stays authoritative for output room."""
    try:
        return max(0, int(os.environ.get("HELIX_MODEL_MAX_CONTEXT_TOKENS", "0")))
    except ValueError:
        return 0


def _chat_limits():
    # No practical message/character cap: the measured /tokenize budget in
    # client.py is authoritative and the Spark advertises the full 1M context.
    return 100_000, 100_000_000


def _script_json(value):
    return json.dumps(value).replace("<", "\\u003c")


LOCK_FREE_POSTS = frozenset({"/api/research", "/api/user/login", "/api/user/register", "/api/user/logout",
                             "/api/chats", "/api/voice/speak", "/api/voice/transcribe", "/api/voice/identity", "/api/comfyui",
                             "/api/omni/generate", "/api/omni/ingest", "/api/settings", "/api/tool-doc", "/api/user/magic", "/api/mail",
                             "/api/chat-stop", "/api/autonomy", "/api/team",
                             "/api/memory/search", "/api/memory/remember", "/api/memory/forget"})

# The page token is printed into the page, so everyone who can open the page
# holds it. Until the first account exists (or with multiuser off) that token
# is the legacy operator and every endpoint behaves as it always has. Once
# people sign in, OPEN_PATHS still answer without a session, a signed-in
# member may use MEMBER_GETS and MEMBER_POSTS, and every other endpoint needs
# an operator. Handlers that check the role themselves keep doing so.
OPEN_PATHS = frozenset({"/api/user/me", "/api/user/login", "/api/user/register", "/api/user/logout",
                        "/api/user/magic"})
MEMBER_GETS = frozenset({"/api/chats", "/api/status", "/api/metrics", "/api/tools", "/api/learned",
                         "/api/adapters", "/api/ui-extensions", "/api/extensions", "/api/projects",
                         "/api/company", "/api/team", "/api/team/feed", "/api/team/transcript",
                         "/api/team/stream", "/api/autonomy", "/api/tool-policy", "/api/research",
                         "/api/memory/stats", "/api/omni/status", "/api/omni/controls",
                         "/api/voice/identity"})
MEMBER_POSTS = frozenset({"/api/chat", "/api/chat-stream", "/api/chat-stop", "/api/chats", "/api/memory/search",
                          "/api/voice/transcribe", "/api/voice/speak", "/api/tool-doc", "/api/comfyui",
                          "/api/company", "/api/team", "/api/autonomy", "/api/tool-policy", "/api/geometry",
                          "/api/omni/chat", "/api/omni/generate", "/api/omni/ingest"})
# Slash commands a member may type. They act on that person's own chat folder
# or only read; the rest change what HELIX has learned or reach other machines.
MEMBER_COMMANDS = frozenset({"/help", "/clear", "/compact", "/status", "/tools", "/tool", "/quantum",
                             "/search", "/goals", "/note", "/mail", "/brain", "/bench"})
FORWARDED_HEADERS = ("x-forwarded-for", "forwarded", "x-real-ip", "x-forwarded-host", "via")

POST_PATHS = {"/api/job", "/api/job-stream", "/api/solve", "/api/auto", "/api/chat", "/api/rollback",
              "/api/chat-stream", "/api/chat-stop", "/api/vision", "/api/mcp",
              "/api/voice/transcribe", "/api/voice/speak", "/api/voice/identity",
              "/api/exec/request", "/api/exec/result", "/api/tool-doc",
              "/api/organism", "/api/memory/search", "/api/memory/remember", "/api/memory/forget",
              "/api/geometry", "/api/compact", "/api/policy",
              "/api/agent/goals", "/api/agent/action",
              "/api/neverending", "/api/autopilot", "/api/converse",
              "/api/backup", "/api/restore", "/api/schedule", "/api/game-study",
               "/api/projects", "/api/wallet",
              "/api/user/login", "/api/user/register", "/api/user/logout", "/api/user/magic", "/api/mail",
              "/api/comfyui", "/api/chats", "/api/omni/chat", "/api/omni/generate", "/api/omni/ingest",
              "/api/settings", "/api/company", "/api/team", "/api/autonomy", "/api/research", "/api/tool-policy"}


UI_PATH = Path(__file__).with_name("ui.html")
GEOMETRY_UI_PATH = Path(__file__).with_name("geometry_ui.html")


def _reject_constant(value):
    raise ValueError("Non-finite JSON numbers are not supported")


def _no_duplicate_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON fields are not supported")
        result[key] = value
    return result


class _LoginRequired(Exception):
    """The request needs a valid local user session."""


class _LoginFailed(Exception):
    """The supplied username/password did not match."""


class _LoginThrottled(Exception):
    """Too many failed sign-ins from this remote; retry later."""

    def __init__(self, retry_after):
        self.retry_after = int(max(1, retry_after))
        super().__init__("Too many failed sign-in attempts; retry later.")


class _Forbidden(Exception):
    """The current session role cannot perform this action."""


class _RateLimited(Exception):
    """The per-identity chat rate limit is exhausted."""

    def __init__(self, retry_after, limit):
        super().__init__("chat rate limit exceeded")
        self.retry_after = int(retry_after)
        self.limit = int(limit)


def _header_value(headers, name):
    """Case-insensitive header lookup for the in-process handler."""
    target = str(name).lower()
    for key, value in (headers or {}).items():
        if str(key).lower() == target:
            return str(value)
    return ""


class ServiceApp:
    """Pure request handler, testable without opening sockets."""

    def __init__(self, workflow, port=8092, token=None, remote_ok=False,
                 allow_model_weight_writes=False):
        self.workflow = workflow
        # Stateful jobs can temporarily swap workflow.client under their busy
        # lock. Concurrent benchmark requests always route from the startup client.
        self._inference_client = getattr(workflow, "client", None)
        self.inference_busy = threading.Event()
        self._inference_count = 0
        self._inference_lock = threading.Lock()
        self.port = port
        self.token = token or secrets.token_urlsafe(32)
        self.remote_ok = remote_ok
        self.allow_model_weight_writes = allow_model_weight_writes
        self.lock = threading.Lock()
        self._geometry_engine = None
        self._research = None
        self._research_lock = threading.Lock()
        self._login_failures = {}
        self._login_lock = threading.Lock()
        self._magic_requests = {}
        # Creating an account decides who the first operator is: one at a time.
        self._account_lock = threading.Lock()
        # Replies being streamed right now: stream id -> (cancel, owner name,
        # legacy flag). POST /api/chat-stop looks a reply up here.
        self._live_turns = {}
        self._live_turns_lock = threading.Lock()
        self._memory_lock = threading.Lock()
        self._omni_orchestrator = None
        self._omni_lock = threading.Lock()
        self._foreground_token = None
        self._active_instance = "helix"
        self._rate_limiter = None
        self._service_metrics = None
        self._live_ab = None
        try:
            from .model_router import MultiModelRouter
            self._router = MultiModelRouter.from_env()
        except Exception:
            self._router = None  # routing is an armed-only feature
        self._routed_clients = {}

    def handle(self, method, path, headers, body=b"", remote=None, local=None):
        headers = {key.lower(): value for key, value in headers.items()}
        # The address this request arrived on, from the socket and never
        # from the client: emailed sign-in links are built from it.
        headers.pop("x-helix-local", None)
        if isinstance(local, str) and local:
            headers["x-helix-local"] = local
        host = headers.get("host", "")
        if not self.remote_ok and host not in {f"127.0.0.1:{self.port}", f"localhost:{self.port}"}:
            return self._json(403, {"error": "Invalid local Host"})
        if headers.get("origin") not in {None, f"http://{host}"}:
            return self._json(403, {"error": "Cross-origin requests are disabled"})
        if headers.get("sec-fetch-site") not in {None, "same-origin", "none"}:
            return self._json(403, {"error": "Cross-site requests are disabled"})
        if path.startswith("/v1/"):
            return self._inference(method, urlsplit(path).path, headers, body)
        if method == "GET" and path.partition("?")[0] == "/":
            # (a query is allowed: an emailed sign-in link is /?magic=..., and
            # the page itself, not this handler, trades that token in)
            count, chars = _chat_limits()
            model = getattr(self._inference_client, "model", "")
            feats = self._chat_features()
            limits = {"max_messages": count, "max_chars": chars, "max_body_bytes": MAX_BODY_BYTES,
                      "default_model": model if isinstance(model, str) else "",
                      "model_routing": self._router is not None,
                      "omni_chat": bool(feats.get("omni_chat")),
                      "context_tokens": _env_context_tokens(),
                      "features": feats}
            page = UI_PATH.read_text(encoding="utf-8").replace("__CHAT_LIMITS__", _script_json(limits))
            return 200, "text/html; charset=utf-8", page.replace("__TOKEN__", _script_json(self.token)).encode()
        if method == "GET" and path == "/geometry":
            page = GEOMETRY_UI_PATH.read_text(encoding="utf-8").replace("__TOKEN__", _script_json(self.token))
            return 200, "text/html; charset=utf-8", page.encode()
        if method == "GET" and path == "/team":
            from . import team_api
            return 200, "text/html; charset=utf-8", team_api.render_team_ui(self.token).encode()
        if method == "GET" and path == "/health":
            return self._json(200, {"status": "ok", "upstream_status": "not_checked", "native_weights_changed": False})
        if not hmac.compare_digest(
            headers.get("x-qwen-token", "").encode("utf-8", "surrogatepass"),
            self.token.encode("utf-8"),
        ):
            return self._json(403, {"error": "Missing or invalid session token"})
        rate_key = f"ip:{remote}" if remote else self.token
        if self._rate_limited(rate_key):
            return self._json(429, {"error": "Rate limit exceeded; wait for the bucket to refill"})
        self._metric("requests_total")
        clean_route = path.partition("?")[0]
        if clean_route in ("/metrics", "/health") or clean_route.startswith(("/api/", "/v1/")):
            safe_metric = _re.sub(r"[^a-zA-Z0-9_]", "_", clean_route.strip("/"))[:64]
            self._metric("requests_" + (safe_metric or "root"))
        else:
            self._metric("requests_other")
        denied = self._access_denied(method, path.partition("?")[0], headers, remote)
        if denied is not None:
            self._metric("failures_total")
            return denied
        if method == "GET" and path == "/metrics":
            from .ops import Metrics
            text = Metrics(self).render()
            if self._service_metrics is not None:
                counters = [f"helix_service_{name.replace('.', '_').replace('-', '_')} {value}"
                            for name, value in sorted(self._service_metrics.snapshot().items())]
                text += "\n" + "\n".join(counters) + "\n"
            return 200, "text/plain; version=0.0.4; charset=utf-8", text.encode()
        if method == "GET" and path.split("?")[0] == "/api/exec/poll":
            from .remote_exec import poll
            return self._json(200, poll(Path(self.workflow.state_dir), target="ui"))
        if method == "GET" and path == "/api/metrics":
            return self._json(200, (self._service_metrics.snapshot()
                                    if self._service_metrics is not None else {}))
        if method == "GET" and path.startswith("/api/audit"):
            from .audit import read_audit
            tail = 100
            for part in urlsplit(path).query.split("&"):
                if part.startswith("tail="):
                    try:
                        tail = int(part[len("tail="):])
                    except ValueError:
                        return self._json(400, {"error": "tail must be an integer"})
                    if not 1 <= tail <= 1000:
                        return self._json(400, {"error": "tail must be 1-1000"})
            try:
                events = read_audit(Path(self.workflow.state_dir), tail=tail)
            except (TypeError, OSError, ValueError):
                events = []  # no state dir: an honest empty trail
            return self._json(200, {"tail": tail, "events": events})
        if method == "GET" and path == "/api/tools":
            from .tool_docs import tool_index
            return self._json(200, {"tools": tool_index(), **self._chat_tool_catalog(headers)})
        if method == "GET" and path == "/api/projects":
            try:
                from .instances import list_instances, get_instance
                entries = list(list_instances())
                entries.append(get_instance("helix", default_state_dir=str(self.workflow.state_dir)))
                suggested = None
                try:
                    from .instances import name_suggestion
                    suggested = name_suggestion()
                except (ImportError, OSError, ValueError, TypeError):
                    suggested = None
                return self._json(200, {"instances": entries,
                                        "active": self._active_instance,
                                        "suggested_name": suggested,
                                        "note": "a new instance is a named raw (unlearned) organism; omit the name to accept the suggested one. Fresh instances start blank; selection affects state resolution for agent/memory/audit endpoints"})
            except (OSError, ValueError):
                return self._json(503, {"error": "Instance registry could not be read."})
        if method == "GET" and path == "/api/learned":
            from .learned import ledger
            try:
                return self._json(200, ledger(self.workflow.state_dir))
            except (OSError, ValueError, TypeError):
                return self._json(503, {"error": "Learned ledger could not be read."})
        if method == "GET" and path == "/api/adapters":
            # Read-only on purpose: evaluation needs a live server with the GGUF
            # preloaded, and activation/rollback are operator-run llama.cpp
            # restarts with observed launch/health evidence. There is no
            # activation/evaluate POST here, and this endpoint never touches
            # global adapter settings or the model process.
            from .adapters import status as adapter_status
            try:
                return self._json(200, adapter_status(self.workflow.state_dir))
            except (OSError, ValueError, TypeError):
                return self._json(503, {"error": "Adapter registry could not be read."})
        if method == "GET" and path == "/api/ui-extensions":
            try:
                from . import extensions
                panels = extensions.ui_panels(Path(self.workflow.state_dir))
            except (ImportError, OSError, ValueError, TypeError):
                return self._json(503, {"error": "Agent extension registry could not be read."})
            return self._json(200, {"panels": panels})
        if method == "GET" and path == "/api/extensions":
            try:
                from . import extensions
                summary = extensions.summary(Path(self.workflow.state_dir))
            except (ImportError, OSError, ValueError, TypeError):
                return self._json(503, {"error": "Agent extension registry could not be read."})
            return self._json(200, summary)
        if method == "GET" and path == "/api/wallet":
            from .wallet import Wallet
            try:
                return self._json(200, Wallet(Path(self.workflow.state_dir)).address())
            except ValueError as exc:
                return self._json(400, {"error": str(exc)[:300]})
            except OSError:
                return self._json(503, {"error": "The wallet state dir could not be accessed."})
        if method == "GET" and path == "/api/user/me":
            return self._json(200, self._me(headers))
        if method == "GET" and path.split("?")[0] == "/api/user/audit":
            try:
                identity = self._require_operator(headers)
            except _LoginRequired:
                return self._json(401, {"error": "Login required: send X-Qwen-User "
                                                 "and X-Qwen-Session."})
            except _Forbidden:
                return self._json(403, {"error": "This account is not an operator."})
            limit = 20
            for part in urlsplit(path).query.split("&"):
                if part.startswith("limit="):
                    try:
                        limit = int(part[len("limit="):])
                    except ValueError:
                        return self._json(400, {"error": "limit must be an integer"})
                    if not 1 <= limit <= 200:
                        return self._json(400, {"error": "limit must be 1-200"})
            users = self._user_module()
            state_dir = self._state_path()
            events = []
            cap = 0
            if users is not None:
                cap = int(getattr(users, "MAX_LOGIN_AUDIT_LINES", 0))
                if state_dir is not None:
                    try:
                        events = users.login_audit(state_dir, limit=limit)
                    except (OSError, ValueError, TypeError):
                        events = []
            return self._json(200, {"user": identity["name"], "events": events,
                                    "limit": limit, "cap": cap})
        if method == "GET" and path.split("?")[0] == "/api/chats":
            limit = 20
            for part in urlsplit(path).query.split("&"):
                if part.startswith("limit="):
                    try:
                        limit = int(part[len("limit="):])
                    except ValueError:
                        limit = 20
            try:
                payload = self._chats(headers, {"op": "list", "limit": limit})
            except _LoginRequired:
                return self._json(401, {"error": "Login required: send X-Qwen-User "
                                                 "and X-Qwen-Session."})
            except _Forbidden:
                return self._json(403, {"error": "This account is not an operator."})
            return self._json(200, payload)
        if method == "GET" and path == "/api/settings":
            try:
                from .settings import constraints, summary as settings_summary
                return self._json(200, {**settings_summary(Path(self.workflow.state_dir)), **constraints()})
            except (ImportError, OSError, ValueError, TypeError):
                return self._json(503, {"error": "Settings registry unavailable."})
        if method == "GET" and path == "/api/company":
            try:
                from . import company
                return self._json(200, company.status(Path(self.workflow.state_dir)))
            except (ImportError, OSError, ValueError, TypeError):
                return self._json(503, {"error": "Company coordination unavailable."})
        if method == "GET" and clean_route == "/api/team/stream":
            from . import team_api
            gen = (chunk.decode("utf-8") for chunk in team_api.stream_team_sse(Path(self.workflow.state_dir)))
            return 200, "text/event-stream; charset=utf-8", gen
        if method == "GET" and clean_route in ("/api/team", "/api/team/feed", "/api/team/transcript"):
            from . import team_api
            code, body = team_api.handle_team_get(Path(self.workflow.state_dir), path)
            return self._json(code, body)
        if method == "GET" and path.partition("?")[0] == "/api/research":
            try:
                self._require_identity(headers)
                args = parse_qs(urlsplit(path).query, keep_blank_values=True, max_num_fields=1)
                if set(args) - {"q"}:
                    raise ValueError("Research accepts only the q parameter")
                query = args.get("q", [""])[0].strip()
                if len(query) > 400:
                    raise ValueError("q must be at most 400 characters")
                return self._json(200, self._get_research().status(query))
            except _LoginRequired:
                return self._json(401, {"error": "Login required to view shared research."})
            except ValueError as exc:
                return self._json(400, {"error": str(exc)[:300]})
            except (OSError, sqlite3.Error):
                return self._json(503, {"error": "The research notebook could not be read."})
        if method == "GET" and path == "/api/autonomy":
            return self._json(200, self._autonomy_status())
        if method == "GET" and path == "/api/omni/controls":
            from .omni_media_heads import omni_controls_schema
            return self._json(200, omni_controls_schema())
        if method == "GET" and path == "/api/voice/identity":
            return self._json(200, self._voice_identity_status())
        if method == "GET" and path == "/api/omni/status":
            try:
                state_dir = self._state_path()
                gw_url = self._omni_gateway_url(state_dir)
                if gw_url:
                    st = self._proxy_omni_gateway("GET", "/api/omni/status", state_dir=state_dir, timeout=10.0)
                    st["routed_via"] = "dedicated_omni_gateway"
                    st["omni_gateway_url"] = gw_url
                    st["omni_chat_enabled"] = self._omni_chat_enabled(state_dir)
                    st["native_media_generation"] = True
                    return self._json(200, st)
                orch = self._get_omni_orchestrator()
                st = orch.status()
                st["routed_via"] = "in_process"
                st["omni_chat_enabled"] = self._omni_chat_enabled(state_dir)
                st["native_media_generation"] = True
                return self._json(200, st)
            except Exception as exc:  # noqa: BLE001
                return self._json(503, {"error": f"Omni runtime unavailable: {str(exc)[:200]}"})
        if method == "GET" and path == "/api/tool-policy":
            try:
                from . import tool_policy
                return self._json(200, tool_policy.summary(Path(self.workflow.state_dir)))
            except (ImportError, OSError, ValueError, TypeError):
                return self._json(503, {"error": "Tool policy unavailable."})
        if method == "GET" and path == "/api/status":
            try:
                from .arms import registered_kinds
                memory = vars(self.workflow).get("_memory") or vars(self.workflow).get("memory")
                return self._json(200, {"learning": self.workflow.learner.snapshot(),
                                       "memory": memory.stats() if memory is not None else None,
                                       "model": self.workflow.client.model,
                                       "upstream": self.workflow.client.base_url,
                                       "upstream_status": "not_checked",
                                       "capabilities": list(registered_kinds()),
                                       "service": {"streaming": True, "vision": True,
                                                   "voice": True, "mcp": True,
                                                   "omni_chat": self._omni_chat_enabled(self._state_path()),
                                                   "omni_gateway_configured": bool(self._omni_gateway_url(self._state_path())),
                                                   "live_ab": bool(os.environ.get("HELIX_AB_EXPERIMENT")),
                                                   "max_context_tokens": _env_context_tokens(),
                                                   "rate_limit_per_min": int(os.environ.get("HELIX_RATE_LIMIT_PER_MIN", "60"))},
                                        "activity": self._activity_snapshot(),
                                       "native_weights_changed": False})
            except (OSError, ValueError, TimeoutError, sqlite3.Error):
                return self._json(503, {"error": "Learning state could not be read. Check the state files and permissions."})
        if method == "GET" and path == "/api/memory/stats":
            try:
                return self._json(200, self._get_memory().stats())
            except (OSError, ValueError, TimeoutError, sqlite3.Error):
                return self._json(503, {"error": "Memory state could not be read."})
        if method != "POST" or path not in POST_PATHS:
            return self._json(404, {"error": "Unknown endpoint"})
        if headers.get("content-type", "").split(";", 1)[0].strip().lower() != "application/json":
            return self._json(415, {"error": "Use application/json"})
        body_limit = MAX_INGEST_BODY_BYTES if path == "/api/omni/ingest" else MAX_BODY_BYTES
        if len(body) > body_limit:
            return self._json(413, {"error": "Request body too large"})
        # Research controls have their own lock and must work while a chat
        # stream or solve job is in progress, including an immediate stop.
        # Sign-in, saved chats, voice, media status, settings, autonomy
        # settings, notes in memory and tool docs keep their own state under
        # their own locks, so they answer while a reply is streaming instead
        # of failing with "already running". Stopping a reply has to.
        use_chat_lock = path not in LOCK_FREE_POSTS
        if use_chat_lock and not self.lock.acquire(blocking=False):
            return self._json(409, {"error": "HELIX is busy with another request. Try again in a moment."})
        streamed = False
        try:
            payload = json.loads(body, parse_constant=_reject_constant, object_pairs_hook=_no_duplicate_keys)
            if not isinstance(payload, dict):
                raise ValueError("Request must be a JSON object")
            result = self._execute(path, payload, headers, remote)
            if hasattr(result, "__next__"):
                self._metric("streams_total")
                streamed = True
                return 200, "text/event-stream; charset=utf-8", self._guarded_stream(result)
            return self._json(200, result)
        except _LoginRequired:
            self._metric("failures_total")
            return self._json(401, {"error": "Login required: send X-Qwen-User and X-Qwen-Session."})
        except _LoginFailed as exc:
            self._metric("failures_total")
            return self._json(401, {"error": str(exc)[:200]})
        except _LoginThrottled as exc:
            self._metric("failures_total")
            return self._json(429, {"error": str(exc), "retry_after": exc.retry_after})
        except _Forbidden:
            self._metric("failures_total")
            return self._json(403, {"error": "This account is not an operator."})
        except ResearchBusy as exc:
            return self._json(409, {"error": str(exc)})
        except _RateLimited as exc:
            self._metric("failures_total")
            self._metric("chat_rate_limited_total")
            return self._json(429, {"error": "Chat rate limit exceeded; retry after "
                                             + str(exc.retry_after) + "s",
                                    "retry_after": exc.retry_after,
                                    "limit_per_min": exc.limit})
        except (ValueError, TypeError, KeyError, UnicodeDecodeError, RecursionError) as exc:
            self._metric("failures_total")
            return self._json(400, {"error": str(exc)[:300]})
        except (OSError, URLError, TimeoutError, sqlite3.Error) as exc:
            if isinstance(exc, HTTPError):
                try:
                    exc.close()
                except Exception:
                    pass
            self._metric("failures_total")
            return self._json(503, {"error": "The local model or state could not be accessed. Check the server and permissions."})
        except Exception:
            self._metric("failures_total")
            return self._json(500, {"error": "Request failed; previous state remains available for inspection."})
        finally:
            if use_chat_lock and not streamed:
                self.lock.release()

    def _execute(self, path, payload, headers=None, remote=None):
        if path == "/api/team":
            from . import team_api
            identity = self._identity(headers) or {"name": "operator", "role": "operator"}
            code, body = team_api.handle_team_post(
                Path(self.workflow.state_dir), payload,
                actor=str(identity.get("name") or "operator"),
                is_operator=(identity.get("role", "operator") == "operator"),
            )
            if code == 403:
                raise _Forbidden(body.get("error", "This account is not an operator."))
            if code != 200:
                raise ValueError(body.get("error", "Team request failed"))
            return body
        allowed = {"/api/job": {"job", "learn", "explore", "meta"},
                   "/api/job-stream": {"job", "learn", "explore", "meta"},
                   "/api/solve": {"prompt", "learn", "explore", "meta", "cache_prompt"},
                   "/api/auto": {"prompt", "learn", "explore", "use_memory", "meta", "cache_prompt"},
                   "/api/chat": {"messages", "model", "chat_id", "temperature", "images", "media", "use_research",
                                 "omni_controls", "spark_profile", "web_search"},
                   "/api/chat-stream": {"messages", "model", "chat_id", "temperature", "images", "media", "use_research",
                                        "thinking", "tools", "web_search", "omni_controls", "spark_profile"},
                   "/api/chat-stop": {"stream"},
                   "/api/omni/chat": {"prompt", "messages", "attachments", "media", "model", "chat_id", "temperature",
                                      "spark_profile", "context_tokens_used", "max_output_tokens",
                                      "max_tool_rounds", "llama_native", "stream", "images",
                                      "thinking", "tools", "web_search", "use_research", "prefer_local_omni",
                                      "omni_controls"},
                   "/api/omni/generate": {"prompt", "modalities", "omni_controls", "context_tokens_used"},
                   "/api/omni/ingest": {"filename", "mime_type", "data_base64", "kind", "max_frames", "transcribe"},
                   "/api/user/login": {"name", "password"},
                   "/api/user/register": {"name", "password"},
                   "/api/user/magic": {"email", "token"},
                   "/api/mail": {"op", "value", "to"},
                   "/api/comfyui": {"op", "name", "workflow"},
                   "/api/user/logout": set(),
                   "/api/chats": {"op", "chat_id", "limit"},
                   "/api/settings": {"op", "name", "value"},
                   "/api/company": {"op", "name", "parent", "tier", "task", "to", "mode", "boss", "fanout", "tiers"},
                   "/api/autonomy": {"op", "enabled", "mode", "cycles", "sleep"},
                   "/api/research": {"op", "interval_seconds", "topic"},
                   "/api/tool-policy": {"op"},
                   "/api/vision": {"prompt", "images", "source"}, "/api/mcp": {"request"},
                   "/api/voice/transcribe": {"audio_base64"}, "/api/voice/speak": {"text", "voice", "rate"},
                   "/api/voice/identity": {"op", "voice_id", "display_name", "preset", "prosody", "rating", "cues", "audio_base64", "filename", "blend_weight", "base_f0_hz", "spectral_tilt"},
                   "/api/exec/request": {"command", "target", "mode"}, "/api/exec/result": {"id", "result"},
                   "/api/tool-doc": {"kind"},
                   "/api/rollback": set(),
                   "/api/organism": {"job", "generations", "branching", "max_nodes", "seed", "timeout_ms"},
                   "/api/memory/search": {"query", "k", "context"},
                   "/api/memory/remember": {"text", "context"},
                   "/api/memory/forget": {"id"},
                   "/api/geometry": {"n", "moduli", "rotation", "projection", "run", "max_positions",
                                     "max_evaluations", "timeout_ms", "learn"},
                   "/api/compact": {"keep"},
                   "/api/policy": {"op", "layer", "delta", "verify_jobs"},
                   "/api/agent/goals": {"op", "objective", "goal_id", "max_rounds", "note"},
                   "/api/agent/action": {"action", "args"},
                   "/api/neverending": {"op", "cycle_seconds"},
                   "/api/autopilot": {"op", "objective", "job", "cycle_seconds"},
                   "/api/converse": {"peer_url", "peer_token", "seed_message", "max_turns"},
                   "/api/backup": set(),
                   "/api/restore": {"archive"},
                   "/api/schedule": {"op", "name", "job", "mode", "seconds", "at_hhmm"},
                   "/api/game-study": set(),
                    "/api/projects": {"op", "name", "folder_scopes", "access_mode"},
                    "/api/wallet": {"op", "to", "satoshis", "memo", "request_id"}}[path]
        if set(payload) - allowed:
            raise ValueError("Unexpected request fields")
        for flag in ("learn", "explore", "use_memory", "use_research", "run", "meta", "cache_prompt"):
            if flag in payload and type(payload[flag]) is not bool:
                raise ValueError(f"{flag} must be a boolean")
        if "model" in payload:
            requested = self._text(payload.get("model"), "model", 128)
            if any(ord(ch) < 32 for ch in requested):
                raise ValueError("model must not contain control characters")
            if getattr(self, "_router", None) is None:
                raise ValueError("model routing is not armed on this serve (set HELIX_MODEL_ROUTES)")
        if "model" in payload and payload["model"] is not None and (
                not isinstance(payload["model"], str) or not payload["model"].strip()
                or len(payload["model"]) > 128):
            raise ValueError("model must be a string of at most 128 characters")
        if path == "/api/rollback":
            return self.workflow.learner.rollback()
        if path == "/api/research":
            self._require_operator(headers)
            return self._research_action(payload)
        if path == "/api/job":
            ab_policy = self._ab_assign(payload["job"])
            job_kind = payload["job"].get("kind") if isinstance(payload["job"], dict) else "unknown"
            self._metric("jobs_" + str(job_kind))
            result = self.workflow.run_job(payload["job"], learn=payload.get("learn", True), explore=payload.get("explore", False), **({"meta": True} if payload.get("meta") else {}))
            self._note_result(result)
            self._ab_score(ab_policy, result)
            if ab_policy is not None:
                result["ab_policy"] = ab_policy
            self._webhook("job_receipt", self._receipt_summary(result))
            return result
        if path == "/api/job-stream":
            if not isinstance(payload.get("job"), dict):
                raise ValueError("job-stream needs a typed job object")
            return self._job_stream(payload)
        if path == "/api/solve":
            ab_policy = self._ab_assign({"kind": "prompt"})
            routed = self._client_for(path, payload)
            original = self.workflow.client
            swapped = routed is not original
            try:
                if swapped:
                    self.workflow.client = routed
                result = self.workflow.run_prompt(payload["prompt"], learn=payload.get("learn", True), explore=payload.get("explore", False), **{k: True for k in ("meta", "cache_prompt") if payload.get(k)})
            finally:
                if swapped:
                    self.workflow.client = original
            self._note_result(result)
            self._ab_score(ab_policy, result)
            if ab_policy is not None:
                result["ab_policy"] = ab_policy
            self._webhook("job_receipt", self._receipt_summary(result))
            return result
        if path == "/api/auto":
            options = {"learn": payload.get("learn", True), "explore": payload.get("explore", False)}
            options.update({k: True for k in ("meta", "cache_prompt") if payload.get(k)})
            if "use_memory" in payload:
                options["use_memory"] = payload["use_memory"]
            routed = self._client_for(path, payload)
            original = self.workflow.client
            swapped = routed is not original
            try:
                if swapped:
                    self.workflow.client = routed
                result = self.workflow.run_auto(payload["prompt"], **options)
            finally:
                if swapped:
                    self.workflow.client = original
            result["auto_commands"] = self._run_auto_commands(result)
            return result
        if path == "/api/memory/search":
            query = self._text(payload.get("query"), "query", 2048)
            k = self._integer(payload.get("k", 5), "k", 1, 20)
            context = payload.get("context")
            if context is not None:
                context = self._text(context, "context", 128)
            return {"matches": self._get_memory().search(query, k=k, context=context)}
        if path == "/api/memory/remember":
            text = self._text(payload.get("text"), "text", 4096)
            context = self._text(payload.get("context", "default"), "context", 128)
            return {"entry": self._get_memory().remember(text, kind="note", context=context,
                                                         metadata={"source": "manual_ui_note"})}
        if path == "/api/memory/forget":
            identity = self._text(payload.get("id"), "id", 128)
            return {"forgotten": self._get_memory().forget(identity)}
        if path == "/api/organism":
            if type(payload.get("job")) is not dict:
                raise ValueError("Organism run needs a typed job object")
            settings = {
                "generations": self._integer(payload.get("generations", 3), "generations", 1, 12),
                "branching": self._integer(payload.get("branching", 2), "branching", 1, 6),
                "max_nodes": self._integer(payload.get("max_nodes", 16), "max_nodes", 1, 256),
                "seed": self._integer(payload.get("seed", 0), "seed", 0, 2**32 - 1),
                "timeout_ms": self._integer(payload.get("timeout_ms", 5000), "timeout_ms", 1, 600_000),
                "workers": self._integer(payload.get("workers", 1), "workers", 1, 32),
            }
            return self._get_organism().run(payload["job"], **settings)
        if path == "/api/geometry":
            # Accept pasted digit strings so values beyond the float64-exact range
            # arrive exactly; the UI sends safe integers as JSON numbers.
            raw_n = payload.get("n")
            if isinstance(raw_n, str) and raw_n.isdigit():
                raw_n = int(raw_n)
            n = self._integer(raw_n, "n", 2, None)
            moduli = payload.get("moduli", [8, 16, 24])
            if (type(moduli) is not list or not 1 <= len(moduli) <= 3
                    or any(type(m) is not int or m not in (8, 16, 24) for m in moduli)
                    or len(set(moduli)) != len(moduli)):
                raise ValueError("moduli must be a nonempty unique list drawn from 8, 16, 24")
            projection = payload.get("projection", "diagonal")
            if type(projection) is not str or projection not in {"xy", "xz", "yz", "diagonal"}:
                raise ValueError("projection must be xy, xz, yz or diagonal")
            viewer = self._identity(headers or {})
            teach = viewer is None or viewer.get("role") == "operator"
            settings = {"moduli": tuple(moduli), "projection": projection,
                        "rotation": self._integer(payload.get("rotation", 0), "rotation", 0, 23),
                        "run": payload.get("run", False), "learn": payload.get("learn", True) and teach,
                        "max_positions": self._integer(payload.get("max_positions", 128), "max_positions", 1, 4096),
                        "max_evaluations": self._integer(payload.get("max_evaluations", 100000), "max_evaluations", 1, 4_000_000),
                        "timeout_ms": self._integer(payload.get("timeout_ms", 1000), "timeout_ms", 1, 600_000)}
            if self._geometry_engine is None:
                from .geometry_engine import GeometryEngine
                self._geometry_engine = GeometryEngine(Path(self.workflow.state_dir) / "geometry")
            return self._geometry_engine.evaluate(n, **settings)
        if path == "/api/compact":
            keep = self._integer(payload.get("keep", 128), "keep", 8, 8192)
            return self._get_memory().compact(keep=keep)
        if path == "/api/policy":
            return self._policy_proposal(payload)
        if path == "/api/agent/goals":
            return self._agent_goals(payload)
        if path == "/api/agent/action":
            return self._agent_action(payload)
        if path == "/api/neverending":
            return self._neverending(payload)
        if path == "/api/autopilot":
            return self._autopilot(payload)
        if path == "/api/converse":
            return self._converse(payload)
        if path == "/api/backup":
            from .ops import backup_state
            return backup_state(Path(self.workflow.state_dir))
        if path == "/api/restore":
            from .ops import restore_state
            return restore_state(Path(self.workflow.state_dir),
                                 str(payload.get("archive", "")))
        if path == "/api/schedule":
            return self._schedule(payload)
        if path == "/api/projects":
            return self._projects(payload)
        if path == "/api/wallet":
            return self._wallet(payload)
        if path == "/api/game-study":
            from .game import game_study
            return game_study()
        if path == "/api/vision":
            return self._vision(payload)
        if path == "/api/mcp":
            return self._mcp_bridge(payload["request"])
        if path == "/api/exec/request":
            from .remote_exec import request_exec
            return request_exec(Path(self.workflow.state_dir),
                                payload["command"],
                                target=str(payload.get("target", "ui")),
                                mode=str(payload.get("mode", "ask")))
        if path == "/api/exec/result":
            from .remote_exec import submit_result
            return submit_result(Path(self.workflow.state_dir),
                                 str(payload["id"]), payload.get("result") or {})
        if path == "/api/voice/transcribe":
            return self._voice_transcribe(payload)
        if path == "/api/voice/speak":
            return self._voice_speak(payload)
        if path == "/api/voice/identity":
            return self._voice_identity_action(payload)
        if path == "/api/tool-doc":
            return self._tool_doc(payload)
        if path == "/api/user/login":
            return self._user_login(payload, remote)
        if path == "/api/user/register":
            return self._user_register(headers, payload)
        if path == "/api/user/logout":
            return self._user_logout(headers)
        if path == "/api/user/magic":
            return self._user_magic(headers, payload, remote)
        if path == "/api/mail":
            return self._mail_action(headers, payload)
        if path == "/api/comfyui":
            return self._comfyui_action(headers, payload)
        if path == "/api/chats":
            return self._chats(headers, payload)
        if path == "/api/settings":
            return self._settings_action(headers, payload)
        if path == "/api/company":
            return self._company_action(headers, payload)
        if path == "/api/autonomy":
            return self._autonomy_action(headers, payload)
        if path == "/api/tool-policy":
            return self._tool_policy_action(headers, payload)
        if path == "/api/chat-stop":
            return self._chat_stop(headers, payload)
        if path == "/api/omni/chat":
            return self._omni_chat_request(payload, headers, remote)
        if path == "/api/omni/generate":
            return self._omni_generate_request(payload, headers, remote)
        if path == "/api/omni/ingest":
            return self._omni_ingest_request(payload, headers, remote)
        return self._chat_request(path, payload, headers, remote)

    @staticmethod
    def _local_caller(headers, remote):
        """A request made on this machine itself, not one relayed here.

        Deploy checks, the bench and cron scripts call the API from the same
        host with only the page token. A proxy on this host would make every
        visitor look local, so anything carrying a forwarding header is not.
        """
        if any(name in headers for name in FORWARDED_HEADERS):
            return False
        if remote is None:
            return True  # called in-process: there is no network peer
        address = str(remote).strip().lower()
        if address.startswith("::ffff:"):
            address = address[7:]
        return address in ("::1", "localhost") or address.startswith("127.")

    def _access_denied(self, method, path, headers, remote):
        """None when this caller may use the endpoint, otherwise the refusal."""
        if path in OPEN_PATHS:
            return None
        identity = self._identity(headers)
        if identity is None:
            if self._local_caller(headers, remote):
                return None  # the handler still asks for a session where it always did
            return self._json(401, {"error": "Login required: send X-Qwen-User and X-Qwen-Session."})
        if identity.get("role") == "operator":
            return None
        if path in (MEMBER_GETS if method == "GET" else MEMBER_POSTS):
            return None
        return self._json(403, {"error": "This account is not an operator."})

    _WEB_SEARCH_TOOLS = frozenset({"harness_search", "harness_browse"})

    @staticmethod
    def _validate_omni_controls(raw):
        """Validate optional `omni_controls` JSON object and return `(raw_dict, OmniGenerationControls)` or `(None, None)`."""
        if raw is None:
            return None, None
        if type(raw) is not dict:
            raise ValueError("omni_controls must be a JSON object")
        from .omni_media_heads import OmniGenerationControls
        return dict(raw), OmniGenerationControls.from_dict(raw)

    @staticmethod
    def _explicit_positive_max_tokens(raw_oc, parsed_oc):
        """Return positive int max_tokens ONLY when caller explicitly supplied text_max_tokens > 0; else None (uncapped)."""
        if not isinstance(raw_oc, dict) or parsed_oc is None:
            return None
        val = raw_oc.get("text_max_tokens")
        if val is None or isinstance(val, bool):
            return None
        if isinstance(val, str) and not val.strip():
            return None
        try:
            if float(val) <= 0:
                return None
        except (TypeError, ValueError):
            return None
        return int(parsed_oc.text_max_tokens)

    @staticmethod
    def _validate_spark_profile(raw):
        if raw is None:
            return None
        if not isinstance(raw, str) or not raw.strip() or len(raw) > 64:
            raise ValueError("spark_profile must be a valid profile name")
        from .spark_omni_brain import SPARK_OMNI_PROFILES
        prof = raw.strip()
        if prof not in SPARK_OMNI_PROFILES:
            raise ValueError(f"Unknown spark_profile: {prof}")
        return prof

    def _chat_request(self, path, payload, headers, remote):
        identity = self._require_identity(headers)
        messages = self._validate_messages(payload["messages"])
        chat_id = payload.get("chat_id")
        if chat_id is not None and (not isinstance(chat_id, str) or not _CHAT_ID_RE.fullmatch(chat_id)):
            raise ValueError("Invalid chat_id")
        raw_oc, parsed_oc = self._validate_omni_controls(payload.get("omni_controls"))
        spark_profile = self._validate_spark_profile(payload.get("spark_profile"))
        options = {"cache_prompt": True}
        if "temperature" in payload:
            temperature = payload["temperature"]
            if type(temperature) not in (float, int) or not 0 <= temperature <= 2:
                raise ValueError("temperature must be a number between 0 and 2")
            options["temperature"] = temperature
        elif parsed_oc is not None and raw_oc is not None and raw_oc.get("text_temperature") is not None:
            options["temperature"] = float(parsed_oc.text_temperature)
        for flag in ("thinking", "tools", "web_search"):
            if payload.get(flag) is not None and type(payload[flag]) is not bool:
                raise ValueError(flag + " must be true or false")
        latest = messages[-1]
        submitted = latest["content"] if latest["role"] == "user" else ""
        self._enforce_chat_rate(identity, remote)
        has_media = "media" in payload and payload["media"] is not None
        if "images" in payload or has_media:
            if latest["role"] != "user":
                raise ValueError("Media and image attachments require a final user message")
            media_summary = ""
            media_image_parts = []
            if has_media:
                from .omni_media_ingest import validate_chat_media_items
                media_summary, media_image_parts = validate_chat_media_items(payload["media"])
            combined_text = (submitted + "\n\n" + media_summary) if (submitted and media_summary) else (media_summary or submitted)
            parts = []
            if "images" in payload:
                from .vision import chat_image_parts
                parts = chat_image_parts(payload["images"], combined_text)
            if media_image_parts:
                if not parts:
                    parts = [{"type": "text", "text": combined_text}]
                max_extra = max(0, 8 - max(0, len(parts) - 1))
                parts.extend(media_image_parts[:max_extra])
            if parts:
                messages = [*messages[:-1], {"role": "user", "content": parts}]
            else:
                messages = [*messages[:-1], {"role": "user", "content": combined_text}]
        elif _COMMAND_RE.match(submitted):
            command = self._submitted_command(submitted, identity, headers)
            if command is not None:
                chat_id = self._persist_chat(identity, chat_id, "user", submitted)
                chat_id = self._persist_chat(identity, chat_id, "assistant", json.dumps(command)[:4000])
                result = {"command_result": command, "status": "command",
                          "user": identity["name"], "chat_id": chat_id}
                if path == "/api/chat-stream":
                    from .sse import format_sse
                    return iter([format_sse(event="command", data=json.dumps(result))])
                return result
        if payload.get("use_research"):
            from .inference import with_research_context
            messages = with_research_context(messages, self._state_path())
        state_dir = self._state_path()
        # Feature flag: when `omni_chat` (HELIX_OMNI_CHAT) is enabled, route UI/gateway chat turns
        # through the dedicated Omni inference service (/api/omni/chat)!
        if self._omni_chat_enabled(state_dir) and "images" not in payload and not has_media:
            omni_payload = {
                "messages": messages,
                "chat_id": chat_id,
                **({"temperature": options["temperature"]} if "temperature" in options else {}),
                **({"model": payload["model"]} if payload.get("model") else {}),
                **({"omni_controls": raw_oc} if raw_oc is not None else {}),
                **({"spark_profile": spark_profile} if spark_profile is not None else {}),
                "stream": path == "/api/chat-stream",
            }
            return self._omni_chat_request(omni_payload, headers, remote, force_stream=(path == "/api/chat-stream"))
        client = self._client_for(path, payload)
        if path == "/api/chat-stream":
            plan = self._chat_plan(
                identity,
                messages,
                payload.get("thinking"),
                payload.get("tools"),
                web_search=payload.get("web_search"),
                omni_controls=raw_oc,
                spark_profile=spark_profile,
            )
            chat_id = self._persist_chat(identity, chat_id, "user", submitted, once=True)
            return self._chat_stream(plan["messages"], client, identity=identity, chat_id=chat_id,
                                     options=options, submitted=submitted, plan=plan,
                                     chat_saved=self._chat_exists(identity, chat_id))
        started = time.perf_counter()
        planner_applied = None
        max_toks_req = self._explicit_positive_max_tokens(raw_oc, parsed_oc)
        planner_allowed = (
            self._omni_planner_enabled(state_dir)
            and (parsed_oc is None or bool(parsed_oc.use_planner_controls))
        )
        if (
            planner_allowed
            and state_dir is not None
            and state_dir.is_dir()
            and submitted
            and (
                (state_dir / "spark-omni" / "fast_memory.json").is_file()
                or (state_dir / "spark-omni" / "continual_state.json").is_file()
                or (state_dir / "surgeons").is_dir()
                or (state_dir / "qwen4-router-surgeon").is_dir()
            )
        ):
            try:
                from .omni_harness import OmniTurnRequest, apply_planner_controls_to_request
                orch = self._get_omni_orchestrator()
                o_plan = orch.plan_turn(OmniTurnRequest(
                    prompt=submitted,
                    spark_profile=spark_profile or "spark_balanced_1m",
                    max_output_tokens=max_toks_req or 2048,
                    omni_controls=raw_oc,
                ))
                ctrl_req, planner_applied = apply_planner_controls_to_request(
                    o_plan,
                    {"messages": messages, "max_tokens": max_toks_req},
                    user_temperature=options.get("temperature"),
                    llama_native=True,
                    omni_controls=raw_oc,
                    preserve_temperature=True,
                )
                messages = ctrl_req["messages"]
                extra_knobs = {
                    k: ctrl_req[k]
                    for k in ("top_p", "n_keep", "min_p", "id_slot", "repeat_penalty", "chat_template_kwargs")
                    if k in ctrl_req
                }
                if extra_knobs:
                    options["extra"] = extra_knobs
                if "temperature" not in options and ctrl_req.get("temperature") is not None:
                    options["temperature"] = ctrl_req["temperature"]
                if ctrl_req.get("max_tokens") is not None:
                    max_toks_req = int(ctrl_req["max_tokens"])
            except Exception:  # noqa: BLE001
                planner_applied = None
        elif parsed_oc is not None and raw_oc is not None:
            extra_knobs = {}
            if raw_oc.get("text_top_p") is not None:
                extra_knobs["top_p"] = float(parsed_oc.text_top_p)
            if raw_oc.get("text_min_p") is not None:
                extra_knobs["min_p"] = float(parsed_oc.text_min_p)
            if raw_oc.get("thinking") is not None:
                extra_knobs["chat_template_kwargs"] = {"enable_thinking": bool(parsed_oc.thinking)}
            if extra_knobs:
                options["extra"] = extra_knobs
            planner_applied = {
                "temperature": options.get("temperature", parsed_oc.text_temperature),
                "top_p": extra_knobs.get("top_p", parsed_oc.text_top_p),
                "min_p": extra_knobs.get("min_p", parsed_oc.text_min_p),
                "max_tokens": max_toks_req,
                "use_planner_controls": bool(parsed_oc.use_planner_controls),
                "serving_profile": spark_profile or "spark_balanced_1m",
                "omni_controls": parsed_oc.to_dict(),
            }
        try:
            response = client.chat(messages, max_tokens=max_toks_req, **options)
        except TypeError:
            # Minimal test doubles that do not accept `extra` fall back cleanly
            fallback_opts = {k: v for k, v in options.items() if k != "extra"}
            response = client.chat(messages, max_tokens=max_toks_req, **fallback_opts)
        elapsed = max(time.perf_counter() - started, 1e-9)
        choices = response.get("choices")
        reply = ""
        if (isinstance(choices, list) and choices and isinstance(choices[0], dict)
                and choices[0].get("finish_reason") == "length"):
            response["status"] = "truncated"
            response["warning"] = "Qwen reached its generation limit; the answer is incomplete."
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            message = choices[0].get("message") or {}
            reply = message.get("content") if isinstance(message, dict) else ""
        # Save the turn to the user's chat history (best-effort: a broken
        # user store must never lose the reply).
        chat_id = self._persist_chat(identity, chat_id, "user", submitted)
        if isinstance(reply, str) and reply:
            chat_id = self._persist_chat(identity, chat_id, "assistant", reply)
        self._record_chat_context(identity, submitted, reply)
        usage = response.get("usage") or {}
        tokens = usage.get("completion_tokens") if isinstance(usage, dict) else None
        if type(tokens) is not int or tokens < 0:
            tokens = max(1, len(reply or "") // 4)
        response["tokens_per_second"] = round(tokens / elapsed, 2)
        response["elapsed_seconds"] = round(elapsed, 3)
        response["user"] = identity["name"]
        if planner_applied is not None:
            response["controls_applied"] = planner_applied
        if chat_id:
            response["chat_id"] = chat_id
        return response

    def _omni_chat_enabled(self, state_dir=None) -> bool:
        try:
            sd = state_dir if state_dir is not None else self._state_path()
            if sd is not None and Path(sd).is_dir():
                return self._setting_on("omni_chat", sd)
            from .settings import enabled as setting_enabled
            return bool(setting_enabled("omni_chat", None))
        except Exception:  # noqa: BLE001
            return os.environ.get("HELIX_OMNI_CHAT", "").strip().lower() in ("1", "true", "on")

    def _omni_planner_enabled(self, state_dir=None) -> bool:
        """Opt-in gate for running the Omni planner on plain /api/chat and /api/chat-stream (default OFF)."""
        try:
            sd = state_dir if state_dir is not None else self._state_path()
            if sd is not None and Path(sd).is_dir():
                return self._setting_on("omni_planner", sd)
            from .settings import enabled as setting_enabled
            return bool(setting_enabled("omni_planner", None))
        except Exception:  # noqa: BLE001
            return False

    def _omni_gateway_url(self, state_dir=None) -> str:
        """Return validated loopback-only HTTP URL of the dedicated Omni inference service, or ''."""
        raw = ""
        try:
            sd = state_dir if state_dir is not None else self._state_path()
            from .settings import get as setting_get
            raw = str(setting_get("omni_gateway_url", sd if (sd is not None and Path(sd).is_dir()) else None) or "").strip()
        except Exception:  # noqa: BLE001
            raw = str(os.environ.get("HELIX_OMNI_GATEWAY_URL", "") or "").strip()
        if not raw:
            return ""
        parsed = urlsplit(raw)
        if parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "::1", "localhost"}:
            raise ValueError("omni_gateway_url must be a loopback http:// URL")
        if parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("omni_gateway_url must not contain credentials, query, or fragment")
        return raw.rstrip("/")

    def _proxy_omni_gateway(self, method: str, path: str, *, payload: dict | None = None,
                            state_dir=None, timeout: float = 120.0) -> dict:
        gw_url = self._omni_gateway_url(state_dir)
        if not gw_url:
            raise RuntimeError("omni_gateway_url is not configured")
        from urllib.request import ProxyHandler, Request, build_opener
        token = os.environ.get("HELIX_OMNI_TOKEN") or self.token or ""
        hdrs = {"Content-Type": "application/json"}
        if token:
            hdrs["X-Qwen-Token"] = token
        body = None if payload is None else json.dumps(payload).encode("utf-8")
        req = Request(f"{gw_url}{path}", data=body, headers=hdrs, method=method)
        opener = build_opener(ProxyHandler({}))
        with opener.open(req, timeout=float(timeout)) as resp:
            return json.loads(resp.read().decode("utf-8") or "{}")

    def _get_omni_orchestrator(self):
        with self._omni_lock:
            if self._omni_orchestrator is None:
                from .omni_harness import OmniHarnessOrchestrator
                state_dir = self._state_path() or Path("state")
                self._omni_orchestrator = OmniHarnessOrchestrator(state_dir)
            return self._omni_orchestrator

    @staticmethod
    def _omni_result_to_sse(result: dict):
        from .sse import format_sse
        stream_id = f"omni-{secrets.token_hex(6)}"
        yield format_sse(event="start", data=json.dumps({"stream": stream_id, "omni": True}))
        if not result.get("ok"):
            yield format_sse(event="error", data=json.dumps({
                "error": result.get("error") or result.get("reason") or "Omni inference failed",
                "chat_id": result.get("chat_id"),
            }))
            return
        reply = str(result.get("content") or "")
        if reply:
            yield format_sse(event="delta", data=reply)
        usage = result.get("usage") if isinstance(result.get("usage"), dict) else {}
        tokens = usage.get("completion_tokens") if isinstance(usage.get("completion_tokens"), int) else max(1, len(reply) // 4)
        elapsed = float(result.get("elapsed_seconds") or 0.001)
        stats = {
            "tokens": tokens,
            "chars": len(reply),
            "elapsed_seconds": round(elapsed, 3),
            "tokens_per_second": round(tokens / max(elapsed, 1e-6), 2),
            "stream_used": False,
            "finish_reason": "stop",
            "chat_id": result.get("chat_id"),
            "user": result.get("user"),
            "omni": True,
            "routed_via": result.get("routed_via"),
            "omni_checkpoint": result.get("omni_checkpoint"),
            "controls_applied": result.get("controls_applied"),
            "tool_calls": len(result.get("tool_trace") or []),
            "tool_errors": 0,
        }
        if usage:
            stats["usage"] = usage
        yield format_sse(event="stats", data=json.dumps(stats))

    def _omni_chat_request(self, payload, headers, remote, *, force_stream: bool = False):
        """Dedicated `/api/omni/chat` endpoint under the same token, session & rate-limit discipline as `/api/chat`.

        Proxies to the dedicated Omni inference service when `omni_gateway_url` is configured,
        or executes in-process `OmniHarnessOrchestrator` (verified UnifiedOmniBrainModel /
        CorticalOmniShell + Cerebellar Surgeon Bank + LinUCB Bandit + Woodbury Fast Memory) with
        full planner control injection. Supports both JSON and SSE (`stream: true`).
        """
        identity = self._require_identity(headers)
        self._enforce_chat_rate(identity, remote)

        chat_id = payload.get("chat_id")
        if chat_id is not None and (not isinstance(chat_id, str) or not _CHAT_ID_RE.fullmatch(chat_id)):
            raise ValueError("Invalid chat_id")

        user_temp = None
        if "temperature" in payload and payload["temperature"] is not None:
            t_val = payload["temperature"]
            if type(t_val) not in (float, int) or not 0 <= t_val <= 2:
                raise ValueError("temperature must be a number between 0 and 2")
            user_temp = float(t_val)
        raw_oc, parsed_oc = self._validate_omni_controls(payload.get("omni_controls"))
        spark_profile = self._validate_spark_profile(payload.get("spark_profile")) or "spark_balanced_1m"

        prompt_text = ""
        validated_msgs = None
        raw_messages = payload.get("messages")
        if raw_messages is not None:
            validated_msgs = self._validate_messages(raw_messages)
            for m in reversed(validated_msgs):
                if m.get("role") == "user" and isinstance(m.get("content"), str):
                    prompt_text = m["content"]
                    break
        if isinstance(payload.get("prompt"), str) and payload["prompt"].strip():
            prompt_text = payload["prompt"].strip()
        media_image_parts = []
        if "media" in payload and payload["media"] is not None:
            from .omni_media_ingest import validate_chat_media_items
            media_summary, media_image_parts = validate_chat_media_items(payload["media"])
            if media_summary:
                prompt_text = (prompt_text + "\n\n" + media_summary) if prompt_text else media_summary
        if not prompt_text:
            raise ValueError("prompt or user message is required")

        wants_stream = bool(force_stream or payload.get("stream") is True)
        state_dir = self._state_path()
        gw_url = self._omni_gateway_url(state_dir)
        started = time.perf_counter()

        explicit_oc_max = self._explicit_positive_max_tokens(raw_oc, parsed_oc)
        # Route through dedicated Omni inference service (e.g. ~/ft-venv helix-omni-gateway.service on :8093)
        if gw_url:
            fwd = {
                "prompt": prompt_text,
                "context_tokens_used": int(payload.get("context_tokens_used", 4096)),
                "max_output_tokens": max(
                    64,
                    min(
                        32768,
                        int(payload.get("max_output_tokens") or explicit_oc_max or 2048),
                    ),
                ),
                "max_tool_rounds": max(1, min(8, int(payload.get("max_tool_rounds", 4)))),
                "spark_profile": spark_profile,
                "prefer_local_omni": bool(payload.get("prefer_local_omni", False)),
            }
            if validated_msgs is not None:
                fwd["messages"] = validated_msgs
            if user_temp is not None:
                fwd["temperature"] = user_temp
            if raw_oc is not None:
                fwd["omni_controls"] = raw_oc
            if payload.get("model"):
                fwd["model"] = payload["model"]
            if payload.get("attachments"):
                fwd["attachments"] = payload["attachments"]
            gw_resp = self._proxy_omni_gateway("POST", "/api/omni/chat", payload=fwd, state_dir=state_dir)
            elapsed = max(time.perf_counter() - started, 1e-9)
            reply = str(gw_resp.get("content") or "")
            chat_id = self._persist_chat(identity, chat_id, "user", prompt_text)
            if reply:
                chat_id = self._persist_chat(identity, chat_id, "assistant", reply)
            self._record_chat_context(identity, prompt_text, reply)
            out = {
                **gw_resp,
                "elapsed_seconds": round(elapsed, 3),
                "user": identity["name"],
                "routed_via": "dedicated_omni_gateway",
                "omni_gateway_url": gw_url,
            }
            if chat_id:
                out["chat_id"] = chat_id
            return self._omni_result_to_sse(out) if wants_stream else out

        from .omni_harness import (
            OmniAttachment,
            OmniTurnRequest,
            apply_planner_controls_to_request,
            _LLAMA_NATIVE_EXTRA_KEYS,
        )

        raw_atts = payload.get("attachments") or []
        if not isinstance(raw_atts, list):
            raise ValueError("attachments must be a list")
        atts = [
            OmniAttachment(
                kind=str(a.get("kind") or ""),
                uri=str(a.get("uri") or ""),
                mime_type=a.get("mime_type"),
                metadata=dict(a.get("metadata") or {}),
            )
            for a in raw_atts
            if isinstance(a, dict)
        ]

        ctx_used = int(payload.get("context_tokens_used", 4096))
        max_out = max(
            64,
            min(
                32768,
                int(payload.get("max_output_tokens") or explicit_oc_max or 2048),
            ),
        )
        max_rounds = max(1, min(8, int(payload.get("max_tool_rounds", 4))))
        llama_native = bool(payload.get("llama_native", True))

        orch = self._get_omni_orchestrator()
        turn = OmniTurnRequest(
            prompt=prompt_text,
            attachments=atts,
            context_tokens_used=ctx_used,
            spark_profile=spark_profile,
            max_output_tokens=max_out,
            omni_controls=raw_oc,
        )
        plan = orch.plan_turn(turn)
        ckpt_inf = plan.get("omni_checkpoint_inference") or {}

        base_messages = list(plan["openai_request"]["messages"])
        if validated_msgs is not None and len(validated_msgs) > 1:
            base_messages = [base_messages[0], *validated_msgs[:-1], base_messages[-1]]

        controlled_payload, controls_applied = apply_planner_controls_to_request(
            plan,
            {
                "messages": base_messages,
                "tools": plan["openai_request"]["tools"],
                "tool_choice": "auto",
                "max_tokens": max_out,
            },
            user_temperature=user_temp,
            llama_native=llama_native,
            omni_controls=raw_oc,
        )

        client = self._client_for("/api/chat", payload)
        messages = list(controlled_payload["messages"])
        if media_image_parts and messages and messages[-1].get("role") == "user":
            last_c = messages[-1].get("content")
            if isinstance(last_c, str):
                messages[-1] = {"role": "user", "content": [{"type": "text", "text": last_c}, *media_image_parts]}
        tools = controlled_payload["tools"]
        extra_knobs = {
            k: controlled_payload[k]
            for k in ("top_p", "n_keep", "id_slot", "min_p", "repeat_penalty", "chat_template_kwargs")
            if k in controlled_payload
        }

        tool_trace = []
        reply = ""
        response = {}
        for _round in range(max_rounds):
            chat_kwargs = {
                "tools": tools,
                "tool_choice": "auto",
                "max_tokens": controlled_payload["max_tokens"],
                "cache_prompt": bool(controlled_payload.get("cache_prompt", True)),
                "temperature": controlled_payload["temperature"],
                "extra": dict(extra_knobs) if extra_knobs else None,
            }
            try:
                response = client.chat(messages, **chat_kwargs)
            except TypeError:
                response = client.chat(messages, max_tokens=controlled_payload["max_tokens"],
                                       temperature=controlled_payload["temperature"])
            except Exception:
                if extra_knobs and any(k in extra_knobs for k in _LLAMA_NATIVE_EXTRA_KEYS):
                    extra_knobs = {k: v for k, v in extra_knobs.items() if k not in _LLAMA_NATIVE_EXTRA_KEYS}
                    controls_applied["llama_native"] = False
                    chat_kwargs["extra"] = dict(extra_knobs) if extra_knobs else None
                    response = client.chat(messages, **chat_kwargs)
                else:
                    raise

            choices = response.get("choices") if isinstance(response, dict) else None
            msg = (choices[0].get("message") or {}) if (isinstance(choices, list) and choices and isinstance(choices[0], dict)) else {}
            tool_calls = msg.get("tool_calls") or []
            if not tool_calls:
                reply = str(msg.get("content") or "")
                break
            messages.append(msg)
            for tc in tool_calls:
                fn = tc.get("function") or {}
                t_name = str(fn.get("name") or "")
                raw_args = fn.get("arguments") or "{}"
                try:
                    t_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                except Exception:
                    t_args = {}
                t_res = orch.dispatch_tool(t_name, t_args)
                tool_trace.append({"tool": t_name, "arguments": t_args, "result": t_res})
                messages.append({
                    "role": "tool",
                    "tool_call_id": str(tc.get("id") or f"call_{len(tool_trace)}"),
                    "name": t_name,
                    "content": json.dumps(t_res, sort_keys=True),
                })

        elapsed = max(time.perf_counter() - started, 1e-9)
        chat_id = self._persist_chat(identity, chat_id, "user", prompt_text)
        if reply:
            chat_id = self._persist_chat(identity, chat_id, "assistant", reply)
        self._record_chat_context(identity, prompt_text, reply)

        out = {
            "ok": True,
            "content": reply,
            "choices": response.get("choices") if isinstance(response, dict) else None,
            "usage": response.get("usage") if isinstance(response, dict) else None,
            "elapsed_seconds": round(elapsed, 3),
            "user": identity["name"],
            "routed_via": "in_process",
            "omni_checkpoint": ckpt_inf,
            "controls_applied": controls_applied,
            "tool_trace": tool_trace,
            "plan": {k: v for k, v in plan.items() if k != "openai_request"},
        }
        if chat_id:
            out["chat_id"] = chat_id
        return self._omni_result_to_sse(out) if wants_stream else out

    def _omni_generate_request(self, payload, headers, remote):
        """Native Picture (PNG), Video (GIF89a), Stereo Music (WAV), Voice (WAV) & 3D generation
        directly from ONE linked `UnifiedOmniBrainModel` under the same token/session/rate-limit discipline."""
        identity = self._require_identity(headers)
        self._enforce_chat_rate(identity, remote)
        prompt_text = self._text(payload.get("prompt"), "prompt", 4096)
        raw_mods = payload.get("modalities")
        allowed_mods = {"picture", "image", "video", "music", "voice", "speech", "spatial_3d", "3d"}
        if raw_mods is None:
            mods = ["picture"]
        elif isinstance(raw_mods, list) and 1 <= len(raw_mods) <= 5:
            mods = []
            for m in raw_mods:
                if not isinstance(m, str) or m.strip().lower() not in allowed_mods:
                    raise ValueError(f"Unsupported modality: {m!r}")
                mods.append(m.strip().lower())
        else:
            raise ValueError("modalities must be a list of 1..5 supported media names")
        raw_oc, _parsed_oc = self._validate_omni_controls(payload.get("omni_controls"))
        ctx_used = self._integer(payload.get("context_tokens_used", 4096), "context_tokens_used", 0, 4_194_304)

        state_dir = self._state_path()
        gw_url = self._omni_gateway_url(state_dir)
        if gw_url:
            fwd = {
                "prompt": prompt_text,
                "modalities": mods,
                "context_tokens_used": ctx_used,
                **({"omni_controls": raw_oc} if raw_oc is not None else {}),
            }
            gw_resp = self._proxy_omni_gateway("POST", "/api/omni/generate", payload=fwd, state_dir=state_dir)
            return {
                **gw_resp,
                "user": identity["name"],
                "routed_via": "dedicated_omni_gateway",
                "omni_gateway_url": gw_url,
            }

        orch = self._get_omni_orchestrator()
        res = orch.generate_media(
            prompt_text,
            modalities=mods,
            omni_controls=raw_oc,
            context_tokens_used=ctx_used,
        )
        res["user"] = identity["name"]
        res["routed_via"] = "in_process"
        return res

    def _omni_ingest_request(self, payload, headers, remote):
        """Zero-torch audio/music, video & 3D (.obj/.stl/.ply/.glb) ingestion (`POST /api/omni/ingest`) under full auth/rate-limit discipline."""
        identity = self._require_identity(headers)
        self._enforce_chat_rate(identity, remote)
        data_b64 = payload.get("data_base64")
        if type(data_b64) is not str or not data_b64.strip():
            raise ValueError("data_base64 must be a non-empty base64 string")
        filename = payload.get("filename")
        if filename is not None and (type(filename) is not str or len(filename) > 256):
            raise ValueError("filename must be a string of at most 256 characters")
        mime_type = payload.get("mime_type")
        if mime_type is not None and (type(mime_type) is not str or len(mime_type) > 128):
            raise ValueError("mime_type must be a string of at most 128 characters")
        kind = payload.get("kind")
        if kind is not None and (type(kind) is not str or kind.strip().lower() not in {"audio", "video", "model_3d", "3d", "auto"}):
            raise ValueError("kind must be 'audio', 'video', 'model_3d', '3d', or 'auto'")
        norm_kind = None if kind in (None, "auto") else ("model_3d" if kind.strip().lower() == "3d" else kind.strip().lower())
        max_frames = self._integer(payload.get("max_frames", 6), "max_frames", 1, 8)
        transcribe = payload.get("transcribe", True)
        if type(transcribe) is not bool:
            raise ValueError("transcribe must be true or false")

        from .omni_media_ingest import ingest_media_base64
        res = ingest_media_base64(
            data_b64,
            filename=filename,
            mime_type=mime_type,
            kind=norm_kind,
            max_frames=max_frames,
            transcribe=transcribe,
        )
        res["user"] = identity["name"]
        return res

    def _chat_stop(self, headers, payload):
        """Stop one reply that is being streamed. `stream` is the id from
        that reply's start frame. Only the person the reply is for, or an
        operator, may stop it. The answer says whether a reply was told to
        stop; from then on its worker asks the model nothing more and starts
        no further tool."""
        identity = self._require_identity(headers)
        stream = payload.get("stream")
        if type(stream) is not str or not 1 <= len(stream) <= 64:
            raise ValueError("stream must be the id from the reply's start frame")
        with self._live_turns_lock:
            turn = self._live_turns.get(stream)
        if turn is None:
            return {"stopped": False}
        cancel, owner, legacy = turn
        mine = identity.get("name") == owner and bool(identity.get("legacy")) == legacy
        if not mine and identity.get("role") != "operator":
            return {"stopped": False}  # the same answer as for a reply that does not exist
        cancel.cancel()
        return {"stopped": True}

    def _submitted_command(self, text, identity, headers):
        from .commands import handle_command
        words = text.strip().split(maxsplit=1)
        name = words[0].lower()
        if name == "/explore" or (name == "/learn" and len(words) == 2):
            self._require_operator(headers)
            topic = words[1] if len(words) == 2 else ""
            return {"command": name, **self._research_action({"op": "once", "topic": topic})}
        if name == "/bench":
            # Time this server, on the port and with the token it really has
            # (the command module alone can only guess the default port).
            from .bench import bench
            report = bench(f"http://127.0.0.1:{self.port}", self.token, requests=5, concurrency=1,
                           jobs="health,status")
            return {"command": name, "endpoints": report["endpoints"]}
        operator = identity.get("role") == "operator"
        if not operator and name.startswith("/") and name not in MEMBER_COMMANDS:
            from .commands import COMMANDS
            if name in COMMANDS:
                return {"command": name, "error": "Only an operator can use " + name + "."}
        state_dir = self._chat_state_dir(identity)
        if state_dir is None:
            return None
        state_dir.mkdir(parents=True, exist_ok=True)
        # A member's commands work on their own chat folder. The memory store
        # is shared by everyone, so /compact must not trim it for them.
        return handle_command(text, state_dir, memory=self._get_memory() if operator else None,
                              allow_writes=self.allow_model_weight_writes and operator)

    def _record_chat_context(self, identity, submitted, reply):
        from .commands import append_turn
        state_dir = self._chat_state_dir(identity)
        if state_dir is not None:
            try:
                state_dir.mkdir(parents=True, exist_ok=True)
                if submitted:
                    append_turn(state_dir, "user", submitted)
                if reply:
                    append_turn(state_dir, "assistant", reply)
            except (OSError, ValueError):
                pass  # Rolling context is best-effort, just like saved history.

    def _validate_messages(self, messages):
        """Shared chat/chat-stream validation. The 32-message / 600k-char
        caps are the honest defaults; when HELIX_MODEL_MAX_CONTEXT_TOKENS
        is set (the Spark advertises 1M), the caps widen to 64 messages
        and tokens*3.5 characters (the chars/4 estimate with margin). The
        measured /tokenize budget in client.py remains authoritative."""
        if not isinstance(messages, list):
            raise ValueError("Chat needs a list of messages")
        max_messages, max_chars = _chat_limits()
        if not 1 <= len(messages) <= max_messages:
            raise ValueError(f"Chat needs 1-{max_messages} messages")
        size = 0
        for message in messages:
            if not isinstance(message, dict) or set(message) != {"role", "content"}:
                raise ValueError("Chat messages need role and content")
            if message["role"] not in {"user", "assistant", "system"} or not isinstance(message["content"], str):
                raise ValueError("Invalid chat message")
            size += len(message["content"])
        if size > max_chars:
            raise ValueError(f"Chat exceeds {max_chars} characters")
        return messages

    def _job_stream(self, payload):
        """SSE progress frames around one synchronous job run: a start
        event, ~1s heartbeats while a worker thread executes the exact
        /api/job path, then the full result as a receipt event (or an
        honest error event). The busy lock stays held for the whole
        stream via the guarded-stream wrapper in handle()."""
        from .sse import format_sse
        holder = {"done": False, "result": None, "error": None}

        def worker():
            try:
                ab_policy = self._ab_assign(payload["job"])
                job_kind = payload["job"].get("kind") if isinstance(payload["job"], dict) else "unknown"
                self._metric("jobs_" + str(job_kind))
                result = self.workflow.run_job(
                    payload["job"], learn=payload.get("learn", True),
                    explore=payload.get("explore", False),
                    **({"meta": True} if payload.get("meta") else {}))
                self._note_result(result)
                self._ab_score(ab_policy, result)
                if ab_policy is not None:
                    result["ab_policy"] = ab_policy
                self._webhook("job_receipt", self._receipt_summary(result))
                holder["result"] = result
            except Exception as exc:
                holder["error"] = str(exc)[:300]
            finally:
                holder["done"] = True

        thread = threading.Thread(target=worker, daemon=True)
        yield format_sse(event="start", data=json.dumps({"status": "running"}))
        thread.start()
        started = time.perf_counter()
        while not holder["done"]:
            time.sleep(0.25)
            yield ": heartbeat\n\n"
        thread.join(timeout=5)
        if holder["error"] is not None:
            yield format_sse(event="error", data=json.dumps({"error": holder["error"]}))
            return
        result = holder["result"]
        if not isinstance(result, dict):
            result = {"error": "job returned no result"}
        yield format_sse(event="receipt", data=json.dumps(result))
        yield format_sse(event="stats", data=json.dumps({
            "elapsed_seconds": round(time.perf_counter() - started, 3)}))

    def _chat_features(self):
        """What the page may offer for this installation's chat."""
        try:
            state_dir = self._state_path()
            tools = bool(state_dir is not None and state_dir.is_dir()
                         and self._setting_on("chat_tools", state_dir))
            omni_chat = self._omni_chat_enabled(state_dir)
            omni_planner = self._omni_planner_enabled(state_dir)
            omni_gw = bool(self._omni_gateway_url(state_dir))
        except Exception:  # noqa: BLE001 - the page must render whatever the state looks like
            tools = False
            omni_chat = False
            omni_planner = False
            omni_gw = False
        return {
            "thinking": True,
            "stop": True,
            "tools": tools,
            "web_search": tools,
            "omni_chat": omni_chat,
            "omni_planner": omni_planner,
            "omni_controls": True,
            "omni_generate": True,
            "media_ingest": True,
            "media_ingest_max_bytes": 16 * 1024 * 1024,
            "omni_gateway_configured": omni_gw,
        }

    def _chat_tool_catalog(self, headers):
        """Harness and extension tools for the Tools panel, with what this
        caller's chat may use. Empty when there is no usable state."""
        state_dir = self._state_path()
        if state_dir is None or not state_dir.is_dir():
            return {}
        try:
            from . import chat_tools
            identity = self._identity(headers)
            role = "operator" if (identity or {}).get("role") == "operator" else "member"
            harness, extensions = chat_tools.catalog(role, state_dir)
            enabled = self._setting_on("chat_tools", state_dir)
            return {"chat": {"tools_in_chat": enabled, "your_role": role,
                             "tools_you_can_use": len(chat_tools.tool_schemas(role, state_dir)) if enabled else 0,
                             "tool_steps_per_reply": self._chat_setting("chat_tool_rounds", state_dir,
                                                                        chat_tools.MAX_ROUNDS, 1, 12)},
                    "harness": harness, "extensions": extensions}
        except Exception:  # noqa: BLE001 - the catalog is informational
            return {}

    def _chat_setting(self, name, state_dir, default, low, high, kinds=(int,)):
        try:
            from .settings import get as setting
            value = setting(name, state_dir)
            if type(value) in kinds and low <= value <= high:
                return value
        except Exception:  # noqa: BLE001 - a broken settings file never breaks chat
            pass
        return default

    def _chat_plan(self, identity, messages, thinking, wants_tools, *, web_search=None, omni_controls=None, spark_profile=None):
        """What one chat turn may do beyond a plain completion: the system
        prompt, the tools this account is offered and the loop limits.
        Without a real state directory (test doubles, a bare client) chat
        stays a plain completion over exactly the caller's messages."""
        plan = {"messages": messages, "tools": None, "role": None, "extra": None, "rounds": 1,
                "max_output": None, "priority": False, "state_dir": None, "temperature": None,
                "web_search": web_search}
        raw_oc = omni_controls if isinstance(omni_controls, dict) else None
        parsed_oc = None
        if raw_oc is not None:
            from .omni_media_heads import OmniGenerationControls
            parsed_oc = OmniGenerationControls.from_dict(raw_oc)
            if thinking is None and raw_oc.get("thinking") is not None:
                thinking = bool(parsed_oc.thinking)
        explicit_oc_max = self._explicit_positive_max_tokens(raw_oc, parsed_oc)
        if thinking is not None:
            plan["extra"] = {"chat_template_kwargs": {"enable_thinking": thinking}}
        state_dir = self._state_path()
        if state_dir is None or not state_dir.is_dir():
            if parsed_oc is not None and raw_oc is not None:
                extra_merged = dict(plan.get("extra") or {})
                if raw_oc.get("text_top_p") is not None:
                    extra_merged["top_p"] = float(parsed_oc.text_top_p)
                if raw_oc.get("text_min_p") is not None:
                    extra_merged["min_p"] = float(parsed_oc.text_min_p)
                if extra_merged:
                    plan["extra"] = extra_merged
                if explicit_oc_max is not None:
                    plan["max_output"] = explicit_oc_max
                if raw_oc.get("text_temperature") is not None:
                    plan["temperature"] = float(parsed_oc.text_temperature)
                plan["omni_controls"] = {
                    "temperature": plan.get("temperature"),
                    "top_p": extra_merged.get("top_p", parsed_oc.text_top_p),
                    "min_p": extra_merged.get("min_p", parsed_oc.text_min_p),
                    "max_tokens": plan.get("max_output"),
                    "use_planner_controls": bool(parsed_oc.use_planner_controls),
                    "serving_profile": spark_profile or "spark_balanced_1m",
                    "omni_controls": parsed_oc.to_dict(),
                }
            return plan
        try:
            from . import chat_tools
            role = "operator" if (identity or {}).get("role") == "operator" else "member"
            tools = None
            tools_allowed = self._setting_on("chat_tools", state_dir)
            if tools_allowed:
                if wants_tools is not False:
                    tools = chat_tools.tool_schemas(role, state_dir) or None
                elif web_search is True:
                    web_only = [
                        s for s in chat_tools.tool_schemas(role, state_dir)
                        if isinstance(s, dict) and (s.get("function") or {}).get("name") in self._WEB_SEARCH_TOOLS
                    ]
                    tools = web_only or None
                if web_search is False and tools:
                    filtered = [
                        s for s in tools
                        if not (isinstance(s, dict) and (s.get("function") or {}).get("name") in self._WEB_SEARCH_TOOLS)
                    ]
                    tools = filtered or None
            prompt = chat_tools.system_prompt(role, bool(tools))
            plan.update(messages=chat_tools.with_system_prompt(messages, prompt), tools=tools, role=role,
                        state_dir=state_dir,
                        rounds=self._chat_setting("chat_tool_rounds", state_dir, chat_tools.MAX_ROUNDS, 1, 12),
                        max_output=self._chat_setting("chat_max_tokens", state_dir, 0, 1, 4_194_304) or None,
                        priority=self._setting_on("chat_priority", state_dir),
                        temperature=self._chat_setting("chat_temperature", state_dir, None, 0, 2,
                                                       kinds=(int, float)))
            if parsed_oc is not None and raw_oc is not None:
                if explicit_oc_max is not None:
                    plan["max_output"] = explicit_oc_max
                if raw_oc.get("text_temperature") is not None:
                    plan["temperature"] = float(parsed_oc.text_temperature)
            # Gate the live Omni planner behind registered setting `omni_planner` (default OFF) so plain
            # browser chat stays zero-torch and preserves llama.cpp's KV prompt prefix cache unless opted in.
            has_planner_state = (
                (state_dir / "spark-omni" / "fast_memory.json").is_file()
                or (state_dir / "spark-omni" / "continual_state.json").is_file()
                or (state_dir / "surgeons").is_dir()
                or (state_dir / "qwen4-router-surgeon").is_dir()
            )
            planner_allowed = (
                self._omni_planner_enabled(state_dir)
                and has_planner_state
                and (parsed_oc is None or bool(parsed_oc.use_planner_controls))
            )
            if planner_allowed and messages:
                last_user = next(
                    (m.get("content", "") for m in reversed(messages)
                     if isinstance(m, dict) and m.get("role") == "user" and isinstance(m.get("content"), str)),
                    "",
                )
                if last_user:
                    from .omni_harness import OmniTurnRequest, apply_planner_controls_to_request
                    orch = self._get_omni_orchestrator()
                    o_plan = orch.plan_turn(OmniTurnRequest(
                        prompt=last_user,
                        spark_profile=spark_profile or "spark_balanced_1m",
                        max_output_tokens=plan.get("max_output") or 2048,
                        omni_controls=raw_oc,
                    ))
                    ctrl_req, ctrl_applied = apply_planner_controls_to_request(
                        o_plan,
                        {"messages": plan["messages"], "max_tokens": plan.get("max_output")},
                        user_temperature=plan.get("temperature"),
                        llama_native=True,
                        omni_controls=raw_oc,
                        preserve_temperature=True,
                    )
                    plan["messages"] = ctrl_req["messages"]
                    extra_merged = dict(plan.get("extra") or {})
                    for k in ("top_p", "n_keep", "min_p", "id_slot", "repeat_penalty"):
                        if k in ctrl_req:
                            extra_merged[k] = ctrl_req[k]
                    if "chat_template_kwargs" in ctrl_req and "chat_template_kwargs" not in extra_merged:
                        extra_merged["chat_template_kwargs"] = ctrl_req["chat_template_kwargs"]
                    if extra_merged:
                        plan["extra"] = extra_merged
                    if plan.get("temperature") is None and ctrl_req.get("temperature") is not None:
                        plan["temperature"] = ctrl_req["temperature"]
                    if ctrl_req.get("max_tokens") is not None:
                        plan["max_output"] = int(ctrl_req["max_tokens"])
                    plan["omni_controls"] = ctrl_applied
            elif parsed_oc is not None and raw_oc is not None:
                extra_merged = dict(plan.get("extra") or {})
                if raw_oc.get("text_top_p") is not None:
                    extra_merged["top_p"] = float(parsed_oc.text_top_p)
                if raw_oc.get("text_min_p") is not None:
                    extra_merged["min_p"] = float(parsed_oc.text_min_p)
                if extra_merged:
                    plan["extra"] = extra_merged
                plan["omni_controls"] = {
                    "temperature": plan.get("temperature"),
                    "top_p": extra_merged.get("top_p", parsed_oc.text_top_p),
                    "min_p": extra_merged.get("min_p", parsed_oc.text_min_p),
                    "max_tokens": plan.get("max_output"),
                    "use_planner_controls": bool(parsed_oc.use_planner_controls),
                    "serving_profile": spark_profile or "spark_balanced_1m",
                    "omni_controls": parsed_oc.to_dict(),
                }
        except Exception:  # noqa: BLE001 - tools are an extra; chat itself must keep working
            pass
        return plan

    def _chat_stream(self, messages, client, *, identity, chat_id, options, submitted, plan=None,
                     chat_saved=False):
        """Server-Sent Events over the real upstream token stream.

        Frames: start (with "stream", the id POST /api/chat-stop takes);
        budget (prompt size, before generation); reasoning (thinking text,
        JSON); delta (answer text, raw); tool_call and tool_result when the
        model uses a tool; status about once a second whenever nothing else
        is flowing (queued, reading the prompt, a tool still running), so
        the page always knows the turn is alive; then stats with the true
        wall time and tokens per second ("stopped": true when the reply was
        stopped), or error. When the model writes text in more than one
        round (before and after a tool), a delta of two newlines separates
        the rounds, so the page and the saved reply hold the same text.
        When the upstream reports usage tokens they win over the chars/4
        estimate. messages are validated eagerly at dispatch so 400s stay
        HTTP 400s. With a local user identity the turn is also saved to that
        user's chat history (command results included); chat_saved says the
        chat was in the store when the turn began, and a chat deleted since
        then is not brought back.

        The model and any tools run on a worker thread; this generator only
        relays. A reply ends early when the person presses Stop (POST
        /api/chat-stop) or the browser goes away (the generator is closed).
        Either way the upstream request is cancelled at once, no further
        model round or tool is started, and whatever text had arrived is
        saved. A tool that was already running cannot be interrupted: the
        busy lock is held until it has finished."""
        from . import chat_tools
        from .client import StreamCancel
        from .sse import format_sse
        from urllib.error import HTTPError
        plan = plan or {}
        tools = plan.get("tools") or None
        role = plan.get("role")
        state_dir = plan.get("state_dir")
        user = identity["name"] if identity else None
        started = time.perf_counter()
        cancel = StreamCancel()
        # A client that can be cut off from another thread (a test double
        # answers anything, so only a real True counts).
        can_cancel = getattr(client, "supports_cancel", False) is True
        events = queue.Queue()
        finished = object()

        def sampling():
            """The caller's temperature, else the installation's chat default
            (a reasoning model loops and over-thinks when decoded greedily)."""
            if "temperature" in options or plan.get("temperature") is None:
                return dict(options)
            return dict(options, temperature=plan["temperature"])

        def completion(transcript, max_tokens, tool_choice):
            kwargs = sampling()
            if plan.get("extra"):
                kwargs["extra"] = plan["extra"]
            if max_tokens is None and plan.get("max_output"):
                kwargs["max_output"] = plan["max_output"]
            if tool_choice is not None:
                kwargs.update(tools=tools, tool_choice=tool_choice)
            return client.chat_stream(transcript, max_tokens=max_tokens, cancel=cancel, **kwargs)

        def blocking(transcript, max_tokens, tool_choice):
            """One round without streaming, for a model server that will not
            stream a request that carries tools. Stop cuts it off too."""
            chosen = sampling()
            response = client.chat(transcript, tools=tools, tool_choice=tool_choice,
                                   max_tokens=max_tokens, cache_prompt=True, extra=dict(plan.get("extra") or {}),
                                   **({"temperature": chosen["temperature"]} if "temperature" in chosen else {}),
                                   **({"cancel": cancel} if can_cancel else {}))
            response = response if isinstance(response, dict) else {}
            choices = response.get("choices")
            choice = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], dict) else {}
            message = choice.get("message") if isinstance(choice.get("message"), dict) else {}
            if isinstance(response.get("context_budget"), dict):
                yield {"delta": "", "finish_reason": None, "usage": None, "stream_used": None,
                       "context_budget": response["context_budget"]}
            event = {"delta": message.get("content") if isinstance(message.get("content"), str) else "",
                     "finish_reason": choice.get("finish_reason"),
                     "usage": response.get("usage") if isinstance(response.get("usage"), dict) else None,
                     "stream_used": False}
            reasoning = message.get("reasoning_content") or message.get("reasoning")
            if isinstance(reasoning, str) and reasoning:
                event["reasoning"] = reasoning
            if isinstance(response.get("timings"), dict):
                event["timings"] = response["timings"]
            if isinstance(message.get("tool_calls"), list):
                calls = [call for call in message["tool_calls"] if isinstance(call, dict)]
                if calls:
                    event["tool_calls"] = calls
            yield event

        def model_round(transcript, max_tokens, final):
            """One model call. Yields the client's events; degrades instead of
            failing when the model server rejects part of the request."""
            if not tools:
                yield from completion(transcript, max_tokens, None)
                return
            produced = False
            try:
                for event in completion(transcript, max_tokens, "none" if final else "auto"):
                    # The measured budget arrives before the completion opens;
                    # only model output rules the fallback out.
                    produced = produced or (isinstance(event, dict) and event.get("stream_used") is not None)
                    yield event
                return
            except HTTPError as exc:
                if produced or cancel.cancelled or exc.code not in (400, 404, 422, 500, 501):
                    raise
                exc.close()
            if final:
                # tool_choice "none" was refused: ask in words instead.
                yield from completion([*transcript, {"role": "user", "content":
                                                     "Answer now from what you have. Do not call tools."}],
                                      max_tokens, None)
            else:
                yield from blocking(transcript, max_tokens, "auto")

        def work():
            try:
                transcript = list(messages)
                max_tokens = None
                room = None
                rounds = calls = 0
                probe = getattr(client, "slots_busy", None)
                events.put(("phase", "queued" if callable(probe) and probe() is True else "prompt"))
                while True:
                    if cancel.cancelled:
                        return  # stopped: the model is not asked again
                    rounds += 1
                    final = (rounds > plan.get("rounds", 1) or calls >= chat_tools.MAX_CALLS_PER_TURN
                             or time.perf_counter() - started > chat_tools.LOOP_SECONDS)
                    events.put(("round", rounds))
                    text, pending, finish = [], None, None
                    for event in model_round(transcript, max_tokens, final):
                        if not isinstance(event, dict):
                            continue
                        events.put(("model", event))
                        if isinstance(event.get("delta"), str):
                            text.append(event["delta"])
                        if isinstance(event.get("tool_calls"), list) and event["tool_calls"]:
                            pending = event["tool_calls"]
                        finish = event.get("finish_reason") or finish
                        budget = event.get("context_budget")
                        if isinstance(budget, dict) and type(budget.get("max_output_tokens")) is int:
                            room = budget.get("max_tokens") or budget["max_output_tokens"]
                    if cancel.cancelled or not tools or not pending:
                        return
                    if final or finish == "length":
                        # A cut-off call is never run, and the step limit ends the turn.
                        events.put(("limit", "length" if finish == "length" else "tool_limit"))
                        return
                    accepted = [call for call in pending if isinstance(call, dict)][:chat_tools.MAX_CALLS_PER_ROUND]
                    transcript.append({"role": "assistant", "content": "".join(text), "tool_calls": accepted})
                    grew = 0
                    for call in accepted:
                        if cancel.cancelled:
                            return  # stopped: a tool is never started after that
                        function = call.get("function") if isinstance(call.get("function"), dict) else {}
                        events.put(("tool_call", {"id": call.get("id"), "name": function.get("name"),
                                                  "arguments": function.get("arguments"), "round": rounds}))
                        if plan.get("web_search") is False and function.get("name") in self._WEB_SEARCH_TOOLS:
                            refused_json = json.dumps({"error": "web search is turned off for this turn"})
                            outcome = {
                                "id": str(call.get("id") or ""),
                                "name": str(function.get("name") or ""),
                                "arguments": {},
                                "ok": False,
                                "content": refused_json,
                                "preview": refused_json,
                                "elapsed_ms": 0,
                            }
                        else:
                            outcome = chat_tools.run_tool_call(
                                call, role=role, state_dir=state_dir, memory_factory=self._get_memory,
                                workflow=self.workflow, prompt=submitted, user=user, chat_id=chat_id,
                                omni_factory=self._get_omni_orchestrator)
                        events.put(("tool_result", outcome))
                        transcript.append({"role": "tool", "tool_call_id": str(call.get("id") or ""),
                                           "content": outcome["content"]})
                        grew += len(outcome["content"]) + len(str(function.get("arguments") or ""))
                        calls += 1
                        if cancel.cancelled:
                            return
                    if room is not None:
                        # Later rounds reuse the first measurement, less what the tools added.
                        room = max(256, room - grew // 3 - 64)
                        max_tokens = room
            except BaseException as exc:  # noqa: BLE001 - reported to the page as an error frame
                # The model server's own reason is read here, while its
                # connection is still open (cancel closes it afterwards).
                events.put(("failure", (exc, self._upstream_message(exc) if isinstance(exc, HTTPError) else None)))
            finally:
                # True when the turn ended because someone asked it to stop.
                events.put((finished, cancel.cancelled))

        stream_id = secrets.token_hex(8)
        reply_parts = []
        steps = []
        usage = None
        finish = None
        streamed = False
        failure = failure_detail = None
        phase = "prompt"
        total_chars = reasoning_chars = chunks = completion_tokens = round_tokens = prompt_tokens = 0
        rated_tokens = round_number = spoke_round = 0
        first_token = thinking_since = thinking_last = None
        round_first = round_last = round_timed = None
        thinking_seconds = generation_seconds = 0.0
        timings = None
        slot_tokens = None
        budget_sent = False
        spoke = False
        complete = stopped = False
        leased = False
        worker = None
        worker_started = False
        lease_at = time.monotonic()

        def close_thinking(at=None):
            """End the open thinking span: at `at`, else at its last text."""
            nonlocal thinking_seconds, thinking_since
            if thinking_since is not None:
                end = at if at is not None else (thinking_last or thinking_since)
                thinking_seconds += max(0.0, end - thinking_since)
                thinking_since = None

        def close_round():
            """Count the model round that just ended, once: its thinking, and
            its generation time from the first to the last thing the model
            sent (tool-call text included). A round that arrived in one piece
            has no such span; the model server's own figure stands in."""
            nonlocal generation_seconds, rated_tokens, completion_tokens, round_tokens
            nonlocal round_first, round_last, round_timed
            close_thinking()
            seconds = round_last - round_first if round_first is not None else 0.0
            if seconds <= 0 and round_timed:
                seconds = round_timed
            if seconds > 0:
                generation_seconds += seconds
                rated_tokens += round_tokens
            completion_tokens += round_tokens
            round_tokens = 0
            round_first = round_last = round_timed = None

        try:
            with self._live_turns_lock:
                self._live_turns[stream_id] = (cancel, user, bool(identity and identity.get("legacy")))
            yield format_sse(event="start", data=json.dumps({
                "status": "streaming", "chat_id": chat_id, "user": user,
                "tools": len(tools) if tools else 0, "role": role, "stream": stream_id}))
            if plan.get("priority"):
                self._inference_activity(1)
                leased = True
            worker = threading.Thread(target=work, daemon=True, name="helix-chat")
            try:
                worker.start()
                worker_started = True
            except RuntimeError as exc:  # the system has no thread to give right now
                failure = exc
                failure_detail = "HELIX is too busy to start this reply. Try again in a moment."
            while worker_started:
                if leased and time.monotonic() - lease_at > self.CHAT_LEASE_RENEW_SECONDS:
                    # Checked on the clock every time round, not only in a
                    # silent second: a steady reply never has a silent second.
                    self._renew_foreground()
                    lease_at = time.monotonic()
                try:
                    kind, value = events.get(timeout=1.0)
                except queue.Empty:
                    yield format_sse(event="status", data=json.dumps({
                        "phase": phase, "elapsed": round(time.perf_counter() - started, 1), "tokens": chunks}))
                    continue
                if kind is finished:
                    stopped = value is True
                    break
                now = time.perf_counter()
                if kind == "failure":
                    failure, failure_detail = value
                elif kind == "phase":
                    phase = value
                elif kind == "round":
                    close_round()
                    round_number = value
                    if value > 1:
                        phase = "prompt"
                elif kind == "limit":
                    finish = value
                elif kind == "tool_call":
                    close_round()
                    phase = "tool"
                    arguments = value.get("arguments")
                    if isinstance(arguments, str) and len(arguments) > 4000:
                        value = dict(value, arguments=arguments[:4000] + "…")
                    yield format_sse(event="tool_call", data=json.dumps(value))
                elif kind == "tool_result":
                    phase = "prompt"
                    steps.append({"name": value["name"], "ok": value["ok"], "ms": value["elapsed_ms"]})
                    tool_payload = {
                        "id": value["id"], "name": value["name"], "ok": value["ok"],
                        "elapsed_ms": value["elapsed_ms"], "text": value["preview"],
                    }
                    if value.get("media"):
                        tool_payload["media"] = value["media"]
                    yield format_sse(event="tool_result", data=json.dumps(tool_payload))
                elif kind == "model":
                    event = value
                    if event.get("stream_used") is True:
                        streamed = True
                    if isinstance(event.get("usage"), dict):
                        # One usage report per model round: the reply's size is
                        # their sum, the context in use is the last one.
                        usage = event["usage"]
                        if type(usage.get("completion_tokens")) is int and usage["completion_tokens"] > 0:
                            round_tokens = usage["completion_tokens"]
                        if type(usage.get("prompt_tokens")) is int and usage["prompt_tokens"] > 0:
                            prompt_tokens = usage["prompt_tokens"]
                    finish = event.get("finish_reason") or finish
                    if isinstance(event.get("timings"), dict):
                        timings = event["timings"]
                        predicted = timings.get("predicted_ms")
                        if type(predicted) in (int, float) and predicted > 0:
                            round_timed = predicted / 1000.0
                    budget = event.get("context_budget")
                    if isinstance(budget, dict):
                        if type(budget.get("slot_tokens")) is int:
                            slot_tokens = budget["slot_tokens"]
                        if not budget_sent:
                            budget_sent = True
                            yield format_sse(event="budget", data=json.dumps(
                                dict(budget, context_tokens=slot_tokens)))
                    reasoning = event.get("reasoning")
                    delta = event.get("delta") or ""
                    if event.get("stream_used") is not None or reasoning or delta:
                        # Anything the model sends counts as generating: text,
                        # thinking, and the tool call it is writing.
                        if round_first is None:
                            round_first = now
                        round_last = now
                    if reasoning or delta:
                        chunks += 1
                        if first_token is None:
                            first_token = now
                    if isinstance(reasoning, str) and reasoning:
                        if thinking_since is None:
                            thinking_since = now
                        thinking_last = now
                        phase = "thinking"
                        reasoning_chars += len(reasoning)
                        yield format_sse(event="reasoning", data=json.dumps({"text": reasoning}))
                    elif event.get("tool_call_delta"):
                        close_thinking(now)  # the model has moved on to writing a tool call
                    if delta:
                        close_thinking(now)
                        if spoke and spoke_round != round_number:
                            # An earlier round already wrote text: this round's
                            # text starts a new paragraph, here and in the saved
                            # reply alike.
                            total_chars += 2
                            reply_parts.append("\n\n")
                            yield format_sse(event="delta", data="\n\n")
                        spoke_round = round_number
                        spoke = spoke or bool(delta.strip())
                        phase = "writing"
                        total_chars += len(delta)
                        reply_parts.append(delta)
                        yield format_sse(event="delta", data=delta)
            close_round()
            if stopped:
                # Stopped on request: whatever broke after that broke because
                # the model request was hung up on, and is not an error.
                failure = failure_detail = None
            complete = failure is None and not stopped
        finally:
            cancel.cancel()
            try:
                if worker_started:
                    # Once cancelled the worker starts no further model round
                    # and no further tool, but a tool that is already running
                    # cannot be interrupted. The busy lock stays held until it
                    # has finished, so the next request never runs beside it.
                    # The wait is bounded by the tool loop's own limit.
                    worker.join(timeout=chat_tools.LOOP_SECONDS + self.CHAT_DRAIN_MARGIN_SECONDS)
            finally:
                try:
                    if leased:
                        self._inference_activity(-1, grace=True)
                finally:
                    try:
                        if not complete:
                            # Stopped or failed part-way: keep what the person already read.
                            partial = "".join(reply_parts)
                            self._record_chat_context(identity, submitted, partial)
                            if identity is not None and partial.strip():
                                chat_id = self._persist_chat(
                                    identity, chat_id, "assistant", partial, create=not chat_saved,
                                    meta={("stopped" if failure is None else "failed"): True, "tools": steps[:24]})
                    finally:
                        with self._live_turns_lock:
                            self._live_turns.pop(stream_id, None)
        if failure is not None:
            message = str(failure)[:300] or type(failure).__name__
            if failure_detail:
                message = failure_detail
            elif isinstance(failure, TimeoutError) or "timed out" in message:
                message = ("The model did not answer in time. It may be busy with background work; "
                           "pausing autonomy in Settings frees it for chat.")
            elif not isinstance(failure, (OSError, ValueError)):
                message = "The reply stopped unexpectedly: " + message
            yield format_sse(event="error", data=json.dumps({"error": message, "chat_id": chat_id}))
            return
        elapsed = max(time.perf_counter() - started, 1e-9)
        tokens = completion_tokens if completion_tokens > 0 else max(1, (total_chars + reasoning_chars) // 4)
        reply_text = "".join(reply_parts)
        if not stopped:  # a stopped reply was saved above, marked as stopped
            self._record_chat_context(identity, submitted, reply_text)
            if identity is not None and reply_text:
                meta = {}
                if steps:
                    meta["tools"] = steps[:24]
                if thinking_seconds >= 0.05:
                    meta["thought_seconds"] = round(thinking_seconds, 1)
                chat_id = self._persist_chat(identity, chat_id, "assistant", reply_text, meta=meta or None,
                                             create=not chat_saved)
        rate = None
        if not steps and isinstance(timings, dict) and type(timings.get("predicted_per_second")) in (int, float):
            rate = float(timings["predicted_per_second"])
        elif generation_seconds > 0.05 and tokens > 1:
            # Tokens the model generated over the time it spent generating
            # them, tool calls included; a round with no measured time is
            # left out of both.
            rate = (rated_tokens if rated_tokens > 1 else tokens) / generation_seconds
        stats = {
            "tokens": tokens, "chars": total_chars,
            "elapsed_seconds": round(elapsed, 3),
            "tokens_per_second": round(rate if rate else tokens / elapsed, 2),
            "stream_used": streamed, "finish_reason": finish,
            "chat_id": chat_id, "user": user,
            "reasoning_chars": reasoning_chars,
            "thinking_seconds": round(thinking_seconds, 2),
            "generation_seconds": round(generation_seconds, 3),
            "first_token_seconds": round(first_token - started, 3) if first_token is not None else None,
            "prompt_tokens": prompt_tokens or None, "context_tokens": slot_tokens,
            "tool_calls": len(steps), "tool_errors": sum(1 for step in steps if not step["ok"])}
        if stopped:
            stats["stopped"] = True
        if isinstance(usage, dict):
            stats["usage"] = {key: usage[key] for key in ("prompt_tokens", "completion_tokens", "total_tokens")
                              if type(usage.get(key)) is int}
        if isinstance(timings, dict):
            stats["timings"] = {key: timings[key] for key in
                                ("prompt_n", "cache_n", "prompt_ms", "predicted_n", "predicted_ms",
                                 "prompt_per_second", "predicted_per_second")
                                if type(timings.get(key)) in (int, float)}
        if isinstance(plan.get("omni_controls"), dict):
            stats["controls_applied"] = plan["omni_controls"]
        yield format_sse(event="stats", data=json.dumps(stats))

    @staticmethod
    def _upstream_message(exc):
        """A model-server HTTP error in words, with the server's own reason when it gave one."""
        message = f"The model server answered HTTP {exc.code}."
        try:
            with exc:
                error = json.loads(exc.read(8192)).get("error")
            if isinstance(error, dict) and isinstance(error.get("message"), str):
                message += " " + error["message"][:400]
            elif isinstance(error, str):
                message += " " + error[:400]
        except Exception:  # noqa: BLE001 - the status alone is still useful
            pass
        return message

    def _vision(self, payload):
        """Vision chat: base64 images plus a prompt, sent as OpenAI-style
        multimodal content parts. The optional source field fetches one
        live camera frame through the agent's observe action (same
        validation: http, local/LAN hosts, no credentials, 8 MiB cap)
        and chains it into the vision call automatically - the
        observe -> vision one-command chain. The upstream must support
        image_url parts; if it does not, its own error surfaces
        honestly."""
        import base64
        from .vision import image_payload
        prompt = self._text(payload.get("prompt"), "prompt", 4000)
        images = payload.get("images") or []
        observed = None
        source = payload.get("source")
        if source is not None:
            if not isinstance(source, str) or not 1 <= len(source) <= 500:
                raise ValueError("vision source must be a URL string under 500 characters")
            from .agent import observe
            observed = observe(source)
            if observed.get("status") != 200:
                raise ValueError("vision source: " + str(observed.get("error", "unreachable"))[:300])
            images = list(images) + [observed["base64"]]
        if not isinstance(images, list) or not 1 <= len(images) <= 4:
            raise ValueError("vision needs 1-4 images (a source frame counts as one)")
        parts = []
        for index, image in enumerate(images):
            if not isinstance(image, str) or not image:
                raise ValueError(f"image {index} must be a base64 string")
            try:
                raw = base64.b64decode(image, validate=True)
            except ValueError:
                raise ValueError(f"image {index} is not valid base64")
            if len(raw) > 8_000_000:
                raise ValueError(f"image {index} exceeds 8 MB decoded")
            try:
                parts.extend(image_payload(raw, ""))
            except (ValueError, OSError) as exc:
                raise ValueError(f"image {index}: {exc}") from None
        parts.append({"type": "text", "text": prompt})
        started = time.perf_counter()
        response = self.workflow.client.chat(
            [{"role": "user", "content": parts}], max_tokens=None)
        elapsed = max(time.perf_counter() - started, 1e-9)
        reply = ""
        choices = response.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            message = choices[0].get("message") or {}
            reply = message.get("content") if isinstance(message, dict) else ""
        response["vision"] = True
        if observed is not None:
            response["vision_source"] = observed.get("source")
        response["tokens_per_second"] = round(max(1, len(reply) // 4) / elapsed, 2)
        response["elapsed_seconds"] = round(elapsed, 3)
        return response

    def _mcp_bridge(self, request):
        """HTTP bridge over the stdio MCP server: one JSON-RPC request or
        a batch. The standard transport stays stdio (python -m
        qwen_learning.mcp); this endpoint exists for agents that only
        speak HTTP. Dispatch and receipts stay identical."""
        from . import mcp
        handle = getattr(mcp, "handle_request", None)
        if handle is None:
            raise ValueError("MCP dispatch is unavailable in this build")
        if isinstance(request, list):
            if not request or len(request) > 16:
                raise ValueError("MCP batch must hold 1-16 requests")
            return {"responses": [handle(item) if isinstance(item, dict) else
                    {"jsonrpc": "2.0", "id": None,
                     "error": {"code": -32600, "message": "Invalid Request"}}
                    for item in request]}
        if not isinstance(request, dict):
            raise ValueError("MCP request must be a JSON-RPC object or batch")
        return handle(request)

    def _tool_doc(self, payload):
        """The deep documentation for one tool kind, on demand only."""
        from .tool_docs import KNOWN_KINDS, tool_doc
        kind = self._text(payload.get("kind"), "kind", 64)
        if kind not in KNOWN_KINDS:
            raise ValueError("unknown tool kind; known: " + ", ".join(KNOWN_KINDS))
        return {"kind": kind, "doc": tool_doc(kind)}

    def _record_voice_receipt(self, short_kind, kind, *, ok, elapsed_ms, detail=None):
        """Atomically persist one compact, privacy-safe voice receipt in <state_dir>/receipts/.

        Never stores raw spoken text, transcripts, audio bytes, or secrets, and
        never fails a voice request if the state directory is absent or unwritable.
        """
        try:
            state_dir = self._state_path()
            if state_dir is None or not state_dir.is_dir():
                return None
            import tempfile
            import uuid
            receipts_dir = state_dir / "receipts"
            receipts_dir.mkdir(parents=True, exist_ok=True)
            receipt = {
                "schema": "helix.voice_receipt.v1",
                "kind": kind,
                "status": "verified" if ok else "failed",
                "ok": bool(ok),
                "created_at": int(time.time()),
                "cost": {"elapsed_ms": float(elapsed_ms)},
            }
            if isinstance(detail, dict):
                receipt.update(detail)
            payload = json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n"
            name = f"voice-{short_kind}-{int(time.time() * 1000)}-{uuid.uuid4().hex[:12]}.json"
            target = receipts_dir / name
            fd, tmp = tempfile.mkstemp(dir=str(receipts_dir), prefix=".voice-receipt.", suffix=".tmp")
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as handle:
                    handle.write(payload)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(tmp, target)
            except BaseException:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
                raise
            return target
        except Exception:  # noqa: BLE001 - voice receipts are best-effort telemetry
            return None

    def _voice_transcribe(self, payload):
        import base64
        import math
        from .voice import transcribe
        encoded = self._text(payload.get("audio_base64"), "audio_base64", 8_000_000)
        try:
            audio = base64.b64decode(encoded, validate=True)
        except ValueError:
            raise ValueError("audio_base64 is not valid base64")
        started = time.perf_counter()
        result = transcribe(audio)
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        ok = bool(isinstance(result, dict) and result.get("ok"))
        text_val = result.get("text") if isinstance(result, dict) else ""
        backend_ms = result.get("elapsed_ms") if isinstance(result, dict) else None
        detail = {
            "input_bytes": len(audio),
            "transcript_chars": len(text_val) if isinstance(text_val, str) else 0,
        }
        if isinstance(backend_ms, (int, float)) and not isinstance(backend_ms, bool) and math.isfinite(backend_ms):
            detail["backend_elapsed_ms"] = round(float(backend_ms), 2)
        if not ok and isinstance(result, dict) and result.get("error"):
            detail["error"] = str(result.get("error"))[:160]
        self._record_voice_receipt("stt", "voice_transcribe", ok=ok, elapsed_ms=elapsed_ms, detail=detail)
        return result

    def _voice_speak(self, payload):
        import base64
        from .voice import speak
        text = self._text(payload.get("text"), "text", 2000)
        voice_value = payload.get("voice")
        voice = None if voice_value in (None, "") else self._text(voice_value, "voice", 64)
        rate = payload.get("rate")
        if rate is not None and (type(rate) is not int or not 50 <= rate <= 300):
            raise ValueError("rate must be an integer from 50 through 300")
        options = {}
        if voice is not None:
            options["voice"] = voice
        if rate is not None:
            options["rate"] = rate
        started = time.perf_counter()
        try:
            audio = speak(text, **options)
        except RuntimeError as exc:
            elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
            detail = {"text_chars": len(text), "audio_bytes": 0, "format": "wav", "error": str(exc)[:160]}
            if voice is not None:
                detail["voice"] = voice
            if rate is not None:
                detail["rate"] = rate
            self._record_voice_receipt("tts", "voice_speak", ok=False, elapsed_ms=elapsed_ms, detail=detail)
            raise ValueError("TTS unavailable: " + str(exc)[:200]) from None
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        detail = {"text_chars": len(text), "audio_bytes": len(audio), "format": "wav"}
        if voice is not None:
            detail["voice"] = voice
        if rate is not None:
            detail["rate"] = rate
        self._record_voice_receipt("tts", "voice_speak", ok=True, elapsed_ms=elapsed_ms, detail=detail)
        return {"audio_base64": base64.b64encode(audio).decode(),
                "bytes": len(audio), "format": "wav"}

    def _voice_identity_status(self):
        from .omni_voice_identity import NeuralVoiceEngine
        state_dir = self._state_path() or Path(self.workflow.state_dir)
        return NeuralVoiceEngine(state_dir=state_dir).status()

    def _voice_identity_action(self, payload):
        import base64
        from .omni_voice_identity import (
            NeuralVoiceEngine,
            VoiceProsodyControls,
            evolve_voice_from_feedback,
            extract_voice_reference_fingerprint,
            make_preset_voice_profile,
            sanitize_voice_id,
        )

        op = self._text(payload.get("op", "status"), "op", 32).lower()
        state_dir = self._state_path() or Path(self.workflow.state_dir)
        eng = NeuralVoiceEngine(state_dir=state_dir)
        store = eng.store
        started = time.perf_counter()

        if op in ("status", "list"):
            return eng.status()

        if op in ("select", "preset"):
            preset_name = payload.get("preset")
            voice_id = payload.get("voice_id")
            if preset_name:
                prof = make_preset_voice_profile(self._text(preset_name, "preset", 64))
                if voice_id:
                    prof.voice_id = sanitize_voice_id(self._text(voice_id, "voice_id", 64))
            elif voice_id:
                prof = store.load_profile(self._text(voice_id, "voice_id", 64))
            else:
                raise ValueError("select/preset requires voice_id or preset")
            if payload.get("display_name"):
                prof.display_name = self._text(payload.get("display_name"), "display_name", 80)
            store.save_profile(prof, set_active=True)
            elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
            self._record_voice_receipt("id", "voice_identity", ok=True, elapsed_ms=elapsed_ms, detail={"op": op, "voice_id": prof.voice_id})
            return {"ok": True, "profile": prof.to_dict(), "status": eng.status()}

        if op == "customize":
            vid = self._text(payload.get("voice_id"), "voice_id", 64) if payload.get("voice_id") else None
            prof = store.load_profile(vid)
            if payload.get("display_name"):
                prof.display_name = self._text(payload.get("display_name"), "display_name", 80)
            if "prosody" in payload and payload["prosody"] is not None:
                if type(payload["prosody"]) is not dict:
                    raise ValueError("prosody must be an object")
                merged = prof.prosody.to_dict()
                merged.update(payload["prosody"])
                prof.prosody = VoiceProsodyControls.from_dict(merged)
            if "base_f0_hz" in payload and payload["base_f0_hz"] is not None:
                if isinstance(payload["base_f0_hz"], bool) or not isinstance(payload["base_f0_hz"], (int, float)):
                    raise ValueError("base_f0_hz must be a number")
                prof.base_f0_hz = round(max(70.0, min(340.0, float(payload["base_f0_hz"]))), 2)
            if "spectral_tilt" in payload and payload["spectral_tilt"] is not None:
                if isinstance(payload["spectral_tilt"], bool) or not isinstance(payload["spectral_tilt"], (int, float)):
                    raise ValueError("spectral_tilt must be a number")
                prof.spectral_tilt = round(max(-1.5, min(0.5, float(payload["spectral_tilt"]))), 4)
            prof.evolution_step += 1
            prof.refresh_backend_mappings()
            store.save_profile(prof, set_active=True)
            elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
            self._record_voice_receipt("id", "voice_identity", ok=True, elapsed_ms=elapsed_ms, detail={"op": op, "voice_id": prof.voice_id})
            return {"ok": True, "profile": prof.to_dict(), "status": eng.status()}

        if op == "evolve":
            vid = self._text(payload.get("voice_id"), "voice_id", 64) if payload.get("voice_id") else None
            prof = store.load_profile(vid)
            rating = payload.get("rating", 0.0)
            if isinstance(rating, bool) or not isinstance(rating, (int, float)):
                raise ValueError("rating must be a number in [-1, 1]")
            cues = payload.get("cues")
            if cues is not None and not isinstance(cues, (list, str)):
                raise ValueError("cues must be a string or list of strings")
            ev = evolve_voice_from_feedback(prof, rating=float(rating), cues=cues)
            store.save_profile(prof, set_active=True)
            store.append_evolution_event({"op": "evolve", "voice_id": prof.voice_id, "applied_cues": ev["applied_cues"], "rating": ev["rating"]})
            elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
            self._record_voice_receipt("id", "voice_evolve", ok=True, elapsed_ms=elapsed_ms, detail={"voice_id": prof.voice_id, "cues_count": len(ev["applied_cues"])})
            return {"ok": True, "evolution": ev, "profile": prof.to_dict()}

        if op == "clone":
            vid = self._text(payload.get("voice_id"), "voice_id", 64) if payload.get("voice_id") else None
            prof = store.load_profile(vid)
            encoded = self._text(payload.get("audio_base64"), "audio_base64", 8_000_000)
            try:
                raw_audio = base64.b64decode(encoded, validate=True)
            except ValueError:
                raise ValueError("audio_base64 is not valid base64") from None
            fname = self._text(payload.get("filename", "reference.wav"), "filename", 128)
            blend_w = payload.get("blend_weight", 0.75)
            if isinstance(blend_w, bool) or not isinstance(blend_w, (int, float)):
                raise ValueError("blend_weight must be a number in (0, 1]")
            fp = extract_voice_reference_fingerprint(raw_audio, filename=fname)
            clone_rep = prof.clone_from_reference(fp, blend_weight=float(blend_w))
            store.save_profile(prof, set_active=True)
            store.append_evolution_event({"op": "clone", "voice_id": prof.voice_id, "post_clone_cosine": clone_rep["post_clone_cosine"]})
            elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
            self._record_voice_receipt("id", "voice_clone", ok=True, elapsed_ms=elapsed_ms, detail={"voice_id": prof.voice_id, "input_bytes": len(raw_audio)})
            return {"ok": True, "clone": clone_rep, "profile": prof.to_dict()}

        raise ValueError("Unknown voice identity op (expected status, list, select, preset, customize, evolve, or clone)")

    CHAT_GRACE_SECONDS = 120.0
    # A long reply renews its lease this often (the lease itself lasts longer).
    CHAT_LEASE_RENEW_SECONDS = 300.0
    # After Stop or a dropped connection the busy lock waits for the turn's
    # worker for as long as the tool loop may run (chat_tools.LOOP_SECONDS)
    # plus this margin.
    CHAT_DRAIN_MARGIN_SECONDS = 60.0
    # Lease sources this service writes. A live lease from anyone else (GPU
    # tuning, a benchmark run) is theirs: never replaced, never removed.
    OWN_LEASES = ("inference", "chat-recent")

    @staticmethod
    def _lease(change, *args, **kwargs):
        """One change to the lease file. On Windows the file cannot be
        replaced or removed in the instant a reader has it open, so a
        refused attempt is tried again a few times before giving up."""
        for attempt in range(6):
            try:
                return change(*args, **kwargs)
            except PermissionError:
                if attempt == 5:
                    raise
                time.sleep(0.005 * (attempt + 1))

    def _renew_foreground(self):
        """Extend our live lease during a long turn (it expires by itself)."""
        state = self._state_path()
        token = self._foreground_token
        if state is None or token is None:
            return
        try:
            from . import foreground
            live = foreground.active(state)
            if live is None or live.get("token") == token:
                self._lease(foreground.activate, state, "inference", token=token)
        except (OSError, ValueError):
            pass

    def _end_chat_grace(self):
        """Drop the quiet period kept after a chat reply, if one is running.
        A reply that is being written right now keeps its own lease."""
        state = self._state_path()
        if state is None:
            return
        try:
            from . import foreground
            self._lease(foreground.release, state, source="chat-recent")
        except (OSError, ValueError):
            pass

    def _asked_research_running(self):
        """True while a research run the operator asked for is under way."""
        scheduler = self._research
        return scheduler is not None and scheduler.mode == "once" and scheduler.thread is not None

    def _inference_activity(self, delta, grace=False):
        with self._inference_lock:
            before = self._inference_count
            self._inference_count += delta
            after = self._inference_count
            if self._inference_count:
                self.inference_busy.set()
            else:
                self.inference_busy.clear()
        # Serialize foreground lease transitions under _inference_lock so a finishing
        # request can never steal and release a newly started request's active lease token!
        state = self._state_path()
        usable_state = state is not None and Path(state).is_dir()
        if usable_state and before == 0 and after > 0:
            try:
                from . import foreground
                with self._inference_lock:
                    if self._inference_count > 0 and self._foreground_token is None:
                        live = foreground.active(state)
                        if live is None or live.get("source") in self.OWN_LEASES:
                            self._foreground_token = self._lease(foreground.activate, state, "inference").get("token")
            except (OSError, ValueError):
                pass
        elif usable_state and before > 0 and after == 0:
            try:
                from . import foreground
                with self._inference_lock:
                    if self._inference_count > 0:
                        return
                    token, self._foreground_token = self._foreground_token, None
                if token is not None:
                    self._lease(foreground.release, state, token=token)
                if grace and foreground.active(state) is None and not self._asked_research_running():
                    self._lease(foreground.activate, state, "chat-recent", ttl=self.CHAT_GRACE_SECONDS)
            except (OSError, ValueError):
                pass

    def _inference(self, method, path, headers, body):
        from .inference import (MODELS, RESEARCH_MODEL, InferenceError, complete,
                               completion_payload, completion_response, validate,
                               validate_completion, with_research_context)

        try:
            key = os.environ.get("HELIX_INFERENCE_API_KEY")
            if not key:
                if self.remote_ok:
                    raise InferenceError(503, "Configure HELIX_INFERENCE_API_KEY for network access.",
                                         "inference_key_required")
                key = self.token
            scheme, _, credential = headers.get("authorization", "").partition(" ")
            if scheme.lower() != "bearer" or not hmac.compare_digest(credential.encode(), key.encode()):
                raise InferenceError(401, "A valid inference bearer key is required.", "invalid_api_key")
            if key == self.token and self._identity(headers) is None:
                raise InferenceError(401, "Configure a dedicated inference key or supply a user session.",
                                     "authentication_required")
            if self._rate_limited(key):
                raise InferenceError(429, "HELIX request rate limit exceeded.", "rate_limit_exceeded")
            self._metric("requests_total")
            if method == "GET" and path == "/v1/models":
                return self._json(200, {"object": "list", "data": MODELS})
            if method != "POST" or path not in ("/v1/chat/completions", "/v1/completions"):
                raise InferenceError(404, "Unknown endpoint.", "not_found")
            if headers.get("content-type", "").partition(";")[0].strip().lower() != "application/json":
                raise InferenceError(415, "Use application/json.")
            if len(body) > MAX_BODY_BYTES:
                raise InferenceError(413, "Request body too large.")
            try:
                request = json.loads(body, parse_constant=_reject_constant, object_pairs_hook=_no_duplicate_keys)
            except (ValueError, RecursionError):
                raise InferenceError(400, "Invalid JSON request.") from None
            is_completion = path == "/v1/completions"
            if is_completion:
                completion = validate_completion(request)
                payload = completion_payload(completion)
            else:
                payload = validate(request)
            if payload["model"] == RESEARCH_MODEL:
                payload["messages"] = with_research_context(payload["messages"], self._state_path())
            self._metric("requests_v1_completions" if is_completion else "requests_v1_chat_completions")
            try:
                client = self._client_for(path, payload)
                if urlsplit(client.base_url).port == self.port:
                    raise InferenceError(502, "The model route points back to HELIX.", "invalid_upstream")
            except ValueError as exc:
                raise InferenceError(502, "Invalid model route.", "invalid_upstream") from exc
            self._inference_activity(1)
            stream_owns_activity = False
            try:
                result = complete(client, payload, lambda: self._inference_activity(-1))
                if is_completion:
                    return self._json(200, completion_response(result, payload["model"]))
                if payload.get("stream"):
                    self._metric("streams_total")
                    stream_owns_activity = True
                    return 200, "text/event-stream; charset=utf-8", result
                return self._json(200, result)
            finally:
                if not stream_owns_activity:
                    self._inference_activity(-1)
        except InferenceError as exc:
            self._metric("failures_total")
            return self._json(exc.status, exc.body)

    def _client_for(self, path, payload):
        """A routed client for model-calling endpoints when
        HELIX_MODEL_ROUTES is armed; otherwise the workflow's client."""
        current = self._inference_client if path in ("/v1/chat/completions", "/v1/completions") else self.workflow.client
        router = getattr(self, "_router", None)
        if router is None:
            return current
        kind = None
        if path in ("/api/job", "/api/solve", "/api/auto") and isinstance(payload, dict):
            job = payload.get("job")
            if isinstance(job, dict):
                kind = job.get("kind")
        requested_model = None
        if path in ("/api/chat", "/api/chat-stream", "/v1/chat/completions") and isinstance(payload, dict):
            requested_model = payload.get("model")
        base, model = router.resolve(kind, current.base_url, current.model,
                                     requested_model=requested_model)
        if base == current.base_url and model == current.model:
            return current
        key = (base, model)
        if key not in self._routed_clients:
            from .client import LocalClient
            self._routed_clients[key] = LocalClient(base, model)
        return self._routed_clients[key]

    def _receipt_summary(self, result):
        """Compact receipt facts for webhooks: status/kind/strategy/cost.
        Never the receipt itself, the prompt, or any secret."""
        if not isinstance(result, dict):
            return {"status": "unknown"}
        receipt = result.get("receipt")
        if not isinstance(receipt, dict):
            return {"status": result.get("status", "unknown")}
        arm = receipt.get("arm") if isinstance(receipt.get("arm"), dict) else {}
        cost = receipt.get("cost") if isinstance(receipt.get("cost"), dict) else {}
        return {"status": receipt.get("status"), "kind": receipt.get("kind"),
                "strategy": arm.get("strategy"),
                "cost": {key: cost.get(key) for key in
                         ("evaluations", "verified_evaluations", "elapsed_ms")
                         if key in cost}}

    def _webhook(self, event, payload):
        try:
            from .webhooks import notify
            notify(event, payload)
        except Exception:
            pass  # delivery can never break the request

    def _guarded_stream(self, generator):
        """Hold the busy lock for the stream's whole lifetime: released in
        the generator's finally (exhaustion, error, or close)."""
        lock = self.lock

        def guarded():
            try:
                yield  # Prime the finally block before the HTTP layer receives the stream.
                yield from generator
            finally:
                lock.release()
        stream = guarded()
        next(stream)
        return stream

    def _rate_limited(self, key=None):
        if os.environ.get("HELIX_RATE_LIMIT_PER_MIN") == "0":
            return False  # documented escape hatch
        if self._rate_limiter is None:
            from .ratelimit import RateLimiter
            self._rate_limiter = RateLimiter()
        return not self._rate_limiter.allow(key or self.token)

    def _metric(self, name, amount=1):
        if self._service_metrics is None:
            from .metrics import Metrics
            self._service_metrics = Metrics()
        self._service_metrics.inc(name, amount)

    def _note_result(self, result):
        if isinstance(result, dict) and isinstance(result.get("receipt"), dict) \
                and result["receipt"].get("status") == "verified":
            self._metric("receipts_verified")

    def _ab_assign(self, context):
        """Live A/B assignment for incoming jobs; None when no experiment
        is armed (HELIX_AB_EXPERIMENT + a matching state-live/ab-policy.json)."""
        experiment = os.environ.get("HELIX_AB_EXPERIMENT", "").strip()
        if not experiment:
            return None
        try:
            if self._live_ab is None:
                from .ab import LiveAB
                policy_path = Path(self.workflow.state_dir) / "ab-policy.json"
                if not policy_path.is_file():
                    return None
                existing = json.loads(policy_path.read_text(encoding="utf-8"))
                if (not isinstance(existing, dict)
                        or existing.get("experiment") != experiment
                        or not existing.get("policies")):
                    return None
                self._live_ab = LiveAB(self.workflow.state_dir,
                                       experiment=experiment, policies={})
            return self._live_ab.assign(json.dumps(context, sort_keys=True))
        except (OSError, ValueError, TypeError):
            return None

    def _ab_score(self, policy, result):
        if policy is None or self._live_ab is None:
            return
        reward = 0.0
        if isinstance(result, dict) and isinstance(result.get("receipt"), dict):
            receipt = result["receipt"]
            verification = receipt.get("verification") or {}
            if receipt.get("status") == "verified" and verification.get("passed"):
                reward = 1.0
        try:
            self._live_ab.score(policy, reward)
        except (OSError, ValueError):
            pass

    def _run_auto_commands(self, result):
        """The auto flow may run the safe learning/inspection commands the
        model emitted in its answer; conversation/world-mutating commands
        are refused with an explanation."""
        from .autocommands import parse_model_commands, allowed_in_auto
        text = ""
        if isinstance(result, dict):
            text = str(result.get("answer") or result.get("reply") or "")
        executed = []
        for command, args in parse_model_commands(text):
            if not allowed_in_auto(command):
                executed.append({"command": command,
                                 "refused": "not allowed in the auto flow"})
                continue
            try:
                from .commands import handle_command
                outcome = handle_command((command + " " + args).strip(),
                                         Path(self.workflow.state_dir),
                                         memory=self._get_memory(),
                                         allow_writes=self.allow_model_weight_writes)
                executed.append({"command": command, "result": outcome})
            except (TypeError, ValueError, OSError) as exc:
                executed.append({"command": command, "error": str(exc)[:200]})
        return executed

    # ---- local users, per-user chats, settings, company, autonomy ----
    _SETTING_ENV = {"multiuser": "HELIX_MULTIUSER",
                    "company_mode": "HELIX_COMPANY_MODE",
                    "autonomy_enabled": "HELIX_AUTONOMY_ENABLED",
                    "tool_policy": "HELIX_TOOL_POLICY",
                    "extensions": "HELIX_EXTENSIONS"}

    def _state_path(self):
        """The workflow state dir, or None for test doubles without a real
        filesystem path (Path(Mock) must not become a chat failure)."""
        try:
            return Path(self.workflow.state_dir)
        except (TypeError, ValueError):
            return None

    def _get_research(self):
        with self._research_lock:
            if self._research is None:
                from . import foreground
                state = Path(self.workflow.state_dir)
                # A research turn that is already generating hands the model
                # back when someone starts chatting, then picks up afterwards.
                self._research = ResearchScheduler(
                    state, foreground.yielding(self._inference_client, state).chat,
                    lambda: self.lock.locked() or self.inference_busy.is_set())
            return self._research

    def _comfyui_action(self, headers, payload):
        identity = self._require_identity(headers)
        from . import comfyui
        state = Path(self.workflow.state_dir)
        op = payload.get("op", "status")
        if op == "status":
            return comfyui.status()
        if op == "list":
            return comfyui.list_workflows(state)
        if op == "load":
            return comfyui.load_workflow(state, self._text(payload.get("name"), "name", 64))
        if op in ("save", "run") and identity.get("role") != "operator":
            raise _Forbidden("Only an operator may save or run workflows.")
        if op == "save":
            return comfyui.save_workflow(state, self._text(payload.get("name"), "name", 64),
                                          payload.get("workflow"))
        if op == "run":
            workflow = payload.get("workflow")
            if workflow is None and payload.get("name"):
                workflow = comfyui.load_workflow(state, self._text(payload.get("name"), "name", 64))["workflow"]
            return comfyui.submit(workflow, state_dir=state)
        raise ValueError("op must be status, list, load, save or run")

    def _research_action(self, payload):
        op = payload.get("op")
        if op not in ("start", "stop", "once"):
            raise ValueError("op must be start, stop or once")
        if op == "stop":
            if set(payload) != {"op"}:
                raise ValueError("stop accepts only op")
            scheduler = self._get_research()
            scheduler.stop()
        else:
            topic = payload.get("topic", "")
            if type(topic) is not str or len(topic) > 400:
                raise ValueError("topic must be a string of at most 400 characters")
            interval = None
            if "interval_seconds" in payload:
                if op == "once":
                    raise ValueError("interval_seconds applies only to continuous research")
                interval = self._integer(payload["interval_seconds"], "interval_seconds", 10, 86400)
            scheduler = self._get_research()
            scheduler.start("once" if op == "once" else "continuous", interval=interval, topic=topic.strip())
            # The operator asked for this run, so it does not sit out the
            # quiet period kept after a chat reply. (A request that is
            # refused raises before this line and changes nothing.)
            self._end_chat_grace()
        return scheduler.status()

    def _setting_on(self, name, state_dir):
        try:
            from .settings import enabled
            return bool(enabled(name, state_dir))
        except (ImportError, OSError, ValueError, TypeError):
            flag = self._SETTING_ENV.get(name)
            if flag is None:
                return True
            return os.environ.get(flag, "on").strip().lower() not in ("off", "0", "false", "no")

    def _user_module(self):
        try:
            from . import users
            return users
        except ImportError:
            return None

    def _identity(self, headers):
        """Resolve the local user for this request. None means a login is
        required: accounts exist and multiuser is on, but no valid session
        was presented. Token-only requests stay the legacy operator while
        no accounts exist (or multiuser is off), so the existing surfaces
        keep working before anyone registers."""
        state_dir = self._state_path()
        if state_dir is None:
            return {"name": "operator", "role": "operator", "legacy": True}
        users = self._user_module()
        if users is not None:
            token = _header_value(headers, "X-Qwen-Session")
            if token:
                try:
                    name = users.verify_session(token, state_dir=state_dir)
                    entry = users.get_user(name, state_dir=state_dir) if name else None
                except (OSError, ValueError, TypeError):
                    name, entry = None, None
                if name:
                    return {"name": name, "role": (entry or {}).get("role", "member"),
                            "legacy": False}
        try:
            # Fail closed via locked users.has_accounts(): corrupt/locked users.json NEVER grants legacy operator!
            has_any_accounts = users.has_accounts(state_dir=state_dir) if users is not None else False
        except (OSError, ValueError, TypeError):
            has_any_accounts = True
        try:
            multiuser = (users.multiuser_enabled(state_dir=state_dir)
                         if users is not None
                         else self._setting_on("multiuser", state_dir))
        except (OSError, ValueError, TypeError):
            multiuser = self._setting_on("multiuser", state_dir)
        if not multiuser or not has_any_accounts:
            return {"name": "operator", "role": "operator", "legacy": True}
        return None

    def _require_identity(self, headers):
        identity = self._identity(headers)
        if identity is None:
            raise _LoginRequired()
        return identity

    def _require_operator(self, headers):
        identity = self._require_identity(headers)
        if identity.get("role") != "operator":
            raise _Forbidden()
        return identity

    @staticmethod
    def _chat_rate_key(identity, remote):
        """Per account when signed in; per remote address for the legacy
        token identity (the only identity available before accounts exist)."""
        remote_text = ""
        if remote is not None:
            text = str(remote)[:64]
            remote_text = "".join(ch for ch in text if 32 <= ord(ch) < 127)
        if identity is not None and not identity.get("legacy"):
            return "user:" + str(identity.get("name") or "unknown")
        return "ip:" + (remote_text or "local")

    def _enforce_chat_rate(self, identity, remote):
        """Apply the per-identity chat limit; raise _RateLimited on 429.

        A missing or broken user/settings module never blocks chat: the
        limiter is advisory hardening and degrades to allow."""
        users = self._user_module()
        if users is None:
            return
        try:
            state_dir = self._state_path()
            limit = (users.chat_rate_limit_per_min(state_dir=state_dir)
                     if state_dir is not None
                     else users.DEFAULT_CHAT_RATE_LIMIT_PER_MIN)
            key = self._chat_rate_key(identity, remote)
            allowed, retry_after = users.enforce_chat_rate(key, limit=limit)
        except (OSError, ValueError, TypeError, AttributeError):
            return
        if not allowed:
            raise _RateLimited(int(retry_after), int(limit))

    def _chat_state_dir(self, identity):
        """Commands and rolling context live beside the user's saved chats
        when a real account is active; the legacy shared state dir
        otherwise."""
        base = self._state_path()
        if base is None:
            return None
        if identity is not None and not identity.get("legacy"):
            users = self._user_module()
            if users is not None:
                try:
                    return users.user_chat_dir(base, identity["name"])
                except (OSError, ValueError, TypeError):
                    return base
        return base

    def _chat_exists(self, identity, chat_id):
        """True when this person's saved chat is in the store right now."""
        users = self._user_module()
        state_dir = self._state_path()
        if identity is None or chat_id is None or users is None or state_dir is None:
            return False
        try:
            return users.get_chat(state_dir, identity["name"], chat_id) is not None
        except (OSError, ValueError, TypeError):
            return False

    def _persist_chat(self, identity, chat_id, role, content, meta=None, once=False, create=True):
        """Best-effort save: a broken user store never loses a reply.
        once=True skips a turn identical to the chat's last one, so retrying
        a message whose reply failed does not save the question twice.
        create=False saves only into a chat that still exists: a chat the
        person deleted while its reply was being written stays deleted."""
        if identity is None or not isinstance(content, str) or not content:
            return chat_id
        users = self._user_module()
        state_dir = self._state_path()
        if users is None or state_dir is None:
            return chat_id
        try:
            if once and chat_id is not None:
                existing = users.get_chat(state_dir, identity["name"], chat_id)
                turns = existing.get("turns") if isinstance(existing, dict) else None
                if turns and turns[-1].get("role") == str(role) and turns[-1].get("content") == content:
                    return chat_id
            options = {"meta": meta} if isinstance(meta, dict) else {}
            if not create:
                options["create"] = False
            saved = users.append_turn(state_dir, identity["name"],
                                      str(role), content, chat_id=chat_id, **options)
            if isinstance(saved, dict) and isinstance(saved.get("chat_id"), str):
                return saved["chat_id"]
        except (OSError, ValueError, TypeError):
            pass
        return chat_id

    LOGIN_WINDOW_SECONDS = 300.0
    LOGIN_FAILURE_LIMIT = 5

    def _login_key(self, name, remote):
        return (str(remote or "local")[:80], str(name or "")[:32].lower())

    def _reserve_login_attempt(self, name, remote):
        """Count one sign-in attempt for this name and address before the
        password is looked at, or refuse it when the limit is reached.

        Checking the count and adding to it happen in one step, so guesses
        sent at the same moment cannot all pass under the limit. A wrong
        answer leaves the attempt counted; a good sign-in clears the count
        (_clear_login_failures); an attempt that never got an answer gives
        its place back (_release_login_attempt)."""
        key = self._login_key(name, remote)
        now = time.time()
        window = self.LOGIN_WINDOW_SECONDS
        with self._login_lock:
            attempts = [stamp for stamp in self._login_failures.get(key, []) if now - stamp < window]
            if len(attempts) >= self.LOGIN_FAILURE_LIMIT:
                self._login_failures[key] = attempts
                raise _LoginThrottled(max(1, int(window - (now - attempts[0]))))
            attempts.append(now)
            self._login_failures[key] = attempts
            if len(self._login_failures) > 4096:
                for old in [item for item, stamps in self._login_failures.items()
                            if not any(now - stamp < window for stamp in stamps)]:
                    del self._login_failures[old]
                # Hard cap even when all 4096+ entries are within the active window (prevents O(N^2) spray DoS)
                while len(self._login_failures) > 4096:
                    oldest_key = min(self._login_failures, key=lambda k: self._login_failures[k][-1])
                    del self._login_failures[oldest_key]
        return key, now

    def _release_login_attempt(self, reservation):
        key, stamp = reservation
        with self._login_lock:
            attempts = self._login_failures.get(key)
            if attempts and stamp in attempts:
                attempts.remove(stamp)

    def _clear_login_failures(self, name, remote):
        with self._login_lock:
            self._login_failures.pop(self._login_key(name, remote), None)

    def _user_login(self, payload, remote=None):
        users = self._user_module()
        if users is None:
            raise ValueError("the local user store is not available")
        name = self._text(payload.get("name"), "name", 32)
        password = payload.get("password")
        if not isinstance(password, str) or not 8 <= len(password) <= 200:
            raise ValueError("password must be 8-200 characters")
        attempt = self._reserve_login_attempt(name, remote)
        try:
            result = users.login(name, password, state_dir=Path(self.workflow.state_dir),
                                 remote=remote)
            if not isinstance(result, dict):
                raise ValueError("login failed")
        except BaseException:
            self._release_login_attempt(attempt)  # no answer either way: not a wrong guess
            raise
        if not result.get("ok"):
            raise _LoginFailed(str(result.get("error", "invalid name or password")))
        self._clear_login_failures(name, remote)
        return result

    def _user_register(self, headers, payload):
        users = self._user_module()
        if users is None:
            raise ValueError("the local user store is not available")
        name = self._text(payload.get("name"), "name", 32)
        password = payload.get("password")
        if not isinstance(password, str) or not 8 <= len(password) <= 200:
            raise ValueError("password must be 8-200 characters")
        state = Path(self.workflow.state_dir)
        # One account at a time (email-link accounts included): looking at
        # who exists and creating the account must not interleave, or two
        # people registering at the same moment would both find the store
        # empty and both become operators.
        with self._account_lock:
            existing = users.has_accounts(state_dir=state)
            open_mode = self._setting_on("open_registration", state)
            if existing and not open_mode:
                identity = self._require_operator(headers)
                actor = identity.get("name", "operator")
            else:
                identity = self._identity(headers)
                actor = (identity or {}).get("name", "self-registration")
            # Bootstrap: the first account on a fresh install must be an operator,
            # otherwise nobody can create the next account or administer settings.
            role = "operator" if not existing else "member"
            users.create_user(name, password, role=role, state_dir=state, actor=actor)
        return {"ok": True, "user": users.get_user(name, state_dir=state)}

    MAGIC_WINDOW_SECONDS = 600.0
    MAGIC_PER_REMOTE = 6
    MAGIC_PER_ADDRESS = 3

    def _check_magic_throttle(self, email, remote):
        """Bound how many sign-in emails one caller, and one address, can
        cause: nobody can use this server to flood a mailbox."""
        now = time.time()
        keys = (("remote", str(remote or "local")[:80], self.MAGIC_PER_REMOTE),
                ("address", email, self.MAGIC_PER_ADDRESS))
        with self._login_lock:
            for key in [key for key, stamps in self._magic_requests.items()
                        if not any(now - stamp < self.MAGIC_WINDOW_SECONDS for stamp in stamps)]:
                del self._magic_requests[key]
            for kind, value, limit in keys:
                stamps = [stamp for stamp in self._magic_requests.get((kind, value), [])
                          if now - stamp < self.MAGIC_WINDOW_SECONDS]
                if len(stamps) >= limit:
                    raise _LoginThrottled(self.MAGIC_WINDOW_SECONDS - (now - stamps[0]))
            if len(self._magic_requests) > 2048:
                raise _LoginThrottled(60)
            for kind, value, _limit in keys:
                self._magic_requests.setdefault((kind, value), []).append(now)

    def _public_base(self, headers, state_dir):
        """Where emailed links point: the operator's configured address,
        else the address this request arrived on (taken from the socket)."""
        from . import magic_link
        try:
            from .settings import get as setting
            configured = str(setting("public_url", state_dir) or "").strip()
        except Exception:  # noqa: BLE001 - a broken settings file means "not configured"
            configured = ""
        if configured:
            return magic_link.checked_base_url(configured)
        local = (headers or {}).get("x-helix-local")
        if local:
            return "http://" + local
        if not self.remote_ok:
            return f"http://127.0.0.1:{self.port}"
        raise ValueError("Set the address people use to reach HELIX (Settings, System, Sign-in and email) "
                         "before sending sign-in links.")

    def _user_magic(self, headers, payload, remote=None):
        """Email sign-in. {"email"} mails a one-time link (signed in: a link
        that adds the address to this account); {"token"} trades the link's
        token for a session."""
        users = self._user_module()
        if users is None:
            raise ValueError("the local user store is not available")
        from . import magic_link
        if ("email" in payload) == ("token" in payload):
            raise ValueError("send an email address or a link token")
        state = Path(self.workflow.state_dir)
        if not magic_link.available(state):
            raise ValueError("Email sign-in is not set up on this HELIX.")
        if "token" in payload:
            attempt = self._reserve_login_attempt("email-link", remote)
            try:
                # A link may create an account: whether it may, and creating
                # it, happen under the same lock as registration.
                with self._account_lock:
                    allow_new = (not users.has_accounts(state_dir=state)
                                 or bool(self._setting_on("open_registration", state)))
                    result = magic_link.redeem(payload["token"], state_dir=state, allow_new=allow_new,
                                               remote=remote)
            except ValueError as exc:  # a bad link: the attempt stays counted
                raise _LoginFailed(str(exc)[:200]) from None
            except BaseException:
                self._release_login_attempt(attempt)
                raise
            self._clear_login_failures("email-link", remote)
            return result
        allow_new = not users.has_accounts(state_dir=state) or bool(self._setting_on("open_registration", state))
        email = users.normalize_email(payload["email"])
        identity = self._identity(headers)
        attach_to = identity["name"] if identity is not None and not identity.get("legacy") else None
        self._check_magic_throttle(email, remote)
        magic_link.request_link(email, state_dir=state, base_url=self._public_base(headers, state),
                                allow_new=allow_new, attach_to=attach_to)
        # The same answer whether or not a message went out, so the reply
        # does not reveal which addresses have accounts.
        return {"ok": True, "minutes": magic_link.LINK_TTL_SECONDS // 60}

    def _mail_action(self, headers, payload):
        """Operator tools for outgoing mail: see the setup, save or forget
        the mailbox password, send a test message."""
        identity = self._require_operator(headers)
        from . import magic_link
        state = Path(self.workflow.state_dir)
        op = payload.get("op", "status")
        if op == "status":
            return magic_link.status(state)
        if op == "password":
            return magic_link.set_password(payload.get("value"), state_dir=state,
                                           actor=identity.get("name", "operator"))
        if op == "test":
            users = self._user_module()
            to = payload.get("to") or (users.account_email(identity.get("name"), state_dir=state)
                                       if users is not None else None)
            if not to:
                raise ValueError("enter an address to send the test to")
            magic_link.send(to, "HELIX test message",
                            "This is a test from your HELIX. Outgoing mail works, "
                            "so people can sign in with an emailed link.\n", state_dir=state)
            return {"ok": True, "sent_to": users.normalize_email(to) if users is not None else str(to)}
        raise ValueError("op must be status, password or test")

    def _user_logout(self, headers):
        users = self._user_module()
        token = _header_value(headers, "X-Qwen-Session")
        if users is not None and token:
            try:
                users.logout(token, state_dir=Path(self.workflow.state_dir))
            except (OSError, ValueError, TypeError):
                pass
        return {"logged_out": True}

    def _me(self, headers):
        identity = self._identity(headers)
        users = self._user_module()
        state_dir = self._state_path()
        try:
            rows = users.list_users(state_dir=state_dir) if users is not None and state_dir else []
        except (OSError, ValueError, TypeError):
            rows = []
        registration_open = not rows
        try:
            open_mode = bool(self._setting_on("open_registration", state_dir))
        except (ImportError, OSError, ValueError, TypeError):
            open_mode = False
        try:
            from . import magic_link
            email_links = bool(state_dir is not None and magic_link.available(state_dir))
        except Exception:  # noqa: BLE001 - email sign-in is an extra
            email_links = False
        if identity is None:
            return {"logged_in": False, "login_required": True,
                    "registration_open": registration_open or open_mode,
                    "open_registration": open_mode, "magic_link": email_links,
                    "can_register": registration_open or open_mode}
        email = None
        if users is not None and state_dir is not None and not identity.get("legacy"):
            try:
                email = users.account_email(identity.get("name"), state_dir=state_dir)
            except (OSError, ValueError, TypeError):
                email = None
        return {"logged_in": True, **identity, "email": email,
                "registration_open": registration_open or open_mode,
                "open_registration": open_mode, "magic_link": email_links,
                "can_register": bool(registration_open or open_mode or identity.get("role") == "operator")}

    def _chats(self, headers, payload):
        identity = self._require_identity(headers)
        users = self._user_module()
        if users is None:
            raise ValueError("the local user store is not available")
        state_dir = self._state_path()
        if state_dir is None:
            raise ValueError("no usable state directory")
        op = payload.get("op", "list")
        if op == "list":
            limit = payload.get("limit", 20)
            if type(limit) is not int or not 1 <= limit <= 100:
                raise ValueError("limit must be an integer 1-100")
            return {"user": identity["name"],
                    "chats": users.list_chats(state_dir, identity["name"], limit=limit)}
        if op == "new":
            created = users.new_chat(state_dir, identity["name"])
            chat_id = created.get("chat_id") if isinstance(created, dict) else None
            return {"user": identity["name"], "chat_id": chat_id, "chat": created}
        chat_id = payload.get("chat_id")
        if not isinstance(chat_id, str) or not 1 <= len(chat_id) <= 64:
            raise ValueError("chat_id must be a 1-64 character string")
        if op == "get":
            chat = users.get_chat(state_dir, identity["name"], chat_id)
            if chat is None:
                raise ValueError("unknown chat")
            return {"user": identity["name"], "chat": chat}
        if op == "delete":
            deleted = users.delete_chat(state_dir, identity["name"], chat_id)
            return {"user": identity["name"], "deleted": bool(deleted), "chat_id": chat_id}
        raise ValueError("op must be list, new, get or delete")

    def _settings_action(self, headers, payload):
        try:
            from .settings import reset, set as set_setting, summary, toggle
        except ImportError:
            raise ValueError("the settings registry is not available")
        state_dir = self._state_path()
        if state_dir is None:
            raise ValueError("no usable state directory")
        op = payload.get("op", "list")
        if op == "list":
            return summary(state_dir)
        identity = self._require_operator(headers)
        name = payload.get("name")
        if not isinstance(name, str) or not name:
            raise ValueError("name is required")
        if op == "set":
            return {"setting": set_setting(name, payload.get("value"), state_dir,
                                           actor=identity["name"])}
        if op == "toggle":
            return {"setting": toggle(name, state_dir, actor=identity["name"])}
        if op == "reset":
            return {"setting": reset(name, state_dir, actor=identity["name"])}
        raise ValueError("op must be list, set, toggle or reset")

    def _company_action(self, headers, payload):
        try:
            from . import company
        except ImportError:
            raise ValueError("company coordination is not available")
        state_dir = self._state_path()
        if state_dir is None:
            raise ValueError("no usable state directory")
        op = payload.get("op", "status")
        if op == "status":
            return company.status(state_dir)
        identity = self._require_operator(headers)
        if op == "set_mode":
            return company.set_mode(state_dir, str(payload.get("mode", "company")),
                                    actor=identity["name"])
        if op == "spawn":
            return company.spawn_worker(state_dir, name=payload.get("name"),
                                        parent=payload.get("parent"),
                                        tier=payload.get("tier"),
                                        actor=identity["name"])
        if op == "assign":
            return company.assign(state_dir, to=str(payload.get("to", "")),
                                  task=str(payload.get("task", "")),
                                  actor=identity["name"])
        if op == "tick":
            return company.tick(state_dir)
        raise ValueError("op must be status, set_mode, spawn, assign or tick")

    def _autonomy_status(self):
        state_dir = Path(self.workflow.state_dir)
        status = {"enabled": self._setting_on("autonomy_enabled", state_dir),
                  "mode": "full", "cycles": 0, "sleep": 180, "last": None}
        try:
            from .settings import get
            status["mode"] = str(get("autonomy_mode", state_dir))
            status["cycles"] = int(get("autonomy_cycles", state_dir))
            status["sleep"] = int(get("autonomy_sleep", state_dir))
        except (ImportError, OSError, ValueError, TypeError):
            pass
        try:
            path = state_dir / "night-autonomy.jsonl"
            if path.is_file():
                # Autonomy lines carry bounded harness evidence and can exceed
                # a couple of KB: read a real window and take the newest line
                # that parses instead of assuming the tail is one line.
                with path.open("rb") as stream:
                    stream.seek(0, os.SEEK_END)
                    size = stream.tell()
                    stream.seek(max(0, size - 65536))
                    lines = stream.read().decode("utf-8", "replace").strip().splitlines()
                for raw in reversed(lines):
                    try:
                        entry = json.loads(raw)
                    except ValueError:
                        continue
                    if isinstance(entry, dict):
                        status["last"] = entry
                        break
        except (OSError, ValueError):
            pass
        return status

    def _autonomy_action(self, headers, payload):
        try:
            from .settings import set as set_setting
        except ImportError:
            raise ValueError("the settings registry is not available")
        state_dir = Path(self.workflow.state_dir)
        op = payload.get("op", "status")
        if op == "status":
            return self._autonomy_status()
        identity = self._require_operator(headers)
        if op != "set":
            raise ValueError("op must be status or set")
        mapping = {"enabled": "autonomy_enabled", "mode": "autonomy_mode",
                   "cycles": "autonomy_cycles", "sleep": "autonomy_sleep"}
        updated = {}
        for key, setting_name in mapping.items():
            if key in payload:
                updated[key] = set_setting(setting_name, payload[key], state_dir,
                                           actor=identity["name"])
        if not updated:
            raise ValueError("set needs at least one of enabled, mode, cycles, sleep")
        return {"updated": updated, **self._autonomy_status()}

    def _tool_policy_action(self, headers, payload):
        try:
            from . import tool_policy
        except ImportError:
            raise ValueError("the tool policy is not available")
        state_dir = Path(self.workflow.state_dir)
        op = payload.get("op", "summary")
        if op == "summary":
            return tool_policy.summary(state_dir)
        identity = self._require_operator(headers)
        if op == "reset":
            if not hasattr(tool_policy, "reset"):
                raise ValueError("this build has no reset")
            return tool_policy.reset(state_dir)
        raise ValueError("op must be summary or reset")

    def _activity_snapshot(self):
        """The computer-use indicator for /api/status. Never raises: a
        missing/odd state dir or a corrupt ledger reads as idle."""
        try:
            from .computer import current
            return current(Path(self.workflow.state_dir))
        except (TypeError, OSError, ValueError):
            return {"active": False}

    def _projects(self, payload):
        """Create or select an instance. A created instance is a named RAW
        (unlearned) organism; the name is optional and a readable unique
        name is suggested when it is omitted. Strictly additive: the
        existing endpoints keep working against the active instance."""
        from .instances import create_instance, get_instance
        try:
            from .instances import name_suggestion
        except ImportError:
            name_suggestion = None
        op = payload.get("op")
        if op == "create":
            raw_name = payload.get("name")
            if raw_name in (None, ""):
                if name_suggestion is None:
                    raise ValueError("supply a name for the new instance")
                try:
                    name = name_suggestion()
                except (OSError, ValueError, TypeError):
                    raise ValueError("could not suggest an instance name; supply one")
            else:
                name = self._text(raw_name, "name", 32)
            scopes = payload.get("folder_scopes")
            if scopes is not None and (not isinstance(scopes, list) or len(scopes) > 16
                                       or any(not isinstance(s, str) or len(s) > 512 for s in scopes)):
                raise ValueError("folder_scopes must be a list of up to 16 path strings")
            mode = payload.get("access_mode", "ask")
            if mode not in ("full", "ask"):
                raise ValueError("access_mode must be 'full' or 'ask'")
            try:
                instance = create_instance(name, folder_scopes=scopes,
                                           access_mode=mode, raw=True,
                                           created_by="operator")
            except TypeError:  # older instances module without the raw/naming fields
                instance = create_instance(name, folder_scopes=scopes,
                                           access_mode=mode)
            return {"instance": instance,
                    "note": "a named raw instance: fresh, blank state, learning from scratch"}
        if op == "select":
            name = self._text(payload.get("name"), "name", 32)
            entry = get_instance(name, default_state_dir=str(self.workflow.state_dir))
            self._active_instance = name
            return {"selected": name, "instance": entry,
                    "state_dir": entry["state_dir"],
                    "note": "selection is advisory for the boot workflow; state resolution for agent/memory/audit endpoints follows the selected instance"}
        raise ValueError("op must be create or select")

    def _sentinel(self):
        if getattr(self, "_sentinel_instance", None) is None:
            from .sentinel import Sentinel
            self._sentinel_instance = Sentinel(
                self.workflow.state_dir, self.workflow.client.chat,
                self._get_memory().remember)
        return self._sentinel_instance


    def _neverending(self, payload):
        sentinel = self._sentinel()
        op = payload.get("op", "status")
        if op == "on":
            if payload.get("cycle_seconds"):
                sentinel.cycle_seconds = max(1, min(int(payload["cycle_seconds"]), 3600))
            sentinel.start()
            return {"op": op, **sentinel.status()}
        if op == "off":
            sentinel.stop()
            return {"op": op, **sentinel.status()}
        if op == "step":
            return {"op": op, **sentinel.step()}
        return {"op": op, **sentinel.status()}


    def _autopilot(self, payload):
        from .agent import GoalStore
        from .sentinel import Autopilot
        op = payload.get("op", "status")
        if op == "start":
            objective = str(payload.get("objective", ""))
            if not objective.strip():
                raise ValueError("autopilot needs an objective")
            goal = GoalStore(Path(self.workflow.state_dir)).create(objective)
            prev_sentinel = getattr(self, "_sentinel_instance", None)
            if prev_sentinel is not None and hasattr(prev_sentinel, "stop"):
                try:
                    prev_sentinel.stop()
                except Exception:
                    pass
            cycle_s = max(1, min(3600, int(payload.get("cycle_seconds", 60))))
            autopilot = Autopilot(self.workflow.state_dir, self.workflow.client.chat,
                                  self._get_memory().remember, goal=goal,
                                  job=payload.get("job"),
                                  cycle_seconds=cycle_s)
            self._sentinel_instance = autopilot
            autopilot.start()
            return {"op": op, **autopilot.status()}
        sentinel = getattr(self, "_sentinel_instance", None)
        if sentinel is not None and isinstance(sentinel, Autopilot):
            if op == "stop":
                sentinel.stop()
            return {"op": op, **sentinel.status()}
        return {"op": op, "error": "no autopilot running"}


    def _converse(self, payload):
        from .commands import append_turn
        from .peer import converse
        result = converse(str(payload.get("peer_url", "")),
                          str(payload.get("peer_token", "")),
                          str(payload.get("seed_message", "")),
                          max_turns=int(payload.get("max_turns", 8)),
                          on_turn=lambda turn, reply: append_turn(
                              self.workflow.state_dir, "peer", reply[:4000]))
        return result


    def _schedule(self, payload):
        from .ops import JobSchedule
        schedule = JobSchedule(Path(self.workflow.state_dir))
        op = payload.get("op", "list")
        if op == "list":
            return schedule._load()
        if op == "add":
            return schedule.add(str(payload.get("name", "")),
                                payload.get("job", {}),
                                mode=str(payload.get("mode", "interval")),
                                seconds=int(payload.get("seconds", 3600)),
                                at_hhmm=str(payload.get("at_hhmm", "09:00")))
        raise ValueError("op must be list or add")


    def _agent_goals(self, payload):
        from .agent import GoalStore
        store = GoalStore(Path(self.workflow.state_dir))
        op = payload.get("op", "list")
        if op == "list":
            return store.list()
        if op == "create":
            return store.create(str(payload.get("objective", "")),
                                int(payload.get("max_rounds", 8)))
        if op == "advance":
            return store.advance(str(payload.get("goal_id", "")),
                                  str(payload.get("note", "")))
        if op == "complete":
            result = store.complete(str(payload.get("goal_id", "")),
                                    str(payload.get("note", "")))
            self._webhook("goal_completed", {"goal_id": str(payload.get("goal_id", ""))})
            return result
        raise ValueError("op must be list, create, advance or complete")


    def _agent_action(self, payload):
        from .agent import (ActionLog, browse, env_command, http_request,
                             make_file, observe, search)
        action = payload.get("action")
        args = payload.get("args") if isinstance(payload.get("args"), dict) else {}
        log = ActionLog(Path(self.workflow.state_dir))
        started = time.perf_counter()
        # The computer-use indicator is on for the whole action; mark_idle
        # runs in finally so the dashboard can never show a stale "active".
        from .computer import mark_active, mark_idle
        detail = (str(args.get("url") or args.get("command") or args.get("query") or ""))[:200]
        mark_active(self.workflow.state_dir, "agent_" + str(action), detail)
        try:
            if action == "http":
                result = http_request(str(args.get("url", "")),
                                      method=str(args.get("method", "GET")),
                                      headers=args.get("headers"),
                                      body=str(args.get("body", "")),
                                      timeout=int(args.get("timeout", 20)))
                outcome = "ok" if result.get("status") else "error"
            elif action == "browse":
                result = browse(str(args.get("url", "")))
                outcome = "ok" if result.get("status") else "error"
            elif action == "make_file":
                target = Path(self.workflow.state_dir) / "agent-files"
                target.mkdir(parents=True, exist_ok=True)
                name = Path(str(args.get("path", "output"))).name
                result = make_file(str(args.get("kind", "xlsx")),
                                   str(target / name), args.get("spec", {}))
                outcome = "ok"
            elif action == "env":
                result = env_command(str(args.get("command", "")),
                                     shell=str(args.get("shell", "wsl")))
                outcome = "ok"
            elif action == "search":
                result = search(str(args.get("query", "")))
                outcome = "ok" if result.get("status") else "error"
            elif action == "observe":
                result = observe(str(args.get("source", "") or ""))
                outcome = "ok" if result.get("status") == 200 else "error"
            else:
                raise ValueError("action must be http, browse, make_file, env, search or observe")
        except (ValueError, TypeError, OSError) as exc:
            outcome, result = "error", {"error": str(exc)[:300]}
        finally:
            mark_idle(self.workflow.state_dir, "agent_" + str(action))
        record = log.record(action, args, outcome, json.dumps(result)[:2000],
                            (time.perf_counter() - started) * 1000)
        return {"record": record, "result": result}


    def _wallet(self, payload):
        """The operator-only wallet surface. Strictly token-gated, OFF
        unless HELIX_WALLET_ENABLED=on, and never reachable from the model
        loop: the only entry points are this endpoint and the wallet CLI.
        Ask mode is unchanged - approve signs and returns the raw hex for
        the operator to broadcast. Every response is the wallet's own honest
        dict and never carries the WIF; a bad wallet config is a 400 and a
        broken state dir is a 503 (no traceback ever leaks)."""
        from .wallet import Wallet
        op = payload.get("op")
        if type(op) is not str or op not in {"status", "balance", "pending",
                                             "request", "approve"}:
            raise ValueError("wallet op must be status, balance, pending, request or approve")
        wallet = Wallet(Path(self.workflow.state_dir))
        if not wallet.enabled:
            return wallet.address()  # the module's own honest OFF dict
        if op == "status":
            return wallet.address()
        if op == "balance":
            return wallet.balance()
        if op == "pending":
            return wallet.pending()
        if op == "request":
            satoshis = payload.get("satoshis")
            if type(satoshis) is not int:
                raise ValueError("satoshis must be an integer")
            memo = payload.get("memo", "")
            if type(memo) is not str:
                raise ValueError("memo must be a string")
            return wallet.request_spend(self._text(payload.get("to"), "to", 200),
                                        satoshis, memo)
        return wallet.approve_spend(self._text(payload.get("request_id"),
                                               "request_id", 128))

    def _policy_proposal(self, payload):
        """The model proposes learned-weight changes; the verified gate
        decides and persists accepted (decision-invariant) changes.
        Disabled unless the serve flag is on."""
        from .weight_gate import propose_weight_update, rollback_weights
        state_dir = Path(self.workflow.state_dir)
        if not self.allow_model_weight_writes:
            return {"accepted": False, "reason": "model weight writes disabled"}
        if payload.get("op") == "rollback":
            return rollback_weights(state_dir)
        policy_path = state_dir / "combo-policy.json"
        policy = (json.loads(policy_path.read_text(encoding="utf-8"))
                  if policy_path.is_file() else None)
        if policy is None:
            return {"accepted": False, "reason": "no combo policy exists yet"}
        return propose_weight_update(policy,
                                     payload.get("layer"),
                                     payload.get("delta", 0.0),
                                     payload.get("verify_jobs", []),
                                     allow_writes=True,
                                     state_dir=state_dir)


    def _get_memory(self):
        # The store itself is safe to share between requests (every call
        # opens its own database connection). Opening it for the first time
        # is not: two first uses at the same moment on a new database would
        # make one of them fail, so that step is taken one at a time.
        with self._memory_lock:
            if isinstance(getattr(type(self.workflow), "memory", None), property):
                return self.workflow.memory
            memory = vars(self.workflow).get("memory")
            if memory is None:
                from .memory import MemoryStore
                base_client = getattr(self, "_inference_client", None) or self.workflow.client
                memory = MemoryStore(Path(self.workflow.state_dir) / "memory.sqlite3", model_id=base_client.model)
                self.workflow.memory = memory
            return memory

    def _get_organism(self):
        runner = vars(self.workflow).get("organism")
        if runner is None:
            from .organism import OrganismRunner
            from .genome_learning import StrategyGeneMemory
            runner = OrganismRunner(Path(self.workflow.state_dir) / "organism", memory=self._get_memory(),
                                    gene_memory=StrategyGeneMemory(Path(self.workflow.state_dir) / "learner"))
            self.workflow.organism = runner
        return runner

    @staticmethod
    def _text(value, name, limit):
        if type(value) is not str or not value.strip() or len(value) > limit:
            raise ValueError(f"{name} must contain 1-{limit} characters")
        return value

    @staticmethod
    def _integer(value, name, low, high):
        if type(value) is not int or value < low or (high is not None and value > high):
            bound = f" from {low} to {high}" if high is not None else f" of at least {low}"
            raise ValueError(f"{name} must be an integer{bound}")
        return value

    @staticmethod
    def _json(status, payload):
        return status, "application/json; charset=utf-8", json.dumps(payload, allow_nan=False).encode()


def _is_embeddable_response(method, raw_path, status):
    """Allow same-origin framing only for successful GETs of /geometry, /team,
    or embedded chat windows (/?embed=1...) without magic sign-in tokens."""
    if method != "GET" or status != 200 or not isinstance(raw_path, str):
        return False
    if raw_path in ("/geometry", "/team"):
        return True
    base, sep, query = raw_path.partition("?")
    if base != "/" or not sep or not query:
        return False
    parsed = urlsplit(raw_path)
    if parsed.scheme or parsed.netloc or parsed.path != "/" or parsed.fragment:
        return False
    qs = parse_qs(parsed.query, keep_blank_values=True)
    if qs.get("embed") != ["1"]:
        return False
    return not any(k.lower() == "magic" for k in qs)


def make_handler(app):
    class Handler(BaseHTTPRequestHandler):
        server_version = "QwenLearning/0.1"
        # Keep-alive: the dashboard issues several small API calls per load
        # and the exec bridge polls every 3 s; HTTP/1.0 closed the socket
        # after every response. Every non-stream response sets
        # Content-Length, and streaming responses force close_connection.
        protocol_version = "HTTP/1.1"

        def setup(self):
            super().setup()
            self.connection.settimeout(15)
            try:
                # SSE deltas and small JSON replies should not wait on
                # Nagle + delayed-ACK batching.
                self.connection.setsockopt(socket.IPPROTO_TCP,
                                           socket.TCP_NODELAY, 1)
            except (OSError, AttributeError):
                pass  # not a TCP socket (tests use in-process fakes)

        def log_message(self, fmt, *args):
            pass  # Do not log prompts, chat content, or session tokens.

        def _remote(self):
            """Best-effort client address for the per-IP legacy fallback."""
            try:
                address = self.client_address
            except (AttributeError, TypeError):
                return None
            if isinstance(address, str):
                return address[:64]
            try:
                return str(address[0])[:64]
            except (IndexError, KeyError, TypeError):
                return None

        def _respond(self, status, content_type, body):
            if hasattr(body, "__next__"):
                self._respond_stream(status, content_type, body)
                return
            self.send_response(status)
            if status == 429:
                retry = 0
                try:
                    parsed = json.loads(body)
                    if isinstance(parsed, dict):
                        retry = int(parsed.get("retry_after", 0) or 0)
                except (ValueError, TypeError, AttributeError):
                    retry = 0
                if retry > 0:
                    self.send_header("Retry-After", str(retry))
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            embeddable = _is_embeddable_response(getattr(self, "command", "GET"), self.path, status)
            ancestors = "'self'" if embeddable else "'none'"
            self.send_header("X-Frame-Options", "SAMEORIGIN" if embeddable else "DENY")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Content-Security-Policy",
                             "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
                             "connect-src 'self'; frame-src 'self'; img-src 'self' data: blob:; media-src 'self' blob: data:; "
                             f"frame-ancestors {ancestors}; base-uri 'none'; form-action 'none'")
            self.end_headers()
            self.wfile.write(body)

        def _respond_stream(self, status, content_type, generator):
            """Stream one SSE response: no Content-Length, flush per frame,
            close the connection when the generator ends or the client
            leaves. Broken pipes never become errors."""
            try:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Cache-Control", "no-store")
                self.send_header("Connection", "close")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("X-Frame-Options", "DENY")
                self.send_header("Referrer-Policy", "no-referrer")
                self.send_header("Content-Security-Policy", "default-src 'none'; media-src 'self' blob:")
                self.end_headers()
                for chunk in generator:
                    self.wfile.write(chunk.encode("utf-8"))
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
            finally:
                try:
                    generator.close()  # runs the guarded finally: releases the busy lock
                except Exception:
                    pass
                self.close_connection = True

        def _local(self):
            """The address this request arrived on, read from the socket."""
            try:
                host, port = self.connection.getsockname()[:2]
                return f"{host}:{int(port)}"
            except (AttributeError, OSError, TypeError, ValueError):
                return None

        def _has_duplicate_security_headers(self):
            for hdr in ("Host", "Origin", "Sec-Fetch-Site", "X-Qwen-Token"):
                if len(self.headers.get_all(hdr, [])) > 1:
                    return True
            return False

        def do_GET(self):
            if self._has_duplicate_security_headers():
                self._body_error(400, "Duplicate security-sensitive request headers are not allowed")
                return
            self._respond(*app.handle("GET", self.path, dict(self.headers),
                                      remote=self._remote(), local=self._local()))

        def _body_error(self, status, message):
            # No keep-alive when unread body bytes may remain on the socket.
            self.close_connection = True
            if self.path.startswith("/v1/"):
                from .inference import InferenceError
                payload = InferenceError(status, message).body
            else:
                payload = {"error": message}
            self._respond(*app._json(status, payload))

        def do_POST(self):
            if self._has_duplicate_security_headers():
                self._body_error(400, "Duplicate security-sensitive request headers are not allowed")
                return
            lengths = self.headers.get_all("Content-Length", [])
            if len(lengths) != 1 or ("transfer-encoding" in self.headers):
                self._body_error(400, "One Content-Length is required; chunked bodies are disabled")
                return
            try:
                size = int(lengths[0])
                body_limit = MAX_INGEST_BODY_BYTES if urlsplit(self.path).path == "/api/omni/ingest" else MAX_BODY_BYTES
                if size < 0 or size > body_limit:
                    self._body_error(413, "Request body too large")
                    return
                body = self.rfile.read(size)
                if len(body) != size:
                    raise ValueError()
            except (ValueError, TimeoutError):
                self._body_error(400, "Invalid or incomplete request body")
                return
            self._respond(*app.handle("POST", self.path, dict(self.headers), body,
                                      remote=self._remote(), local=self._local()))
    return Handler


def serve(state_dir, host="127.0.0.1", port=8092, base_url="http://127.0.0.1:8091", model="qwen4-35b-a3b", token=None, allow_model_weight_writes=False):
    if host not in {"127.0.0.1", "localhost", "0.0.0.0"}:
        raise ValueError("Bind IPv4 loopback or 0.0.0.0 for remote access")
    remote_ok = host == "0.0.0.0"
    if remote_ok and not token:
        token = secrets.token_urlsafe(32)
    if type(port) is not int or not 1024 <= port <= 65535 or port == 8091:
        raise ValueError("Use a nonprivileged sidecar port different from upstream 8091")
    if urlsplit(base_url).port == port:
        raise ValueError("The sidecar cannot connect to itself as the model endpoint")
    from .client import LocalClient
    from .workflow import Workflow
    # Persisted runtime overrides must reach the env-reading gates before
    # anything serves; a broken settings file never blocks startup.
    try:
        from .settings import apply_to_environ
        apply_to_environ(state_dir)
    except Exception:  # noqa: BLE001 - settings are optional for serving
        pass
    client = LocalClient(base_url, model)
    workflow = Workflow(state_dir, client=client)
    app = ServiceApp(workflow, port=port, token=token, remote_ok=remote_ok,
                     allow_model_weight_writes=allow_model_weight_writes)
    try:
        from .webhooks import notify
        notify("service_started", {"port": port, "host": host, "upstream": client.base_url})
    except Exception:
        pass  # webhook delivery can never block the serve
    server = ThreadingHTTPServer((host, port), make_handler(app))
    server.daemon_threads = True
    reachable = "0.0.0.0" if remote_ok else "127.0.0.1"
    print(f"HELIX organism workspace: http://{reachable}:{port}/ (upstream: {client.base_url})", flush=True)
    try:
        if (Path(state_dir) / ResearchScheduler.config_name).is_file():
            app._get_research().resume()
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        if app._research is not None:
            app._research.close()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", default="runs/live")
    parser.add_argument("--host", default="127.0.0.1",
                        help="bind address: 127.0.0.1 (default) or 0.0.0.0 for remote access")
    parser.add_argument("--port", type=int, default=8092)
    parser.add_argument("--token", default=None, help="pre-shared session token for remote use")
    parser.add_argument("--allow-model-weight-writes", action="store_true",
                        help="let the served model propose learned-weight changes through the verified gate")
    parser.add_argument("--base-url", default="http://127.0.0.1:8091")
    parser.add_argument("--model", default="qwen4-35b-a3b")
    args = parser.parse_args()
    serve(args.state, host=args.host, port=args.port, base_url=args.base_url, model=args.model, token=args.token,
          allow_model_weight_writes=args.allow_model_weight_writes)
