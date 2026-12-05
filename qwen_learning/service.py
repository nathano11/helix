"""Optional loopback web interface. It never manages the upstream model process."""

import hmac
import json
import secrets
import sqlite3
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import URLError
from urllib.parse import urlsplit


from .client import MAX_PROMPT_CHARS

MAX_BODY_BYTES = 4194304
POST_PATHS = {"/api/job", "/api/solve", "/api/auto", "/api/chat", "/api/rollback",
              "/api/organism", "/api/memory/search", "/api/memory/remember", "/api/memory/forget",
              "/api/geometry"}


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


class ServiceApp:
    """Pure request handler, testable without opening sockets."""

    def __init__(self, workflow, port=8092, token=None):
        self.workflow = workflow
        self.port = port
        self.token = token or secrets.token_urlsafe(32)
        self.lock = threading.Lock()
        self._geometry_engine = None

    def handle(self, method, path, headers, body=b""):
        headers = {key.lower(): value for key, value in headers.items()}
        host = headers.get("host", "")
        if host not in {f"127.0.0.1:{self.port}", f"localhost:{self.port}"}:
            return self._json(403, {"error": "Invalid local Host"})
        if headers.get("origin") not in {None, f"http://{host}"}:
            return self._json(403, {"error": "Cross-origin requests are disabled"})
        if headers.get("sec-fetch-site") not in {None, "same-origin", "none"}:
            return self._json(403, {"error": "Cross-site requests are disabled"})
        if method == "GET" and path == "/":
            return 200, "text/html; charset=utf-8", UI_PATH.read_text(encoding="utf-8").replace("__TOKEN__", json.dumps(self.token)).encode()
        if method == "GET" and path == "/geometry":
            return 200, "text/html; charset=utf-8", GEOMETRY_UI_PATH.read_text(encoding="utf-8").replace("__TOKEN__", json.dumps(self.token)).encode()
        if method == "GET" and path == "/health":
            return self._json(200, {"status": "ok", "upstream_status": "not_checked", "native_weights_changed": False})
        if not hmac.compare_digest(headers.get("x-qwen-token", ""), self.token):
            return self._json(403, {"error": "Missing or invalid session token"})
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
        if len(body) > MAX_BODY_BYTES:
            return self._json(413, {"error": "Request body too large"})
        if not self.lock.acquire(blocking=False):
            return self._json(409, {"error": "A request is already running"})
        try:
            payload = json.loads(body, parse_constant=_reject_constant, object_pairs_hook=_no_duplicate_keys)
            if not isinstance(payload, dict):
                raise ValueError("Request must be a JSON object")
            result = self._execute(path, payload)
            return self._json(200, result)
        except (ValueError, TypeError, KeyError, UnicodeDecodeError, RecursionError) as exc:
            return self._json(400, {"error": str(exc)[:300]})
        except (OSError, URLError, TimeoutError, sqlite3.Error):
            return self._json(503, {"error": "The local model or state could not be accessed. Check the server and permissions."})
        except Exception:
            return self._json(500, {"error": "Request failed; previous state remains available for inspection."})
        finally:
            self.lock.release()

    def _execute(self, path, payload):
        allowed = {"/api/job": {"job", "learn", "explore", "meta"},
                   "/api/solve": {"prompt", "learn", "explore", "meta", "cache_prompt"},
                   "/api/auto": {"prompt", "learn", "explore", "use_memory", "meta", "cache_prompt"},
                   "/api/chat": {"messages"}, "/api/rollback": set(),
                   "/api/organism": {"job", "generations", "branching", "max_nodes", "seed", "timeout_ms"},
                   "/api/memory/search": {"query", "k", "context"},
                   "/api/memory/remember": {"text", "context"},
                   "/api/memory/forget": {"id"},
                   "/api/geometry": {"n", "moduli", "rotation", "projection", "run", "max_positions",
                                     "max_evaluations", "timeout_ms", "learn"}}[path]
        if set(payload) - allowed:
            raise ValueError("Unexpected request fields")
        for flag in ("learn", "explore", "use_memory", "run", "meta", "cache_prompt"):
            if flag in payload and type(payload[flag]) is not bool:
                raise ValueError(f"{flag} must be a boolean")
        if path == "/api/rollback":
            return self.workflow.learner.rollback()
        if path == "/api/job":
            return self.workflow.run_job(payload["job"], learn=payload.get("learn", True), explore=payload.get("explore", False), **({"meta": True} if payload.get("meta") else {}))
        if path == "/api/solve":
            return self.workflow.run_prompt(payload["prompt"], learn=payload.get("learn", True), explore=payload.get("explore", False), **{k: True for k in ("meta", "cache_prompt") if payload.get(k)})
        if path == "/api/auto":
            options = {"learn": payload.get("learn", True), "explore": payload.get("explore", False)}
            options.update({k: True for k in ("meta", "cache_prompt") if payload.get(k)})
            if "use_memory" in payload:
                options["use_memory"] = payload["use_memory"]
            return self.workflow.run_auto(payload["prompt"], **options)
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
            settings = {"moduli": tuple(moduli), "projection": projection,
                        "rotation": self._integer(payload.get("rotation", 0), "rotation", 0, 23),
                        "run": payload.get("run", False), "learn": payload.get("learn", True),
                        "max_positions": self._integer(payload.get("max_positions", 128), "max_positions", 1, 4096),
                        "max_evaluations": self._integer(payload.get("max_evaluations", 100000), "max_evaluations", 1, 4_000_000),
                        "timeout_ms": self._integer(payload.get("timeout_ms", 1000), "timeout_ms", 1, 600_000)}
            if self._geometry_engine is None:
                from .geometry_engine import GeometryEngine
                self._geometry_engine = GeometryEngine(Path(self.workflow.state_dir) / "geometry")
            return self._geometry_engine.evaluate(n, **settings)
        messages = payload["messages"]
        if not isinstance(messages, list) or not 1 <= len(messages) <= 32:
            raise ValueError("Chat needs 1-32 messages")
        size = 0
        for message in messages:
            if not isinstance(message, dict) or set(message) != {"role", "content"}:
                raise ValueError("Chat messages need role and content")
            if message["role"] not in {"user", "assistant", "system"} or not isinstance(message["content"], str):
                raise ValueError("Invalid chat message")
            size += len(message["content"])
        if size > MAX_PROMPT_CHARS:
            raise ValueError(f"Chat exceeds {MAX_PROMPT_CHARS} characters")
        # The ordinary chat path never calls the learner or receipt writer.
        response = self.workflow.client.chat(messages, max_tokens=None)
        choices = response.get("choices")
        if (isinstance(choices, list) and choices and isinstance(choices[0], dict)
                and choices[0].get("finish_reason") == "length"):
            response["status"] = "truncated"
            response["warning"] = "Qwen reached its generation limit; the answer is incomplete."
        return response

    def _get_memory(self):
        if isinstance(getattr(type(self.workflow), "memory", None), property):
            return self.workflow.memory
        memory = vars(self.workflow).get("memory")
        if memory is None:
            from .memory import MemoryStore
            memory = MemoryStore(Path(self.workflow.state_dir) / "memory.sqlite3", model_id=self.workflow.client.model)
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


def make_handler(app):
    class Handler(BaseHTTPRequestHandler):
        server_version = "QwenLearning/0.1"

        def setup(self):
            super().setup()
            self.connection.settimeout(15)

        def log_message(self, fmt, *args):
            pass  # Do not log prompts, chat content, or session tokens.

        def _respond(self, status, content_type, body):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Content-Security-Policy", "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self._respond(*app.handle("GET", self.path, dict(self.headers)))

        def do_POST(self):
            lengths = self.headers.get_all("Content-Length", [])
            if len(lengths) != 1 or self.headers.get("Transfer-Encoding"):
                self._respond(*app._json(400, {"error": "One Content-Length is required; chunked bodies are disabled"}))
                return
            try:
                size = int(lengths[0])
                if size < 0 or size > MAX_BODY_BYTES:
                    self._respond(*app._json(413, {"error": "Request body too large"}))
                    return
                body = self.rfile.read(size)
                if len(body) != size:
                    raise ValueError()
            except (ValueError, TimeoutError):
                self._respond(*app._json(400, {"error": "Invalid or incomplete request body"}))
                return
            self._respond(*app.handle("POST", self.path, dict(self.headers), body))
    return Handler


def serve(state_dir, host="127.0.0.1", port=8092, base_url="http://127.0.0.1:8091", model="qwen4-35b-a3b"):
    if host not in {"127.0.0.1", "localhost"}:
        raise ValueError("The sidecar only binds IPv4 loopback")
    if type(port) is not int or not 1024 <= port <= 65535 or port == 8091:
        raise ValueError("Use a nonprivileged sidecar port different from upstream 8091")
    if urlsplit(base_url).port == port:
        raise ValueError("The sidecar cannot connect to itself as the model endpoint")
    from .client import LocalClient
    from .workflow import Workflow
    client = LocalClient(base_url, model)
    workflow = Workflow(state_dir, client=client)
    app = ServiceApp(workflow, port=port)
    server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(app))
    server.daemon_threads = True
    print(f"HELIX organism workspace: http://127.0.0.1:{port}/ (upstream: {client.base_url})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", default="runs/live")
    parser.add_argument("--port", type=int, default=8092)
    parser.add_argument("--base-url", default="http://127.0.0.1:8091")
    parser.add_argument("--model", default="qwen4-35b-a3b")
    args = parser.parse_args()
    serve(args.state, port=args.port, base_url=args.base_url, model=args.model)
