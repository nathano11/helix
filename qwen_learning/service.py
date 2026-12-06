"""Optional loopback web interface. It never manages the upstream model process."""

import hmac
import json
import secrets
import sqlite3
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import URLError
from urllib.parse import urlsplit


from .client import MAX_PROMPT_CHARS

MAX_BODY_BYTES = 4194304
POST_PATHS = {"/api/job", "/api/solve", "/api/auto", "/api/chat", "/api/rollback",
              "/api/organism", "/api/memory/search", "/api/memory/remember", "/api/memory/forget",
              "/api/geometry", "/api/compact", "/api/policy",
              "/api/agent/goals", "/api/agent/action",
              "/api/neverending", "/api/autopilot", "/api/converse",
              "/api/backup", "/api/restore", "/api/schedule", "/api/game-study"}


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

    def __init__(self, workflow, port=8092, token=None, remote_ok=False,
                 allow_model_weight_writes=False):
        self.workflow = workflow
        self.port = port
        self.token = token or secrets.token_urlsafe(32)
        self.remote_ok = remote_ok
        self.allow_model_weight_writes = allow_model_weight_writes
        self.lock = threading.Lock()
        self._geometry_engine = None

    def handle(self, method, path, headers, body=b""):
        headers = {key.lower(): value for key, value in headers.items()}
        host = headers.get("host", "")
        if not self.remote_ok and host not in {f"127.0.0.1:{self.port}", f"localhost:{self.port}"}:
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
        if method == "GET" and path == "/metrics":
            from .ops import Metrics
            return 200, "text/plain; version=0.0.4; charset=utf-8", Metrics(self).render().encode()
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
                                     "max_evaluations", "timeout_ms", "learn"},
                   "/api/compact": {"keep"},
                   "/api/policy": {"layer", "delta", "verify_jobs"},
                   "/api/agent/goals": {"op", "objective", "goal_id", "max_rounds", "note"},
                   "/api/agent/action": {"action", "args"},
                   "/api/neverending": {"op", "cycle_seconds"},
                   "/api/autopilot": {"op", "objective", "job", "cycle_seconds"},
                   "/api/converse": {"peer_url", "peer_token", "seed_message", "max_turns"},
                   "/api/backup": set(),
                   "/api/restore": {"archive"},
                   "/api/schedule": {"op", "name", "job", "mode", "seconds", "at_hhmm"},
                   "/api/game-study": set()}[path]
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
        if path == "/api/game-study":
            from .game import game_study
            return game_study()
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
        # Commands: /clear, /compact, /learn, /policy, /brain, /status,
        # /bench, /dataset, /goals, /act - intercepted before any upstream
        # call, so the model can run them by emitting them in the
        # conversation. Without a usable state dir they degrade to the
        # ordinary chat path (never an error).
        try:
            from .commands import append_turn, handle_command
            state_dir = Path(self.workflow.state_dir)
            for message in reversed(messages):
                command = handle_command(message.get("content", ""), state_dir,
                                         memory=self._get_memory(),
                                         allow_writes=self.allow_model_weight_writes)
                if command is not None:
                    return {"command_result": command, "status": "command"}
            for message in messages:
                append_turn(state_dir, message.get("role", "user"), message.get("content", ""))
        except (TypeError, ValueError, OSError):
            pass  # no state dir: the ordinary chat path still works
        # The ordinary chat path never calls the learner or receipt writer.
        started = time.perf_counter()
        response = self.workflow.client.chat(messages, max_tokens=None)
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
        estimated_tokens = max(1, len(reply) // 4)
        response["tokens_per_second"] = round(estimated_tokens / elapsed, 2)
        response["elapsed_seconds"] = round(elapsed, 3)
        return response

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
            autopilot = Autopilot(self.workflow.state_dir, self.workflow.client.chat,
                                  self._get_memory().remember, goal=goal,
                                  job=payload.get("job"),
                                  cycle_seconds=int(payload.get("cycle_seconds", 60)))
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
            return store.complete(str(payload.get("goal_id", "")),
                                   str(payload.get("note", "")))
        raise ValueError("op must be list, create, advance or complete")


    def _agent_action(self, payload):
        from .agent import (ActionLog, browse, env_command, http_request,
                             make_file)
        action = payload.get("action")
        args = payload.get("args") if isinstance(payload.get("args"), dict) else {}
        log = ActionLog(Path(self.workflow.state_dir))
        started = time.perf_counter()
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
            else:
                raise ValueError("action must be http, browse, make_file or env")
        except (ValueError, TypeError, OSError) as exc:
            outcome, result = "error", {"error": str(exc)[:300]}
        record = log.record(action, args, outcome, json.dumps(result)[:2000],
                            (time.perf_counter() - started) * 1000)
        return {"record": record, "result": result}


    def _policy_proposal(self, payload):
        """The model proposes learned-weight changes; the verified gate
        decides. Disabled unless the serve flag is on."""
        from .weight_gate import propose_weight_update
        state_dir = Path(self.workflow.state_dir)
        policy_path = state_dir / "combo-policy.json"
        policy = (json.loads(policy_path.read_text(encoding="utf-8"))
                  if policy_path.is_file() else None)
        if policy is None:
            return {"accepted": False, "reason": "no combo policy exists yet"}
        result = propose_weight_update(policy,
                                       payload.get("layer"),
                                       payload.get("delta", 0.0),
                                       payload.get("verify_jobs", []),
                                       allow_writes=self.allow_model_weight_writes)
        return result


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
    client = LocalClient(base_url, model)
    workflow = Workflow(state_dir, client=client)
    app = ServiceApp(workflow, port=port, token=token, remote_ok=remote_ok,
                     allow_model_weight_writes=allow_model_weight_writes)
    server = ThreadingHTTPServer((host, port), make_handler(app))
    server.daemon_threads = True
    reachable = "0.0.0.0" if remote_ok else "127.0.0.1"
    print(f"HELIX organism workspace: http://{reachable}:{port}/ (upstream: {client.base_url})", flush=True)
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
