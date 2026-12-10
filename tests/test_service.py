import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

from qwen_learning.service import ServiceApp, MAX_BODY_BYTES, serve


class ServiceTests(unittest.TestCase):
    def test_remote_bound_accepts_remote_host_and_serves_ui(self):
        from qwen_learning.service import UI_PATH
        workflow = object.__new__(type("Workflow", (), {}))
        workflow.learner = lambda: None
        workflow.client = lambda: None
        class _Learner:
            def snapshot(self):
                return {"episodes": 3}
        workflow.learner = _Learner()
        workflow.client = object.__new__(type("Client", (), {}))
        workflow.client.model = "qwen-test"
        workflow.client.base_url = "http://127.0.0.1:8091"
        app = ServiceApp(workflow, token="test-token", remote_ok=True)
        status, ctype, body = app.handle("GET", "/", {"Host": "spark.example:8092"})
        self.assertEqual(status, 200)
        self.assertIn(b"HELIX", body)
        self.assertIn(b"test-token", body)
        # loopback mode still rejects remote hosts
        strict = ServiceApp(workflow, token="test-token", remote_ok=False)
        status2, _c2, _b2 = strict.handle("GET", "/", {"Host": "spark.example:8092"})
        self.assertEqual(status2, 403)
        _unused = UI_PATH
    def setUp(self):
        self.workflow = Mock()
        self.workflow.learner.snapshot.return_value = {"version": 0, "weights": {}}
        self.workflow.learner.rollback.return_value = {"rolled_back": True}
        self.workflow.client.model = "test-model"
        self.workflow.client.base_url = "http://127.0.0.1:8091"
        self.workflow.client.chat.return_value = {"choices": [{"message": {"content": "hello"}}]}
        self.workflow.run_job.return_value = {"receipt": {"status": "verified", "candidate": {"x": 6}}}
        self.workflow.run_prompt.return_value = {"receipt": {"status": "unsupported"}}
        self.workflow.run_auto.return_value = {"status": "answered", "answer": "ordinary answer"}
        self.app = ServiceApp(self.workflow, token="test-token")
        self.headers = {"Host": "127.0.0.1:8092", "Content-Type": "application/json", "X-Qwen-Token": "test-token"}

    def call(self, path, value, headers=None):
        status, content_type, raw = self.app.handle("POST", path, headers or self.headers, json.dumps(value).encode())
        self.assertEqual(content_type, "application/json; charset=utf-8")
        return status, json.loads(raw)

    def test_checked_job_learns_and_explicit_flags_survive(self):
        code, result = self.call("/api/job", {"job": {"kind": "test"}, "learn": False, "explore": True})
        self.assertEqual(code, 200)
        self.assertEqual(result["receipt"]["candidate"]["x"], 6)
        self.workflow.run_job.assert_called_once_with({"kind": "test"}, learn=False, explore=True)

    def test_chat_has_no_learning_or_receipt_path(self):
        messages = [{"role": "user", "content": "hello"}]
        code, _ = self.call("/api/chat", {"messages": messages})
        self.assertEqual(code, 200)
        self.workflow.client.chat.assert_called_once_with(messages, max_tokens=None, cache_prompt=True)
        self.workflow.run_job.assert_not_called()
        self.workflow.run_prompt.assert_not_called()
        self.workflow.learner.assert_not_called()

    def test_auto_routes_to_scouting_with_explicit_flags(self):
        code, result = self.call("/api/auto", {"prompt": "look for useful structure", "learn": False, "explore": True})
        self.assertEqual(code, 200)
        self.assertEqual(result["answer"], "ordinary answer")
        self.workflow.run_auto.assert_called_once_with("look for useful structure", learn=False, explore=True)
        self.workflow.run_prompt.assert_not_called()

    def test_auto_memory_option_is_strict_and_forwarded(self):
        code, _ = self.call("/api/auto", {"prompt": "recall", "use_memory": True})
        self.assertEqual(code, 200)
        self.workflow.run_auto.assert_called_once_with("recall", learn=True, explore=False, use_memory=True)
        self.assertEqual(self.call("/api/auto", {"prompt": "recall", "use_memory": "true"})[0], 400)

    def test_memory_routes_only_allow_explicit_notes_and_bounded_search(self):
        memory = Mock()
        memory.remember.return_value = {"id": "note-1", "kind": "note"}
        memory.search.return_value = [{"id": "note-1", "text": "explicit note", "untrusted_context": True}]
        memory.forget.return_value = True
        memory.stats.return_value = {"rows": 1}
        self.workflow.memory = memory
        code, result = self.call("/api/memory/remember", {"text": "explicit note", "context": "topic"})
        self.assertEqual(code, 200)
        self.assertEqual(result["entry"]["kind"], "note")
        memory.remember.assert_called_once_with("explicit note", kind="note", context="topic", metadata={"source": "manual_ui_note"})
        code, result = self.call("/api/memory/search", {"query": "note", "k": 3})
        self.assertEqual(code, 200)
        self.assertTrue(result["matches"][0]["untrusted_context"])
        memory.search.assert_called_once_with("note", k=3, context=None)
        self.assertEqual(self.call("/api/memory/forget", {"id": "note-1"})[1], {"forgotten": True})
        code, _, raw = self.app.handle("GET", "/api/memory/stats", self.headers)
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(raw), {"rows": 1})
        for path, payload in (("/api/memory/remember", {"text": "forged", "kind": "verified_skill"}),
                              ("/api/memory/remember", {"text": "x" * 4097}),
                              ("/api/memory/search", {"query": "note", "k": True}),
                              ("/api/memory/search", {"query": "note", "k": 21}),
                              ("/api/memory/forget", {"id": ""})):
            self.assertEqual(self.call(path, payload)[0], 400)
        memory.advance_epoch.assert_not_called()

    def test_organism_route_enforces_engine_bounds_and_fixed_job_contract(self):
        runner = Mock()
        runner.run.return_value = {"run_id": "test-run", "nodes": [], "events": [], "status": "completed"}
        self.workflow.organism = runner
        job = {"kind": "integer_factorization"}
        code, _ = self.call("/api/organism", {"job": job, "max_nodes": 1})
        self.assertEqual(code, 200)
        runner.run.assert_called_once_with(job, generations=3, branching=2, max_nodes=1, seed=0, timeout_ms=5000, workers=1)
        for settings in ({"generations": 13}, {"branching": 7}, {"max_nodes": 257},
                         {"seed": 2**32}, {"timeout_ms": 600001}, {"workers": 33},
                         {"seed": True}, {"command": "shell"}, {"state_dir": "outside"}):
            with self.subTest(settings=settings):
                self.assertEqual(self.call("/api/organism", {"job": job} | settings)[0], 400)
        self.assertEqual(self.call("/api/organism", {"job": "code"})[0], 400)

    def test_new_routes_retain_csrf_checks(self):
        headers = self.headers | {"Origin": "https://untrusted.test"}
        for path in ("/api/organism", "/api/memory/search", "/api/memory/remember", "/api/memory/forget", "/api/geometry"):
            self.assertEqual(self.call(path, {}, headers)[0], 403)

    def test_geometry_route_validates_budget_and_defaults_to_read_only_preview(self):
        engine = Mock()
        engine.evaluate.return_value = {"geometry": {"cells": []}, "fermat": {"status": "not_run"}, "policy": {}}
        self.app._geometry_engine = engine
        code, result = self.call("/api/geometry", {"n": 221})
        self.assertEqual(code, 200)
        self.assertEqual(result["fermat"]["status"], "not_run")
        engine.evaluate.assert_called_once_with(221, moduli=(8, 16, 24), projection="diagonal", rotation=0,
                                               run=False, learn=True, max_positions=128, max_evaluations=100000, timeout_ms=1000)
        engine.evaluate.reset_mock()
        for fields in ({"n": True}, {"n": -4}, {"moduli": []}, {"moduli": [8, 8]}, {"moduli": [True]},
                       {"rotation": 24}, {"projection": "shell"}, {"run": "true"}, {"learn": 1},
                       {"max_positions": 4097}, {"max_evaluations": 16000001}, {"timeout_ms": 600001},
                       {"output_path": "outside"}):
            with self.subTest(fields=fields):
                self.assertEqual(self.call("/api/geometry", {"n": 221} | fields)[0], 400)
        engine.evaluate.assert_not_called()

    def test_geometry_accepts_pasted_digit_strings_beyond_float_range(self):
        engine = Mock()
        engine.evaluate.return_value = {"geometry": {"cells": []}, "fermat": {"status": "not_run"}, "policy": {}}
        self.app._geometry_engine = engine
        huge = 2**200 + 11
        code, _ = self.call("/api/geometry", {"n": str(huge)})
        self.assertEqual(code, 200)
        engine.evaluate.assert_called_once()
        self.assertEqual(engine.evaluate.call_args.args[0], huge)

    def test_geometry_search_requires_explicit_run_and_keeps_requested_views(self):
        engine = Mock()
        engine.evaluate.return_value = {"geometry": {"cells": []}, "fermat": {"status": "verified"}}
        self.app._geometry_engine = engine
        code, _ = self.call("/api/geometry", {"n": 221, "moduli": [16, 24], "rotation": 7,
                                              "projection": "xz", "run": True, "learn": False,
                                              "max_positions": 64, "max_evaluations": 500, "timeout_ms": 50})
        self.assertEqual(code, 200)
        engine.evaluate.assert_called_once_with(221, moduli=(16, 24), projection="xz", rotation=7,
                                               run=True, learn=False, max_positions=64, max_evaluations=500, timeout_ms=50)

    def test_real_geometry_endpoint_keeps_preview_read_only_and_verifies_explicit_search(self):
        from qwen_learning.workflow import Workflow
        with tempfile.TemporaryDirectory() as directory:
            client = Mock()
            app = ServiceApp(Workflow(directory, client=client), token="test-token")
            before = set(Path(directory).rglob("*"))
            payload = {"n": 221, "moduli": [16, 24], "rotation": 7,
                       "projection": "xz", "max_positions": 32}
            code, _, raw = app.handle("POST", "/api/geometry", self.headers, json.dumps(payload).encode())
            preview = json.loads(raw)
            self.assertEqual(code, 200, preview)
            self.assertEqual(set(Path(directory).rglob("*")), before)
            self.assertEqual(len(preview["geometry"]["cells"]), 64)
            self.assertEqual(preview["geometry"]["rotation"]["id"], 7)
            self.assertEqual(preview["geometry"]["projection"]["name"], "xz")
            self.assertEqual(preview["fermat"]["status"], "not_run")
            self.assertIsNone(preview["fermat"]["search"])
            view = preview["fermat"]["view"]
            mask = int(view["shared_mask_hex"], 16)
            self.assertEqual(mask.bit_count(), view["survivor_count"])
            for index in range(view["candidate_count"]):
                a = view["start"] + index
                expected = all((a*a - 221) % m in {b*b % m for b in range(m)} for m in (16, 24))
                self.assertEqual(bool(mask & (1 << index)), expected)
            payload.update(run=True, learn=False)
            code, _, raw = app.handle("POST", "/api/geometry", self.headers, json.dumps(payload).encode())
            result = json.loads(raw)
            self.assertEqual(code, 200, result)
            receipt = result["fermat"]["search"]
            self.assertEqual(receipt["status"], "verified")
            self.assertEqual(receipt["candidate"]["factors"], [13, 17])
            self.assertTrue(receipt["verification"]["passed"])
            self.assertTrue(receipt["verification"]["independent"])
            self.assertEqual(receipt["n"], 221)
            self.assertIsNotNone(result["policy"]["selection"])
            self.assertFalse(result["policy"]["update"]["updated"])
            client.chat.assert_not_called()

    def test_geometry_page_is_separate_local_and_explicit_about_domains(self):
        code, mime, page = self.app.handle("GET", "/geometry", {"Host": "127.0.0.1:8092"})
        self.assertEqual(code, 200)
        self.assertIn("text/html", mime)
        for expected in (b'const TOKEN="test-token"', b'id="cube"', b'id="rings"', b'id="constraint"',
                         b'data-modulus="8"', b'data-modulus="16"', b'data-modulus="24"',
                         b"prefers-reduced-motion", b"Different domains".lower()):
            self.assertIn(expected, page)
        self.assertNotIn(b"innerHTML", page)
        self.assertNotIn(b"__TOKEN__", page)

    def test_organism_and_chat_share_authenticated_strategy_admission(self):
        from qwen_learning.arms import dispatch, strategies_for
        from qwen_learning.demo import make_job
        from qwen_learning.workflow import Workflow, task_context
        with tempfile.TemporaryDirectory() as directory:
            work = Workflow(directory)
            app = ServiceApp(work)
            runner = app._get_organism()
            self.assertEqual(runner.gene_memory.state_dir.resolve(), (Path(directory) / "learner").resolve())
            self.assertIs(app._get_organism(), runner)
            for offset in range(3):
                work.run_job(make_job([2 + offset, 7, 8]))
            next_job = make_job([6, 7, 8])
            self.assertEqual(runner.gene_memory.select(next_job)["strategy"], "convex_mean")
            work.learner.rollback()
            self.assertEqual(runner.gene_memory.select(next_job)["strategy"], "enumerate")
            receipt = dispatch(next_job, strategy="convex_mean")
            self.assertTrue(runner.gene_memory.observe(next_job, receipt)["updated"])
            choices = strategies_for(next_job["kind"])
            selected = work.learner.choose(task_context(next_job), list(choices), baseline=choices[0])
            self.assertEqual(selected["strategy"], "convex_mean")

    def test_csrf_and_dns_rebinding_rejected(self):
        for change in ({"Origin": "https://example.org"}, {"Origin": "null"},
                       {"Host": "attacker.example:8092"}, {"Sec-Fetch-Site": "cross-site"},
                       {"X-Qwen-Token": "wrong"}):
            with self.subTest(change=change):
                code, _ = self.call("/api/rollback", {}, self.headers | change)
                self.assertEqual(code, 403)
        self.workflow.learner.rollback.assert_not_called()

    def test_same_origin_accepted(self):
        code, _ = self.call("/api/rollback", {}, self.headers | {"Origin": "http://127.0.0.1:8092", "Sec-Fetch-Site": "same-origin"})
        self.assertEqual(code, 200)

    def test_remote_https_same_origin_accepted_and_cross_origin_rejected(self):
        # Local-only mode rejects https Origin even for loopback host
        code_local, _ = self.call("/api/rollback", {}, self.headers | {"Origin": "https://127.0.0.1:8092", "Sec-Fetch-Site": "same-origin"})
        self.assertEqual(code_local, 403)
        # Remote mode (e.g. Tailscale HTTPS Serve) accepts matching https://<host> Origin and rejects cross-origin
        remote_app = ServiceApp(self.workflow, port=8092, token="test-token", remote_ok=True)
        code_ok, _, _ = remote_app.handle(
            "GET", "/health",
            {"Host": "nathanspc.tail51296b.ts.net", "Origin": "https://nathanspc.tail51296b.ts.net", "Sec-Fetch-Site": "same-origin"},
        )
        self.assertEqual(code_ok, 200)
        code_bad, _, _ = remote_app.handle(
            "GET", "/health",
            {"Host": "nathanspc.tail51296b.ts.net", "Origin": "https://evil.example", "Sec-Fetch-Site": "same-origin"},
        )
        self.assertEqual(code_bad, 403)

    def test_strict_payload_validation(self):
        for route, value in (("/api/job", {"job": {}, "learn": "false"}),
                             ("/api/job", {"job": {}, "output_path": "outside"}),
                             ("/api/chat", {"messages": [{"role": "tool", "content": "code"}]}),
                             ("/api/rollback", {"version": "untrusted"})):
            with self.subTest(route=route, value=str(value)[:80]):
                self.assertEqual(self.call(route, value)[0], 400)

    def test_invalid_json_and_duplicate_keys_rejected(self):
        for raw in (b'{"job":NaN}', b'{"job":{},"job":{"kind":"other"}}', b'not json', b'[]'):
            self.assertEqual(self.app.handle("POST", "/api/job", self.headers, raw)[0], 400)

    def test_body_and_media_type_limits(self):
        self.assertEqual(self.app.handle("POST", "/api/job", self.headers, b" " * (MAX_BODY_BYTES + 1))[0], 413)
        self.assertEqual(self.call("/api/rollback", {}, self.headers | {"Content-Type": "text/plain"})[0], 415)

    def test_busy_operation_rejected(self):
        self.app.lock.acquire()
        try:
            self.assertEqual(self.call("/api/job", {"job": {}})[0], 409)
        finally:
            self.app.lock.release()

    def test_backend_failure_is_clear_and_lock_released(self):
        self.workflow.run_prompt.side_effect = OSError("access denied")
        code, result = self.call("/api/solve", {"prompt": "solve"})
        self.assertEqual(code, 503)
        self.assertIn("permissions", result["error"])
        self.assertFalse(self.app.lock.locked())

    def test_status_and_health_do_not_claim_model_access(self):
        code, _, raw = self.app.handle("GET", "/health", {"Host": "127.0.0.1:8092"})
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(raw)["upstream_status"], "not_checked")
        code, _, raw = self.app.handle("GET", "/api/status", self.headers)
        self.assertEqual(code, 200)
        self.assertFalse(json.loads(raw)["native_weights_changed"])
        self.workflow.client.request.assert_not_called()

    def test_corrupt_or_locked_state_returns_json_error(self):
        for error in (ValueError("checksum mismatch"), TimeoutError("locked"), OSError("denied")):
            self.workflow.learner.snapshot.side_effect = error
            code, mime, raw = self.app.handle("GET", "/api/status", self.headers)
            self.assertEqual(code, 503)
            self.assertIn("application/json", mime)
            self.assertIn("state", json.loads(raw)["error"])

    def test_handler_uses_http11_keep_alive(self):
        from qwen_learning.service import make_handler
        handler = make_handler(self.app)
        self.assertEqual(handler.protocol_version, "HTTP/1.1")

    def test_page_has_ephemeral_token_and_safe_result_rendering(self):
        code, mime, page = self.app.handle("GET", "/", {"Host": "127.0.0.1:8092"})
        self.assertEqual(code, 200)
        self.assertIn("text/html", mime)
        self.assertIn(b'const TOKEN="test-token"', page)
        self.assertNotIn(b"innerHTML", page)
        self.assertNotIn(b"__TOKEN__", page)
        # The minimalist dashboard keeps the token ephemeral per page and
        # renders all dynamic results through textContent (no innerHTML).
        self.assertIn(b"textContent", page)
        self.assertIn(b'id="panel-chat"', page)
        self.assertIn(b'<dialog id="modal"', page)
        self.assertIn(b'<iframe id="frame"', page)
        self.assertIn(b'<template id="settingsView">', page)
        self.assertIn(b'<template id="researchView">', page)

    def test_compact_and_policy_endpoints(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.workflow.state_dir = tmp
            code, mime, raw = self.app.handle("POST", "/api/compact", self.headers,
                                             json.dumps({"keep": 128}).encode())
            self.assertEqual(code, 200, raw)
            self.assertIn("archived", json.loads(raw))
        code2, _m2, raw2 = self.app.handle("POST", "/api/policy", self.headers,
                                          json.dumps({"layer": "study", "delta": 0.1,
                                                     "verify_jobs": []}).encode())
        self.assertEqual(code2, 200)
        result = json.loads(raw2)
        self.assertIn("accepted", result)
        self.assertFalse(result["accepted"])  # writes disabled by default

    def test_policy_endpoint_persists_and_rolls_back_when_writes_enabled(self):
        import json as _json
        from pathlib import Path as _Path
        policy = {"version": "combo-v2",
                  "weights": {"study": 1.0, "episode": 1.0, "gene": 1.0, "chain": 1.0},
                  "hits": {}, "layers": {}}
        with tempfile.TemporaryDirectory() as tmp:
            self.workflow.state_dir = tmp
            path = _Path(tmp) / "combo-policy.json"
            path.write_text(_json.dumps(policy), encoding="utf-8")
            app = ServiceApp(self.workflow, token="test-token",
                             allow_model_weight_writes=True)
            code, _mime, raw = app.handle(
                "POST", "/api/policy", self.headers,
                _json.dumps({"layer": "chain", "delta": 0.1}).encode())
            self.assertEqual(code, 200)
            result = _json.loads(raw)
            self.assertTrue(result["accepted"])
            self.assertTrue(result["persisted"])
            on_disk = _json.loads(path.read_text(encoding="utf-8"))
            self.assertAlmostEqual(on_disk["weights"]["chain"], 1.1)
            code, _mime, raw = app.handle(
                "POST", "/api/policy", self.headers,
                _json.dumps({"op": "rollback"}).encode())
            self.assertEqual(code, 200)
            result = _json.loads(raw)
            self.assertTrue(result["rolled_back"])
            restored = _json.loads(path.read_text(encoding="utf-8"))
            self.assertAlmostEqual(restored["weights"]["chain"], 1.0)

    def test_learned_endpoint_reports_the_ledger_and_requires_the_token(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.workflow.state_dir = tmp
            code, mime, raw = self.app.handle("GET", "/api/learned", self.headers)
            self.assertEqual(code, 200)
            self.assertIn("application/json", mime)
            payload = json.loads(raw)
            self.assertGreaterEqual(len(payload["artifacts"]), 10)
            self.assertIn("counts", payload)
            self.assertEqual(payload["counts"]["total"], len(payload["artifacts"]))
            code2, _mime2, _raw2 = self.app.handle(
                "GET", "/api/learned", {"Host": "127.0.0.1:8092"})
            self.assertEqual(code2, 403)

    def test_adapters_endpoint_is_read_only_and_requires_the_token(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.workflow.state_dir = tmp
            code, mime, raw = self.app.handle("GET", "/api/adapters", self.headers)
            self.assertEqual(code, 200)
            self.assertIn("application/json", mime)
            payload = json.loads(raw)
            self.assertTrue(payload["ok"])
            self.assertFalse(payload["deployed"])
            self.assertEqual(payload["artifacts"], [])
            self.assertIn("active_artifact", payload["activation"])
            self.assertIn("scale", payload["activation"])
            code2, _mime2, _raw2 = self.app.handle(
                "GET", "/api/adapters", {"Host": "127.0.0.1:8092"})
            self.assertEqual(code2, 403)
            # Read-only by design: activation/evaluation are operator CLI actions.
            code3, _mime3, _raw3 = self.app.handle(
                "POST", "/api/adapters", self.headers, b"{}")
            self.assertEqual(code3, 404)

    def test_no_external_bind_or_upstream_port(self):
        # 0.0.0.0 is now the documented remote bind (token required), so
        # it is no longer an error; the port and upstream guards remain.
        for kwargs in ({"host": "spark.example"}, {"port": 8091}, {"port": True},
                       {"base_url": "http://localhost:8092"}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                serve("unused", **kwargs)


class MultiUserHardeningTests(unittest.TestCase):
    """Per-identity chat rate limits, the bounded sign-in audit API, and the
    operator path that must keep working before the first account exists."""

    PASSWORD = "correct horse battery"
    OTHER_PASSWORD = "another horse battery"

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.state = Path(directory.name)
        self.workflow = Mock()
        self.workflow.state_dir = str(self.state)
        self.workflow.client.model = "test-model"
        self.workflow.client.base_url = "http://127.0.0.1:8091"
        self.workflow.client.chat.return_value = {
            "choices": [{"message": {"content": "hello"}}]}
        self.workflow.learner.snapshot.return_value = {"episodes": 0}
        self.app = ServiceApp(self.workflow, token="test-token")
        self.headers = {"Host": "127.0.0.1:8092",
                        "Content-Type": "application/json",
                        "X-Qwen-Token": "test-token"}
        from qwen_learning import settings, users
        users.reset_chat_rate_limiter()
        self.addCleanup(users.reset_chat_rate_limiter)
        settings.reset("chat_rate_limit_per_min", self.state)
        self.addCleanup(settings.reset, "chat_rate_limit_per_min", str(self.state))

    # -- helpers ---------------------------------------------------------
    def post(self, path, payload, headers=None, remote=None):
        merged = dict(self.headers)
        if headers:
            merged.update(headers)
        code, content_type, raw = self.app.handle(
            "POST", path, merged, json.dumps(payload).encode(), remote=remote)
        self.assertEqual(content_type, "application/json; charset=utf-8")
        return code, json.loads(raw)

    def get(self, path, headers=None, remote=None):
        merged = dict(self.headers)
        if headers:
            merged.update(headers)
        code, content_type, raw = self.app.handle(
            "GET", path, merged, remote=remote)
        self.assertEqual(content_type, "application/json; charset=utf-8")
        return code, json.loads(raw)

    def bootstrap(self, name="alice", password=None):
        from qwen_learning import users
        users.ensure_operator(name, password or self.PASSWORD,
                              state_dir=self.state)

    def login(self, name="alice", password=None, remote="203.0.113.9"):
        code, data = self.post("/api/user/login",
                               {"name": name,
                                "password": password or self.PASSWORD},
                               remote=remote)
        self.assertEqual(code, 200, data)
        return {"X-Qwen-User": name, "X-Qwen-Session": data["token"]}, data

    def chat(self, headers=None, remote="203.0.113.9"):
        return self.post("/api/chat",
                         {"messages": [{"role": "user", "content": "hi"}]},
                         headers=headers, remote=remote)

    # -- legacy operator path --------------------------------------------
    def test_legacy_token_operator_path_works_before_accounts_exist(self):
        code, data = self.chat(remote="198.51.100.1")
        self.assertEqual(code, 200)
        self.assertEqual(data["user"], "operator")
        code, data = self.get("/api/chats", remote="198.51.100.1")
        self.assertEqual(code, 200)
        self.assertEqual(data["user"], "operator")
        # The legacy operator's chat is saved under the operator identity.
        self.assertEqual(len(data["chats"]), 1)
        self.assertEqual(data["chats"][0]["turns"], 2)
        code, data = self.get("/api/user/audit", remote="198.51.100.1")
        self.assertEqual(code, 200)
        self.assertEqual(data["user"], "operator")
        self.assertEqual(data["events"], [])
        self.assertEqual(data["cap"], 1024)

    # -- chat rate limit --------------------------------------------------
    def test_chat_rate_limit_returns_429_with_retry_after_for_chat_and_stream(self):
        from qwen_learning import settings, users
        self.bootstrap()
        settings.set("chat_rate_limit_per_min", 2, self.state, actor="test")
        session, _login = self.login()
        users.reset_chat_rate_limiter()
        for _index in range(2):
            code, _data = self.chat(headers=session)
            self.assertEqual(code, 200)
        code, data = self.chat(headers=session)
        self.assertEqual(code, 429)
        self.assertIn("rate limit", data["error"].lower())
        self.assertEqual(data["limit_per_min"], 2)
        self.assertGreaterEqual(data["retry_after"], 1)
        code, data = self.post("/api/chat-stream",
                               {"messages": [{"role": "user", "content": "hi"}]},
                               headers=session)
        self.assertEqual(code, 429)
        self.assertEqual(data["limit_per_min"], 2)

    def test_another_account_has_its_own_chat_bucket(self):
        from qwen_learning import settings, users
        self.bootstrap()
        settings.set("chat_rate_limit_per_min", 1, self.state, actor="test")
        alice, _ = self.login()
        users.reset_chat_rate_limiter()
        self.assertEqual(self.chat(headers=alice)[0], 200)
        self.assertEqual(self.chat(headers=alice, remote="203.0.113.9")[0], 429)
        from qwen_learning import users as user_module
        user_module.ensure_operator("bob", self.OTHER_PASSWORD,
                                    state_dir=self.state)
        bob, _ = self.login("bob", self.OTHER_PASSWORD)
        self.assertEqual(self.chat(headers=bob)[0], 200)

    def test_legacy_chat_limit_falls_back_to_the_remote_address(self):
        from qwen_learning import settings, users
        settings.set("chat_rate_limit_per_min", 2, self.state, actor="test")
        users.reset_chat_rate_limiter()
        for _index in range(2):
            self.assertEqual(self.chat(remote="198.51.100.1")[0], 200)
        self.assertEqual(self.chat(remote="198.51.100.1")[0], 429)
        self.assertEqual(self.chat(remote="198.51.100.2")[0], 200)

    def test_only_chat_routes_are_rate_limited(self):
        from qwen_learning import settings, users
        settings.set("chat_rate_limit_per_min", 1, self.state, actor="test")
        users.reset_chat_rate_limiter()
        self.assertEqual(self.chat(remote="198.51.100.9")[0], 200)
        self.assertEqual(self.chat(remote="198.51.100.9")[0], 429)
        code, _data = self.get("/api/status", remote="198.51.100.9")
        self.assertEqual(code, 200)
        code, _data = self.post("/api/job", {"job": {"kind": "test"}},
                                remote="198.51.100.9")
        self.assertNotEqual(code, 429)

    def test_operator_can_set_the_chat_limit_through_the_settings_route(self):
        from qwen_learning import settings, users
        self.bootstrap()
        session, _ = self.login()
        code, data = self.post("/api/settings",
                               {"op": "set", "name": "chat_rate_limit_per_min",
                                "value": 1}, headers=session)
        self.assertEqual(code, 200, data)
        self.assertEqual(data["setting"]["value"], 1)
        users.reset_chat_rate_limiter()
        self.assertEqual(self.chat(headers=session)[0], 200)
        code, data = self.chat(headers=session)
        self.assertEqual(code, 429)
        self.assertEqual(data["limit_per_min"], 1)
        settings.reset("chat_rate_limit_per_min", self.state)
        users.reset_chat_rate_limiter()
        self.assertEqual(self.chat(headers=session)[0], 200)

    def test_429_handler_advertises_the_retry_after_header(self):
        import inspect
        from qwen_learning.service import make_handler
        source = inspect.getsource(make_handler)
        self.assertIn("Retry-After", source)
        self.assertIn("retry_after", source)

    # -- sign-in audit ----------------------------------------------------
    def test_sign_in_audit_is_operator_only_and_records_the_remote(self):
        self.bootstrap()
        session, login = self.login(remote="203.0.113.9")
        code, data = self.get("/api/user/audit", headers=session)
        self.assertEqual(code, 200)
        self.assertEqual(data["user"], "alice")
        self.assertEqual(data["limit"], 20)
        newest = data["events"][0]
        self.assertEqual(newest["event"], "login_ok")
        self.assertEqual(newest["name"], "alice")
        self.assertEqual(newest["remote"], "203.0.113.9")
        self.assertEqual(newest["role"], "operator")
        # A failed attempt is recorded too, and no credential reaches disk.
        code, _data = self.post("/api/user/login",
                                {"name": "alice", "password": "wrong password"},
                                remote="203.0.113.9")
        self.assertEqual(code, 401)
        code, data = self.get("/api/user/audit?limit=5", headers=session)
        self.assertEqual(code, 200)
        self.assertEqual(data["events"][0]["event"], "login_failed")
        raw = (self.state / "users-login-audit.jsonl").read_text(encoding="utf-8")
        self.assertNotIn("wrong password", raw)
        self.assertNotIn(login["token"], raw)
        self.assertNotIn(self.PASSWORD, raw)

    def test_audit_route_auth_and_limit_validation(self):
        self.bootstrap()
        session, _ = self.login()
        # accounts exist: no session is 401
        self.assertEqual(self.get("/api/user/audit")[0], 401)
        # Every authenticated account has full access (no admin-role wall)
        from qwen_learning import users
        users.create_user("carol", self.OTHER_PASSWORD, "member",
                          state_dir=self.state)
        member, _ = self.login("carol", self.OTHER_PASSWORD)
        self.assertEqual(self.get("/api/user/audit", headers=member)[0], 200)
        # POST is not a route
        self.assertEqual(self.post("/api/user/audit", {}, headers=session)[0],
                         404)
        for query in ("?limit=0", "?limit=201", "?limit=abc"):
            with self.subTest(query=query):
                self.assertEqual(
                    self.get("/api/user/audit" + query, headers=session)[0], 400)
        code, data = self.get("/api/user/audit?limit=250", headers=session)
        self.assertEqual(code, 400)
        code, data = self.get("/api/user/audit?limit=1", headers=session)
        self.assertEqual(code, 200)
        self.assertEqual(data["limit"], 1)
        self.assertEqual(len(data["events"]), 1)

    def test_chats_without_a_session_once_accounts_exist_is_401(self):
        self.bootstrap()
        self.assertEqual(self.get("/api/chats")[0], 401)
        session, _ = self.login()
        self.assertEqual(self.get("/api/chats", headers=session)[0], 200)

    def test_real_http_429_carries_the_retry_after_header(self):
        import threading
        import urllib.error
        import urllib.request
        from http.server import ThreadingHTTPServer
        from qwen_learning import settings, users
        from qwen_learning.service import make_handler

        self.bootstrap()
        settings.set("chat_rate_limit_per_min", 1, self.state, actor="test")
        session, _ = self.login(remote="127.0.0.1")
        users.reset_chat_rate_limiter()
        server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(self.app))
        server.daemon_threads = True
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        def stop():
            server.shutdown()
            thread.join(timeout=5)
            server.server_close()

        self.addCleanup(stop)
        port = server.server_address[1]
        self.app.port = port  # the loopback Host check uses the advertised port
        url = "http://127.0.0.1:" + str(port) + "/api/chat"
        body = json.dumps({"messages": [{"role": "user", "content": "hi"}]}).encode()

        def send():
            request = urllib.request.Request(
                url, data=body, method="POST",
                headers={"Host": "127.0.0.1:" + str(port),
                         "X-Qwen-Token": "test-token",
                         "Content-Type": "application/json",
                         "X-Qwen-User": "alice",
                         "X-Qwen-Session": session["X-Qwen-Session"]})
            with urllib.request.urlopen(request, timeout=10) as response:
                return response.status

        self.assertEqual(send(), 200)
        with self.assertRaises(urllib.error.HTTPError) as raised:
            send()
        error = raised.exception
        self.assertEqual(error.code, 429)
        self.assertEqual(error.headers.get("Retry-After"), "60")
        payload = json.loads(error.read())
        self.assertEqual(payload["limit_per_min"], 1)
        self.assertGreaterEqual(payload["retry_after"], 1)


class ContextLibraryAndLiveContextTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.state = Path(self._tmp.name)
        self.workflow = Mock()
        self.workflow.state_dir = str(self.state)
        self.workflow.learner.snapshot.return_value = {"version": 0, "weights": {}}
        self.workflow.client = Mock()
        self.workflow.client.model = "qwen4-35b-a3b-10b"
        self.workflow.client.base_url = "http://127.0.0.1:19999"
        self.workflow.client.max_context_tokens = None
        self.workflow.client.chat.return_value = {
            "choices": [{"message": {"role": "assistant", "content": "answer"}}],
            "usage": {"prompt_tokens": 120, "completion_tokens": 12, "total_tokens": 132},
        }
        self.app = ServiceApp(self.workflow, token="test-token")
        self.headers = {
            "Host": "127.0.0.1:8092",
            "Content-Type": "application/json",
            "X-Qwen-Token": "test-token",
        }

    def _start_upstream_stub(self, health_payload=None, props_payload=None):
        import threading
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        class _Stub(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                pass

            def do_GET(self):
                if self.path == "/health" and health_payload is not None:
                    raw = json.dumps(health_payload).encode()
                    self.send_response(200)
                elif self.path == "/props" and props_payload is not None:
                    raw = json.dumps(props_payload).encode()
                    self.send_response(200)
                else:
                    raw = b"{}"
                    self.send_response(404)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        server = ThreadingHTTPServer(("127.0.0.1", 0), _Stub)
        server.daemon_threads = True
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        def stop():
            server.shutdown()
            thread.join(timeout=5)
            server.server_close()

        self.addCleanup(stop)
        return f"http://127.0.0.1:{server.server_address[1]}"

    def test_live_upstream_max_context_tokens_proxied_everywhere(self):
        base_url = self._start_upstream_stub(health_payload={
            "status": "ok",
            "model_id": "Qwen4-35B-A3B",
            "kv_tier": "10b",
            "max_context_tokens": 10_000_000_000,
        })
        self.workflow.client.base_url = base_url
        self.app = ServiceApp(self.workflow, token="test-token")

        # 1. GET / embeds exact 10_000_000_000 in __CHAT_LIMITS__
        code, _, page = self.app.handle("GET", "/", {"Host": "127.0.0.1:8092"})
        self.assertEqual(code, 200)
        self.assertIn(b'"max_context_tokens": 10000000000', page)
        self.assertIn(b'"context_tokens": 10000000000', page)

        # 2. GET /health & GET /api/health & GET /api/status all expose 10_000_000_000
        code, _, raw = self.app.handle("GET", "/health", {"Host": "127.0.0.1:8092"})
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(raw)["max_context_tokens"], 10_000_000_000)

        code, _, raw = self.app.handle("GET", "/api/health", self.headers)
        self.assertEqual(code, 200)
        api_health = json.loads(raw)
        self.assertEqual(api_health["max_context_tokens"], 10_000_000_000)
        self.assertEqual(api_health["upstream_status"], "ok")

        code, _, raw = self.app.handle("GET", "/api/status", self.headers)
        self.assertEqual(code, 200)
        st = json.loads(raw)
        self.assertEqual(st["max_context_tokens"], 10_000_000_000)
        self.assertEqual(st["context_tokens"], 10_000_000_000)
        self.assertEqual(st["service"]["max_context_tokens"], 10_000_000_000)
        self.workflow.client.request.assert_not_called()

        # 3. Fallback to /props n_ctx when /health omits max_context_tokens
        props_url = self._start_upstream_stub(
            health_payload={"status": "ok"},
            props_payload={"default_generation_settings": {"n_ctx": 131072}},
        )
        self.workflow.client.base_url = props_url
        self.app = ServiceApp(self.workflow, token="test-token")
        code, _, raw = self.app.handle("GET", "/api/status", self.headers)
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(raw)["max_context_tokens"], 131072)

    def test_context_library_unlimited_multi_file_upload_delete_clear_security_and_injection(self):
        # 1. Upload 25 nested library files across multiple batches (no artificial 5/10 file cap!)
        batch_a = [
            {"name": f"mod_{i:02d}.py", "path": f"lib/pkg/mod_{i:02d}.py", "content": f"VALUE_{i} = {i * 10}\n" * 4}
            for i in range(15)
        ]
        batch_b = [
            {"name": f"doc_{i:02d}.md", "path": f"docs/doc_{i:02d}.md", "content": f"# Section {i}\nNotes {i}\n"}
            for i in range(10)
        ]
        code, _, raw = self.app.handle("POST", "/api/context-library/upload", self.headers,
                                       json.dumps({"files": batch_a}).encode())
        self.assertEqual(code, 200)
        res_a = json.loads(raw)
        self.assertEqual(res_a["file_count"], 15)
        self.assertEqual(len(res_a["added"]), 15)
        self.assertGreater(res_a["estimated_tokens"], 0)

        code, _, raw = self.app.handle("POST", "/api/context-library/upload", self.headers,
                                       json.dumps({"files": batch_b}).encode())
        self.assertEqual(code, 200)
        res_b = json.loads(raw)
        self.assertEqual(res_b["file_count"], 25)
        self.assertEqual(len(res_b["added"]), 10)
        self.assertTrue((self.state / "context_library" / "index.json").is_file())

        # Re-uploading an existing path updates cleanly without creating duplicates
        code, _, raw = self.app.handle("POST", "/api/context-library/upload", self.headers,
                                       json.dumps({"name": "mod_00.py", "path": "lib/pkg/mod_00.py",
                                                   "content": "UPDATED_SENTINEL = 999\n"}).encode())
        self.assertEqual(code, 200)
        res_upd = json.loads(raw)
        self.assertEqual(res_upd["file_count"], 25)
        self.assertEqual(len(res_upd["updated"]), 1)

        # Binary / NUL files are skipped cleanly without breaking the upload
        code, _, raw = self.app.handle("POST", "/api/context-library/upload", self.headers,
                                       json.dumps({"files": [{"name": "bin.dat", "content": "abc\x00def"}]}).encode())
        self.assertEqual(code, 200)
        res_bin = json.loads(raw)
        self.assertEqual(res_bin["file_count"], 25)
        self.assertEqual(len(res_bin["skipped"]), 1)

        # 2. Path traversal attempts are strictly rejected with HTTP 400
        for bad_path in ("../../etc/passwd", "../escape.txt", "/etc/passwd", "C:\\Windows\\win.ini", "a/b/\x00c.txt"):
            with self.subTest(bad_path=bad_path):
                code, _, _ = self.app.handle(
                    "POST", "/api/context-library/upload", self.headers,
                    json.dumps({"files": [{"name": "x.txt", "path": bad_path, "content": "bad"}]}).encode(),
                )
                self.assertEqual(code, 400)

        # 3. Chat & stream deterministically inject loaded library into system prompt
        user_msgs = [{"role": "user", "content": "What is UPDATED_SENTINEL?"}]
        code, _, _ = self.app.handle("POST", "/api/chat", self.headers, json.dumps({"messages": user_msgs}).encode())
        self.assertEqual(code, 200)
        sent_msgs = self.workflow.client.chat.call_args.args[0]
        self.assertEqual(sent_msgs[0]["role"], "system")
        self.assertIn("CONTEXT LIBRARY: 25 files", sent_msgs[0]["content"])
        self.assertIn("--- FILE: lib/pkg/mod_00.py ---", sent_msgs[0]["content"])
        self.assertIn("UPDATED_SENTINEL = 999", sent_msgs[0]["content"])
        self.assertIn("--- FILE: docs/doc_09.md ---", sent_msgs[0]["content"])

        # Streaming chat also injects library and separates reasoning_content from delta
        stream_captured = []

        def fake_stream(messages, **_kw):
            stream_captured.append(messages)
            yield {"delta": "", "reasoning": "Inspecting lib/pkg/mod_00.py first.", "finish_reason": None, "usage": None, "stream_used": True}
            yield {"delta": "UPDATED_SENTINEL is 999.", "finish_reason": "stop", "usage": {"prompt_tokens": 500, "completion_tokens": 6, "total_tokens": 506}, "stream_used": True}

        self.workflow.client.chat_stream = fake_stream
        code, ctype, gen = self.app.handle("POST", "/api/chat-stream", self.headers,
                                           json.dumps({"messages": user_msgs}).encode())
        self.assertEqual(code, 200)
        self.assertIn("text/event-stream", ctype)
        sse_text = "".join(gen)
        self.assertIn("event: reasoning", sse_text)
        self.assertIn("Inspecting lib/pkg/mod_00.py first.", sse_text)
        self.assertIn("event: delta\ndata: UPDATED_SENTINEL is 999.", sse_text)
        self.assertTrue(stream_captured)
        self.assertEqual(stream_captured[0][0]["role"], "system")
        self.assertIn("UPDATED_SENTINEL = 999", stream_captured[0][0]["content"])

        # 4. Individual DELETE /api/context-library/<id> (plus bad id / traversal -> 400, unknown -> 404)
        code, _, raw = self.app.handle("GET", "/api/context-library", self.headers)
        self.assertEqual(code, 200)
        listed = json.loads(raw)
        self.assertEqual(listed["file_count"], 25)
        victim_id = listed["files"][0]["id"]

        code, _, _ = self.app.handle("DELETE", "/api/context-library/..%2Findex.json", self.headers)
        self.assertEqual(code, 400)
        code, _, _ = self.app.handle("DELETE", "/api/context-library/0123456789abcdef", self.headers)
        self.assertEqual(code, 404)
        code, _, raw = self.app.handle("DELETE", f"/api/context-library/{victim_id}", self.headers)
        self.assertEqual(code, 200)
        deleted = json.loads(raw)
        self.assertTrue(deleted["deleted"])
        self.assertEqual(deleted["file_count"], 24)

        # 5. Clear removes all files; subsequent /api/chat sends untouched messages
        code, _, raw = self.app.handle("POST", "/api/context-library/clear", self.headers, b"{}")
        self.assertEqual(code, 200)
        cleared = json.loads(raw)
        self.assertEqual(cleared["cleared"], 24)
        self.assertEqual(cleared["file_count"], 0)
        self.assertEqual(cleared["estimated_tokens"], 0)

        self.workflow.client.chat.reset_mock()
        code, _, _ = self.app.handle("POST", "/api/chat", self.headers, json.dumps({"messages": user_msgs}).encode())
        self.assertEqual(code, 200)
        self.assertEqual(self.workflow.client.chat.call_args.args[0], user_msgs)

    @staticmethod
    def _tiny_png_bytes():
        import io
        from PIL import Image
        buf = io.BytesIO()
        Image.new("RGB", (8, 8), (36, 128, 255)).save(buf, format="PNG")
        return buf.getvalue()

    @staticmethod
    def _tiny_docx_bytes(paragraph_text):
        import io
        import zipfile
        buf = io.BytesIO()
        doc_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            f'<w:body><w:p><w:r><w:t>{paragraph_text}</w:t></w:r></w:p></w:body></w:document>'
        )
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("word/document.xml", doc_xml)
        return buf.getvalue()

    @staticmethod
    def _tiny_pdf_bytes(text_line):
        return (
            b"%PDF-1.4\n"
            b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n"
            b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n"
            b"3 0 obj << /Type /Page /Parent 2 0 R /Contents 4 0 R >> endobj\n"
            b"4 0 obj << /Length 44 >> stream\n"
            b"BT /F1 12 Tf (" + text_line.encode("latin-1") + b") Tj ET\n"
            b"endstream endobj\n%%EOF\n"
        )

    def test_context_library_sections_books_migration_selective_injection_and_none_kv_invariance(self):
        import base64

        # 1. Seed a legacy v1 flat index.json to verify seamless v1 -> v2 migration into default "General" section
        lib_dir = self.state / "context_library"
        blobs_dir = lib_dir / "blobs"
        blobs_dir.mkdir(parents=True, exist_ok=True)
        legacy_id = "0123456789abcdef"
        (blobs_dir / f"{legacy_id}.txt").write_text("LEGACY_MIGRATED_TOKEN = 42\n", encoding="utf-8")
        (lib_dir / "index.json").write_text(json.dumps({
            "version": 1,
            "updated_at": 1700000000.0,
            "files": [{
                "id": legacy_id,
                "name": "legacy.txt",
                "path": "legacy.txt",
                "bytes": 27,
                "chars": 27,
                "estimated_tokens": 7,
                "uploaded_at": 1700000000.0,
            }],
        }), encoding="utf-8")

        code, _, raw = self.app.handle("GET", "/api/context-library", self.headers)
        self.assertEqual(code, 200)
        migrated = json.loads(raw)
        self.assertEqual(migrated["version"], 2)
        self.assertEqual(migrated["active_selection"], "all")
        self.assertEqual(len(migrated["sections"]), 1)
        self.assertEqual(migrated["sections"][0]["id"], "default")
        self.assertEqual(migrated["sections"][0]["name"], "General")
        self.assertEqual(migrated["files"][0]["section_id"], "default")
        self.assertTrue(migrated["files"][0]["included"])

        # 2. Create two new sections: "Research Papers" and "Codebase"
        code, _, raw = self.app.handle("POST", "/api/context-library/manage", self.headers,
                                       json.dumps({"op": "create_section", "name": "Research Papers"}).encode())
        self.assertEqual(code, 200)
        sec_papers_id = json.loads(raw)["section"]["id"]

        code, _, raw = self.app.handle("POST", "/api/context-library/manage", self.headers,
                                       json.dumps({"op": "create_section", "name": "Codebase"}).encode())
        self.assertEqual(code, 200)
        sec_code_id = json.loads(raw)["section"]["id"]

        # 3. Upload multi-format books into each section (.txt UTF-16 BOM, Latin-1, .docx, .pdf, .png, .hlx, .py, .rtf)
        utf16_txt_b64 = base64.b64encode("UTF16_PAPER_SENTINEL = 777\n".encode("utf-16")).decode("ascii")
        latin1_txt_b64 = base64.b64encode("Café résumé LATIN1_PAPER_SENTINEL\n".encode("cp1252")).decode("ascii")
        docx_b64 = base64.b64encode(self._tiny_docx_bytes("DOCX_BOOK_SENTINEL_ALPHA")).decode("ascii")
        pdf_b64 = base64.b64encode(self._tiny_pdf_bytes("PDF_BOOK_SENTINEL_BETA")).decode("ascii")
        png_b64 = base64.b64encode(self._tiny_png_bytes()).decode("ascii")

        code, _, raw = self.app.handle("POST", "/api/context-library/upload", self.headers, json.dumps({
            "section_id": sec_papers_id,
            "files": [
                {"name": "notes_utf16.txt", "content_base64": utf16_txt_b64},
                {"name": "notes_latin1.txt", "content_base64": latin1_txt_b64},
                {"name": "spec.docx", "content_base64": docx_b64},
                {"name": "paper.pdf", "content_base64": pdf_b64},
                {"name": "diagram.png", "content_base64": png_b64},
            ],
        }).encode())
        self.assertEqual(code, 200)
        up_papers = json.loads(raw)
        self.assertEqual(len(up_papers["added"]), 5)
        self.assertEqual(up_papers["skipped"], [])

        code, _, raw = self.app.handle("POST", "/api/context-library/upload", self.headers, json.dumps({
            "section_id": sec_code_id,
            "files": [
                {"name": "kernel.hlx", "content": "graph CODEBASE_HLX_SENTINEL { op mm(x, w) }\n"},
                {"name": "engine.py", "content": "CODEBASE_PY_SENTINEL = 'fast'\n"},
            ],
        }).encode())
        self.assertEqual(code, 200)
        up_code = json.loads(raw)
        self.assertEqual(len(up_code["added"]), 2)
        self.assertEqual(up_code["file_count"], 8)

        # 4. Select "none" -> 0 active tokens & 100% untouched messages (pure KV prefix invariance!)
        code, _, raw = self.app.handle("POST", "/api/context-library/manage", self.headers,
                                       json.dumps({"op": "select", "selection": "none"}).encode())
        self.assertEqual(code, 200)
        none_res = json.loads(raw)
        self.assertEqual(none_res["active_selection"], "none")
        self.assertEqual(none_res["active_file_count"], 0)
        self.assertEqual(none_res["estimated_tokens"], 0)
        self.assertGreater(none_res["total_estimated_tokens"], 0)

        user_msgs = [{"role": "user", "content": "Check active context"}]
        self.workflow.client.chat.reset_mock()
        code, _, _ = self.app.handle("POST", "/api/chat", self.headers, json.dumps({"messages": user_msgs}).encode())
        self.assertEqual(code, 200)
        self.assertEqual(self.workflow.client.chat.call_args.args[0], user_msgs)

        # 5. Select ONLY "Research Papers" -> ONLY Research Papers books injected (NOT Codebase, NOT General!)
        code, _, raw = self.app.handle("POST", "/api/context-library/manage", self.headers,
                                       json.dumps({"op": "select", "selection": sec_papers_id}).encode())
        self.assertEqual(code, 200)
        papers_sel = json.loads(raw)
        self.assertEqual(papers_sel["active_file_count"], 5)
        papers_tok_before = papers_sel["estimated_tokens"]
        self.assertGreater(papers_tok_before, 0)

        self.workflow.client.chat.reset_mock()
        code, _, _ = self.app.handle("POST", "/api/chat", self.headers, json.dumps({"messages": user_msgs}).encode())
        self.assertEqual(code, 200)
        sent_sys = self.workflow.client.chat.call_args.args[0][0]["content"]
        self.assertIn("UTF16_PAPER_SENTINEL = 777", sent_sys)
        self.assertIn("LATIN1_PAPER_SENTINEL", sent_sys)
        self.assertIn("DOCX_BOOK_SENTINEL_ALPHA", sent_sys)
        self.assertIn("PDF_BOOK_SENTINEL_BETA", sent_sys)
        self.assertIn("Image: diagram.png", sent_sys)
        self.assertNotIn("CODEBASE_HLX_SENTINEL", sent_sys)
        self.assertNotIn("LEGACY_MIGRATED_TOKEN", sent_sys)

        # 6. Uncheck one individual book ("spec.docx") -> tokens drop immediately & excluded from chat!
        spec_book = next(b for b in papers_sel["files"] if b["name"] == "spec.docx")
        code, _, raw = self.app.handle("POST", "/api/context-library/manage", self.headers,
                                       json.dumps({"op": "toggle_book", "book_id": spec_book["id"], "included": False}).encode())
        self.assertEqual(code, 200)
        after_toggle = json.loads(raw)
        self.assertEqual(after_toggle["active_file_count"], 4)
        self.assertEqual(after_toggle["estimated_tokens"], papers_tok_before - spec_book["estimated_tokens"])

        self.workflow.client.chat.reset_mock()
        code, _, _ = self.app.handle("POST", "/api/chat", self.headers, json.dumps({"messages": user_msgs}).encode())
        self.assertEqual(code, 200)
        sent_sys2 = self.workflow.client.chat.call_args.args[0][0]["content"]
        self.assertIn("UTF16_PAPER_SENTINEL = 777", sent_sys2)
        self.assertNotIn("DOCX_BOOK_SENTINEL_ALPHA", sent_sys2)

        # 7. Select "all" -> injects all checked books across ALL sections, still excluding unchecked spec.docx!
        code, _, raw = self.app.handle("POST", "/api/context-library/manage", self.headers,
                                       json.dumps({"op": "select", "selection": "all"}).encode())
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(raw)["active_file_count"], 7)

        self.workflow.client.chat.reset_mock()
        code, _, _ = self.app.handle("POST", "/api/chat", self.headers, json.dumps({"messages": user_msgs}).encode())
        self.assertEqual(code, 200)
        sent_all = self.workflow.client.chat.call_args.args[0][0]["content"]
        self.assertIn("LEGACY_MIGRATED_TOKEN = 42", sent_all)
        self.assertIn("CODEBASE_HLX_SENTINEL", sent_all)
        self.assertIn("UTF16_PAPER_SENTINEL = 777", sent_all)
        self.assertNotIn("DOCX_BOOK_SENTINEL_ALPHA", sent_all)

        # 8. Rename section & delete section cleanly
        code, _, raw = self.app.handle("POST", "/api/context-library/manage", self.headers,
                                       json.dumps({"op": "rename_section", "section_id": sec_code_id, "name": "HELIX Core"}).encode())
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(raw)["section"]["name"], "HELIX Core")

        code, _, raw = self.app.handle("POST", "/api/context-library/manage", self.headers,
                                       json.dumps({"op": "delete_section", "section_id": sec_code_id}).encode())
        self.assertEqual(code, 200)
        del_sec = json.loads(raw)
        self.assertEqual(del_sec["deleted_books"], 2)
        self.assertEqual(del_sec["file_count"], 6)

    def test_unlimited_multi_format_uploads_and_chat_delivery_over_20_files(self):
        import base64

        png_b64 = base64.b64encode(self._tiny_png_bytes()).decode("ascii")
        utf16_b64 = base64.b64encode("UTF16_CHAT_TXT_SENTINEL\n".encode("utf-16")).decode("ascii")
        latin1_b64 = base64.b64encode("Résumé LATIN1_CHAT_TXT_SENTINEL\n".encode("cp1252")).decode("ascii")
        docx_b64 = base64.b64encode(self._tiny_docx_bytes("CHAT_DOCX_SENTINEL")).decode("ascii")
        pdf_b64 = base64.b64encode(self._tiny_pdf_bytes("CHAT_PDF_SENTINEL")).decode("ascii")

        # Build 25 diverse files in a single chat turn (> 20 files, including 6 PNGs + .txt/.md/.py/.json/.csv/.hlx/.docx/.pdf/.rtf/.svg)
        attachments = [
            {"name": "plain.txt", "content": "PLAIN_TXT_SENTINEL_001\n"},
            {"name": "notepad_utf16.txt", "content_base64": utf16_b64},
            {"name": "legacy_latin1.txt", "content_base64": latin1_b64},
            {"name": "readme.md", "content": "# Heading\nMARKDOWN_SENTINEL_002\n"},
            {"name": "script.py", "content": "def compute(): return 'PYTHON_SENTINEL_003'\n"},
            {"name": "config.json", "content": '{"sentinel": "JSON_SENTINEL_004"}\n'},
            {"name": "metrics.csv", "content": "col,val\nCSV_SENTINEL_005,99\n"},
            {"name": "kernel.hlx", "content": "kernel HLX_SENTINEL_006(x) -> x\n"},
            {"name": "memo.rtf", "content": r"{\rtf1\ansi RTF_SENTINEL_007\par Second line}"},
            {"name": "vector.svg", "content": '<svg xmlns="http://www.w3.org/2000/svg"><text>SVG_SENTINEL_008</text></svg>'},
            {"name": "brief.docx", "content_base64": docx_b64},
            {"name": "report.pdf", "content_base64": pdf_b64},
        ]
        # Add 6 PNG images (exceeding the old 4-image cap!)
        for idx in range(6):
            attachments.append({"name": f"frame_{idx:02d}.png", "content_base64": png_b64})
        # Add 7 more .txt files to reach 25 total files in one single request!
        for idx in range(7):
            attachments.append({"name": f"extra_{idx:02d}.txt", "content": f"EXTRA_TXT_SENTINEL_{idx:02d}\n"})
        self.assertEqual(len(attachments), 25)

        # 1. Verify /api/upload decodes all 25 files cleanly with zero skipped
        code, _, raw = self.app.handle("POST", "/api/upload", self.headers, json.dumps({"files": attachments}).encode())
        self.assertEqual(code, 200)
        up = json.loads(raw)
        self.assertTrue(up["ok"])
        self.assertEqual(up["count"], 25)
        self.assertEqual(up["skipped"], [])
        by_name = {f["name"]: f for f in up["files"]}
        self.assertIn("PLAIN_TXT_SENTINEL_001", by_name["plain.txt"]["text"])
        self.assertIn("UTF16_CHAT_TXT_SENTINEL", by_name["notepad_utf16.txt"]["text"])
        self.assertIn("LATIN1_CHAT_TXT_SENTINEL", by_name["legacy_latin1.txt"]["text"])
        self.assertIn("CHAT_DOCX_SENTINEL", by_name["brief.docx"]["text"])
        self.assertIn("CHAT_PDF_SENTINEL", by_name["report.pdf"]["text"])
        self.assertIn("RTF_SENTINEL_007", by_name["memo.rtf"]["text"])
        self.assertEqual(by_name["frame_05.png"]["kind"], "image")
        self.assertEqual(by_name["frame_05.png"]["width"], 8)

        # 2. Verify POST /api/chat delivers ALL 25 attachments (text + all 6 PNG image_url parts!) to upstream model
        self.workflow.client.chat.reset_mock()
        code, _, raw = self.app.handle("POST", "/api/chat", self.headers, json.dumps({
            "messages": [{"role": "user", "content": "Inspect all 25 attached files"}],
            "attachments": attachments,
        }).encode())
        self.assertEqual(code, 200)
        sent_msgs = self.workflow.client.chat.call_args.args[0]
        self.assertEqual(len(sent_msgs), 1)
        self.assertEqual(sent_msgs[0]["role"], "user")
        parts = sent_msgs[0]["content"]
        self.assertIsInstance(parts, list)
        text_part = parts[0]["text"]
        img_parts = [p for p in parts if p.get("type") == "image_url"]
        self.assertEqual(len(img_parts), 6)
        for sentinel in (
            "PLAIN_TXT_SENTINEL_001", "UTF16_CHAT_TXT_SENTINEL", "LATIN1_CHAT_TXT_SENTINEL",
            "MARKDOWN_SENTINEL_002", "PYTHON_SENTINEL_003", "JSON_SENTINEL_004",
            "CSV_SENTINEL_005", "HLX_SENTINEL_006", "RTF_SENTINEL_007", "SVG_SENTINEL_008",
            "CHAT_DOCX_SENTINEL", "CHAT_PDF_SENTINEL", "EXTRA_TXT_SENTINEL_06",
        ):
            self.assertIn(sentinel, text_part)

        # 3. Verify POST /api/chat-stream also delivers >4 direct images + unlimited attachments cleanly
        stream_captured = []

        def fake_stream(messages, **_kw):
            stream_captured.append(messages)
            yield {"delta": "Read all 25 files.", "finish_reason": "stop", "usage": {"prompt_tokens": 900, "completion_tokens": 5}, "stream_used": True}

        self.workflow.client.chat_stream = fake_stream
        code, ctype, gen = self.app.handle("POST", "/api/chat-stream", self.headers, json.dumps({
            "messages": [{"role": "user", "content": "Stream check with 6 images and text files"}],
            "images": [png_b64] * 6,
            "attachments": attachments[:8],
        }).encode())
        self.assertEqual(code, 200)
        self.assertIn("text/event-stream", ctype)
        sse_out = "".join(gen)
        self.assertIn("Read all 25 files.", sse_out)
        self.assertTrue(stream_captured)
        last_user = stream_captured[0][-1]
        self.assertEqual(last_user["role"], "user")
        stream_imgs = [p for p in last_user["content"] if p.get("type") == "image_url"]
        self.assertEqual(len(stream_imgs), 6)
        self.assertIn("PLAIN_TXT_SENTINEL_001", last_user["content"][0]["text"])
        self.assertIn("HLX_SENTINEL_006", last_user["content"][0]["text"])

    def test_context_window_user_override_sticks_and_updates_only_on_model_change(self):
        # Upstream initially reports Qwen4-35B with 10B native context
        probe_state = {"ctx": 10_000_000_000, "model_id": "qwen4-35b-a3b"}
        self.app._probe_upstream_health = lambda: (
            probe_state["ctx"],
            {"status": "ok", "model_id": probe_state["model_id"], "max_context_tokens": probe_state["ctx"]},
        )

        # Default tracks model native context (10B)
        code, _, raw = self.app.handle("GET", "/api/status", self.headers)
        self.assertEqual(code, 200)
        st0 = json.loads(raw)
        self.assertEqual(st0["max_context_tokens"], 10_000_000_000)
        self.assertFalse(st0["context_override_active"])

        # User manually chooses 1B context window (up to 10B allowed)
        code, _, raw = self.app.handle("POST", "/api/settings", self.headers, json.dumps({
            "op": "set", "name": "model_max_context_tokens", "value": 1_000_000_000,
        }).encode())
        self.assertEqual(code, 200)
        set_res = json.loads(raw)
        self.assertEqual(set_res["context_window"]["max_context_tokens"], 1_000_000_000)
        self.assertTrue(set_res["context_window"]["context_override_active"])

        # Same model -> user override persists across status/health calls
        code, _, raw = self.app.handle("GET", "/api/status", self.headers)
        self.assertEqual(code, 200)
        st1 = json.loads(raw)
        self.assertEqual(st1["max_context_tokens"], 1_000_000_000)
        self.assertEqual(st1["native_max_context_tokens"], 10_000_000_000)
        self.assertTrue(st1["context_override_active"])

        # Underlying model changes AND has a different native context (2M) -> auto-updates!
        probe_state["model_id"] = "kimi-k3-1t"
        probe_state["ctx"] = 2_000_000
        code, _, raw = self.app.handle("GET", "/api/status", self.headers)
        self.assertEqual(code, 200)
        st2 = json.loads(raw)
        self.assertEqual(st2["max_context_tokens"], 2_000_000)
        self.assertEqual(st2["native_max_context_tokens"], 2_000_000)
        self.assertFalse(st2["context_override_active"])

    def test_context_window_busy_lock_probe_timeout_library_preservation_and_turn_token_meta(self):
        probe_state = {"ctx": 10_000_000_000, "model_id": "qwen4-35b-a3b"}
        self.app._probe_upstream_health = lambda: (
            probe_state["ctx"],
            ({"status": "ok", "model_id": probe_state["model_id"], "max_context_tokens": probe_state["ctx"]}
             if probe_state["ctx"] > 0 else None),
        )

        # 1. Select a custom Context Library section with an uploaded book
        code, _, raw = self.app.handle("POST", "/api/context-library/manage", self.headers, json.dumps({
            "op": "create_section", "name": "Design Specs",
        }).encode())
        self.assertEqual(code, 200)
        sec_id = json.loads(raw)["section"]["id"]
        code, _, raw = self.app.handle("POST", "/api/context-library/upload", self.headers, json.dumps({
            "section_id": sec_id,
            "files": [{"name": "spec.md", "content": "HELIX architecture blueprint " * 80}],
        }).encode())
        self.assertEqual(code, 200)
        code, _, raw = self.app.handle("POST", "/api/context-library/manage", self.headers, json.dumps({
            "op": "select", "selection": sec_id,
        }).encode())
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(raw)["active_selection"], sec_id)

        # 2. Mid-generation lock: while a live turn is active OR chat lock is held, context window changes return 409!
        with self.app._live_turns_lock:
            self.app._live_turns["live-stream-1"] = (object(), "operator", True)
        try:
            for body in (
                {"op": "set", "name": "model_max_context_tokens", "value": 100_000_000},
                {"op": "reset", "name": "model_max_context_tokens"},
            ):
                code, _, raw = self.app.handle("POST", "/api/settings", self.headers, json.dumps(body).encode())
                self.assertEqual(code, 409)
                self.assertIn("Finish or stop generation before changing context window", json.loads(raw)["error"])
        finally:
            with self.app._live_turns_lock:
                self.app._live_turns.pop("live-stream-1", None)

        self.assertTrue(self.app.lock.acquire(blocking=False))
        try:
            code, _, raw = self.app.handle("POST", "/api/settings", self.headers, json.dumps({
                "op": "set", "name": "model_max_context_tokens", "value": 100_000_000,
            }).encode())
            self.assertEqual(code, 409)
        finally:
            self.app.lock.release()

        # 3. Once idle, saving context window succeeds AND preserves native baseline even if upstream probe times out
        code, _, raw = self.app.handle("POST", "/api/settings", self.headers, json.dumps({
            "op": "set", "name": "model_max_context_tokens", "value": 100_000_000,
        }).encode())
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(raw)["context_window"]["max_context_tokens"], 100_000_000)

        probe_state["ctx"] = 0
        code, _, raw = self.app.handle("POST", "/api/settings", self.headers, json.dumps({
            "op": "set", "name": "model_max_context_tokens", "value": 250_000_000,
        }).encode())
        self.assertEqual(code, 200)
        cw_timeout = json.loads(raw)["context_window"]
        self.assertEqual(cw_timeout["max_context_tokens"], 250_000_000)
        self.assertEqual(cw_timeout["native_max_context_tokens"], 10_000_000_000)
        self.assertTrue(cw_timeout["context_override_active"])

        # Upstream recovers with same model -> user override MUST stick (no spurious reset!)
        probe_state["ctx"] = 10_000_000_000
        code, _, raw = self.app.handle("GET", "/api/status", self.headers)
        self.assertEqual(code, 200)
        st = json.loads(raw)
        self.assertEqual(st["max_context_tokens"], 250_000_000)
        self.assertTrue(st["context_override_active"])

        # 4. Library active_selection MUST remain untouched after context window set & reset!
        self.assertEqual(st["context_library"]["active_selection"], sec_id)
        code, _, raw = self.app.handle("GET", "/api/context-library", self.headers)
        self.assertEqual(code, 200)
        lib_data = json.loads(raw)
        self.assertEqual(lib_data["active_selection"], sec_id)
        self.assertEqual(lib_data["max_context_tokens"], 250_000_000)
        self.assertEqual(lib_data["native_max_context_tokens"], 10_000_000_000)
        self.assertTrue(lib_data["context_override_active"])

        # 5. Chat stream persists measured prompt/completion/total token counts in saved chat turn meta & stats!
        def fake_stream(messages, **kwargs):
            yield {"delta": "Saved token count reply.", "finish_reason": "stop",
                   "usage": {"prompt_tokens": 1200, "completion_tokens": 45, "total_tokens": 1245},
                   "stream_used": True}
        self.workflow.client.chat_stream = fake_stream
        self.app._inference_client = self.workflow.client
        code, _, stream_gen = self.app.handle("POST", "/api/chat-stream", self.headers, json.dumps({
            "messages": [{"role": "user", "content": "Hello HELIX"}],
            "tools": False,
        }).encode())
        self.assertEqual(code, 200)
        sse_text = "".join(c.decode("utf-8") if isinstance(c, (bytes, bytearray)) else str(c) for c in stream_gen)
        stats_match = [line[len("data: "):] for line in sse_text.splitlines() if line.startswith("data: ") and '"tokens_per_second"' in line]
        self.assertTrue(stats_match, f"Expected stats SSE frame in: {sse_text}")
        stats_obj = json.loads(stats_match[-1])
        self.assertEqual(stats_obj["max_context_tokens"], 250_000_000)
        self.assertEqual(stats_obj["native_max_context_tokens"], 10_000_000_000)
        self.assertTrue(stats_obj["context_override_active"])
        chat_id = stats_obj["chat_id"]
        self.assertTrue(chat_id)

        code, _, raw = self.app.handle("POST", "/api/chats", self.headers, json.dumps({
            "op": "get", "chat_id": chat_id,
        }).encode())
        self.assertEqual(code, 200)
        turns = json.loads(raw)["chat"]["turns"]
        assistant_turns = [t for t in turns if t.get("role") == "assistant"]
        self.assertTrue(assistant_turns)
        meta = assistant_turns[-1].get("meta") or {}
        self.assertEqual(meta.get("prompt_tokens"), 1200)
        self.assertEqual(meta.get("completion_tokens"), 45)
        self.assertEqual(meta.get("total_tokens"), 1245)

    def test_no_operator_admin_walls_and_power_of_2_page_aligned_context_sizes(self):
        """Every signed-in account has full access (401 still applies when signed out),
        and context sizes snap cleanly to 64-token KV pages all the way past 10B+ / 16B."""
        from qwen_learning import users
        users.ensure_operator("owner", "owner-password-99", state_dir=self.state)
        # Even a pre-existing legacy 'member' row in users.json gets 100% full access!
        users.create_user("alice", "alice-password-99", "member", state_dir=self.state)
        login_res = users.login("alice", "alice-password-99", state_dir=self.state)
        self.assertTrue(login_res["ok"])
        alice_hdrs = {
            "Host": "127.0.0.1:8092",
            "Content-Type": "application/json",
            "X-Qwen-Token": "test-token",
            "X-Qwen-User": "alice",
            "X-Qwen-Session": login_res["token"],
        }
        anon_hdrs = {
            "Host": "127.0.0.1:8092",
            "Content-Type": "application/json",
            "X-Qwen-Token": "test-token",
        }
        # Unauthenticated remote caller STILL gets 401 Login required
        code_unauth, _, _ = self.app.handle("GET", "/api/user/audit", anon_hdrs, remote="203.0.113.5")
        self.assertEqual(code_unauth, 401)
        code_set_unauth, _, _ = self.app.handle(
            "POST", "/api/settings", anon_hdrs,
            json.dumps({"op": "set", "name": "model_max_context_tokens", "value": 1048576}).encode(),
            remote="203.0.113.5",
        )
        self.assertEqual(code_set_unauth, 401)

        # Authenticated 'alice' (legacy role='member') NEVER sees 403 "This account is not an operator."
        code_audit, _, _ = self.app.handle("GET", "/api/user/audit", alice_hdrs, remote="203.0.113.5")
        self.assertEqual(code_audit, 200)
        code_reg, _, raw_reg = self.app.handle(
            "POST", "/api/user/register", alice_hdrs,
            json.dumps({"name": "bob", "password": "bob-password-99"}).encode(),
            remote="203.0.113.5",
        )
        self.assertEqual(code_reg, 200)
        self.assertEqual(json.loads(raw_reg)["user"]["role"], "operator")

        # Power-of-2 / 10B+ / 16B context sizes + 64-token KV page snapping
        probe_state = {"ctx": 10_737_418_240, "model": "qwen4-26b-e8"}
        self.app._probe_upstream_health = lambda: (
            probe_state["ctx"],
            {"model_id": probe_state["model"], "max_context_tokens": probe_state["ctx"]},
        )
        for requested, expected in (
            (131_072, 131_072),
            (1_048_576, 1_048_576),
            (1_073_741_824, 1_073_741_824),
            (10_737_418_240, 10_737_418_240),
            (17_179_869_184, 17_179_869_184),
            (100_000, 100_032),  # snapped cleanly to nearest 64-token page multiple
            (1, 64),             # minimum positive page = 64
            (0, 0),              # 0 = Auto (model native)
        ):
            code, _, raw = self.app.handle(
                "POST", "/api/settings", alice_hdrs,
                json.dumps({"op": "set", "name": "model_max_context_tokens", "value": requested}).encode(),
                remote="203.0.113.5",
            )
            self.assertEqual(code, 200, f"Failed for {requested}: {raw}")
            body = json.loads(raw)
            self.assertEqual(body["setting"]["value"], expected)
            if expected > 0:
                self.assertEqual(body["context_window"]["max_context_tokens"], expected)
                self.assertTrue(body["context_window"]["context_override_active"])
            else:
                self.assertEqual(body["context_window"]["max_context_tokens"], 10_737_418_240)
                self.assertFalse(body["context_window"]["context_override_active"])

        # Values above 2^36 (68,719,476,736) or negative still return 400
        for bad in (-64, (1 << 36) + 64):
            code, _, _ = self.app.handle(
                "POST", "/api/settings", alice_hdrs,
                json.dumps({"op": "set", "name": "model_max_context_tokens", "value": bad}).encode(),
                remote="203.0.113.5",
            )
            self.assertEqual(code, 400)


if __name__ == "__main__":
    unittest.main()
