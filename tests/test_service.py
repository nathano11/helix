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
        self.workflow.client.chat.assert_called_once_with(messages, max_tokens=None)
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

    def test_strict_payload_validation(self):
        for route, value in (("/api/job", {"job": {}, "learn": "false"}),
                             ("/api/job", {"job": {}, "output_path": "outside"}),
                             ("/api/chat", {"messages": [{"role": "tool", "content": "code"}]}),
                             ("/api/chat", {"messages": [{"role": "user", "content": "x" * 600001}]}),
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
        self.assertIn(b"organism harness", page)
        self.assertIn(b'id="panel-organism"', page)
        self.assertIn(b'id="panel-memory"', page)
        self.assertIn(b'id="panel-chat"', page)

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


if __name__ == "__main__":
    unittest.main()
