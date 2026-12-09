"""Who may call what once people sign in (the access gate in service.py).

The page token is printed into the page, so everyone who can open the page
holds it. These tests pin the rule that follows from that: until the first
account exists the token is the legacy operator; afterwards the sign-in
endpoints stay open, a signed-in member gets the member endpoints, and
everything else needs an operator. A caller on the machine itself (deploy
checks, the bench, cron) keeps working with the token alone, unless the
request was relayed by a proxy.
"""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock
from unittest.mock import Mock

from qwen_learning import service, settings, users
from qwen_learning.commands import COMMANDS
from qwen_learning.service import (LOCK_FREE_POSTS, MEMBER_COMMANDS, MEMBER_GETS, MEMBER_POSTS,
                                   OPEN_PATHS, POST_PATHS, ServiceApp)

PASSWORD = "correct horse battery"
OTHER_PASSWORD = "another horse battery"
ELSEWHERE = "203.0.113.9"
LOGIN_REQUIRED = "Login required: send X-Qwen-User and X-Qwen-Session."
NOT_OPERATOR = "This account is not an operator."
# Reads that are not for members: settings, audit trails, the wallet, the
# command bridge and the raw metrics page.
OPERATOR_GETS = ("/api/settings", "/api/audit", "/api/user/audit", "/api/wallet", "/api/exec/poll", "/metrics")
# Writes that must never be reachable with a member session.
OPERATOR_POSTS = {"/api/exec/request", "/api/exec/result", "/api/agent/action", "/api/agent/goals",
                  "/api/restore", "/api/backup", "/api/wallet", "/api/settings", "/api/mail", "/api/job",
                  "/api/job-stream", "/api/solve", "/api/auto", "/api/policy", "/api/rollback",
                  "/api/compact", "/api/memory/remember", "/api/memory/forget", "/api/mcp",
                  "/api/research", "/api/projects", "/api/schedule", "/api/autopilot",
                  "/api/neverending", "/api/converse", "/api/organism", "/api/vision", "/api/game-study",
                  "/api/voice/identity"}


class GateCase(unittest.TestCase):
    def setUp(self):
        # The cheapest cost the account store accepts: these tests are about
        # who may do what, not about how slow a password guess is.
        cheap = mock.patch.object(users, "PBKDF2_ITERATIONS", users.PBKDF2_MIN_ITERATIONS)
        cheap.start()
        self.addCleanup(cheap.stop)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.state = Path(directory.name)
        self.workflow = Mock()
        self.workflow.state_dir = str(self.state)
        self.workflow.client.model = "test-model"
        self.workflow.client.base_url = "http://127.0.0.1:8091"
        self.workflow.client.chat.return_value = {"choices": [{"message": {"content": "hello"}}]}
        self.workflow.learner.snapshot.return_value = {"episodes": 0}
        self.app = ServiceApp(self.workflow, token="test-token")
        self.headers = {"Host": "127.0.0.1:8092", "Content-Type": "application/json",
                        "X-Qwen-Token": "test-token"}
        users.reset_chat_rate_limiter()
        self.addCleanup(users.reset_chat_rate_limiter)

    def accounts(self):
        """alice is the operator, bob a member; returns their session headers."""
        users.ensure_operator("alice", PASSWORD, state_dir=self.state)
        users.create_user("bob", OTHER_PASSWORD, "member", state_dir=self.state)
        return self.session("alice", PASSWORD), self.session("bob", OTHER_PASSWORD)

    def session(self, name, password):
        result = users.login(name, password, state_dir=self.state)
        self.assertTrue(result["ok"], result)
        return {"X-Qwen-User": name, "X-Qwen-Session": result["token"]}

    def verdict(self, method, path, session=None, remote=ELSEWHERE, extra=None):
        """None when the gate lets the call through, else the refusal's status."""
        headers = {key.lower(): value for key, value in {**(session or {}), **(extra or {})}.items()}
        denied = self.app._access_denied(method, path, headers, remote)
        if denied is None:
            return None
        status, _content_type, raw = denied
        self.assertEqual(json.loads(raw)["error"], LOGIN_REQUIRED if status == 401 else NOT_OPERATOR)
        return status

    def post(self, path, payload, session=None, remote=ELSEWHERE):
        status, _content_type, raw = self.app.handle(
            "POST", path, {**self.headers, **(session or {})}, json.dumps(payload).encode(), remote=remote)
        return status, json.loads(raw)

    def get(self, path, session=None, remote=ELSEWHERE):
        status, content_type, raw = self.app.handle("GET", path, {**self.headers, **(session or {})},
                                                    remote=remote)
        return status, (json.loads(raw) if content_type.startswith("application/json") else raw)


class PathSetTests(unittest.TestCase):
    def test_the_sets_only_name_real_endpoints(self):
        self.assertLessEqual(MEMBER_POSTS, POST_PATHS)
        self.assertLessEqual(LOCK_FREE_POSTS, POST_PATHS)
        self.assertLessEqual(OPEN_PATHS - {"/api/user/me"}, POST_PATHS)
        self.assertLessEqual(MEMBER_COMMANDS, set(COMMANDS))

    def test_nothing_dangerous_is_open_to_members_or_to_everyone(self):
        self.assertEqual(MEMBER_POSTS & OPERATOR_POSTS, set())
        self.assertEqual(MEMBER_GETS & set(OPERATOR_GETS), set())
        self.assertEqual(OPEN_PATHS & (OPERATOR_POSTS | set(OPERATOR_GETS)), set())
        self.assertEqual({path for path in OPEN_PATHS if not path.startswith("/api/user/")}, set())
        # Every endpoint is deliberately in exactly one group, so a new one
        # cannot become member-reachable without this test being edited.
        self.assertEqual(POST_PATHS - MEMBER_POSTS - OPEN_PATHS - OPERATOR_POSTS, set())

    def test_commands_that_change_helix_or_reach_out_are_operator_only(self):
        for name in ("/act", "/learn", "/policy", "/prompt", "/tune", "/grade", "/dataset", "/memory"):
            with self.subTest(name=name):
                self.assertIn(name, COMMANDS)
                self.assertNotIn(name, MEMBER_COMMANDS)


class GateTests(GateCase):
    def test_before_the_first_account_the_page_token_is_the_operator(self):
        for method, path in (("POST", "/api/settings"), ("POST", "/api/exec/request"), ("GET", "/api/settings"),
                             ("GET", "/api/status"), ("POST", "/api/chat")):
            with self.subTest(path=path):
                self.assertIsNone(self.verdict(method, path))

    def test_signed_out_callers_from_elsewhere_reach_only_the_sign_in_endpoints(self):
        self.accounts()
        for path in sorted(OPEN_PATHS):
            with self.subTest(path=path):
                self.assertIsNone(self.verdict("GET" if path == "/api/user/me" else "POST", path))
        for path in sorted(POST_PATHS - OPEN_PATHS):
            with self.subTest(path=path):
                self.assertEqual(self.verdict("POST", path), 401)
        for path in sorted(MEMBER_GETS) + list(OPERATOR_GETS) + ["/api/nope", "/"]:
            with self.subTest(path=path):
                self.assertEqual(self.verdict("GET", path), 401)

    def test_a_member_reaches_the_member_endpoints_and_nothing_else(self):
        _alice, bob = self.accounts()
        for path in sorted(MEMBER_GETS):
            with self.subTest(method="GET", path=path):
                self.assertIsNone(self.verdict("GET", path, bob))
        for path in sorted(MEMBER_POSTS | OPEN_PATHS):
            with self.subTest(method="POST", path=path):
                self.assertIsNone(self.verdict("POST", path, bob))
        for path in sorted(POST_PATHS - MEMBER_POSTS - OPEN_PATHS):
            with self.subTest(method="POST", path=path):
                self.assertEqual(self.verdict("POST", path, bob), 403)
        for path in OPERATOR_GETS + ("/api/nope", "/api/chats/", "//api/status", "/api/status/"):
            with self.subTest(method="GET", path=path):
                self.assertEqual(self.verdict("GET", path, bob), 403)

    def test_the_method_matters_for_a_member(self):
        _alice, bob = self.accounts()
        # Reading research is for everyone signed in; starting it is not.
        self.assertIsNone(self.verdict("GET", "/api/research", bob))
        self.assertEqual(self.verdict("POST", "/api/research", bob), 403)
        # Reading memory statistics is fine; there is no member write.
        self.assertIsNone(self.verdict("GET", "/api/memory/stats", bob))
        self.assertEqual(self.verdict("POST", "/api/memory/stats", bob), 403)
        self.assertEqual(self.verdict("GET", "/api/memory/search", bob), 403)

    def test_an_operator_reaches_everything(self):
        alice, _bob = self.accounts()
        for path in sorted(POST_PATHS):
            self.assertIsNone(self.verdict("POST", path, alice))
        for path in sorted(MEMBER_GETS) + list(OPERATOR_GETS):
            self.assertIsNone(self.verdict("GET", path, alice))

    def test_a_caller_on_the_machine_itself_needs_no_session(self):
        self.accounts()
        for remote in (None, "127.0.0.1", "127.0.0.53", "::1", "::ffff:127.0.0.1", "LOCALHOST", " 127.0.0.1 "):
            with self.subTest(remote=remote):
                self.assertIsNone(self.verdict("POST", "/api/exec/request", remote=remote))
                self.assertIsNone(self.verdict("GET", "/api/settings", remote=remote))
        for remote in ("192.168.68.20", "10.0.0.7", "100.75.213.125", "::ffff:192.168.68.20", "fe80::1", "", "0.0.0.0"):
            with self.subTest(remote=remote):
                self.assertEqual(self.verdict("POST", "/api/exec/request", remote=remote), 401)

    def test_a_relayed_request_is_never_treated_as_local(self):
        self.accounts()
        for header in service.FORWARDED_HEADERS:
            for remote in ("127.0.0.1", None, "::1"):
                with self.subTest(header=header, remote=remote):
                    self.assertEqual(self.verdict("GET", "/api/settings", remote=remote,
                                                  extra={header: "198.51.100.4"}), 401)
        # A relayed request with a real session is judged by the session.
        alice, bob = self.session("alice", PASSWORD), self.session("bob", OTHER_PASSWORD)
        relayed = {"X-Forwarded-For": "198.51.100.4"}
        self.assertIsNone(self.verdict("GET", "/api/settings", alice, remote="127.0.0.1", extra=relayed))
        self.assertEqual(self.verdict("GET", "/api/settings", bob, remote="127.0.0.1", extra=relayed), 403)

    def test_a_local_member_session_is_still_a_member(self):
        _alice, bob = self.accounts()
        self.assertEqual(self.verdict("POST", "/api/exec/request", bob, remote="127.0.0.1"), 403)
        self.assertEqual(self.verdict("GET", "/api/settings", bob, remote=None), 403)

    def test_a_made_up_or_ended_session_counts_as_signed_out(self):
        alice, _bob = self.accounts()
        fake = {"X-Qwen-User": "alice", "X-Qwen-Session": "x" * 43}
        self.assertEqual(self.verdict("GET", "/api/settings", fake), 401)
        users.logout(alice["X-Qwen-Session"], state_dir=self.state)
        self.assertEqual(self.verdict("GET", "/api/settings", alice), 401)
        self.assertEqual(self.verdict("GET", "/api/status", alice), 401)

    def test_the_name_header_alone_proves_nothing(self):
        _alice, bob = self.accounts()
        self.assertEqual(self.verdict("GET", "/api/settings", {"X-Qwen-User": "alice"}), 401)
        # A member's session with an operator's name is still that member.
        forged = {"X-Qwen-User": "alice", "X-Qwen-Session": bob["X-Qwen-Session"]}
        self.assertEqual(self.verdict("GET", "/api/settings", forged), 403)

    def test_demoting_or_deleting_an_account_takes_effect_at_once(self):
        alice, _bob = self.accounts()
        users.ensure_operator("carol", PASSWORD, state_dir=self.state)
        carol = self.session("carol", PASSWORD)
        self.assertIsNone(self.verdict("GET", "/api/settings", carol))
        users.set_role("carol", "member", state_dir=self.state)
        self.assertEqual(self.verdict("GET", "/api/settings", carol), 403)
        users.delete_user("carol", state_dir=self.state)
        self.assertEqual(self.verdict("GET", "/api/status", carol), 401)
        self.assertIsNone(self.verdict("GET", "/api/settings", alice))

    def test_with_accounts_switched_off_the_token_is_the_operator_again(self):
        self.accounts()
        self.assertEqual(self.verdict("GET", "/api/settings"), 401)
        settings.set("multiuser", False, self.state, actor="test")
        self.addCleanup(settings.reset, "multiuser", self.state)
        self.assertIsNone(self.verdict("GET", "/api/settings"))
        self.assertIsNone(self.verdict("POST", "/api/exec/request"))


class GateWiringTests(GateCase):
    """The same rule through the real request path, before any handler runs."""

    def test_signed_out_requests_from_elsewhere_are_refused_before_the_handler(self):
        self.accounts()
        self.assertEqual(self.get("/api/status"), (401, {"error": LOGIN_REQUIRED}))
        self.assertEqual(self.get("/metrics"), (401, {"error": LOGIN_REQUIRED}))
        self.assertEqual(self.post("/api/job", {"job": {"kind": "test"}}), (401, {"error": LOGIN_REQUIRED}))
        self.workflow.run_job.assert_not_called()
        self.workflow.learner.snapshot.assert_not_called()

    def test_the_page_itself_and_the_health_check_stay_public(self):
        self.accounts()
        self.assertEqual(self.get("/health")[0], 200)
        status, page = self.get("/")
        self.assertEqual(status, 200)
        self.assertIn(b"<html", page[:400].lower())

    def test_a_missing_page_token_is_refused_before_the_gate(self):
        self.accounts()
        status, _content_type, raw = self.app.handle(
            "GET", "/api/user/me", {"Host": "127.0.0.1:8092"}, remote=ELSEWHERE)
        self.assertEqual((status, json.loads(raw)["error"]), (403, "Missing or invalid session token"))

    def test_a_member_is_refused_operator_endpoints_and_nothing_happens(self):
        _alice, bob = self.accounts()
        self.workflow.memory = Mock()
        self.assertEqual(self.get("/api/settings", bob), (403, {"error": NOT_OPERATOR}))
        self.assertEqual(self.post("/api/settings", {"op": "set", "name": "chat_tools", "value": False}, bob),
                         (403, {"error": NOT_OPERATOR}))
        self.assertTrue(settings.get("chat_tools", self.state))
        self.assertEqual(self.post("/api/memory/remember", {"text": "planted"}, bob)[0], 403)
        self.assertEqual(self.post("/api/memory/forget", {"id": "note-1"}, bob)[0], 403)
        self.workflow.memory.remember.assert_not_called()
        self.workflow.memory.forget.assert_not_called()
        self.assertEqual(self.post("/api/exec/request", {"command": "id"}, bob)[0], 403)
        self.assertEqual(self.post("/api/agent/action", {"kind": "observe"}, bob)[0], 403)
        self.assertEqual(self.post("/api/job", {"job": {"kind": "test"}}, bob)[0], 403)
        self.workflow.run_job.assert_not_called()
        self.assertFalse((self.state / "remote-exec").exists())

    def test_a_refused_request_does_not_hold_the_busy_lock(self):
        _alice, bob = self.accounts()
        self.assertEqual(self.post("/api/job", {"job": {"kind": "test"}}, bob)[0], 403)
        self.assertFalse(self.app.lock.locked())
        self.assertEqual(self.post("/api/job", {"job": {"kind": "test"}})[0], 401)
        self.assertFalse(self.app.lock.locked())

    def test_a_member_can_use_the_everyday_endpoints(self):
        _alice, bob = self.accounts()
        self.assertEqual(self.get("/api/status", bob)[0], 200)
        self.assertEqual(self.get("/api/chats", bob)[0], 200)
        self.assertEqual(self.get("/api/tools", bob)[0], 200)
        status, reply = self.post("/api/chat", {"messages": [{"role": "user", "content": "hi"}]}, bob)
        self.assertEqual((status, reply["user"]), (200, "bob"))

    def test_an_operator_can_use_the_operator_endpoints(self):
        alice, _bob = self.accounts()
        status, body = self.get("/api/settings", alice)
        self.assertEqual(status, 200)
        self.assertIn("settings", body)
        self.assertEqual(self.get("/api/user/audit", alice)[0], 200)

    def test_sign_in_works_from_elsewhere_and_answers_who_you_are(self):
        self.accounts()
        status, body = self.post("/api/user/login", {"name": "bob", "password": OTHER_PASSWORD})
        self.assertEqual((status, body["user"], body["role"]), (200, "bob", "member"))
        self.assertEqual(self.post("/api/user/login", {"name": "bob", "password": "wrong password"})[0], 401)
        self.assertEqual(self.get("/api/user/me")[0], 200)
        signed_in = {"X-Qwen-User": "bob", "X-Qwen-Session": body["token"]}
        self.assertEqual(self.post("/api/user/logout", {}, signed_in)[0], 200)
        self.assertEqual(self.get("/api/status", signed_in)[0], 401)

    def test_local_scripts_keep_working_with_the_token_alone(self):
        self.accounts()
        self.assertEqual(self.get("/api/status", remote="127.0.0.1")[0], 200)
        self.assertEqual(self.get("/api/settings", remote=None)[0], 200)
        self.assertEqual(self.get("/metrics", remote="127.0.0.1")[0], 200)
        # Endpoints that always asked for a session still do, even locally.
        self.assertEqual(self.get("/api/chats", remote="127.0.0.1")[0], 401)
        self.assertEqual(self.post("/api/chat", {"messages": [{"role": "user", "content": "hi"}]},
                                   remote="127.0.0.1")[0], 401)


class MemberCommandTests(GateCase):
    def say(self, text, session):
        return self.post("/api/chat", {"messages": [{"role": "user", "content": text}]}, session)

    def test_a_member_is_told_plainly_when_a_command_is_for_operators(self):
        _alice, bob = self.accounts()
        with mock.patch("qwen_learning.commands.handle_command") as handle:
            for name in sorted(set(COMMANDS) - MEMBER_COMMANDS - {"/learn"}):
                with self.subTest(name=name):
                    status, reply = self.say(name + " something", bob)
                    self.assertEqual(status, 200)
                    self.assertEqual(reply["command_result"],
                                     {"command": name, "error": "Only an operator can use " + name + "."})
            handle.assert_not_called()
        self.workflow.client.chat.assert_not_called()

    def test_research_commands_need_an_operator(self):
        _alice, bob = self.accounts()
        for text in ("/explore tide tables", "/learn tide tables"):
            with self.subTest(text=text):
                self.assertEqual(self.say(text, bob), (403, {"error": NOT_OPERATOR}))
        # A bare /learn is the numbers study, which is also operator only.
        status, reply = self.say("/learn", bob)
        self.assertEqual((status, reply["command_result"]["error"]), (200, "Only an operator can use /learn."))

    def test_a_members_command_runs_on_their_own_folder_without_the_shared_memory(self):
        _alice, bob = self.accounts()
        self.app.allow_model_weight_writes = True
        with mock.patch("qwen_learning.commands.handle_command", return_value={"command": "/help"}) as handle, \
                mock.patch.object(self.app, "_get_memory", return_value="SHARED") as shared:
            status, reply = self.say("/help", bob)
        self.assertEqual((status, reply["command_result"]), (200, {"command": "/help"}))
        (text, folder), options = handle.call_args.args, handle.call_args.kwargs
        self.assertEqual(text, "/help")
        self.assertEqual(Path(folder), users.user_chat_dir(self.state, "bob"))
        self.assertEqual(options, {"memory": None, "allow_writes": False})
        shared.assert_not_called()

    def test_an_operators_command_gets_the_shared_memory_and_the_write_switch(self):
        alice, _bob = self.accounts()
        for writes in (False, True):
            self.app.allow_model_weight_writes = writes
            with self.subTest(writes=writes), \
                    mock.patch("qwen_learning.commands.handle_command",
                               return_value={"command": "/compact"}) as handle, \
                    mock.patch.object(self.app, "_get_memory", return_value="SHARED"):
                self.assertEqual(self.say("/compact", alice)[0], 200)
                self.assertEqual(handle.call_args.kwargs, {"memory": "SHARED", "allow_writes": writes})
                self.assertEqual(Path(handle.call_args.args[1]), users.user_chat_dir(self.state, "alice"))

    def test_a_real_member_command_never_touches_another_persons_folder(self):
        _alice, bob = self.accounts()
        status, reply = self.say("/note remember the tide tables", bob)
        self.assertEqual(status, 200, reply)
        self.assertNotIn("error", reply["command_result"])
        root = self.state / "users"
        written = {path.relative_to(root).parts[0] for path in root.rglob("*") if path.is_file()}
        self.assertEqual(written, {"bob"})
        # Nothing landed in the shared state folder either.
        shared = {path.name for path in self.state.iterdir()} - {"users"}
        self.assertEqual({name for name in shared if "note" in name.lower()}, set())


class GeometryTeachingTests(GateCase):
    def run_geometry(self, session, **fields):
        engine = Mock()
        engine.evaluate.return_value = {"geometry": {"cells": []}, "fermat": {"status": "not_run"}, "policy": {}}
        self.app._geometry_engine = engine
        status, _body = self.post("/api/geometry", {"n": 221, **fields}, session)
        self.assertEqual(status, 200)
        return engine.evaluate.call_args.kwargs["learn"]

    def test_only_an_operators_runs_teach_helix(self):
        alice, bob = self.accounts()
        self.assertTrue(self.run_geometry(alice))
        self.assertFalse(self.run_geometry(bob))
        self.assertFalse(self.run_geometry(bob, learn=True))
        self.assertFalse(self.run_geometry(alice, learn=False))

    def test_before_accounts_exist_the_page_token_still_teaches(self):
        self.assertTrue(self.run_geometry(None))


if __name__ == "__main__":
    unittest.main()
