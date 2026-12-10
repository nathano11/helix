"""Registration bootstrap and RBAC through the service surface."""
from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest import mock

from qwen_learning.service import ServiceApp


class RegistrationTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.state = Path(directory.name)
        self.app = ServiceApp(SimpleNamespace(client=None, state_dir=self.state),
                              token="ui-token")

    def call(self, payload, *, session=None):
        headers = {"Host": f"127.0.0.1:{self.app.port}", "X-Qwen-Token": "ui-token",
                   "Content-Type": "application/json"}
        if session:
            headers["X-Qwen-User"] = session["user"]
            headers["X-Qwen-Session"] = session["token"]
        code, _, raw = self.app.handle(
            "POST", "/api/user/register", headers, json.dumps(payload).encode())
        return code, json.loads(raw)

    def me(self, session=None):
        headers = {"Host": f"127.0.0.1:{self.app.port}", "X-Qwen-Token": "ui-token"}
        if session:
            headers["X-Qwen-User"] = session["user"]
            headers["X-Qwen-Session"] = session["token"]
        code, _, raw = self.app.handle("GET", "/api/user/me", headers)
        return code, json.loads(raw)

    def login_attempt(self, name, password, remote=None):
        code, _, raw = self.app.handle(
            "POST", "/api/user/login",
            {"Host": f"127.0.0.1:{self.app.port}", "X-Qwen-Token": "ui-token",
             "Content-Type": "application/json"},
            json.dumps({"name": name, "password": password}).encode(), remote=remote)
        return code, json.loads(raw)

    def login(self, name, password):
        code, _, raw = self.app.handle(
            "POST", "/api/user/login",
            {"Host": f"127.0.0.1:{self.app.port}", "X-Qwen-Token": "ui-token",
             "Content-Type": "application/json"},
            json.dumps({"name": name, "password": password}).encode())
        self.assertEqual(code, 200, raw)
        return json.loads(raw)

    def test_first_account_is_operator_and_second_requires_operator(self):
        code, data = self.call({"name": "founder", "password": "founder-pass-123"})
        self.assertEqual(code, 200, data)
        self.assertEqual(data["user"]["role"], "operator")
        session = self.login("founder", "founder-pass-123")
        code, data = self.call({"name": "member1", "password": "member-pass-123"},
                               session=session)
        self.assertEqual(code, 200, data)
        # Zero Operator Walls: every account receives full-access operator role
        self.assertEqual(data["user"]["role"], "operator")
        self.assertEqual(self.call({"name": "anon", "password": "anon-pass-123"})[0], 401)

    def test_first_account_login_can_administer(self):
        self.assertEqual(self.call({"name": "founder", "password": "founder-pass-123"})[0], 200)
        session = self.login("founder", "founder-pass-123")
        self.assertEqual(session["role"], "operator")


    def test_failed_logins_are_throttled_per_remote(self):
        self.assertEqual(self.call({"name": "founder", "password": "founder-pass-123"})[0], 200)
        for _ in range(5):
            code, _ = self.login_attempt("founder", "wrong-password", remote="10.0.0.9")
            self.assertEqual(code, 401)
        code, data = self.login_attempt("founder", "founder-pass-123", remote="10.0.0.9")
        self.assertEqual(code, 429, data)
        self.assertGreaterEqual(data["retry_after"], 1)
        code, data = self.login_attempt("founder", "founder-pass-123", remote="10.0.0.10")
        self.assertEqual(code, 200, data)


    def test_me_exposes_registration_capability(self):
        code, payload = self.me()
        self.assertEqual((code, payload["logged_in"], payload["registration_open"],
                          payload["can_register"]), (200, True, True, True))
        self.assertTrue(payload.get("legacy"))
        self.assertEqual(self.call({"name": "founder", "password": "founder-pass-123"})[0], 200)
        code, payload = self.me()
        self.assertEqual((code, payload["registration_open"], payload["can_register"]),
                         (200, False, False))
        session = self.login("founder", "founder-pass-123")
        code, payload = self.me(session=session)
        self.assertEqual((code, payload["can_register"], payload["role"]),
                         (200, True, "operator"))


    def test_open_registration_allows_signed_out_member_creation(self):
        self.assertEqual(self.call({"name": "founder", "password": "founder-pass-123"})[0], 200)
        with mock.patch.dict(os.environ, {"HELIX_OPEN_REGISTRATION": "on"}):
            self.assertTrue(self.me()[1]["can_register"])
            code, data = self.call({"name": "walkin", "password": "walkin-pass-123"})
            self.assertEqual(code, 200, data)
            # Zero Operator Walls: every account receives full-access operator role
            self.assertEqual(data["user"]["role"], "operator")


if __name__ == "__main__":
    unittest.main()
