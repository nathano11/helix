"""Operator CLI command helpers: users, company, instances, tool-policy, autonomy.

These call the same modules the HTTP surface uses; the tests pin the JSON
shapes and the bounded defaults without spawning subprocesses.
"""
import json
import os
import tempfile
import unittest
from unittest import mock

from qwen_learning.__main__ import (autonomy_command, build_parser,
                                    company_command, instances_command,
                                    settings_command, tool_policy_command,
                                    users_command)


class OperatorCliTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = self.temp.name
        self.env = mock.patch.dict(os.environ, {
            "HELIX_INSTANCES_ROOT": os.path.join(self.root, "instances"),
            "HELIX_MULTIUSER": "on",
        }, clear=False)
        self.env.start()
        self.addCleanup(self.env.stop)

    def test_parser_accepts_every_operator_command(self):
        parser = build_parser()
        cases = [
            ["users", "list"],
            ["users", "add", "alice", "--role", "operator", "--password-stdin"],
            ["users", "passwd", "alice", "--password-stdin"],
            ["users", "delete", "alice"],
            ["company", "status"],
            ["company", "set-mode", "flat"],
            ["company", "spawn", "--name", "worker-one"],
            ["company", "assign", "worker-one", "do a task"],
            ["company", "tick"],
            ["company", "configure", "--tiers", "2", "--fanout", "2"],
            ["instances", "create"],
            ["instances", "create", "named-one", "--access-mode", "full"],
            ["instances", "list"],
            ["tool-policy", "summary"],
            ["tool-policy", "reset"],
            ["autonomy", "status"],
            ["autonomy", "set", "--enabled", "off", "--cycles", "5", "--sleep", "60"],
            ["settings", "list"],
        ]
        for argv in cases:
            with self.subTest(argv=argv):
                parsed = parser.parse_args(argv)
                self.assertIsNotNone(parsed.command)

    def test_users_add_list_passwd_delete(self):
        created = users_command(self.root, "add", name="alice", role="operator",
                                password="correct-horse-battery")
        self.assertTrue(json.dumps(created))
        users_command(self.root, "add", name="bob", role="member",
                      password="another-long-password")
        listed = users_command(self.root, "list")
        self.assertEqual([row["name"] for row in listed["users"]], ["alice", "bob"])
        self.assertEqual(listed["users"][0]["role"], "operator")
        changed = users_command(self.root, "passwd", name="bob",
                                password="third-long-password")
        self.assertTrue(json.dumps(changed))
        users_command(self.root, "delete", name="bob")
        self.assertEqual([row["name"] for row in users_command(self.root, "list")["users"]],
                         ["alice"])
        # The last operator cannot be deleted (bootstrap safety).
        with self.assertRaises(ValueError):
            users_command(self.root, "delete", name="alice")
        with self.assertRaises(ValueError):
            users_command(self.root, "add", name="carol", password="")

    def test_instances_create_auto_names_a_raw_instance(self):
        created = instances_command(self.root, "create")
        instance = created["instance"]
        self.assertRegex(instance["name"], r"^[a-z]+-[a-z]+-[0-9]{2}$")
        self.assertTrue(instance["raw"])
        self.assertEqual(instance["created_by"], "operator")
        listed = instances_command(self.root, "list")["instances"]
        self.assertIn(instance["name"], [entry["name"] for entry in listed])
        named = instances_command(self.root, "create", name="worker-two",
                                  access_mode="full")["instance"]
        self.assertEqual(named["name"], "worker-two")
        self.assertEqual(named["access_mode"], "full")

    def test_company_modes_spawn_assign_tick(self):
        status = company_command(self.root, "status")
        self.assertEqual(status["mode"], "company")
        self.assertEqual(status["boss"], "helix")
        flat = company_command(self.root, "set-mode", mode="flat")
        self.assertIn("flat", json.dumps(flat))
        self.assertEqual(company_command(self.root, "status")["mode"], "flat")
        back = company_command(self.root, "set-mode", mode="company")
        self.assertIn("company", json.dumps(back))
        spawned = company_command(self.root, "spawn", name="worker-one", tier=1)
        self.assertEqual(spawned["member"]["instance"], "worker-one")
        self.assertTrue(spawned["member"]["raw"])
        assigned = company_command(self.root, "assign", to="worker-one",
                                   task="check the ledger")
        self.assertEqual(assigned["status"], "assigned")
        self.assertEqual(assigned["to"], "worker-one")
        self.assertIsInstance(company_command(self.root, "tick"), dict)
        with self.assertRaises(ValueError):
            company_command(self.root, "assign", to="no-such-member", task="x")

    def test_autonomy_status_and_set(self):
        status = autonomy_command(self.root, "status")
        self.assertEqual(status, {"enabled": True, "mode": "full",
                                  "cycles": 0, "sleep": 180})
        edited = autonomy_command(self.root, "set", enabled="off", cycles=5, sleep=60)
        self.assertIn("updated", edited)
        status = autonomy_command(self.root, "status")
        self.assertEqual(status["enabled"], False)
        self.assertEqual(status["cycles"], 5)
        self.assertEqual(status["sleep"], 60)
        # reset back so the state dir is not left with overrides
        settings_command(self.root, "reset", name="autonomy_enabled")
        settings_command(self.root, "reset", name="autonomy_cycles")
        settings_command(self.root, "reset", name="autonomy_sleep")
        with self.assertRaises(ValueError):
            autonomy_command(self.root, "set")

    def test_tool_policy_summary_shape(self):
        summary = tool_policy_command(self.root, "summary")
        self.assertEqual(summary["version"], 1)
        self.assertTrue(summary["enabled"])
        self.assertEqual(summary["observations"], 0)


if __name__ == "__main__":
    unittest.main()
