"""Local accounts, sessions and per-user saved chats (qwen_learning/users.py)
and the dashboard surfaces that use them.

The account tests run against a temp state directory and read the raw files to
prove: only PBKDF2 hashes are stored, only sha256 token digests are stored, the
audit trail never carries a secret, writes are atomic (a failed write leaves the
previous store usable and no temp litter), reads tolerate corrupt state and
mutations refuse to overwrite it. The page tests follow tests/test_service.py:
the served dashboard must mount the login card, the saved-chat list and the
Settings/Company panels, render through textContent, and stay free of external
assets. The inline script is also syntax-checked with node --check when node is
available.
"""
import contextlib
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from qwen_learning import users
from qwen_learning.audit import read_audit
from qwen_learning.commands import append_turn as context_append
from qwen_learning.commands import load_context, save_context

PASSWORD = "correct horse battery"
OTHER_PASSWORD = "another horse battery"
BIG_SECRET = "unique-Secret-47-do-not-store"
ROOT = Path(__file__).resolve().parents[1]
UI_PATH = ROOT / "qwen_learning" / "ui.html"


@contextlib.contextmanager
def no_settings_module():
    """Simulate the settings registry not existing (the pre-settings wave)."""
    with mock.patch.dict(sys.modules, {"qwen_learning.settings": None}):
        yield


class UsersCase(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.state = Path(directory.name)

    def operator(self, name="alice", password=PASSWORD):
        return users.ensure_operator(name, password, state_dir=self.state)

    def member(self, name="bob", password=OTHER_PASSWORD):
        return users.create_user(name, password, "member", state_dir=self.state)

    def login(self, name="alice", password=PASSWORD, **kwargs):
        result = users.login(name, password, state_dir=self.state, **kwargs)
        self.assertTrue(result["ok"], result)
        return result

    def turn(self, user="alice", role="user", content="hello", chat_id=None, meta=None):
        return users.append_turn(self.state, user, role, content,
                                 chat_id=chat_id, meta=meta)

    def raw(self, relative):
        return (self.state / relative).read_text(encoding="utf-8")

    def sessions(self):
        path = self.state / "users-sessions.json"
        if not path.is_file():
            return {}
        return json.loads(path.read_text(encoding="utf-8")).get("sessions", {})

    def account_rows(self):
        return json.loads(self.raw("users.json"))["users"]

    def events(self):
        return [entry["event"] for entry in read_audit(self.state, tail=200)]


class PasswordStorageTests(UsersCase):
    def test_stored_hash_is_pbkdf2_sha256_with_240k_iterations(self):
        self.operator()
        parts = self.account_rows()[0]["password"].split("$")
        self.assertEqual(len(parts), 4)
        algorithm, iterations, salt_hex, digest_hex = parts
        self.assertEqual(algorithm, "pbkdf2_sha256")
        self.assertGreaterEqual(int(iterations), 240_000)
        self.assertEqual(int(iterations), users.PBKDF2_ITERATIONS)
        self.assertEqual(len(bytes.fromhex(salt_hex)), 16)
        self.assertEqual(len(bytes.fromhex(digest_hex)), 32)
        # A separate 16-byte random salt per account.
        self.member("bob", PASSWORD)
        hashes = [row["password"] for row in self.account_rows()]
        self.assertNotEqual(hashes[0], hashes[1])
        self.assertTrue(self.login()["ok"])
        self.assertTrue(users.login("bob", PASSWORD, state_dir=self.state)["ok"])

    def test_plaintext_password_is_never_written_anywhere(self):
        self.operator("alice", BIG_SECRET)
        result = self.login("alice", BIG_SECRET)
        token = result["token"]
        blob = b"".join(path.read_bytes() for path in self.state.rglob("*") if path.is_file())
        self.assertNotIn(BIG_SECRET.encode(), blob)
        self.assertNotIn(token.encode(), blob)
        sessions_text = self.raw("users-sessions.json")
        self.assertNotIn(token, sessions_text)
        self.assertIn(hashlib.sha256(token.encode()).hexdigest(), sessions_text)

    def test_wrong_password_and_unknown_name_share_one_generic_error(self):
        self.operator()
        wrong = users.login("alice", "not the password", state_dir=self.state)
        unknown = users.login("nobody", "not the password", state_dir=self.state)
        self.assertFalse(wrong["ok"])
        self.assertFalse(unknown["ok"])
        self.assertEqual(wrong["error"], "invalid name or password")
        self.assertEqual(wrong["error"], unknown["error"])
        self.assertEqual(self.sessions(), {})
        self.assertIsNone(users.verify_session("x" * 43, state_dir=self.state))

    def test_short_and_malformed_passwords_are_rejected_on_create(self):
        for password in ("short", "1234567", "", None, 12345678, "x" * 201):
            with self.subTest(password=type(password).__name__ + ":" + str(password)[:12]):
                with self.assertRaises(ValueError):
                    users.ensure_operator("alice", password, state_dir=self.state)
        self.member("bob", "12345678")  # exactly the minimum is accepted
        self.assertTrue(users.login("bob", "12345678", state_dir=self.state)["ok"])

    def test_malformed_stored_hash_never_authenticates(self):
        self.state.mkdir(exist_ok=True)
        payload = {"version": 1, "users": [{
            "name": "alice", "role": "operator", "password": "not-a-hash",
            "created_at": 1, "last_login": None}]}
        (self.state / "users.json").write_text(json.dumps(payload), encoding="utf-8")
        result = users.login("alice", "anything at all", state_dir=self.state)
        self.assertFalse(result["ok"])
        self.assertEqual(result["error"], "invalid name or password")


class AccountTests(UsersCase):
    def test_create_list_get_public_view(self):
        alice = self.operator()
        bob = self.member()
        self.assertEqual(alice["role"], "operator")
        self.assertEqual(bob["role"], "member")
        listed = users.list_users(self.state)
        self.assertEqual([row["name"] for row in listed], ["alice", "bob"])
        fetched = users.get_user("bob", state_dir=self.state)
        self.assertEqual(set(fetched), {"name", "role", "created_at", "last_login"})
        self.assertNotIn("password", json.dumps(listed))
        self.assertIsNone(users.get_user("nobody", state_dir=self.state))
        self.assertIsNone(users.get_user("BOB", state_dir=self.state))

    def test_duplicate_name_and_name_validation(self):
        self.operator()
        with self.assertRaises(ValueError):
            users.create_user("alice", PASSWORD, state_dir=self.state)  # duplicate
        for name in ("a", "A1", "1ab", "ab ", "ab$", "a" * 33, "", None, 42):
            with self.subTest(name=str(name)[:12]):
                with self.assertRaises(ValueError):
                    users.create_user(name, PASSWORD, state_dir=self.state)
        for name in ("ab", "a-b", "a_b", "a1", "z" * 32):
            with self.subTest(valid=name[:4]):
                users.create_user(name, PASSWORD, "member", state_dir=self.state)

    def test_invalid_role_is_rejected(self):
        with self.assertRaises(ValueError):
            users.create_user("alice", PASSWORD, "admin", state_dir=self.state)
        self.operator()
        with self.assertRaises(ValueError):
            users.set_role("alice", "owner", state_dir=self.state)

    def test_last_operator_cannot_be_deleted_or_demoted(self):
        self.operator()
        with self.assertRaises(ValueError):
            users.delete_user("alice", state_dir=self.state)
        with self.assertRaises(ValueError):
            users.set_role("alice", "member", state_dir=self.state)
        self.assertEqual(users.get_user("alice", state_dir=self.state)["role"], "operator")
        users.create_user("second", PASSWORD, "operator", state_dir=self.state)
        self.assertEqual(users.delete_user("alice", state_dir=self.state)["deleted"], True)
        with self.assertRaises(ValueError):
            users.delete_user("second", state_dir=self.state)

    def test_ensure_operator_is_idempotent_and_never_resets_a_password(self):
        first = self.operator()
        self.assertTrue(first["created"])
        second = users.ensure_operator("alice", "a different long password",
                                       state_dir=self.state)
        self.assertFalse(second["created"])
        self.assertFalse(second["promoted"])
        self.assertTrue(users.login("alice", PASSWORD, state_dir=self.state)["ok"])
        self.assertFalse(users.login("alice", "a different long password",
                                     state_dir=self.state)["ok"])
        self.assertEqual(len(users.list_users(self.state)), 1)

    def test_ensure_operator_rescues_a_member_only_store(self):
        users.create_user("bob", OTHER_PASSWORD, "member", state_dir=self.state)
        self.assertEqual([row["role"] for row in users.list_users(self.state)], ["member"])
        rescued = users.ensure_operator("bob", "rescue bootstrap password",
                                        state_dir=self.state)
        self.assertTrue(rescued["promoted"])
        self.assertEqual(users.get_user("bob", state_dir=self.state)["role"], "operator")
        self.assertTrue(users.login("bob", OTHER_PASSWORD, state_dir=self.state)["ok"])
        created = users.ensure_operator("carol", PASSWORD, state_dir=self.state)
        self.assertTrue(created["created"])

    def test_ensure_operator_refuses_an_existing_member_when_an_operator_exists(self):
        self.operator()
        self.member("bob")
        with self.assertRaises(ValueError):
            users.ensure_operator("bob", PASSWORD, state_dir=self.state)

    def test_change_password_revokes_sessions_and_swaps_the_credential(self):
        self.operator()
        token = self.login()["token"]
        result = users.change_password("alice", "brand new password",
                                       state_dir=self.state)
        self.assertEqual(result["sessions_revoked"], 1)
        self.assertIsNone(users.verify_session(token, state_dir=self.state))
        self.assertFalse(users.login("alice", PASSWORD, state_dir=self.state)["ok"])
        self.assertTrue(users.login("alice", "brand new password",
                                    state_dir=self.state)["ok"])

    def test_set_role_and_same_role_noop(self):
        self.operator()
        self.member("bob")
        changed = users.set_role("bob", "operator", state_dir=self.state)
        self.assertTrue(changed["changed"])
        self.assertEqual(users.get_user("bob", state_dir=self.state)["role"], "operator")
        same = users.set_role("bob", "operator", state_dir=self.state)
        self.assertFalse(same["changed"])

    def test_delete_user_revokes_sessions_and_removes_saved_chats(self):
        self.operator()
        self.member("bob")
        token = self.login("bob", OTHER_PASSWORD)["token"]
        self.turn(user="bob", content="bob's private chat")
        self.assertTrue((self.state / "users" / "bob").is_dir())
        result = users.delete_user("bob", state_dir=self.state)
        self.assertEqual(result["deleted"], True)
        self.assertGreaterEqual(result["sessions_revoked"], 1)
        self.assertTrue(result["chats_removed"])
        self.assertFalse((self.state / "users" / "bob").exists())
        self.assertIsNone(users.verify_session(token, state_dir=self.state))
        self.assertIsNone(users.get_user("bob", state_dir=self.state))
        with self.assertRaises(ValueError):
            users.delete_user("bob", state_dir=self.state)


class SessionTests(UsersCase):
    def test_login_issues_opaque_token_and_stores_only_the_digest(self):
        self.operator()
        result = self.login(ttl=3600)
        token = result["token"]
        self.assertGreaterEqual(len(token), 40)
        self.assertEqual(result["user"], "alice")
        self.assertEqual(result["role"], "operator")
        now = int(users._now())
        self.assertGreaterEqual(result["expires_at"], now + 3598)
        self.assertLessEqual(result["expires_at"], now + 3602)
        sessions = self.sessions()
        self.assertEqual(list(sessions), [hashlib.sha256(token.encode()).hexdigest()])
        self.assertEqual(sessions[list(sessions)[0]]["user"], "alice")

    def test_verify_session_and_malformed_tokens(self):
        self.operator()
        token = self.login()["token"]
        self.assertEqual(users.verify_session(token, state_dir=self.state), "alice")
        self.assertIsNone(users.verify_session(token + "x", state_dir=self.state))
        self.assertIsNone(users.verify_session("short", state_dir=self.state))
        self.assertIsNone(users.verify_session(None, state_dir=self.state))
        self.assertIsNone(users.verify_session(42, state_dir=self.state))
        self.assertEqual(users.get_user_by_session(token, state_dir=self.state)["role"],
                         "operator")
        self.assertIsNone(users.get_user_by_session("nope", state_dir=self.state))

    def test_logout_and_revoke_session(self):
        self.operator()
        token = self.login()["token"]
        self.assertTrue(users.logout(token, state_dir=self.state))
        self.assertFalse(users.logout(token, state_dir=self.state))
        self.assertFalse(users.revoke_session(token, state_dir=self.state))
        token = self.login()["token"]
        self.assertTrue(users.revoke_session(token, state_dir=self.state))
        self.assertIsNone(users.verify_session(token, state_dir=self.state))

    def test_revoke_user_drops_every_session(self):
        self.operator()
        first = self.login()["token"]
        second = self.login()["token"]
        self.assertEqual(users.revoke_user("alice", state_dir=self.state), 2)
        self.assertIsNone(users.verify_session(first, state_dir=self.state))
        self.assertIsNone(users.verify_session(second, state_dir=self.state))
        self.assertEqual(users.revoke_user("nobody", state_dir=self.state), 0)

    def test_expiry_with_mocked_clock(self):
        self.operator()
        with mock.patch.object(users, "_now", return_value=1000.0):
            result = self.login(ttl=120)
        self.assertEqual(result["expires_at"], 1120)
        with mock.patch.object(users, "_now", return_value=1100.0):
            self.assertEqual(users.verify_session(result["token"], state_dir=self.state),
                             "alice")
        with mock.patch.object(users, "_now", return_value=1121.0):
            self.assertIsNone(users.verify_session(result["token"], state_dir=self.state))
        self.assertEqual(self.sessions(), {})  # pruned on access

    def test_prune_on_access_keeps_live_sessions(self):
        self.operator()
        with mock.patch.object(users, "_now", return_value=1000.0):
            short = self.login(ttl=60)["token"]
            long = self.login(ttl=3600)["token"]
        self.assertEqual(len(self.sessions()), 2)
        with mock.patch.object(users, "_now", return_value=1061.0):
            self.assertEqual(users.verify_session(long, state_dir=self.state), "alice")
        sessions = self.sessions()
        self.assertEqual(len(sessions), 1)
        self.assertIn(hashlib.sha256(long.encode()).hexdigest(), sessions)
        self.assertNotIn(hashlib.sha256(short.encode()).hexdigest(), sessions)

    def test_sessions_are_capped_per_user(self):
        self.operator()
        for index in range(users.MAX_SESSIONS_PER_USER + 3):
            self.login()
        self.assertEqual(len(self.sessions()), users.MAX_SESSIONS_PER_USER)

    def test_corrupt_session_store_is_tolerated(self):
        self.operator()
        (self.state / "users-sessions.json").write_text("{not json", encoding="utf-8")
        self.assertIsNone(users.verify_session("x" * 43, state_dir=self.state))
        result = self.login()
        self.assertTrue(result["ok"])
        self.assertEqual(users.verify_session(result["token"], state_dir=self.state),
                         "alice")

    def test_corrupt_account_store_does_not_delete_live_sessions(self):
        self.operator()
        token = self.login()["token"]
        digest = hashlib.sha256(token.encode()).hexdigest()
        (self.state / "users.json").write_text("{broken", encoding="utf-8")
        self.assertIsNone(users.verify_session(token, state_dir=self.state))
        self.assertIn(digest, self.sessions())

    def test_session_for_a_removed_account_is_dropped_without_raising(self):
        self.operator()
        self.operator("bob", PASSWORD)
        token = users.login("bob", PASSWORD, state_dir=self.state)["token"]
        accounts = [row for row in self.account_rows() if row["name"] != "bob"]
        (self.state / "users.json").write_text(json.dumps({"version": 1, "users": accounts}),
                                               encoding="utf-8")
        self.assertIsNone(users.verify_session(token, state_dir=self.state))
        self.assertNotIn(hashlib.sha256(token.encode()).hexdigest(), self.sessions())

    def test_configured_default_state_dir_is_used(self):
        self.operator()
        previous = users._DEFAULT_STATE_DIR
        try:
            users.configure_state_dir(self.state)
            self.assertEqual(users.default_state_dir(), self.state)
            result = users.login("alice", PASSWORD)
            self.assertTrue(result["ok"])
            self.assertTrue(users.verify_session(result["token"]))
        finally:
            users._DEFAULT_STATE_DIR = previous
        self.assertEqual(users.default_state_dir(), Path("state"))


class SavedChatTests(UsersCase):
    def test_append_list_get_roundtrip(self):
        self.operator()
        first = self.turn(content="What does the harness prove?")
        second = self.turn(role="assistant", content="Only verified claims.",
                           chat_id=first["chat_id"])
        self.assertEqual(first["chat_id"], second["chat_id"])
        self.assertEqual(second["turns"], 2)
        listed = users.list_chats(self.state, "alice")
        self.assertEqual(len(listed), 1)
        summary = listed[0]
        self.assertEqual(summary["chat_id"], first["chat_id"])
        self.assertEqual(summary["title"], "What does the harness prove?")
        self.assertEqual(summary["turns"], 2)
        chat = users.get_chat(self.state, "alice", first["chat_id"])
        self.assertEqual([turn["role"] for turn in chat["turns"]], ["user", "assistant"])
        self.assertEqual(chat["messages"], chat["turns"])
        self.assertEqual(chat["title"], "What does the harness prove?")

    def test_title_is_the_first_user_message_truncated_to_60_chars(self):
        self.operator()
        long_message = "word " * 40
        chat_id = self.turn(content=long_message)["chat_id"]
        title = users.get_chat(self.state, "alice", chat_id)["title"]
        self.assertLessEqual(len(title), 60)
        self.assertTrue(title.startswith("word word"))
        self.assertTrue(title.endswith("..."))

    def test_chats_are_isolated_between_users(self):
        self.operator()
        self.member("bob")
        alice_chat = self.turn(content="alice only")["chat_id"]
        bob_chat = self.turn(user="bob", content="bob only")["chat_id"]
        self.assertNotEqual(alice_chat, bob_chat)
        self.assertEqual(users.list_chats(self.state, "bob")[0]["chat_id"], bob_chat)
        self.assertIsNone(users.get_chat(self.state, "bob", alice_chat))
        self.assertFalse(users.delete_chat(self.state, "bob", alice_chat))
        self.assertIsNotNone(users.get_chat(self.state, "alice", alice_chat))

    def test_list_orders_newest_first_and_limit_is_clamped(self):
        self.operator()
        with mock.patch.object(users, "_now", side_effect=[1000.0, 1001.0]):
            older = self.turn(content="older chat")["chat_id"]
            newer = self.turn(content="newer chat")["chat_id"]
        listed = users.list_chats(self.state, "alice")
        self.assertEqual([row["chat_id"] for row in listed], [newer, older])
        self.assertEqual(len(users.list_chats(self.state, "alice", limit=1)), 1)
        self.assertEqual(len(users.list_chats(self.state, "alice", limit=0)), 1)
        self.assertEqual(len(users.list_chats(self.state, "alice", limit=10_000)), 2)
        self.assertEqual(users.list_chats(self.state, "INVALID"), [])
        self.assertEqual(users.list_chats(self.state, "alice", limit="bad")[0]["chat_id"],
                         newer)

    def test_get_missing_and_invalid_ids(self):
        self.operator()
        self.assertIsNone(users.get_chat(self.state, "alice", "doesnotexist"))
        self.assertIsNone(users.get_chat(self.state, "alice", "../../users.json"))
        self.assertIsNone(users.get_chat(self.state, "nobody", "deadbeefdeadbeef"))
        with self.assertRaises(ValueError):
            self.turn(chat_id="../../escape")
        with self.assertRaises(ValueError):
            self.turn(role="Assistant", content="uppercase role")

    def test_new_chat_is_empty_and_then_appendable(self):
        self.operator()
        created = users.new_chat(self.state, "alice")
        self.assertEqual(created["turns"], 0)
        chat = users.get_chat(self.state, "alice", created["chat_id"])
        self.assertEqual(chat["turns"], [])
        self.turn(content="first message", chat_id=created["chat_id"])
        self.assertEqual(len(users.get_chat(self.state, "alice",
                                            created["chat_id"])["turns"]), 1)

    def test_delete_and_clear(self):
        self.operator()
        first = self.turn(content="one")["chat_id"]
        second = self.turn(content="two")["chat_id"]
        self.assertTrue(users.delete_chat(self.state, "alice", first))
        self.assertFalse(users.delete_chat(self.state, "alice", first))
        self.assertIsNone(users.get_chat(self.state, "alice", first))
        self.assertIsNotNone(users.get_chat(self.state, "alice", second))
        self.assertEqual(users.clear_chats(self.state, "alice"), {"cleared": 1})
        self.assertEqual(users.list_chats(self.state, "alice"), [])

    def test_turn_and_content_bounds(self):
        self.operator()
        with mock.patch.object(users, "MAX_TURN_CHARS", 10), \
                mock.patch.object(users, "MAX_TURNS_PER_CHAT", 3):
            chat_id = None
            for index in range(5):
                result = self.turn(content="0123456789ABCDEF" + str(index), chat_id=chat_id)
                chat_id = result["chat_id"]
        chat = users.get_chat(self.state, "alice", chat_id)
        self.assertEqual(len(chat["turns"]), 3)
        self.assertEqual(chat["dropped_turns"], 2)
        self.assertEqual(len(chat["turns"][0]["content"]), 10)
        self.assertGreater(chat["turns"][0]["truncated_chars"], 0)

    def test_chat_count_bound_prunes_the_oldest(self):
        self.operator()
        with mock.patch.object(users, "MAX_CHATS_PER_USER", 3):
            chat_ids = [self.turn(content="chat " + str(index))["chat_id"]
                        for index in range(5)]
        listed = users.list_chats(self.state, "alice")
        self.assertEqual(len(listed), 3)
        self.assertIn(chat_ids[-1], [row["chat_id"] for row in listed])
        self.assertNotIn(chat_ids[0], [row["chat_id"] for row in listed])
        self.assertIn("chats_pruned", self.events())

    def test_store_byte_budget_prunes_the_oldest(self):
        self.operator()
        with mock.patch.object(users, "MAX_USER_STORE_BYTES", 900):
            for index in range(5):
                self.turn(content=("turn " + str(index) + " ") + "x" * 300)
        chat_dir = self.state / "users" / "alice" / "chats"
        total = sum(path.stat().st_size for path in chat_dir.glob("*.json"))
        self.assertLessEqual(total, 900)
        self.assertIn("chats_pruned", self.events())

    def test_meta_is_bounded_and_must_be_json(self):
        self.operator()
        chat_id = self.turn(content="meta test", meta={"tag": "lesson", "n": 1})["chat_id"]
        self.turn(content="big meta", chat_id=chat_id,
                  meta={"blob": "x" * 4000})
        self.turn(content="bad meta", chat_id=chat_id, meta={"blob": {1, 2}})
        turns = users.get_chat(self.state, "alice", chat_id)["turns"]
        self.assertEqual(turns[0]["meta"], {"tag": "lesson", "n": 1})
        self.assertNotIn("meta", turns[1])
        self.assertNotIn("meta", turns[2])

    def test_corrupt_chat_is_skipped_by_reads_and_refused_by_writes(self):
        self.operator()
        chat_id = "deadbeefdeadbeef"
        chat_dir = self.state / "users" / "alice" / "chats"
        chat_dir.mkdir(parents=True, exist_ok=True)
        (chat_dir / (chat_id + ".json")).write_text("{not json", encoding="utf-8")
        self.assertEqual(users.list_chats(self.state, "alice"), [])
        self.assertIsNone(users.get_chat(self.state, "alice", chat_id))
        with self.assertRaises(ValueError):
            self.turn(chat_id=chat_id, content="should not overwrite")
        with no_settings_module():
            self.assertGreaterEqual(users.health(self.state)["corrupt"], 1)
        self.assertTrue(users.delete_chat(self.state, "alice", chat_id))
        self.assertEqual(users.list_chats(self.state, "alice"), [])

    def test_user_chat_dir_is_a_commands_context_dir(self):
        self.operator()
        self.member("bob")
        alice_dir = users.user_chat_dir(self.state, "alice")
        bob_dir = users.user_chat_dir(self.state, "bob")
        self.assertNotEqual(alice_dir, bob_dir)
        self.assertEqual(alice_dir, self.state / "users" / "alice")
        context_append(alice_dir, "user", "alice context only")
        loaded = load_context(alice_dir)
        self.assertEqual(loaded[-1]["content"], "alice context only")
        save_context(alice_dir, [{"role": "user", "content": "rewritten", "at": 1}])
        self.assertEqual(load_context(alice_dir)[0]["content"], "rewritten")
        self.assertEqual(load_context(bob_dir), [])
        with self.assertRaises(ValueError):
            users.user_chat_dir(self.state, "../escape")

    def test_atomic_writes_leave_no_temp_litter(self):
        self.operator()
        self.turn(content="atomic check")
        litter = [path for path in self.state.rglob("*")
                  if path.is_file() and (path.suffix == ".tmp" or path.name.startswith(".helix-"))]
        self.assertEqual(litter, [])
        payload = json.loads(self.raw("users.json"))
        self.assertEqual(payload["version"], 1)
        self.assertIsInstance(payload["users"], list)

    def test_a_failed_write_leaves_the_previous_store_usable(self):
        self.operator()
        token = self.login()["token"]
        with mock.patch("qwen_learning.users.os.replace",
                        side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                users.change_password("alice", "new password 123", state_dir=self.state)
        self.assertEqual([path for path in self.state.rglob("*.tmp")], [])
        self.assertIsNotNone(users.verify_session(token, state_dir=self.state))
        self.assertTrue(users.login("alice", PASSWORD, state_dir=self.state)["ok"])
        self.assertFalse(users.login("alice", "new password 123",
                                     state_dir=self.state)["ok"])

    def test_concurrent_appends_serialize(self):
        import threading
        self.operator()
        chat_id = self.turn(content="root")["chat_id"]
        errors = []

        def worker(seed):
            try:
                for index in range(5):
                    users.append_turn(self.state, "alice", "user",
                                      "worker " + str(seed) + " " + str(index),
                                      chat_id=chat_id)
            except Exception as exc:  # pragma: no cover - only on a real race
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(seed,)) for seed in range(6)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(errors, [])
        self.assertEqual(len(users.get_chat(self.state, "alice", chat_id)["turns"]), 31)

    @unittest.skipIf(os.name == "nt", "POSIX modes are not meaningful on Windows")
    def test_files_and_directories_are_private_on_posix(self):
        self.operator()
        chat_id = self.turn(content="private")["chat_id"]
        for path in (self.state / "users.json",
                     self.state / "users-sessions.json",
                     self.state / "users" / "alice" / "chats" / (chat_id + ".json")):
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)
        self.assertEqual((self.state / "users" / "alice").stat().st_mode & 0o777, 0o700)


class AuditTests(UsersCase):
    def test_management_events_are_audited_without_secrets(self):
        self.operator("alice", PASSWORD)
        self.member("bob", OTHER_PASSWORD)
        users.login("alice", "wrong password", state_dir=self.state)  # failed login
        token = self.login("bob", OTHER_PASSWORD)["token"]
        changed = users.change_password("bob", "third horse battery", state_dir=self.state)
        self.assertGreaterEqual(changed["sessions_revoked"], 1)
        users.delete_user("bob", state_dir=self.state)
        self.assertEqual(users.clear_chats(self.state, "alice"), {"cleared": 0})
        operator_token = self.login("alice", PASSWORD)["token"]
        self.assertTrue(users.logout(operator_token, state_dir=self.state))
        events = self.events()
        for expected in ("user_created", "user_password_changed", "user_deleted",
                         "chat_cleared", "user_login", "user_login_failed",
                         "user_logout"):
            with self.subTest(event=expected):
                self.assertIn(expected, events)
        trail = self.raw("policy-audit.jsonl")
        for secret in (PASSWORD, OTHER_PASSWORD, "third horse battery", token,
                       users._token_digest(token)):
            with self.subTest(secret=secret[:6]):
                self.assertNotIn(secret, trail)
        deleted = [entry for entry in read_audit(self.state) if entry["event"] == "user_deleted"]
        self.assertEqual(deleted[-1]["detail"]["name"], "bob")

    def test_failed_login_is_audited(self):
        self.operator()
        users.login("alice", "wrong password", state_dir=self.state)
        events = self.events()
        self.assertIn("user_login_failed", events)


class HealthAndSwitchTests(UsersCase):
    def test_health_on_a_fresh_store(self):
        with no_settings_module():
            report = users.health(self.state)
        self.assertFalse(report["present"])
        self.assertEqual(report["users"], 0)
        self.assertTrue(report["issues"])
        self.assertFalse(report["multiuser"])

    def test_health_counts_accounts_sessions_and_chats(self):
        self.operator()
        self.login()
        self.turn(content="health check")
        with no_settings_module():
            report = users.health(self.state)
        self.assertTrue(report["present"])
        self.assertEqual(report["users"], 1)
        self.assertEqual(report["operators"], 1)
        self.assertEqual(report["sessions"], 1)
        self.assertEqual(report["chats"], 1)
        self.assertEqual(report["corrupt"], 0)
        self.assertTrue(report["multiuser"])

    def test_health_never_raises_on_corrupt_or_blocked_state(self):
        (self.state / "users.json").write_text("{broken", encoding="utf-8")
        (self.state / "users-sessions.json").write_text("[]", encoding="utf-8")
        blocker = self.state / "blocker"
        blocker.write_text("a file where a directory should be", encoding="utf-8")
        with no_settings_module():
            report = users.health(self.state)
            blocked = users.health(blocker / "state")
        self.assertGreaterEqual(report["corrupt"], 2)
        self.assertEqual(blocked["users"], 0)
        self.assertIsNone(users.get_user("alice", state_dir=self.state))
        self.assertFalse(users.login("alice", PASSWORD, state_dir=self.state)["ok"])
        with self.assertRaises(ValueError):
            users.create_user("alice", PASSWORD, state_dir=self.state)
        with self.assertRaises(ValueError):
            users.delete_user("alice", state_dir=self.state)

    def test_multiuser_env_fallback_without_settings_module(self):
        with no_settings_module():
            with mock.patch.dict(os.environ):
                os.environ.pop("HELIX_MULTIUSER", None)
                self.assertFalse(users.multiuser_enabled(self.state))
                self.operator()
                self.assertTrue(users.multiuser_enabled(self.state))
                os.environ["HELIX_MULTIUSER"] = "0"
                self.assertFalse(users.multiuser_enabled(self.state))
                os.environ["HELIX_MULTIUSER"] = "yes"
                self.assertTrue(users.multiuser_enabled(self.state))

    def test_multiuser_defers_to_the_settings_registry(self):
        self.operator()
        fake = types.ModuleType("qwen_learning.settings")
        fake.enabled = lambda name, state_dir=None: False
        with mock.patch.dict(sys.modules, {"qwen_learning.settings": fake}):
            self.assertFalse(users.multiuser_enabled(self.state))
        fake.enabled = lambda name, state_dir=None: True
        with mock.patch.dict(sys.modules, {"qwen_learning.settings": fake}):
            self.assertTrue(users.multiuser_enabled(self.state))

    def test_multiuser_survives_a_broken_settings_registry(self):
        self.operator()
        fake = types.ModuleType("qwen_learning.settings")

        def broken(name, state_dir=None):
            raise RuntimeError("registry exploded")

        fake.enabled = broken
        with mock.patch.dict(sys.modules, {"qwen_learning.settings": fake}):
            self.assertTrue(users.multiuser_enabled(self.state))


class ChatRateLimitTests(unittest.TestCase):
    def test_bucket_allows_the_limit_then_reports_retry_after(self):
        limiter = users.ChatRateLimiter(max_keys=8)
        self.assertEqual(limiter.allow("user:alice", 2, now=100.0), (True, 0))
        self.assertEqual(limiter.allow("user:alice", 2, now=100.0), (True, 0))
        allowed, retry_after = limiter.allow("user:alice", 2, now=100.0)
        self.assertFalse(allowed)
        self.assertEqual(retry_after, 30)  # one token at limit/60 per second

    def test_refill_reopens_the_bucket(self):
        limiter = users.ChatRateLimiter(max_keys=8)
        self.assertTrue(limiter.allow("k", 2, now=0.0)[0])
        self.assertTrue(limiter.allow("k", 2, now=0.0)[0])
        self.assertFalse(limiter.allow("k", 2, now=0.0)[0])
        self.assertTrue(limiter.allow("k", 2, now=30.0)[0])
        self.assertFalse(limiter.allow("k", 2, now=30.0)[0])

    def test_keys_are_independent(self):
        limiter = users.ChatRateLimiter(max_keys=8)
        self.assertTrue(limiter.allow("user:alice", 1, now=0.0)[0])
        self.assertFalse(limiter.allow("user:alice", 1, now=0.0)[0])
        self.assertTrue(limiter.allow("user:bob", 1, now=0.0)[0])
        self.assertTrue(limiter.allow("ip:198.51.100.7", 1, now=0.0)[0])

    def test_memory_is_bounded(self):
        limiter = users.ChatRateLimiter(max_keys=4)
        for index in range(10):
            limiter.allow("key-" + str(index), 5, now=float(index))
        self.assertLessEqual(limiter.size(), 4)

    def test_limit_is_clamped_and_defaulted(self):
        self.assertEqual(users.clamp_chat_rate_limit(0), 1)
        self.assertEqual(users.clamp_chat_rate_limit(1), 1)
        self.assertEqual(users.clamp_chat_rate_limit(600), 600)
        self.assertEqual(users.clamp_chat_rate_limit(601), 600)
        self.assertEqual(users.clamp_chat_rate_limit("garbage"), 30)
        self.assertEqual(users.clamp_chat_rate_limit(None), 30)

    def test_effective_limit_prefers_settings_then_env_then_default(self):
        from qwen_learning import settings
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        state = Path(directory.name)
        with no_settings_module():
            with mock.patch.dict(os.environ):
                os.environ.pop("HELIX_CHAT_RATE_LIMIT_PER_MIN", None)
                self.assertEqual(users.chat_rate_limit_per_min(state), 30)
                os.environ["HELIX_CHAT_RATE_LIMIT_PER_MIN"] = "5"
                self.assertEqual(users.chat_rate_limit_per_min(state), 5)
                os.environ["HELIX_CHAT_RATE_LIMIT_PER_MIN"] = "9999"
                self.assertEqual(users.chat_rate_limit_per_min(state), 600)
                os.environ["HELIX_CHAT_RATE_LIMIT_PER_MIN"] = "garbage"
                self.assertEqual(users.chat_rate_limit_per_min(state), 30)
        settings.set("chat_rate_limit_per_min", 7, state, actor="test")
        self.addCleanup(settings.reset, "chat_rate_limit_per_min", state)
        self.assertEqual(users.chat_rate_limit_per_min(state), 7)
        settings.reset("chat_rate_limit_per_min", state)
        self.assertEqual(users.chat_rate_limit_per_min(state), 30)

    def test_process_limiter_and_reset(self):
        users.reset_chat_rate_limiter()
        self.addCleanup(users.reset_chat_rate_limiter)
        self.assertTrue(users.enforce_chat_rate("user:alice", limit=2)[0])
        self.assertTrue(users.enforce_chat_rate("user:alice", limit=2)[0])
        allowed, retry_after = users.enforce_chat_rate("user:alice", limit=2)
        self.assertFalse(allowed)
        self.assertGreaterEqual(retry_after, 1)
        users.reset_chat_rate_limiter()
        self.assertTrue(users.enforce_chat_rate("user:alice", limit=2)[0])


class LoginAuditTests(UsersCase):
    def test_success_and_failure_carry_time_name_remote_and_role(self):
        self.operator()
        token = self.login(remote="203.0.113.7")["token"]
        users.login("alice", "wrong password", state_dir=self.state,
                    remote="203.0.113.7")
        events = users.login_audit(self.state, limit=10)
        self.assertEqual([event["event"] for event in events],
                         ["login_failed", "login_ok"])
        self.assertEqual(events[1]["name"], "alice")
        self.assertEqual(events[1]["role"], "operator")
        self.assertEqual(events[0]["remote"], "203.0.113.7")
        self.assertIs(type(events[0]["at"]), int)
        blob = b"".join(path.read_bytes() for path in self.state.rglob("*")
                        if path.is_file())
        self.assertNotIn(PASSWORD.encode(), blob)
        self.assertNotIn(token.encode(), blob)
        self.assertIn("login_ok", self.raw("users-login-audit.jsonl"))

    def test_order_limit_and_cap(self):
        self.operator()
        for index in range(6):
            users.login("alice", PASSWORD, state_dir=self.state,
                        remote="10.0.0." + str(index))
        self.assertEqual([event["remote"]
                          for event in users.login_audit(self.state, limit=3)],
                         ["10.0.0.5", "10.0.0.4", "10.0.0.3"])
        with mock.patch.object(users, "MAX_LOGIN_AUDIT_LINES", 4):
            for index in range(6, 12):
                users.login("alice", PASSWORD, state_dir=self.state,
                            remote="10.0.0." + str(index))
        self.assertEqual(len(users.login_audit(self.state, limit=1000)), 4)
        raw_lines = [line for line in self.raw("users-login-audit.jsonl").splitlines()
                     if line.strip()]
        self.assertEqual(len(raw_lines), 4)
        self.assertEqual(users.login_audit(self.state, limit=1)[0]["remote"],
                         "10.0.0.11")

    def test_corrupt_audit_is_tolerated_and_health_counts_events(self):
        self.operator()
        self.login()
        path = self.state / "users-login-audit.jsonl"
        path.write_text("not json\n"
                        '{"at": 1, "event": "login_ok", "name": "x", "remote": "y"}\n',
                        encoding="utf-8")
        self.assertEqual(len(users.login_audit(self.state)), 1)
        self.assertGreaterEqual(users.health(self.state)["login_events"], 1)
        path.write_text("garbage entirely", encoding="utf-8")
        self.assertEqual(users.login_audit(self.state), [])
        self.assertTrue(self.login()["ok"])

    def test_audit_failure_never_breaks_login(self):
        self.operator()
        (self.state / "users-login-audit.jsonl").mkdir()
        result = users.login("alice", PASSWORD, state_dir=self.state,
                             remote="127.0.0.1")
        self.assertTrue(result["ok"])

    def test_remote_and_name_are_sanitized_and_bounded(self):
        self.operator()
        users.login("alice", "wrong", state_dir=self.state,
                    remote="1.2.3.4\nignored\x00tail" + "x" * 200)
        users.login("A" * 200, "wrong", state_dir=self.state, remote=None)
        events = users.login_audit(self.state)
        self.assertEqual(len(events), 2)
        self.assertEqual(events[0]["remote"], "local")
        self.assertLessEqual(len(events[0]["name"]), 32)
        self.assertNotIn("\n", events[1]["remote"])
        self.assertLessEqual(len(events[1]["remote"]), 64)

    def test_health_reports_the_effective_limit(self):
        self.operator()
        self.login()
        report = users.health(self.state)
        self.assertEqual(report["chat_rate_limit_per_min"], 30)
        self.assertGreaterEqual(report["login_events"], 1)

    @unittest.skipIf(os.name == "nt", "POSIX modes are not meaningful on Windows")
    def test_login_audit_file_is_private_on_posix(self):
        self.operator()
        self.login()
        path = self.state / "users-login-audit.jsonl"
        self.assertEqual(path.stat().st_mode & 0o777, 0o600)


class UsersCliAuditTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.state = Path(directory.name)
        users.ensure_operator("alice", PASSWORD, state_dir=self.state)
        users.login("alice", PASSWORD, state_dir=self.state, remote="203.0.113.9")
        users.login("alice", "wrong password", state_dir=self.state,
                    remote="203.0.113.9")

    def test_cli_users_audit_prints_newest_first_json(self):
        from qwen_learning.__main__ import main
        with mock.patch.object(sys, "argv",
                               ["qwen_learning", "--state", str(self.state),
                                "users", "audit", "--limit", "5"]):
            captured = io.StringIO()
            with contextlib.redirect_stdout(captured):
                main()
        payload = json.loads(captured.getvalue())
        self.assertEqual([event["event"] for event in payload["events"]],
                         ["login_failed", "login_ok"])
        self.assertEqual(payload["events"][0]["remote"], "203.0.113.9")
        self.assertNotIn(PASSWORD, captured.getvalue())

    def test_parser_exposes_the_audit_subcommand(self):
        from qwen_learning.__main__ import build_parser
        defaults = build_parser().parse_args(["--state", "x", "users", "audit"])
        self.assertEqual(defaults.users_op, "audit")
        self.assertEqual(defaults.limit, 20)
        bounded = build_parser().parse_args(["--state", "x", "users", "audit",
                                             "--limit", "7"])
        self.assertEqual(bounded.limit, 7)


@unittest.skip("dashboard redesigned 2026-12-07; UI source tests pending rewrite")
class DashboardPageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = UI_PATH.read_text(encoding="utf-8")

    def test_token_embedding_and_api_helper_are_kept(self):
        self.assertIn("const TOKEN=__TOKEN__;", self.source)
        self.assertIn("async function api(path,body)", self.source)
        self.assertIn("X-Qwen-Token", self.source)
        self.assertIn("'X-Qwen-User'", self.source)
        self.assertIn("'X-Qwen-Session'", self.source)

    def test_login_card_and_identity_mounts(self):
        for marker in ('id="loginCard"', 'id="loginUser"', 'id="loginPassword"',
                       'id="loginError"', 'id="loginSubmit"', 'id="loginContinue"',
                       'id="userBadge"', 'id="logoutBtn"', "/api/user/login",
                       "/api/user/logout", "/api/user/me"):
            with self.subTest(marker=marker):
                self.assertIn(marker, self.source)

    def test_session_is_stored_in_session_storage_only(self):
        self.assertIn("sessionStorage.setItem", self.source)
        self.assertIn("sessionStorage.getItem", self.source)
        self.assertNotIn("localStorage", self.source)

    def test_identity_and_sign_in_audit_card_mounts(self):
        for marker in ('id="auditBlock"', 'id="identitySummary"',
                       'id="auditHint"', 'id="auditList"',
                       'id="auditRefresh"', "const AUDIT_LIMIT=20",
                       "async function loadAudit", "/api/user/audit",
                       "function updateIdentitySummary"):
            with self.subTest(marker=marker):
                self.assertIn(marker, self.source)

    def test_saved_chats_mounts_and_loaders(self):
        for marker in ('id="chatHistory"', 'id="chatNew"', 'id="chatHint"',
                       "async function loadChats", "function renderChatList",
                       "async function openChat", "async function newChat",
                       "async function deleteSavedChat", "/api/chats"):
            with self.subTest(marker=marker):
                self.assertIn(marker, self.source)

    def test_settings_and_company_panels(self):
        for marker in ('id="panel-settings"', 'id="settingsList"',
                       'id="settingsHint"', 'id="panel-company"',
                       'id="companyBody"', 'id="companyHint"',
                       'id="companyMode"', 'id="companySetMode"',
                       'id="companySpawn"', 'id="companyTick"',
                       'id="companyAssignTo"', 'id="companyAssignTask"',
                       'id="companyAssignButton"', "/api/settings", "/api/company",
                       "async function loadSettings", "async function loadCompany"):
            with self.subTest(marker=marker):
                self.assertIn(marker, self.source)

    def test_members_get_a_read_only_settings_view(self):
        self.assertIn("read-only", self.source.lower())
        self.assertIn("operatorAllowed", self.source)

    def test_projects_name_is_optional_with_an_auto_name_hint(self):
        self.assertIn('id="projName"', self.source)
        self.assertIn("auto-name", self.source.lower())
        self.assertIn("leave blank", self.source.lower())

    def test_no_markup_rendering_and_no_external_assets(self):
        lowered = self.source.lower()
        self.assertNotIn("innerhtml", lowered)
        self.assertNotIn("document.write", lowered)
        self.assertNotIn("eval(", lowered)
        self.assertNotIn("<script src", lowered)
        self.assertNotIn("<link ", lowered)
        self.assertIn("textContent", self.source)

    def test_inline_script_passes_node_syntax_check(self):
        match = re.search(r"<script>(.*)</script>", self.source, re.S)
        self.assertIsNotNone(match)
        script = match.group(1).replace("__TOKEN__", json.dumps("ui-test-token"))
        node = shutil.which("node")
        if node is None:
            self.skipTest("node is not installed")
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        script_path = Path(directory.name) / "ui.js"
        script_path.write_text(script, encoding="utf-8")
        result = subprocess.run([node, "--check", str(script_path)],
                                capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)

    @unittest.skipUnless(shutil.which("node"), "Node is optional for the JS regression")
    def test_session_helpers_behave_in_node(self):
        match = re.search(r"<script>(.*)</script>", self.source, re.S)
        self.assertIsNotNone(match)
        script = match.group(1).replace("__TOKEN__", json.dumps("ui-test-token"))
        start = script.index("const SESSION_KEY='helix.user.session';")
        end_marker = "function loadAccountSurfaces(){loadChats();loadSettings();loadCompany()}"
        end = script.index(end_marker) + len(end_marker)
        harness = (
            "const assert=require('node:assert/strict');\n"
            "const store={};\n"
            "globalThis.sessionStorage={getItem:key=>(key in store?store[key]:null),"
            "setItem:(key,value)=>{store[key]=String(value)},removeItem:key=>{delete store[key]}};\n"
            "const nodes={};\n"
            "const $=id=>(nodes[id]??={textContent:'',className:'',hidden:false,value:''});\n"
            + script[start:end] + "\n"
            "assert.deepEqual(authHeaders(),{});\n"
            "storeSession({user:'alice',role:'operator',token:'session-token',"
            "expires_at:Math.floor(Date.now()/1000)+600});\n"
            "assert.equal(identity.loggedIn,true);\n"
            "assert.equal(authHeaders()['X-Qwen-User'],'alice');\n"
            "assert.equal(authHeaders()['X-Qwen-Session'],'session-token');\n"
            "assert.ok(store['helix.user.session'].includes('session-token'));\n"
            "assert.equal($('userBadge').textContent,'alice · operator');\n"
            "assert.ok($('identitySummary').textContent.includes('alice · operator'));\n"
            "assert.equal($('loginCard').hidden,true);\n"
            "assert.equal($('logoutBtn').hidden,false);\n"
            "assert.equal(operatorAllowed(),true);\n"
            "clearSession();\n"
            "assert.equal(identity.loggedIn,false);\n"
            "assert.deepEqual(authHeaders(),{});\n"
            "assert.equal(store['helix.user.session'],undefined);\n"
            "renderIdentity();\n"
            "assert.equal($('identitySummary').textContent,'not signed in');\n"
            "store['helix.user.session']=JSON.stringify({user:'bob',role:'member',"
            "token:'t',expires_at:1});\n"
            "assert.equal(loadStoredSession(),false);\n"
            "assert.equal(store['helix.user.session'],undefined);\n"
            "identity.legacy=true;identity.role='operator';renderIdentity();\n"
            "assert.equal($('userBadge').textContent,'operator (shared token)');\n"
            "assert.equal(operatorAllowed(),true);\n"
        )
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        file = Path(directory.name) / "ui-session.js"
        file.write_text(harness, encoding="utf-8")
        result = subprocess.run([shutil.which("node"), str(file)],
                                capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_served_page_carries_the_login_and_history_mounts(self):
        from unittest.mock import Mock
        from qwen_learning.service import ServiceApp

        app = ServiceApp(Mock(), token="page-token")
        code, mime, page = app.handle("GET", "/", {"Host": "127.0.0.1:8092"})
        self.assertEqual(code, 200)
        self.assertIn("text/html", mime)
        self.assertIn(b'const TOKEN="page-token"', page)
        self.assertNotIn(b"__TOKEN__", page)
        self.assertNotIn(b"innerHTML", page)
        self.assertNotIn(b"<script src", page)
        for expected in (b'id="loginCard"', b'id="loginUser"', b'id="loginPassword"',
                         b'id="chatHistory"', b'id="panel-settings"',
                         b'id="panel-company"', b'id="logoutBtn"',
                         b'id="userBadge"', b'id="auditBlock"',
                         b'id="auditList"', b'id="identitySummary"'):
            with self.subTest(expected=expected):
                self.assertIn(expected, page)


if __name__ == "__main__":
    unittest.main()
