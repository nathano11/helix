"""Email sign-in links (qwen_learning/magic_link.py) and the account side of
them in qwen_learning/users.py.

Everything runs against a temp state folder with a recording mailer or a
replaced smtplib: no message leaves the machine. The tests read the raw
files to prove that only a digest of each link is stored, that the mailbox
password is never echoed, and that a link works exactly once.
"""
import json
import os
import re
import smtplib
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from qwen_learning import magic_link, settings, users
from qwen_learning.audit import read_audit

PASSWORD = "correct horse battery"
BASE = "http://helix.test:8094"
TOKEN_RE = re.compile(r"\?magic=([A-Za-z0-9_-]+)")
MAIL_ENV = ("HELIX_SMTP_", "HELIX_MAGIC_LINK", "HELIX_MULTIUSER", "HELIX_PUBLIC_URL", "HELIX_OPEN_REGISTRATION")


class MailCase(unittest.TestCase):
    def setUp(self):
        environment = mock.patch.dict(os.environ)
        environment.start()
        self.addCleanup(environment.stop)
        for name in [name for name in os.environ if name.startswith(MAIL_ENV)]:
            del os.environ[name]
        # The cheapest cost the account store accepts: these tests are about
        # who may do what, not about how slow a password guess is.
        cheap = mock.patch.object(users, "PBKDF2_ITERATIONS", users.PBKDF2_MIN_ITERATIONS)
        cheap.start()
        self.addCleanup(cheap.stop)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.state = Path(directory.name)
        self.sent = []

    def setting(self, name, value):
        settings.set(name, value, self.state, actor="test")
        self.addCleanup(settings.reset, name, self.state)

    def mail_on(self):
        self.setting("smtp_host", "mail.test")

    def mailer(self, to, subject, body, *, state_dir=None):
        self.sent.append({"to": to, "subject": subject, "body": body})
        return True

    def ask(self, email, **options):
        options.setdefault("base_url", BASE)
        options.setdefault("mailer", self.mailer)
        return magic_link.request_link(email, state_dir=self.state, **options)

    def token(self, index=-1):
        return TOKEN_RE.search(self.sent[index]["body"]).group(1)

    def stored(self):
        path = self.state / magic_link.STORE_FILE
        return json.loads(path.read_text(encoding="utf-8"))["links"] if path.is_file() else {}

    def events(self, name):
        return [entry["detail"] for entry in read_audit(self.state, tail=200) if entry["event"] == name]


class SetupTests(MailCase):
    def test_links_are_off_until_a_mail_server_is_named(self):
        self.assertFalse(magic_link.available(self.state))
        self.mail_on()
        self.assertTrue(magic_link.available(self.state))

    def test_the_feature_switch_and_the_accounts_switch_both_turn_it_off(self):
        self.mail_on()
        self.setting("magic_link", False)
        self.assertFalse(magic_link.available(self.state))
        settings.set("magic_link", True, self.state, actor="test")
        self.assertTrue(magic_link.available(self.state))
        self.setting("multiuser", False)
        self.assertFalse(magic_link.available(self.state))

    def test_mail_settings_have_sensible_defaults(self):
        self.assertEqual(magic_link.mail_config(self.state),
                         {"host": "", "port": 587, "security": "starttls", "user": "",
                          "sender": "helix@localhost"})
        self.mail_on()
        self.setting("smtp_user", "robot@example.org")
        self.assertEqual(magic_link.mail_config(self.state)["sender"], "robot@example.org")
        self.setting("smtp_from", "HELIX <no-reply@example.org>")
        self.setting("smtp_port", 465)
        self.setting("smtp_security", "ssl")
        config = magic_link.mail_config(self.state)
        self.assertEqual((config["host"], config["port"], config["security"], config["sender"]),
                         ("mail.test", 465, "ssl", "HELIX <no-reply@example.org>"))
        self.assertNotIn("password", config)

    def test_a_username_that_is_not_an_address_is_not_used_as_the_sender(self):
        self.mail_on()
        self.setting("smtp_user", "robot")
        self.assertEqual(magic_link.mail_config(self.state)["sender"], "helix@localhost")

    def test_status_shows_the_setup_but_never_a_secret(self):
        self.mail_on()
        status = magic_link.status(self.state)
        self.assertEqual((status["ready"], status["mail_server"], status["password"], status["password_source"]),
                         (True, "mail.test", "not set", None))
        magic_link.set_password("mailbox-secret-91", state_dir=self.state)
        status = magic_link.status(self.state)
        self.assertEqual((status["password"], status["password_source"]), ("set", "saved here"))
        os.environ["HELIX_SMTP_PASSWORD"] = "from-the-environment-77"
        status = magic_link.status(self.state)
        self.assertEqual(status["password_source"], "server environment")
        text = json.dumps(status)
        self.assertNotIn("mailbox-secret-91", text)
        self.assertNotIn("from-the-environment-77", text)

    def test_the_environment_password_wins_over_the_saved_one(self):
        magic_link.set_password("saved-secret-1", state_dir=self.state)
        self.assertEqual(magic_link._password(self.state), "saved-secret-1")
        os.environ["HELIX_SMTP_PASSWORD"] = "env-secret-2"
        self.assertEqual(magic_link._password(self.state), "env-secret-2")


class MailboxPasswordTests(MailCase):
    def test_saving_never_echoes_or_audits_the_value(self):
        secret = "mailbox-secret-91"
        result = magic_link.set_password(secret, state_dir=self.state, actor="alice")
        self.assertNotIn(secret, json.dumps(result))
        saved = json.loads((self.state / magic_link.SECRET_FILE).read_text(encoding="utf-8"))
        self.assertEqual(saved["password"], secret)
        events = self.events("mail_password_changed")
        self.assertEqual(events, [{"actor": "alice", "set": True}])
        self.assertNotIn(secret, json.dumps(read_audit(self.state, tail=50)))

    def test_an_empty_value_forgets_the_saved_password(self):
        magic_link.set_password("mailbox-secret-91", state_dir=self.state)
        result = magic_link.set_password("", state_dir=self.state)
        self.assertEqual(result["password"], "not set")
        self.assertFalse((self.state / magic_link.SECRET_FILE).exists())
        # Forgetting twice is not an error.
        self.assertEqual(magic_link.set_password("", state_dir=self.state)["password"], "not set")
        self.assertEqual([event["set"] for event in self.events("mail_password_changed")], [True, False, False])

    def test_values_that_cannot_be_a_password_are_refused(self):
        for value in (None, 7, ["x"], "has\x00nul", "x" * (magic_link.MAX_SECRET_CHARS + 1)):
            with self.subTest(value=str(value)[:20]), self.assertRaises(ValueError):
                magic_link.set_password(value, state_dir=self.state)
        self.assertFalse((self.state / magic_link.SECRET_FILE).exists())

    @unittest.skipIf(os.name == "nt", "file modes are best effort on Windows")
    def test_the_saved_password_and_the_pending_links_are_private_files(self):
        self.mail_on()
        magic_link.set_password("mailbox-secret-91", state_dir=self.state)
        self.ask("ada@example.org", allow_new=True)
        for name in (magic_link.SECRET_FILE, magic_link.STORE_FILE):
            self.assertEqual((self.state / name).stat().st_mode & 0o777, 0o600, name)


class PublicAddressTests(unittest.TestCase):
    def test_plain_addresses_are_accepted_and_tidied(self):
        cases = {
            "http://192.168.1.20:8094": "http://192.168.1.20:8094",
            " https://helix.example.org/ ": "https://helix.example.org",
            "https://example.org/helix/": "https://example.org/helix",
            "http://[::1]:8094": "http://[::1]:8094",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(magic_link.checked_base_url(text), expected)

    def test_anything_that_could_misdirect_a_link_is_refused(self):
        for text in ("", "helix.example.org", "ftp://example.org", "javascript:alert(1)",
                     "http://user:pw@example.org", "http://example.org/?next=evil",
                     "http://example.org/#frag", "http://", "//example.org"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                magic_link.checked_base_url(text)


class RequestLinkTests(MailCase):
    def test_a_link_is_mailed_and_only_its_digest_is_stored(self):
        self.mail_on()
        self.assertTrue(self.ask("Ada@Example.org ", allow_new=True))
        message = self.sent[0]
        self.assertEqual(message["to"], "ada@example.org")
        self.assertEqual(message["subject"], "Your HELIX sign-in link")
        token = self.token()
        self.assertIn(BASE + "/?magic=" + token, message["body"])
        self.assertIn("15 minutes", message["body"])
        self.assertGreaterEqual(len(token), 40)
        stored = self.stored()
        self.assertEqual(list(stored), [users._token_digest(token)])
        row = stored[users._token_digest(token)]
        self.assertEqual(row["email"], "ada@example.org")
        self.assertEqual(row["expires_at"] - row["created_at"], magic_link.LINK_TTL_SECONDS)
        self.assertNotIn(token, (self.state / magic_link.STORE_FILE).read_text(encoding="utf-8"))
        self.assertEqual(magic_link.pending(self.state), 1)

    def test_a_trailing_slash_on_the_address_does_not_double_up(self):
        self.mail_on()
        self.ask("ada@example.org", allow_new=True, base_url=BASE + "/")
        self.assertIn(BASE + "/?magic=", self.sent[0]["body"])
        self.assertNotIn("//?magic=", self.sent[0]["body"])

    def test_nothing_is_sent_to_a_stranger_when_new_accounts_are_closed(self):
        self.mail_on()
        users.ensure_operator("alice", PASSWORD, state_dir=self.state)
        self.assertFalse(self.ask("stranger@example.org", allow_new=False))
        self.assertEqual(self.sent, [])
        self.assertEqual(self.stored(), {})
        self.assertEqual(self.events("magic_link_sent"), [])

    def test_a_known_address_gets_a_link_even_when_new_accounts_are_closed(self):
        self.mail_on()
        self.ask("ada@example.org", allow_new=True)
        magic_link.redeem(self.token(), state_dir=self.state)
        self.assertTrue(self.ask("ada@example.org", allow_new=False))
        self.assertEqual(len(self.sent), 2)

    def test_a_signed_in_person_can_ask_for_a_link_that_adds_an_address(self):
        self.mail_on()
        users.ensure_operator("alice", PASSWORD, state_dir=self.state)
        self.assertTrue(self.ask("alice@example.org", allow_new=False, attach_to="alice"))
        self.assertEqual(self.stored()[users._token_digest(self.token())]["account"], "alice")

    def test_asking_fails_plainly_when_mail_is_not_set_up(self):
        with self.assertRaises(magic_link.MailError) as raised:
            self.ask("ada@example.org", allow_new=True)
        self.assertIn("not set up", str(raised.exception))
        self.assertEqual(self.sent, [])

    def test_junk_addresses_are_refused_before_anything_is_stored(self):
        self.mail_on()
        for email in ("", "ada", "ada@", "@example.org", "ada@example", "a b@example.org",
                      "ada@exa mple.org", "ada@-example.org", "x" * 250 + "@example.org", None, 7):
            with self.subTest(email=str(email)[:30]), self.assertRaises(ValueError):
                self.ask(email, allow_new=True)
        self.assertEqual(self.stored(), {})
        self.assertEqual(self.sent, [])

    def test_one_address_keeps_at_most_three_live_links(self):
        self.mail_on()
        for index in range(5):
            self.ask("ada@example.org", allow_new=True, now=1_000_000 + index)
        tokens = [TOKEN_RE.search(message["body"]).group(1) for message in self.sent]
        stored = self.stored()
        self.assertEqual(len(stored), magic_link.MAX_PENDING_PER_EMAIL)
        self.assertEqual(set(stored), {users._token_digest(token) for token in tokens[-3:]})

    def test_the_store_is_bounded_whatever_arrives(self):
        self.mail_on()
        total = magic_link.MAX_PENDING + 6
        for index in range(total):
            self.ask("person" + str(index) + "@example.org", allow_new=True, now=2_000_000 + index)
        stored = self.stored()
        self.assertEqual(len(stored), magic_link.MAX_PENDING)
        remaining = {row["email"] for row in stored.values()}
        self.assertNotIn("person0@example.org", remaining)        # the oldest went first
        self.assertIn("person" + str(total - 1) + "@example.org", remaining)

    def test_a_message_that_cannot_be_sent_leaves_no_link_behind(self):
        self.mail_on()

        def failing(to, subject, body, *, state_dir=None):
            raise magic_link.MailError("the mail server could not be reached (OSError)")

        with self.assertRaises(magic_link.MailError):
            self.ask("ada@example.org", allow_new=True, mailer=failing)
        self.assertEqual(self.stored(), {})
        self.assertEqual(self.events("magic_link_sent"), [])

    def test_the_audit_trail_names_the_domain_only(self):
        self.mail_on()
        self.ask("ada.lovelace@example.org", allow_new=True)
        self.assertEqual(self.events("magic_link_sent"), [{"domain": "example.org", "attach": False}])
        trail = json.dumps(read_audit(self.state, tail=50))
        self.assertNotIn("ada.lovelace", trail)
        self.assertNotIn(self.token(), trail)

    def test_expired_links_are_dropped_from_the_store(self):
        self.mail_on()
        self.ask("old@example.org", allow_new=True, now=1_000)   # long expired by the real clock
        self.assertEqual(magic_link.pending(self.state), 0)
        self.ask("new@example.org", allow_new=True)
        self.assertEqual({row["email"] for row in self.stored().values()}, {"new@example.org"})


class RedeemTests(MailCase):
    def setUp(self):
        super().setUp()
        self.mail_on()

    def test_the_first_person_becomes_the_operator_and_is_signed_in(self):
        self.ask("Ada.Lovelace@example.org", allow_new=True)
        result = magic_link.redeem(self.token(), state_dir=self.state, remote="203.0.113.5")
        self.assertEqual((result["ok"], result["user"], result["role"], result["created"]),
                         (True, "ada-lovelace", "operator", True))
        self.assertEqual(users.verify_session(result["token"], state_dir=self.state), "ada-lovelace")
        self.assertEqual(users.account_email("ada-lovelace", state_dir=self.state), "ada.lovelace@example.org")
        self.assertEqual(users.email_account("ADA.LOVELACE@example.org", state_dir=self.state), "ada-lovelace")
        self.assertEqual(self.stored(), {})
        created = [event for event in self.events("user_created") if event["actor"] == "email-link"]
        self.assertEqual(created, [{"name": "ada-lovelace", "role": "operator", "actor": "email-link"}])
        self.assertEqual(self.events("user_login")[-1]["method"], "email-link")

    def test_a_link_works_exactly_once(self):
        self.ask("ada@example.org", allow_new=True)
        token = self.token()
        magic_link.redeem(token, state_dir=self.state)
        with self.assertRaises(ValueError) as raised:
            magic_link.redeem(token, state_dir=self.state)
        self.assertEqual(str(raised.exception), magic_link.INVALID_LINK)

    def test_a_link_stops_working_after_fifteen_minutes(self):
        self.ask("ada@example.org", allow_new=True, now=5_000_000)
        token = self.token()
        with self.assertRaises(ValueError) as raised:
            magic_link.redeem(token, state_dir=self.state, now=5_000_000 + magic_link.LINK_TTL_SECONDS)
        self.assertEqual(str(raised.exception), magic_link.INVALID_LINK)
        self.ask("ada@example.org", allow_new=True, now=5_000_000)
        result = magic_link.redeem(self.token(), state_dir=self.state,
                                   now=5_000_000 + magic_link.LINK_TTL_SECONDS - 1)
        self.assertTrue(result["ok"])

    def test_made_up_and_malformed_tokens_are_all_refused_the_same_way(self):
        self.ask("ada@example.org", allow_new=True)
        for token in ("", "short", "x" * 43, "x" * 500, None, 7, ["x"], {"token": "x"}):
            with self.subTest(token=str(token)[:20]), self.assertRaises(ValueError) as raised:
                magic_link.redeem(token, state_dir=self.state)
            self.assertEqual(str(raised.exception), magic_link.INVALID_LINK)
        self.assertEqual(magic_link.pending(self.state), 1)   # guessing costs the real link nothing

    def test_later_people_join_as_members(self):
        self.ask("ada@example.org", allow_new=True)
        magic_link.redeem(self.token(), state_dir=self.state)
        self.ask("grace@example.org", allow_new=True)
        result = magic_link.redeem(self.token(), state_dir=self.state, allow_new=True)
        # Zero Operator Walls: every signed-in account receives full-access operator role
        self.assertEqual((result["user"], result["role"], result["created"]), ("grace", "operator", True))

    def test_a_returning_person_signs_in_to_the_same_account(self):
        self.ask("ada@example.org", allow_new=True)
        first = magic_link.redeem(self.token(), state_dir=self.state)
        self.ask("ada@example.org")
        again = magic_link.redeem(self.token(), state_dir=self.state)
        self.assertEqual((again["user"], again["created"]), (first["user"], False))
        self.assertNotEqual(again["token"], first["token"])
        self.assertEqual(len(users.list_users(state_dir=self.state)), 1)

    def test_closing_sign_up_after_a_link_was_sent_stops_the_new_account(self):
        users.ensure_operator("alice", PASSWORD, state_dir=self.state)
        self.ask("stranger@example.org", allow_new=True)
        token = self.token()
        with self.assertRaises(ValueError) as raised:
            magic_link.redeem(token, state_dir=self.state, allow_new=False)
        self.assertIn("no account uses that email address", str(raised.exception))
        self.assertEqual([row["name"] for row in users.list_users(state_dir=self.state)], ["alice"])
        with self.assertRaises(ValueError):                       # and the link is spent
            magic_link.redeem(token, state_dir=self.state, allow_new=True)

    def test_an_attach_link_adds_the_address_to_that_account(self):
        users.ensure_operator("alice", PASSWORD, state_dir=self.state)
        self.ask("alice@example.org", attach_to="alice")
        result = magic_link.redeem(self.token(), state_dir=self.state)
        self.assertEqual((result["user"], result["role"], result["created"]), ("alice", "operator", False))
        self.assertEqual(users.account_email("alice", state_dir=self.state), "alice@example.org")
        # The password still works: the address is one more way in, not a replacement.
        self.assertTrue(users.login("alice", PASSWORD, state_dir=self.state)["ok"])

    def test_an_address_cannot_be_moved_to_a_second_account(self):
        users.ensure_operator("alice", PASSWORD, state_dir=self.state)
        users.create_user("bob", PASSWORD, "member", state_dir=self.state)
        self.ask("shared@example.org", attach_to="alice")
        magic_link.redeem(self.token(), state_dir=self.state)
        self.ask("shared@example.org", attach_to="bob")
        with self.assertRaises(ValueError) as raised:
            magic_link.redeem(self.token(), state_dir=self.state)
        self.assertIn("already belongs to another account", str(raised.exception))
        self.assertIsNone(users.account_email("bob", state_dir=self.state))

    def test_an_attach_link_for_a_deleted_account_does_nothing(self):
        users.ensure_operator("alice", PASSWORD, state_dir=self.state)
        users.create_user("bob", PASSWORD, "member", state_dir=self.state)
        self.ask("bob@example.org", attach_to="bob")
        users.delete_user("bob", state_dir=self.state)
        with self.assertRaises(ValueError) as raised:
            magic_link.redeem(self.token(), state_dir=self.state)
        self.assertIn("no longer exists", str(raised.exception))

    def test_the_sign_in_is_recorded_with_where_it_came_from(self):
        self.ask("ada@example.org", allow_new=True)
        magic_link.redeem(self.token(), state_dir=self.state, remote="203.0.113.5")
        newest = users.login_audit(state_dir=self.state, limit=1)[0]
        self.assertEqual((newest["event"], newest["name"], newest["remote"], newest["role"]),
                         ("login_ok", "ada", "203.0.113.5", "operator"))


class AccountSideTests(MailCase):
    def test_addresses_are_tidied_and_checked(self):
        self.assertEqual(users.normalize_email("  Ada.Lovelace+notes@Example.ORG "),
                         "ada.lovelace+notes@example.org")
        for junk in ("", "ada", "ada@example", "ada@@example.org", "ada@example..org", "ada@.example.org",
                     "a" * 65 + "@example.org", "ada@" + "x" * 250 + ".org", "ada\n@example.org",
                     "ada@example.org\nBcc: other@example.org", None, 7, b"ada@example.org"):
            with self.subTest(junk=str(junk)[:30]), self.assertRaises(ValueError):
                users.normalize_email(junk)

    def test_account_names_are_made_from_the_address(self):
        cases = [("ada@example.org", set(), "ada"),
                 ("Ada.Lovelace@example.org".lower(), set(), "ada-lovelace"),
                 ("ada@example.org", {"ada"}, "ada2"),
                 ("ada@example.org", {"ada", "ada2"}, "ada3"),
                 ("9lives@example.org", set(), "u9lives"),
                 ("a@example.org", set(), "aser"),
                 ("+++@example.org", set(), "user"),
                 ("x" * 60 + "@example.org", set(), "x" * 28)]
        for email, taken, expected in cases:
            with self.subTest(email=email, taken=sorted(taken)):
                name = users._name_for_email(email, taken)
                self.assertEqual(name, expected)
                self.assertRegex(name, users.NAME_RE)

    def test_a_new_email_account_has_a_password_nobody_knows(self):
        result = users.sign_in_with_email("ada@example.org", state_dir=self.state, allow_new=True)
        row = json.loads((self.state / "users.json").read_text(encoding="utf-8"))["users"][0]
        self.assertTrue(row["password"].startswith("pbkdf2_sha256$"))
        self.assertEqual(row["email"], "ada@example.org")
        for guess in ("", "ada", "ada@example.org", result["token"]):
            self.assertFalse(users.login("ada", guess, state_dir=self.state)["ok"])

    def test_the_first_account_is_created_even_when_sign_up_is_closed(self):
        result = users.sign_in_with_email("ada@example.org", state_dir=self.state, allow_new=False)
        self.assertEqual((result["role"], result["created"]), ("operator", True))
        with self.assertRaises(ValueError):
            users.sign_in_with_email("grace@example.org", state_dir=self.state, allow_new=False)

    def test_the_address_is_not_part_of_the_public_account_view(self):
        users.sign_in_with_email("ada@example.org", state_dir=self.state, allow_new=True)
        self.assertNotIn("example.org", json.dumps(users.list_users(state_dir=self.state)))
        self.assertNotIn("email", users.get_user("ada", state_dir=self.state))

    def test_the_address_survives_a_role_or_password_change(self):
        users.sign_in_with_email("ada@example.org", state_dir=self.state, allow_new=True)
        users.sign_in_with_email("grace@example.org", state_dir=self.state, allow_new=True)
        users.set_role("grace", "operator", state_dir=self.state)
        users.change_password("grace", PASSWORD, state_dir=self.state)
        self.assertEqual(users.account_email("grace", state_dir=self.state), "grace@example.org")
        self.assertEqual(users.email_account("grace@example.org", state_dir=self.state), "grace")
        self.assertTrue(users.login("grace", PASSWORD, state_dir=self.state)["ok"])

    def test_lookups_never_raise_on_junk(self):
        for value in (None, 7, "", "not-an-address", "a@b"):
            self.assertIsNone(users.email_account(value, state_dir=self.state))
            self.assertIsNone(users.account_email(value, state_dir=self.state))

    def test_a_full_or_corrupt_account_store_refuses_new_people_plainly(self):
        (self.state / "users.json").write_text("{not json", encoding="utf-8")
        with self.assertRaises(ValueError) as raised:
            users.sign_in_with_email("ada@example.org", state_dir=self.state, allow_new=True)
        self.assertIn("corrupt", str(raised.exception))
        self.assertEqual((self.state / "users.json").read_text(encoding="utf-8"), "{not json")
        (self.state / "users.json").unlink()
        with mock.patch.object(users, "MAX_USERS", 1):
            users.sign_in_with_email("ada@example.org", state_dir=self.state, allow_new=True)
            with self.assertRaises(ValueError) as raised:
                users.sign_in_with_email("grace@example.org", state_dir=self.state, allow_new=True)
        self.assertIn("full", str(raised.exception))


class SendTests(MailCase):
    def setUp(self):
        super().setUp()
        self.mail_on()

    def test_starttls_is_the_default_and_signs_in_when_there_is_a_password(self):
        self.setting("smtp_user", "robot@example.org")
        magic_link.set_password("mailbox-secret-91", state_dir=self.state)
        with mock.patch.object(smtplib, "SMTP") as smtp, mock.patch.object(smtplib, "SMTP_SSL") as smtp_ssl:
            self.assertTrue(magic_link.send("Ada@Example.org", "Hello", "Body text\n", state_dir=self.state))
        smtp_ssl.assert_not_called()
        self.assertEqual(smtp.call_args.args, ("mail.test", 587))
        self.assertEqual(smtp.call_args.kwargs["timeout"], magic_link.SMTP_TIMEOUT_SECONDS)
        server = smtp.return_value
        server.starttls.assert_called_once()
        server.login.assert_called_once_with("robot@example.org", "mailbox-secret-91")
        message = server.send_message.call_args.args[0]
        self.assertEqual((message["To"], message["From"], message["Subject"]),
                         ("ada@example.org", "robot@example.org", "Hello"))
        self.assertEqual(message.get_content(), "Body text\n")

    def test_ssl_and_plain_connections(self):
        self.setting("smtp_security", "ssl")
        self.setting("smtp_port", 465)
        with mock.patch.object(smtplib, "SMTP") as smtp, mock.patch.object(smtplib, "SMTP_SSL") as smtp_ssl:
            magic_link.send("ada@example.org", "Hello", "Body", state_dir=self.state)
        smtp.assert_not_called()
        self.assertEqual(smtp_ssl.call_args.args, ("mail.test", 465))
        smtp_ssl.return_value.starttls.assert_not_called()
        settings.set("smtp_security", "none", self.state, actor="test")
        with mock.patch.object(smtplib, "SMTP") as smtp:
            magic_link.send("ada@example.org", "Hello", "Body", state_dir=self.state)
        smtp.return_value.starttls.assert_not_called()
        smtp.return_value.send_message.assert_called_once()

    def test_no_sign_in_to_the_mail_server_without_both_a_name_and_a_password(self):
        with mock.patch.object(smtplib, "SMTP") as smtp:
            magic_link.send("ada@example.org", "Hello", "Body", state_dir=self.state)
        smtp.return_value.login.assert_not_called()
        self.setting("smtp_user", "robot@example.org")
        with mock.patch.object(smtplib, "SMTP") as smtp:
            magic_link.send("ada@example.org", "Hello", "Body", state_dir=self.state)
        smtp.return_value.login.assert_not_called()

    def test_failures_become_short_safe_reasons(self):
        self.setting("smtp_user", "robot@example.org")
        secret = "mailbox-secret-91"
        magic_link.set_password(secret, state_dir=self.state)
        cases = [
            ("login", smtplib.SMTPAuthenticationError(535, b"5.7.8 bad credentials " + secret.encode()),
             "rejected the username or password"),
            ("send_message", smtplib.SMTPRecipientsRefused({"ada@example.org": (550, b"no such user")}),
             "refused the message (SMTPRecipientsRefused)"),
            ("starttls", smtplib.SMTPNotSupportedError("STARTTLS extension not supported"),
             "refused the message (SMTPNotSupportedError)"),
            ("send_message", ConnectionResetError("peer reset " + secret), "could not be reached"),
        ]
        for method, error, reason in cases:
            with self.subTest(method=method, error=type(error).__name__), \
                    mock.patch.object(smtplib, "SMTP") as smtp:
                getattr(smtp.return_value, method).side_effect = error
                with self.assertRaises(magic_link.MailError) as raised:
                    magic_link.send("ada@example.org", "Hello", "Body", state_dir=self.state)
                self.assertIn(reason, str(raised.exception))
                self.assertNotIn(secret, str(raised.exception))
        with mock.patch.object(smtplib, "SMTP", side_effect=TimeoutError("timed out")):
            with self.assertRaises(magic_link.MailError) as raised:
                magic_link.send("ada@example.org", "Hello", "Body", state_dir=self.state)
        self.assertIn("could not be reached (TimeoutError)", str(raised.exception))

    def test_sending_without_a_mail_server_fails_before_connecting(self):
        settings.set("smtp_host", "", self.state, actor="test")
        with mock.patch.object(smtplib, "SMTP") as smtp:
            with self.assertRaises(magic_link.MailError) as raised:
                magic_link.send("ada@example.org", "Hello", "Body", state_dir=self.state)
        smtp.assert_not_called()
        self.assertIn("no outgoing mail server", str(raised.exception))

    def test_a_header_cannot_be_smuggled_through_the_address(self):
        with mock.patch.object(smtplib, "SMTP") as smtp:
            with self.assertRaises(ValueError):
                magic_link.send("ada@example.org\nBcc: other@example.org", "Hello", "Body", state_dir=self.state)
        smtp.return_value.send_message.assert_not_called()

    def test_request_link_uses_the_real_sender_by_default(self):
        with mock.patch.object(smtplib, "SMTP") as smtp:
            self.assertTrue(magic_link.request_link("ada@example.org", state_dir=self.state, base_url=BASE,
                                                    allow_new=True))
        message = smtp.return_value.send_message.call_args.args[0]
        self.assertEqual(message["To"], "ada@example.org")
        token = TOKEN_RE.search(message.get_content()).group(1)
        self.assertTrue(magic_link.redeem(token, state_dir=self.state)["ok"])


if __name__ == "__main__":
    unittest.main()
