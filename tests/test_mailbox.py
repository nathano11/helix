"""Mailbox and notes: per-instance inboxes, bounds, hostile degradation."""
import tempfile
import unittest

from qwen_learning import mailbox


class MailboxTests(unittest.TestCase):
    def test_send_read_round_trip_and_isolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            mailbox.send_message(tmp, "spark", "chat-7", "hello from local")
            mailbox.send_message(tmp, "spark", "chat-9", "for the other chat")
            inbox7 = mailbox.read_messages(tmp, to_instance="spark", to_chat="chat-7")
            self.assertEqual(len(inbox7), 1)
            self.assertEqual(inbox7[0]["text"], "hello from local")
            self.assertEqual(inbox7[0]["from_instance"], "local")
            all_spark = mailbox.read_messages(tmp, to_instance="spark")
            self.assertEqual(len(all_spark), 2)

    def test_mark_read_and_unread_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            sent = mailbox.send_message(tmp, "spark", "chat-7", "ping")["envelope"]
            self.assertEqual(len(mailbox.read_messages(tmp, to_instance="spark",
                                                       unread_only=True)), 1)
            self.assertEqual(mailbox.mark_read(tmp, sent["id"]), 1)
            self.assertEqual(len(mailbox.read_messages(tmp, to_instance="spark",
                                                       unread_only=True)), 0)
            self.assertEqual(len(mailbox.read_messages(tmp, to_instance="spark")), 1)

    def test_mail_caps_at_256(self):
        with tempfile.TemporaryDirectory() as tmp:
            for index in range(300):
                mailbox.send_message(tmp, "spark", "c", f"m{index}")
            self.assertEqual(len(mailbox.read_messages(tmp, to_instance="spark", limit=100)), 100)
            self.assertIn("m299", [m["text"] for m in mailbox.read_messages(tmp, to_instance="spark", limit=100)])

    def test_notes_pin_and_tags(self):
        with tempfile.TemporaryDirectory() as tmp:
            mailbox.leave_note(tmp, "the sieve likes band 140", tags=["siqs", "band"])
            mailbox.leave_note(tmp, "random thought")
            note = mailbox.leave_note(tmp, "important", tags=["pinned"])["note"]
            mailbox.pin_note(tmp, note["id"], True)
            tagged = mailbox.read_notes(tmp, tags=["siqs"])
            self.assertEqual(len(tagged), 1)
            pinned_first = mailbox.read_notes(tmp, limit=3)
            self.assertEqual(pinned_first[0]["text"], "important")

    def test_validation_and_hostile_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                mailbox.send_message(tmp, "BAD INSTANCE!", "c", "x")
            with self.assertRaises(ValueError):
                mailbox.send_message(tmp, "ok", "c", "<script>alert(1)</script>")
            with self.assertRaises(ValueError):
                mailbox.send_message(tmp, "ok", "c", "x" * 4001)
            # Hostile log lines degrade, never crash.
            with open(tmp + "/mailbox.jsonl", "w") as f:
                f.write("{not json}\n{\"to_instance\": 42}\n")
            self.assertEqual(mailbox.read_messages(tmp, to_instance="spark"), [])

    def test_ties_return_the_newest_messages_first(self):
        # "at" is whole-second resolution: under the limit, equal-second
        # messages must still come back newest-first (regression: a stable
        # ascending tie order dropped the newest 60 of 160 messages).
        with tempfile.TemporaryDirectory() as tmp:
            for index in range(160):
                mailbox.send_message(tmp, "spark", "c", f"m{index}")
            messages = mailbox.read_messages(tmp, to_instance="spark", limit=100)
            self.assertEqual(len(messages), 100)
            self.assertEqual(messages[0]["text"], "m159")
            self.assertEqual(messages[-1]["text"], "m60")

    def test_notes_ties_return_newest_first(self):
        with tempfile.TemporaryDirectory() as tmp:
            for index in range(160):
                mailbox.leave_note(tmp, f"n{index}")
            notes = mailbox.read_notes(tmp, limit=100)
            self.assertEqual(len(notes), 100)
            self.assertEqual(notes[0]["text"], "n159")
            self.assertEqual(notes[-1]["text"], "n60")

    def test_notes_cap(self):
        with tempfile.TemporaryDirectory() as tmp:
            for index in range(300):
                mailbox.leave_note(tmp, f"n{index}")
            notes = mailbox.read_notes(tmp, limit=100)
            self.assertEqual(len(notes), 100)


if __name__ == "__main__":
    unittest.main()
