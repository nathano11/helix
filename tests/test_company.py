"""Named raw instances, company-mode coordination, and the autonomy driver.

Covers: auto/explicit instance naming and the raw marker, registry
back-compat, the company configure/spawn/assign/tick/status bounds and
audit trail, flat-mode/settings precedence, corrupt tolerance, and the
settings-driven full/menu autonomy prompts and cycle semantics.
"""
import contextlib
import importlib.util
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

from qwen_learning import audit, company, instances, mailbox

ROOT = Path(__file__).resolve().parents[1]
AUTO_NAME_RE = re.compile(r"^[a-z]+-[a-z]+-\d{2}$")
COMPANY_SETTINGS = {"company_mode": True}
AUTONOMY_VALUES = {"autonomy_mode": "full", "autonomy_cycles": 0,
                   "autonomy_sleep": 180}


def _load_night():
    path = ROOT / "scripts" / "night_autonomy.py"
    spec = importlib.util.spec_from_file_location("night_autonomy_under_test", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["night_autonomy_under_test"] = module
    spec.loader.exec_module(module)
    return module


night = _load_night()


@contextlib.contextmanager
def settings_stub(enabled_map=None, values=None):
    """A fake qwen_learning.settings with the same lazy API (enabled/get/
    apply_to_environ) so the settings path is exercised deterministically
    whether or not the real registry module already exists."""
    module = types.ModuleType("qwen_learning.settings")
    enabled_values = dict(enabled_map or {})
    setting_values = dict(values or {})
    module.enabled = lambda name, state_dir=None: bool(enabled_values.get(name, False))
    module.get = lambda name, state_dir=None: setting_values.get(name)
    module.apply_to_environ = lambda state_dir=None: None
    with mock.patch.dict(sys.modules, {"qwen_learning.settings": module}):
        yield module


@contextlib.contextmanager
def no_settings():
    """Simulate a missing settings module (ImportError) for env fallbacks."""
    with mock.patch.dict(sys.modules, {"qwen_learning.settings": None}):
        yield


class TemporaryInstances(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.instances_root = self.root / "instances"
        self._env = mock.patch.dict(os.environ, {
            "HELIX_INSTANCES_ROOT": str(self.instances_root)})
        self._env.start()

    def tearDown(self):
        self._env.stop()
        self._tmp.cleanup()


class InstanceNamingTests(TemporaryInstances):
    def test_auto_names_are_readable_unique_and_raw(self):
        entries = [instances.create_instance() for _ in range(12)]
        names = [entry["name"] for entry in entries]
        self.assertEqual(len(set(names)), 12)
        for entry in entries:
            self.assertRegex(entry["name"], AUTO_NAME_RE)
            self.assertTrue(entry["raw"])
            self.assertEqual(entry["created_by"], "operator")
            self.assertIsNone(entry["parent"])
            self.assertIsNone(entry["tier"])
            self.assertTrue(entry["state_dir"].endswith("-state"))
        self.assertEqual(len(instances.list_instances()), 12)

    def test_explicit_name_metadata_and_validation(self):
        entry = instances.create_instance(
            "mason", folder_scopes=["~/docs"], access_mode="full",
            parent="helix", tier=1, raw=False, created_by="agent:company")
        self.assertEqual(entry["name"], "mason")
        self.assertEqual(entry["raw"], False)
        self.assertEqual(entry["parent"], "helix")
        self.assertEqual(entry["tier"], 1)
        self.assertEqual(entry["created_by"], "agent:company")
        self.assertEqual(instances.get_instance("mason")["tier"], 1)
        # Unchanged policy semantics.
        self.assertEqual(instances.verdict(entry, Path.home() / "docs" / "x"),
                         "blocked")
        for bad in ("UPPER", "helix", "x", "a" * 40):
            with self.assertRaises(ValueError):
                instances.create_instance(bad)
        with self.assertRaises(ValueError):
            instances.create_instance("mason")  # duplicate
        with self.assertRaises(ValueError):
            instances.create_instance("other", raw="yes")
        with self.assertRaises(ValueError):
            instances.create_instance("other", tier=1.5)
        with self.assertRaises(ValueError):
            instances.create_instance("other", tier=99)
        with self.assertRaises(ValueError):
            instances.create_instance("other", parent="BAD PARENT")
        with self.assertRaises(ValueError):
            instances.create_instance("other", created_by="")
        with self.assertRaises(ValueError):
            instances.create_instance("other", access_mode="sometimes")

    def test_name_suggestion_is_unique_for_names_and_entries(self):
        taken = [f"amber-fox-{number:02d}" for number in range(1, 8)]
        suggestion = instances.name_suggestion(taken)
        self.assertRegex(suggestion, AUTO_NAME_RE)
        self.assertNotIn(suggestion, taken)
        self.assertRegex(instances.name_suggestion(
            [{"name": "quiet-otter-01"}]), AUTO_NAME_RE)
        instances.create_instance("mason")
        self.assertNotEqual(instances.name_suggestion(), "mason")

    def test_back_compat_registry_entries(self):
        self.instances_root.mkdir(parents=True)
        legacy = {"version": 1, "instances": [
            {"name": "legacy", "state_dir": str(self.instances_root / "legacy-state"),
             "folder_scopes": [], "access_mode": "ask", "created_at": 123}]}
        (self.instances_root / "instances.json").write_text(
            json.dumps(legacy), encoding="utf-8")
        listed = instances.list_instances()
        self.assertEqual([item["name"] for item in listed], ["legacy"])
        self.assertNotIn("raw", listed[0])            # readers tolerate missing keys
        self.assertFalse(listed[0].get("raw", False))
        self.assertEqual(instances.get_instance("legacy")["access_mode"], "ask")
        fresh = instances.create_instance()
        self.assertTrue(fresh["raw"])
        self.assertEqual(len(instances.list_instances()), 2)

    def test_builtin_helix_synthesis_unchanged(self):
        entry = instances.get_instance("helix", default_state_dir="/boot/state")
        self.assertTrue(entry.get("builtin"))
        self.assertEqual(entry["state_dir"], "/boot/state")
        with self.assertRaises(ValueError):
            instances.delete_instance("helix")


class CompanyTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.state = self.root / "state"
        self.state.mkdir()
        self.instances_root = self.root / "instances"
        self._env = mock.patch.dict(os.environ, {
            "HELIX_INSTANCES_ROOT": str(self.instances_root)})
        self._env.start()
        self._settings = settings_stub(COMPANY_SETTINGS, AUTONOMY_VALUES)
        self._settings.__enter__()

    def tearDown(self):
        self._settings.__exit__(None, None, None)
        self._env.stop()
        self._tmp.cleanup()

    def _configured(self, tiers=1, fanout=1):
        return company.configure(self.state, tiers=tiers, fanout=fanout,
                                 actor="test")

    def _audit_events(self):
        return [entry["event"] for entry in audit.read_audit(self.state, tail=100)]

    def _state_payload(self):
        return json.loads((self.state / "company.json").read_text(encoding="utf-8"))

    def test_default_state_is_a_company_with_the_builtin_boss(self):
        self.assertEqual(company.mode(self.state), "company")
        status = company.status(self.state)
        self.assertEqual(status["mode"], "company")
        self.assertEqual(status["boss"], "helix")
        self.assertEqual(status["member_count"], 1)
        self.assertEqual(status["members"][0]["role"], "boss")
        self.assertEqual(status["members"][0]["tier"], 0)
        self.assertFalse(status["configured"])
        self.assertFalse((self.state / "company.json").exists())

    def test_settings_switch_forces_flat_and_precedence(self):
        with settings_stub({"company_mode": False}):
            self.assertEqual(company.mode(self.state), "flat")
            reported = company.set_mode(self.state, "company", actor="operator")
            self.assertEqual(reported["mode"], "company")
            self.assertEqual(reported["effective_mode"], "flat")
            self.assertEqual(company.mode(self.state), "flat")
        # The switch is back on: the persisted company mode governs again.
        self.assertEqual(company.mode(self.state), "company")
        self.assertIn("company_mode_changed", self._audit_events())

    def test_set_mode_persists_and_audits(self):
        self.assertEqual(company.set_mode(self.state, "flat")["effective_mode"], "flat")
        status = company.status(self.state)
        self.assertEqual(status["mode"], "flat")
        self.assertEqual(status["stored_mode"], "flat")
        self.assertEqual(self._state_payload()["mode"], "flat")
        company.set_mode(self.state, "company", actor="agent")
        self.assertEqual(company.mode(self.state), "company")
        for bad in ("peer", "", None):
            with self.assertRaises(ValueError):
                company.set_mode(self.state, bad)
        with self.assertRaises(ValueError):
            company.set_mode(self.state, "flat", actor="")
        events = [entry for entry in audit.read_audit(self.state, tail=20)
                  if entry["event"] == "company_mode_changed"]
        self.assertEqual(len(events), 2)
        self.assertEqual(events[0]["detail"]["actor"], "operator")
        self.assertEqual(events[-1]["detail"]["actor"], "agent")

    def test_configure_builds_a_bounded_hierarchy(self):
        result = company.configure(self.state, tiers=2, fanout=2, actor="operator")
        members = result["members"]
        self.assertEqual(len(members), 7)       # boss + 2 leads + 4 workers
        self.assertFalse(result["truncated"])
        self.assertEqual(members[0]["role"], "boss")
        self.assertEqual(members[0]["tier"], 0)
        names = {member["instance"] for member in members}
        roles = [member["role"] for member in members[1:]]
        self.assertEqual(roles.count("lead"), 2)
        self.assertEqual(roles.count("worker"), 4)
        for member in members[1:]:
            self.assertIn(member["parent"], names)
            parent = next(m for m in members if m["instance"] == member["parent"])
            self.assertLess(parent["tier"], member["tier"])
            self.assertTrue(member["raw"])
        registry = {entry["name"]: entry for entry in instances.list_instances()}
        self.assertEqual(set(result["created"]), set(registry))
        member_tiers = {member["instance"]: member["tier"] for member in members}
        for created in result["created"]:
            self.assertTrue(registry[created]["raw"])
            self.assertEqual(registry[created]["created_by"], "operator")
            self.assertEqual(registry[created]["tier"], member_tiers[created])
        status = company.status(self.state)
        self.assertEqual(status["depth"], 2)
        self.assertEqual(status["member_count"], 7)
        self.assertTrue(status["configured"])
        self.assertIn("company_configured", self._audit_events())
        # Every member resolves to its own state directory.
        self.assertEqual(len({member["state_dir"] for member in status["members"]}), 7)

    def test_configure_bounds_and_honest_truncation(self):
        result = company.configure(self.state, tiers=3, fanout=4, actor="operator")
        self.assertLessEqual(len(result["members"]), company.MAX_MEMBERS)
        self.assertTrue(result["truncated"])
        for bad in ({"tiers": 0}, {"tiers": 4}, {"fanout": 0}, {"fanout": 5},
                    {"tiers": "2"}, {"fanout": 2.5}):
            with self.assertRaises(ValueError):
                company.configure(self.state, **bad)
        with self.assertRaises(ValueError):
            company.configure(self.state, boss="never-registered")
        with self.assertRaises(ValueError):
            company.configure(self.state, actor="")

    def test_spawn_worker_raw_named_and_capped(self):
        first = company.spawn_worker(self.state, actor="agent")
        self.assertTrue(first["instance"]["raw"])
        self.assertEqual(first["member"]["tier"], 1)
        self.assertEqual(first["member"]["parent"], "helix")
        self.assertEqual(first["member"]["role"], "worker")
        self.assertRegex(first["instance"]["name"], AUTO_NAME_RE)
        self.assertIn("company_member_added", self._audit_events())
        named = company.spawn_worker(self.state, name="night-owl-01")
        self.assertEqual(named["instance"]["name"], "night-owl-01")
        with self.assertRaises(ValueError):
            company.spawn_worker(self.state, name="night-owl-01")
        with self.assertRaises(ValueError):
            company.spawn_worker(self.state, parent="not-a-member")
        with self.assertRaises(ValueError):
            company.spawn_worker(self.state, tier=0)
        with self.assertRaises(ValueError):
            company.spawn_worker(self.state, tier=9)
        with self.assertRaises(ValueError):
            company.spawn_worker(self.state, actor="")
        # Fill to the eight-member cap, then refuse honestly.
        while len(company.status(self.state)["members"]) < company.MAX_MEMBERS:
            company.spawn_worker(self.state)
        self.assertEqual(len(company.status(self.state)["members"]),
                         company.MAX_MEMBERS)
        with self.assertRaises(ValueError):
            company.spawn_worker(self.state)

    def test_assign_delivers_and_tick_tracks_completion(self):
        configured = self._configured(tiers=1, fanout=1)
        worker = next(member["instance"] for member in configured["members"]
                      if member["role"] == "worker")
        assignment = company.assign(self.state, to=worker,
                                    task="factor 10403 and report the verified receipt",
                                    actor="agent")
        self.assertEqual(assignment["status"], "assigned")
        self.assertEqual(assignment["from"], "helix")
        self.assertEqual(assignment["to"], worker)
        inbox = Path(assignment["inbox"])
        inboxed = mailbox.read_messages(inbox, to_instance=worker, limit=5)
        self.assertEqual([item["text"] for item in inboxed], [assignment["task"]])
        self.assertIn("company_task_assigned", self._audit_events())
        progress = company.tick(self.state)
        self.assertEqual(progress["delivered"], 1)
        self.assertEqual(progress["completed"], 0)
        self.assertTrue(progress["ok"])
        mailbox.send_message(inbox, to_instance=assignment["from"], to_chat="main",
                             text=f"[{assignment['id']}] done: verified 101 * 103")
        progress = company.tick(self.state)
        self.assertEqual(progress["completed"], 1)
        self.assertEqual(progress["updated"], 1)
        self.assertIn("company_assignment_completed", self._audit_events())
        stored = self._state_payload()["assignments"][0]
        self.assertEqual(stored["status"], "completed")
        self.assertIn("verified", stored["reply"])
        self.assertEqual(company.tick(self.state)["updated"], 0)

    def test_assign_bounds_and_unknown_members(self):
        configured = self._configured(tiers=1, fanout=1)
        worker = next(member["instance"] for member in configured["members"]
                      if member["role"] == "worker")
        company.assign(self.state, to=worker, task="probe memory")
        with self.assertRaises(ValueError):
            company.assign(self.state, to="ghost-01", task="x")
        with self.assertRaises(ValueError):
            company.assign(self.state, to=worker, task="")
        with self.assertRaises(ValueError):
            company.assign(self.state, to=worker, task="x" * 501)
        with self.assertRaises(ValueError):
            company.assign(self.state, to=worker, task="x", actor="")
        with self.assertRaises(ValueError):
            company.assign(self.state, to=worker, task="x", from_instance="ghost-01")

    def test_assignments_are_capped(self):
        configured = self._configured(tiers=1, fanout=1)
        worker = next(member["instance"] for member in configured["members"]
                      if member["role"] == "worker")
        for index in range(company.MAX_ASSIGNMENTS + 6):
            company.assign(self.state, to=worker, task=f"bounded task {index}")
        stored = self._state_payload()["assignments"]
        self.assertEqual(len(stored), company.MAX_ASSIGNMENTS)
        self.assertEqual(stored[-1]["task"],
                         f"bounded task {company.MAX_ASSIGNMENTS + 5}")
        self.assertLessEqual(len(json.dumps(stored)), 200000)

    def test_corrupt_state_is_tolerated_and_configure_repairs(self):
        (self.state / "company.json").write_text("{not json", encoding="utf-8")
        status = company.status(self.state)
        self.assertTrue(status["corrupt"])
        self.assertTrue(status["ok"])
        self.assertEqual(status["mode"], "company")
        progress = company.tick(self.state)
        self.assertTrue(progress["corrupt"])
        self.assertTrue(progress["ok"])
        with self.assertRaises(ValueError):
            company.spawn_worker(self.state)
        repaired = company.configure(self.state, tiers=1, fanout=1, actor="operator")
        self.assertEqual(len(repaired["members"]), 2)
        self.assertFalse(company.status(self.state)["corrupt"])

    def test_status_is_read_only_and_json_safe(self):
        before = company.status(self.state)
        self.assertFalse((self.state / "company.json").exists())
        json.dumps(before)  # JSON-safe
        self.assertEqual(before["members"][0]["state_dir"], str(self.state))
        configured = self._configured(tiers=2, fanout=2)
        stamp = (self.state / "company.json").stat().st_mtime_ns
        status = company.status(self.state)
        self.assertEqual(status["member_count"], len(configured["members"]))
        json.dumps(status)
        for member in status["members"]:
            self.assertIn("state_dir", member)
            self.assertIn("raw", member)
        self.assertEqual((self.state / "company.json").stat().st_mtime_ns, stamp)

    def test_flat_mode_is_peers_without_a_boss_contract(self):
        self.assertEqual(company.set_mode(self.state, "flat")["effective_mode"],
                         "flat")
        status = company.status(self.state)
        self.assertEqual(status["mode"], "flat")
        with settings_stub({"company_mode": False}):
            self.assertEqual(company.mode(self.state), "flat")

    # -- worker surface: claim -> evidence -> completion -------------------
    def _worker(self, tiers=1, fanout=1):
        configured = self._configured(tiers=tiers, fanout=fanout)
        workers = [member["instance"] for member in configured["members"]
                   if member["role"] == "worker"]
        return workers

    def _reply(self, assignment_id, text=None):
        text = text if text is not None else (
            "[" + assignment_id + "] done: verified by the test")
        mailbox.send_message(self.state, "helix", "main", text)
        return text

    def test_claim_work_marks_claimed_and_read_oldest_first(self):
        worker = self._worker()[0]
        first = company.assign(self.state, to=worker, task="first task")
        second = company.assign(self.state, to=worker, task="second task")
        claimed = company.claim_work(self.state, worker, limit=2)
        self.assertEqual([item["id"] for item in claimed],
                         [first["id"], second["id"]])
        stored = self._state_payload()["assignments"]
        self.assertEqual([item["status"] for item in stored],
                         ["claimed", "claimed"])
        for item in stored:
            self.assertIs(type(item.get("claimed_at")), int)
        # The claim marked the assignment messages read, and a second claim
        # finds nothing pending.
        unread = mailbox.read_messages(Path(first["inbox"]),
                                       to_instance=worker, unread_only=True,
                                       limit=10)
        self.assertEqual(unread, [])
        self.assertEqual(company.claim_work(self.state, worker), [])
        self.assertIn("company_assignment_claimed", self._audit_events())
        # Default limit=1 claims exactly one.
        third = company.assign(self.state, to=worker, task="third task")
        only = company.claim_work(self.state, worker)
        self.assertEqual([item["id"] for item in only], [third["id"]])
        # tick treats a claimed assignment as delivered, not completed.
        progress = company.tick(self.state)
        self.assertEqual(progress["completed"], 0)
        self.assertEqual(progress["delivered"], 3)

    def test_claim_work_bounds_unknown_members_and_corrupt_state(self):
        worker = self._worker()[0]
        company.assign(self.state, to=worker, task="bounded")
        self.assertEqual(len(company.claim_work(self.state, worker,
                                                limit=company.MAX_CLAIM_BATCH)), 1)
        for bad in (0, -1, 65, "1", 1.5, True):
            with self.subTest(limit=bad):
                with self.assertRaises(ValueError):
                    company.claim_work(self.state, worker, limit=bad)
        with self.assertRaises(ValueError):
            company.claim_work(self.state, "ghost-01")
        with self.assertRaises(ValueError):
            company.claim_work(self.state, "BAD NAME!")
        (self.state / "company.json").write_text("{broken", encoding="utf-8")
        with self.assertRaises(ValueError):
            company.claim_work(self.state, worker)

    def test_claim_work_tolerates_a_missing_inbox(self):
        worker = self._worker()[0]
        assignment = company.assign(self.state, to=worker, task="inbox gone")
        shutil.rmtree(Path(assignment["inbox"]))
        claimed = company.claim_work(self.state, worker)
        self.assertEqual([item["id"] for item in claimed], [assignment["id"]])
        self.assertEqual(self._state_payload()["assignments"][0]["status"],
                         "claimed")

    def test_complete_assignment_requires_tagged_mailbox_evidence(self):
        worker = self._worker()[0]
        assignment = company.assign(self.state, to=worker, task="prove it")
        company.claim_work(self.state, worker)
        tag = "[" + assignment["id"] + "]"
        # No evidence at all -> honest refusal, nothing changes.
        with self.assertRaises(ValueError) as raised:
            company.complete_assignment(self.state, assignment["id"], worker,
                                        summary="done")
        self.assertIn("no mailbox evidence", str(raised.exception))
        # An untagged reply and a differently-tagged reply are not evidence.
        self._reply(assignment["id"], "done: no tag anywhere")
        self._reply(assignment["id"], "[" + "0" * 16 + "] done: wrong id")
        with self.assertRaises(ValueError):
            company.complete_assignment(self.state, assignment["id"], worker,
                                        summary="done")
        self.assertEqual(self._state_payload()["assignments"][0]["status"],
                         "claimed")
        # The tagged reply completes it, stores bounded evidence, audits.
        reply = self._reply(assignment["id"])
        result = company.complete_assignment(self.state, assignment["id"],
                                             worker, summary="verified 101*103")
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["summary"], "verified 101*103")
        self.assertIn("completed_at", result)
        self.assertIsNotNone(result["evidence_message_id"])
        self.assertEqual(result["reply"], reply[:company.MAX_REPLY_CHARS])
        stored = self._state_payload()["assignments"][0]
        self.assertEqual(stored["status"], "completed")
        self.assertEqual(stored["reply"], reply[:company.MAX_REPLY_CHARS])
        self.assertIn("company_assignment_completed", self._audit_events())
        # Completing twice is refused honestly.
        with self.assertRaises(ValueError):
            company.complete_assignment(self.state, assignment["id"], worker,
                                        summary="again")
        self.assertEqual(company.tick(self.state)["updated"], 0)

    def test_complete_assignment_validates_owner_id_status_and_summary(self):
        workers = self._worker(fanout=2)
        first, second = workers[0], workers[1]
        assignment = company.assign(self.state, to=first, task="owned work")
        company.claim_work(self.state, first)
        self._reply(assignment["id"])
        for bad in ({"assignment_id": "nope-nope", "instance": first,
                     "summary": "x"},
                    {"assignment_id": assignment["id"], "instance": second,
                     "summary": "x"},
                    {"assignment_id": assignment["id"], "instance": first,
                     "summary": ""},
                    {"assignment_id": assignment["id"], "instance": first,
                     "summary": "x" * (company.MAX_WORK_SUMMARY + 1)},
                    {"assignment_id": 42, "instance": first, "summary": "x"}):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    company.complete_assignment(self.state, **bad)
        with self.assertRaises(ValueError):
            company.complete_assignment(self.state, assignment["id"], first,
                                        summary="x", actor="")
        # An assigned-but-not-yet-claimed assignment may complete with the
        # same evidence (the tick-observed path).
        other = company.assign(self.state, to=first, task="tick path")
        self._reply(other["id"])
        result = company.complete_assignment(self.state, other["id"], first,
                                             summary="done via tick path")
        self.assertEqual(result["status"], "completed")
        (self.state / "company.json").write_text("{broken", encoding="utf-8")
        with self.assertRaises(ValueError):
            company.complete_assignment(self.state, "any", first, summary="x")

    def test_release_claim_makes_work_retryable(self):
        worker = self._worker()[0]
        assignment = company.assign(self.state, to=worker, task="retry me")
        company.claim_work(self.state, worker)
        released = company.release_claim(self.state, assignment["id"], worker,
                                         actor="test")
        self.assertEqual(released["status"], "assigned")
        self.assertNotIn("claimed_at",
                         self._state_payload()["assignments"][0])
        self.assertIn("company_assignment_released", self._audit_events())
        # The released assignment is claimable again.
        reclaimed = company.claim_work(self.state, worker)
        self.assertEqual([item["id"] for item in reclaimed],
                         [assignment["id"]])
        # Only the owning member, and only a claimed assignment, can release.
        with self.assertRaises(ValueError):
            company.release_claim(self.state, assignment["id"], "ghost-01")
        fresh = company.assign(self.state, to=worker, task="never claimed")
        with self.assertRaises(ValueError):
            company.release_claim(self.state, fresh["id"], worker)
        with self.assertRaises(ValueError):
            company.release_claim(self.state, "nope", worker)

    def test_worker_status_and_members_are_read_only_and_tolerant(self):
        empty = company.worker_status(self.state)
        self.assertTrue(empty["ok"])
        self.assertEqual(empty["worker_count"], 0)
        json.dumps(empty, allow_nan=False)
        workers = self._worker(fanout=2)
        assignment = company.assign(self.state, to=workers[0], task="status probe")
        company.claim_work(self.state, workers[0])
        stamp = (self.state / "company.json").stat().st_mtime_ns
        status = company.worker_status(self.state, workers[0])
        self.assertTrue(status["ok"])
        self.assertTrue(status["member"])
        self.assertEqual(status["worker_count"], 1)
        snapshot = status["workers"][0]
        self.assertEqual(snapshot["instance"], workers[0])
        self.assertEqual(snapshot["role"], "worker")
        self.assertEqual(snapshot["assignments"]["claimed"], 1)
        self.assertEqual(snapshot["pending"], 1)
        self.assertEqual(snapshot["pending_assignments"][0]["id"],
                         assignment["id"])
        self.assertEqual(snapshot["unit"],
                         company.worker_unit(workers[0]))
        self.assertTrue(snapshot["instance_exists"])
        json.dumps(status, allow_nan=False)
        self.assertEqual((self.state / "company.json").stat().st_mtime_ns,
                         stamp)
        everyone = company.worker_status(self.state)
        self.assertEqual(everyone["worker_count"], 2)
        self.assertEqual(everyone["assignments"]["claimed"], 1)
        ghost = company.worker_status(self.state, "ghost-01")
        self.assertFalse(ghost["member"])
        self.assertTrue(ghost["ok"])
        members = company.worker_members(self.state)
        self.assertEqual([item["instance"] for item in members], workers)
        for item in members:
            self.assertEqual(item["role"], "worker")
            self.assertTrue(item["instance_exists"])
            self.assertTrue(item["state_dir"])
        units = company.desired_worker_units(self.state)
        self.assertEqual(units, sorted(company.worker_unit(name)
                                       for name in workers))
        # Corrupt state degrades to honest empty read-only reports.
        (self.state / "company.json").write_text("{broken", encoding="utf-8")
        corrupt = company.worker_status(self.state)
        self.assertTrue(corrupt["corrupt"])
        self.assertTrue(corrupt["ok"])
        self.assertEqual(corrupt["workers"], [])
        self.assertEqual(company.worker_members(self.state), [])
        self.assertEqual(company.desired_worker_units(self.state), [])

    def test_desired_worker_units_refuse_hostile_roster_names(self):
        worker = self._worker()[0]
        payload = self._state_payload()
        payload["members"].append({"instance": "../../etc/passwd", "tier": 1,
                                   "parent": "helix", "role": "worker",
                                   "created_at": 1, "raw": True})
        (self.state / "company.json").write_text(json.dumps(payload),
                                                 encoding="utf-8")
        units = company.desired_worker_units(self.state)
        self.assertEqual(units, [company.worker_unit(worker)])
        members = company.worker_members(self.state)
        self.assertEqual(len(members), 2)  # the read view is not a sanitizer
        self.assertEqual(company.worker_status(self.state)["worker_count"], 2)


class RealSettingsIntegrationTests(unittest.TestCase):
    """The real registry module (when present) drives company mode and the
    autonomy switches through the same lazy API the modules use."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.state = self.root / "state"
        self.state.mkdir()
        self._env = mock.patch.dict(os.environ, {
            "HELIX_INSTANCES_ROOT": str(self.root / "instances")})
        self._env.start()
        try:
            from qwen_learning import settings as real_settings
        except (ImportError, SyntaxError):
            self._env.stop()
            self._tmp.cleanup()
            self.skipTest("qwen_learning.settings is not installed or mid-edit")
        self.real_settings = real_settings

    def tearDown(self):
        self._env.stop()
        self._tmp.cleanup()

    def test_registry_toggle_controls_company_mode(self):
        before = company.mode(self.state)
        self.real_settings.set("company_mode", False, self.state, actor="test")
        try:
            self.assertEqual(company.mode(self.state), "flat")
            self.assertFalse(company.status(self.state)["settings_company_mode"])
        finally:
            self.real_settings.reset("company_mode", self.state, actor="test")
        self.assertEqual(company.mode(self.state), before)

    def test_registry_controls_autonomy_switches(self):
        self.real_settings.set("autonomy_enabled", False, self.state, actor="test")
        self.real_settings.set("autonomy_sleep", 25, self.state, actor="test")
        self.real_settings.set("autonomy_mode", "menu", self.state, actor="test")
        try:
            snapshot = night.settings_snapshot(self.state)
        finally:
            for name in ("autonomy_enabled", "autonomy_sleep", "autonomy_mode"):
                self.real_settings.reset(name, self.state, actor="test")
        self.assertFalse(snapshot["enabled"])
        self.assertEqual(snapshot["sleep"], 25)
        self.assertEqual(snapshot["mode"], "menu")


class AutonomyTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.state = self.root / "state"
        self.state.mkdir()
        self._env = mock.patch.dict(os.environ, {
            "HELIX_INSTANCES_ROOT": str(self.root / "instances")})
        self._env.start()

    def tearDown(self):
        self._env.stop()
        self._tmp.cleanup()

    def _log_lines(self):
        path = self.state / "night-autonomy.jsonl"
        if not path.is_file():
            return []
        return [json.loads(line) for line in
                path.read_text(encoding="utf-8").splitlines() if line.strip()]

    def test_full_prompt_is_self_directed_and_never_fabricates(self):
        prompt = night.build_prompt(1, mode="full", company_mode=False)
        lowered = prompt.lower()
        for phrase in ("decide the most useful next action",
                       "call the tools you need",
                       "keep working autonomously",
                       "do not ask the human",
                       "never fabricate"):
            self.assertIn(phrase, lowered)
        for capability in ("goals", "memory", "search", "factorization band",
                           "self-tuning", "grading", "quantum", "company/instances",
                           "skills", "extensions", "docs"):
            self.assertIn(capability, lowered)
        self.assertNotIn("boss of a small distributed hierarchy", lowered)

    def test_menu_mode_rotates_old_bounded_tasks(self):
        first = night.build_prompt(1, mode="menu")
        second = night.build_prompt(2, mode="menu")
        self.assertIn("Night optimization cycle 1", first)
        self.assertIn("Call the relevant harness tool FIRST", first)
        self.assertNotEqual(first, second)
        self.assertIn(night.MENU[0], first)
        # The menu fallback keeps the old bounded-task style; only full mode
        # carries the self-directed directive.
        self.assertNotIn("decide the most useful next action", first.lower())
        self.assertIn("decide the most useful next action",
                      night.build_prompt(1, mode="full").lower())

    def test_company_contract_appears_only_when_company_mode_is_on(self):
        for mode in ("full", "menu"):
            without = night.build_prompt(3, mode=mode, company_mode=False)
            with_company = night.build_prompt(3, mode=mode, company_mode=True)
            self.assertNotIn("boss of a small distributed hierarchy",
                             without.lower())
            lowered = with_company.lower()
            self.assertIn("boss of a small distributed hierarchy", lowered)
            self.assertIn("instance/company harness tools", lowered)
            self.assertIn("workers are named raw instances", lowered)

    def test_settings_snapshot_reads_switches_and_clamps(self):
        with settings_stub({"autonomy_enabled": True, "company_mode": True},
                           {"autonomy_mode": "MENU", "autonomy_cycles": 5,
                            "autonomy_sleep": 2}):
            snapshot = night.settings_snapshot(self.state)
        self.assertTrue(snapshot["enabled"])
        self.assertEqual(snapshot["mode"], "menu")
        self.assertEqual(snapshot["cycles"], 5)
        self.assertEqual(snapshot["sleep"], 10)   # clamped minimum
        self.assertTrue(snapshot["company_mode"])
        with settings_stub({"autonomy_enabled": False, "company_mode": False},
                           {"autonomy_mode": "nonsense", "autonomy_cycles": 0,
                            "autonomy_sleep": 99999}):
            snapshot = night.settings_snapshot(self.state)
        self.assertFalse(snapshot["enabled"])
        self.assertEqual(snapshot["mode"], "full")   # invalid falls back honestly
        self.assertEqual(snapshot["cycles"], 0)      # 0 = unlimited
        self.assertEqual(snapshot["sleep"], night.MAX_SLEEP)  # clamped maximum
        self.assertFalse(snapshot["company_mode"])

    def test_settings_import_falls_back_to_environment(self):
        env = {"HELIX_AUTONOMY_ENABLED": "off", "HELIX_AUTONOMY_MODE": "menu",
               "HELIX_AUTONOMY_CYCLES": "3", "HELIX_AUTONOMY_SLEEP": "5",
               "HELIX_COMPANY_MODE": "off"}
        with mock.patch.dict(os.environ, env), no_settings():
            snapshot = night.settings_snapshot(self.state)
        self.assertFalse(snapshot["enabled"])
        self.assertEqual(snapshot["mode"], "menu")
        self.assertEqual(snapshot["cycles"], 3)
        self.assertEqual(snapshot["sleep"], 10)
        self.assertFalse(snapshot["company_mode"])

    def test_run_pauses_without_model_calls_when_disabled(self):
        work = mock.Mock()
        work.run_auto.side_effect = AssertionError("no model calls while paused")
        sleeps = []
        with settings_stub({"autonomy_enabled": False},
                           {"autonomy_mode": "full", "autonomy_cycles": 0,
                            "autonomy_sleep": 180}):
            with mock.patch.object(night, "_make_work", return_value=work), \
                    mock.patch.object(night, "_sleep", side_effect=sleeps.append):
                night.run(self.state, "http://127.0.0.1:1", "m", cycles=2)
        lines = self._log_lines()
        self.assertEqual(len(lines), 2)
        for line in lines:
            self.assertTrue(line["paused"])
            self.assertEqual(line["status"], "paused")
        self.assertEqual(sleeps, [night.PAUSED_SLEEP])
        work.run_auto.assert_not_called()

    def test_unlimited_cycles_runs_until_stopped(self):
        class StopDriver(Exception):
            pass

        calls = []

        class FakeWork:
            def run_auto(self, prompt):
                calls.append(prompt)
                return {"status": "answered", "answer": "ok", "harness_rounds": []}

        def stop_after_two(seconds):
            if len(calls) >= 2:
                raise StopDriver("driver stopped")

        with settings_stub({"autonomy_enabled": True},
                           {"autonomy_mode": "full", "autonomy_cycles": 0,
                            "autonomy_sleep": 180}):
            with mock.patch.object(night, "_make_work", return_value=FakeWork()), \
                    mock.patch.object(night, "_sleep", side_effect=stop_after_two):
                with self.assertRaises(StopDriver):
                    night.run(self.state, "http://127.0.0.1:1", "m",
                              cycles=0, sleep_s=10)
        self.assertEqual(len(calls), 2)
        self.assertEqual(len(self._log_lines()), 2)
        self.assertEqual(self._log_lines()[0]["mode"], "full")

    def test_run_logs_company_action_receipt_and_bounds_the_line(self):
        result = {
            "status": "answered",
            "answer": "x" * 5000,
            "receipt": {"status": "verified"},
            "harness_rounds": [
                {"tool": "harness_company_assign", "result": {"ok": True}},
                {"tool": "harness_search", "result": {"query": "q" * 2000}},
            ],
        }

        class FakeWork:
            def __init__(self):
                self.prompts = []

            def run_auto(self, prompt):
                self.prompts.append(prompt)
                return result

        work = FakeWork()
        with settings_stub({"autonomy_enabled": True, "company_mode": True},
                           {"autonomy_mode": "full", "autonomy_cycles": 0,
                            "autonomy_sleep": 180}):
            with mock.patch.object(night, "_make_work", return_value=work):
                night.run(self.state, "http://127.0.0.1:1", "m", cycles=1)
        self.assertIn("boss of a small distributed hierarchy",
                      work.prompts[0].lower())
        lines = self._log_lines()
        self.assertEqual(len(lines), 1)
        line = lines[0]
        self.assertEqual(line["status"], "answered")
        self.assertEqual(line["receipt_status"], "verified")
        self.assertTrue(line["company_action"])
        self.assertEqual(line["company_actions"], ["harness_company_assign"])
        self.assertEqual(len(line["answer"]), night.ANSWER_CHARS)
        self.assertEqual(len(line["harness_rounds"]), 2)
        self.assertEqual(line["mode"], "full")
        for key in ("at", "cycle", "mode", "status", "answer", "harness_rounds",
                    "receipt_status", "company_action", "company_actions"):
            self.assertIn(key, line)
        raw = (self.state / "night-autonomy.jsonl").read_text(encoding="utf-8")
        self.assertLessEqual(len(raw.strip().splitlines()[0]), 12000)

    def test_company_off_prompt_has_no_contract(self):
        class FakeWork:
            def __init__(self):
                self.prompts = []

            def run_auto(self, prompt):
                self.prompts.append(prompt)
                return {"status": "answered", "answer": "ok"}

        work = FakeWork()
        with settings_stub({"autonomy_enabled": True, "company_mode": False},
                           {"autonomy_mode": "full", "autonomy_cycles": 0,
                            "autonomy_sleep": 180}):
            with mock.patch.object(night, "_make_work", return_value=work):
                night.run(self.state, "http://127.0.0.1:1", "m", cycles=1)
        self.assertNotIn("boss of a small distributed hierarchy",
                         work.prompts[0].lower())
        line = self._log_lines()[0]
        self.assertFalse(line["company_action"])

    def test_cycle_errors_are_logged_and_the_driver_continues(self):
        class FakeWork:
            def __init__(self):
                self.calls = 0

            def run_auto(self, prompt):
                self.calls += 1
                raise ValueError("model endpoint offline")

        work = FakeWork()
        sleeps = []
        with settings_stub({"autonomy_enabled": True},
                           {"autonomy_mode": "menu", "autonomy_cycles": 0,
                            "autonomy_sleep": 180}):
            with mock.patch.object(night, "_make_work", return_value=work), \
                    mock.patch.object(night, "_sleep", side_effect=sleeps.append):
                night.run(self.state, "http://127.0.0.1:1", "m", cycles=3)
        self.assertEqual(work.calls, 3)
        self.assertEqual(sleeps, [180, 180])
        lines = self._log_lines()
        self.assertEqual([line["status"] for line in lines], ["error"] * 3)
        self.assertIn("model endpoint offline", lines[0]["error"])
        self.assertEqual(lines[0]["mode"], "menu")

    def test_cycle_log_carries_a_bounded_company_workers_field(self):
        work = mock.Mock()
        work.run_auto.return_value = {"status": "answered", "answer": "ok"}
        reconcile_summary = {"desired": ["helix-worker@a.service"], "active": [],
                             "started": ["helix-worker@a.service"],
                             "stopped": [], "errors": ["sudo denied"],
                             "dry_run": False, "ok": False}
        with settings_stub({"autonomy_enabled": True, "company_mode": True,
                            "company_workers": True},
                           {"autonomy_mode": "full", "autonomy_cycles": 0,
                            "autonomy_sleep": 180}):
            with mock.patch.object(night, "_make_work", return_value=work), \
                    mock.patch.object(night, "_run_company_reconcile",
                                      return_value=reconcile_summary) as reconcile_mock:
                night.run(self.state, "http://127.0.0.1:1", "m", cycles=1)
        reconcile_mock.assert_called_once()
        line = self._log_lines()[0]
        workers = line["company_workers"]
        self.assertFalse(workers["ok"])
        self.assertEqual(workers["desired"], 1)
        self.assertEqual(workers["started"], 1)
        self.assertEqual(workers["stopped"], 0)
        self.assertEqual(workers["errors"], 1)
        self.assertEqual(workers["error_sample"], ["sudo denied"])
        self.assertFalse(workers["dry_run"])
        json.dumps(line, allow_nan=False)
        raw = (self.state / "night-autonomy.jsonl").read_text(encoding="utf-8")
        self.assertLessEqual(len(raw.strip().splitlines()[0]), 12000)

    def test_reconcile_failure_never_changes_the_cycle_status(self):
        work = mock.Mock()
        work.run_auto.return_value = {"status": "answered", "answer": "ok"}
        with settings_stub({"autonomy_enabled": True, "company_mode": True,
                            "company_workers": True},
                           {"autonomy_mode": "full", "autonomy_cycles": 0,
                            "autonomy_sleep": 180}):
            with mock.patch.object(night, "_make_work", return_value=work), \
                    mock.patch.object(night, "_run_company_reconcile",
                                      side_effect=RuntimeError("reconcile exploded")):
                night.run(self.state, "http://127.0.0.1:1", "m", cycles=1)
        line = self._log_lines()[0]
        self.assertEqual(line["status"], "answered")
        self.assertFalse(line["company_workers"]["ok"])
        self.assertIn("reconcile exploded", line["company_workers"]["error"])

    def test_paused_cycle_skips_reconcile(self):
        with settings_stub({"autonomy_enabled": False},
                           {"autonomy_mode": "full", "autonomy_cycles": 0,
                            "autonomy_sleep": 180}):
            with mock.patch.object(night, "_run_company_reconcile") as reconcile_mock:
                night.run(self.state, "http://127.0.0.1:1", "m", cycles=1)
        reconcile_mock.assert_not_called()
        line = self._log_lines()[0]
        self.assertTrue(line["paused"])
        self.assertTrue(line["company_workers"]["skipped"])
        self.assertEqual(line["company_workers"]["reason"], "autonomy paused")

    def test_reconcile_skips_without_touching_systemd_when_switches_off(self):
        with mock.patch.object(night.subprocess, "run") as run_mock:
            flat = night._run_company_reconcile(
                self.state, {"company_mode": False, "company_workers": True})
            workers_off = night._run_company_reconcile(
                self.state, {"company_mode": True, "company_workers": False})
        run_mock.assert_not_called()
        self.assertTrue(flat["skipped"])
        self.assertEqual(flat["reason"], "company_mode off")
        self.assertTrue(workers_off["skipped"])
        self.assertEqual(workers_off["reason"], "company_workers off")

    def test_reconcile_subprocess_is_bounded_no_shell_and_parses_json(self):
        completed = types.SimpleNamespace(
            returncode=0, stdout=json.dumps(
                {"desired": ["u"], "active": [], "started": [], "stopped": [],
                 "errors": [], "dry_run": False, "ok": True}) + "\n",
            stderr="")
        with mock.patch.object(night.subprocess, "run",
                               return_value=completed) as run_mock:
            summary = night._run_company_reconcile(
                self.state, {"company_mode": True, "company_workers": True})
        self.assertEqual(summary["desired"], ["u"])
        argv = run_mock.call_args[0][0]
        kwargs = run_mock.call_args[1]
        self.assertEqual(argv[0], night.sys.executable)
        self.assertIn("--json", argv)
        self.assertNotIn("shell", kwargs)
        self.assertEqual(kwargs["timeout"], night.RECONCILE_TIMEOUT)

    def test_reconcile_timeout_and_bad_output_degrade_honestly(self):
        with mock.patch.object(night.subprocess, "run",
                               side_effect=subprocess.TimeoutExpired("x", 30)):
            timed_out = night._run_company_reconcile(
                self.state, {"company_mode": True, "company_workers": True})
        self.assertFalse(timed_out["ok"])
        self.assertIn("timed out", timed_out["error"])
        bad = types.SimpleNamespace(returncode=0, stdout="not json", stderr="")
        with mock.patch.object(night.subprocess, "run", return_value=bad):
            bad_output = night._run_company_reconcile(
                self.state, {"company_mode": True, "company_workers": True})
        self.assertFalse(bad_output["ok"])
        self.assertIn("JSON summary", bad_output["error"])
        failed = types.SimpleNamespace(returncode=1, stdout="", stderr="boom")
        with mock.patch.object(night.subprocess, "run", return_value=failed):
            failed_summary = night._run_company_reconcile(
                self.state, {"company_mode": True, "company_workers": True})
        self.assertFalse(failed_summary["ok"])
        self.assertIn("exited 1", failed_summary["error"])
        self.assertIn("boom", failed_summary["error"])


if __name__ == "__main__":
    unittest.main()
