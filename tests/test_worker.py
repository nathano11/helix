"""Autonomous company workers: claim, bounded work, tagged reply, reconcile.

Covers the worker driver end to end without a network: an injected fake model
client exercises the one-shot success path (claim -> bounded tool round ->
tagged mailbox reply -> completion), the unavailable/incomplete paths (no
done reply, assignment retryable), loop bounds and settings-off refusals, the
bounded actions log, and the systemd reconcile plan/dry-run with a fake
runner (no real systemd, sudo, or shell).
"""
import contextlib
import importlib.util
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from qwen_learning import company, mailbox, settings, worker

ROOT = Path(__file__).resolve().parents[1]


def _load_script(name, relative):
    path = ROOT / relative
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


reconcile = _load_script("company_reconcile_under_test",
                         "scripts/company_reconcile.py")


class FakeClient:
    """A deterministic model client: one queued response or exception per call."""

    def __init__(self, responses=None):
        self.responses = list(responses or [])
        self.calls = []
        self.model = "fake"

    def chat(self, messages, *, tools=None, tool_choice=None, max_tokens=512,
             **kwargs):
        self.calls.append({"messages": [dict(item) for item in messages],
                           "tools": tools, "tool_choice": tool_choice})
        if not self.responses:
            raise OSError("fake client has no queued response")
        item = self.responses.pop(0)
        if isinstance(item, BaseException):
            raise item
        return {"choices": [{"message": item, "finish_reason": "stop"}],
                "timings": {}}


def tool_call_message(name, arguments="{}", call_id="call-1"):
    return {"content": None,
            "tool_calls": [{"id": call_id, "type": "function",
                            "function": {"name": name, "arguments": arguments}}]}


class WorkerCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.state = self.root / "state"
        self.state.mkdir()
        self.instances_root = self.root / "instances"
        env = mock.patch.dict(os.environ, {
            "HELIX_INSTANCES_ROOT": str(self.instances_root)}, clear=True)
        env.start()
        self.addCleanup(env.stop)

    # -- fixtures ---------------------------------------------------------
    def configure(self, tiers=1, fanout=1):
        return company.configure(self.state, tiers=tiers, fanout=fanout,
                                 actor="test")

    def worker_name(self, tiers=1, fanout=1):
        configured = self.configure(tiers=tiers, fanout=fanout)
        return next(member["instance"] for member in configured["members"]
                    if member["role"] == "worker")

    def assign(self, worker_name, task="factor 10403 and report the receipt"):
        return company.assign(self.state, to=worker_name, task=task,
                              actor="test")

    def stored_assignment(self, assignment_id):
        payload = json.loads((self.state / "company.json").read_text(
            encoding="utf-8"))
        return next(item for item in payload["assignments"]
                    if item["id"] == assignment_id)

    def action_lines(self, instance):
        path = self.state / "workers" / instance / "actions.jsonl"
        if not path.is_file():
            return []
        return [json.loads(line) for line in
                path.read_text(encoding="utf-8").splitlines() if line.strip()]

    def boss_inbox_texts(self, assigner="helix"):
        if not (self.state / "mailbox.jsonl").is_file():
            return []
        return [item["text"] for item in
                mailbox.read_messages(self.state, to_instance=assigner, limit=50)]


class WorkerOnceTests(WorkerCase):
    def test_once_claims_works_replies_tagged_and_completes(self):
        name = self.worker_name()
        assignment = self.assign(name)
        client = FakeClient([{"content": "verified 101 * 103 = 10403"}])
        summary = worker.run(self.state, name, client=client, once=True)
        self.assertTrue(summary["ok"])
        self.assertFalse(summary["refused"])
        self.assertEqual(summary["cycles"], 1)
        self.assertEqual(summary["status"], "finished")
        last = summary["last"]
        self.assertEqual(last["status"], "completed")
        self.assertTrue(last["completed"])
        self.assertEqual(last["assignment_id"], assignment["id"])
        self.assertEqual(last["cycle"], 1)
        json.dumps(summary, allow_nan=False)
        # The reply is a real tagged mailbox message to the assigning member.
        tagged = [text for text in self.boss_inbox_texts()
                  if "[" + assignment["id"] + "]" in text]
        self.assertEqual(len(tagged), 1)
        self.assertTrue(tagged[0].startswith("[" + assignment["id"] + "] done: "))
        self.assertIn("verified", tagged[0])
        # The persisted assignment is completed with bounded reply evidence.
        stored = self.stored_assignment(assignment["id"])
        self.assertEqual(stored["status"], "completed")
        self.assertIn("completed_at", stored)
        self.assertLessEqual(len(stored["reply"]), company.MAX_REPLY_CHARS)
        # The claim marked the assignment message read in the worker's inbox.
        unread = mailbox.read_messages(Path(assignment["inbox"]),
                                       to_instance=name, unread_only=True,
                                       limit=20)
        self.assertEqual(unread, [])
        # company.tick observes the same evidence as completion.
        progress = company.tick(self.state)
        self.assertEqual(progress["completed"], 1)
        self.assertEqual(progress["updated"], 0)
        # Bounded JSONL evidence: a claim line and a completed line.
        events = [line["event"] for line in self.action_lines(name)]
        self.assertIn("claimed", events)
        self.assertIn("completed", events)

    def test_one_tool_round_runs_through_the_gated_harness_handlers(self):
        name = self.worker_name()
        self.assign(name)
        client = FakeClient([
            tool_call_message("harness_setting_list"),
            {"content": "listed the switches; nothing else was needed"},
        ])
        summary = worker.run(self.state, name, client=client, once=True)
        last = summary["last"]
        self.assertEqual(last["status"], "completed")
        self.assertEqual(last["tools"], ["harness_setting_list"])
        self.assertEqual(last["rounds"], 1)
        self.assertEqual(len(client.calls), 2)
        self.assertTrue(isinstance(client.calls[0]["tools"], list))
        self.assertTrue(client.calls[0]["tools"])
        # The second request carries the bounded tool result back to the model.
        tool_messages = [item for item in client.calls[1]["messages"]
                         if item.get("role") == "tool"]
        self.assertEqual(len(tool_messages), 1)
        self.assertIn("settings", tool_messages[0]["content"].lower())

    def test_unavailable_model_sends_no_done_reply_and_stays_retryable(self):
        name = self.worker_name()
        assignment = self.assign(name)
        client = FakeClient([OSError("model endpoint offline")])
        summary = worker.run(self.state, name, client=client, once=True)
        last = summary["last"]
        self.assertEqual(last["status"], "unavailable")
        self.assertFalse(last["completed"])
        self.assertTrue(last["released"])
        self.assertIn("model endpoint offline", last["error"])
        # No done reply, assignment back to retryable "assigned".
        self.assertEqual(self.boss_inbox_texts(), [])
        self.assertEqual(self.stored_assignment(assignment["id"])["status"],
                         "assigned")
        self.assertNotIn("completed_at",
                         self.stored_assignment(assignment["id"]))
        events = [line["event"] for line in self.action_lines(name)]
        self.assertIn("claimed", events)
        self.assertIn("unavailable", events)
        released = [line for line in self.action_lines(name)
                    if line["event"] == "unavailable"][0]
        self.assertTrue(released["released"])
        # The same assignment can be claimed and completed by a later run.
        retry = FakeClient([{"content": "second attempt verified it"}])
        again = worker.run(self.state, name, client=retry, once=True)
        self.assertEqual(again["last"]["status"], "completed")
        completed = self.stored_assignment(assignment["id"])
        self.assertEqual(completed["status"], "completed")

    def test_empty_model_answer_is_incomplete_and_releases_the_claim(self):
        name = self.worker_name()
        assignment = self.assign(name)
        client = FakeClient([{"content": ""}, {"content": "  "}])
        summary = worker.run(self.state, name, client=client, once=True)
        last = summary["last"]
        self.assertEqual(last["status"], "incomplete")
        self.assertFalse(last["completed"])
        self.assertTrue(last["released"])
        self.assertEqual(self.boss_inbox_texts(), [])
        self.assertEqual(self.stored_assignment(assignment["id"])["status"],
                         "assigned")

    def test_model_summary_is_bounded_and_mailbox_safe(self):
        name = self.worker_name()
        assignment = self.assign(name)
        answer = "x" * 5000 + " <script>alert(1)</script>"
        client = FakeClient([{"content": answer}])
        summary = worker.run(self.state, name, client=client, once=True)
        self.assertEqual(summary["last"]["status"], "completed")
        tagged = [text for text in self.boss_inbox_texts()
                  if "[" + assignment["id"] + "]" in text]
        self.assertEqual(len(tagged), 1)
        payload = tagged[0].split("done: ", 1)[1]
        self.assertLessEqual(len(payload), worker.MAX_SUMMARY)
        self.assertNotIn("<", tagged[0])

    def test_idle_cycle_calls_no_model_and_succeeds(self):
        name = self.worker_name()
        client = FakeClient([])
        summary = worker.run(self.state, name, client=client, once=True)
        self.assertEqual(summary["cycles"], 1)
        self.assertEqual(summary["last"]["status"], "idle")
        self.assertEqual(client.calls, [])
        self.assertEqual(self.action_lines(name), [])


class ClientConfigTests(WorkerCase):
    def test_client_defaults_come_from_registered_llama_switches(self):
        settings.set("llama_port", 8123, self.state, actor="test")
        settings.set("model_alias", "alias-under-test", self.state,
                     actor="test")
        try:
            config = worker.client_config(self.state)
        finally:
            settings.reset("llama_port", self.state, actor="test")
            settings.reset("model_alias", self.state, actor="test")
        self.assertEqual(config, {"base_url": "http://127.0.0.1:8123",
                                  "model": "alias-under-test"})
        self.assertEqual(worker.client_config(self.state),
                         {"base_url": "http://127.0.0.1:8091",
                          "model": worker.DEFAULT_MODEL})

    def test_environment_fallback_when_settings_module_is_unavailable(self):
        with mock.patch.dict(sys.modules, {"qwen_learning.settings": None}), \
                mock.patch.dict(os.environ, {"HELIX_LLAMA_PORT": "8999",
                                             "HELIX_MODEL_ALIAS": "env-alias"}):
            config = worker.client_config(self.state)
        self.assertEqual(config, {"base_url": "http://127.0.0.1:8999",
                                  "model": "env-alias"})


class WorkerRefusalTests(WorkerCase):
    def test_non_member_is_refused_honestly_without_a_model_call(self):
        client = FakeClient([])
        summary = worker.run(self.state, "mason", client=client, once=True)
        self.assertFalse(summary["ok"])
        self.assertTrue(summary["refused"])
        self.assertEqual(summary["status"], "refused")
        self.assertIn("not a company member", summary["reason"])
        self.assertEqual(client.calls, [])

    def test_invalid_instance_name_is_refused(self):
        summary = worker.run(self.state, "BAD NAME!", client=FakeClient([]),
                             once=True)
        self.assertTrue(summary["refused"])
        self.assertIn("instance", summary["reason"].lower())

    def test_corrupt_company_state_is_refused_honestly(self):
        name = self.worker_name()
        (self.state / "company.json").write_text("{broken", encoding="utf-8")
        client = FakeClient([])
        summary = worker.run(self.state, name, client=client, once=True)
        self.assertTrue(summary["refused"])
        self.assertIn("corrupt", summary["reason"])
        self.assertEqual(client.calls, [])

    def test_company_workers_off_refuses(self):
        name = self.worker_name()
        settings.set("company_workers", False, self.state, actor="test")
        try:
            summary = worker.run(self.state, name, client=FakeClient([]),
                                 once=True)
        finally:
            settings.reset("company_workers", self.state, actor="test")
        self.assertTrue(summary["refused"])
        self.assertIn("company_workers is off", summary["reason"])

    def test_company_mode_off_refuses(self):
        name = self.worker_name()
        settings.set("company_mode", False, self.state, actor="test")
        try:
            summary = worker.run(self.state, name, client=FakeClient([]),
                                 once=True)
        finally:
            settings.reset("company_mode", self.state, actor="test")
        self.assertTrue(summary["refused"])
        self.assertIn("company_mode is off", summary["reason"])

    def test_cli_refusal_prints_json_and_exits_zero(self):
        captured = io.StringIO()
        with contextlib.redirect_stdout(captured):
            code = worker.main(["--state", str(self.state),
                                "--instance", "mason", "--once"])
        self.assertEqual(code, 0)
        payload = json.loads(captured.getvalue())
        self.assertTrue(payload["refused"])
        self.assertEqual(payload["status"], "refused")

    def test_cli_success_prints_one_json_summary(self):
        fake_summary = {"ok": True, "refused": False, "instance": "quiet-otter-01",
                        "status": "finished", "cycles": 1, "last": None,
                        "settings": {"rounds": 4, "sleep": 30, "max_cycles": 0}}
        captured = io.StringIO()
        with mock.patch.object(worker, "run", return_value=fake_summary):
            with contextlib.redirect_stdout(captured):
                code = worker.main(["--state", str(self.state),
                                    "--instance", "quiet-otter-01", "--once"])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(captured.getvalue()), fake_summary)


class WorkerLoopTests(WorkerCase):
    def test_loop_obeys_the_cycle_bound_and_sleeps_between_cycles(self):
        name = self.worker_name()
        sleeps = []
        summary = worker.run(self.state, name, client=FakeClient([]),
                             loop=True, max_cycles=3,
                             sleep_fn=sleeps.append)
        self.assertEqual(summary["cycles"], 3)
        self.assertEqual(summary["status"], "finished")
        self.assertEqual(sleeps, [30, 30])
        self.assertEqual(summary["last"]["status"], "idle")

    def test_loop_sleep_override_is_bounded(self):
        name = self.worker_name()
        sleeps = []
        summary = worker.run(self.state, name, client=FakeClient([]),
                             loop=True, max_cycles=2, sleep=1,
                             sleep_fn=sleeps.append)
        self.assertEqual(sleeps, [worker.MIN_SLEEP])
        self.assertEqual(summary["cycles"], 2)

    def test_stop_event_ends_the_loop_without_model_work(self):
        import threading
        name = self.worker_name()
        stop = threading.Event()
        stop.set()
        summary = worker.run(self.state, name, client=FakeClient([]),
                             loop=True, stop_event=stop)
        self.assertEqual(summary["cycles"], 1)
        self.assertEqual(summary["status"], "stopped")

    def test_settings_turn_off_mid_run_pauses_the_loop(self):
        name = self.worker_name()
        settings.set("company_workers", False, self.state, actor="test")
        decision = {"ok": True, "instance": name, "member": {}, "boss": "helix",
                    "mode": "company"}
        try:
            with mock.patch.object(worker, "check_worker",
                                   return_value=decision):
                summary = worker.run(self.state, name, client=FakeClient([]),
                                     loop=True)
        finally:
            settings.reset("company_workers", self.state, actor="test")
        self.assertEqual(summary["status"], "paused")
        self.assertEqual(summary["cycles"], 0)


class ActionsLogTests(WorkerCase):
    def test_actions_log_is_capped_and_atomic(self):
        name = self.worker_name()
        for index in range(worker.ACTIONS_CAP + 40):
            self.assertTrue(worker.append_action(
                self.state, name, {"event": "probe", "assignment_id": str(index),
                                   "summary": "s" * 2000}))
        path = self.state / "workers" / name / "actions.jsonl"
        lines = path.read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines), worker.ACTIONS_CAP)
        self.assertEqual(list(path.parent.glob("*.tmp")), [])
        last = json.loads(lines[-1])
        self.assertEqual(last["event"], "probe")
        self.assertLessEqual(len(lines[-1]), worker.MAX_ACTION_BYTES + 400)
        json.dumps(last, allow_nan=False)

    def test_actions_log_tolerates_missing_dir_and_bad_entries(self):
        self.assertTrue(worker.append_action(self.root / "fresh", "w1",
                                             {"event": "claimed"}))
        path = worker.actions_path(self.root / "fresh", "w1")
        self.assertTrue(path.is_file())
        path.write_text("{broken\n", encoding="utf-8")
        self.assertTrue(worker.append_action(self.root / "fresh", "w1",
                                             {"event": "completed"}))
        lines = [json.loads(line) for line in
                 path.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.assertEqual(lines[-1]["event"], "completed")


class ReconcilePlanTests(WorkerCase):
    def _runner(self, active=None, discovered=(), start_rc=0, stop_rc=0,
                raise_on=None):
        active = dict(active or {})
        calls = []

        def runner(argv, timeout):
            calls.append({"argv": list(argv), "timeout": timeout})
            if raise_on is not None and argv[0] == raise_on:
                raise FileNotFoundError("missing command")
            if argv[0] == "systemctl" and argv[1] == "list-units":
                stdout = "".join(
                    unit + " loaded active running 0\n" for unit in discovered)
                return {"returncode": 0, "stdout": stdout, "stderr": "",
                        "error": None}
            if argv[0] == "systemctl" and argv[1] == "is-active":
                unit = argv[2]
                state = active.get(unit, "inactive")
                return {"returncode": 0 if state == "active" else 3,
                        "stdout": state + "\n", "stderr": "", "error": None}
            if argv[0] == "sudo":
                unit = argv[-1]
                rc = start_rc if "start" in argv else stop_rc
                return {"returncode": rc, "stdout": "",
                        "stderr": "" if rc == 0 else "sudo: a password is required",
                        "error": None}
            return {"returncode": 0, "stdout": "", "stderr": "", "error": None}

        return calls, runner

    def test_desired_units_come_from_worker_members(self):
        name = self.worker_name()
        units = reconcile.desired_units(self.state)
        self.assertEqual(units, ["helix-worker@" + name + ".service"])
        self.assertEqual(company.desired_worker_units(self.state), units)

    def test_plan_starts_desired_and_stops_lingering_units(self):
        name = self.worker_name()
        stale = "helix-worker@old-worker-01.service"
        calls, runner = self._runner(discovered=[stale],
                                     active={stale: "active"})
        summary = reconcile.reconcile(self.state, runner=runner, dry_run=True)
        self.assertTrue(summary["dry_run"])
        self.assertTrue(summary["ok"])
        self.assertEqual(summary["desired"],
                         ["helix-worker@" + name + ".service"])
        self.assertEqual(summary["active"], [stale])
        self.assertEqual(summary["started"],
                         ["helix-worker@" + name + ".service"])
        self.assertEqual(summary["stopped"], [stale])
        self.assertEqual(summary["errors"], [])
        # Dry-run never starts or stops anything.
        self.assertFalse(any(call["argv"][0] == "sudo" for call in calls))
        json.dumps(summary, allow_nan=False)

    def test_real_run_starts_and_stops_the_delta_with_sudo_n(self):
        name = self.worker_name()
        stale = "helix-worker@old-worker-01.service"
        calls, runner = self._runner(discovered=[stale],
                                     active={stale: "active"})
        summary = reconcile.reconcile(self.state, runner=runner)
        self.assertTrue(summary["ok"])
        self.assertEqual(summary["started"],
                         ["helix-worker@" + name + ".service"])
        self.assertEqual(summary["stopped"], [stale])
        sudo_calls = [call["argv"] for call in calls if call["argv"][0] == "sudo"]
        self.assertEqual(sudo_calls, [
            ["sudo", "-n", "systemctl", "start",
             "helix-worker@" + name + ".service"],
            ["sudo", "-n", "systemctl", "stop", stale],
        ])
        for call in calls:
            self.assertLessEqual(call["timeout"], 10)
        json.dumps(summary, allow_nan=False)

    def test_already_active_worker_is_not_restarted(self):
        name = self.worker_name()
        unit = "helix-worker@" + name + ".service"
        calls, runner = self._runner(active={unit: "active"})
        summary = reconcile.reconcile(self.state, runner=runner)
        self.assertTrue(summary["ok"])
        self.assertEqual(summary["started"], [])
        self.assertEqual(summary["active"], [unit])
        self.assertFalse(any(call["argv"][0] == "sudo" for call in calls))

    def test_sudo_denied_is_an_honest_error_and_the_reconcile_continues(self):
        configured = company.configure(self.state, tiers=1, fanout=2, actor="t")
        names = [member["instance"] for member in configured["members"]
                 if member["role"] == "worker"]
        self.assertEqual(len(names), 2)
        calls, runner = self._runner(start_rc=1)
        summary = reconcile.reconcile(self.state, runner=runner)
        self.assertFalse(summary["ok"])
        self.assertEqual(summary["started"], [])
        self.assertTrue(summary["errors"])
        self.assertIn("sudo", summary["errors"][0])
        # Both units were attempted despite the first failure.
        starts = [call for call in calls
                  if call["argv"][0] == "sudo" and "start" in call["argv"]]
        self.assertEqual(len(starts), 2)
        json.dumps(summary, allow_nan=False)

    def test_missing_systemctl_is_reported_and_never_raises(self):
        calls, runner = self._runner(raise_on="systemctl")
        summary = reconcile.reconcile(self.state, runner=runner)
        self.assertFalse(summary["ok"])
        self.assertTrue(summary["errors"])
        self.assertIn("systemctl", summary["errors"][0])

    def test_discovered_units_never_escape_the_template_namespace(self):
        name = self.worker_name()
        safe_discovered = "helix-worker@good-01.service"
        _, runner = self._runner(
            discovered=["helix-worker@../evil.service", "evil.service",
                        "helix-worker@UPPER.service", safe_discovered],
            active={safe_discovered: "active"})
        summary = reconcile.reconcile(self.state, runner=runner, dry_run=True)
        expected_worker = "helix-worker@" + name + ".service"
        self.assertEqual(summary["desired"], [expected_worker])
        # Only the safe worker template names are considered observed: the
        # lingering safe unit is stopped, the unsafe lines are ignored.
        self.assertEqual(summary["started"], [expected_worker])
        self.assertEqual(summary["stopped"], [safe_discovered])
        self.assertFalse(any("evil" in unit for unit in
                             summary["started"] + summary["stopped"]))
        self.assertFalse(any("UPPER" in unit for unit in
                             summary["started"] + summary["stopped"]))

    def test_plan_is_pure_and_symmetric(self):
        plan = reconcile.compute_plan(
            ["helix-worker@a.service", "helix-worker@b.service"],
            {"helix-worker@b.service": {"active": True, "state": "active"},
             "helix-worker@c.service": {"active": True, "state": "active"},
             "helix-worker@d.service": {"active": False, "state": "failed"}})
        self.assertEqual(plan["start"], ["helix-worker@a.service"])
        self.assertEqual(plan["stop"], ["helix-worker@c.service"])

    def test_reconcile_without_company_state_is_an_honest_empty_plan(self):
        calls, runner = self._runner()
        summary = reconcile.reconcile(self.state, runner=runner)
        self.assertTrue(summary["ok"])
        self.assertEqual(summary["desired"], [])
        self.assertEqual(summary["active"], [])
        self.assertEqual(summary["started"], [])
        self.assertEqual(summary["stopped"], [])

    def test_cli_always_exits_zero_with_one_json_summary(self):
        _, runner = self._runner()
        captured = io.StringIO()
        with mock.patch.object(reconcile, "_subprocess_runner", runner):
            with contextlib.redirect_stdout(captured):
                code = reconcile.main(["--state", str(self.state),
                                       "--dry-run", "--json"])
        self.assertEqual(code, 0)
        payload = json.loads(captured.getvalue())
        self.assertEqual(set(payload), {"desired", "active", "started",
                                        "stopped", "errors", "dry_run", "ok"})
        self.assertTrue(payload["dry_run"])

    def test_bad_runner_result_never_raises(self):
        _, runner = self._runner()
        summary = reconcile.reconcile(
            self.state, runner=lambda argv, timeout: "not a dict")
        self.assertTrue(summary["errors"])
        self.assertFalse(summary["ok"])


if __name__ == "__main__":
    unittest.main()
