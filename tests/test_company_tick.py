"""Company tick timer: systemd/deploy static contract + pure wrapper tests.

Covers the wave-4 evidence heartbeat: deploy/helix-company-tick.service (a
bounded oneshot) + deploy/helix-company-tick.timer (every five minutes, the
only enabled unit) wired by scripts/spark_deploy.sh, and the pure
scripts/company_tick.py wrapper (settings gating, skipped summaries, idempotent
tick, corrupt/hostile-state tolerance, JSON-safety, exit code 0). No real
systemd, timer, network, model call or sudo is touched.
"""
import contextlib
import importlib.util
import io
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
TICK_SCRIPT = ROOT / "scripts" / "company_tick.py"
TICK_SERVICE = ROOT / "deploy" / "helix-company-tick.service"
TICK_TIMER = ROOT / "deploy" / "helix-company-tick.timer"
DEPLOY = ROOT / "scripts" / "spark_deploy.sh"
SUDOERS = ROOT / "deploy" / "helix-sudoers"


def _load_tick():
    spec = importlib.util.spec_from_file_location(
        "company_tick_under_test", TICK_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["company_tick_under_test"] = module
    spec.loader.exec_module(module)
    return module


tick = _load_tick()


def _text(path):
    return Path(path).read_text(encoding="utf-8")


def _assert_lf(path):
    raw = Path(path).read_bytes()
    assert b"\r" not in raw, f"{path} must use LF line endings on the Spark"
    assert raw.endswith(b"\n")


SUMMARY_KEYS = {"at", "ok", "skipped", "reason", "mode", "members",
                "assignments", "completed", "delivered", "updated", "corrupt"}


@contextlib.contextmanager
def settings_stub(enabled_map, applied=None):
    """A fake qwen_learning.settings exposing the lazy enabled/apply API."""
    module = types.ModuleType("qwen_learning.settings")
    values = dict(enabled_map)
    module.enabled = lambda name, state_dir=None: bool(values.get(name, False))

    def apply_to_environ(state_dir=None):
        if applied is not None:
            applied.append(state_dir)
        return []

    module.apply_to_environ = apply_to_environ
    with mock.patch.dict(sys.modules, {"qwen_learning.settings": module}):
        yield module


# ---------------------------------------------------------------------------
# Static contract: the units and the deploy glue
# ---------------------------------------------------------------------------
class StaticUnitContractTests(unittest.TestCase):
    def test_files_exist_and_are_lf(self):
        for path in (TICK_SCRIPT, TICK_SERVICE, TICK_TIMER, DEPLOY, SUDOERS):
            with self.subTest(path=path.name):
                self.assertTrue(path.is_file(), f"{path} is missing")
                _assert_lf(path)

    def test_service_is_a_bounded_oneshot_with_no_privileges(self):
        text = _text(TICK_SERVICE)
        self.assertIn("Type=oneshot", text)
        self.assertIn("User=nollspark", text)
        self.assertIn("WorkingDirectory=/home/nollspark/helix", text)
        self.assertIn(
            "ExecStart=/home/nollspark/helix/.venv/bin/python -B "
            "scripts/company_tick.py --state /home/nollspark/helix-state "
            "--json", text)
        # Bounded: the tick has a hard start timeout and is never retried
        # in-unit (the timer's next tick is the retry).
        timeout = [line for line in text.splitlines()
                   if line.startswith("TimeoutStartSec=")]
        self.assertEqual(len(timeout), 1)
        self.assertTrue(1 <= int(timeout[0].split("=", 1)[1].rstrip("s")) <= 120)
        self.assertNotIn("Restart=", text)
        # No [Install] section: only the timer is enabled, never this oneshot
        # (a comment may mention the absence; the section header is what
        # counts).
        self.assertEqual([line for line in text.splitlines()
                          if line.strip() == "[Install]"], [])
        self.assertNotIn("WantedBy=", text)
        # No sudo, no system/db dependency: the tick must also run while the
        # model server or the harness service is down/restarting.
        exec_lines = [line for line in text.splitlines()
                      if line.startswith("ExecStart=")]
        self.assertEqual(len(exec_lines), 1)
        self.assertNotIn("sudo", exec_lines[0])
        self.assertNotIn("systemctl", exec_lines[0])
        self.assertNotIn("After=", text)
        self.assertNotIn("Wants=", text)
        self.assertNotIn("llama.service", text)
        self.assertNotIn("helix-autonomy.service", text)
        # The unit must not pin the feature switches: settings overrides and
        # the environment decide, and the script reports a skipped tick.
        self.assertNotIn("Environment=HELIX_", text)

    def test_timer_runs_every_five_minutes_and_only_the_timer_is_enabled(self):
        text = _text(TICK_TIMER)
        self.assertIn("OnCalendar=*:0/5", text)
        self.assertIn("AccuracySec=", text)
        self.assertIn("Persistent=true", text)
        self.assertIn("Unit=helix-company-tick.service", text)
        self.assertIn("WantedBy=timers.target", text)
        self.assertNotIn("ExecStart=", text)
        self.assertNotIn("User=", text)
        self.assertNotIn("sudo", text.lower())
        service_install = [line for line in _text(TICK_SERVICE).splitlines()
                           if line.strip() == "[Install]"]
        self.assertEqual(service_install, [])  # only the timer is enabled

    def test_deploy_installs_both_units_and_enables_only_the_timer(self):
        text = _text(DEPLOY)
        self.assertIn(
            'install_unit "$ROOT/deploy/helix-company-tick.service" '
            "helix-company-tick.service", text)
        self.assertIn(
            'install_unit "$ROOT/deploy/helix-company-tick.timer" '
            "helix-company-tick.timer", text)
        self.assertIn("enable helix-company-tick.timer", text)
        self.assertIn("restart helix-company-tick.timer", text)
        self.assertNotIn("enable helix-company-tick.service", text)
        # Workers are never auto-started by deploy; the roster/reconcile and
        # the timer above decide what runs.
        self.assertNotIn("systemctl start helix-worker@", text)
        self.assertNotIn("systemctl enable helix-worker", text)
        # Verification output mentions the timer (installed + active line).
        self.assertGreaterEqual(text.count("helix-company-tick.timer"), 2)
        # No sudoers change: the tick runs as nollspark over its own state.
        self.assertNotIn("company-tick", _text(SUDOERS))


# ---------------------------------------------------------------------------
# Pure wrapper behaviour (no real systemd/timer)
# ---------------------------------------------------------------------------
class TickWrapperTests(unittest.TestCase):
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

    def _configure_company(self):
        from qwen_learning import company
        configured = company.configure(self.state, tiers=1, fanout=1,
                                       actor="test")
        worker = next(member["instance"] for member in configured["members"]
                      if member["role"] == "worker")
        return company, worker

    def _json_safe(self, summary):
        encoded = json.dumps(summary, allow_nan=False)
        self.assertLessEqual(len(encoded), 2000)
        return encoded

    def test_skips_honestly_when_company_mode_is_off(self):
        with settings_stub({"company_mode": False, "company_workers": True}):
            summary = tick.run(self.state)
        self.assertTrue(summary["skipped"])
        self.assertEqual(summary["reason"], "company_mode off")
        self.assertTrue(summary["ok"])
        self.assertEqual(summary["members"], 0)
        self.assertFalse((self.state / "company.json").exists())
        self.assertEqual(set(summary), SUMMARY_KEYS)
        self._json_safe(summary)

    def test_skips_honestly_when_company_workers_is_off(self):
        with settings_stub({"company_mode": True, "company_workers": False}):
            summary = tick.run(self.state)
        self.assertTrue(summary["skipped"])
        self.assertEqual(summary["reason"], "company_workers off")
        self.assertTrue(summary["ok"])
        # company_mode wins when both are off (first documented gate).
        with settings_stub({"company_mode": False, "company_workers": False}):
            both_off = tick.run(self.state)
        self.assertEqual(both_off["reason"], "company_mode off")

    def test_runs_tick_records_completion_and_is_idempotent(self):
        company, worker = self._configure_company()
        from qwen_learning import mailbox
        assignment = company.assign(self.state, to=worker,
                                    task="finish the bounded task",
                                    actor="test")
        mailbox.send_message(self.state, "helix", "main",
                             "[" + assignment["id"] + "] done: verified")
        with settings_stub({"company_mode": True, "company_workers": True}):
            first = tick.run(self.state)
            second = tick.run(self.state)
        self.assertFalse(first["skipped"])
        self.assertTrue(first["ok"])
        self.assertEqual(first["mode"], "company")
        self.assertEqual(first["members"], 2)
        self.assertEqual(first["assignments"], 1)
        self.assertEqual(first["completed"], 1)
        self.assertEqual(first["updated"], 1)
        self.assertFalse(first["corrupt"])
        self.assertEqual(set(first), SUMMARY_KEYS)
        self._json_safe(first)
        # Evidence is persisted as completion, and the second tick writes
        # nothing (no duplicate transition).
        payload = json.loads((self.state / "company.json").read_text(
            encoding="utf-8"))
        self.assertEqual(payload["assignments"][0]["status"], "completed")
        self.assertEqual(second["updated"], 0)
        self.assertEqual(second["completed"], 1)

    def test_corrupt_state_is_reported_and_never_raises(self):
        (self.state / "company.json").write_text("{broken", encoding="utf-8")
        with settings_stub({"company_mode": True, "company_workers": True}):
            summary = tick.run(self.state)
        self.assertTrue(summary["ok"])
        self.assertTrue(summary["corrupt"])
        self.assertFalse(summary["skipped"])
        self._json_safe(summary)
        self.assertEqual(tick.main(["--state", str(self.state), "--json"]), 0)

    def test_hostile_state_path_never_raises(self):
        for bad in (object(), None, 42):
            with self.subTest(bad=type(bad).__name__):
                summary = tick.run(bad)
                self.assertFalse(summary["ok"])
                self.assertIn("error", summary)
                self._json_safe(summary)

    def test_apply_to_environ_is_called_before_the_gate_reads(self):
        applied = []
        with settings_stub({"company_mode": True, "company_workers": True},
                           applied=applied):
            tick.run(self.state)
        self.assertEqual(applied, [str(self.state)])

    def test_missing_settings_module_falls_back_to_registered_env(self):
        with mock.patch.dict(sys.modules, {"qwen_learning.settings": None}):
            with mock.patch.dict(os.environ, {"HELIX_COMPANY_MODE": "off"}):
                off = tick.run(self.state)
            with mock.patch.dict(os.environ, {"HELIX_COMPANY_WORKERS": "off"}):
                workers_off = tick.run(self.state)
            with mock.patch.dict(os.environ, {"HELIX_COMPANY_MODE": "garbage"}):
                default = tick.run(self.state)
        self.assertEqual(off["reason"], "company_mode off")
        self.assertEqual(workers_off["reason"], "company_workers off")
        self.assertFalse(default["skipped"])  # unparseable env -> default on

    def test_real_settings_override_disables_the_tick(self):
        try:
            from qwen_learning import settings as real_settings
        except (ImportError, SyntaxError):
            self.skipTest("qwen_learning.settings is not installed")
        real_settings.set("company_workers", False, self.state, actor="test")
        try:
            summary = tick.run(self.state)
        finally:
            real_settings.reset("company_workers", self.state, actor="test")
        self.assertTrue(summary["skipped"])
        self.assertEqual(summary["reason"], "company_workers off")

    def test_run_does_not_create_a_missing_state_dir(self):
        missing = self.root / "nested" / "state"
        with settings_stub({"company_mode": True, "company_workers": True}):
            summary = tick.run(missing)
        self.assertTrue(summary["ok"])
        self.assertFalse(summary["skipped"])
        self.assertFalse(missing.exists())

    def test_cli_prints_one_json_summary_and_exits_zero(self):
        for args in (["--json"], []):
            with self.subTest(args=args):
                captured = io.StringIO()
                with settings_stub({"company_mode": True,
                                    "company_workers": True}):
                    with contextlib.redirect_stdout(captured):
                        code = tick.main(["--state", str(self.state)] + args)
                self.assertEqual(code, 0)
                payload = json.loads(captured.getvalue())
                self.assertEqual(set(payload), SUMMARY_KEYS)
                self.assertFalse(payload["skipped"])

    def test_cli_exits_zero_when_settings_off(self):
        captured = io.StringIO()
        with settings_stub({"company_mode": False, "company_workers": True}):
            with contextlib.redirect_stdout(captured):
                code = tick.main(["--state", str(self.state), "--json"])
        self.assertEqual(code, 0)
        payload = json.loads(captured.getvalue())
        self.assertTrue(payload["skipped"])
        self.assertEqual(payload["reason"], "company_mode off")


if __name__ == "__main__":
    unittest.main()
