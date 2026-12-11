"""scripts/spark_deploy_bundle.py: payload, remote command, preflight chat check, settings fixer.

The chat check is what stops a deploy whose model answers the same thing whatever
it is asked (the dev preview's canned model did exactly that), so it is exercised
against a small fake HELIX: a model that answers must pass; a canned one, one that
repeats the prompt back, one that names every answer, a stream cut short and one
that never finishes must all fail.

The settings fixer runs whenever ~/helix moves. HELIX refuses every settings
write while settings.json holds a setting it does not know, which is what an
older version finds after a newer one saved a new setting; the fixer drops
exactly those, keeping a backup.
"""
import importlib.util
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("spark_deploy_bundle", ROOT / "scripts" / "spark_deploy_bundle.py")
deploy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(deploy)

CANNED = "## How the double helix stores information\n\nDNA keeps two complementary strands."
CAPITALS = {"France": "PARIS", "Japan": "TOKYO"}


def fake_helix(mode, config=None):
    """A HELIX stand-in for the chat check: page token, register, login, chat-stream.
    With config, the page embeds it as chatConfig, as HELIX's page does. The chat
    bodies it receives are kept in server.bodies."""
    bodies = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, status, body, kind="application/json"):
            data = body.encode()
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            page = '<script>const TOKEN="page-token";\n'
            if config is not None:
                page += "const chatConfig = %s;\n" % json.dumps(config)
            self._send(200, page + "</script>", "text/html")

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
            if self.path == "/api/chat-stream":
                bodies.append(body)
            if self.headers.get("X-Qwen-Token") != "page-token":
                return self._send(403, '{"error": "token"}')
            if self.path == "/api/user/register":
                return self._send(200, '{"ok": true}')
            if self.path == "/api/user/login":
                return self._send(200, json.dumps({"ok": True, "user": "deploycheck", "token": "session"}))
            if self.path != "/api/chat-stream" or self.headers.get("X-Qwen-Session") != "session":
                return self._send(401, '{"error": "login"}')
            prompt = body["messages"][-1]["content"]
            if mode == "drip":   # a busy model: HELIX's once-a-second status frames, and no answer
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                try:
                    for _ in range(300):
                        self.wfile.write(b'event: status\ndata: {"phase": "waiting"}\n\n')
                        self.wfile.flush()
                        time.sleep(0.1)
                except OSError:
                    pass
                return
            country = re.search(r"capital city of (\w+)", prompt).group(1)
            reply = {"answer": "%s." % CAPITALS[country].title(), "canned": CANNED, "parrot": prompt,
                     "both": "PARIS or TOKYO"}.get(mode, CAPITALS[country])
            frames = ['event: start\ndata: {"status": "streaming"}\n\n']
            frames += ["event: delta\ndata: %s\n\n" % part for part in (reply[:3], reply[3:]) if part]
            if mode != "cut":
                frames.append('event: stats\ndata: {"tokens_per_second": 42.0}\n\n')
            data = "".join(frames).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    server.bodies = bodies
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


class ChatCheckTests(unittest.TestCase):
    def run_check(self, mode, config=None, timeout="10"):
        server = fake_helix(mode, config)
        self.bodies = server.bodies
        try:
            with tempfile.TemporaryDirectory() as tmp:
                script = Path(tmp) / "chat_check.py"
                script.write_text(deploy.CHAT_CHECK, encoding="utf-8")
                url = "http://127.0.0.1:%d" % server.server_address[1]
                result = subprocess.run([sys.executable, "-B", str(script), url, timeout],
                                        capture_output=True, text=True, timeout=60)
        finally:
            server.shutdown()
        return result.returncode, result.stdout + result.stderr

    def test_a_model_that_answers_passes(self):
        code, out = self.run_check("answer")   # "Paris." : any case, punctuation around it
        self.assertEqual(code, 0, out)
        self.assertIn("France -> 'Paris.'", out)
        self.assertIn("Japan -> 'Tokyo.'", out)

    def test_a_canned_model_fails(self):
        code, out = self.run_check("canned")
        self.assertEqual(code, 1, out)
        self.assertIn("do not follow the prompts", out)

    def test_a_reply_that_repeats_the_prompt_fails(self):
        # The answer is never in the question, so an echo of the prompt cannot pass.
        code, out = self.run_check("parrot")
        self.assertEqual(code, 1, out)
        self.assertIn("do not follow the prompts", out)

    def test_a_reply_that_names_every_answer_fails(self):
        code, out = self.run_check("both")
        self.assertEqual(code, 1, out)

    def test_a_stream_without_its_stats_frame_fails(self):
        code, out = self.run_check("cut")
        self.assertEqual(code, 1, out)
        self.assertIn("without its stats frame", out)

    def test_a_stream_that_never_finishes_fails_at_the_deadline(self):
        # Status frames keep the socket busy, so only a wall-clock deadline ends it.
        started = time.monotonic()
        code, out = self.run_check("drip", timeout="2")
        self.assertEqual(code, 1, out)
        self.assertIn("no complete answer within 2 s", out)
        self.assertLess(time.monotonic() - started, 20)

    def test_it_sends_the_omni_controls_when_the_page_does(self):
        # The page sends omni_controls with every chat when it offers them, and the
        # server then imports the Omni stack: the preflight must take that path too.
        code, out = self.run_check("answer", {"features": {"thinking": True, "omni_controls": True}})
        self.assertEqual(code, 0, out)
        self.assertEqual(len(self.bodies), 2)
        for body in self.bodies:
            self.assertEqual(body["omni_controls"], {"use_planner_controls": True, "thinking": False})
            self.assertFalse(body["thinking"])
        self.assertIn("sending the page's Omni controls", out)

    def test_without_omni_controls_on_the_page_it_sends_a_plain_chat(self):
        for config in (None, {"features": {"thinking": True}}):
            code, out = self.run_check("answer", config)
            self.assertEqual(code, 0, out)
            self.assertTrue(self.bodies)
            for body in self.bodies:
                self.assertNotIn("omni_controls", body)
                self.assertEqual(set(body), {"messages", "thinking", "tools"})


def remote_function(name):
    """A function's definition, as it is in the remote script."""
    return re.search(r"^%s\(\) \{.*?^\}" % re.escape(name), deploy.REMOTE_SCRIPT, re.M | re.S).group(0)


class PayloadTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        repo = self.tmp / "repo"
        repo.mkdir()
        run = lambda *a: subprocess.run(["git", "-C", str(repo), *a], check=True, capture_output=True)  # noqa: E731
        run("init", "-q", "-b", "main")
        (repo / "a.txt").write_text("one\n", encoding="utf-8")
        run("add", "a.txt")
        run("-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-q", "-m", "first")
        self.repo = repo

    def test_payload_has_the_bundle_and_lf_only_scripts(self):
        out = self.tmp / "out"
        out.mkdir()
        with mock.patch.object(deploy, "REPO", self.repo):
            payload, commit = deploy.build_payload(out)
        head = subprocess.run(["git", "-C", str(self.repo), "rev-parse", "main"],
                              capture_output=True, text=True, check=True).stdout.strip()
        self.assertEqual(commit, head)
        scripts = ("chat_check.py", "remote_deploy.sh", "settings_compat.py")
        with tarfile.open(payload) as tar:
            self.assertEqual(sorted(tar.getnames()), sorted(scripts + ("helix.bundle",)))
            texts = {name: tar.extractfile(name).read() for name in scripts}
            bundle = tar.extractfile("helix.bundle").read(300)
        for name, text in texts.items():
            self.assertNotIn(b"\r", text, name)
        self.assertIn(("%s refs/heads/main" % head).encode(), bundle)

    @unittest.skipUnless(shutil.which("bash"), "bash is not installed")
    def test_the_remote_script_parses(self):
        # On stdin, not as a path: on Windows "bash" may be WSL's, which cannot read C:\ paths.
        result = subprocess.run(["bash", "-n"], input=deploy.REMOTE_SCRIPT.encode(), capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr.decode(errors="replace"))

    def test_the_remote_command_needs_no_quoting_and_keeps_the_exit_code(self):
        command = deploy.remote_command("0123abcd" * 5, "deploy", "check")
        self.assertNotIn('"', command)
        self.assertNotIn("'", command)
        self.assertTrue(command.rstrip().endswith("exit $rc"))
        self.assertIn("rm -rf $D", command)

    def test_remote_script_restarts_all_code_serving_units_on_deploy_rollback_and_undo(self):
        units = remote_function("also_units")
        for unit in ("helix-autonomy.service", "helix-omni-gateway.service",
                     "helix-split-brain-learner.service", "'helix-worker@*'"):
            self.assertIn(unit, units)
        self.assertIn('for u in "${units[@]}"; do restart_unit "$u"', deploy.REMOTE_SCRIPT)
        # deploy, rollback, and the undo script's body
        calls = re.findall(r"^\s*restart_code\b(?!\s*\(\))", deploy.REMOTE_SCRIPT, re.M)
        self.assertEqual(len(calls), 3)
        # the undo script asks for the running workers when it runs, not when it was written
        self.assertRegex(deploy.REMOTE_SCRIPT, r"declare -f [^\n]*also_units")

    def test_the_switch_is_the_last_point_a_closed_session_stops_the_deploy(self):
        script = deploy.REMOTE_SCRIPT
        head = script.split("D=$1", 1)[0]
        self.assertIn("trap '' PIPE\n", head)            # a closed session is a failed write, not death
        self.assertIn("trap session_gone HUP", head)
        switch = script.index('say "Switching:     ')
        committed = script.index("COMMITTED=1\n")
        merge = script.index("git merge --ff-only")
        self.assertLess(switch, committed)
        self.assertLess(committed, merge)
        self.assertIn("trap '' HUP", script[committed:merge])
        self.assertIn('lock || die "another deploy', script)
        # the live check needs a new process, not just a healthy port with the new page
        self.assertIn('[ "$pid" != "$1" ]', script)

    @unittest.skipUnless(shutil.which("bash"), "bash is not installed")
    def test_a_closed_session_stops_the_run_before_the_switch_and_not_from_it_on(self):
        # The script's own say/session_gone/die, writing to a pipe whose reader is gone.
        functions = "\n".join(remote_function(name) for name in ("say", "session_gone", "die"))
        for committed, reached, logged in (("0", False, "ABORT: the ssh session ended"),
                                          ("1", True, "(the ssh session has ended; carrying on")):
            with self.subTest(committed=committed):
                tmp = Path(tempfile.mkdtemp())
                self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
                (tmp / "inner.sh").write_bytes((
                    "trap 'echo $? >status' EXIT\ntrap '' PIPE\nLOG=deploy.log GONE=0 SWITCHED=0 COMMITTED=%s\n%s\n"
                    "sleep 1\nsay one\nsay two\necho reached >marker\n" % (committed, functions)).encode())
                subprocess.run(["bash", "-c", "bash inner.sh | true"], cwd=tmp, timeout=60)
                log = (tmp / "deploy.log").read_text(encoding="utf-8")
                self.assertIn(logged, log)
                # stopped at the first failed write; or on to the end, every line still in the log
                self.assertEqual(" two" in log, reached, log)
                self.assertEqual((tmp / "marker").exists(), reached, log)
                self.assertEqual((tmp / "status").read_text().strip(), "0" if reached else "1")

    def test_restarts_and_sudoers_are_probed_without_a_password_rule_listing(self):
        # `sudo -l CMD` also says yes for a rule that needs a password (an admin's own).
        self.assertNotIn("sudo -n -l", deploy.REMOTE_SCRIPT)
        self.assertIn('[ -n "$(sudo -n systemctl is-active "$1" 2>/dev/null)" ]', remote_function("sudo_free"))
        self.assertIn("sudo_free", remote_function("can_restart"))
        self.assertIn("sudo_free", remote_function("sudoers_applied"))

    def test_file_lists_take_any_name_and_see_renames(self):
        script = deploy.REMOTE_SCRIPT
        for listing in ('CHANGED < <(git diff -z --no-renames --name-only "$PREV" "$NEW")',
                        'ADDED < <(git diff -z --no-renames --name-only --diff-filter=A "$PREV" "$NEW")',
                        "EDITED < <(git diff -z --no-renames --name-only HEAD)"):
            self.assertIn("mapfile -d '' -t " + listing, script)
        self.assertIn("git merge --ff-only --no-overwrite-ignore", script)

    def test_git_is_asked_first_and_nothing_local_is_replaced_on_the_way_back(self):
        script = deploy.REMOTE_SCRIPT
        # git's own dry run of the fast-forward: before the preflight, and again right before the switch
        self.assertIn('git read-tree -n -m -u HEAD "$NEW"', remote_function("ff_check"))
        switch = script.index('say "Switching:     ')
        self.assertEqual(len(re.findall(r"^ff_check\b(?!\(\))", script[:switch], re.M)), 2)
        # in the way of a new file: untracked or ignored files, not a tracked folder becoming a file
        self.assertIn('ls-files -z --others -- "${ADDED[@]}"', script)
        # a failed merge is judged, and put back, by what changed on disk since just before it
        self.assertIn("path_state", remote_function("restore_tree"))
        self.assertIn("path_state", remote_function("unchanged"))
        # the undo never replaces an ignored local file; the rollback keeps a copy of each first
        self.assertIn("git checkout --quiet --no-overwrite-ignore -B main", script)
        self.assertNotIn('git reset --keep "$PREV"', script)
        self.assertIn("cp -a --parents", remote_function("rollback"))
        # only the preflight's own worktree is removed, never the Spark's own (no prune is run)
        self.assertIsNone(re.search(r"^\s*git\b[^#\n]*\bworktree prune", script, re.M))
        self.assertIn('worktree remove --force "$WT"', remote_function("stop_preflight"))

    def test_unit_files_are_listed_only_when_spark_deploy_would_install_them(self):
        # NOT APPLIED advises `spark_deploy.sh --no-pull`, so it may only list unit files that
        # script installs; no_pull_installs copies its rules. A unit file it never installs, or
        # only on a condition, must be a case there (a new one fails here until it is).
        script = (ROOT / "scripts" / "spark_deploy.sh").read_text(encoding="utf-8")
        installed = set(re.findall(r'install_unit "\$ROOT/(?:deploy/)?([^"]+)"', script))
        rules = remote_function("no_pull_installs") + remote_function("system_files")
        for case in ("llama-opt-*", "helix-split-brain-learner.service", "helix-sleep.service",
                     "helix-node-b-train.service", "helix-sleep.timer", "helix-node-b-train.timer"):
            self.assertIn(case, rules)
        units = [ROOT / "helix.service", *sorted((ROOT / "deploy").glob("*.service")),
                 *sorted((ROOT / "deploy").glob("*.timer"))]
        for path in units:
            with self.subTest(unit=path.name):
                self.assertTrue(path.name in installed or path.name.startswith("llama-opt-"),
                                "spark_deploy.sh never installs %s; give it a case in no_pull_installs" % path.name)
        # a plain --no-pull switches the opt-in timers off: the advice keeps each one that is on
        self.assertIn("--enable-$t", remote_function("no_pull_cmd"))

    @unittest.skipUnless(shutil.which("bash"), "bash is not installed")
    def test_a_process_started_a_moment_after_head_moved_runs_the_new_code(self):
        # Staleness compares a process's start with HEAD's last move, both to the hundredth of
        # a second, so a unit the deploy restarts right after its merge is on the new code. Only
        # reflog entries that moved HEAD count: a reset to HEAD (like git gc or git stash)
        # rewrites the reflog without moving it.
        functions = "\n".join(remote_function(name) for name in ("head_moved", "head_before", "proc_started"))
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        (tmp / "check.sh").write_bytes((functions + r'''
set -e
git init -q -b main repo && cd repo
c() { git -c user.name=t -c user.email=t@example.invalid commit -q --allow-empty -m "$1"; }
verdict() { awk -v s="$(proc_started "$1")" -v m="$(head_moved)" 'BEGIN { print (s != "" && m != "" && s >= m) ? "fresh" : "stale" }'; }
c one; one=$(git rev-parse HEAD)
sleep 100 & early=$!
trap 'kill $early ${late:-} 2>/dev/null' EXIT
sleep 1.5
c two
sleep 0.3
sleep 100 & late=$!
sleep 0.3
echo "moved: early=$(verdict $early) late=$(verdict $late)"
sleep 1.2
git reset -q --hard HEAD
echo "rewritten: early=$(verdict $early) late=$(verdict $late) before=$([ "$(head_before)" = "$one" ] && echo one || echo other)"
''').encode())
        result = subprocess.run(["bash", "check.sh"], cwd=tmp, capture_output=True, text=True, timeout=120)
        out = result.stdout + result.stderr
        self.assertEqual(result.returncode, 0, out)
        self.assertIn("moved: early=stale late=fresh", out)
        self.assertIn("rewritten: early=stale late=fresh before=one", out)

    def test_deploy_script_uses_spark_deploy_env_namespace(self):
        source = (ROOT / "scripts" / "spark_deploy_bundle.py").read_text(encoding="utf-8")
        self.assertNotIn("HELIX_DEPLOY_", source)
        self.assertIn("SPARK_DEPLOY_REPO", source)

    def test_settings_are_fixed_after_every_move_of_the_checkout(self):
        # forward deploy and automatic rollback use the payload's copy, the undo script its kept copy
        self.assertEqual(deploy.REMOTE_SCRIPT.count('settings_fix "$D/settings_compat.py"'), 2)
        self.assertEqual(deploy.REMOTE_SCRIPT.count('settings_fix "$KEEP/settings_compat.py"'), 1)


class InterruptingBuffer(io.BytesIO):
    """A screen that raises KeyboardInterrupt (Ctrl+C) once text containing `at` reaches it."""

    def __init__(self, at=None):
        super().__init__()
        self.at = at

    def write(self, data):
        written = super().write(data)
        if self.at is not None and self.at in self.getvalue():
            self.at = None
            raise KeyboardInterrupt
        return written


class RemoteRunTests(unittest.TestCase):
    """The PC side: ssh's output reaches the screen as it comes, and what it
    says at the end depends on how far the Spark side had got."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.payload = self.tmp / "payload.tar"
        self.payload.write_bytes(b"x" * 1000)

    def run_fake_ssh(self, code, lines=(), interrupt_at=None, linger=0):
        script = ("import sys, time\n"
                  "data = sys.stdin.buffer.read()\n"
                  "sys.stdout.write('password: '); sys.stdout.flush()\n"   # a prompt, no newline
                  "print('got %d bytes' % len(data)); sys.stdout.flush()\n"
                  + "".join("print(%r); sys.stdout.flush()\n" % line for line in lines)
                  + "time.sleep(%d)\n" % linger
                  + "sys.exit(%d)\n" % code)
        buffer = InterruptingBuffer(interrupt_at)
        screen = io.TextIOWrapper(buffer, encoding="utf-8")
        with mock.patch.object(sys, "stdout", screen):
            result = deploy.run_remote([sys.executable, "-c", script], self.payload)
        return result, buffer.getvalue().decode()

    def test_output_passes_through_and_the_stages_are_noticed(self):
        result, shown = self.run_fake_ssh(255, ["== HELIX bundle deploy on spark =="])
        self.assertEqual(result, (255, "checks"))
        self.assertIn("password: ", shown)
        self.assertIn("got 1000 bytes", shown)   # the payload went in on stdin
        result, _ = self.run_fake_ssh(0, ["== HELIX bundle deploy on spark ==", "Preflight:     ok",
                                          "Switching:     ~/helix to abc1234; from here ..."])
        self.assertEqual(result, (0, "switch"))

    def test_without_the_banner_the_spark_side_never_started(self):
        result, _ = self.run_fake_ssh(255)
        self.assertEqual(result, (255, "connect"))

    def test_ctrl_c_ends_ssh_and_says_how_far_the_spark_had_got(self):
        for lines, at, stage in ((["== HELIX bundle deploy on spark ==", "Preflight:     ok"], b"Preflight", "checks"),
                                 (["== HELIX bundle deploy on spark ==", "Switching:     ~/helix to abc1234"],
                                  b"Switching", "switch")):
            with self.subTest(stage=stage):
                started = time.monotonic()
                result, _ = self.run_fake_ssh(0, lines, interrupt_at=at, linger=60)
                self.assertEqual(result, (130, stage))
                self.assertLess(time.monotonic() - started, 30)   # ssh was ended, not waited for

    def test_what_each_exit_code_tells_the_person(self):
        host, say = "nollspark@spark", deploy.outcome
        self.assertIn("Nothing was changed", say(255, "connect", "deploy", host))
        before = say(255, "checks", "deploy", host)
        self.assertIn("If the Spark noticed, it stopped and changed nothing", before)
        self.assertIn("ssh nollspark@spark tail", before)
        after = say(255, "switch", "deploy", host)
        self.assertIn("carries on there by itself", after)
        self.assertNotIn("Nothing was changed", after)
        self.assertIn("Nothing was changed", say(130, "connect", "deploy", host))
        cancelled = say(130, "checks", "deploy", host)
        self.assertIn("If the Spark saw the connection end, it stops at its next step and changes nothing", cancelled)
        self.assertIn("if the link had dropped", cancelled)   # a dead link is not noticed there in time
        self.assertIn("ssh nollspark@spark tail", cancelled)
        self.assertIn("carries on there by itself", say(130, "switch", "deploy", host))
        self.assertIn("still run the old code", say(3, "switch", "deploy", host))
        self.assertIn(deploy.SPARK_URL, say(0, "switch", "deploy", host))
        self.assertEqual(say(0, "checks", "dry-run", host), "")
        self.assertEqual(say(1, "checks", "deploy", host), "")


# A stand-in for one HELIX version's settings registry: what the fixer imports.
FAKE_SETTINGS = '''
SETTINGS_FILE = "settings.json"
_BY_NAME = {
    "chat_temperature": {"name": "chat_temperature", "kind": "float", "scope": "runtime", "persistable": True},
    "open_registration": {"name": "open_registration", "kind": "bool", "scope": "runtime", "persistable": True},
    "smtp_password": {"name": "smtp_password", "kind": "str", "scope": "secret", "persistable": False},
}


def _coerce_value(entry, value):
    if entry["kind"] == "float":
        if type(value) not in (int, float) or not 0 <= value <= 2:
            raise ValueError("out of range")
        return float(value)
    if entry["kind"] == "bool":
        if type(value) is not bool:
            raise ValueError("not a bool")
        return value
    return str(value)
'''


class SettingsCompatTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        package = self.tmp / "code" / "qwen_learning"
        package.mkdir(parents=True)
        (package / "__init__.py").write_text("", encoding="utf-8")
        (package / "settings.py").write_text(FAKE_SETTINGS, encoding="utf-8")
        self.state = self.tmp / "state"
        self.state.mkdir()
        self.path = self.state / "settings.json"
        self.script = self.tmp / "settings_compat.py"
        self.script.write_text(deploy.SETTINGS_COMPAT, encoding="utf-8")

    def run_fix(self):
        env = dict(os.environ, PYTHONPATH=str(self.tmp / "code"))
        result = subprocess.run([sys.executable, "-B", str(self.script), str(self.state)],
                                capture_output=True, text=True, env=env, timeout=60)
        backups = sorted(self.state.glob("settings.json.before-deploy-fix-*"))
        return result.returncode, result.stdout + result.stderr, backups

    def write(self, overrides):
        self.path.write_text(json.dumps({"overrides": overrides, "version": 1}), encoding="utf-8")

    def test_settings_the_version_refuses_are_dropped_and_a_backup_kept(self):
        # unknown to this version, an invalid value, and a secret: each alone blocks every write
        self.write({"chat_temperature": 0.3, "omni_chat": True, "open_registration": "yes", "smtp_password": "x"})
        code, out, backups = self.run_fix()
        self.assertEqual(code, 0, out)
        self.assertEqual(json.loads(self.path.read_text(encoding="utf-8")),
                         {"overrides": {"chat_temperature": 0.3}, "version": 1})
        self.assertIn("removed omni_chat, open_registration, smtp_password", out)
        self.assertEqual(len(backups), 1, out)
        self.assertIn("omni_chat", json.loads(backups[0].read_text(encoding="utf-8"))["overrides"])

    def test_a_file_the_version_accepts_is_left_byte_for_byte(self):
        self.write({"chat_temperature": 0.3, "open_registration": True})
        before = self.path.read_bytes()
        code, out, backups = self.run_fix()
        self.assertEqual((code, out, backups), (0, "", []))
        self.assertEqual(self.path.read_bytes(), before)

    def test_no_settings_file_is_fine(self):
        self.assertEqual(self.run_fix(), (0, "", []))
        self.assertFalse(self.path.exists())

    def test_an_unreadable_file_is_reported_and_left_alone(self):
        self.path.write_text("{not json", encoding="utf-8")
        code, out, backups = self.run_fix()
        self.assertEqual((code, backups), (1, []), out)
        self.assertIn("could not read", out)
        self.assertEqual(self.path.read_text(encoding="utf-8"), "{not json")


class _Screen:
    """Context manager: a stand-in sys.stdout with a .buffer, as run_remote writes to it."""

    def __enter__(self):
        self.buffer = io.BytesIO()
        self._patch = mock.patch.object(sys, "stdout", io.TextIOWrapper(self.buffer, encoding="utf-8"))
        self._patch.start()
        return self

    def __exit__(self, *exc):
        self._patch.stop()


class PipeFedStdinTests(unittest.TestCase):
    """Regression: on Windows ssh.exe read 0 bytes when stdin was the payload's file handle, so the
    Spark's tar saw an empty stream ("This does not look like a tar archive"). stdin must be a pipe."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.payload = self.tmp / "payload.tar"

    def test_popen_is_given_a_pipe_and_the_whole_payload_is_written_then_closed(self):
        data = os.urandom(300_000) + b"tail"
        self.payload.write_bytes(data)
        done, written, popen_kwargs = threading.Event(), [], {}

        class Stdin:
            closed = False

            def write(self, block):
                written.append(bytes(block))

            def close(self):
                self.closed = True
                done.set()

        class Stdout:
            def read1(self, _n):
                return b""

            def close(self):
                pass

        class Proc:
            stdin, stdout = Stdin(), Stdout()

            def poll(self):
                return 0

            def wait(self):
                assert done.wait(10), "payload was never fed and closed"
                return 0

            def kill(self):
                pass

        def fake_popen(argv, **kwargs):
            popen_kwargs.update(kwargs)
            return Proc()

        with _Screen(), mock.patch.object(deploy.subprocess, "Popen", fake_popen):
            result = deploy.run_remote(["ssh", "host"], self.payload)
        self.assertEqual(result, (0, "connect"))
        self.assertIs(popen_kwargs["stdin"], subprocess.PIPE)          # a pipe, not a file object
        self.assertEqual(b"".join(written), data)                      # every byte, in order
        self.assertTrue(Proc.stdin.closed)                             # EOF so the remote tar finishes

    def test_a_large_payload_reaches_a_real_child_without_deadlock(self):
        size = 6 * 1024 * 1024
        self.payload.write_bytes(b"\x07" * size)
        script = ("import sys\nn = len(sys.stdin.buffer.read())\n"
                  "print('got %d bytes' % n); sys.stdout.flush()\n")
        with _Screen() as screen:
            result = deploy.run_remote([sys.executable, "-c", script], self.payload)
            sys.stdout.flush()
        self.assertEqual(result[0], 0)
        self.assertIn(f"got {size} bytes".encode(), screen.buffer.getvalue())

    def test_a_child_that_exits_without_reading_stdin_does_not_hang_or_raise(self):
        self.payload.write_bytes(b"\x01" * (6 * 1024 * 1024))
        started = time.monotonic()
        with _Screen():
            result = deploy.run_remote([sys.executable, "-c", "import sys; sys.exit(255)"], self.payload)
        self.assertEqual(result, (255, "connect"))
        self.assertLess(time.monotonic() - started, 30)


class PageMarkerTests(unittest.TestCase):
    """The preflight greps the page the new code serves for these ids. Regression: the hard-coded
    id="thinkBtn" had been removed from ui.html, so the preflight failed for every deploy."""

    UI = ROOT / "qwen_learning" / "ui.html"

    def hardcoded_markers(self):
        line = next(l for l in deploy.REMOTE_SCRIPT.splitlines() if l.startswith("MARKERS=("))
        return re.findall(r'id="([^"]+)"', line)

    def test_the_hardcoded_fallback_markers_are_in_the_current_ui_html(self):
        page = self.UI.read_text(encoding="utf-8")
        ids = self.hardcoded_markers()
        self.assertGreaterEqual(len(ids), 2)
        for marker in ids:
            self.assertTrue(f'id="{marker}"' in page, f"stale fallback marker {marker}: not in ui.html")
        self.assertNotIn("thinkBtn", ids)

    def test_markers_derived_from_the_current_ui_html_exist_in_it(self):
        page = self.UI.read_text(encoding="utf-8")
        ids = deploy.page_marker_ids(page)
        self.assertGreaterEqual(len(ids), 2)
        for marker in ids:
            self.assertTrue(f'id="{marker}"' in page, f"derived marker {marker} is not in ui.html")
            self.assertRegex(marker, r"^[A-Za-z][A-Za-z0-9_-]+$")   # safe inside bash single quotes
        self.assertEqual(ids, deploy.page_marker_ids(page))          # deterministic

    def test_a_page_without_buttons_yields_no_ids_so_the_fallback_stays(self):
        self.assertEqual(deploy.page_marker_ids("<html><body>no controls</body></html>"), ())
        self.assertEqual(deploy.page_marker_ids('<button id="only">x</button>'), ())

    def test_the_marker_line_is_replaced_exactly_once_or_left_alone(self):
        out = deploy.remote_script_with_markers(deploy.REMOTE_SCRIPT, ("aaa", "bbb", "ccc"))
        lines = [l for l in out.splitlines() if l.startswith("MARKERS=(")]
        self.assertEqual(len(lines), 1)
        self.assertEqual(re.findall(r'id="([^"]+)"', lines[0]), ["aaa", "bbb", "ccc"])
        self.assertEqual(deploy.remote_script_with_markers(deploy.REMOTE_SCRIPT, ()), deploy.REMOTE_SCRIPT)
        with self.assertRaises(SystemExit):
            deploy.remote_script_with_markers("echo no markers here\n", ("aaa",))

    @unittest.skipUnless(shutil.which("bash"), "bash not available")
    def test_the_generated_marker_line_is_valid_bash(self):
        out = deploy.remote_script_with_markers(deploy.REMOTE_SCRIPT, ("navToggle", "send"))
        line = next(l for l in out.splitlines() if l.startswith("MARKERS=("))
        probe = line + '\nfor m in "${MARKERS[@]}"; do printf "%s|" "$m"; done\n'
        # via stdin: on Windows `bash` is WSL's and mangles quotes in a -c argument
        result = subprocess.run(["bash"], input=probe.encode(), capture_output=True)
        self.assertEqual(result.stdout.decode(), 'id="navToggle"|id="send"|', result.stderr.decode(errors="replace"))

    def test_ids_are_read_from_the_deployed_commit_and_unreadable_ui_falls_back(self):
        page = b'<button id="alphaBtn">a</button><button id="midBtn">b</button><button id="zetaBtn">c</button>'
        good = subprocess.CompletedProcess([], 0, stdout=page, stderr=b"")
        with mock.patch.object(deploy.subprocess, "run", return_value=good) as run:
            ids = deploy.deployed_page_markers("abc1234")
        self.assertEqual(ids, ("alphaBtn", "midBtn", "zetaBtn"))
        self.assertIn("abc1234:qwen_learning/ui.html", run.call_args.args[0])
        bad = subprocess.CompletedProcess([], 128, stdout=b"", stderr=b"fatal")
        with mock.patch.object(deploy.subprocess, "run", return_value=bad):
            self.assertEqual(deploy.deployed_page_markers("abc1234"), ())


if __name__ == "__main__":
    unittest.main()
