"""CPU-only tests for `scripts/bench_watchdog.py` using fake process/HTTP/clock (never touches :8000 or the GPU)."""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("bench_watchdog_under_test", REPO_ROOT / "scripts" / "bench_watchdog.py")
wd = importlib.util.module_from_spec(_spec)  # type: ignore[arg-type]
sys.modules["bench_watchdog_under_test"] = wd
_spec.loader.exec_module(wd)  # type: ignore[union-attr]

PY = r"C:\Users\natha\miniforge3\python.exe"
SERVER_CMD = f'"{wd.VENV_PYTHON}" scripts/serve_compressed_5090.py --host 127.0.0.1 --port 8000 --device cuda:0'
BENCH_CMD = f'"{PY}" -u scripts/run_official_qwen4_benchmarks.py --suites gpqa_diamond --checkpoint state/benchmarks/full_e8_iqhq_checkpoint.jsonl'


class FakePopen:
    def __init__(self, pid: int, rc: int | None = None) -> None:
        self.pid, self.returncode = pid, rc

    def poll(self) -> int | None:
        return self.returncode


class FakeOps:
    def __init__(self) -> None:
        self.procs: dict[int, wd.Proc] = {}
        self.next_pid = 1000
        self.killed: list[int] = []
        self.spawned: list[dict[str, Any]] = []
        self.popens: dict[int, FakePopen] = {}

    def add(self, cmd: str, ppid: int = 1) -> int:
        self.next_pid += 1
        self.procs[self.next_pid] = wd.Proc(self.next_pid, ppid, cmd)
        return self.next_pid

    def list_processes(self) -> list[Any]:
        return list(self.procs.values())

    def port_listener(self, port: int) -> int | None:
        for p in self.procs.values():
            if "serve_compressed_5090.py" in p.cmdline:
                return p.pid
        return None

    def kill_tree(self, pid: int) -> None:
        self.killed.append(pid)
        todo = [pid]
        while todo:
            cur = todo.pop()
            self.procs.pop(cur, None)
            todo += [p.pid for p in list(self.procs.values()) if p.ppid == cur]

    def spawn(self, argv: list[str], *, cwd: Path, env: dict[str, str], out_path: Path, err_path: Path) -> FakePopen:
        cmd = " ".join(f'"{a}"' if i == 0 else a for i, a in enumerate(argv))
        pid = self.add(cmd)
        self.spawned.append({"argv": argv, "cwd": cwd, "env": env, "out": out_path, "err": err_path, "pid": pid})
        self.popens[pid] = FakePopen(pid)
        return self.popens[pid]


class FakeHttp:
    def __init__(self) -> None:
        self.health: Any = {"status": "ok", "vram_allocated_mb": 28000.0}
        self.smoke: tuple[int, dict[str, Any]] = (200, {"choices": [{"message": {"content": "391"}}]})
        self.posts: list[dict[str, Any]] = []

    health_fn: Any = None

    def get_json(self, url: str, timeout: float) -> dict[str, Any]:
        if self.health_fn is not None:
            return self.health_fn()
        if isinstance(self.health, Exception):
            raise self.health
        return self.health

    def post_json(self, url: str, body: dict[str, Any], timeout: float) -> tuple[int, dict[str, Any]]:
        self.posts.append(body)
        return self.smoke


class Env:
    def __init__(self, td: str, **cfg_kw: Any) -> None:
        repo = Path(td)
        logs = repo / "state" / "benchmarks" / "logs"
        ck = repo / "state" / "benchmarks" / "full_e8_iqhq_checkpoint.jsonl"
        ck.parent.mkdir(parents=True, exist_ok=True)
        ck.write_text("", encoding="utf-8")
        self.cfg = wd.Config(
            repo=repo, checkpoint=ck, log_path=logs / "watchdog.log", lock_path=logs / "watchdog.lock",
            state_path=logs / "watchdog_state.json", alert_path=logs / "ALERT.txt",
            results_json=repo / "state" / "benchmarks" / "full_e8_iqhq_results.json", **cfg_kw,
        )
        self.ops, self.http = FakeOps(), FakeHttp()
        self.t = 1_000_000.0
        self.srv = self.ops.add(SERVER_CMD)
        self.bench = self.ops.add(BENCH_CMD)
        self.w = wd.Watchdog(self.cfg, self.ops, self.http, clock=lambda: self.t, sleep=self._sleep, echo=False)
        self.w.state["server_roots"] = [self.srv]
        self.w.state["bench_roots"] = [self.bench]

    def _sleep(self, s: float) -> None:
        self.t += s

    def append_rows(self, rows: list[dict[str, Any]]) -> None:
        with open(self.cfg.checkpoint, "a", encoding="utf-8", newline="\n") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")

    def log_text(self) -> str:
        return self.cfg.log_path.read_text(encoding="utf-8") if self.cfg.log_path.exists() else ""


OK_ROW = {"suite": "math500", "item_id": "a", "passed": True, "error": None, "reason": "exact"}
ERR_ROW = {"suite": "math500", "item_id": "b", "passed": False, "error": "HTTPError: HTTP Error 500", "reason": "request_error:HTTPError"}


class WatchdogTests(unittest.TestCase):
    def test_healthy_run_takes_no_action(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            e = Env(td)
            e.w.tick()  # sets checkpoint offset baseline
            e.append_rows([OK_ROW])
            self.assertEqual(e.w.tick(), "ok")
            self.assertEqual(e.ops.killed, [])
            self.assertEqual(e.ops.spawned, [])
            self.assertIn("new_rows=1", e.log_text())

    def test_bench_exit_nonzero_triggers_full_recovery_in_order(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            e = Env(td)
            e.w.tick()
            e.ops.procs.pop(e.bench)  # bench died (no Popen known, no results file)
            self.assertEqual(e.w.tick(), "recovered")
            self.assertEqual(e.ops.killed[-1], e.srv)
            self.assertEqual(len(e.ops.spawned), 2)
            srv, bench = e.ops.spawned
            self.assertIn("scripts/serve_compressed_5090.py", " ".join(srv["argv"]))
            self.assertNotIn("CUDA_VISIBLE_DEVICES", srv["env"])
            self.assertEqual(srv["env"]["PYTORCH_CUDA_ALLOC_CONF"], "max_split_size_mb:128,garbage_collection_threshold:0.8")
            self.assertTrue(str(srv["out"]).endswith(".out.log") and "server_8000_" in str(srv["out"]))
            self.assertEqual(bench["argv"], wd.bench_argv(wd.BENCH_PYTHON, retry_errors=True))
            self.assertIn("--retry-errors", bench["argv"])
            self.assertEqual(bench["env"]["CUDA_VISIBLE_DEVICES"], "-1")
            self.assertEqual(e.http.posts[0]["max_tokens"], 64)  # smoke happened before bench
            self.assertEqual(e.w.state["bench_roots"], [bench["pid"]])
            self.assertEqual(e.w.state["server_roots"], [srv["pid"]])
            self.assertEqual(len(e.w.state["recovery_times"]), 1)

    def test_three_new_error_rows_trigger_recovery_but_two_do_not(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            e = Env(td)
            e.w.tick()
            e.append_rows([ERR_ROW, ERR_ROW])
            self.assertEqual(e.w.tick(), "ok")
            e.append_rows([ERR_ROW])
            self.assertEqual(e.w.tick(), "recovered")
            self.assertIn("new_request_error_rows=3", e.log_text())

    def test_stall_over_30_minutes_triggers_recovery(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            e = Env(td)
            e.w.tick()
            e.t += 29 * 60
            self.assertEqual(e.w.tick(), "ok")
            e.t += 2 * 60
            self.assertEqual(e.w.tick(), "recovered")
            self.assertIn("stalled_no_new_rows", e.log_text())

    def test_health_down_three_ticks_triggers_recovery(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            e = Env(td)

            def health() -> dict[str, Any]:
                if e.ops.spawned:  # the relaunched server is healthy
                    return {"status": "ok", "vram_allocated_mb": 25000.0}
                raise ConnectionRefusedError("down")

            e.http.health_fn = health
            self.assertEqual(e.w.tick(), "ok")
            self.assertEqual(e.w.tick(), "ok")
            self.assertEqual(e.w.tick(), "recovered")
            self.assertIn("server_health_down_x3", e.log_text())

    def test_foreign_server_or_bench_means_no_action_only_alert(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            e = Env(td)
            e.ops.add(SERVER_CMD)  # second server we did not launch
            e.ops.procs.pop(e.bench)  # and the bench is also gone -> would normally recover
            self.assertEqual(e.w.tick(), "foreign")
            self.assertEqual(e.ops.killed, [])
            self.assertEqual(e.ops.spawned, [])
            self.assertIn("[ALERT] REFUSING TO ACT", e.log_text())
        with tempfile.TemporaryDirectory() as td:
            e = Env(td)
            e.ops.add(BENCH_CMD)  # a duplicate benchmark on our checkpoint
            self.assertEqual(e.w.tick(), "foreign")
            self.assertEqual(e.ops.spawned, [])

    def test_powershell_wrapper_mentioning_script_is_not_a_process_match(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            e = Env(td)
            e.ops.add('powershell.exe -Command "Get-CimInstance | ? { $_.CommandLine -match \'serve_compressed_5090.py --port 8000\' }"')
            self.assertEqual(e.w.tick(), "ok")

    def test_recovery_cap_then_stop_with_alert_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            e = Env(td, max_recoveries=6)
            e.w.tick()
            for i in range(6):
                e.ops.procs.pop(e.w.state["bench_roots"][0], None)
                self.assertEqual(e.w.tick(), "recovered", f"recovery {i + 1}")
            e.ops.procs.pop(e.w.state["bench_roots"][0], None)
            spawned_before = len(e.ops.spawned)
            self.assertEqual(e.w.tick(), "capped")
            self.assertEqual(len(e.ops.spawned), spawned_before)
            self.assertTrue(e.cfg.alert_path.exists())
            self.assertIn("[CRITICAL] RECOVERY CAP REACHED", e.log_text())

    def test_clean_finish_exits_without_recovery(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            e = Env(td)
            e.ops.procs.pop(e.bench)
            e.w.popens[e.bench] = FakePopen(e.bench, rc=0)
            self.assertEqual(e.w.tick(), "done")
            self.assertEqual(e.ops.spawned, [])

    def test_nonzero_exit_code_is_not_a_clean_finish(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            e = Env(td)
            e.ops.procs.pop(e.bench)
            e.w.popens[e.bench] = FakePopen(e.bench, rc=75)
            self.assertEqual(e.w.tick(), "recovered")

    def test_smoke_failure_does_not_relaunch_bench(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            e = Env(td)
            e.http.smoke = (500, {"error": "oom"})
            e.ops.procs.pop(e.bench)
            self.assertEqual(e.w.tick(), "recovery_failed")
            self.assertEqual(len(e.ops.spawned), 1)  # server only
            self.assertIn("smoke test failed", e.log_text())

    def test_single_instance_lock(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            e = Env(td)
            other = e.ops.add("python scripts/bench_watchdog.py --interval 120")
            e.cfg.lock_path.parent.mkdir(parents=True, exist_ok=True)
            e.cfg.lock_path.write_text(f"{other} x\n", encoding="utf-8")
            self.assertEqual(e.w.run(once=True), wd.EXIT_LOCKED)
            # stale lock (pid not running) is taken over
            e.ops.procs.pop(other)
            self.assertEqual(e.w.run(once=True), wd.EXIT_OK)
            self.assertFalse(e.cfg.lock_path.exists())

    def test_takeover_adopts_everything_then_switches_over(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            e = Env(td)
            e.w.state["server_roots"] = []
            e.w.state["bench_roots"] = []
            old_srv, old_bench = e.srv, e.bench
            self.assertEqual(e.w.run(takeover=True, once=True), wd.EXIT_OK)
            self.assertIn(old_srv, e.ops.killed)
            self.assertIn(old_bench, e.ops.killed)
            self.assertEqual(len(e.ops.spawned), 2)
            self.assertEqual(e.w.state["recovery_times"], [])  # operator switchover is not counted

    def test_checkpoint_rewritten_smaller_is_survived(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            e = Env(td)
            e.append_rows([OK_ROW, OK_ROW, ERR_ROW])
            e.w.tick()
            e.cfg.checkpoint.write_text("", encoding="utf-8")  # another agent stripped the file
            self.assertEqual(e.w.tick(), "ok")
            self.assertIn("checkpoint shrank", e.log_text())

    def test_recipes_match_captured_live_commandlines(self) -> None:
        live_bench = (
            "-u scripts/run_official_qwen4_benchmarks.py --suites gpqa_diamond,math500,humaneval,mmlu_pro,ifeval "
            "--limit 0 --resume --checkpoint state/benchmarks/full_e8_iqhq_checkpoint.jsonl --output-json "
            "state/benchmarks/full_e8_iqhq_results.json --output-md state/benchmarks/full_e8_iqhq_report.md "
            "--url http://127.0.0.1:8000 --model qwen4-35b-a3b --track compressed_v1 --max-tokens 0 "
            "--thinking-preset --timeout-s 600"
        ).split()
        self.assertEqual(wd.bench_argv(PY, retry_errors=False)[1:], live_bench)
        with_retry = wd.bench_argv(PY, retry_errors=True)
        self.assertEqual(with_retry.index("--retry-errors"), with_retry.index("--resume") + 1)
        repo = Path(r"C:\code\HELIX-v0.3")
        live_server = (
            r"scripts/serve_compressed_5090.py --model-dir C:\code\HELIX-v0.3\state\compressed\Qwen4-35B-A3B-E8-IQHQ "
            "--host 127.0.0.1 --port 8000 --device cuda:0 --model-id qwen4-35b-a3b --kv-tier 10b --hardware-profile auto "
            r"--vram-cap-fraction 0.92 --skip-verify --state-dir C:\code\HELIX-v0.3\state\local-5090\eagle_state "
            r"--eagle-state-dir C:\code\HELIX-v0.3\state\local-5090\eagle_state --fp8-backbone auto --cuda-graph auto "
            "--tree-spec auto --eagle-draft auto --eagle-v2 auto --deltanet-mega-cubin auto --eagle-spectral-warmstart auto "
            "--ple-burst8-engine auto --moe-3tier-dispatcher auto --iqhq-speedpack auto --flash-prefill-gqa256 auto "
            "--markov-l2-pin auto --precond-lmhead-bnb auto --fused-fp8-multi-proj auto --tree-verify-commit-cubin auto "
            "--hlx-ir-supercompiler auto --ple-uva-direct auto --ingest-prefill-turbo auto --fp8-tc-mma-gemm auto "
            "--pdl-layer-pipeline auto --burst8-spec-controller auto --elastic-vram-uva auto --hlx-v5-compiler auto"
        ).split()
        self.assertEqual(wd.server_argv(repo)[1:], live_server)


if __name__ == "__main__":
    unittest.main()
