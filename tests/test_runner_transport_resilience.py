"""CPU-only tests: official-benchmark runner survives 5xx/transport errors without grading them.

Uses the loopback `tests/_fake_llm_server.py`; never touches :8000.
"""
from __future__ import annotations

import ast
import importlib.util
import io
import json
import subprocess
import sys
import tempfile
import unittest
import urllib.error
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _fake_llm_server import FakeLLM, dead_url, oa_reply  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "run_official_qwen4_benchmarks.py"


def _load():
    spec = importlib.util.spec_from_file_location("runner_under_test", SCRIPT_PATH)
    mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    sys.modules["runner_under_test"] = mod
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


runner = _load()
MSGS = [{"role": "user", "content": "hi"}]
GOOD = oa_reply("\\boxed{A}", reasoning="r")
OOM_500 = (500, {"error": {"message": "Inference error: OutOfMemoryError: CUDA out of memory"}})


class _Seq:
    """Fake reply function: first `n_fail` POSTs -> `fail`, afterwards `GOOD`."""

    def __init__(self, n_fail: int, fail=OOM_500):
        self.n_fail, self.fail, self.n = n_fail, fail, 0

    def __call__(self, path, body):
        self.n += 1
        return self.fail if self.n <= self.n_fail else GOOD


def _good_reply():
    return runner.ChatReply(content="\\boxed{A}", reasoning_content="", elapsed_s=0.1, prompt_tokens=1,
                            completion_tokens=1, finish_reason="stop")


class ResilientCallTests(unittest.TestCase):
    def _call(self, srv_url: str, *, alive: bool = True, **kw):
        sleeps: list[float] = []
        logs: list[str] = []
        health_calls: list[str] = []

        def health(u: str):
            health_calls.append(u)
            return {"alive": alive}

        reply = None
        err = None
        try:
            reply = runner.call_openai_chat_resilient(
                srv_url, "m", MSGS, timeout_s=10, sleep_fn=sleeps.append, health_fn=health, log_fn=logs.append, **kw,
            )
        except Exception as exc:  # noqa: BLE001
            err = exc
        return reply, err, sleeps, logs, health_calls

    def test_5xx_then_success_backs_off_checks_health_and_logs_body(self) -> None:
        seq = _Seq(2)
        srv = FakeLLM(seq)
        try:
            reply, err, sleeps, logs, health = self._call(srv.url)
        finally:
            srv.close()
        self.assertIsNone(err)
        self.assertEqual(reply.content, "\\boxed{A}")
        self.assertEqual(sleeps, [5.0, 10.0])
        self.assertEqual(len(health), 2)  # /health checked between tries
        self.assertTrue(any("OutOfMemoryError" in line for line in logs), logs)  # response body logged
        self.assertEqual(seq.n, 3)

    def test_persistent_5xx_raises_transport_failure_after_full_schedule(self) -> None:
        seq = _Seq(10**6)
        srv = FakeLLM(seq)
        try:
            reply, err, sleeps, logs, _ = self._call(srv.url)
        finally:
            srv.close()
        self.assertIsInstance(err, runner.TransportFailure)
        self.assertEqual(sleeps, [5.0, 10.0, 20.0, 40.0, 80.0])
        self.assertEqual(seq.n, 6)  # 1 try + 5 retries
        self.assertIn("CUDA out of memory", str(err))

    def test_unhealthy_server_is_waited_for_between_tries(self) -> None:
        srv = FakeLLM(_Seq(1))
        try:
            reply, err, sleeps, logs, health = self._call(srv.url, alive=False, health_wait_s=10.0)
        finally:
            srv.close()
        self.assertIsNone(err)
        self.assertEqual(sleeps[0], 5.0)
        self.assertGreaterEqual(len(sleeps), 3)  # 5s backoff + at least two 5s health waits
        self.assertTrue(any("/health not ready" in line for line in logs))

    def test_connection_refused_is_transport_failure(self) -> None:
        sleeps: list[float] = []
        with self.assertRaises(runner.TransportFailure):
            runner.call_openai_chat_resilient(
                dead_url(), "m", MSGS, timeout_s=5, transport_retries=2, backoff_base_s=0.001,
                sleep_fn=sleeps.append, health_fn=lambda u: {"alive": True}, log_fn=lambda s: None,
            )
        self.assertEqual(len(sleeps), 2)

    def test_4xx_is_not_transport_and_propagates_for_grading(self) -> None:
        srv = FakeLLM((400, {"error": "bad request"}))
        try:
            reply, err, sleeps, logs, _ = self._call(srv.url, retries=0)
        finally:
            srv.close()
        self.assertIsInstance(err, urllib.error.HTTPError)
        self.assertEqual(err.code, 400)
        self.assertEqual(sleeps, [])

    def test_classifier(self) -> None:
        def mk(c: int):
            return urllib.error.HTTPError("u", c, "m", {}, io.BytesIO(b"x"))

        self.assertTrue(runner.is_transport_error(mk(500)))
        self.assertTrue(runner.is_transport_error(mk(503)))
        self.assertFalse(runner.is_transport_error(mk(400)))
        self.assertTrue(runner.is_transport_error(ConnectionResetError()))
        self.assertTrue(runner.is_transport_error(urllib.error.URLError("refused")))
        self.assertFalse(runner.is_transport_error(RuntimeError("transient connection reset")))
        self.assertFalse(runner.is_transport_error(ValueError("bad json")))


def _rows(n: int):
    return [
        {"Question": f"Q{i}\nx", "Correct Answer": "a", "Incorrect Answer 1": "b",
         "Incorrect Answer 2": "c", "Incorrect Answer 3": "d", "Record ID": f"rec{i}"}
        for i in range(n)
    ]


class NeverRecordTests(unittest.TestCase):
    def test_raw_5xx_from_any_caller_is_never_a_graded_record(self) -> None:
        def caller(msgs):
            raise urllib.error.HTTPError("u", 500, "Internal Server Error", {}, io.BytesIO(b"oom"))

        with self.assertRaises(runner.TransportFailure):
            runner.evaluate_single_item(
                track="compressed_v1", suite="gpqa_diamond", row=_rows(1)[0], item_index=0, caller=caller,
            )

    def test_failed_items_stay_unrecorded_rerun_on_resume_and_stop_after_n(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ck = Path(td) / "ck.jsonl"
            store = runner.CheckpointStore(ck)
            state = {"consecutive": 0, "skipped": []}
            calls: list[int] = []
            down = {"on": True}

            def caller(msgs):
                calls.append(len(calls))
                if down["on"]:
                    raise runner.TransportFailure("HTTP Error 500")
                return _good_reply()

            rows = _rows(12)
            with redirect_stderr(io.StringIO()):
                with self.assertRaises(runner.TooManyConsecutiveFailures):
                    runner.run_suite_resumable(
                        track="compressed_v1", suite="gpqa_diamond", rows=rows, checkpoint=store, caller=caller,
                        max_consecutive_failures=8, failure_state=state,
                    )
            self.assertEqual(len(calls), 8)
            self.assertEqual(len(state["skipped"]), 8)
            self.assertFalse(ck.exists() and ck.read_text().strip(), "no transport failure may be checkpointed")

            # server back: --resume re-runs exactly those items (nothing was recorded)
            down["on"] = False
            store2 = runner.CheckpointStore(ck)
            store2.load_existing()
            res = runner.run_suite_resumable(
                track="compressed_v1", suite="gpqa_diamond", rows=rows, checkpoint=store2, caller=caller,
            )
            self.assertEqual(len(res), 12)
            self.assertTrue(all(r["error"] is None for r in res))
            self.assertEqual(len(ck.read_text().strip().splitlines()), 12)

    def test_success_resets_consecutive_counter(self) -> None:
        pattern = iter([False, False, True, False, False, True, False])  # True = ok
        with tempfile.TemporaryDirectory() as td:
            store = runner.CheckpointStore(Path(td) / "ck.jsonl")

            def caller(msgs):
                if next(pattern):
                    return _good_reply()
                raise runner.TransportFailure("503")

            state = {"consecutive": 0, "skipped": []}
            with redirect_stderr(io.StringIO()):
                res = runner.run_suite_resumable(
                    track="compressed_v1", suite="gpqa_diamond", rows=_rows(7), checkpoint=store, caller=caller,
                    max_consecutive_failures=3, failure_state=state,
                )
            self.assertEqual(len(res), 2)
            self.assertEqual(len(state["skipped"]), 5)


class CliEndToEndTests(unittest.TestCase):
    def _run(self, srv_url: str, td: str, *extra: str) -> tuple[int, str, str, Path]:
        ck = Path(td) / "ck.jsonl"
        argv = [
            "--root", str(REPO_ROOT), "--suites", "gpqa_diamond", "--limit", "4", "--resume",
            "--checkpoint", str(ck), "--output-json", str(Path(td) / "r.json"), "--output-md", str(Path(td) / "r.md"),
            "--url", srv_url, "--model", "m", "--track", "compressed_v1", "--max-tokens", "0",
            "--thinking-preset", "--timeout-s", "20", "--transport-backoff-base-s", "0.001",
            *extra,
        ]
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            rc = runner.main(argv)
        return rc, out.getvalue(), err.getvalue(), ck

    def test_server_down_exits_75_with_nothing_recorded(self) -> None:
        srv = FakeLLM(OOM_500, get_routes={"/health": (200, {"status": "ok"})})
        try:
            with tempfile.TemporaryDirectory() as td:
                rc, _, err, ck = self._run(srv.url, td, "--transport-retries", "1", "--max-consecutive-failures", "2")
                self.assertEqual(rc, 75)
                self.assertEqual(rc, runner.EXIT_TOO_MANY_TRANSPORT_FAILURES)
                self.assertIn("OutOfMemoryError", err)
                self.assertIn("[runner][FATAL]", err)
                self.assertFalse(ck.exists() and ck.read_text().strip())
        finally:
            srv.close()

    def test_transient_5xx_recovers_all_items_graded_clean(self) -> None:
        seq = _Seq(3)
        srv = FakeLLM(seq, get_routes={"/health": (200, {"status": "ok"})})
        try:
            with tempfile.TemporaryDirectory() as td:
                rc, _, err, ck = self._run(srv.url, td, "--transport-retries", "5")
                self.assertEqual(rc, 0, err)
                rows = [json.loads(line) for line in ck.read_text().splitlines() if line.strip()]
                self.assertEqual(len(rows), 4)
                self.assertTrue(all(r["error"] is None for r in rows))
        finally:
            srv.close()


class GradingUntouchedTests(unittest.TestCase):
    def test_only_transport_related_functions_differ_from_head(self) -> None:
        """Every pre-existing function/class outside the transport-robustness set is byte-identical to `git HEAD`.

        Skipped once HEAD itself contains the transport-robustness change (then there is nothing to compare).
        """
        try:
            head = subprocess.run(
                ["git", "show", "HEAD:scripts/run_official_qwen4_benchmarks.py"],
                cwd=REPO_ROOT, capture_output=True, check=True, timeout=30,
            ).stdout.decode("utf-8")
        except Exception as exc:  # noqa: BLE001
            self.skipTest(f"git unavailable: {exc}")
        now = SCRIPT_PATH.read_text(encoding="utf-8")

        def defs(src: str) -> dict[str, str]:
            tree = ast.parse(src)
            return {
                n.name: ast.get_source_segment(src, n) or ""
                for n in tree.body
                if isinstance(n, (ast.FunctionDef, ast.ClassDef))
            }

        h, n = defs(head), defs(now)
        allowed = {"evaluate_single_item", "run_suite_resumable", "build_arg_parser", "main"}
        for name, src in h.items():
            if name in allowed:
                continue
            self.assertIn(name, n, f"{name} removed")
            self.assertEqual(src, n[name], f"{name} changed")


if __name__ == "__main__":
    unittest.main()
