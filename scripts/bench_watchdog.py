#!/usr/bin/env python
"""Night watchdog for the PC :8000 server + official Qwen4 benchmark run (stdlib only, Windows-first).

Every `--interval` seconds (default 120) it checks:
  * the benchmark process family (alive? exit status?),
  * the server `/health` (allocated MiB vs the VRAM cap; N consecutive failures => down),
  * the checkpoint tail (new `request_error` rows; no new rows for `--stall-minutes`).
When degraded it runs ONE recovery: stop bench -> stop server -> relaunch server with the exact recipe (logs to
file) -> wait for /health -> smoke request -> relaunch bench with the exact commandline + `--retry-errors`.

Safety:
  * single-instance lock; append-only log `state/benchmarks/logs/watchdog.log`;
  * at most `--max-recoveries` (6) recoveries per rolling 12 h, then it stops and writes WATCHDOG_ALERT.txt;
  * REFUSES to act (log + alert, no fighting) if it sees a server/bench on :8000 / the checkpoint that it did not
    launch. `--takeover` is the one explicit operator override: it adopts every matching process as its own.

Never imports torch / touches the GPU itself. No credentials are read or written.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

EXIT_OK = 0
EXIT_LOCKED = 1
EXIT_RECOVERY_CAP = 2

SERVER_SCRIPT = "serve_compressed_5090.py"
BENCH_SCRIPT = "run_official_qwen4_benchmarks.py"

VENV_PYTHON = r"C:\Users\natha\.venvs\helix-blackwell\Scripts\python.exe"
BENCH_PYTHON = r"C:\Users\natha\miniforge3\python.exe"


def server_argv(repo: Path, python_exe: str = VENV_PYTHON) -> list[str]:
    """Exact server recipe (captured from the live :8000 process; cwd = repo)."""
    auto = [
        "--fp8-backbone", "--cuda-graph", "--tree-spec", "--eagle-draft", "--eagle-v2", "--deltanet-mega-cubin",
        "--eagle-spectral-warmstart", "--ple-burst8-engine", "--moe-3tier-dispatcher", "--iqhq-speedpack",
        "--flash-prefill-gqa256", "--markov-l2-pin", "--precond-lmhead-bnb", "--fused-fp8-multi-proj",
        "--tree-verify-commit-cubin", "--hlx-ir-supercompiler", "--ple-uva-direct", "--ingest-prefill-turbo",
        "--fp8-tc-mma-gemm", "--pdl-layer-pipeline", "--burst8-spec-controller", "--elastic-vram-uva",
        "--hlx-v5-compiler",
    ]
    state = str(repo / "state" / "local-5090" / "eagle_state")
    argv = [
        python_exe, f"scripts/{SERVER_SCRIPT}",
        "--model-dir", str(repo / "state" / "compressed" / "Qwen4-35B-A3B-E8-IQHQ"),
        "--host", "127.0.0.1", "--port", "8000", "--device", "cuda:0", "--model-id", "qwen4-35b-a3b",
        "--kv-tier", "10b", "--hardware-profile", "auto", "--vram-cap-fraction", "0.92", "--skip-verify",
        "--state-dir", state, "--eagle-state-dir", state,
    ]
    for flag in auto:
        argv += [flag, "auto"]
    return argv


def bench_argv(python_exe: str = BENCH_PYTHON, *, retry_errors: bool = True) -> list[str]:
    """Exact benchmark recipe (+ `--retry-errors`); cwd = repo, `CUDA_VISIBLE_DEVICES=-1`."""
    argv = [
        python_exe, "-u", f"scripts/{BENCH_SCRIPT}",
        "--suites", "gpqa_diamond,math500,humaneval,mmlu_pro,ifeval", "--limit", "0", "--resume",
    ]
    if retry_errors:
        argv.append("--retry-errors")
    argv += [
        "--checkpoint", "state/benchmarks/full_e8_iqhq_checkpoint.jsonl",
        "--output-json", "state/benchmarks/full_e8_iqhq_results.json",
        "--output-md", "state/benchmarks/full_e8_iqhq_report.md",
        "--url", "http://127.0.0.1:8000", "--model", "qwen4-35b-a3b", "--track", "compressed_v1",
        "--max-tokens", "0", "--thinking-preset", "--timeout-s", "600",
    ]
    return argv


@dataclass
class Config:
    repo: Path
    checkpoint: Path
    log_path: Path
    lock_path: Path
    state_path: Path
    alert_path: Path
    results_json: Path
    server_url: str = "http://127.0.0.1:8000"
    port: int = 8000
    interval_s: float = 120.0
    stall_minutes: float = 30.0
    error_threshold: int = 3
    max_recoveries: int = 6
    recovery_window_s: float = 12 * 3600.0
    health_fail_threshold: int = 3
    health_timeout_s: float = 30.0
    vram_cap_mib: float = 29975.0  # 0.92 * 31.82 GiB
    server_ready_timeout_s: float = 420.0
    smoke_timeout_s: float = 300.0
    kill_wait_s: float = 45.0
    server_python: str = VENV_PYTHON
    bench_python: str = BENCH_PYTHON
    model: str = "qwen4-35b-a3b"


# --------------------------------------------------------------------------------------------------------------------
# Process / HTTP abstraction (real implementations below; tests inject fakes)
# --------------------------------------------------------------------------------------------------------------------

@dataclass
class Proc:
    pid: int
    ppid: int
    cmdline: str


class RealOps:
    """Windows process operations via PowerShell/CIM, `taskkill` and `subprocess` (all stdlib)."""

    def list_processes(self) -> list[Proc]:
        cmd = [
            "powershell.exe", "-NoLogo", "-NoProfile", "-NonInteractive", "-Command",
            "Get-CimInstance Win32_Process | Select-Object ProcessId,ParentProcessId,CommandLine | ConvertTo-Json -Compress",
        ]
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=60).stdout.strip()
        if not out:
            return []
        data = json.loads(out)
        if isinstance(data, dict):
            data = [data]
        return [Proc(int(d["ProcessId"]), int(d.get("ParentProcessId") or 0), str(d.get("CommandLine") or "")) for d in data]

    def port_listener(self, port: int) -> int | None:
        cmd = [
            "powershell.exe", "-NoLogo", "-NoProfile", "-NonInteractive", "-Command",
            f"(Get-NetTCPConnection -LocalPort {int(port)} -State Listen -ErrorAction SilentlyContinue | "
            "Select-Object -First 1 -ExpandProperty OwningProcess)",
        ]
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout.strip()
        return int(out) if out.isdigit() else None

    def kill_tree(self, pid: int) -> None:
        subprocess.run(["taskkill", "/PID", str(int(pid)), "/T", "/F"], capture_output=True, text=True, timeout=60)

    def spawn(self, argv: list[str], *, cwd: Path, env: dict[str, str], out_path: Path, err_path: Path) -> Any:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        flags = 0
        if os.name == "nt":
            flags = 0x00000008 | 0x00000200 | 0x08000000  # DETACHED_PROCESS | NEW_PROCESS_GROUP | NO_WINDOW
        with open(out_path, "ab") as fo, open(err_path, "ab") as fe:
            return subprocess.Popen(
                argv, cwd=str(cwd), env=env, stdin=subprocess.DEVNULL, stdout=fo, stderr=fe,
                creationflags=flags, close_fds=True,
            )


class RealHttp:
    def get_json(self, url: str, timeout: float) -> dict[str, Any]:
        with urllib.request.urlopen(urllib.request.Request(url, method="GET"), timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8", errors="replace"))

    def post_json(self, url: str, body: dict[str, Any], timeout: float) -> tuple[int, dict[str, Any]]:
        req = urllib.request.Request(
            url, data=json.dumps(body).encode(), method="POST", headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8", errors="replace"))
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode("utf-8", errors="replace")
            try:
                return exc.code, json.loads(raw)
            except ValueError:
                return exc.code, {"raw": raw[:500]}


def exe_basename(cmdline: str) -> str:
    cmdline = cmdline.strip()
    if cmdline.startswith('"'):
        end = cmdline.find('"', 1)
        exe = cmdline[1:end] if end > 0 else cmdline[1:]
    else:
        exe = cmdline.split(" ", 1)[0]
    return exe.replace("\\", "/").rsplit("/", 1)[-1].lower()


def is_python_proc(p: Proc) -> bool:
    return exe_basename(p.cmdline).startswith("python")


def utcnow_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class Watchdog:
    def __init__(
        self,
        cfg: Config,
        ops: Any | None = None,
        http: Any | None = None,
        *,
        clock: Callable[[], float] = time.time,
        sleep: Callable[[float], None] = time.sleep,
        echo: bool = True,
    ) -> None:
        self.cfg = cfg
        self.ops = ops or RealOps()
        self.http = http or RealHttp()
        self.clock = clock
        self.sleep = sleep
        self.echo = echo
        self.popens: dict[int, Any] = {}
        self.state: dict[str, Any] = {
            "server_roots": [], "bench_roots": [], "bench_started": 0.0, "recovery_times": [],
            "checkpoint_offset": None,
        }
        self.health_fail_streak = 0
        self.new_errors = 0
        self.last_progress_ts = self.clock()
        self._last_alert: dict[str, float] = {}
        self._load_state()

    # ------------------------------------------------------------------ logging / state / lock
    def log(self, level: str, msg: str) -> None:
        line = f"{utcnow_iso()} [{level}] {msg}"
        self.cfg.log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.cfg.log_path, "a", encoding="utf-8", newline="\n") as fh:
            fh.write(line + "\n")
        if self.echo:
            print(line, flush=True)

    def alert(self, key: str, msg: str, *, every_s: float = 600.0) -> None:
        now = self.clock()
        if now - self._last_alert.get(key, -1e18) >= every_s:
            self._last_alert[key] = now
            self.log("ALERT", msg)

    def _load_state(self) -> None:
        try:
            if self.cfg.state_path.is_file():
                self.state.update(json.loads(self.cfg.state_path.read_text(encoding="utf-8")))
        except Exception as exc:  # noqa: BLE001
            self.log("WARN", f"could not read state file: {exc}")

    def _save_state(self) -> None:
        self.cfg.state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.cfg.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, indent=2), encoding="utf-8")
        os.replace(tmp, self.cfg.state_path)

    def acquire_lock(self) -> bool:
        self.cfg.lock_path.parent.mkdir(parents=True, exist_ok=True)
        me = os.getpid()
        if self.cfg.lock_path.exists():
            try:
                other = int(self.cfg.lock_path.read_text(encoding="utf-8").strip().split()[0])
            except Exception:  # noqa: BLE001
                other = 0
            if other and other != me:
                alive = {p.pid: p for p in self.ops.list_processes()}.get(other)
                if alive is not None and "bench_watchdog" in alive.cmdline:
                    self.log("ERROR", f"another watchdog (pid {other}) holds the lock; refusing to start")
                    return False
            self.log("INFO", f"taking over stale lock (previous pid {other})")
        self.cfg.lock_path.write_text(f"{me} {utcnow_iso()}\n", encoding="utf-8")
        return True

    def release_lock(self) -> None:
        try:
            if self.cfg.lock_path.is_file() and self.cfg.lock_path.read_text(encoding="utf-8").split()[0] == str(os.getpid()):
                self.cfg.lock_path.unlink()
        except Exception:  # noqa: BLE001
            pass

    # ------------------------------------------------------------------ process matching
    def match_server(self, procs: list[Proc]) -> list[Proc]:
        return [
            p for p in procs
            if is_python_proc(p) and SERVER_SCRIPT in p.cmdline and "--port" in p.cmdline and f"{self.cfg.port}" in p.cmdline
        ]

    def match_bench(self, procs: list[Proc]) -> list[Proc]:
        ck = self.cfg.checkpoint.name
        return [
            p for p in procs
            if is_python_proc(p) and BENCH_SCRIPT in p.cmdline and ck in p.cmdline
            and not any(f in p.cmdline for f in ("--self-test", "--dry-run", "--health-check"))
        ]

    @staticmethod
    def _chain(p: Proc, by_pid: dict[int, Proc]) -> list[int]:
        chain, cur, n = [p.pid], p, 0
        while cur.ppid in by_pid and n < 12:
            cur = by_pid[cur.ppid]
            chain.append(cur.pid)
            n += 1
        return chain

    def in_family(self, p: Proc, roots: list[int], by_pid: dict[int, Proc], matches: list[Proc]) -> bool:
        if not roots:
            return False
        if set(self._chain(p, by_pid)) & set(roots):
            return True
        # p is an ancestor (e.g. venv shim) of a matching process that descends from a root
        return any(p.pid in self._chain(m, by_pid) and set(self._chain(m, by_pid)) & set(roots) for m in matches)

    def foreign(self, procs: list[Proc]) -> tuple[list[Proc], list[Proc]]:
        by_pid = {p.pid: p for p in procs}
        sm, bm = self.match_server(procs), self.match_bench(procs)
        fs = [p for p in sm if not self.in_family(p, self.state["server_roots"], by_pid, sm)]
        fb = [p for p in bm if not self.in_family(p, self.state["bench_roots"], by_pid, bm)]
        return fs, fb

    def adopt_all(self, procs: list[Proc]) -> None:
        sm, bm = self.match_server(procs), self.match_bench(procs)
        self.state["server_roots"] = sorted({p.pid for p in sm})
        self.state["bench_roots"] = sorted({p.pid for p in bm})
        self._save_state()
        self.log("WARN", f"--takeover: adopted server pids {self.state['server_roots']} and bench pids {self.state['bench_roots']}")

    # ------------------------------------------------------------------ checkpoint tail
    def read_new_rows(self) -> list[dict[str, Any]]:
        path = self.cfg.checkpoint
        if not path.is_file():
            return []
        size = path.stat().st_size
        off = self.state.get("checkpoint_offset")
        if off is None:
            self.state["checkpoint_offset"] = size
            return []
        if size < off:
            self.log("WARN", f"checkpoint shrank ({off} -> {size} bytes); another writer rewrote it; resetting offset")
            self.state["checkpoint_offset"] = size
            return []
        if size == off:
            return []
        with open(path, "rb") as fh:
            fh.seek(off)
            chunk = fh.read(size - off)
        # only consume complete lines
        last_nl = chunk.rfind(b"\n")
        if last_nl < 0:
            return []
        self.state["checkpoint_offset"] = off + last_nl + 1
        rows: list[dict[str, Any]] = []
        for line in chunk[: last_nl + 1].decode("utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except ValueError:
                self.log("WARN", "unparseable checkpoint line ignored")
        return rows

    @staticmethod
    def is_error_row(row: dict[str, Any]) -> bool:
        return bool(row.get("error")) or str(row.get("reason", "")).startswith("request_error")

    # ------------------------------------------------------------------ bench status
    def _tail(self, path: Path, n: int = 6000) -> str:
        try:
            with open(path, "rb") as fh:
                fh.seek(0, os.SEEK_END)
                fh.seek(max(0, fh.tell() - n))
                return fh.read().decode("utf-8", errors="replace")
        except OSError:
            return ""

    def bench_finished_ok(self) -> bool:
        """Best-effort: did the (dead) benchmark finish cleanly?"""
        for pid, po in list(self.popens.items()):
            if pid in self.state["bench_roots"] and po.poll() is not None:
                return po.returncode == 0
        err_log = self.state.get("bench_err_log")
        tail = self._tail(Path(err_log)) if err_log else ""
        if any(tok in tail for tok in ("[runner][FATAL]", "[runner][INCOMPLETE]", "Traceback")):
            return False
        try:
            return self.cfg.results_json.stat().st_mtime >= float(self.state.get("bench_started", 0.0))
        except OSError:
            return False

    # ------------------------------------------------------------------ one monitoring tick
    def tick(self) -> str:
        """Return one of: 'ok', 'done', 'foreign', 'recovered', 'recovery_failed', 'capped'."""
        procs = self.ops.list_processes()
        fs, fb = self.foreign(procs)
        if fs or fb:
            self.alert(
                "foreign",
                "REFUSING TO ACT: unrecognised process(es) on :8000/checkpoint that I did not launch: "
                f"server={[(p.pid, p.cmdline[:90]) for p in fs]} bench={[(p.pid, p.cmdline[:90]) for p in fb]}",
            )
            return "foreign"
        listener = self.ops.port_listener(self.cfg.port)
        if listener is not None:
            by_pid = {p.pid: p for p in procs}
            sm = self.match_server(procs)
            fam = {p.pid for p in sm if self.in_family(p, self.state["server_roots"], by_pid, sm)}
            if self.state["server_roots"] and listener not in fam and listener in by_pid:
                self.alert("listener", f"REFUSING TO ACT: :{self.cfg.port} is held by pid {listener} which I did not launch")
                return "foreign"

        by_pid = {p.pid: p for p in procs}
        bm = self.match_bench(procs)
        bench_alive = any(self.in_family(p, self.state["bench_roots"], by_pid, bm) for p in bm)

        # health
        alloc = None
        try:
            h = self.http.get_json(self.cfg.server_url + "/health", self.cfg.health_timeout_s)
            alloc = h.get("vram_allocated_mb")
            self.health_fail_streak = 0
        except Exception as exc:  # noqa: BLE001
            self.health_fail_streak += 1
            self.log("WARN", f"/health failed ({self.health_fail_streak}/{self.cfg.health_fail_threshold}): {type(exc).__name__}: {exc}")

        # checkpoint
        rows = self.read_new_rows()
        if rows:
            self.last_progress_ts = self.clock()
        n_err = sum(1 for r in rows if self.is_error_row(r))
        self.new_errors += n_err
        self._save_state()

        headroom = None if alloc is None else round(self.cfg.vram_cap_mib - float(alloc), 1)
        self.log(
            "INFO",
            f"bench_alive={bench_alive} health_fail_streak={self.health_fail_streak} vram_alloc_mib={alloc} "
            f"headroom_to_cap_mib={headroom} new_rows={len(rows)} new_errors_since_recovery={self.new_errors} "
            f"idle_min={round((self.clock() - self.last_progress_ts) / 60.0, 1)}",
        )
        if headroom is not None and headroom < 400:
            self.log("WARN", f"server VRAM headroom only {headroom} MiB below its cap; OOM risk")

        reasons: list[str] = []
        if not bench_alive:
            if self.bench_finished_ok():
                self.log("INFO", "benchmark process finished cleanly; watchdog done")
                return "done"
            reasons.append("bench_exited_nonzero_or_vanished")
        if self.health_fail_streak >= self.cfg.health_fail_threshold:
            reasons.append(f"server_health_down_x{self.health_fail_streak}")
        if self.new_errors >= self.cfg.error_threshold:
            reasons.append(f"new_request_error_rows={self.new_errors}")
        if bench_alive and (self.clock() - self.last_progress_ts) > self.cfg.stall_minutes * 60.0:
            reasons.append(f"stalled_no_new_rows_for_{self.cfg.stall_minutes:g}min")
        if not reasons:
            return "ok"
        return self.recover(reasons)

    # ------------------------------------------------------------------ recovery
    def recoveries_in_window(self) -> int:
        now = self.clock()
        self.state["recovery_times"] = [t for t in self.state["recovery_times"] if now - t < self.cfg.recovery_window_s]
        return len(self.state["recovery_times"])

    def _kill_family(self, label: str, roots: list[int]) -> None:
        for pid in roots:
            self.log("INFO", f"stopping {label} pid {pid} (tree)")
            try:
                self.ops.kill_tree(pid)
            except Exception as exc:  # noqa: BLE001
                self.log("WARN", f"kill_tree({pid}) failed: {exc}")

    def _wait(self, cond: Callable[[], bool], timeout_s: float, step_s: float = 3.0) -> bool:
        waited = 0.0
        while waited <= timeout_s:
            if cond():
                return True
            self.sleep(step_s)
            waited += step_s
        return cond()

    def _env(self, *, server: bool) -> dict[str, str]:
        env = dict(os.environ)
        if server:
            env.pop("CUDA_VISIBLE_DEVICES", None)
            env["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128,garbage_collection_threshold:0.8"
        else:
            env["CUDA_VISIBLE_DEVICES"] = "-1"
        return env

    def recover(self, reasons: list[str], *, count: bool = True) -> str:
        if count and self.recoveries_in_window() >= self.cfg.max_recoveries:
            msg = (
                f"RECOVERY CAP REACHED ({self.cfg.max_recoveries} in {self.cfg.recovery_window_s / 3600:g}h). "
                f"NOT recovering again; human needed. reasons={reasons}"
            )
            self.log("CRITICAL", msg)
            self.cfg.alert_path.write_text(f"{utcnow_iso()} {msg}\n", encoding="utf-8")
            return "capped"
        if count:
            self.state["recovery_times"].append(self.clock())
        n = self.recoveries_in_window()
        self.log("WARN", f"RECOVERY #{n}/{self.cfg.max_recoveries} starting; reasons={reasons}")
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%MZ")
        logs = self.cfg.log_path.parent

        # 1. stop bench, 2. stop server
        self._kill_family("benchmark", list(self.state["bench_roots"]))
        self._kill_family("server", list(self.state["server_roots"]))
        procs_gone = lambda: not (  # noqa: E731
            self.match_server(self.ops.list_processes()) or self.match_bench(self.ops.list_processes())
        )
        if not self._wait(procs_gone, self.cfg.kill_wait_s):
            self.log("ERROR", "old server/bench processes still present after kill; aborting this recovery")
            self._save_state()
            return "recovery_failed"
        if not self._wait(lambda: self.ops.port_listener(self.cfg.port) is None, self.cfg.kill_wait_s):
            self.log("ERROR", f":{self.cfg.port} still has a listener after kill; aborting this recovery")
            self._save_state()
            return "recovery_failed"
        self.sleep(8.0)  # let the driver release VRAM

        # 3. server
        srv_argv = server_argv(self.cfg.repo, self.cfg.server_python)
        po = self.ops.spawn(
            srv_argv, cwd=self.cfg.repo, env=self._env(server=True),
            out_path=logs / f"server_8000_{stamp}.out.log", err_path=logs / f"server_8000_{stamp}.err.log",
        )
        self.popens[po.pid] = po
        self.state["server_roots"] = [po.pid]
        self._save_state()
        self.log("INFO", f"server launched pid {po.pid}; logs server_8000_{stamp}.{{out,err}}.log")

        def healthy() -> bool:
            try:
                return str(self.http.get_json(self.cfg.server_url + "/health", 10.0).get("status")) == "ok"
            except Exception:  # noqa: BLE001
                return False

        if not self._wait(healthy, self.cfg.server_ready_timeout_s, step_s=5.0):
            self.log("ERROR", "server did not become healthy in time; aborting this recovery")
            return "recovery_failed"
        self.log("INFO", "server /health ok")

        # 4. smoke
        smoke_ok = False
        for attempt in range(3):
            try:
                st, body = self.http.post_json(
                    self.cfg.server_url + "/v1/chat/completions",
                    {"model": self.cfg.model, "max_tokens": 64,
                     "messages": [{"role": "user", "content": "What is 17*23? Answer briefly."}],
                     "chat_template_kwargs": {"enable_thinking": False}},
                    self.cfg.smoke_timeout_s,
                )
                content = (((body.get("choices") or [{}])[0]).get("message") or {}).get("content") if st == 200 else None
                if st == 200 and content:
                    smoke_ok = True
                    self.log("INFO", f"smoke ok: {str(content)[:60]!r}")
                    break
                self.log("WARN", f"smoke attempt {attempt + 1} failed: status={st} body={str(body)[:300]}")
            except Exception as exc:  # noqa: BLE001
                self.log("WARN", f"smoke attempt {attempt + 1} error: {type(exc).__name__}: {exc}")
            self.sleep(20.0)
        if not smoke_ok:
            self.log("ERROR", "smoke test failed; not relaunching bench; will retry on next tick")
            return "recovery_failed"

        # 5. bench (exact commandline + --retry-errors)
        b_out = logs / f"bench_{stamp}.out.log"
        b_err = logs / f"bench_{stamp}.err.log"
        bo = self.ops.spawn(
            bench_argv(self.cfg.bench_python, retry_errors=True), cwd=self.cfg.repo, env=self._env(server=False),
            out_path=b_out, err_path=b_err,
        )
        self.popens[bo.pid] = bo
        self.state["bench_roots"] = [bo.pid]
        self.state["bench_started"] = self.clock()
        self.state["bench_err_log"] = str(b_err)
        self.state["checkpoint_offset"] = (
            self.cfg.checkpoint.stat().st_size if self.cfg.checkpoint.is_file() else None
        )
        self.new_errors = 0
        self.health_fail_streak = 0
        self.last_progress_ts = self.clock()
        self._save_state()
        self.log("INFO", f"benchmark relaunched pid {bo.pid} with --retry-errors; logs bench_{stamp}.{{out,err}}.log")
        return "recovered"

    # ------------------------------------------------------------------ main loop
    def run(self, *, takeover: bool = False, once: bool = False) -> int:
        if not self.acquire_lock():
            return EXIT_LOCKED
        try:
            self.log("INFO", f"watchdog started pid={os.getpid()} interval={self.cfg.interval_s}s takeover={takeover}")
            if takeover:
                self.adopt_all(self.ops.list_processes())
                res = self.recover(["operator_takeover_switchover"], count=False)
                if res != "recovered":
                    self.log("CRITICAL", f"takeover switchover failed ({res}); the watchdog will keep trying via normal recovery")
            while True:
                result = self.tick()
                if result == "done":
                    return EXIT_OK
                if result == "capped":
                    return EXIT_RECOVERY_CAP
                if once:
                    return EXIT_OK
                self.sleep(self.cfg.interval_s)
        finally:
            self.release_lock()


def build_config(args: argparse.Namespace) -> Config:
    repo = Path(args.repo).resolve()
    logs = repo / "state" / "benchmarks" / "logs"
    return Config(
        repo=repo,
        checkpoint=repo / args.checkpoint,
        log_path=logs / "watchdog.log",
        lock_path=logs / "watchdog.lock",
        state_path=logs / "watchdog_state.json",
        alert_path=logs / "WATCHDOG_ALERT.txt",
        results_json=repo / "state" / "benchmarks" / "full_e8_iqhq_results.json",
        interval_s=args.interval,
        stall_minutes=args.stall_minutes,
        error_threshold=args.error_threshold,
        max_recoveries=args.max_recoveries,
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default=r"C:\code\HELIX-v0.3")
    ap.add_argument("--checkpoint", default="state/benchmarks/full_e8_iqhq_checkpoint.jsonl")
    ap.add_argument("--interval", type=float, default=120.0)
    ap.add_argument("--stall-minutes", type=float, default=30.0)
    ap.add_argument("--error-threshold", type=int, default=3)
    ap.add_argument("--max-recoveries", type=int, default=6)
    ap.add_argument("--takeover", action="store_true",
                    help="Operator override: adopt every running :8000 server / benchmark as ours, then do one switchover recovery.")
    ap.add_argument("--once", action="store_true", help="Run a single monitoring tick and exit.")
    ap.add_argument("--print-recipes", action="store_true", help="Print the server/bench launch argv and exit.")
    args = ap.parse_args(argv)
    cfg = build_config(args)
    if args.print_recipes:
        print(json.dumps({"server": server_argv(cfg.repo, cfg.server_python), "bench": bench_argv(cfg.bench_python)}, indent=2))
        return 0
    return Watchdog(cfg).run(takeover=args.takeover, once=args.once)


if __name__ == "__main__":
    raise SystemExit(main())
