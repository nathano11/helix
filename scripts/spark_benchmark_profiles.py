#!/usr/bin/env python3
"""Maintenance-Gated Live Spark Serving-Profile Benchmark (1M / 2-Slot / 4M YaRN-4x).

Proves live serving behavior BEFORE adopting any 2-slot or 4M profile on DGX Spark:
  - Defaults to `--plan-only` (read-only dry run; never touches live llama.service!).
  - With `--execute-maintenance`:
      1. Acquires `SleepMaintenanceGate` (foreground lease + stops autonomy & llama.service,
         and guarantees restoring BOTH services + releasing the lease on ANY exit path!).
      2. Launches `llama-server` directly for each candidate profile (`1m_1slot_q8`,
         `1.5m_2slot_q4v`, `1.5m_2slot_q8`, `4m_1slot_q4`), waiting for `/health == 200`.
      3. Inspects `/props` (`n_ctx`, `total_slots`), `/proc/meminfo` (`MemAvailable`),
         `VmRSS`, deterministic greedy prompts (TTFT, prompt t/s, decode t/s, exact SHA-256
         match vs `1m_1slot_q8`), concurrent 2-request parallel proof for `-np 2`, and
         YaRN-4x live generation proof for `4m_1slot_q4`.
      4. Writes an atomic benchmark receipt to
         `<state_dir>/benchmarks/spark_serve_profiles_receipt.json` and evaluates
         `verify_profile_adoption_receipt(...)` for every candidate!
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any
from urllib.error import URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from qwen_learning.sleep_consolidator import SleepMaintenanceGate, read_mem_available_gib
from qwen_learning.spark_omni_brain import (
    LLAMA_SERVE_PROFILES,
    resolve_serve_profile,
    verify_profile_adoption_receipt,
)

GREEDY_PROBES: tuple[tuple[str, str], ...] = (
    ("arith", "Compute 37 * 41. Answer with just the integer."),
    ("capital", "What is the capital of France? Answer with one word."),
    ("reverse", "Reverse the letters of HELIX. Answer with just the reversed word."),
)


def build_llama_profile_command(
    profile_name: str,
    *,
    spark_home: str | Path = "~/qwen4-spark",
    port: int = 8091,
) -> list[str]:
    prof = resolve_serve_profile(profile_name)
    base = Path(spark_home).expanduser()
    cmd = [
        str(base / "build" / "bin" / "llama-server"),
        "--host", "127.0.0.1",
        "--port", str(int(port)),
        "--alias", "qwen4-35b-a3b",
        "-m", str(base / "models" / "UD-Q8_K_XL" / "Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf"),
        "-c", str(int(prof["ctx_total"])),
        "-np", str(int(prof["parallel"])),
        "-ngl", "99",
        "-fa", "on",
        "-b", "4096",
        "-ub", "1024",
        "--mmproj", str(base / "models" / "vision" / "mmproj-BF16.gguf"),
        "-ctk", str(prof["ctk"]),
        "-ctv", str(prof["ctv"]),
        "--spec-type", "draft-mtp",
        "--spec-draft-n-max", "2",
    ]
    if prof.get("yarn"):
        cmd.extend([
            "--rope-scaling", "yarn",
            "--rope-freq-scale", "0.25",
            "--yarn-orig-ctx", "1048576",
            "--yarn-attn-factor", "1.138629",
        ])
    return cmd


def _http_json(url: str, payload: dict[str, Any] | None = None, *, timeout: float = 120.0) -> tuple[int, dict[str, Any]]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"} if data is not None else {},
        method="POST" if data is not None else "GET",
    )
    with urlopen(req, timeout=float(timeout)) as resp:
        return int(resp.status), json.loads(resp.read().decode("utf-8") or "{}")


def _proc_vmrss_gib(pid: int) -> float | None:
    p = Path(f"/proc/{pid}/status")
    if not p.is_file():
        return None
    try:
        for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("VmRSS:"):
                kb = int(line.split()[1])
                return round(kb / (1024.0 * 1024.0), 3)
    except Exception:
        return None
    return None


def _run_chat_probe(base_url: str, prompt: str, *, max_tokens: int = 32, id_slot: int | None = None) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": "qwen4-35b-a3b",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": int(max_tokens),
        "cache_prompt": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if id_slot is not None:
        payload["id_slot"] = int(id_slot)
    t0 = time.perf_counter()
    code, body = _http_json(f"{base_url}/v1/chat/completions", payload, timeout=180.0)
    wall_s = max(time.perf_counter() - t0, 1e-6)
    msg = ((body.get("choices") or [{}])[0].get("message") or {})
    text = str(msg.get("content") or "").strip()
    timings = body.get("timings") if isinstance(body.get("timings"), dict) else {}
    return {
        "http": code,
        "text": text,
        "sha256_12": hashlib.sha256(text.encode("utf-8")).hexdigest()[:12],
        "wall_s": round(wall_s, 3),
        "prompt_tps": round(float(timings.get("prompt_per_second") or 0.0), 2),
        "decode_tps": round(float(timings.get("predicted_per_second") or 0.0), 2),
        "predicted_n": int(timings.get("predicted_n") or 0),
    }


def benchmark_one_profile(
    profile_name: str,
    *,
    spark_home: str | Path = "~/qwen4-spark",
    port: int = 8091,
    startup_timeout_s: float = 240.0,
    baseline_hashes: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Launch `llama-server` for one profile, measure RAM/slots/n_ctx/throughput/quality, and shut down."""
    prof = resolve_serve_profile(profile_name)
    cmd = build_llama_profile_command(profile_name, spark_home=spark_home, port=port)
    base_url = f"http://127.0.0.1:{int(port)}"
    log_path = Path(tempfile.gettempdir()) / f"helix-bench-{profile_name}.log"
    t_start = time.perf_counter()

    with log_path.open("wb") as log_fh:
        proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT)
        try:
            healthy = False
            deadline = time.monotonic() + float(startup_timeout_s)
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    break
                try:
                    code, _ = _http_json(f"{base_url}/health", timeout=3.0)
                    if code == 200:
                        healthy = True
                        break
                except (URLError, OSError, ValueError):
                    pass
                time.sleep(2.0)

            startup_s = round(time.perf_counter() - t_start, 2)
            if not healthy:
                tail = ""
                try:
                    tail = log_path.read_text(encoding="utf-8", errors="replace")[-600:]
                except OSError:
                    pass
                return {
                    "profile": profile_name,
                    "health_ok": False,
                    "startup_s": startup_s,
                    "returncode": proc.poll(),
                    "mem_available_gib": read_mem_available_gib(),
                    "log_tail": tail,
                }

            _, props = _http_json(f"{base_url}/props", timeout=10.0)
            n_ctx = int((props.get("default_generation_settings") or {}).get("n_ctx") or 0)
            total_slots = int(props.get("total_slots") or 0)
            mem_avail = read_mem_available_gib()
            vmrss = _proc_vmrss_gib(proc.pid)

            probes: dict[str, Any] = {}
            hashes: dict[str, str] = {}
            decode_rates: list[float] = []
            for label, prompt in GREEDY_PROBES:
                r = _run_chat_probe(base_url, prompt, max_tokens=32)
                probes[label] = r
                hashes[label] = r["sha256_12"]
                if r["decode_tps"] > 0:
                    decode_rates.append(r["decode_tps"])

            greedy_match = True if baseline_hashes is None else all(
                hashes.get(k) == v for k, v in baseline_hashes.items()
            )

            parallel_ok: bool | None = None
            parallel_detail: dict[str, Any] | None = None
            if int(prof["parallel"]) >= 2:
                with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                    f0 = pool.submit(_run_chat_probe, base_url, "List the first 8 prime numbers.", max_tokens=48, id_slot=0)
                    f1 = pool.submit(_run_chat_probe, base_url, "List the first 8 Fibonacci numbers.", max_tokens=48, id_slot=1)
                    r0, r1 = f0.result(timeout=180.0), f1.result(timeout=180.0)
                parallel_ok = bool(r0["http"] == 200 and r1["http"] == 200 and r0["text"] and r1["text"])
                parallel_detail = {"slot_0": r0, "slot_1": r1}

            long_ctx_ok: bool | None = None
            if prof.get("yarn"):
                needle_prompt = (
                    "Remember token SPARK_4M_NEEDLE_9871. "
                    + ("Context padding sentence for YaRN-4x live endpoint verification. " * 250)
                    + "What exact token did I ask you to remember?"
                )
                r_long = _run_chat_probe(base_url, needle_prompt, max_tokens=32)
                long_ctx_ok = bool(r_long["http"] == 200 and "SPARK_4M_NEEDLE_9871" in r_long["text"] and n_ctx >= 4_194_304)
                probes["yarn_4m_needle"] = r_long

            median_decode = round(sorted(decode_rates)[len(decode_rates) // 2], 2) if decode_rates else 0.0
            return {
                "profile": profile_name,
                "health_ok": True,
                "startup_s": startup_s,
                "advertised_n_ctx": n_ctx,
                "advertised_total_slots": total_slots,
                "mem_available_gib": mem_avail,
                "llama_vmrss_gib": vmrss,
                "decode_tps": median_decode,
                "greedy_hashes": hashes,
                "greedy_exact_match": greedy_match,
                "parallel_probe_ok": parallel_ok,
                "parallel_probe": parallel_detail,
                "long_ctx_probe_ok": long_ctx_ok,
                "probes": probes,
            }
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=10)


def main() -> int:
    ap = argparse.ArgumentParser(description="Maintenance-gated Spark serving profile benchmark (1M / 2-slot / 4M)")
    ap.add_argument(
        "--profiles",
        default="1m_1slot_q8,1.5m_2slot_q4v,4m_1slot_q4",
        help="Comma-separated serving profiles from LLAMA_SERVE_PROFILES",
    )
    ap.add_argument("--state-dir", default=os.environ.get("HELIX_STATE_DIR") or str(Path.home() / "helix-state"))
    ap.add_argument("--spark-home", default=str(Path.home() / "qwen4-spark"))
    ap.add_argument("--port", type=int, default=8091)
    ap.add_argument("--startup-timeout", type=float, default=240.0)
    ap.add_argument("--min-headroom-gib", type=float, default=12.0)
    ap.add_argument(
        "--execute-maintenance",
        action="store_true",
        help="Acquire foreground lease, pause autonomy+llama, run live benchmarks, restore services, write receipt",
    )
    args = ap.parse_args()

    profile_list = [p.strip() for p in args.profiles.split(",") if p.strip()]
    for p in profile_list:
        resolve_serve_profile(p)

    if not args.execute_maintenance:
        plan = {
            "schema": "helix.spark_profile_benchmark_plan.v1",
            "mode": "plan_only",
            "warning": "Pass --execute-maintenance inside an approved Spark maintenance window to pause llama.service and measure live.",
            "profiles": {
                p: {
                    "spec": resolve_serve_profile(p),
                    "command": build_llama_profile_command(p, spark_home=args.spark_home, port=args.port),
                }
                for p in profile_list
            },
        }
        print(json.dumps(plan, indent=2, sort_keys=True))
        return 0

    results: dict[str, Any] = {}
    baseline_hashes: dict[str, str] | None = None
    gate = SleepMaintenanceGate(
        args.state_dir,
        source="spark-profile-bench",
        lease_ttl=3600.0,
        min_avail_gib=0.0,
        llama_url=f"http://127.0.0.1:{int(args.port)}",
    )
    with gate:
        for pname in profile_list:
            rec = benchmark_one_profile(
                pname,
                spark_home=args.spark_home,
                port=args.port,
                startup_timeout_s=args.startup_timeout,
                baseline_hashes=baseline_hashes,
            )
            results[pname] = rec
            if pname == "1m_1slot_q8" and rec.get("health_ok") and isinstance(rec.get("greedy_hashes"), dict):
                baseline_hashes = dict(rec["greedy_hashes"])

    receipt: dict[str, Any] = {
        "schema": "helix.spark_serve_profiles_receipt.v1",
        "ts": int(time.time()),
        "maintenance_gate": gate.receipt(),
        "profiles": results,
    }
    receipt["adoption_verdicts"] = {
        pname: verify_profile_adoption_receipt(pname, receipt, min_mem_avail_gib=args.min_headroom_gib)
        for pname in profile_list
    }
    out_p = Path(args.state_dir) / "benchmarks" / "spark_serve_profiles_receipt.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.with_suffix(".tmp")
    tmp_p.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp_p.replace(out_p)
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
