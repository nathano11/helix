"""Small, exact-check benchmark of an already-running local llama-server.

This module never launches or changes a server. ``mode`` is a label supplied by
the operator, not proof that MTP is enabled. First-request latency is recorded
separately; model load/cold-start time is unknown unless measured externally.
"""
from __future__ import annotations

import argparse
import hashlib
import ipaddress
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import threading
import time
import urllib.parse
import urllib.request


CASES = (
    {"id": "short_arithmetic", "prompt": "Return only the integer result of 137 * 29 - 18.", "expected": 3955, "max_tokens": 128},
    {"id": "integer_minimum", "prompt": 'For integer x from 0 to 20 inclusive, minimize (x-2)^2+(x-7)^2+(x-8)^2. Return only JSON with keys "x" and "objective".', "expected": {"x": 6, "objective": 21}, "max_tokens": 256},
    {"id": "long_squares", "prompt": "Return only a JSON array of the squares of the integers 1 through 48 in ascending input order, no explanations.", "expected": [i * i for i in range(1, 49)], "max_tokens": 768},
)
SETTINGS = {"temperature": 0, "seed": 42, "cache_prompt": False, "stream": True, "stream_options": {"include_usage": True}, "timings_per_token": True}


def local_base(url: str) -> str:
    """Only literal loopback addresses, with no credentials or redirect escape."""
    p = urllib.parse.urlsplit(url)
    try:
        is_local = p.hostname == "localhost" or ipaddress.ip_address(p.hostname or "").is_loopback
        port = p.port
    except ValueError:
        raise ValueError("Expected a literal loopback HTTP(S) URL") from None
    if p.scheme not in ("http", "https") or not is_local or p.username or p.password or p.query or p.fragment or p.path not in ("", "/", "/v1", "/v1/"):
        raise ValueError("Expected a loopback server root or /v1 URL without credentials")
    if port == 0:
        raise ValueError("Invalid port")
    return urllib.parse.urlunsplit((p.scheme, p.netloc, "", "", ""))


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ValueError("Benchmark refuses HTTP redirects")


def _open(req, timeout):
    # Ignore ambient proxies: local evaluation data must remain local.
    return urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect()).open(req, timeout=timeout)


def _get_json(url, timeout=3):
    with _open(urllib.request.Request(url), timeout) as response:
        payload = response.read(2_000_001)
        if len(payload) > 2_000_000:
            raise ValueError("Oversized preflight response")
        return json.loads(payload)


def gpu_sample():
    """Read local GPU 0 only. No claim that it hosts a separately remote server."""
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
    result = subprocess.run(["nvidia-smi", "--id=0", "--query-gpu=name,memory.total,memory.used,utilization.gpu,power.draw", "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True, timeout=3, creationflags=flags)
    fields = [x.strip() for x in result.stdout.strip().split(",")]
    if len(fields) != 5:
        raise ValueError("Unexpected nvidia-smi response")
    numbers = []
    for item in fields[1:]:
        try:
            value = float(item)
            numbers.append(value if math.isfinite(value) and value >= 0 else None)
        except ValueError:
            numbers.append(None)
    return dict(zip(("name", "memory_total_mib", "memory_used_mib", "utilization_percent", "power_w"), [fields[0]] + numbers))


def preflight(base_url="http://127.0.0.1:8091"):
    base = local_base(base_url)
    result = {"base_url": base, "reachable": False, "endpoints": {}, "mtp_supported": "unknown; inspect installed llama-server --help and model metadata", "server_changed": False}
    for path in ("/health", "/v1/models", "/lora-adapters"):
        try:
            value = _get_json(base + path)
            result["endpoints"][path] = {"ok": True, "data": value}
            if path == "/health":
                result["reachable"] = isinstance(value, dict) and value.get("status") == "ok"
        except Exception as exc:
            result["endpoints"][path] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    try:
        result["gpu"] = gpu_sample()
    except Exception as exc:
        result["gpu"] = {"error": f"{type(exc).__name__}: {exc}"}
    return result


def _strict_equal(actual, expected):
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(_strict_equal(actual[k], v) for k, v in expected.items())
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(_strict_equal(a, b) for a, b in zip(actual, expected))
    return actual == expected


def check_answer(case, text):
    try:
        return _strict_equal(json.loads(text), case["expected"])
    except (TypeError, ValueError):
        return False


def consume_sse(lines, *, start, clock=time.perf_counter, timeout=120):
    """Parse streaming OpenAI text; preserve server timings separately from wall."""
    chunks, reasoning = [], []
    usage, timings = {}, {}
    ttft = None
    first_generated = None
    finish = None
    total = 0
    done = False
    for raw in lines:
        now = clock()
        if now - start > timeout:
            raise TimeoutError("Generation exceeded total request timeout")
        total += len(raw)
        if total > 4_000_000:
            raise ValueError("Oversized streaming response")
        line = raw.decode("utf-8") if isinstance(raw, bytes) else raw
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            done = True
            break
        if not data:
            continue
        event = json.loads(data)
        if event.get("error"):
            raise RuntimeError(str(event["error"]))
        if isinstance(event.get("usage"), dict):
            usage.update(event["usage"])
        if isinstance(event.get("timings"), dict):
            timings.update(event["timings"])
        for choice in event.get("choices", []):
            if choice.get("index", 0) != 0:
                continue
            delta = choice.get("delta", {})
            content = delta.get("content") or ""
            thought = delta.get("reasoning_content") or delta.get("reasoning") or ""
            if (content or thought) and first_generated is None:
                first_generated = now - start
            if content:
                if ttft is None:
                    ttft = now - start
                chunks.append(content)
            if thought:
                reasoning.append(thought)
            if choice.get("finish_reason") is not None:
                finish = choice["finish_reason"]
    return {"text": "".join(chunks), "reasoning_characters": len("".join(reasoning)), "first_content_seconds": ttft, "first_generated_content_seconds": first_generated, "wall_seconds": clock() - start, "usage": usage, "timings": timings, "finish_reason": finish, "stream_complete": done}


def _request(base, model, case, timeout):
    body = dict(SETTINGS, model=model, messages=[{"role": "user", "content": case["prompt"]}], max_tokens=case["max_tokens"])
    req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}, method="POST")
    start = time.perf_counter()
    with _open(req, timeout) as response:
        return consume_sse(response, start=start, timeout=timeout)


class _PowerSampler:
    def __init__(self):
        self.samples, self.errors = [], []
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self.stop.is_set():
            try:
                self.samples.append(dict(gpu_sample(), monotonic_seconds=time.perf_counter()))
            except Exception as exc:
                self.errors.append(f"{type(exc).__name__}: {exc}")
                break
            self.stop.wait(0.1)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join(timeout=4)


def power_window(samples, start, end):
    usable = [s for s in samples if start <= s["monotonic_seconds"] <= end and s.get("power_w") is not None]
    memory = [s["memory_used_mib"] for s in samples if start <= s["monotonic_seconds"] <= end and s.get("memory_used_mib") is not None]
    covered = usable[-1]["monotonic_seconds"] - usable[0]["monotonic_seconds"] if len(usable) >= 2 else 0
    energy = sum((a["power_w"] + b["power_w"]) / 2 * (b["monotonic_seconds"] - a["monotonic_seconds"]) for a, b in zip(usable, usable[1:])) if len(usable) >= 2 else None
    return {"samples": len(usable), "covered_seconds": covered, "request_seconds": end - start, "coverage_fraction": covered / (end - start) if end > start else 0, "sampled_interval_energy_joules": energy, "peak_sampled_vram_mib": max(memory) if memory else None, "scope": "total local GPU 0 board power, including other activity; no CPU or whole-system energy; no extrapolation"}


def run_benchmark(base_url="http://127.0.0.1:8091", model="qwen4-35b-a3b", mode="stock", repeats=3, sample_power=False, timeout=120):
    if type(repeats) is not int or not 1 <= repeats <= 20:
        raise ValueError("repeats must be an integer from 1 to 20")
    if type(timeout) not in (int, float) or not math.isfinite(timeout) or not 0 < timeout <= 600:
        raise ValueError("timeout must be in (0, 600]")
    base = local_base(base_url)
    report = {"schema_version": 1, "model": model, "mode_label": mode, "mode_verified": False, "suite_sha256": hashlib.sha256(json.dumps(CASES, sort_keys=True).encode()).hexdigest(), "settings": SETTINGS, "repeats": repeats, "preflight": preflight(base), "runs": [], "cold_model_load_seconds": None, "notes": ["Operator must verify actual server mode independently; this client never changes it.", "First request is reported separately and is not evidence of cold model load.", "Tiny exact suite measures these tasks only, not general ability."]}
    if not report["preflight"]["reachable"]:
        report["status"] = "blocked"
        return report
    # First request is neither pooled into warmed timings nor silently discarded.
    schedule = [("first_request", 0, CASES[0])] + [("measured", r, case) for r in range(repeats) for case in CASES]
    sampler = _PowerSampler() if sample_power else None
    if sampler:
        sampler.__enter__()
    try:
        for phase, repeat, case in schedule:
            row = {"phase": phase, "repeat": repeat, "case_id": case["id"], "correct": False}
            started = time.perf_counter()
            try:
                row.update(_request(base, model, case, timeout))
                row["correct"] = row["stream_complete"] and row["finish_reason"] == "stop" and check_answer(case, row["text"])
            except Exception as exc:
                row["error"] = f"{type(exc).__name__}: {exc}"
                row["wall_seconds"] = time.perf_counter() - started
            ended = time.perf_counter()
            if sampler:
                row["power"] = power_window(sampler.samples[:], started, ended)
            report["runs"].append(row)
    finally:
        if sampler:
            sampler.__exit__()
            report["power_errors"] = sampler.errors
    report["status"] = "completed"
    report["summary"] = summarize(report)
    return report


def summarize(report):
    rows = [r for r in report["runs"] if r["phase"] == "measured"]
    groups = {}
    for case in CASES:
        selected = [r for r in rows if r["case_id"] == case["id"]]
        valid = [r for r in selected if r.get("correct") and not r.get("error")]
        groups[case["id"]] = {"attempts": len(selected), "passes": len(valid), "median_correct_wall_seconds": statistics.median(r["wall_seconds"] for r in valid) if valid else None}
    return {"cases": groups, "passes": sum(r.get("correct") is True for r in rows), "attempts": len(rows)}


def compare_reports(stock, candidate, min_gain=0.03):
    """Conservative comparison, never a live promotion or a general speed claim."""
    if type(min_gain) not in (int, float) or not math.isfinite(min_gain) or not 0 <= min_gain < 1:
        raise ValueError("min_gain must be finite and in [0,1)")
    reasons = []
    if stock.get("status") != "completed" or candidate.get("status") != "completed":
        reasons.append("Both benchmark runs must complete")
    for key in ("schema_version", "model", "suite_sha256", "settings", "repeats"):
        if stock.get(key) != candidate.get(key):
            reasons.append(f"Unmatched {key}")
    groups = []
    stock_rows = [r for r in stock.get("runs", []) if r.get("phase") == "measured"]
    cand_rows = [r for r in candidate.get("runs", []) if r.get("phase") == "measured"]
    expected = {(r, case["id"]) for r in range(stock.get("repeats", 0)) for case in CASES}
    for label, rows in (("stock", stock_rows), ("candidate", cand_rows)):
        keys = [(r.get("repeat"), r.get("case_id")) for r in rows]
        if set(keys) != expected or len(keys) != len(expected) or not expected:
            reasons.append(f"Incomplete or duplicated {label} cases")
        if any(r.get("correct") is not True or r.get("error") for r in rows):
            reasons.append(f"{label} contains failed correctness checks")
        if any(type(r.get("wall_seconds")) not in (int, float) or not math.isfinite(r["wall_seconds"]) or r["wall_seconds"] <= 0 for r in rows):
            reasons.append(f"Invalid {label} task timings")
    if stock.get("repeats", 0) < 3:
        reasons.append("Need at least three measured repeats per case")
    if reasons:
        return {"recommendation": "keep_stock", "reasons": reasons, "cases": []}
    for case in CASES:
        baseline = statistics.median(r["wall_seconds"] for r in stock_rows if r["case_id"] == case["id"])
        proposed = statistics.median(r["wall_seconds"] for r in cand_rows if r["case_id"] == case["id"])
        groups.append({"case_id": case["id"], "stock_median_seconds": baseline, "candidate_median_seconds": proposed, "wall_time_reduction_fraction": 1 - proposed / baseline})
    median_gain = statistics.median(g["wall_time_reduction_fraction"] for g in groups)
    if any(g["wall_time_reduction_fraction"] < -min_gain for g in groups):
        reasons.append("A protected task regressed beyond the tolerance")
    if median_gain < min_gain:
        reasons.append("No repeatable per-case median end-to-end gain above threshold")
    if not stock.get("mode_verified") or not candidate.get("mode_verified"):
        reasons.append("Server modes are operator labels; verify launch logs before attributing any difference to MTP")
    performance_pass = median_gain >= min_gain and not any(g["wall_time_reduction_fraction"] < -min_gain for g in groups)
    return {"recommendation": "candidate_for_staged_retest" if performance_pass else "keep_stock", "reasons": reasons, "cases": groups, "median_task_time_reduction_fraction": median_gain, "automatic_promotion": False, "energy_savings_claim": None}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("preflight", "run"):
        p = sub.add_parser(name)
        p.add_argument("--base-url", default="http://127.0.0.1:8091")
        p.add_argument("--output", required=True)
        if name == "run":
            p.add_argument("--model", default="qwen4-35b-a3b")
            p.add_argument("--mode", choices=("stock", "draft-mtp"), required=True)
            p.add_argument("--repeats", type=int, default=3)
            p.add_argument("--sample-power", action="store_true")
            p.add_argument("--timeout", type=float, default=120)
    p = sub.add_parser("compare")
    p.add_argument("stock")
    p.add_argument("candidate")
    p.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    if args.command == "preflight":
        report = preflight(args.base_url)
    elif args.command == "run":
        report = run_benchmark(args.base_url, args.model, args.mode, args.repeats, args.sample_power, args.timeout)
    else:
        report = compare_reports(json.loads(Path(args.stock).read_text(encoding="utf-8")), json.loads(Path(args.candidate).read_text(encoding="utf-8")))
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(path.resolve()), "status": report.get("status", report.get("recommendation", "preflight"))}))
    return 2 if report.get("status") == "blocked" else 0


if __name__ == "__main__":
    raise SystemExit(main())
