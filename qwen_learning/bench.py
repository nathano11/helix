"""Harness benchmark client: honest latency/throughput numbers for the
service API, local or remote (Windows and Linux).

Measures /health, /api/status, and deterministic job kinds (factor, sat,
tower) sequentially and with bounded concurrency; reports min / median /
p95 / max latency and requests per second. Pure stdlib so it runs
anywhere the harness runs.
"""
from __future__ import annotations

import json
import statistics
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from .service import MAX_BODY_BYTES

JOBS = {
    "factor": {"kind": "integer_factorization", "problem": {"n": 100160063},
               "budget": {"max_evaluations": 200_000, "timeout_ms": 5_000},
               "verify": "independent_prime_product"},
    "sat": {"kind": "sat", "problem": {"n_vars": 3,
                                       "clauses": [[1, 2], [-1, 3], [-2, -3], [1, -2]]},
            "budget": {"max_evaluations": 1_000_000, "timeout_ms": 30_000},
            "verify": "independent_sat_check"},
    "tower": {"kind": "inverse_tower",
              "problem": {"n": 8, "target_sum": 100,
                          "observations": [[j, 0] for j in range(1, 16)]},
              "budget": {"max_evaluations": 1_000_000, "timeout_ms": 30_000},
              "verify": "independent_parity_check"},
}


def _request(base_url: str, token: str, path: str, payload=None) -> tuple[float, int]:
    """One request; returns (elapsed_ms, http_status)."""
    url = base_url.rstrip("/") + path
    body = json.dumps(payload).encode() if payload is not None else None
    request = urllib.request.Request(url, data=body, method="POST" if body else "GET")
    request.add_header("X-Qwen-Token", token)
    if body:
        request.add_header("Content-Type", "application/json")
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            response.read(min(MAX_BODY_BYTES + 1, 1 << 20))
            status = response.status
    except urllib.error.HTTPError as exc:
        status = exc.code
    except (urllib.error.URLError, TimeoutError, OSError):
        status = 0
    return (time.perf_counter() - started) * 1000, status


def bench(base_url: str, token: str, requests: int = 60,
          concurrency: int = 1, jobs: str = "health,status,factor,sat,tower") -> dict:
    """Run the chosen endpoints and return per-endpoint statistics."""
    if not 1 <= requests <= 10000:
        raise ValueError("requests must be from 1 through 10000")
    if not 1 <= concurrency <= 32:
        raise ValueError("concurrency must be from 1 through 32")
    report = {"base_url": base_url, "requests_per_endpoint": requests,
              "concurrency": concurrency, "endpoints": {}}
    selected = [name.strip() for name in jobs.split(",") if name.strip()]
    for name in selected:
        if name == "health":
            def call():
                return _request(base_url, token, "/health")
        elif name == "status":
            def call():
                return _request(base_url, token, "/api/status")
        elif name in JOBS:
            def call(job=JOBS[name]):
                return _request(base_url, token, "/api/job", {"job": job, "learn": False,
                                                              "explore": False, "meta": False})
        else:
            raise ValueError(f"unknown endpoint: {name}")
        latencies, errors, contended, started = [], 0, 0, time.perf_counter()
        if concurrency == 1:
            for _ in range(requests):
                elapsed, status = call()
                if status not in (200, 503, 409):
                    errors += 1
                if status == 409:
                    contended += 1
                latencies.append(elapsed)
        else:
            with ThreadPoolExecutor(max_workers=concurrency) as pool:
                for elapsed, status in pool.map(lambda _i: call(), range(requests)):
                    if status not in (200, 503, 409):
                        errors += 1
                    if status == 409:
                        contended += 1
                    latencies.append(elapsed)
        wall = time.perf_counter() - started
        latencies.sort()
        report["endpoints"][name] = {
            "requests": requests, "errors": errors, "contended_serialized": contended,
            "requests_per_second": round(requests / wall, 2) if wall else None,
            "min_ms": round(latencies[0], 2) if latencies else None,
            "median_ms": round(statistics.median(latencies), 2) if latencies else None,
            "p95_ms": round(latencies[min(len(latencies) - 1, int(len(latencies) * 0.95))], 2)
            if latencies else None,
            "max_ms": round(latencies[-1], 2) if latencies else None,
        }
    return report
