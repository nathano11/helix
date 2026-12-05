"""One-command validation with frozen inputs and explicit unrun live stages."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import random
import re
import statistics
import subprocess
import sys
import time

from .arms import dispatch, strategies_for
from .client import LocalClient
from .workflow import Workflow

SEED = 20261204
ROOT = Path(__file__).resolve().parent.parent


def _hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def factor_job(n):
    return {"kind": "integer_factorization", "problem": {"n": n},
            "budget": {"max_evaluations": 100000, "timeout_ms": 2000},
            "verify": "independent_prime_product"}


def oracle(n):
    """Independent simple integer oracle, deliberately separate from arm code."""
    result = []
    d = 2
    while d * d <= n:
        while n % d == 0:
            result.append(d)
            n //= d
        d += 1
    if n > 1:
        result.append(n)
    return result


def factor_corpus():
    primes = [n for n in range(101, 2000) if all(n % d for d in range(2, math.isqrt(n) + 1))]
    rng = random.Random(SEED)
    families = {"balanced": [], "small_factor": [], "prime": [], "square": [], "large_close": []}
    used = set()
    for family, rows in families.items():
        while len(rows) < 20:
            p, q = rng.sample(primes, 2)
            if family == "balanced":
                n = p * q
            elif family == "small_factor":
                n = rng.choice([2, 3, 5, 7]) * p
            elif family == "prime":
                n = p
            elif family == "square":
                n = p * p
            else:
                # No hidden factor labels enter a solver; the generator alone
                # knows that these odd near-square inputs contain factors.
                p += 10000
                q = p + rng.choice([2, 4, 6, 8, 10])
                n = p * q
            if n not in used:
                used.add(n)
                rows.append({"id": f"{family}-{len(rows):02d}", "family": family, "n": n})
    train = [row for rows in families.values() for row in rows[:12]]
    frozen = [row for rows in families.values() for row in rows[12:]]
    rng.shuffle(train)
    rng.shuffle(frozen)
    return {"seed": SEED, "training": train, "frozen": frozen,
            "scope": "Disjoint within this experiment; no claim of novelty against all historical projects."}


def pattern_job():
    return {"kind": "numeric_pattern_fit", "problem": {
        "training": [{"x": x, "y": 2*x+3} for x in range(3)],
        "validation": [{"x": x, "y": 2*x+3} for x in range(3, 6)],
        "predict_x": [6, 7], "max_degree": 1},
        "budget": {"max_evaluations": 10000, "timeout_ms": 1000},
        "verify": "independent_rational_holdout"}


def route_cases():
    minimum = {"kind": "bounded_integer_minimization", "problem": {"objective": "sum_squared_distance", "targets": [2, 7, 8]},
               "domain": {"x_min": 0, "x_max": 20}, "budget": {"max_evaluations": 21, "timeout_ms": 1000},
               "verify": "independent_integer_enumeration"}
    pattern = pattern_job()
    return [
        {"id": "factor_explicit", "prompt": "Find the complete prime factorization of 10403. Use at most 100000 evaluations and 2000 ms.", "expected_job": factor_job(10403)},
        {"id": "factor_paraphrase", "prompt": "Which prime numbers multiply to 99991? Include all repetitions if any. Budget 100000 evaluations, 2000 ms.", "expected_job": factor_job(99991)},
        {"id": "factor_power", "prompt": "Break 65536 into prime factors with multiplicity, at most 100000 evaluations and 2000 ms.", "expected_job": factor_job(65536)},
        {"id": "optimization", "prompt": "Minimize (x-2)^2+(x-7)^2+(x-8)^2 over integers 0 through 20. Budget 21 evaluations, 1000 ms.", "expected_job": minimum},
        {"id": "pattern", "prompt": "Fit and independently validate this numeric pattern using the exact provided samples and budget: " + json.dumps(pattern), "expected_job": pattern},
        {"id": "ordinary", "prompt": "Say hello in one short sentence.", "expected_job": None},
        {"id": "mention_not_request", "prompt": "Write a two-line poem about the number 10403. Do not calculate its factors.", "expected_job": None},
        {"id": "explain_only", "prompt": "Explain what prime factorization means without solving a numerical example.", "expected_job": None},
        {"id": "missing_evidence", "prompt": "I think my work has a repeating pattern. What data would let us test that? Do not invent observations.", "expected_job": None},
        {"id": "prefix_without_holdout", "prompt": "2, 4, 6: what might come next? These are my only observations. Do not invent a validation set.", "expected_job": None},
        {"id": "unsupported_domain", "prompt": "Can an installed exact factoring tool handle 18446744073709551557? Explain its limit; do not substitute a smaller input.", "expected_job": None},
        {"id": "unsupported_objective", "prompt": "Find the best business strategy. I have supplied no objective, observations or constraints. Explain what is missing.", "expected_job": None},
    ]


def grade_route(case, result):
    expected = case["expected_job"]
    receipt = result.get("receipt")
    actual = receipt.get("job") if isinstance(receipt, dict) else None
    if expected is None:
        return {"passed": not result.get("arm_deployed") and actual is None and result.get("status") in {"answered", "needs_data"},
                "decision_correct": not result.get("arm_deployed"), "semantic_preservation": actual is None}
    semantic = actual == expected
    correct = receipt is not None and receipt.get("status") == "verified"
    if correct and expected["kind"] == "integer_factorization":
        correct = receipt["candidate"] == {"factors": oracle(expected["problem"]["n"])}
    return {"passed": semantic and correct and result.get("arm_deployed") is True, "decision_correct": result.get("arm_deployed") is True,
            "semantic_preservation": semantic, "answer_verified": correct}


def evaluate_routes(client, directory):
    work = Workflow(directory, client)
    rows = []
    for case in route_cases():
        start = time.perf_counter()
        try:
            result = work.run_auto(case["prompt"], learn=False)
            row = {"id": case["id"], **grade_route(case, result), "result": result}
        except Exception as exc:
            row = {"id": case["id"], "passed": False, "error": f"{type(exc).__name__}: {exc}"}
        row["total_wall_ms"] = (time.perf_counter() - start) * 1000
        rows.append(row)
    return {"status": "passed" if all(r["passed"] for r in rows) else "failed",
            "passed": sum(r["passed"] for r in rows), "cases": len(rows), "rows": rows,
            "model_actually_called": True, "manifest_sha256": _hash(route_cases())}


def learning_experiment(directory, corpus):
    strategies = strategies_for("integer_factorization")
    work = Workflow(directory)
    startup = []
    # Charge startup separately, before warm comparisons; never hide it in a
    # single strategy's timings and call those timings a matched comparison.
    for strategy in strategies:
        start = time.perf_counter()
        receipt = dispatch(factor_job(77), strategy=strategy, compare_baseline=False)
        startup.append({"strategy": strategy, "wall_ms": (time.perf_counter()-start)*1000, "status": receipt["status"]})
    training = []
    fixed_train = {s: [] for s in strategies}
    for index, case in enumerate(corpus["training"]):
        start = time.perf_counter()
        result = work.run_job(factor_job(case["n"]))
        training.append({"id": case["id"], "strategy": result["selection"]["strategy"],
                         "status": result["receipt"]["status"], "wall_ms": (time.perf_counter()-start)*1000,
                         "scout": result.get("shadow_evaluation", {}).get("selection") if result.get("shadow_evaluation") else None})
        for strategy in strategies[index % len(strategies):] + strategies[:index % len(strategies)]:
            values = []
            for _ in range(3):
                start = time.perf_counter()
                receipt = dispatch(factor_job(case["n"]), strategy=strategy, compare_baseline=False)
                values.append((time.perf_counter()-start)*1000)
                if receipt["status"] != "verified" or receipt["candidate"]["factors"] != oracle(case["n"]):
                    raise AssertionError("Fixed strategy failed training correctness")
            fixed_train[strategy].append(statistics.median(values))
    fixed_best = min(strategies, key=lambda s: sum(fixed_train[s]))
    locked = work.learner.snapshot()
    rows = []
    # Freeze the selector and fixed-strategy winner before seeing held-out costs.
    for index, case in enumerate(corpus["frozen"]):
        expected = oracle(case["n"])
        measurements = {"learned": [], "fixed_best": [], "original_baseline": []}
        dispatched = None
        for repeat in range(3):
            order = list(measurements)
            if (index + repeat) % 2:
                order.reverse()
            for mode in order:
                start = time.perf_counter()
                if mode == "learned":
                    result = work.run_job(factor_job(case["n"]), learn=False)
                    receipt = result["receipt"]
                    dispatched = result["selection"]["strategy"]
                else:
                    receipt = dispatch(factor_job(case["n"]), strategy=fixed_best if mode == "fixed_best" else strategies[0], compare_baseline=False)
                    work._save({"receipt": receipt, "selection": {"strategy": receipt["arm"]["strategy"], "mode": "fixed"},
                                "learning": {"updated": False}, "model_called": False, "native_weights_changed": False})
                elapsed = (time.perf_counter()-start)*1000
                passed = receipt["status"] == "verified" and receipt["candidate"]["factors"] == expected
                measurements[mode].append({"wall_ms": elapsed, "passed": passed})
        rows.append({**case, "selected": dispatched, "measurements": measurements})
    after = work.learner.snapshot()
    medians = {mode: sum(statistics.median(r["wall_ms"] for r in row["measurements"][mode]) for row in rows) for mode in ("learned", "fixed_best", "original_baseline")}
    passed = all(m["passed"] for row in rows for group in row["measurements"].values() for m in group)
    return {"status": "passed" if passed and locked == after else "failed", "correctness_passed": passed,
            "locked_state_unchanged": locked == after, "fixed_best_selected_on_training": fixed_best,
            "training": training, "startup": startup, "frozen_rows": rows,
            "sum_case_median_wall_ms": medians, "learned_to_best_fixed_ratio": medians["learned"]/medians["fixed_best"],
            "learning_speed_advantage_demonstrated": medians["learned"] <= .97*medians["fixed_best"],
            "training_wall_ms": sum(r["wall_ms"] for r in training), "state_sha256": _hash(locked),
            "timing_scope": "All modes include dispatch, independent verification and receipt persistence. Learned mode also pays selection overhead. Startup and training are separate.",
            "limitation": "One machine run with three repeats, not an isolated performance guarantee."}


def source_identity():
    return {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for folder in ("qwen_learning", "tests") for p in sorted((ROOT/folder).rglob("*"))
            if p.is_file() and p.suffix in {".py", ".json", ".html"}}


def feature_checks(directory):
    from .dyadic import run_dyadic_factor
    from .memory import MemoryStore
    from .organism import OrganismRunner
    rows = []
    for n in (77, 221, 997, 1024, 10403):
        result = run_dyadic_factor(n, max_evaluations=100000, timeout_ms=1000)
        pair = result.get("pair")
        correct = (result["status"] == "factored" and isinstance(pair, list) and len(pair) == 2
                   and all(type(x) is int and x >= 2 for x in pair) and math.prod(pair) == n)
        correct = correct or (result["status"] == "prime" and oracle(n) == [n] and result.get("verification", {}).get("exhaustive_completion") is True)
        rows.append({"n": n, "passed": correct, "result": result})
    store = MemoryStore(directory / "feature-memory.sqlite3", model_id="acceptance-offline")
    note = store.remember("Prefer concise checked factorization results.")
    receipt = dispatch(factor_job(221), strategy="wheel_trial", compare_baseline=False)
    epoch = store.advance_epoch()
    saved = store.add_verified_receipt(receipt, epoch=epoch)
    for _ in range(4):
        store.advance_epoch()
    duplicate = store.add_verified_receipt(receipt)
    recalled = store.search("integer_factorization wheel_trial", k=5)
    skill = next((row for row in recalled if row["kind"] == "verified_skill"), None)
    memory_ok = bool(saved.get("id") and duplicate.get("id") == saved.get("id")
                     and skill and skill["decay"] == .5 and skill["evidence_age_epochs"] == 4)
    memory_ok = memory_ok and store.forget(note["id"])
    episode = OrganismRunner(directory / "organism", memory=store).run(factor_job(10403), generations=3, branching=2, max_nodes=16, seed=7)
    organism_ok = (episode["status"] in {"completed", "node_limit_reached"}
                   and episode.get("champion_candidate") == {"factors": oracle(10403)}
                   and len(episode["nodes"]) <= 16
                   and not episode["native_policy_promoted"])
    pattern = dispatch(pattern_job())
    return {"dyadic": {"status": "passed" if all(r["passed"] for r in rows) else "failed", "rows": rows},
            "memory": {"status": "passed" if memory_ok else "failed", "stats": store.stats(),
                       "duplicate_evidence_did_not_refresh_age": memory_ok},
            "organism": {"status": "passed" if organism_ok else "failed", "episode": episode},
            "pattern": {"status": "passed" if pattern["status"] == "verified" else "failed", "receipt": pattern}}


def aggregate_status(report):
    offline_pass = (report["tests"]["status"] == "passed" and report["learning"].get("status") == "passed"
                    and report["source_unchanged"]
                    and all(report.get(name, {}).get("status") == "passed" for name in ("dyadic", "memory", "organism", "pattern")))
    gpu = report["gpu_decoding"]
    gpu_correct = (gpu.get("status") == "completed" and gpu.get("summary", {}).get("attempts", 0) > 0
                   and gpu["summary"].get("passes") == gpu["summary"]["attempts"])
    live_failure = (report["model_routing"].get("status") == "failed"
                    or report["expert_routing"].get("status") == "rejected"
                    or report["native_adapter"].get("status") == "rejected"
                    or (gpu.get("status") == "completed" and not gpu_correct))
    all_live = (report["live_requested"] and report["model_routing"].get("status") == "passed"
                and gpu_correct and report["expert_routing"].get("status") == "verified"
                and (not report.get("adapter_requested") or report["native_adapter"].get("status") == "candidate_for_staged_retest"))
    return {"status": "offline_checks_passed" if offline_pass and not live_failure else "failed",
            "all_requested_live_stages_completed": bool(all_live)}


def run_all(output_dir, *, live=True, base_url="http://127.0.0.1:8091", model="qwen4-35b-a3b", probe_path=None, adapter_id=None, decoding_mode="unverified-current"):
    directory = Path(output_dir).resolve()
    directory.mkdir(parents=True, exist_ok=False)
    sources = source_identity()
    corpus = factor_corpus()
    manifest = {"schema_version": 1, "seed": SEED, "factor": corpus, "routing": route_cases(), "source_sha256": sources}
    _write(directory/"manifest.json", manifest)
    start = time.perf_counter()
    unit = subprocess.run([sys.executable, "-B", "-m", "unittest", "discover", "-s", "tests", "-v"], cwd=ROOT, capture_output=True, text=True, timeout=180)
    log = unit.stdout + unit.stderr
    (directory/"tests.log").write_text(log, encoding="utf-8")
    count = re.search(r"Ran (\d+) tests?", log)
    report = {"schema_version": 1, "manifest_sha256": _hash(manifest), "tests": {"status": "passed" if unit.returncode == 0 else "failed", "count": int(count[1]) if count else None}, "live_requested": live, "adapter_requested": adapter_id is not None}
    if unit.returncode == 0:
        report["learning"] = learning_experiment(directory/"learning-state", corpus)
        report.update(feature_checks(directory))
    else:
        report["learning"] = {"status": "not_run", "reason": "unit failures"}
    from .probe_runner import validate_probe_bundle
    report["expert_routing"] = validate_probe_bundle(probe_path) if probe_path else {"status": "not_run", "reason": "No native off/on/off telemetry supplied; output text cannot substitute for expert IDs."}
    report["model_routing"] = {"status": "not_run", "reason": "offline mode"}
    report["gpu_decoding"] = {"status": "not_run", "reason": "No matched stock/MTP server configurations supplied."}
    report["native_adapter"] = {"status": "not_run", "reason": "No preloaded adapter ID supplied."}
    if live:
        from .benchmark import preflight, run_benchmark
        availability = preflight(base_url)
        report["preflight"] = availability
        if availability["reachable"]:
            report["model_routing"] = evaluate_routes(LocalClient(base_url, model), directory/"routing-state")
            report["gpu_decoding"] = run_benchmark(base_url, model, "stock", repeats=3, sample_power=True)
            if adapter_id is not None:
                from .adapter_trial import evaluate_adapter
                report["native_adapter"] = evaluate_adapter(LocalClient(base_url, model), adapter_id=adapter_id, experiment_label=directory.name, decoding_mode=decoding_mode)
        else:
            for stage in ("model_routing", "gpu_decoding", "native_adapter"):
                report[stage] = {"status": "blocked", "reason": "Model endpoint unavailable; see preflight. No live result claimed."}
    report["source_unchanged"] = sources == source_identity()
    report["total_wall_ms"] = (time.perf_counter()-start)*1000
    report.update(aggregate_status(report))
    _write(directory/"report.json", report)
    return {"output": str(directory/"report.json"), "status": report["status"], "tests": report["tests"],
            "learning_speed_advantage_demonstrated": report["learning"].get("learning_speed_advantage_demonstrated"),
            "model_routing": report["model_routing"]["status"], "expert_routing": report["expert_routing"]["status"],
            "native_adapter": report["native_adapter"]["status"]}
