"""Preregistered, locally fresh experiments for residue scheduling and batching.

Preparation never runs a solver. Source freeze and one-shot execution are separate
steps, so consumed holdouts cannot silently be retried after implementation changes.
Family labels and independent expected answers belong only to this evaluator.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import random
import runpy
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
SEED = 2026120407
VERSION = "geometry-evaluation-v1"
FAMILIES = ("close_factors", "far_factors", "prime_powers", "primes")
FIXED_VIEW = "mod16_24"
TRAIN_PER_FAMILY = 12
HOLDOUT_PER_FAMILY = 12
REPEATS = 3
BATCH_REPEATS = 4
MAX_POSITIONS = 4096
MAX_EVALUATIONS = 100000
TIMEOUT_MS = 30000


def _hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def _write_new(path, value):
    with Path(path).open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")


def _number(value):
    if isinstance(value, str) and value.isdecimal():
        value = int(value)
    return value if type(value) is int and 2 <= value <= 2**32-1 else None


def explicit_inputs(value):
    """Conservatively read known input schemas, never labels as solver inputs."""
    found = set()
    if isinstance(value, dict):
        number = _number(value.get("n"))
        if number is not None:
            found.add(number)
        # Reimann rank training rows use x=[n,feature]; repair uses x=[[n],...].
        features = value.get("x")
        if isinstance(features, list) and features:
            feature_rows = features if isinstance(features[0], list) else [features]
            for row in feature_rows:
                if row and (number := _number(row[0])) is not None:
                    found.add(number)
        # Earlier planned/consumed inputs include decimal strings under numbers.
        planned = value.get("numbers")
        if isinstance(planned, dict):
            for rows in planned.values():
                if isinstance(rows, list):
                    found.update(number for item in rows if (number := _number(item)) is not None)
        for child in value.values():
            found.update(explicit_inputs(child))
    elif isinstance(value, list):
        for child in value:
            found.update(explicit_inputs(child))
    return found


def known_exclusions(root=ROOT, historical_root=None):
    root = Path(root)
    historical_root = Path(historical_root) if historical_root else Path(r"C:\code\Reimann\organism_unified\artifacts")
    numbers, sources = set(range(2, 10001)), []
    folders = [("local_runs", root / "runs"), ("reimann_artifacts", historical_root)]
    for label, folder in folders:
        if not folder.is_dir():
            sources.append({"source": label, "available": False})
            continue
        for path in sorted(folder.rglob("*.json")):
            raw = path.read_bytes()
            if len(raw) > 64 * 1024 * 1024:
                raise ValueError(f"Prior input source exceeds bounded inspection size: {path}")
            payload = json.loads(raw)
            extracted = explicit_inputs(payload)
            if extracted or path.name == "factor-stress.json":
                numbers.update(extracted)
                sources.append({"source": label + "/" + path.relative_to(folder).as_posix(),
                                "sha256": hashlib.sha256(raw).hexdigest(), "explicit_input_count": len(extracted)})
    stress = root / "tests" / "test_factor_stress.py"
    if stress.is_file():
        namespace = runpy.run_path(str(stress), run_name="geometry_exclusion_only")
        structured = {n for _, n in namespace["structured_cases"]()}
        numbers.update(structured)
        sources.append({"source": "tests/test_factor_stress.py::structured_cases",
                        "sha256": hashlib.sha256(stress.read_bytes()).hexdigest(), "explicit_input_count": len(structured)})
    return numbers, {"sources": sources, "exhaustive_exclusion_ranges": [[2, 10000]],
                     "excluded_input_count": len(numbers), "excluded_inputs_sha256": _hash(sorted(numbers)),
                     "scope": "Disjoint from the listed recoverable local inputs; not a claim of global or historical novelty."}


def _prime(n):
    return n >= 2 and (n == 2 or n % 2 and all(n % d for d in range(3, math.isqrt(n)+1, 2)))


def independent_factors(n):
    """Simple consecutive trial oracle, separate from residue and wheel engines."""
    output, divisor = [], 2
    while divisor * divisor <= n:
        while n % divisor == 0:
            output.append(divisor)
            n //= divisor
        divisor += 1
    if n > 1:
        output.append(n)
    return output


def corpus(excluded=(), *, seed=SEED, training_per_family=TRAIN_PER_FAMILY,
           holdout_per_family=HOLDOUT_PER_FAMILY):
    """Generate labels for stratified analysis; only n reaches any solver."""
    if any(type(count) is not int or not 1 <= count <= 32 for count in (training_per_family, holdout_per_family)):
        raise ValueError("Each split needs one through 32 rows per family")
    rng, used = random.Random(seed), set(excluded) | set(range(2, 10001))
    primes = [n for n in range(101, 65522, 2) if _prime(n)]
    small = [n for n in primes if n < 1000]
    large = [n for n in primes if n > 10000]
    families = {}
    for family in FAMILIES:
        rows = []
        for _ in range(100000):
            if len(rows) == training_per_family + holdout_per_family:
                break
            if family == "close_factors":
                index = rng.randrange(0, len(large)-8)
                n = large[index] * large[index + rng.randrange(1, 8)]
            elif family == "far_factors":
                n = rng.choice(small) * rng.choice(large)
            elif family == "prime_powers":
                n = rng.choice(primes[:200]) ** rng.randrange(2, 6)
            else:
                n = rng.randrange(10001, 2**32-1) | 1
                if not _prime(n):
                    continue
            if n in used or not 10000 < n < 2**32:
                continue
            used.add(n)
            rows.append({"id": f"geometry-{family}-{len(rows):02d}", "family": family, "n": n})
        else:
            raise ValueError("Unable to generate a disjoint bounded corpus")
        families[family] = rows
    training = [r for rows in families.values() for r in rows[:training_per_family]]
    frozen = [r for rows in families.values() for r in rows[training_per_family:]]
    rng.shuffle(training)
    rng.shuffle(frozen)
    return {"seed": seed, "training": training, "frozen": frozen,
            "family_labels_reach_solver": False, "expected_factors_reach_solver": False}


def batch_corpus(seed=SEED+100):
    rng, used, rows = random.Random(seed), set(), []
    while len(rows) < 128:
        targets = tuple(sorted(rng.sample(range(-90, 91), 3)))
        if targets in used:
            continue
        used.add(targets)
        rows.append({"kind": "bounded_integer_minimization",
                     "problem": {"objective": "sum_squared_distance", "targets": list(targets)},
                     "domain": {"x_min": -100, "x_max": 100},
                     "budget": {"max_evaluations": 201, "timeout_ms": 1000},
                     "verify": "independent_integer_enumeration"})
    return {"seed": seed, "training": rows[:64], "frozen": rows[64:],
            "scope": "Separate full-workflow persistence comparison; labels never supplied."}


def prepare(directory, *, root=ROOT, historical_root=None):
    """Freeze inputs and decision rules without calling a candidate or baseline."""
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=False)
    excluded, provenance = known_exclusions(root, historical_root)
    manifest = {"schema_version": 1, "version": VERSION,
                "corpus": corpus(excluded), "batch_corpus": batch_corpus(), "exclusions": provenance,
                "protocol": {"repeats": REPEATS, "fixed_view": FIXED_VIEW,
                    "max_positions": MAX_POSITIONS, "max_evaluations": MAX_EVALUATIONS, "timeout_ms": TIMEOUT_MS,
                    "cache_mode": "off",
                    "batch": {"repeats": BATCH_REPEATS, "batch_size": 8,
                              "order": "ABBA whole-workload order; each mode starts from a fresh empty state per repeat",
                              "metric": "Whole64-job phase wall time including workflow initialization, synchronous queues, all prepared/final receipt writes and durable store flushes",
                              "claim_rule": "All exact candidates, strategy sequences, deterministic learner statistics and evidence counts agree; holdout changes no policy/memory; median paired batch/single ratio<0.95 with every whole-workload replicate faster."},
                    "controls": ["plain", FIXED_VIEW, "learned_residue", "wheel_trial", "rho_wheel"],
                    "training": "One unpaired calibration per training input and fixed view/control selects the fixed reference by total persisted wall time. Separate authenticated paired receipts train each residue view; every training cost is charged to the learned lifecycle. Reserve all holdouts before training, then freeze policy.",
                    "ordering": "Seeded randomized balanced paired order; no rerun after timing inspection.",
                    "primary_metric": "End-to-end wall time including selection, independent recheck and matched durable receipt I/O.",
                    "secondary_metrics": ["per-family correctness", "mask/setup/sensor work", "isqrt counts", "cold startup", "training cost", "amortized lifecycle cost"],
                    "correlation": "Moduli8,16,24 overlap: combined period is lcm48, not three independent sensors.",
                    "transformations": "Residue scheduling preserves the same task and Fermat position window; picture rotations are not evidence of integer-problem symmetry.",
                    "claim_rule": "No general gain unless all results pass, paired median ratio<0.95 versus training-selected strongest fixed control, upper95%bootstrap bound<1, every family ratio<=1.05, and inclusive lifecycle cost is lower.",
                    "holdout_reuse": "One claimed execution per manifest; incomplete attempts remain consumed and are never overwritten."}}
    manifest["manifest_sha256"] = _hash(manifest)
    _write_new(directory / "manifest.json", manifest)
    return {"directory": str(directory), "manifest_sha256": manifest["manifest_sha256"],
            "training": len(manifest["corpus"]["training"]), "frozen": len(manifest["corpus"]["frozen"])}


def _manifest(directory):
    value = json.loads((Path(directory) / "manifest.json").read_text(encoding="utf-8"))
    checksum = value.pop("manifest_sha256")
    if checksum != _hash(value) or value.get("version") != VERSION:
        raise ValueError("Manifest integrity or protocol version mismatch")
    value["manifest_sha256"] = checksum
    return value


def freeze(directory):
    """Stamp final implementation after all correctness tests, before timing."""
    from .evaluation import source_identity
    directory = Path(directory)
    manifest = _manifest(directory)
    stamp = {"manifest_sha256": manifest["manifest_sha256"], "source_sha256": source_identity(),
             "python": sys.version, "platform": sys.platform}
    stamp["freeze_sha256"] = _hash(stamp)
    _write_new(directory / "freeze.json", stamp)
    return {"freeze_sha256": stamp["freeze_sha256"], "sources": len(stamp["source_sha256"])}


def paired_summary(candidate, reference, *, seed=SEED):
    """Ratios compare same input after medians across its repeated measurements."""
    if set(candidate) != set(reference) or not candidate:
        raise ValueError("Paired measurements need identical nonempty case IDs")
    ratios = []
    for key in sorted(candidate):
        left, right = candidate[key], reference[key]
        if len(left) != len(right) or not left:
            raise ValueError("Paired measurements need equal repeat counts")
        if any(type(x) not in (int, float) or not math.isfinite(x) or x <= 0 for x in left + right):
            raise ValueError("Timing observations must be finite and positive")
        ratios.append(statistics.median(left) / statistics.median(right))
    rng = random.Random(seed)
    bootstrap = sorted(statistics.median(rng.choices(ratios, k=len(ratios))) for _ in range(2000))
    return {"cases": len(ratios), "median_ratio": statistics.median(ratios),
            "bootstrap95_low": bootstrap[49], "bootstrap95_high": bootstrap[1949],
            "method": "Seeded percentile bootstrap of per-case paired median ratios; descriptive uncertainty on this finite corpus."}


def _persist(path, value):
    """Match durable receipt persistence across every measured execution mode."""
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, sort_keys=True, separators=(",", ":"), allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())


def _execute(n, mode, receipt_path, *, policy=None, paired=False, split="evaluation"):
    from . import arms
    from .residue_factor import run_experiment, verify_experiment_receipt
    started = time.perf_counter()
    selection = policy.choose(n) if mode == "learned_residue" else None
    expected_contract = {"max_positions": MAX_POSITIONS, "max_evaluations": MAX_EVALUATIONS,
                         "timeout_ms": TIMEOUT_MS, "cache_mode": "off"}
    if selection and selection.get("measurement_budget") not in (None, expected_contract):
        raise ValueError("Learned view measurement contract differs from the frozen experiment budget")
    view = selection["view"] if selection else mode
    if view in ("wheel_trial", "rho_wheel"):
        job = {"kind": "integer_factorization", "problem": {"n": n},
               "budget": {"max_evaluations": MAX_EVALUATIONS, "timeout_ms": TIMEOUT_MS},
               "verify": "independent_prime_product"}
        receipt = arms.dispatch(job, strategy=view, compare_baseline=False)
        verified = arms.verify_receipt(receipt, timeout_ms=TIMEOUT_MS)
    else:
        job = {"n": n, "view": view, "max_positions": MAX_POSITIONS,
               "max_evaluations": MAX_EVALUATIONS, "timeout_ms": TIMEOUT_MS,
               "cache_mode": "off", "split": split}
        receipt = run_experiment(n, view=view, max_positions=MAX_POSITIONS,
                                 max_evaluations=MAX_EVALUATIONS, timeout_ms=TIMEOUT_MS,
                                 compare_baseline=paired, cache_mode="off", split=split)
        verified = verify_experiment_receipt(receipt, timeout_ms=TIMEOUT_MS)
    persisted = {"n": n, "mode": mode, "selected_view": view, "selection": selection,
                 "authenticated_and_rechecked": verified, "receipt": receipt}
    _persist(Path(receipt_path), persisted)
    wall = (time.perf_counter()-started)*1000
    candidate = receipt.get("candidate")
    # The evaluator's oracle is deliberately outside the measured candidate path.
    semantic = receipt.get("job") == job
    correct = verified and semantic and candidate == {"factors": independent_factors(n)}
    return {"n": n, "mode": mode, "selected_view": view, "selection": selection,
            "passed": bool(correct), "semantic_preservation": semantic, "wall_ms": wall, "receipt": receipt,
            "timing_scope": "selection, solver/setup/fallback, signing, authentication and independent recheck, full durable receipt persistence"}


def _cold_worker(directory, mode, n, output):
    """Fresh interpreter probe uses a training input, never an extra holdout."""
    from .residue_learning import ResiduePolicy
    policy = ResiduePolicy(Path(directory) / "policy") if mode == "learned_residue" else None
    result = _execute(n, mode, output, policy=policy)
    print(json.dumps({"passed": result["passed"], "wall_ms": result["wall_ms"],
                      "selected_view": result["selected_view"]}))


def run(directory):
    """Consume a frozen manifest once. Caller owns the quiet timing window."""
    from .evaluation import source_identity
    from .residue_factor import fixed_views
    from .residue_learning import ResiduePolicy
    directory = Path(directory).resolve()
    manifest = _manifest(directory)
    stamp = json.loads((directory / "freeze.json").read_text(encoding="utf-8"))
    freeze_hash = stamp.pop("freeze_sha256")
    if freeze_hash != _hash(stamp) or stamp["manifest_sha256"] != manifest["manifest_sha256"]:
        raise ValueError("Frozen source stamp does not match this manifest")
    if stamp["source_sha256"] != source_identity():
        raise ValueError("Sources changed after freeze; prepare a new experiment before timing")
    _write_new(directory / "started.json", {"manifest_sha256": manifest["manifest_sha256"],
                                            "freeze_sha256": freeze_hash, "holdout_consumed": True})
    receipts = directory / "receipts"
    receipts.mkdir()
    started = time.perf_counter()
    report = {"version": VERSION, "manifest_sha256": manifest["manifest_sha256"],
              "freeze_sha256": freeze_hash, "source_sha256": stamp["source_sha256"],
              "status": "incomplete", "training": [], "calibration": [], "holdout": [],
              "cold": [], "gain_demonstrated": False}
    rng = random.Random(SEED+1)
    modes = list(fixed_views()) + ["wheel_trial", "rho_wheel"]
    try:
        training_started = time.perf_counter()
        mark = training_started
        policy = ResiduePolicy(directory / "policy")
        policy.reserve_evaluation([row["n"] for row in manifest["corpus"]["frozen"]])
        report["policy_initialization_ms"] = (time.perf_counter()-mark)*1000
        # Calibration is unpaired so its fixed reference includes precisely the
        # same dispatch, checker and persistence work as later heldout calls.
        for index, row in enumerate(manifest["corpus"]["training"]):
            order = rng.sample(modes, len(modes))
            for mode in order:
                result = _execute(row["n"], mode, receipts / f"cal-{index:03d}-{mode}.json", split="training")
                result.update(case_id=row["id"], family=row["family"])
                report["calibration"].append(result)
        means = {mode: statistics.mean(row["wall_ms"] for row in report["calibration"] if row["mode"] == mode)
                 for mode in modes}
        successful = [mode for mode in modes if all(row["passed"] for row in report["calibration"] if row["mode"] == mode)]
        if not successful:
            raise RuntimeError("No fixed control completed all training calibration cases correctly")
        best_fixed = min(successful, key=lambda mode: (means[mode], modes.index(mode)))
        report["best_fixed"] = {"mode": best_fixed, "training_mean_persisted_wall_ms": means[best_fixed],
                                "all_training_means_ms": means, "selection_scope": "training only"}
        for index, row in enumerate(manifest["corpus"]["training"]):
            for view in rng.sample(list(fixed_views()), len(fixed_views())):
                mark = time.perf_counter()
                result = _execute(row["n"], view, receipts / f"train-{index:03d}-{view}.json", paired=True, split="training")
                observation = policy.observe(result["receipt"], split="training", timeout_ms=TIMEOUT_MS)
                result.update(case_id=row["id"], family=row["family"], observation=observation,
                              training_total_ms=(time.perf_counter()-mark)*1000)
                report["training"].append(result)
        frozen_policy = policy.snapshot()
        _write_new(directory / "frozen-policy.json", frozen_policy)
        report["training_total_ms"] = (time.perf_counter()-training_started)*1000
        report["training_timing_scope"] = "Entire policy initialization/reservation, calibration, paired training, authentication, oracle auditing, state persistence and frozen-policy write"
        report["training_updates"] = sum(row["observation"].get("updated") is True for row in report["training"])
        report["training_rejections"] = {}
        for row in report["training"]:
            if not row["observation"].get("updated"):
                reason = row["observation"].get("reason", "unspecified")
                report["training_rejections"][reason] = report["training_rejections"].get(reason, 0) + 1
        report["frozen_policy_sha256"] = _hash(frozen_policy)
        evaluation_modes = list(dict.fromkeys(["plain", FIXED_VIEW, "learned_residue", "wheel_trial", "rho_wheel", best_fixed]))
        for mode in evaluation_modes:
            mark = time.perf_counter()
            child = subprocess.run([sys.executable, "-B", "-m", "qwen_learning.geometry_evaluation", "_cold",
                                    str(directory), mode, str(manifest["corpus"]["training"][0]["n"]),
                                    str(receipts / f"cold-{mode}.json")], cwd=ROOT, capture_output=True, text=True, timeout=90)
            cold_ms = (time.perf_counter()-mark)*1000
            if child.returncode:
                raise RuntimeError("Cold-start worker failed: " + child.stderr[-2000:])
            result = json.loads(child.stdout)
            report["cold"].append(dict(result, mode=mode, process_total_ms=cold_ms,
                                       scope="fresh interpreter, imports, policy load when applicable, one training-input execution and durable receipt"))
        for repeat in range(REPEATS):
            rows = rng.sample(manifest["corpus"]["frozen"], len(manifest["corpus"]["frozen"]))
            base_order = rng.sample(evaluation_modes, len(evaluation_modes))
            for index, row in enumerate(rows):
                shift = (index+repeat) % len(base_order)
                for mode in base_order[shift:] + base_order[:shift]:
                    result = _execute(row["n"], mode, receipts / f"eval-{repeat}-{row['id']}-{mode}.json", policy=policy)
                    result.update(case_id=row["id"], family=row["family"], repeat=repeat)
                    report["holdout"].append(result)
        report["policy_unchanged"] = frozen_policy == policy.snapshot()
        report["source_unchanged"] = stamp["source_sha256"] == source_identity()
        summarize(report, evaluation_modes)
        report["batch"] = batch_experiment(directory / "batch", manifest["batch_corpus"])
        report["source_unchanged"] = stamp["source_sha256"] == source_identity()
        report["status"] = "passed" if (report["policy_unchanged"] and report["source_unchanged"]
                            and report["batch"]["status"] == "passed"
                            and all(row["passed"] for stage in ("calibration", "training", "holdout", "cold") for row in report[stage])) else "failed"
    except Exception as exc:
        report["error"] = {"type": type(exc).__name__, "message": str(exc)}
    finally:
        if report["status"] != "passed":
            report["gain_demonstrated"] = False
        report["total_wall_ms"] = (time.perf_counter()-started)*1000
        report["limitation"] = "Finite local CPU experiment; no native Qwen, GPU, MTP, universal factoring or rotation symmetry gain is implied. Interrupted attempts remain consumed."
        report["verification_comparison_scope"] = "Strong controls use the installed authenticated-arm verifier; residue experiments use independent integer-trial verification. Timings include their actual full implementations, not isolated algebra or directly comparable primitive-work counts."
        _write_new(directory / "report.json", report)
    return {"status": report["status"], "report": str(directory / "report.json"),
            "gain_demonstrated": report["gain_demonstrated"], "error": report.get("error")}


def summarize(report, modes):
    """Apply preregistered comparisons; never select a control using holdouts."""
    reference = report["best_fixed"]["mode"]
    results = {}
    for mode in modes:
        subsets = {}
        for family in ("all", *FAMILIES):
            rows = [row for row in report["holdout"] if family == "all" or row["family"] == family]
            def measurements(name):
                values = {}
                for row in rows:
                    if row["mode"] == name:
                        values.setdefault(row["case_id"], []).append(row["wall_ms"])
                return values
            subsets[family] = paired_summary(measurements(mode), measurements(reference))
        results[mode] = subsets
    report["comparisons_to_training_best_fixed"] = results
    learned = results["learned_residue"]
    learned_total = sum(row["wall_ms"] for row in report["holdout"] if row["mode"] == "learned_residue")
    fixed_total = sum(row["wall_ms"] for row in report["holdout"] if row["mode"] == reference)
    cold = {row["mode"]: row["process_total_ms"] for row in report["cold"]}
    learned_lifecycle = report["training_total_ms"] + cold["learned_residue"] + learned_total
    fixed_lifecycle = cold[reference] + fixed_total
    report["lifecycle"] = {"learned_ms": learned_lifecycle, "fixed_ms": fixed_lifecycle,
                           "learned_training_included": True,
                           "fixed_with_its_calibration_ms": fixed_lifecycle + sum(row["wall_ms"] for row in report["calibration"]),
                           "fixed_selection_training_excluded": "Conservative fixed-control reference receives its training-selected identity for free."}
    correct = all(row["passed"] for stage in ("calibration", "training", "holdout", "cold") for row in report[stage])
    report["gain_demonstrated"] = bool(correct and report["policy_unchanged"] and report["source_unchanged"]
        and learned["all"]["median_ratio"] < .95 and learned["all"]["bootstrap95_high"] < 1
        and all(learned[family]["median_ratio"] <= 1.05 for family in FAMILIES)
        and learned_lifecycle < fixed_lifecycle)


def _policy_comparison(state):
    keys = ("observations", "utility", "weight", "verified_evaluations", "baseline_evaluations", "metric", "arm_version")
    return {context: {name: {key: record.get(key) for key in keys} for name, record in values.items()}
            for context, values in state["contexts"].items()}


def _minimum(job):
    targets = job["problem"]["targets"]
    values = [(sum((x-target)**2 for target in targets), x)
              for x in range(job["domain"]["x_min"], job["domain"]["x_max"]+1)]
    objective, x = min(values)
    return {"x": x, "objective": objective}


def batch_experiment(directory, data, *, repeats=BATCH_REPEATS):
    """Matched full workflows; batching changes durability boundaries, not proof."""
    from .workflow import Workflow
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    records = []
    for repeat in range(repeats):
        by_mode = {}
        order = ("single", "batch") if repeat % 4 in (0, 3) else ("batch", "single")
        for mode in order:
            state_dir = directory / f"{repeat}-{mode}"
            started = time.perf_counter()
            work = Workflow(state_dir)
            if mode == "single":
                training = [work.run_job(job) for job in data["training"]]
                batch_training = None
            else:
                batch_training = work.run_batch(data["training"], phase="learn", batch_size=8)
                training = batch_training["results"]
            training_ms = (time.perf_counter()-started)*1000
            policy = work.learner.snapshot()
            memory = work.memory.stats()
            started = time.perf_counter()
            if mode == "single":
                heldout = [work.run_job(job, learn=False) for job in data["frozen"]]
                batch_heldout = None
            else:
                batch_heldout = work.run_batch(data["frozen"], phase="holdout", batch_size=8)
                heldout = batch_heldout["results"]
            heldout_ms = (time.perf_counter()-started)*1000
            unchanged = policy == work.learner.snapshot() and memory == work.memory.stats()
            rows = training + heldout
            correct = all(result["receipt"]["status"] == "verified" and result["receipt"]["job"] == job
                          and result["receipt"]["candidate"] == _minimum(job)
                          for result, job in zip(rows, data["training"]+data["frozen"]))
            payload = {"mode": mode, "repeat": repeat, "training": training, "heldout": heldout,
                       "batch_training": batch_training, "batch_heldout": batch_heldout,
                       "training_ms": training_ms, "heldout_ms": heldout_ms,
                       "policy": policy, "memory": memory, "holdout_state_unchanged": unchanged}
            _write_new(directory / f"{repeat}-{mode}.json", payload)
            by_mode[mode] = {"mode": mode, "training_ms": training_ms, "heldout_ms": heldout_ms,
                             "correct": correct, "holdout_state_unchanged": unchanged,
                             "strategies": [row["receipt"]["arm"]["strategy"] for row in rows],
                             "policy": _policy_comparison(policy),
                             "memory": {key: memory[key] for key in ("rows", "verified_skills", "evidence_events", "current_epoch")},
                             "flush_ms": None if mode == "single" else batch_training["cost"]["flush_ms"]+batch_heldout["cost"]["flush_ms"]}
        equivalent = all(by_mode["single"][key] == by_mode["batch"][key] for key in ("strategies", "policy", "memory"))
        records.append({"repeat": repeat, "order": list(order), "equivalent": equivalent,
                        "modes": by_mode,
                        "training_ratio": by_mode["batch"]["training_ms"]/by_mode["single"]["training_ms"],
                        "heldout_ratio": by_mode["batch"]["heldout_ms"]/by_mode["single"]["heldout_ms"]})
    passed = all(row["equivalent"] and all(mode["correct"] and mode["holdout_state_unchanged"]
                                          for mode in row["modes"].values()) for row in records)
    phases = {}
    for phase in ("training", "heldout"):
        ratios = [row[phase+"_ratio"] for row in records]
        phases[phase] = {"median_ratio": statistics.median(ratios), "paired_ratios": ratios,
                         "repeatable_gain_demonstrated": passed and statistics.median(ratios) < .95 and all(x < 1 for x in ratios)}
    return {"status": "passed" if passed else "failed", "records": records, "phases": phases,
            "scope": f"{repeats} whole-workload paired repetitions on the same preregistered tasks and fresh matched states; local synchronous persistence costs only. Each timing includes every durable receipt/store write, including final flush.",
            "durability_tradeoff": "Up to8 jobs consolidate together; crash recovery may expose a prepared block requiring inspection, rather than8 independently committed requests."}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "freeze", "run", "_cold"))
    parser.add_argument("directory")
    parser.add_argument("extra", nargs="*")
    args = parser.parse_args()
    if args.action == "_cold":
        _cold_worker(args.directory, args.extra[0], int(args.extra[1]), args.extra[2])
    else:
        print(json.dumps(globals()[args.action](args.directory), indent=2))
