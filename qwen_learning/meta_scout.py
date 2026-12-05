"""Optional bounded controller over checked numeric tool learning."""

from contextlib import closing
from pathlib import Path
import sqlite3
import time

HORIZON = 32
BOOTSTRAP = 3
MIN_BASELINE_MS = 0.5
SUPPORTED = "bounded_integer_minimization"


def bucket(job):
    domain = job["domain"]
    size = domain["x_max"] - domain["x_min"] + 1
    detail = (size * len(job["problem"]["targets"])).bit_length()
    return f"{SUPPORTED}:{'small' if size <= 100 else 'medium'}:work2^{detail}"


def decision(n, probes, base, gain, extra, admitted):
    worthwhile = probes >= BOOTSTRAP and gain > 0 and HORIZON * gain > extra
    if n == 0:
        return "baseline"
    if n % HORIZON == 0 or (base >= MIN_BASELINE_MS and probes < BOOTSTRAP):
        return "scout"
    if admitted and worthwhile:
        return "reuse"
    return "baseline"


def _ema(previous, value, count):
    return (0.75 * previous + 0.25 * value) if count else value


def run(workflow, job, context, baseline):
    """Use bounded probes, choose baseline or reuse, and retain only aggregate timings."""
    state = Path(workflow.state_dir)
    state.mkdir(parents=True, exist_ok=True)
    key = bucket(job)
    route = workflow.learner.choose(context, list((baseline, "convex_mean")),
                                    baseline=baseline, read_only=True)
    with closing(sqlite3.connect(state / "meta-v1.sqlite3", timeout=2)) as db, db:
        db.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, n INTEGER, probes INTEGER, "
                   "base REAL, gain REAL, extra REAL)")
        n, probes, base_ms, gain, extra = db.execute(
            "SELECT n,probes,base,gain,extra FROM meta WHERE key=?", (key,)).fetchone() or (0, 0, 0., 0., 0.)
        action = decision(n, probes, base_ms, gain, extra, route["mode"] == "learned")

        def call(*, train=False, force=None):
            t = time.perf_counter()
            out = workflow.run_job(job, learn=train, strategy=force, _persist=False, _read_only=not train)
            return out, (time.perf_counter() - t) * 1000

        executed = 0
        overhead = None
        matched = None
        if action == "reuse":
            result, elapsed = call(force=route["strategy"])
            if result["receipt"]["status"] != "verified":
                result, elapsed = call(force=baseline)
                action = "baseline_after_reuse_failure"
                gain = 0.
                probes = 0
        else:
            result, elapsed = call(force=baseline)
            if result["receipt"]["status"] == "verified":
                base_ms = _ema(base_ms, elapsed, n)
                if action == "scout":
                    sample, overhead = call(train=True)
                    verified = result["receipt"]["candidate"]
                    arms = [sample["receipt"]]
                    if sample["shadow_evaluation"] is not None:
                        arms.append(sample["shadow_evaluation"]["receipt"])
                    executed = len(arms)
                    matched = all(r["status"] == "verified" and r["candidate"] == verified for r in arms)
                    # Use independently checked solver+checker times; the full additional workflow
                    # time (learning and persistence included) is charged to the scouting decision.
                    observed = 0.
                    alternates = [a for a in arms if a["arm"]["strategy"] != baseline]
                    if matched and alternates:
                        observed = result["receipt"]["cost"]["verified_elapsed_ms"] - min(
                            a["cost"]["verified_elapsed_ms"] for a in alternates)
                    gain = _ema(gain, observed, probes) if matched else 0.
                    extra = _ema(extra, overhead, probes)
                    probes += 1
                    result["meta_scout_receipts"] = arms
        db.execute("INSERT INTO meta VALUES (?,?,?,?,?,?) ON CONFLICT(key) DO UPDATE SET "
                   "n=n+1,probes=excluded.probes,base=excluded.base,gain=excluded.gain,extra=excluded.extra",
                   (key, n+1, probes, base_ms, gain, extra))
    result["meta_learning"] = dict(action=action, bucket=key, prior_visits=n, paired_probes=probes,
                                   admitted_strategy=route["strategy"] if route["mode"] == "learned" else None,
                                   extra_dispatches=executed, extra_wall_ms=overhead, matched=matched,
                                   estimated_saving_ms=gain, estimated_scout_cost_ms=extra,
                                   reuse_horizon=HORIZON, exact_checker_required=True)
    return result

