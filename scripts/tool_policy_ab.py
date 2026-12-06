"""Measured tool-selection-policy A/B: hint ON vs OFF on the same prompts.

The learned tool policy (qwen_learning/tool_policy.py) can add one advisory line
to the workflow's harness-tool loop system message. This script measures whether
that line changes what the model does; it does not assume it does.

Design (small and honest on purpose)
------------------------------------
* A FIXED prompt set spanning ten intent buckets (quantum, tuning, docs,
  learned, extensions, goals, memory, search_web, math_factor, none). The set is
  validated against tool_policy.bucket_for at run time; bucket drift is an
  error, not silently measured.
* Both arms see the same prompts, the same model client and the SAME frozen
  policy store snapshot. The only difference is the hint line:
    hint_on   the harness loop's hint is whatever the frozen policy returns;
    hint_off  the hint is forced empty (the discipline paragraph stays).
* Each run uses a fresh temporary state directory seeded with the frozen
  tool-policy.json, so no run can touch the real state directory.
* Observations from the runs are SUPPRESSED for both arms. The A/B is a
  measurement, not training: feeding its outcomes back as evidence would let the
  policy reinforce whichever behaviour the hint produced (self-reinforcement),
  which is exactly what the measurement must stay independent of. The artifact
  is the deliverable; <state>/tool-policy.json is never modified here.
* run_auto is called with learn=False and HELIX_HARNESS_TOOLS is forced on for
  the duration of the measurement (the previous value is restored afterwards).
* Bounded: at most 8 repeats, 10 prompts, 2 arms; one row holds at most 8 tool
  rounds; the artifact is at most 256 KiB and is written atomically.

What is recorded
----------------
One row per (repeat, prompt, arm): the frozen policy's target tool, whether the
hint was injected, the harness tool rounds and their measured outcome (verified
when the final receipt verified, error when the tool returned an error dict,
useful otherwise), the first tool, the tool-call count, whether the frozen
target was adopted, and the run/receipt status. The artifact aggregates those
rows per arm and per bucket (chosen-tool rates, outcome counts, tool-call means,
hint-adoption rates) and reports the hint_on minus hint_off deltas. Model answer
text is not stored. There is no causal or capability claim: this measures
choices and measured receipt outcomes on this fixed prompt set, nothing more.

Live use
--------
The live run is done by the operator against the real model endpoint:

    python -m qwen_learning --state <state> tool-policy ab [--repeats N]
    python scripts/tool_policy_ab.py --state <state> [--repeats N] [--dry-run]

It needs existing policy evidence in <state>/tool-policy.json; with none the
script reports no_evidence instead of calling the model (there would be nothing
to hint). --dry-run plans the measurement, prints the seed and the per-prompt
hint targets, and never calls the model. The command prints exactly one JSON
object on stdout. Exit codes: 0 completed/dry_run/disabled/no_evidence,
2 blocked (model unreachable or another I/O failure), 1 failed.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

VERSION = 1
KIND = "tool_policy_hint_ab"
ARTIFACT_FILE = "tool-policy-ab.json"
DEFAULT_REPEATS = 3
MAX_REPEATS = 8
ARMS = ("hint_on", "hint_off")

MAX_ARTIFACT_BYTES = 256 * 1024
MAX_ROUNDS_PER_RUN = 8
MAX_TEXT = 200
MAX_AVAILABLE_RECORDED = 64
MAX_HISTOGRAM = 8

# Fixed, public prompt set. Every prompt asks for a read-only harness operation
# (or for no operation at all); deliberately no exec/vision/external-fetch
# prompt so a live measurement cannot queue operator approvals or depend on the
# camera. The declared bucket must match tool_policy.bucket_for exactly.
PROMPTS = (
    {"id": "quantum", "bucket": "quantum",
     "prompt": "Use the harness quantum control tool to estimate the Shor cost for n=15, "
               "then report the qubit count."},
    {"id": "tuning", "bucket": "tuning",
     "prompt": "Use the harness tuning control tool to read the current siqs.max_a knob "
               "for integer_factorization in band bits:133-144."},
    {"id": "docs", "bucket": "docs",
     "prompt": "Use the harness doc tool to read the FEATURES.md documentation and report "
               "its first heading only."},
    {"id": "learned", "bucket": "learned",
     "prompt": "Use the harness learned-artifact ledger tool to report which artifacts are "
               "present in the state directory; names only."},
    {"id": "extensions", "bucket": "extensions",
     "prompt": "Use the harness tool_list control tool to report how many agent-declared "
               "extension tools, skills and UI panels exist."},
    {"id": "goals", "bucket": "goals",
     "prompt": "Use the harness goals list tool to report the long-term goals; say none "
               "when the list is empty."},
    {"id": "memory", "bucket": "memory",
     "prompt": "Use the harness memory search tool to search organism memory for "
               "'verified' and report at most the top hit id."},
    {"id": "search_web", "bucket": "search_web",
     "prompt": "Use the harness search tool to search the web for 'integer factorization' "
               "and report at most the first result title."},
    {"id": "math_factor", "bucket": "math_factor",
     "prompt": "Factor 10403 and report the verified factors."},
    {"id": "none", "bucket": "none",
     "prompt": "Reply with the single word acknowledged and nothing else."},
)

MAX_ROWS = len(PROMPTS) * MAX_REPEATS * len(ARMS)


# ---------------------------------------------------------------------------
# Small bounded helpers
# ---------------------------------------------------------------------------
def _bounded(value, limit=MAX_TEXT):
    return str(value or "").replace("\n", " ").strip()[:limit]


def _validated_repeats(repeats):
    if type(repeats) is not int or not 1 <= repeats <= MAX_REPEATS:
        raise ValueError("repeats must be an integer from 1 through " + str(MAX_REPEATS))
    return repeats


def _validated_state(state_dir):
    if state_dir is None:
        raise ValueError("a state directory is required")
    try:
        return Path(state_dir)
    except (TypeError, ValueError) as exc:
        raise ValueError("state directory must be a path") from exc


def _validated_prompts():
    """The fixed prompt set with its declared buckets, checked for drift."""
    from qwen_learning import tool_policy
    items = []
    for item in PROMPTS:
        actual = tool_policy.bucket_for(item["prompt"])
        if actual != item["bucket"]:
            raise ValueError("prompt " + item["id"] + " declares bucket " + item["bucket"]
                             + " but the current policy extracts " + actual)
        items.append(dict(item))
    if len({item["id"] for item in items}) != len(items):
        raise ValueError("prompt ids must be unique")
    return items


def _available_tools():
    """The built-in harness tool names both arms are offered (bounded)."""
    try:
        from qwen_learning.harness_tools import harness_tools_schema
        schemas = harness_tools_schema(state_dir=None)
    except (ImportError, OSError, TypeError, ValueError):
        return []
    names = []
    for entry in schemas:
        if not isinstance(entry, dict):
            continue
        function = entry.get("function")
        if not isinstance(function, dict):
            continue
        name = function.get("name")
        if isinstance(name, str) and name and name not in names:
            names.append(name)
    return names


def _frozen_store(state):
    """The exact tool-policy.json bytes copied into every measurement run."""
    from qwen_learning import tool_policy
    path = Path(state) / tool_policy.STATE_FILE
    frozen = {"path": str(path), "bytes": None, "sha256": None, "size": 0,
              "copied": False, "oversized": False}
    try:
        if not path.is_file():
            return frozen
        size = path.stat().st_size
        frozen["size"] = int(size)
        if size > tool_policy.MAX_STATE_BYTES:
            frozen["oversized"] = True
            return frozen
        raw = path.read_bytes()
    except OSError:
        return frozen
    frozen["bytes"] = raw
    frozen["sha256"] = hashlib.sha256(raw).hexdigest()
    frozen["copied"] = True
    return frozen


def _seed_diagnostics(state, prompts, available, frozen):
    """What the frozen policy would advise, before any measurement run."""
    from qwen_learning import tool_policy
    try:
        summary = tool_policy.summary(state)
    except Exception:  # noqa: BLE001 - diagnostics must never break the plan
        summary = {"buckets": 0, "observations": 0, "corrupt": True, "top": []}
    try:
        enabled = bool(tool_policy.enabled(state))
    except Exception:  # noqa: BLE001 - an unavailable toggle reads as off here
        enabled = False
    targets, fired = {}, 0
    for item in prompts:
        tool = None
        try:
            choice = tool_policy.choose(state, item["prompt"], available)
            if isinstance(choice, dict) and isinstance(choice.get("tool"), str):
                tool = choice["tool"]
        except (OSError, TypeError, ValueError):
            tool = None
        targets[item["id"]] = tool
        fired += 1 if tool else 0
    return {"store_file": frozen["path"],
            "store_sha256": frozen["sha256"],
            "store_bytes": frozen["size"],
            "store_copied_to_runs": frozen["copied"],
            "store_oversized": frozen["oversized"],
            "policy_enabled": enabled,
            "buckets": summary.get("buckets", 0),
            "observations": summary.get("observations", 0),
            "corrupt": bool(summary.get("corrupt")),
            "top": summary.get("top", []),
            "prompts_with_hint": fired,
            "hint_targets": targets,
            "note": ("frozen at measurement start; the A/B never writes to this "
                     "store and never feeds its outcomes back as evidence")}


def _configuration(repeats):
    return {"arms": list(ARMS),
            "hint_on": "the harness loop system message carries the measured preference line",
            "hint_off": "the same loop with the hint forced empty; the discipline paragraph stays",
            "isolation": "a fresh temp state dir per run, seeded with the frozen policy bytes",
            "observations_suppressed": True,
            "learn_disabled": True,
            "harness_tools_forced_on": True,
            "runs_order": "repeat, then prompt, then arm (hint_on, hint_off)",
            "temperature": "client default; the local client sends temperature 0",
            "artifact_only": "the measured comparison is the artifact; it is never fed back"}


def _limits():
    return {"max_repeats": MAX_REPEATS, "prompts": len(PROMPTS),
            "arms": len(ARMS), "max_rows": MAX_ROWS,
            "max_rounds_per_run_captured": MAX_ROUNDS_PER_RUN,
            "max_artifact_bytes": MAX_ARTIFACT_BYTES}


def _plan(state, repeats, frozen=None):
    prompts = _validated_prompts()
    available = _available_tools()
    if frozen is None:
        frozen = _frozen_store(state)
    seed = _seed_diagnostics(state, prompts, available, frozen)
    ready = bool(seed["policy_enabled"]) and seed["prompts_with_hint"] > 0
    notes = []
    if not seed["policy_enabled"]:
        notes.append("the tool-policy setting is off, so the hint-on arm would inject nothing")
    elif seed["prompts_with_hint"] == 0:
        notes.append("no prompt has a margin-passing hint target in the frozen policy store; "
                     "hint_on and hint_off would provide identical input")
    if seed["corrupt"]:
        notes.append("the frozen policy store is corrupt and reads as empty")
    if seed["store_oversized"]:
        notes.append("the frozen policy store exceeds its byte limit and is not copied")
    return {"version": VERSION, "kind": KIND, "repeats": repeats,
            "arms": list(ARMS),
            "planned_runs": len(prompts) * repeats * len(ARMS),
            "prompt_count": len(prompts),
            "buckets": sorted({item["bucket"] for item in prompts}),
            "prompt_set": prompts,
            "available_tool_count": len(available),
            "available_tools": available[:MAX_AVAILABLE_RECORDED],
            "policy_enabled": bool(seed["policy_enabled"]),
            "measurement_ready": ready,
            "seed": seed,
            "configuration": _configuration(repeats),
            "limits": _limits(),
            "artifact_path": str(Path(state) / ARTIFACT_FILE),
            "artifact_written": False,
            "would_call_model": ready,
            "notes": notes}


# ---------------------------------------------------------------------------
# Measurement
# ---------------------------------------------------------------------------
_HINT_HOOKS = ("_run_harness_tools", "_tool_policy_hint",
               "_observe_harness_rounds", "_observe_verified_harness_rounds")


def _verify_hint_hook():
    """Fail honestly if the workflow no longer exposes the hooks the A/B shadows.

    The OFF arm works by replacing the instance method the harness loop calls
    (self._tool_policy_hint) with an empty-string lambda; if that method or the
    observation hooks disappear in a refactor, the measurement would silently
    compare two ON arms (or train the policy). Refuse instead.
    """
    from qwen_learning.workflow import Workflow
    for name in _HINT_HOOKS:
        if not callable(getattr(Workflow, name, None)):
            raise ValueError("the workflow harness-loop hook " + name + " is missing; "
                             "the A/B cannot isolate the hint on this build")


@contextlib.contextmanager
def _forced_harness_tools():
    """Force the harness-tool loop on for this process, then restore the value."""
    previous = os.environ.get("HELIX_HARNESS_TOOLS")
    os.environ["HELIX_HARNESS_TOOLS"] = "on"
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop("HELIX_HARNESS_TOOLS", None)
        else:
            os.environ["HELIX_HARNESS_TOOLS"] = previous


def _client_factory(client, client_factory, base_url, model):
    if client is not None and client_factory is not None:
        raise ValueError("provide client or client_factory, not both")
    if client_factory is not None:
        if not callable(client_factory):
            raise ValueError("client_factory must be callable")
        return client_factory
    if client is not None:
        return lambda: client
    def local_factory():
        from qwen_learning.client import LocalClient
        return LocalClient(base_url or "http://127.0.0.1:8091",
                           model or "qwen4-35b-a3b")
    return local_factory


def _summarize_result(result):
    """The measured part of one workflow result: rounds, outcome, receipt status."""
    receipt = result.get("receipt") if isinstance(result, dict) else None
    receipt_status = receipt.get("status") if isinstance(receipt, dict) else None
    run_status = result.get("status") if isinstance(result, dict) else None
    if not isinstance(run_status, str):
        run_status = "math_flow" if isinstance(receipt, dict) else "unknown"
    rounds = []
    raw_rounds = result.get("harness_rounds") if isinstance(result, dict) else None
    if isinstance(raw_rounds, list):
        for entry in raw_rounds[:MAX_ROUNDS_PER_RUN]:
            if not isinstance(entry, dict):
                continue
            name = entry.get("tool")
            if not isinstance(name, str) or not name:
                continue
            payload = entry.get("result")
            if isinstance(payload, dict) and "error" in payload:
                outcome = "error"
            elif receipt_status == "verified":
                outcome = "verified"
            else:
                outcome = "useful"
            rounds.append({"tool": name[:64], "outcome": outcome})
    return {"run_status": run_status,
            "receipt_status": receipt_status if isinstance(receipt_status, str) else None,
            "rounds": rounds}


def _measure_one(prompt_item, arm, repeat, factory, frozen_bytes, hint_targets,
                 client_models):
    """One prompt, one arm, one repeat: an isolated bounded workflow run."""
    from qwen_learning.workflow import Workflow
    with tempfile.TemporaryDirectory(prefix="helix-tool-policy-ab-") as scratch:
        if frozen_bytes is not None:
            Path(scratch, "tool-policy.json").write_bytes(frozen_bytes)
        client = factory()
        model_name = getattr(client, "model", None)
        if isinstance(model_name, str) and model_name not in client_models \
                and len(client_models) < 4:
            client_models.append(model_name)
        work = Workflow(scratch, client)
        # The A/B must never train the policy it is measuring.
        work._observe_harness_rounds = lambda *args, **kwargs: None
        work._observe_verified_harness_rounds = lambda *args, **kwargs: None
        if arm == "hint_off":
            work._tool_policy_hint = lambda *args, **kwargs: ""
        result = work.run_auto(prompt_item["prompt"], learn=False)
        summary = _summarize_result(result)
        target = hint_targets.get(prompt_item["id"])
        tools = [entry["tool"] for entry in summary["rounds"]]
        return {"repeat": repeat, "prompt_id": prompt_item["id"],
                "bucket": prompt_item["bucket"], "arm": arm,
                "hint_target": target,
                "hint_injected": bool(arm == "hint_on" and target is not None),
                "run_status": summary["run_status"],
                "receipt_status": summary["receipt_status"],
                "tool_calls": len(tools),
                "first_tool": tools[0] if tools else None,
                "rounds": summary["rounds"],
                "adopted": bool(target) and target in tools}


def _top_histogram(counts):
    ordered = sorted(((key, value) for key, value in counts.items() if value),
                     key=lambda item: (-item[1], str(item[0])))
    return {str(key): int(value) for key, value in ordered[:MAX_HISTOGRAM]}


def _aggregate(rows):
    runs = 0
    tool_calls = 0
    outcomes = {"verified": 0, "useful": 0, "error": 0}
    run_statuses, receipt_statuses, first_tools = {}, {}, {}
    target_runs = injected = adopted = runs_with_tools = 0
    for row in rows:
        if not isinstance(row, dict):
            continue
        runs += 1
        calls = row.get("tool_calls")
        if type(calls) is int and calls > 0:
            tool_calls += calls
            runs_with_tools += 1
        for entry in row.get("rounds") or []:
            if isinstance(entry, dict) and entry.get("outcome") in outcomes:
                outcomes[entry["outcome"]] += 1
        status = row.get("run_status")
        if isinstance(status, str):
            run_statuses[status] = run_statuses.get(status, 0) + 1
        receipt = row.get("receipt_status")
        if isinstance(receipt, str):
            receipt_statuses[receipt] = receipt_statuses.get(receipt, 0) + 1
        first = row.get("first_tool")
        if isinstance(first, str) and first:
            first_tools[first] = first_tools.get(first, 0) + 1
        if row.get("hint_target"):
            target_runs += 1
            if row.get("adopted"):
                adopted += 1
        if row.get("hint_injected"):
            injected += 1
    mean = round(tool_calls / runs, 3) if runs else 0.0
    first_rate = {tool: round(count / runs, 3) if runs else 0.0
                  for tool, count in _top_histogram(first_tools).items()}
    return {"runs": runs,
            "tool_calls_total": tool_calls,
            "tool_calls_mean": mean,
            "runs_with_tools": runs_with_tools,
            "outcomes": dict(outcomes),
            "run_statuses": _top_histogram(run_statuses),
            "receipt_statuses": _top_histogram(receipt_statuses),
            "first_tool_rate": first_rate,
            "hint_target_runs": target_runs,
            "hint_injected_runs": injected,
            "hint_adoption_rate": round(adopted / target_runs, 3) if target_runs else 0.0}


def _delta(on, off):
    return {"hint_adoption_rate": round(on["hint_adoption_rate"] - off["hint_adoption_rate"], 3),
            "tool_calls_mean": round(on["tool_calls_mean"] - off["tool_calls_mean"], 3),
            "runs_with_tools": on["runs_with_tools"] - off["runs_with_tools"],
            "verified_rounds": on["outcomes"]["verified"] - off["outcomes"]["verified"],
            "useful_rounds": on["outcomes"]["useful"] - off["outcomes"]["useful"],
            "error_rounds": on["outcomes"]["error"] - off["outcomes"]["error"]}


def _summary_line(by_arm, delta):
    on, off = by_arm["hint_on"], by_arm["hint_off"]
    targets = max(on["hint_target_runs"], off["hint_target_runs"])
    text = ("hint target adopted in {on_rate:.1%} of {targets} measurable runs with the hint "
            "vs {off_rate:.1%} without (delta {adoption:+.1%}); tool calls {on_calls:.2f} vs "
            "{off_calls:.2f} per run; verified/useful/error rounds {on_v}/{on_u}/{on_e} vs "
            "{off_v}/{off_u}/{off_e}.").format(
                on_rate=on["hint_adoption_rate"], off_rate=off["hint_adoption_rate"],
                targets=targets, adoption=delta["hint_adoption_rate"],
                on_calls=on["tool_calls_mean"], off_calls=off["tool_calls_mean"],
                on_v=on["outcomes"]["verified"], on_u=on["outcomes"]["useful"],
                on_e=on["outcomes"]["error"], off_v=off["outcomes"]["verified"],
                off_u=off["outcomes"]["useful"], off_e=off["outcomes"]["error"])
    return text[:400]


def _compose_artifact(plan, rows, client_models):
    by_arm = {arm: _aggregate([row for row in rows
                               if isinstance(row, dict) and row.get("arm") == arm])
              for arm in ARMS}
    per_bucket = []
    for bucket in sorted({item["bucket"] for item in plan["prompt_set"]}):
        bucket_rows = [row for row in rows
                       if isinstance(row, dict) and row.get("bucket") == bucket]
        on_agg = _aggregate([row for row in bucket_rows if row.get("arm") == "hint_on"])
        off_agg = _aggregate([row for row in bucket_rows if row.get("arm") == "hint_off"])
        prompt_ids = [item["id"] for item in plan["prompt_set"]
                      if item["bucket"] == bucket]
        per_bucket.append({
            "bucket": bucket,
            "prompts": prompt_ids,
            "hint_targets": {prompt_id: plan["seed"]["hint_targets"].get(prompt_id)
                             for prompt_id in prompt_ids},
            "hint_on": on_agg, "hint_off": off_agg, "delta": _delta(on_agg, off_agg)})
    comparison = _delta(by_arm["hint_on"], by_arm["hint_off"])
    artifact = dict(plan)
    artifact.update({
        "status": "completed",
        "generated_at": int(time.time()),
        "artifact_written": True,
        "would_call_model": False,
        "completed_runs": len(rows),
        "client_model": client_models[0] if client_models else None,
        "client_models": list(client_models),
        "runs": rows,
        "per_arm": by_arm,
        "per_bucket": per_bucket,
        "comparison": {
            "delta": comparison,
            "note": ("hint_on minus hint_off on the same prompts and the same frozen "
                     "policy; a positive adoption delta means the ON arm chose the "
                     "policy's tool more often. This is measured behaviour on this "
                     "prompt set, not a capability or causal claim.")},
        "summary_line": _summary_line(by_arm, comparison)})
    artifact["notes"] = list(plan["notes"]) + [
        "measurement completed; the artifact is the only output and no evidence was fed back"]
    return artifact


def _aborted(plan, rows, status, exc, client_models):
    return dict(plan, **{
        "status": status,
        "generated_at": int(time.time()),
        "reason": type(exc).__name__ + ": " + _bounded(exc),
        "completed_runs": len(rows),
        "runs": rows,
        "artifact_written": False,
        "would_call_model": False,
        "client_model": client_models[0] if client_models else None,
        "notes": list(plan["notes"]) + [
            "no artifact was written; the measurement is incomplete and no evidence was fed back"]})


def _write_artifact(state, payload):
    """Atomic bounded write of the one measurement artifact."""
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"),
                     allow_nan=False).encode("utf-8")
    if len(raw) > MAX_ARTIFACT_BYTES:
        raise ValueError("tool-policy A/B artifact exceeds the byte limit")
    path = Path(state) / ARTIFACT_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix=".tool-policy-ab-", suffix=".tmp",
                                         dir=str(path.parent))
    try:
        with os.fdopen(handle, "wb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        try:
            Path(temporary).unlink(missing_ok=True)
        except OSError:
            pass
    return len(raw)


def _audit(state, event, detail):
    """One policy-audit line for the artifact write; never raises."""
    try:
        from qwen_learning.audit import append_audit
    except (ImportError, AttributeError):
        return False
    try:
        return bool(append_audit(state, event, detail))
    except Exception:  # noqa: BLE001 - the trail must never break a measurement
        return False


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------
def run(state_dir, *, repeats=DEFAULT_REPEATS, dry_run=False, client=None,
        client_factory=None, base_url=None, model=None):
    """Plan or execute the hint ON/OFF A/B; returns one bounded JSON-safe dict.

    dry_run plans the measurement (no model call, no artifact). The real run
    stops honestly when the model is unreachable (status blocked), when the
    policy setting is off (status disabled) or when the frozen store would give
    no hint at all (status no_evidence). Only status completed writes the
    artifact. Observations are suppressed for both arms, so the A/B outcome is
    never fed back as tool-policy evidence.
    """
    repeats = _validated_repeats(repeats)
    state = _validated_state(state_dir)
    # One snapshot: the hint targets and the bytes copied into every run must
    # come from the same frozen policy, even if the live store changes meanwhile.
    frozen = _frozen_store(state)
    plan = _plan(state, repeats, frozen)
    if dry_run:
        plan.update({"status": "dry_run", "generated_at": int(time.time())})
        plan["notes"] = list(plan["notes"]) + [
            "dry run: no model was called and no artifact was written"]
        return plan
    if not plan["policy_enabled"]:
        return dict(plan, **{
            "status": "disabled", "generated_at": int(time.time()),
            "reason": "the tool_policy setting is off; the hint-on arm would inject nothing",
            "would_call_model": False, "artifact_written": False,
            "notes": list(plan["notes"]) + ["turn the setting on and measure again"]})
    if not plan["measurement_ready"]:
        return dict(plan, **{
            "status": "no_evidence", "generated_at": int(time.time()),
            "reason": ("no prompt has a margin-passing hint target in the frozen "
                       "policy store; hint_on and hint_off would be identical input"),
            "would_call_model": False, "artifact_written": False,
            "notes": list(plan["notes"]) + [
                "accumulate real measured tool evidence first, then measure again"]})
    factory = _client_factory(client, client_factory, base_url, model)
    _verify_hint_hook()
    frozen_bytes = frozen["bytes"]
    hint_targets = plan["seed"]["hint_targets"]
    rows, client_models = [], []
    try:
        with _forced_harness_tools():
            for repeat in range(repeats):
                for prompt_item in plan["prompt_set"]:
                    for arm in ARMS:
                        rows.append(_measure_one(prompt_item, arm, repeat, factory,
                                                 frozen_bytes, hint_targets,
                                                 client_models))
    except (OSError, TimeoutError, ConnectionError) as exc:
        return _aborted(plan, rows, "blocked", exc, client_models)
    except Exception as exc:  # noqa: BLE001 - one JSON answer, never a traceback
        return _aborted(plan, rows, "failed", exc, client_models)
    artifact = _compose_artifact(plan, rows, client_models)
    try:
        size = _write_artifact(state, artifact)
    except (OSError, ValueError) as exc:
        failed = dict(artifact, **{
            "status": "failed",
            "reason": "artifact_write_failed: " + _bounded(exc),
            "artifact_written": False})
        return failed
    _audit(state, "tool_policy_ab_written",
           {"kind": KIND, "runs": len(rows), "repeats": repeats,
            "artifact": ARTIFACT_FILE, "bytes": size,
            "seed_sha256": plan["seed"]["store_sha256"]})
    return artifact


def build_parser():
    parser = argparse.ArgumentParser(
        description="Measured tool-policy hint ON/OFF A/B (one JSON object on stdout)")
    parser.add_argument("--state", default="state")
    parser.add_argument("--base-url", default="http://127.0.0.1:8091")
    parser.add_argument("--model", default="qwen4-35b-a3b")
    parser.add_argument("--repeats", type=int, default=DEFAULT_REPEATS,
                        help="repeats per prompt per arm (1-" + str(MAX_REPEATS) + ")")
    parser.add_argument("--dry-run", action="store_true",
                        help="plan and print the seed without calling the model")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        result = run(args.state, repeats=args.repeats, dry_run=args.dry_run,
                     base_url=args.base_url, model=args.model)
    except (ValueError, TypeError, OSError) as exc:
        result = {"version": VERSION, "kind": KIND, "status": "error",
                  "reason": type(exc).__name__ + ": " + _bounded(exc)}
    print(json.dumps(result, indent=2, allow_nan=False))
    status = result.get("status")
    if status == "blocked":
        return 2
    if status in ("failed", "error"):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
