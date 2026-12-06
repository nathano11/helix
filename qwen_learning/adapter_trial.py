"""Evaluate an existing preloaded native LoRA scale; never deploy it.

The calibration set selects one scale. A separate fixed holdout is then used
once, with a locked scale, for the promotion gate. Repeatedly adapting to this
public holdout invalidates its holdout interpretation; use a newly reserved set
before another tuning round. No ordinary chat examples enter this experiment.

Two modes share one paired protocol: the baseline request always uses scale
0.0 and candidate requests use the tested scale, alternating order. The default
mode is bounded to small scales (abs <= 0.03). allow_full_scale=True is the
staged-activation evaluation: unique finite nonzero candidate scales with
abs <= 1.0 (activation_scale, default 1.0). Every report is evaluation-only:
deployed=false, global_adapter_settings_changed=false and, in full-scale mode,
scale_policy={"kind": "full_scale_activation", "max_abs_scale": 1.0}.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import time

from .benchmark import CASES, check_answer
from .client import LocalClient
from .learning import PromotionGate


CALIBRATION = (
    {"id": "cal_add", "prompt": "Return only the integer result of 418 + 235 - 67.", "expected": 586, "max_tokens": 512},
    {"id": "cal_order", "prompt": "Return only a JSON array containing these integers sorted ascending: 31, -4, 8, 0, -12, 7.", "expected": [-12, -4, 0, 7, 8, 31], "max_tokens": 512},
)
FROZEN = tuple(dict(case, id="frozen_" + case["id"]) for case in CASES)
DEFAULT_SCALES = (-0.03, -0.01, 0.01, 0.03)
DEFAULT_ACTIVATION_SCALES = (0.5, 1.0)
"""Full-scale candidates tried by default for a staged-activation evaluation."""


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _registered(client, adapter_id):
    adapters = client.request("/lora-adapters")
    if not isinstance(adapters, list) or len(adapters) > 128:
        raise ValueError("Server did not return a supported preloaded adapter registry")
    if any(type(item) is not dict or type(item.get("id")) is not int for item in adapters):
        raise ValueError("Malformed adapter registry")
    if len({a["id"] for a in adapters}) != len(adapters):
        raise ValueError("Duplicate preloaded adapter IDs")
    matches = [a for a in adapters if a["id"] == adapter_id]
    if len(matches) != 1 or type(matches[0].get("path")) is not str or not matches[0]["path"]:
        raise ValueError("Requested adapter is not present with a stable path in the preloaded registry")
    # Identity is observed registry metadata, not a fabricated file hash.
    identity = json.loads(json.dumps(matches[0], allow_nan=False))
    return {"registry_entry": identity, "registry_entry_sha256": _digest(identity), "file_sha256": None}


def _response_text(response):
    if type(response) is not dict or response.get("error"):
        return None
    choices = response.get("choices")
    if type(choices) is not list or len(choices) != 1 or type(choices[0]) is not dict:
        return None
    choice = choices[0]
    if choice.get("finish_reason") != "stop":
        return None
    message = choice.get("message")
    if type(message) is not dict or message.get("tool_calls") or type(message.get("content")) is not str:
        return None
    return message["content"]


def _one(client, case, adapter_id, scale, clock):
    start = clock()
    row = {"case_id": case["id"], "scale": scale, "passed": False}
    try:
        response = client.chat([{"role": "user", "content": case["prompt"]}], max_tokens=case["max_tokens"], adapter={"id": adapter_id, "scale": scale})
        elapsed = (clock() - start) * 1000
        text = _response_text(response)
        row.update(wall_ms=elapsed, passed=text is not None and check_answer(case, text), text=text, usage=response.get("usage") if type(response) is dict else None, timings=response.get("timings") if type(response) is dict else None)
        if text is None:
            row["invalid_response"] = "Expected exactly one completed text answer with finish_reason=stop"
    except Exception as exc:
        row.update(wall_ms=(clock() - start) * 1000, error=f"{type(exc).__name__}: {exc}")
    if not math.isfinite(row["wall_ms"]) or row["wall_ms"] <= 0:
        row["passed"] = False
        row["error"] = "Invalid measured wall time"
    return row


def _paired(client, cases, adapter_id, scale, repeats, clock):
    baseline, candidate = [], []
    for repeat in range(repeats):
        for case in cases:
            # Alternate ordering to reduce cache/thermal/order confounding.
            order = ((0.0, baseline), (scale, candidate)) if repeat % 2 == 0 else ((scale, candidate), (0.0, baseline))
            for value, dest in order:
                row = _one(client, case, adapter_id, value, clock)
                row["repeat"] = repeat
                dest.append(row)
    return baseline, candidate


def _aggregate(rows, cases, repeats):
    result = []
    for case in cases:
        group = [r for r in rows if r["case_id"] == case["id"]]
        if len(group) != repeats or {r["repeat"] for r in group} != set(range(repeats)):
            raise ValueError("Incomplete or duplicate frozen replay")
        if any(r.get("error") for r in group):
            raise ValueError("Replay contains request errors")
        result.append({"id": case["id"], "passed": all(r["passed"] for r in group), "quality": sum(r["passed"] for r in group) / repeats, "costs": [r["wall_ms"] for r in sorted(group, key=lambda r: r["repeat"])]})
    return result


def evaluate_adapter(client, *, adapter_id, experiment_label, decoding_mode, scales=None,
                     repeats=3, clock=time.perf_counter, allow_full_scale=False,
                     activation_scale=1.0):
    """Read registered LoRA identity; select on calibration; gate one holdout.

    Bounded mode (default) tries small native scales with abs <= 0.03.
    Full-scale mode (allow_full_scale=True) is the staged-activation evaluation:
    the candidate scale is activation_scale (default 1.0, abs <= 1.0) and every
    trial still pairs it against the baseline scale 0.0 in alternating order. A
    pass only makes staged operator activation possible; nothing is deployed.

    decoding_mode and experiment_label are operator declarations, not verified
    launch state. A positive gate result requires staged confirmation.
    LocalClient must disable KV prompt reuse for all adapter requests.
    """
    if type(adapter_id) is not int or adapter_id < 0:
        raise ValueError("adapter_id must be a nonnegative integer")
    for label in (experiment_label, decoding_mode):
        if type(label) is not str or not label.strip() or len(label) > 128:
            raise ValueError("Provide nonempty experiment and decoding-mode labels up to 128 characters")
    if type(repeats) is not int or not 3 <= repeats <= 10:
        raise ValueError("repeats must be an integer from 3 through 10")
    if type(allow_full_scale) is not bool:
        raise ValueError("allow_full_scale must be a boolean")
    max_abs_scale = 1.0 if allow_full_scale else 0.03
    if allow_full_scale and (type(activation_scale) not in (int, float)
                             or not math.isfinite(activation_scale)
                             or not 0 < abs(activation_scale) <= 1.0):
        raise ValueError("activation_scale must be a finite nonzero number with absolute value at most 1.0")
    if scales is None:
        scales = (tuple(sorted({0.5, float(activation_scale)}))
                  if allow_full_scale else DEFAULT_SCALES)
    if type(scales) not in (tuple, list) or not 1 <= len(scales) <= 4:
        raise ValueError("Provide one through four bounded experimental scales")
    if any(type(s) not in (int, float) or not math.isfinite(s)
           or not 0 < abs(s) <= max_abs_scale for s in scales) or len(set(scales)) != len(scales):
        raise ValueError("Scales must be unique finite nonzero numbers with absolute "
                         f"value at most {max_abs_scale}")
    scale_policy = ({"kind": "full_scale_activation", "max_abs_scale": 1.0}
                    if allow_full_scale else
                    {"kind": "bounded_native_scale", "max_abs_scale": 0.03})
    report = {"schema_version": 1, "experiment_label": experiment_label,
              "decoding_mode": decoding_mode, "decoding_mode_verified": False,
              "model": client.model, "adapter_id": adapter_id,
              "calibration_manifest_sha256": _digest(CALIBRATION),
              "frozen_manifest_sha256": _digest(FROZEN), "repeats": repeats,
              "calibration_trials": [], "selected_scale": None, "holdout": None,
              "deployed": False, "global_adapter_settings_changed": False,
              "evaluation_only": True, "scale_policy": scale_policy,
              "native_effect": "Per-request native LoRA scale only; no new adapter tensors trained",
              "holdout_limitation": ("One fixed scale is evaluated on this tiny "
                                     "frozen suite; repeated tuning against its "
                                     "results invalidates holdout status.")}
    try:
        identity = _registered(client, adapter_id)
        report["adapter_identity"] = identity
    except Exception as exc:
        report.update(status="blocked", error=f"{type(exc).__name__}: {exc}")
        return report
    ranked = []
    for scale in scales:
        baseline, candidate = _paired(client, CALIBRATION, adapter_id, scale, repeats, clock)
        trial = {"scale": scale, "baseline_runs": baseline, "candidate_runs": candidate}
        report["calibration_trials"].append(trial)
        try:
            base_rows = _aggregate(baseline, CALIBRATION, repeats)
            cand_rows = _aggregate(candidate, CALIBRATION, repeats)
            if any(c["quality"] < b["quality"] for b, c in zip(base_rows, cand_rows)):
                trial["eligible"] = False
                continue
            quality = sum(r["quality"] for r in cand_rows)
            ratio = statistics.median(statistics.median(c["costs"]) / statistics.median(b["costs"]) for b, c in zip(base_rows, cand_rows))
            trial.update(eligible=quality > 0, quality=quality, median_cost_ratio=ratio)
            if quality > 0:
                ranked.append((quality, -ratio, -abs(scale), scale))
        except (ValueError, ZeroDivisionError) as exc:
            trial.update(eligible=False, error=str(exc))
    if not ranked:
        report.update(status="rejected", reason="No calibration candidate preserved correctness with complete measured trials")
        return report
    selected = max(ranked)[-1]
    report["selected_scale"] = selected
    report["selection_frozen_before_holdout"] = True
    try:
        if _registered(client, adapter_id) != identity:
            raise ValueError("Preloaded adapter identity changed before frozen replay")
        baseline, candidate = _paired(client, FROZEN, adapter_id, selected, repeats, clock)
        report["holdout"] = {"baseline_runs": baseline, "candidate_runs": candidate}
        base_rows = _aggregate(baseline, FROZEN, repeats)
        cand_rows = _aggregate(candidate, FROZEN, repeats)
        report["holdout"].update(baseline_rows=base_rows, candidate_rows=cand_rows)
        if _registered(client, adapter_id) != identity:
            raise ValueError("Preloaded adapter identity changed during frozen replay")
        version = "native-" + _digest({"identity": identity, "scale": selected, "decoding_mode": decoding_mode})[:20]
        gate = PromotionGate().evaluate(base_rows, cand_rows, protected_ids=[c["id"] for c in FROZEN], frozen_ids=[c["id"] for c in FROZEN], training_ids=[c["id"] for c in CALIBRATION], candidate_version=version, baseline_version="native-zero-scale", cost_unit="wall_ms")
        report["gate"] = gate
        report["status"] = "candidate_for_staged_retest" if gate["promote"] else "rejected"
        if gate["promote"]:
            report["recommendation"] = ("A pass permits, but never performs, staged operator "
                                        "activation: after verifying the decoding mode, actual GPU "
                                        "routing and a fresh representative held-out set, an "
                                        "operator may restart llama.cpp with --lora and record the "
                                        "previous launch for rollback. Nothing is deployed automatically.")
        else:
            report["recommendation"] = ("Retain the current base configuration; a rejected or "
                                        "blocked gate permits no activation, staged or otherwise. "
                                        "Nothing is deployed automatically.")
    except Exception as exc:
        report.update(status="rejected", error=f"{type(exc).__name__}: {exc}")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["evaluate"])
    parser.add_argument("--base-url", default="http://127.0.0.1:8091")
    parser.add_argument("--model", default="qwen4-35b-a3b")
    parser.add_argument("--adapter-id", type=int, required=True)
    parser.add_argument("--experiment-label", required=True)
    parser.add_argument("--decoding-mode", required=True)
    parser.add_argument("--scales", type=float, nargs="+", default=None,
                        help="Candidate scales; default bounded scales, or (0.5, 1.0) with --full-scale")
    parser.add_argument("--full-scale", action="store_true",
                        help="Staged-activation evaluation: candidates with abs <= 1.0, baseline 0.0")
    parser.add_argument("--activation-scale", type=float, default=1.0,
                        help="Extra full-scale candidate included with --full-scale (default 1.0)")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    report = evaluate_adapter(LocalClient(args.base_url, args.model),
                              adapter_id=args.adapter_id,
                              experiment_label=args.experiment_label,
                              decoding_mode=args.decoding_mode,
                              scales=args.scales, repeats=args.repeats,
                              allow_full_scale=args.full_scale,
                              activation_scale=args.activation_scale)
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(path.resolve()), "status": report["status"], "deployed": False}))
    return 2 if report["status"] == "blocked" else 0


if __name__ == "__main__":
    raise SystemExit(main())
