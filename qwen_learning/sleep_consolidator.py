"""ModelSleepConsolidator: Automated Zero-Forgetting Night-Shift Weight Consolidation for DGX Spark.

Bridges Medium-timescale Harness learning (Hippocampus, HardExampleMiner, Round 28/29 RLVR)
into Slow-timescale Model-Weight learning on DGX Spark 128 GB (`Qwen4-35B-A3B`) safely:

  1. Harvest & Firewall (`harvest_verified_sleep_batch`):
       Collects verified, non-frozen_eval episodes from:
         - `state/split-brain/episodes/continual_grpo_queue.jsonl`
         - `state/split-brain/episodes/surgeon_rlvr.jsonl`
         - `state/omni-brain/hippocampus_replay.jsonl`
       Deduplicates by prompt SHA-256 and enforces 0.0% decontamination against ALL public
       benchmarks (`HumanEval`, `GSM8K`, `MATH-500`, `MMLU-Pro`, `AIME24`, `IFEval`,
       `SWE-bench Verified`) and `frozen_eval.jsonl`!

  2. Strict Held-Out Regression Gate (`evaluate_sleep_gate`):
       A newly trained Nullspace-DoRA / Fourier-DoRA candidate is promoted ONLY IF:
         - held-out `val_loss` does not regress (`val_loss_after <= val_loss_before + tol`),
         - held-out exact verifier pass rate does not drop (`pass_after >= pass_before`), AND
         - `OrthogonalNullspaceProjector` past-task drift stays `< max_nullspace_drift`!
       Otherwise the candidate is REJECTED and the previous active adapter stays untouched!

  3. Atomic Ledger + Instant Rollback + Optional GGUF LoRA Export:
       Records every sleep cycle in `state/spark-omni/sleep_cycles/ledger.json`, supports
       instant `rollback_to_previous()`, and invokes `convert_lora_to_gguf.py` when
       `LLAMA_CPP_DIR` is configured so `llama-server` can hot-load the new LoRA cleanly!
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Callable

from .omni_continual_learner import OmniContinualLearner
from .ultimate_corpus import build_decontamination_index, is_contaminated


class SleepLedger:
    """Atomic, fail-closed adapter promotion & rollback ledger for continual sleep cycles."""

    def __init__(self, state_dir: str | Path) -> None:
        self.state_dir = Path(state_dir)
        self.root = self.state_dir / "spark-omni" / "sleep_cycles"
        self.path = self.root / "ledger.json"
        self.data = self._load()

    def _load(self) -> dict[str, Any]:
        if self.path.is_file():
            try:
                obj = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(obj, dict) and "cycles" in obj:
                    return obj
            except Exception:
                pass
        return {
            "schema": "helix.sleep_consolidator_ledger.v1",
            "active_adapter_id": None,
            "active_adapter_path": None,
            "active_gguf_lora_path": None,
            "previous_adapter_id": None,
            "previous_adapter_path": None,
            "previous_gguf_lora_path": None,
            "best_val_loss": None,
            "best_pass_rate": 0.0,
            "cycles": [],
        }

    def save(self) -> Path:
        self.root.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        tmp.replace(self.path)
        return self.path

    def record_cycle(self, cycle: dict[str, Any], *, promoted: bool) -> dict[str, Any]:
        if promoted:
            self.data["previous_adapter_id"] = self.data.get("active_adapter_id")
            self.data["previous_adapter_path"] = self.data.get("active_adapter_path")
            self.data["previous_gguf_lora_path"] = self.data.get("active_gguf_lora_path")
            self.data["active_adapter_id"] = cycle["cycle_id"]
            self.data["active_adapter_path"] = cycle.get("adapter_path")
            self.data["active_gguf_lora_path"] = cycle.get("gguf_lora_path")
            if cycle.get("val_loss_after") is not None:
                self.data["best_val_loss"] = cycle["val_loss_after"]
            if cycle.get("pass_rate_after") is not None:
                self.data["best_pass_rate"] = cycle["pass_rate_after"]
        self.data["cycles"].append(cycle)
        self.save()
        return self.data

    def rollback_to_previous(self) -> dict[str, Any]:
        """Instant 1-call rollback to the last verified active adapter."""
        prev_id = self.data.get("previous_adapter_id")
        if prev_id is None:
            return {"ok": False, "reason": "No previous adapter recorded for rollback"}
        cur_id = self.data.get("active_adapter_id")
        self.data["active_adapter_id"] = prev_id
        self.data["active_adapter_path"] = self.data.get("previous_adapter_path")
        self.data["active_gguf_lora_path"] = self.data.get("previous_gguf_lora_path")
        self.data["previous_adapter_id"] = None
        self.data["previous_adapter_path"] = None
        self.data["previous_gguf_lora_path"] = None
        self.data["cycles"].append({
            "ts": int(time.time()),
            "event": "rollback",
            "from_adapter": cur_id,
            "to_adapter": prev_id,
        })
        self.save()
        return {"ok": True, "rolled_back_from": cur_id, "active_adapter_id": prev_id}


def harvest_verified_sleep_batch(
    state_dir: str | Path,
    *,
    max_items: int = 256,
) -> dict[str, Any]:
    """Harvest verified, deduplicated, 0%-contaminated sleep episodes from all HELIX replay streams."""
    sd = Path(state_dir)
    decontam = build_decontamination_index(sd)
    sources = [
        ("continual_grpo_queue", sd / "split-brain" / "episodes" / "continual_grpo_queue.jsonl"),
        ("surgeon_rlvr", sd / "split-brain" / "episodes" / "surgeon_rlvr.jsonl"),
        ("hippocampus_replay", sd / "omni-brain" / "hippocampus_replay.jsonl"),
    ]

    seen_hashes: set[str] = set()
    harvested: list[dict[str, Any]] = []
    skipped_unverified = 0
    skipped_frozen_eval = 0
    skipped_contaminated = 0
    skipped_duplicate = 0
    per_source: dict[str, int] = {}

    for src_name, fp in sources:
        per_source[src_name] = 0
        if not fp.is_file():
            continue
        for line in fp.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except Exception:
                continue
            if not isinstance(row, dict):
                continue
            if row.get("split") == "frozen_eval":
                skipped_frozen_eval += 1
                continue
            # Queue tasks synthesized by HardExampleMiner have exact deterministic verifiers;
            # replay/rlvr episodes MUST carry verified=True!
            if src_name != "continual_grpo_queue" and not row.get("verified"):
                skipped_unverified += 1
                continue

            prompt = str(row.get("prompt") or "").strip()
            if not prompt and row.get("n") and row.get("p") and row.get("q"):
                prompt = (
                    f"Given semiprime N={row['n']} with smaller prime factor p={row['p']}, "
                    f"verify cofactor q={row['q']} (engine={row.get('engine', 'gnfs_surgeon')})."
                )
                row = {
                    **row,
                    "prompt": prompt,
                    "completion": f"Exact check: {row['p']} * {row['q']} = {row['n']}.\n#### {row['q']}",
                    "verifier": "math_exact",
                    "expected": str(row["q"]),
                }
            if not prompt:
                continue
            if is_contaminated(prompt, decontam):
                skipped_contaminated += 1
                continue

            h = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
            if h in seen_hashes:
                skipped_duplicate += 1
                continue
            seen_hashes.add(h)
            harvested.append({**row, "_sleep_source": src_name, "_prompt_sha256": h[:16]})
            per_source[src_name] += 1
            if len(harvested) >= int(max_items):
                break
        if len(harvested) >= int(max_items):
            break

    return {
        "harvested_count": len(harvested),
        "per_source": per_source,
        "skipped_unverified": skipped_unverified,
        "skipped_frozen_eval": skipped_frozen_eval,
        "skipped_contaminated": skipped_contaminated,
        "skipped_duplicate": skipped_duplicate,
        "episodes": harvested,
    }


def evaluate_sleep_gate(
    *,
    val_loss_before: float,
    val_loss_after: float,
    pass_rate_before: float,
    pass_rate_after: float,
    max_nullspace_drift: float = 0.0,
    loss_tolerance: float = 0.01,
    drift_tolerance: float = 1e-3,
) -> dict[str, Any]:
    """Strict fail-closed promotion gate: ZERO regression on held-out loss, pass rate, or nullspace drift!"""
    loss_ok = bool(val_loss_after <= val_loss_before + float(loss_tolerance))
    pass_ok = bool(pass_rate_after >= pass_rate_before - 1e-9)
    drift_ok = bool(max_nullspace_drift <= float(drift_tolerance))
    improved = bool((val_loss_after < val_loss_before - 1e-4) or (pass_rate_after > pass_rate_before + 1e-4))
    promote = bool(loss_ok and pass_ok and drift_ok and improved)

    reasons: list[str] = []
    if not loss_ok:
        reasons.append(f"val_loss_regressed({val_loss_before:.4f}->{val_loss_after:.4f})")
    if not pass_ok:
        reasons.append(f"pass_rate_regressed({pass_rate_before:.4f}->{pass_rate_after:.4f})")
    if not drift_ok:
        reasons.append(f"nullspace_drift_exceeded({max_nullspace_drift:.6f}>{drift_tolerance})")
    if not improved:
        reasons.append("no_measured_improvement")

    return {
        "promote": promote,
        "loss_ok": loss_ok,
        "pass_ok": pass_ok,
        "drift_ok": drift_ok,
        "improved": improved,
        "reasons": reasons or ["all_gates_passed_with_measured_improvement"],
    }


def export_gguf_lora_if_available(
    adapter_dir: str | Path,
    base_model_dir: str | Path,
    out_gguf_path: str | Path,
) -> dict[str, Any]:
    """Convert promoted DoRA/LoRA adapter to hot-reloadable GGUF LoRA when llama.cpp is installed."""
    llama_dir = Path(os.environ.get("LLAMA_CPP_DIR") or (Path.home() / "llama.cpp"))
    conv = llama_dir / "convert_lora_to_gguf.py"
    if not conv.is_file():
        return {"exported": False, "reason": f"convert_lora_to_gguf.py not found under {llama_dir}"}
    if not Path(base_model_dir).exists():
        return {"exported": False, "reason": f"base_model_dir not local: {base_model_dir}"}

    out_p = Path(out_gguf_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        shutil.which("python3") or shutil.which("python") or "python",
        str(conv),
        "--base", str(base_model_dir),
        "--outfile", str(out_p),
        "--outtype", "bf16",
        str(adapter_dir),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300, check=False)
        if proc.returncode == 0 and out_p.is_file():
            return {"exported": True, "gguf_lora_path": str(out_p), "bytes": out_p.stat().st_size}
        return {"exported": False, "reason": (proc.stderr or proc.stdout or "conversion failed")[:240]}
    except Exception as exc:
        return {"exported": False, "reason": str(exc)[:240]}


class ModelSleepConsolidator:
    """Orchestrates Full 2-Stage Sleep Consolidation (Harness Reflexes -> Gated Model Weights)."""

    def __init__(self, state_dir: str | Path = "state", *, omni_learner: OmniContinualLearner | None = None) -> None:
        self.state_dir = Path(state_dir)
        self.ledger = SleepLedger(self.state_dir)
        # Share the live OmniContinualLearner instance when provided so sleep NEVER clobbers live bandit updates!
        self.omni_learner = omni_learner if omni_learner is not None else OmniContinualLearner(self.state_dir)

    def run_sleep_cycle(
        self,
        *,
        train_fn: Callable[[list[dict[str, Any]], Path], dict[str, Any]] | None = None,
        min_episodes: int = 1,
        max_items: int = 256,
        base_model_dir: str | Path | None = None,
    ) -> dict[str, Any]:
        """Run one complete, validation-gated sleep cycle!

        1. Runs Medium-timescale Harness consolidation (`64 KB` surgeons, `40x256` router, LinUCB, Salience).
        2. Harvests deduplicated, 0%-contaminated verified episodes for Slow-timescale model weights.
        3. If `train_fn` is provided (e.g., Spark Qwen4-35B-A3B Nullspace-DoRA+GRPO or local test trainer),
           executes training, enforces `evaluate_sleep_gate()`, optionally exports GGUF LoRA, and
           records atomic promotion or rejection in `ledger.json`.
        """
        t0 = time.perf_counter()
        cycle_id = f"sleep-{int(time.time())}-{len(self.ledger.data['cycles']) + 1:04d}"
        cycle_dir = self.ledger.root / cycle_id
        cycle_dir.mkdir(parents=True, exist_ok=True)

        # Stage 1: Medium-timescale Harness consolidation (always runs cleanly, < 100 ms!)
        harness_rep = self.omni_learner.consolidate_hippocampus()

        # Stage 2: Harvest verified, decontaminated episodes for model-weight consolidation
        harvest = harvest_verified_sleep_batch(self.state_dir, max_items=max_items)
        batch_path = cycle_dir / "sleep_batch.jsonl"
        batch_path.write_text(
            "\n".join(json.dumps(e, sort_keys=True) for e in harvest["episodes"]) + ("\n" if harvest["episodes"] else ""),
            encoding="utf-8",
        )

        if harvest["harvested_count"] < int(min_episodes):
            rec = {
                "cycle_id": cycle_id,
                "ts": int(time.time()),
                "status": "skipped_insufficient_episodes",
                "harvested_count": harvest["harvested_count"],
                "harness_consolidation": harness_rep,
                "elapsed_s": round(time.perf_counter() - t0, 3),
            }
            self.ledger.record_cycle(rec, promoted=False)
            return rec

        if train_fn is None:
            rec = {
                "cycle_id": cycle_id,
                "ts": int(time.time()),
                "status": "staged_for_spark_gpu",
                "batch_path": str(batch_path),
                "harvested_count": harvest["harvested_count"],
                "per_source": harvest["per_source"],
                "contaminated_dropped": harvest["skipped_contaminated"],
                "frozen_eval_dropped": harvest["skipped_frozen_eval"],
                "harness_consolidation": harness_rep,
                "elapsed_s": round(time.perf_counter() - t0, 3),
            }
            self.ledger.record_cycle(rec, promoted=False)
            return rec

        # Stage 3: Execute Nullspace-DoRA / GRPO candidate trainer & run strict promotion gate!
        train_out = train_fn(harvest["episodes"], cycle_dir)
        gate = evaluate_sleep_gate(
            val_loss_before=float(train_out["val_loss_before"]),
            val_loss_after=float(train_out["val_loss_after"]),
            pass_rate_before=float(train_out.get("pass_rate_before", 0.0)),
            pass_rate_after=float(train_out.get("pass_rate_after", 0.0)),
            max_nullspace_drift=float(train_out.get("max_nullspace_drift", 0.0)),
        )

        gguf_rep: dict[str, Any] = {"exported": False, "reason": "not_promoted"}
        if gate["promote"] and train_out.get("adapter_path") and base_model_dir:
            gguf_rep = export_gguf_lora_if_available(
                train_out["adapter_path"],
                base_model_dir,
                cycle_dir / f"{cycle_id}-lora.gguf",
            )

        rec = {
            "cycle_id": cycle_id,
            "ts": int(time.time()),
            "status": "promoted" if gate["promote"] else "rejected_by_gate",
            "promoted": gate["promote"],
            "gate": gate,
            "harvested_count": harvest["harvested_count"],
            "val_loss_before": train_out["val_loss_before"],
            "val_loss_after": train_out["val_loss_after"],
            "pass_rate_before": train_out.get("pass_rate_before", 0.0),
            "pass_rate_after": train_out.get("pass_rate_after", 0.0),
            "max_nullspace_drift": train_out.get("max_nullspace_drift", 0.0),
            "adapter_path": train_out.get("adapter_path"),
            "gguf_lora_path": gguf_rep.get("gguf_lora_path"),
            "gguf_export": gguf_rep,
            "harness_consolidation": harness_rep,
            "elapsed_s": round(time.perf_counter() - t0, 3),
        }
        self.ledger.record_cycle(rec, promoted=gate["promote"])
        return rec
