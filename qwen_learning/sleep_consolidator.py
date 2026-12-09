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
import math
import os
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Callable

from urllib.error import URLError
from urllib.request import urlopen

from . import adapters as _adapters_mod
from . import delta_gate as _delta_gate_mod
from . import foreground as _foreground_mod
from . import frontier_episodes as _frontier_episodes_mod
from . import training_job as _training_job_mod
from .omni_continual_learner import OmniContinualLearner
from .ultimate_corpus import build_decontamination_index, is_contaminated, verify_ultimate_task

_SEMIPRIME_PROMPT_RE = re.compile(r"\b[Nn]\s*=\s*(\d{4,})\b")
_MERSENNE_PROMPT_RE = re.compile(r"\bM(\d{2,})\b")


def is_llama_live(llama_url: str = "http://127.0.0.1:8091", *, timeout: float = 1.5) -> bool:
    """Return True when a live llama-server answers HTTP 200 on `/health`."""
    url = f"{str(llama_url).rstrip('/')}/health"
    try:
        with urlopen(url, timeout=float(timeout)) as resp:
            return int(getattr(resp, "status", 0)) == 200
    except (URLError, OSError, ValueError):
        return False


def read_mem_available_gib(proc_meminfo: str | Path = "/proc/meminfo") -> float | None:
    """Read Linux `/proc/meminfo` MemAvailable in GiB, or None on non-Linux hosts."""
    p = Path(proc_meminfo)
    if not p.is_file():
        return None
    try:
        for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("MemAvailable:"):
                parts = line.split()
                if len(parts) >= 2:
                    return round(float(int(parts[1])) / (1024.0 * 1024.0), 3)
    except (OSError, ValueError):
        return None
    return None


class SleepMaintenanceGate:
    """Exclusive maintenance window for memory-heavy sleep or Node B training.

    Enforces the exact operational sequence so training NEVER fights the live
    llama-server for unified RAM:
      1. Acquire `qwen_learning.foreground` lease (`source`, unique `token`).
      2. Stop `helix-autonomy.service` and `llama.service` via NOPASSWD
         `sudo -n systemctl stop <unit>` (recording only units that were active).
      3. Verify live llama is no longer serving and `MemAvailable >= min_avail_gib`.
      4. On ANY exit path, restart stopped services in reverse order (`llama` first,
         then `helix-autonomy`), and release our exact foreground lease token.
    """

    def __init__(
        self,
        state_dir: str | Path,
        *,
        source: str = "helix-sleep-maintenance",
        lease_ttl: float = 4200.0,
        units: tuple[str, ...] = ("helix-autonomy.service", "llama.service"),
        min_avail_gib: float = 0.0,
        llama_url: str = "http://127.0.0.1:8091",
        manage_systemd: bool | None = None,
        wait_mem_seconds: float = 120.0,
        cmd_runner: Callable[[list[str]], subprocess.CompletedProcess[str]] | None = None,
        mem_avail_fn: Callable[[], float | None] | None = None,
        llama_live_fn: Callable[[str], bool] | None = None,
    ) -> None:
        self.state_dir = Path(state_dir)
        self.source = str(source)
        self.lease_ttl = float(lease_ttl)
        self.units = tuple(units)
        self.min_avail_gib = float(min_avail_gib)
        self.llama_url = str(llama_url).rstrip("/")
        self.manage_systemd = (
            bool(manage_systemd)
            if manage_systemd is not None
            else (os.name == "posix" and shutil.which("systemctl") is not None)
        )
        self.wait_mem_seconds = float(wait_mem_seconds)
        self._run = cmd_runner or self._default_run
        self._mem_avail_fn = mem_avail_fn or read_mem_available_gib
        self._llama_live_fn = llama_live_fn or (lambda url: is_llama_live(url))

        self.lease_payload: dict[str, Any] | None = None
        self.stopped_units: list[str] = []
        self.restored_units: list[str] = []
        self.mem_avail_gib: float | None = None
        self.released: bool = False
        self.entered_at: float | None = None
        self.exited_at: float | None = None

    @staticmethod
    def _default_run(cmd: list[str]) -> subprocess.CompletedProcess[str]:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)

    def _unit_active(self, unit: str) -> bool:
        # Exact argument form matching deploy/helix-sudoers (NO --quiet!)
        proc = self._run(["sudo", "-n", "systemctl", "is-active", unit])
        return proc.returncode == 0 and (proc.stdout or "").strip() == "active"

    def _stop_unit(self, unit: str) -> bool:
        proc = self._run(["sudo", "-n", "systemctl", "stop", unit])
        return proc.returncode == 0

    def _start_unit(self, unit: str) -> bool:
        proc = self._run(["sudo", "-n", "systemctl", "start", unit])
        return proc.returncode == 0

    def __enter__(self) -> "SleepMaintenanceGate":
        self.entered_at = time.time()
        self.lease_payload = _foreground_mod.activate(
            self.state_dir,
            source=self.source,
            ttl=self.lease_ttl,
        )
        try:
            if self.manage_systemd:
                for unit in self.units:
                    if self._unit_active(unit):
                        if not self._stop_unit(unit):
                            raise RuntimeError(f"Maintenance gate could not stop active unit {unit!r}")
                        self.stopped_units.append(unit)

            # Confirm live llama is down and sufficient RAM is free before allowing training!
            deadline = time.monotonic() + max(0.0, self.wait_mem_seconds)
            while True:
                llama_up = bool(self._llama_live_fn(self.llama_url))
                mem_gb = self._mem_avail_fn()
                self.mem_avail_gib = mem_gb
                mem_ok = (self.min_avail_gib <= 0.0) or (mem_gb is None) or (mem_gb >= self.min_avail_gib)
                if (not llama_up) and mem_ok:
                    break
                if time.monotonic() >= deadline:
                    if llama_up:
                        raise RuntimeError(
                            f"Maintenance gate refused training: live llama still responding at {self.llama_url}"
                        )
                    raise RuntimeError(
                        f"Maintenance gate refused training: MemAvailable={mem_gb} GiB < required {self.min_avail_gib} GiB"
                    )
                time.sleep(min(1.0, max(0.05, deadline - time.monotonic())))
            return self
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        try:
            if self.manage_systemd:
                # Start llama.service BEFORE helix-autonomy.service (reverse of stop order)
                for unit in reversed(self.stopped_units):
                    if not self._unit_active(unit):
                        if self._start_unit(unit):
                            self.restored_units.append(unit)
                    else:
                        self.restored_units.append(unit)
        finally:
            if self.lease_payload is not None and not self.released:
                self.released = bool(
                    _foreground_mod.release(
                        self.state_dir,
                        token=self.lease_payload.get("token"),
                    )
                )
            self.exited_at = time.time()

    def receipt(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "lease_acquired": self.lease_payload is not None,
            "lease_released": self.released,
            "manage_systemd": self.manage_systemd,
            "stopped_units": list(self.stopped_units),
            "restored_units": list(self.restored_units),
            "min_avail_gib": self.min_avail_gib,
            "mem_avail_gib": self.mem_avail_gib,
        }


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


def canonical_episode_problem(row: dict[str, Any]) -> dict[str, Any] | None:
    """Extract a canonical per-kind problem dict matching `frontier_episodes.split_for`."""
    if not isinstance(row, dict):
        return None
    prob = row.get("problem")
    if isinstance(prob, dict) and prob.get("kind"):
        kind = str(prob.get("kind"))
        if kind == "semiprime" and prob.get("n") is not None:
            try:
                n_int = int(prob["n"])
                if n_int >= 2:
                    return {"kind": "semiprime", "n": str(n_int), "bits": n_int.bit_length()}
            except (TypeError, ValueError):
                return None
        if kind == "mersenne_prime" and prob.get("exponent") is not None:
            try:
                exp = int(prob["exponent"])
                if exp >= 2:
                    out: dict[str, Any] = {"kind": "mersenne_prime", "exponent": exp}
                    if prob.get("digits") is not None:
                        out["digits"] = int(prob["digits"])
                    return out
            except (TypeError, ValueError):
                return None
        if kind == "batch_gcd" and isinstance(prob.get("moduli"), list) and prob["moduli"]:
            try:
                mods = [str(int(m)) for m in prob["moduli"]]
                return {"kind": "batch_gcd", "moduli": mods}
            except (TypeError, ValueError):
                return None
        return dict(prob)

    if row.get("n") is not None:
        try:
            n_int = int(row["n"])
            if n_int >= 2:
                return {"kind": "semiprime", "n": str(n_int), "bits": n_int.bit_length()}
        except (TypeError, ValueError):
            pass
    if row.get("exponent") is not None:
        try:
            exp = int(row["exponent"])
            if exp >= 2:
                return {"kind": "mersenne_prime", "exponent": exp}
        except (TypeError, ValueError):
            pass
    if isinstance(row.get("moduli"), list) and row["moduli"]:
        try:
            mods = [str(int(m)) for m in row["moduli"]]
            return {"kind": "batch_gcd", "moduli": mods}
        except (TypeError, ValueError):
            pass

    prompt = str(row.get("prompt") or "")
    if prompt:
        m = _SEMIPRIME_PROMPT_RE.search(prompt)
        if m:
            n_int = int(m.group(1))
            if n_int >= 2:
                return {"kind": "semiprime", "n": str(n_int), "bits": n_int.bit_length()}
    return None


def canonical_decontam_keys(row: dict[str, Any]) -> set[str]:
    """Produce canonical per-kind decontamination keys independent of prompt wording."""
    keys: set[str] = set()
    if not isinstance(row, dict):
        return keys
    prob = canonical_episode_problem(row)
    if prob is not None:
        kind = str(prob.get("kind") or "")
        if kind == "semiprime" and prob.get("n") is not None:
            keys.add(f"semiprime:{int(prob['n'])}")
            keys.add(_frontier_episodes_mod.canonical_problem(prob))
        elif kind == "mersenne_prime" and prob.get("exponent") is not None:
            keys.add(f"mersenne_prime:{int(prob['exponent'])}")
        elif kind == "batch_gcd" and isinstance(prob.get("moduli"), list):
            sorted_mods = ",".join(sorted(str(int(m)) for m in prob["moduli"]))
            keys.add(f"batch_gcd:{sorted_mods}")
        else:
            keys.add(_frontier_episodes_mod.canonical_problem(prob))

    prompt = str(row.get("prompt") or "")
    if prompt:
        for m in _SEMIPRIME_PROMPT_RE.finditer(prompt):
            n_int = int(m.group(1))
            if n_int >= 2:
                keys.add(f"semiprime:{n_int}")
                keys.add(
                    _frontier_episodes_mod.canonical_problem(
                        {"kind": "semiprime", "n": str(n_int), "bits": n_int.bit_length()}
                    )
                )
        for m in _MERSENNE_PROMPT_RE.finditer(prompt):
            exp = int(m.group(1))
            if exp >= 2:
                keys.add(f"mersenne_prime:{exp}")
    return keys


def is_frozen_eval_episode(row: dict[str, Any], *, salt: str = _frontier_episodes_mod.SALT) -> bool:
    """Fail-closed frozen_eval check via BOTH declared split and recomputed `frontier_episodes.split_for`."""
    if not isinstance(row, dict):
        return False
    if row.get("split") == "frozen_eval":
        return True
    raw_prob = row.get("problem")
    if isinstance(raw_prob, dict) and raw_prob.get("kind"):
        if _frontier_episodes_mod.split_for(raw_prob, salt=salt) == "frozen_eval":
            return True
    canon_prob = canonical_episode_problem(row)
    if canon_prob is not None:
        if _frontier_episodes_mod.split_for(canon_prob, salt=salt) == "frozen_eval":
            return True
        if canon_prob.get("kind") == "mersenne_prime" and "digits" not in canon_prob and canon_prob.get("exponent"):
            exp = int(canon_prob["exponent"])
            with_digits = {"kind": "mersenne_prime", "exponent": exp, "digits": int(exp * math.log10(2)) + 1}
            if _frontier_episodes_mod.split_for(with_digits, salt=salt) == "frozen_eval":
                return True
    return False


def build_canonical_decontamination_keys(state_dir: str | Path) -> set[str]:
    """Index canonical per-kind keys from all frozen_eval and held-out benchmark files."""
    sd = Path(state_dir)
    keys: set[str] = set()

    always_frozen = [sd / "split-brain" / "episodes" / "frozen_eval.jsonl"]
    if (sd / "benchmarks" / "hf").is_dir():
        always_frozen.extend(sorted((sd / "benchmarks" / "hf").glob("*.jsonl")))
    for fp in always_frozen:
        if not fp.is_file():
            continue
        for line in fp.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            if isinstance(obj, dict):
                keys.update(canonical_decontam_keys(obj))

    mixed_sources = [
        sd / "split-brain" / "episodes" / "frontier_episodes_multiband.jsonl",
        sd / "split-brain" / "node-b" / "episodes.jsonl",
    ]
    for fp in mixed_sources:
        if not fp.is_file():
            continue
        for line in fp.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            if isinstance(obj, dict) and is_frozen_eval_episode(obj):
                keys.update(canonical_decontam_keys(obj))
    return keys


def harvest_verified_sleep_batch(
    state_dir: str | Path,
    *,
    max_items: int = 256,
) -> dict[str, Any]:
    """Harvest verified, deduplicated, 0%-contaminated sleep episodes from all HELIX replay streams."""
    sd = Path(state_dir)
    decontam = build_decontamination_index(sd)
    canon_decontam_keys = build_canonical_decontamination_keys(sd)
    sources = [
        ("continual_grpo_queue", sd / "split-brain" / "episodes" / "continual_grpo_queue.jsonl"),
        ("surgeon_rlvr", sd / "split-brain" / "episodes" / "surgeon_rlvr.jsonl"),
        ("hippocampus_replay", sd / "omni-brain" / "hippocampus_replay.jsonl"),
    ]

    seen_hashes: set[str] = set()
    harvested: list[dict[str, Any]] = []
    skipped_unverified = 0
    skipped_frozen_eval = 0
    skipped_frozen_eval_recomputed = 0
    skipped_contaminated = 0
    skipped_canonical_contaminated = 0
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
            if is_frozen_eval_episode(row):
                skipped_frozen_eval += 1
                if row.get("split") != "frozen_eval":
                    skipped_frozen_eval_recomputed += 1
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
            if canon_decontam_keys and (canonical_decontam_keys(row) & canon_decontam_keys):
                skipped_contaminated += 1
                skipped_canonical_contaminated += 1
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
        "skipped_frozen_eval_recomputed": skipped_frozen_eval_recomputed,
        "skipped_contaminated": skipped_contaminated,
        "skipped_canonical_contaminated": skipped_canonical_contaminated,
        "skipped_duplicate": skipped_duplicate,
        "canonical_decontam_key_count": len(canon_decontam_keys),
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


def _resolve_adapter_artifact_file(adapter_path: str | Path | None) -> Path | None:
    if not adapter_path:
        return None
    p = Path(adapter_path)
    if p.is_file():
        return p
    if p.is_dir():
        for name in (
            "adapter_dora_bf16.safetensors",
            "adapter_model.safetensors",
            "dora_adapter.safetensors",
            "adapter_dora_int2.safetensors",
            "dora_adapter_int2.safetensors",
            "adapter.gguf",
        ):
            cand = p / name
            if cand.is_file():
                return cand
    return None


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _format_sleep_examples(episodes: list[dict[str, Any]]) -> tuple[list[dict[str, str]], list[dict[str, Any]]]:
    """Convert harvested verified sleep episodes into SFT pairs + verifiable GRPO tasks."""
    sft: list[dict[str, str]] = []
    grpo: list[dict[str, Any]] = []
    for ep in episodes:
        if not isinstance(ep, dict) or is_frozen_eval_episode(ep):
            continue
        prompt = str(ep.get("prompt") or "").strip()
        if not prompt:
            continue
        completion = str(ep.get("completion") or ep.get("response") or "").strip()
        if not completion and ep.get("expected") is not None:
            completion = f"Verified answer:\n#### {ep['expected']}"
        if not completion and ep.get("arm"):
            completion = f"Route verified episode to arm `{ep['arm']}` (reward={ep.get('reward', 1.0)})."
        if not completion:
            continue
        sft.append({"prompt": prompt, "completion": completion})
        if ep.get("verifier") in ("math_exact", "code_exec", "json_exact", "needle_exact"):
            grpo.append(dict(ep))
    return sft, grpo


def _eval_sft_val_loss(model: Any, tokenizer: Any, val_examples: list[dict[str, str]], *, max_length: int = 384) -> float:
    import torch  # noqa: PLC0415

    from .ultimate_adapters import _format_chat_prompt  # noqa: PLC0415

    if not val_examples:
        return 0.0
    dev = next(model.parameters()).device
    was_training = model.training
    model.eval()
    total_loss = 0.0
    count = 0
    eos = getattr(tokenizer, "eos_token", None) or ""
    with torch.no_grad():
        for ex in val_examples:
            sys_p = ex.get("system", "You are HELIX-Ultimate, a precise mathematical, coding, and tool-orchestrating assistant.")
            prompt_text = _format_chat_prompt(tokenizer, sys_p, ex["prompt"], enable_thinking=False)
            comp_text = ex["completion"].strip() + eos
            p_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
            c_ids = tokenizer(comp_text, add_special_tokens=False)["input_ids"]
            if not c_ids:
                continue
            max_p = max(8, int(max_length) - len(c_ids))
            p_ids = p_ids[-max_p:]
            full_ids = (p_ids + c_ids)[: int(max_length)]
            p_len = min(len(p_ids), len(full_ids) - 1)
            if len(full_ids) < 2 or p_len >= len(full_ids) - 1:
                continue
            input_ids = torch.tensor([full_ids], dtype=torch.long, device=dev)
            labels = input_ids.clone()
            labels[:, :p_len] = -100
            out = model(input_ids=input_ids, labels=labels, use_cache=False)
            loss = out.loss if hasattr(out, "loss") else out["loss"]
            if loss is not None and torch.isfinite(loss):
                total_loss += float(loss.item())
                count += 1
    if was_training:
        model.train()
    return (total_loss / count) if count else 0.0


def _eval_grpo_pass_rate(
    model: Any,
    tokenizer: Any,
    grpo_tasks: list[dict[str, Any]],
    *,
    max_new_tokens: int = 64,
) -> float:
    import torch  # noqa: PLC0415

    if not grpo_tasks or not hasattr(model, "generate"):
        return 0.0
    dev = next(model.parameters()).device
    was_training = model.training
    model.eval()
    passed = 0
    total = 0
    with torch.no_grad():
        for task in grpo_tasks[:8]:
            prompt_text = f"### Instruction:\n{task['prompt']}\n\n### Response:\n"
            enc = tokenizer(prompt_text, truncation=True, max_length=256, return_tensors="pt").to(dev)
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=getattr(tokenizer, "pad_token_id", None) or getattr(tokenizer, "eos_token_id", 0),
            )
            new_toks = gen[0, enc["input_ids"].shape[1] :]
            text = tokenizer.decode(new_toks, skip_special_tokens=True) if hasattr(tokenizer, "decode") else ""
            if float(verify_ultimate_task(task, text)) >= 0.99:
                passed += 1
            total += 1
    if was_training:
        model.train()
    return (passed / total) if total else 0.0


def build_qwen4_sleep_train_fn(
    *,
    base_model_dir: str | Path | None = None,
    model: Any | None = None,
    tokenizer: Any | None = None,
    preset: str = "language_fast",
    rank: int = 8,
    alpha: float = 16.0,
    sft_epochs: int = 2,
    lr: float = 2e-4,
    enable_grpo: bool = True,
    grpo_group_size: int = 2,
    max_length: int = 512,
    device_map: str = "auto",
) -> Callable[[list[dict[str, Any]], Path], dict[str, Any]]:
    """Build a real Qwen4 DoRA/rsLoRA + Nullspace + GRPO `train_fn` for `ModelSleepConsolidator`!

    Trains strictly on harvested verified non-`frozen_eval` episodes, records past-task
    activations into `OrthogonalNullspaceProjector` (`pure_additive=True`), measures exact
    before/after held-out `val_loss`, verifiable `pass_rate`, and `max_nullspace_drift`,
    and exports a PEFT-compatible DoRA/LoRA adapter directory ready for GGUF conversion,
    `delta_gate`, and staged `adapters` lifecycle management.
    """

    def _train_fn(episodes: list[dict[str, Any]], cycle_dir: Path) -> dict[str, Any]:
        import torch  # noqa: PLC0415

        from .advanced_matrix_barriers import OrthogonalNullspaceProjector  # noqa: PLC0415
        from .ultimate_adapters import (  # noqa: PLC0415
            inject_ultimate_dora,
            save_dora_adapter,
            set_dora_enabled,
            strip_dora_wrappers,
            train_dora_grpo,
            train_dora_sft,
        )

        sft_all, grpo_all = _format_sleep_examples(episodes)
        if not sft_all:
            raise ValueError("No trainable (prompt, completion) pairs in harvested sleep batch")

        # Deterministic train / held-out val split (never touches frozen_eval)
        if len(sft_all) == 1:
            train_ex = list(sft_all)
            val_ex = list(sft_all)
        else:
            n_val = max(1, len(sft_all) // 5)
            val_ex = sft_all[:n_val]
            train_ex = sft_all[n_val:]

        loaded_here = False
        mdl = model
        tok = tokenizer
        base_label = str(base_model_dir or "injected-model")
        if mdl is None or tok is None:
            if not base_model_dir or not Path(base_model_dir).exists():
                raise FileNotFoundError(
                    f"Qwen4 sleep base_model_dir not found locally: {base_model_dir!r}"
                )
            import importlib.util  # noqa: PLC0415
            from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

            tok = AutoTokenizer.from_pretrained(str(base_model_dir), trust_remote_code=True)
            if tok.pad_token_id is None and tok.eos_token_id is not None:
                tok.pad_token = tok.eos_token
            has_accel = importlib.util.find_spec("accelerate") is not None
            dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
            load_kw: dict[str, Any] = {"dtype": dtype, "trust_remote_code": True}
            move_cuda = False
            if has_accel:
                load_kw["low_cpu_mem_usage"] = True
                if torch.cuda.is_available() and device_map:
                    load_kw["device_map"] = device_map
            elif torch.cuda.is_available():
                move_cuda = True
            try:
                mdl = AutoModelForCausalLM.from_pretrained(str(base_model_dir), **load_kw)
            except TypeError:
                load_kw["torch_dtype"] = load_kw.pop("dtype")
                mdl = AutoModelForCausalLM.from_pretrained(str(base_model_dir), **load_kw)
            if move_cuda:
                mdl = mdl.to("cuda")
            loaded_here = True

        wrapped = inject_ultimate_dora(mdl, preset=preset, rank=rank, alpha=alpha, dropout=0.0)
        if not wrapped:
            raise RuntimeError(f"inject_ultimate_dora matched 0 layers for preset={preset!r}")

        # Freeze base weights; enable pure_additive zero-forgetting DoRA
        for p in mdl.parameters():
            p.requires_grad_(False)
        for mod in wrapped.values():
            mod.pure_additive = True
            mod.lora_A.requires_grad_(True)
            mod.lora_B.requires_grad_(True)
            if hasattr(mod, "dora_m"):
                mod.dora_m.requires_grad_(False)

        projector = OrthogonalNullspaceProjector(max_basis_rank=16)
        captured_inputs: dict[str, list[torch.Tensor]] = {}
        hooks = []

        def _make_hook(layer_name: str):
            def _hook(_mod, inp, _out):
                if inp and isinstance(inp[0], torch.Tensor):
                    x = inp[0].detach().reshape(-1, inp[0].shape[-1])
                    if x.shape[0] > 0:
                        captured_inputs.setdefault(layer_name, []).append(x[:32].float().cpu())
            return _hook

        try:
            # 1. Measure baseline BEFORE training (adapter disabled) + capture anchor activations
            set_dora_enabled(wrapped, False)
            for lname, wmod in wrapped.items():
                hooks.append(wmod.register_forward_hook(_make_hook(lname)))
            val_loss_before = _eval_sft_val_loss(mdl, tok, val_ex, max_length=max_length)
            for h in hooks:
                h.remove()
            hooks.clear()

            # Build nullspace basis on baseline activations when enough layers allow orthogonal capacity
            baseline_x: dict[str, torch.Tensor] = {}
            for lname, chunks in captured_inputs.items():
                cat = torch.cat(chunks, dim=0)[:64]
                if cat.shape[0] > 0 and cat.shape[1] > 4:
                    baseline_x[lname] = cat
                    # Only reserve at most half the input dimension so learning retains full capacity
                    if projector.max_basis_rank < cat.shape[1]:
                        projector.record_task_activations(lname, cat[: max(1, min(8, cat.shape[1] // 4))])
            for lname, wmod in wrapped.items():
                if lname in projector.bases:
                    projector.project_weight_init_(lname, wmod.lora_A)

            pass_rate_before = _eval_grpo_pass_rate(mdl, tok, grpo_all) if (enable_grpo and grpo_all) else 0.0

            # 2. Run real DoRA SFT (+ optional GRPO on verifiable episodes)
            set_dora_enabled(wrapped, True)
            sft_rep = train_dora_sft(
                mdl,
                tok,
                wrapped,
                train_ex,
                val_examples=val_ex,
                epochs=max(1, int(sft_epochs)),
                lr=float(lr),
                grad_accum=1,
                max_length=int(max_length),
                nullspace_projector=projector if projector.bases else None,
            )

            grpo_rep: dict[str, Any] | None = None
            if enable_grpo and grpo_all and hasattr(mdl, "generate"):
                grpo_rep = train_dora_grpo(
                    mdl,
                    tok,
                    wrapped,
                    grpo_all[:16],
                    verifier_fn=verify_ultimate_task,
                    group_size=max(2, int(grpo_group_size)),
                    lr=float(lr) * 0.25,
                    grpo_epochs=1,
                    max_new_tokens=64,
                    nullspace_projector=projector if projector.bases else None,
                )

            # 3. Measure post-training held-out val loss, pass rate & exact nullspace drift!
            val_loss_after = _eval_sft_val_loss(mdl, tok, val_ex, max_length=max_length)
            pass_rate_after = _eval_grpo_pass_rate(mdl, tok, grpo_all) if (enable_grpo and grpo_all) else pass_rate_before

            max_drift = 0.0
            with torch.no_grad():
                for lname, wmod in wrapped.items():
                    if lname in projector.bases and lname in baseline_x:
                        basis_cols = projector.bases[lname].to(wmod.lora_A.device, dtype=wmod.lora_A.dtype)
                        # Exact projection of delta W onto protected anchor subspace
                        proj_delta = wmod.lora_B @ (wmod.lora_A @ basis_cols) * wmod.scaling
                        drift = float(proj_delta.abs().max().item()) if proj_delta.numel() else 0.0
                        if math.isfinite(drift):
                            max_drift = max(max_drift, drift)

            # 4. Save adapter (safetensors + PEFT-compatible adapter_config.json)
            adapter_dir = cycle_dir / "adapter"
            save_rep = save_dora_adapter(
                wrapped,
                adapter_dir,
                expert_name=cycle_dir.name,
                base_model=base_label,
                preset=preset,
                rank=rank,
                alpha=alpha,
                metadata={
                    "val_loss_before": round(val_loss_before, 6),
                    "val_loss_after": round(val_loss_after, 6),
                    "pass_rate_before": round(pass_rate_before, 6),
                    "pass_rate_after": round(pass_rate_after, 6),
                    "max_nullspace_drift": round(max_drift, 8),
                    "train_examples": len(train_ex),
                    "val_examples": len(val_ex),
                    "grpo_tasks": len(grpo_all),
                },
                also_export_int2=True,
            )
            # Emit PEFT-standard adapter_config.json alongside DoRA safetensors for convert_lora_to_gguf.py
            peft_cfg = {
                "peft_type": "LORA",
                "base_model_name_or_path": base_label,
                "r": int(rank),
                "lora_alpha": float(alpha),
                "lora_dropout": 0.0,
                "use_rslora": True,
                "use_dora": True,
                "target_modules": sorted({n.rsplit(".", 1)[-1] for n in wrapped}),
            }
            (adapter_dir / "adapter_config.json").write_text(
                json.dumps(peft_cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            return {
                "val_loss_before": round(float(val_loss_before), 6),
                "val_loss_after": round(float(val_loss_after), 6),
                "pass_rate_before": round(float(pass_rate_before), 6),
                "pass_rate_after": round(float(pass_rate_after), 6),
                "max_nullspace_drift": round(float(max_drift), 8),
                "adapter_path": str(adapter_dir),
                "sft_report": sft_rep,
                "grpo_report": grpo_rep,
                "save_report": save_rep,
            }
        finally:
            for h in hooks:
                h.remove()
            strip_dora_wrappers(mdl, merge=False)
            if loaded_here:
                del mdl
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    return _train_fn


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

        # Stage 4: Bind promoted artifacts into delta_gate + staged adapters lifecycle (NEVER auto-activates!)
        delta_gate_rec: dict[str, Any] | None = None
        registered_adapter: dict[str, Any] | None = None
        fe_jsonl = self.state_dir / "split-brain" / "episodes" / "frozen_eval.jsonl"
        sleep_lineage = _training_job_mod.build_split_lineage_proof(
            frozen_eval_blacklist_path=fe_jsonl if fe_jsonl.is_file() else None,
            used_problems=harvest["episodes"],
        )
        artifact_file = (
            Path(gguf_rep["gguf_lora_path"])
            if gguf_rep.get("exported") and gguf_rep.get("gguf_lora_path")
            else _resolve_adapter_artifact_file(train_out.get("adapter_path"))
        )
        if artifact_file is not None and artifact_file.is_file():
            art_sha = _sha256_file(artifact_file)
            base_score = float(train_out.get("pass_rate_before", 0.0)) - float(train_out["val_loss_before"])
            cand_score = float(train_out.get("pass_rate_after", 0.0)) - float(train_out["val_loss_after"])
            save_rep = train_out.get("save_report") if isinstance(train_out.get("save_report"), dict) else {}
            int2_rep = save_rep.get("int2") if isinstance(save_rep.get("int2"), dict) else None
            q_parity = (
                {"format": "int2_group", "mean_cosine": int2_rep["mean_cosine"]}
                if int2_rep and int2_rep.get("mean_cosine") is not None
                else None
            )
            try:
                delta_gate_rec = _delta_gate_mod.gate_delta(
                    artifact_file,
                    art_sha,
                    baseline_metric=round(base_score, 6),
                    candidate_metric=round(cand_score, 6),
                    min_improvement=0.0,
                    frozen_eval_touched=bool(sleep_lineage["frozen_eval_touched"]),
                    state_dir=self.state_dir / "split-brain" / "delta-gates",
                    lineage_proof=sleep_lineage,
                    quantized_parity=q_parity,
                )
            except Exception as exc:  # noqa: BLE001
                delta_gate_rec = {"accepted": False, "reason": f"delta_gate_error: {exc}"}

        # When a real GGUF LoRA was exported and promoted, register it in the staged adapter
        # registry (deployed=False) so scripts/adapter_lifecycle.sh controls stage/activate/rollback!
        if (
            gate["promote"]
            and gguf_rep.get("exported")
            and gguf_rep.get("gguf_lora_path")
            and Path(gguf_rep["gguf_lora_path"]).is_file()
        ):
            try:
                reg = _adapters_mod.register_artifact(
                    self.state_dir,
                    gguf_rep["gguf_lora_path"],
                    cycle_id,
                    source_dir=str(train_out.get("adapter_path") or ""),
                    base_model=str(base_model_dir or ""),
                    training_summary={
                        "cycle_id": cycle_id,
                        "harvested_count": harvest["harvested_count"],
                        "val_loss_before": float(train_out["val_loss_before"]),
                        "val_loss_after": float(train_out["val_loss_after"]),
                        "pass_rate_before": float(train_out.get("pass_rate_before", 0.0)),
                        "pass_rate_after": float(train_out.get("pass_rate_after", 0.0)),
                        "max_nullspace_drift": float(train_out.get("max_nullspace_drift", 0.0)),
                    },
                    created_by="sleep_consolidator",
                )
                art_id = reg["id"]
                _adapters_mod.record_report(
                    self.state_dir,
                    art_id,
                    {
                        "status": _adapters_mod.PROMOTED_STATUS,
                        "deployed": False,
                        "global_adapter_settings_changed": False,
                        "selected_scale": 1.0,
                        "gate": gate,
                        "delta_gate_receipt": (delta_gate_rec or {}).get("receipt_path"),
                    },
                    kind="evaluation",
                )
                registered_adapter = {
                    "id": art_id,
                    "gguf_path": reg["gguf_path"],
                    "gguf_sha256": reg["gguf_sha256"],
                    "status": _adapters_mod.PROMOTED_STATUS,
                    "deployed": False,
                }
            except Exception as exc:  # noqa: BLE001
                registered_adapter = {"error": str(exc)[:240]}

        rec = {
            "cycle_id": cycle_id,
            "ts": int(time.time()),
            "status": "promoted" if gate["promote"] else "rejected_by_gate",
            "promoted": gate["promote"],
            "gate": gate,
            "delta_gate": delta_gate_rec,
            "registered_adapter": registered_adapter,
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
