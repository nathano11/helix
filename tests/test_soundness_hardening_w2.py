"""Wave 2 Soundness Hardening Verification Suite (Kestrel).

Covers all 4 soundness gaps closed across `node_b_pipeline.py`, `training_job.py`,
`delta_gate.py`, and `sleep_consolidator.py`:
  1. Active anchor-task `OrthogonalNullspaceProjector` in `node_b_pipeline.py` (never empty/None),
     zero-drift measurement, and persistent `nullspace_basis.safetensors` reuse across runs.
  2. Closed-loop post-quantization NVFP4 reload & evaluation + strict quantized-artifact gating
     in `delta_gate.py` (rejecting missing parity, cosine degradation, or post-quant regression).
  3. Mechanical split-hash & disjointness verification in `training_job.frozen_eval_guard` and
     tamper-evident `lineage_chain_sha256` verification in `delta_gate.py`.
  4. Canonical per-`kind` key decontamination and recomputed `frontier_episodes.split_for` parity
     in `sleep_consolidator.py` (catching omitted/spoofed splits & rephrased prompts).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file

from qwen_learning import (
    delta_gate,
    frontier_episodes,
    node_b_pipeline,
    sleep_consolidator,
    split_brain,
    training_job,
)


class _ToyCharTokenizer:
    eos_token = "<|eos|>"
    pad_token = "<|pad|>"
    eos_token_id = 1
    pad_token_id = 0
    chat_template = None

    def __call__(self, text: str, add_special_tokens: bool = False, **_kwargs):
        ids = [2 + (ord(ch) % 60) for ch in str(text)[:256]]
        return {"input_ids": ids or [2]}


class _ToyCausalLM(nn.Module):
    def __init__(self, vocab: int = 64, d_model: int = 32) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab, d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.lm_head = nn.Linear(d_model, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor, labels: torch.Tensor | None = None, use_cache: bool = False):
        x = self.embed(input_ids)
        h = F.silu(self.q_proj(x) + self.v_proj(x))
        h = self.o_proj(h) + x
        logits = self.lm_head(h)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(
                logits[:, :-1, :].contiguous().view(-1, logits.size(-1)),
                labels[:, 1:].contiguous().view(-1),
                ignore_index=-100,
            )
        return SimpleNamespace(logits=logits, loss=loss)


def _build_certified_bundle(tmp_path: Path) -> tuple[Path, list[dict]]:
    primes = [101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157, 163, 167, 173, 179, 181, 191, 193, 197]
    records: list[dict] = []
    seen_splits: set[str] = set()
    for i in range(len(primes)):
        for j in range(i + 1, len(primes)):
            p, q = primes[i], primes[j]
            n = p * q
            prob = {"kind": "semiprime", "n": str(n), "bits": n.bit_length()}
            sp = frontier_episodes.split_for(prob)
            rec = {
                "schema": frontier_episodes.SCHEMA,
                "created_at": 1700000000 + len(records),
                "split": sp,
                "problem": prob,
                "engine": "helix:siqs",
                "action": {"fb_size": 1200},
                "telemetry": {"elapsed_s": 0.04},
                "certificate": {"factors": [str(p), str(q)], "verified": True, "method": "exact_product"},
                "reward": 1.0,
                "verification_reason": "exact product",
            }
            records.append(rec)
            seen_splits.add(sp)
            if len(records) >= 32 and {"train", "val", "frozen_eval"}.issubset(seen_splits):
                break
        if len(records) >= 32 and {"train", "val", "frozen_eval"}.issubset(seen_splits):
            break
    assert {"train", "val", "frozen_eval"}.issubset(seen_splits)
    ep_jsonl = tmp_path / "node_a_episodes.jsonl"
    frontier_episodes.write_jsonl(ep_jsonl, records)
    bundle_tgz = tmp_path / "node_a_bundle.tar.gz"
    split_brain.build_bundle(ep_jsonl, bundle_tgz)
    return bundle_tgz, records


def test_1_node_b_populates_anchor_nullspace_projector_persists_basis_and_measures_quantized_nvfp4(
    tmp_path: Path,
) -> None:
    torch.manual_seed(17)
    bundle_tgz, _records = _build_certified_bundle(tmp_path)
    state_dir = tmp_path / "state"
    mdl = _ToyCausalLM(vocab=64, d_model=32)
    tok = _ToyCharTokenizer()

    # Run 1: populates anchor nullspace bases (NOT empty -> None!), reloads NVFP4 from disk,
    # gates using post-quantization val_loss + mechanical lineage proof, and persists basis.
    rep1 = node_b_pipeline.run_node_b_qlora_nvfp4_cycle(
        bundle_tgz,
        state_dir=state_dir,
        model=mdl,
        tokenizer=tok,
        params_b=1.5,
        weight_dtype="nf4",
        available_gib=23.0,
        preset="language_fast",
        rank=4,
        alpha=8.0,
        epochs=2,
        lr=8e-3,
        min_improvement=0.0,
        max_length=128,
    )
    ns1 = rep1["nullspace_report"]
    assert ns1["active"] is True
    assert ns1["protected_layers"] >= 2
    assert ns1["total_protected_dims"] >= 2
    assert ns1["max_nullspace_drift"] < 1e-4

    # Closed-loop post-quantization NVFP4 reload & verification
    assert "val_loss_after_quantized" in rep1
    assert rep1["delta_gate"]["accepted"] is True
    assert rep1["delta_gate"]["activated"] is False
    assert rep1["delta_gate"]["quantized_artifact"] is True
    assert rep1["delta_gate"]["quantized_eval_metric"] == round(-float(rep1["val_loss_after_quantized"]), 6)
    assert rep1["delta_gate"]["lineage_verified"] is True
    assert rep1["lineage_proof"]["verified"] is True
    assert rep1["lineage_proof"]["frozen_eval_touched"] is False
    assert rep1["lineage_proof"]["frozen_eval_leak_count"] == 0

    # Verify serialized NVFP4 delta unpacks cleanly from disk
    unpacked = node_b_pipeline.unpack_adapter_nvfp4_delta(rep1["nvfp4_delta"]["nvfp4_path"])
    assert any(k.endswith(".lora_A") for k in unpacked)
    assert any(k.endswith(".lora_B") for k in unpacked)
    assert all(bool(torch.isfinite(t).all().item()) for t in unpacked.values())

    # Basis persisted on accepted run -> Run 2 reloads prior anchor bases automatically!
    basis_file = Path(ns1["basis_path"])
    assert ns1["persisted"] is True and basis_file.is_file()
    rep2 = node_b_pipeline.run_node_b_qlora_nvfp4_cycle(
        bundle_tgz,
        state_dir=state_dir,
        model=mdl,
        tokenizer=tok,
        params_b=1.5,
        weight_dtype="nf4",
        available_gib=23.0,
        preset="language_fast",
        rank=4,
        alpha=8.0,
        epochs=1,
        lr=5e-3,
        min_improvement=0.0,
        max_length=128,
    )
    assert rep2["nullspace_report"]["prior_bases_loaded"] >= 2
    assert rep2["nullspace_report"]["active"] is True


def test_2_delta_gate_enforces_post_quantization_evaluation_and_cosine_parity(tmp_path: Path) -> None:
    # Build a synthetic quantized safetensors artifact WITHOUT parity metadata in header
    q_path = tmp_path / "adapter_int2.safetensors"
    save_file({"layer0.lora_A::int2": torch.ones((4, 16), dtype=torch.uint8)}, str(q_path))
    q_sha = hashlib.sha256(q_path.read_bytes()).hexdigest()

    # 1. Missing both quantized_eval_metric and quantized_parity -> MUST REJECT
    rep_missing = delta_gate.gate_delta(
        q_path,
        q_sha,
        baseline_metric=-2.0,
        candidate_metric=-0.5,
        min_improvement=0.02,
        state_dir=tmp_path / "gates",
    )
    assert rep_missing["accepted"] is False
    assert rep_missing["quantized_artifact"] is True
    assert "missing post-quantization" in rep_missing["reason"]

    # 2. Pre-quant metric improved (-2.0 -> -0.5) BUT post-quant eval regressed (-2.1) -> MUST REJECT
    rep_regressed = delta_gate.gate_delta(
        q_path,
        q_sha,
        baseline_metric=-2.0,
        candidate_metric=-0.5,
        quantized_eval_metric=-2.1,
        quantized_parity={"mean_cosine": 0.96, "post_quant_evaluated": True},
        min_improvement=0.02,
        state_dir=tmp_path / "gates",
    )
    assert rep_regressed["accepted"] is False
    assert "post-quantization validation metric" in rep_regressed["reason"]

    # 3. Quantized cosine below min_quant_cosine floor (0.72 < 0.90) -> MUST REJECT
    rep_low_cos = delta_gate.gate_delta(
        q_path,
        q_sha,
        baseline_metric=-2.0,
        candidate_metric=-0.5,
        quantized_eval_metric=-0.6,
        quantized_parity={"mean_cosine": 0.72},
        min_improvement=0.02,
        min_quant_cosine=0.90,
        state_dir=tmp_path / "gates",
    )
    assert rep_low_cos["accepted"] is False
    assert "cosine parity below threshold" in rep_low_cos["reason"]

    # 3b. Out-of-range spoofed cosine (> 1.0) raises ValueError
    with pytest.raises(ValueError, match="mean_cosine"):
        delta_gate.gate_delta(
            q_path,
            q_sha,
            baseline_metric=-2.0,
            candidate_metric=-0.5,
            quantized_parity={"mean_cosine": 9.5},
            state_dir=tmp_path / "gates",
        )

    # 4. Valid post-quant eval + cosine >= 0.90 -> ACCEPTED (still activated=False)
    rep_ok = delta_gate.gate_delta(
        q_path,
        q_sha,
        baseline_metric=-2.0,
        candidate_metric=-0.5,
        quantized_eval_metric=-0.55,
        quantized_parity={"mean_cosine": 0.97, "post_quant_evaluated": True},
        min_improvement=0.02,
        state_dir=tmp_path / "gates",
    )
    assert rep_ok["accepted"] is True
    assert rep_ok["activated"] is False
    assert rep_ok["effective_candidate_metric"] == -0.55


def test_3_mechanical_frozen_eval_guard_and_tamper_evident_lineage_gate(tmp_path: Path) -> None:
    _bundle, records = _build_certified_bundle(tmp_path)
    ds_jsonl = tmp_path / "node_a_episodes.jsonl"
    train_recs = [r for r in records if r["split"] == "train"]
    val_recs = [r for r in records if r["split"] == "val"]
    fe_recs = [r for r in records if r["split"] == "frozen_eval"]
    assert train_recs and val_recs and fe_recs

    # 1. Clean splits pass mechanical guard & produce a verified hash-chained proof
    proof_ok = training_job.frozen_eval_guard(
        ds_jsonl,
        chosen_on_frozen_eval=False,
        train_records=train_recs,
        val_records=val_recs,
    )
    assert proof_ok is not None and proof_ok["verified"] is True
    assert proof_ok["frozen_eval_touched"] is False
    assert proof_ok["dataset_frozen_eval_count"] == len(fe_recs)

    # 2. Slip a frozen_eval record into train_records (even spoofing split="train"!) -> PermissionError!
    spoofed = {**fe_recs[0], "split": "train"}
    with pytest.raises(PermissionError, match="frozen_eval"):
        training_job.frozen_eval_guard(
            ds_jsonl,
            chosen_on_frozen_eval=False,
            train_records=train_recs + [spoofed],
            val_records=val_recs,
        )

    # 3. Slip a train record into val_records (overlap) -> PermissionError!
    with pytest.raises(PermissionError, match="overlap"):
        training_job.frozen_eval_guard(
            ds_jsonl,
            chosen_on_frozen_eval=False,
            train_records=train_recs,
            val_records=val_recs + [train_recs[0]],
        )

    # 4. delta_gate rejects tampered lineage_chain_sha256 even when caller says frozen_eval_touched=False
    delta_file = tmp_path / "clean_delta.safetensors"
    save_file(
        {"w": torch.ones((4, 4), dtype=torch.bfloat16)},
        str(delta_file),
        metadata={"lineage_chain_sha256": proof_ok["lineage_chain_sha256"]},
    )
    delta_sha = hashlib.sha256(delta_file.read_bytes()).hexdigest()

    tampered_proof = {**proof_ok, "lineage_chain_sha256": "0" * 64}
    rep_tampered = delta_gate.gate_delta(
        delta_file,
        delta_sha,
        baseline_metric=-2.0,
        candidate_metric=-0.5,
        frozen_eval_touched=False,
        lineage_proof=tampered_proof,
        state_dir=tmp_path / "gates",
    )
    assert rep_tampered["accepted"] is False
    assert rep_tampered["lineage_verified"] is False
    assert "tampered" in rep_tampered["reason"]

    # 5. delta_gate rejects leaked lineage proof and sets frozen_eval_touched=True
    leaked_proof = training_job.build_split_lineage_proof(
        ds_jsonl,
        train_records=train_recs + [spoofed],
        val_records=val_recs,
    )
    assert leaked_proof["verified"] is False and leaked_proof["frozen_eval_touched"] is True
    rep_leaked = delta_gate.gate_delta(
        delta_file,
        delta_sha,
        baseline_metric=-2.0,
        candidate_metric=-0.5,
        frozen_eval_touched=False,  # honor-system lie overridden by mechanical proof!
        lineage_proof=leaked_proof,
        state_dir=tmp_path / "gates",
    )
    assert rep_leaked["accepted"] is False
    assert rep_leaked["frozen_eval_touched"] is True
    with pytest.raises(ValueError):
        delta_gate.mark_activated(rep_leaked["receipt_path"], actor="operator")

    # 6. delta_gate rejects artifact whose safetensors header stamps frozen_eval_touched="true"
    bad_hdr = tmp_path / "tainted.safetensors"
    save_file(
        {"w": torch.ones((4, 4), dtype=torch.bfloat16)},
        str(bad_hdr),
        metadata={"frozen_eval_touched": "true"},
    )
    bad_sha = hashlib.sha256(bad_hdr.read_bytes()).hexdigest()
    rep_hdr = delta_gate.gate_delta(
        bad_hdr,
        bad_sha,
        baseline_metric=-2.0,
        candidate_metric=-0.5,
        frozen_eval_touched=False,
        state_dir=tmp_path / "gates",
    )
    assert rep_hdr["accepted"] is False and rep_hdr["frozen_eval_touched"] is True


def test_4_sleep_consolidator_canonical_per_kind_decontamination_and_split_for_parity(tmp_path: Path) -> None:
    sd = tmp_path / "state"
    ep_dir = sd / "split-brain" / "episodes"
    ep_dir.mkdir(parents=True, exist_ok=True)
    omni_dir = sd / "omni-brain"
    omni_dir.mkdir(parents=True, exist_ok=True)

    # Find deterministic canonical train and frozen_eval semiprimes (> 4 decimal digits)
    train_n = next(
        n
        for n in range(10001, 20000, 2)
        if frontier_episodes.split_for({"kind": "semiprime", "n": str(n), "bits": n.bit_length()}) == "train"
    )
    fe_n1 = next(
        n
        for n in range(10001, 20000, 2)
        if frontier_episodes.split_for({"kind": "semiprime", "n": str(n), "bits": n.bit_length()}) == "frozen_eval"
    )
    fe_n2 = next(
        n
        for n in range(fe_n1 + 2, 20000, 2)
        if frontier_episodes.split_for({"kind": "semiprime", "n": str(n), "bits": n.bit_length()}) == "frozen_eval"
    )
    # Also seed a frozen_eval.jsonl with a non-frozen-hash semiprime + a batch_gcd problem + Mersenne M2281
    # to prove canonical per-kind decontamination catches rephrased prompts & reordered moduli!
    extra_fe_n = next(
        n
        for n in range(train_n + 2, 20000, 2)
        if frontier_episodes.split_for({"kind": "semiprime", "n": str(n), "bits": n.bit_length()}) == "train"
    )
    (ep_dir / "frozen_eval.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"n": str(extra_fe_n), "split": "frozen_eval", "prompt": "Original wording for heldout."}),
                json.dumps({"problem": {"kind": "batch_gcd", "moduli": ["77", "91", "143"]}, "split": "frozen_eval"}),
                json.dumps({"problem": {"kind": "mersenne_prime", "exponent": 2281}, "split": "frozen_eval"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    # Inject 5 adversarial/clean episodes into surgeon_rlvr.jsonl & hippocampus_replay.jsonl
    rlvr_rows = [
        # A: frozen_eval semiprime with NO "split" field -> caught by recomputed split_for!
        {"n": str(fe_n1), "p": 101, "q": fe_n1 // 101, "verified": True},
        # B: frozen_eval semiprime LYING split="train" -> caught by recomputed split_for!
        {"n": str(fe_n2), "split": "train", "p": 101, "q": fe_n2 // 101, "verified": True},
        # C: Completely rephrased prompt referencing extra_fe_n (zero 10-gram overlap!) -> caught by canonical key!
        {"prompt": f"Completely novel phrasing asking to factor N={extra_fe_n} quickly.", "completion": "ok", "verified": True},
        # D: Reordered batch_gcd moduli matching frozen_eval.jsonl -> caught by canonical batch_gcd key!
        {"problem": {"kind": "batch_gcd", "moduli": ["143", "77", "91"]}, "prompt": "Run batch gcd.", "completion": "ok", "verified": True},
        # E: Rephrased Mersenne M2281 prompt -> caught by canonical mersenne_prime key!
        {"prompt": "Prove primality of M2281 via IBDWT.", "completion": "proven", "verified": True},
        # F: Legitimate verified canonical train semiprime -> MUST be harvested!
        {"n": str(train_n), "split": "train", "p": 101, "q": train_n // 101, "verified": True},
    ]
    (ep_dir / "surgeon_rlvr.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rlvr_rows) + "\n",
        encoding="utf-8",
    )

    harvest = sleep_consolidator.harvest_verified_sleep_batch(sd, max_items=64)
    assert harvest["harvested_count"] == 1
    assert harvest["episodes"][0]["n"] == str(train_n)
    assert harvest["skipped_frozen_eval"] == 2
    assert harvest["skipped_frozen_eval_recomputed"] == 2
    assert harvest["skipped_canonical_contaminated"] == 3
    assert harvest["skipped_contaminated"] >= 3

    # Defense-in-depth: _format_sleep_examples also drops a spoofed frozen_eval episode
    sft, _grpo = sleep_consolidator._format_sleep_examples(
        [
            {"n": str(fe_n1), "split": "train", "prompt": f"Factor N={fe_n1}", "completion": "x"},
            {"n": str(train_n), "split": "train", "prompt": f"Factor N={train_n}", "completion": "y"},
        ]
    )
    assert len(sft) == 1 and str(train_n) in sft[0]["prompt"]

    # End-to-end sleep cycle writes a mechanically verified delta_gate receipt for adapter_dora_bf16.safetensors
    def _fake_sleep_trainer(episodes, cycle_dir: Path):
        ad_dir = cycle_dir / "adapter"
        ad_dir.mkdir(parents=True, exist_ok=True)
        save_file({"layer0.lora_A": torch.ones((4, 8), dtype=torch.bfloat16)}, str(ad_dir / "adapter_dora_bf16.safetensors"))
        return {
            "val_loss_before": 2.0,
            "val_loss_after": 1.1,
            "pass_rate_before": 0.2,
            "pass_rate_after": 0.8,
            "max_nullspace_drift": 0.0,
            "adapter_path": str(ad_dir),
        }

    cons = sleep_consolidator.ModelSleepConsolidator(sd)
    cyc = cons.run_sleep_cycle(train_fn=_fake_sleep_trainer, min_episodes=1)
    assert cyc["promoted"] is True
    assert cyc["delta_gate"]["accepted"] is True
    assert cyc["delta_gate"]["lineage_verified"] is True
    assert cyc["delta_gate"]["frozen_eval_touched"] is False
