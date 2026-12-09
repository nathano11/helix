"""Wave 20C tests: Content-Addressed `E8`-SimHash DAG KV Deduplication (`10B -> 50B-100B` in `< 4 GiB` RAM).

Runs strictly on CPU (`CUDA_VISIBLE_DEVICES=""`) verifying:
  1. Zero eager `torch` import on module load and pure-Python `project_100b_dedup_context_budget()`.
  2. Strict LF (`\\n`, zero `\\r`) line endings and zero unregistered `HELIX_*` tokens.
  3. Locality-Sensitive `E8` SimHash (`e8_simhash_kv_page`): `128-bit` (`16 B`) fingerprints,
     exact `E8` Type-B even parity in every 8-bit block, `Hamming == 0` on exact duplicates,
     small `Hamming <= tau` on edited near-duplicates with `O(1)` LSH band hits, and `~64`
     mean Hamming separation on independent i.i.d. random pages.
  4. Exact duplicate `1.0` reconstruction fidelity with strictly `8 B` DAG pointer (`0` payload bytes)
     across `spectral_wavelet`, `e8_residual`, and `exact_fp32` canonical codecs.
  5. Near-duplicate `>= 0.995` cosine reconstruction with sparse thresholded `E8` residual delta
     (edited code files, repeated system prompts with edits, recurring multi-turn templates).
  6. `>= 5.0x` deduplication reduction on realistic multi-turn/codebase workload + exact GQA
     scaled dot-product attention fidelity (`>= 0.995` cosine).
  7. `50B-100B` effective context budget in `< 4.0 GiB` RAM stacked on Wave 16C (plus honest
     fail-closed `> 4.0 GiB` rejection when `dedup_ratio_x == 1.0`).
  8. Honest `~1.0x` fallback on 100% unique i.i.d. random pages AND adversarial forced hash
     collisions (`hamming_tau=128`): zero false-positive corruption, cosine stays `>= 0.995`.
  9. Fail-closed NaN/Inf/overflow injection and corrupted/missing/cyclic/tampered DAG ref rejection.
 10. Full `benchmark_e8_simhash_dag_dedup()` end-to-end gate verification.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import re
import subprocess
import sys

import pytest
import torch

from qwen_learning.e8_simhash_dag_kv_dedup import (
    DEFAULT_PAGE_TOKENS,
    MAX_EFFECTIVE_CONTEXT_TOKENS_100B,
    PAGE_REF_POINTER_BYTES,
    SIMHASH_BITS,
    SIMHASH_BYTES,
    SIMHASH_E8_BLOCKS,
    VERSION,
    CorruptedDAGRefError,
    DAGKVConfig,
    E8SimHashDAGKVStore,
    NonFiniteKVPageError,
    _compute_node_record_crc32,
    _cosine_sim,
    _joint_cosine,
    benchmark_e8_simhash_dag_dedup,
    e8_simhash_kv_page,
    generate_iid_unique_kv_workload,
    generate_realistic_multiturn_codebase_kv_workload,
    project_100b_dedup_context_budget,
    simhash_hamming_distance,
)
from qwen_learning.spectral_wavelet_kv_compressor import (
    _gqa_scaled_dot_product_attention,
    generate_correlated_kv_sequence,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_lazy_torch_import_and_pure_python_budget() -> None:
    """Importing the Wave 20C module and projecting 50B-100B budgets must NOT eagerly import torch."""
    code = (
        "import sys; "
        "import qwen_learning.e8_simhash_dag_kv_dedup as mod; "
        "b50 = mod.project_100b_dedup_context_budget(effective_target_tokens=50_000_000_000, dedup_ratio_x=5.0); "
        "b100 = mod.project_100b_dedup_context_budget(effective_target_tokens=100_000_000_000, dedup_ratio_x=10.0); "
        "assert b50['passes_ram_gate'] is True and b50['total_resident_ram_gib'] < 4.0; "
        "assert b100['passes_ram_gate'] is True and b100['total_resident_ram_gib'] < 4.0; "
        "assert 'torch' not in sys.modules, 'torch was eagerly imported!'; "
        "assert mod.VERSION.startswith('e8-simhash-dag-kv-dedup')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Lazy import check failed: stdout={proc.stdout!r}, stderr={proc.stderr!r}"


def test_strict_lf_and_zero_unregistered_helix_tokens() -> None:
    """Both Wave 20C files must use strict LF (zero CR) and zero unregistered HELIX_* tokens."""
    from qwen_learning.settings import REGISTRY

    registered = {entry["env"] for entry in REGISTRY}
    pat = re.compile(r"HELIX_[A-Z0-9_]+")

    for rel in (
        "qwen_learning/e8_simhash_dag_kv_dedup.py",
        "tests/test_e8_simhash_dag_kv_dedup.py",
    ):
        raw = (REPO_ROOT / rel).read_bytes()
        assert b"\r" not in raw, f"CR byte found in {rel}"
        assert raw.endswith(b"\n"), f"Missing trailing LF in {rel}"

    src_text = (REPO_ROOT / "qwen_learning/e8_simhash_dag_kv_dedup.py").read_text(encoding="utf-8")
    unregistered = sorted({tok for tok in pat.findall(src_text) if tok not in registered})
    assert unregistered == [], f"Unregistered HELIX_* tokens found: {unregistered}"


def test_e8_simhash_properties_parity_determinism_and_lsh_separation() -> None:
    """Verify 128-bit E8-SimHash parity, exact=0 Hamming, near-dup LSH hits, and ~64 random Hamming."""
    _, k0, v0 = generate_correlated_kv_sequence(
        num_q_heads=16,
        num_kv_heads=2,
        seq_len=DEFAULT_PAGE_TOKENS,
        head_dim=256,
        num_q_tokens=2,
        seed=2001,
    )
    fp0 = e8_simhash_kv_page(k0, v0)
    assert fp0.num_bits == SIMHASH_BITS
    assert len(fp0.digest_bytes) == SIMHASH_BYTES
    assert len(fp0.e8_blocks()) == SIMHASH_E8_BLOCKS
    assert fp0.has_valid_e8_parity() is True
    assert fp0.page_shape == (2, DEFAULT_PAGE_TOKENS, 256)
    assert fp0.to_dict()["e8_parity_valid"] is True

    # Exact duplicate (including signed -0.0 normalization) -> Hamming == 0 deterministically
    k0_dup = k0.clone()
    v0_dup = v0.clone()
    k0_dup[0, 0, 0] = -0.0 if float(k0_dup[0, 0, 0].item()) == 0.0 else k0_dup[0, 0, 0]
    fp_dup = e8_simhash_kv_page(k0_dup, v0_dup)
    assert fp0.hamming_distance(fp_dup) == 0
    assert simhash_hamming_distance(fp0.digest_bytes, fp_dup.digest_int) == 0
    assert fp0.content_sha256 == fp_dup.content_sha256

    # Near-duplicate (4/64 non-sink edited tokens) -> small Hamming + guaranteed LSH band hit
    gen = torch.Generator(device="cpu").manual_seed(2002)
    ke = k0.clone()
    ve = v0.clone()
    ke[:, 12:16, :] += torch.randn((2, 4, 256), generator=gen) * float(k0[:, 6:, :].std().item())
    ve[:, 12:16, :] += torch.randn((2, 4, 256), generator=gen) * float(v0[:, 6:, :].std().item())
    fp_near = e8_simhash_kv_page(ke, ve)
    assert fp_near.has_valid_e8_parity() is True
    ham_near = fp0.hamming_distance(fp_near)
    assert 0 < ham_near <= 28
    assert bool(set(fp0.band_keys_8bit()) & set(fp_near.band_keys_8bit()))

    # Independent i.i.d. random pages -> Hamming concentrated near 64, well separated from tau=28
    rand_fps = []
    for i in range(24):
        kr = torch.randn((2, DEFAULT_PAGE_TOKENS, 128), generator=gen)
        vr = torch.randn((2, DEFAULT_PAGE_TOKENS, 128), generator=gen)
        fpr = e8_simhash_kv_page(kr, vr)
        assert fpr.has_valid_e8_parity() is True
        rand_fps.append(fpr)
    pair_hams = [
        rand_fps[i].hamming_distance(rand_fps[j])
        for i in range(len(rand_fps))
        for j in range(i + 1, len(rand_fps))
    ]
    mean_ham = sum(pair_hams) / len(pair_hams)
    assert 58.0 <= mean_ham <= 70.0
    assert min(pair_hams) > 32

    # Edge cases: all-zero page & 2D single-head tensor
    fp_zero = e8_simhash_kv_page(torch.zeros((2, 64, 64)), torch.zeros((2, 64, 64)))
    assert fp_zero.digest_int == 0
    assert fp_zero.l2_norm == 0.0
    assert fp_zero.has_valid_e8_parity() is True

    fp_2d = e8_simhash_kv_page(k0[0])
    assert fp_2d.page_shape == (1, DEFAULT_PAGE_TOKENS, 256)
    assert fp_2d.has_valid_e8_parity() is True


@pytest.mark.parametrize("canonical_codec", ["spectral_wavelet", "e8_residual", "exact_fp32"])
def test_exact_duplicate_1p0_reconstruction_with_8_byte_pointer(canonical_codec: str) -> None:
    """Exact duplicates must store ONLY an 8 B DAG pointer (0 payload bytes) with 1.0 exact fidelity."""
    _, k0, v0 = generate_correlated_kv_sequence(
        num_q_heads=16,
        num_kv_heads=2,
        seq_len=DEFAULT_PAGE_TOKENS,
        head_dim=128,
        num_q_tokens=2,
        seed=2010,
    )
    store = E8SimHashDAGKVStore(DAGKVConfig(canonical_codec=canonical_codec))

    r_canon = store.put_page(k0, v0)
    assert r_canon.kind == "canonical"
    assert r_canon.parent_ref_id is None
    assert r_canon.payload_bytes > 0
    k_canon_rec, v_canon_rec = store.reconstruct(r_canon.page_ref_id)
    assert _joint_cosine(k_canon_rec, v_canon_rec, k0, v0) >= 0.995
    if canonical_codec == "exact_fp32":
        assert _joint_cosine(k_canon_rec, v_canon_rec, k0, v0) == 1.0
        assert torch.equal(k_canon_rec, k0)
        assert torch.equal(v_canon_rec, v0)

    # Ingest 5 exact duplicates -> every single one stores strictly 8 B pointer & 0 payload bytes!
    dup_refs = []
    for _ in range(5):
        r_dup = store.put_page(k0.clone(), v0.clone())
        assert r_dup.kind == "exact_dup"
        assert r_dup.parent_ref_id == r_canon.page_ref_id
        assert r_dup.pointer_bytes == PAGE_REF_POINTER_BYTES == 8
        assert r_dup.payload_bytes == 0
        assert r_dup.total_stored_bytes == 8
        assert r_dup.hamming_to_parent == 0
        assert r_dup.dedup_fidelity_cosine == 1.0
        dup_refs.append(r_dup.page_ref_id)

        k_dup_rec, v_dup_rec = store.reconstruct(r_dup.page_ref_id)
        assert torch.equal(k_dup_rec, k_canon_rec)
        assert torch.equal(v_dup_rec, v_canon_rec)
        assert _cosine_sim(k_dup_rec, k_canon_rec) == 1.0
        assert _cosine_sim(v_dup_rec, v_canon_rec) == 1.0
        assert float((k_dup_rec - k_canon_rec).abs().max().item()) == 0.0
        assert float((v_dup_rec - v_canon_rec).abs().max().item()) == 0.0
        if canonical_codec == "exact_fp32":
            assert _joint_cosine(k_dup_rec, v_dup_rec, k0, v0) == 1.0

    st = store.stats()
    assert st["canonical_pages"] == 1
    assert st["exact_dup_pages"] == 5
    assert st["exact_dup_stored_bytes"] == 5 * 8
    assert st["dedup_ratio_x"] > 5.5
    assert store.get_node_info(dup_refs[0])["payload_bytes"] == 0


def test_near_duplicate_sparse_e8_residual_reconstruction_fidelity() -> None:
    """Near-duplicates (edited code, system prompt edits, templates) reconstruct >= 0.995 with sparse E8 delta."""
    _, k_base, v_base = generate_correlated_kv_sequence(
        num_q_heads=16,
        num_kv_heads=2,
        seq_len=DEFAULT_PAGE_TOKENS,
        head_dim=256,
        num_q_tokens=2,
        seed=2020,
    )
    gen = torch.Generator(device="cpu").manual_seed(2021)
    store = E8SimHashDAGKVStore(DAGKVConfig(page_tokens=DEFAULT_PAGE_TOKENS))
    r_base = store.put_page(k_base, v_base)
    assert r_base.kind == "canonical"

    k_std = float(k_base[:, 6:, :].std().item())
    v_std = float(v_base[:, 6:, :].std().item())

    # Scenario A: Edited code file (4/64 tokens edited cleanly)
    k_code = k_base.clone()
    v_code = v_base.clone()
    k_code[:, 18:22, :] += torch.randn((2, 4, 256), generator=gen) * (k_std * 1.1)
    v_code[:, 18:22, :] += torch.randn((2, 4, 256), generator=gen) * (v_std * 1.1)

    # Scenario B: Repeated system prompt with 3 edited header tokens + subtle 1.5% context drift
    k_sys = k_base.clone()
    v_sys = v_base.clone()
    k_sys[:, 8:11, :] += torch.randn((2, 3, 256), generator=gen) * (k_std * 0.9)
    v_sys[:, 8:11, :] += torch.randn((2, 3, 256), generator=gen) * (v_std * 0.9)
    k_sys += torch.randn(k_sys.shape, generator=gen) * (k_std * 0.015)
    v_sys += torch.randn(v_sys.shape, generator=gen) * (v_std * 0.015)

    # Scenario C: Recurring multi-turn template with 5 variable-slot tokens updated
    k_tmpl = k_base.clone()
    v_tmpl = v_base.clone()
    for pos in (10, 20, 30, 40, 50):
        k_tmpl[:, pos : pos + 1, :] += torch.randn((2, 1, 256), generator=gen) * (k_std * 0.85)
        v_tmpl[:, pos : pos + 1, :] += torch.randn((2, 1, 256), generator=gen) * (v_std * 0.85)

    near_results = []
    valid_ancestors = {r_base.page_ref_id}
    for idx, (ke, ve) in enumerate(((k_code, v_code), (k_sys, v_sys), (k_tmpl, v_tmpl))):
        res = store.put_page(ke, ve)
        assert res.kind == "near_dup"
        if idx == 0:
            assert res.parent_ref_id == r_base.page_ref_id
            assert res.dag_depth == 1
        else:
            assert res.parent_ref_id in valid_ancestors
            assert 1 <= res.dag_depth <= store.cfg.max_dag_depth
        assert store._resolve_chain(res.page_ref_id)[0].page_ref_id == r_base.page_ref_id
        assert res.pointer_bytes == 8
        assert res.payload_bytes > 0
        assert res.total_stored_bytes < r_base.total_stored_bytes * 0.50
        assert res.delta_sparsity >= 0.75
        assert 0 < res.hamming_to_parent <= store.cfg.hamming_tau

        # Verify actual reconstructed K and V both meet >= 0.995 cosine!
        k_hat, v_hat = store.reconstruct(res.page_ref_id)
        cos_k = _cosine_sim(k_hat, ke)
        cos_v = _cosine_sim(v_hat, ve)
        cos_kv = _joint_cosine(k_hat, v_hat, ke, ve)
        assert cos_k >= 0.995
        assert cos_v >= 0.995
        assert cos_kv >= 0.995
        valid_ancestors.add(res.page_ref_id)
        near_results.append((res, k_hat, v_hat))

    # Exact duplicate OF a near-duplicate -> 8 B pointer, 0 payload bytes, exact 1.0 match to near-dup!
    r_nd0, k_nd0, v_nd0 = near_results[0]
    r_nd0_dup = store.put_page(k_code.clone(), v_code.clone())
    assert r_nd0_dup.kind == "exact_dup"
    assert r_nd0_dup.parent_ref_id == r_nd0.page_ref_id
    assert r_nd0_dup.pointer_bytes == 8
    assert r_nd0_dup.payload_bytes == 0
    assert r_nd0_dup.total_stored_bytes == 8
    k_dup_hat, v_dup_hat = store.reconstruct(r_nd0_dup.page_ref_id)
    assert torch.equal(k_dup_hat, k_nd0)
    assert torch.equal(v_dup_hat, v_nd0)
    assert _joint_cosine(k_dup_hat, v_dup_hat, k_nd0, v_nd0) == 1.0


def test_realistic_multiturn_codebase_workload_ge_5x_and_attention_fidelity() -> None:
    """Realistic multi-turn/codebase workload must achieve >= 5.0x dedup & >= 0.995 attention cosine."""
    pages = generate_realistic_multiturn_codebase_kv_workload(
        num_kv_heads=2,
        head_dim=128,
        page_tokens=DEFAULT_PAGE_TOKENS,
        n_templates=8,
        exact_dups_per_template=6,
        near_dups_per_template=3,
        n_extra_unique=2,
        near_dup_edit_tokens=4,
        seed=2030,
    )
    store = E8SimHashDAGKVStore(DAGKVConfig(page_tokens=DEFAULT_PAGE_TOKENS))

    # Concatenate into one long sequence and ingest via put_sequence / reconstruct_sequence
    k_seq = torch.cat([p["k"] for p in pages], dim=1)
    v_seq = torch.cat([p["v"] for p in pages], dim=1)
    results = store.put_sequence(k_seq, v_seq)
    assert len(results) == len(pages)

    st = store.stats()
    assert st["total_pages"] == 82
    assert st["canonical_pages"] == 10
    assert st["exact_dup_pages"] == 48
    assert st["near_dup_pages"] == 24
    assert st["dedup_ratio_x"] >= 5.0
    assert st["total_compression_vs_fp16_x"] >= 35.0
    assert st["min_reconstructed_cosine"] >= 0.995
    assert st["min_near_dup_cosine"] >= 0.995
    assert st["mean_near_dup_delta_sparsity"] >= 0.85

    # Verify full reconstructed sequence matches raw FP16 KV in exact GQA scaled dot-product attention!
    ref_ids = [r.page_ref_id for r in results]
    k_rec, v_rec = store.reconstruct_sequence(ref_ids)
    assert tuple(k_rec.shape) == tuple(k_seq.shape)
    assert tuple(v_rec.shape) == tuple(v_seq.shape)
    assert _joint_cosine(k_rec, v_rec, k_seq, v_seq) >= 0.995

    gen = torch.Generator(device="cpu").manual_seed(2031)
    q_idx = torch.randint(0, int(k_seq.shape[1]), (12,), generator=gen)
    k_rep = k_seq.repeat_interleave(4, dim=0)  # 8 Q heads -> 2 KV heads (4:1 GQA)
    q = 0.65 * k_rep[:, q_idx, :] + 0.35 * torch.randn((8, 12, 128), generator=gen)

    out_ref = _gqa_scaled_dot_product_attention(q, k_seq.to(torch.float16), v_seq.to(torch.float16))
    out_dag = _gqa_scaled_dot_product_attention(q, k_rec, v_rec)
    attn_cos = _cosine_sim(out_ref, out_dag)
    assert attn_cos >= 0.995


def test_50b_to_100b_effective_context_budget_under_4gib_ram() -> None:
    """Verify 50B-100B effective tokens in < 4.0 GiB RAM at 5x-10x dedup, and honest failure at 1.0x."""
    b50_5x = project_100b_dedup_context_budget(
        effective_target_tokens=50_000_000_000,
        dedup_ratio_x=5.0,
        measured_bpe=0.406,
        ram_gate_gib=4.0,
    )
    assert b50_5x["canonical_equivalent_tokens"] == 10_000_000_000
    assert b50_5x["wave16c_base_ram_gib"] < 3.5
    assert b50_5x["passes_ram_gate"] is True
    assert b50_5x["total_resident_ram_gib"] < 4.0
    assert b50_5x["ram_compression_vs_fp16_x"] > 200_000.0
    assert b50_5x["nvme_savings_x"] > 4.5

    b100_10x = project_100b_dedup_context_budget(
        effective_target_tokens=MAX_EFFECTIVE_CONTEXT_TOKENS_100B,
        dedup_ratio_x=10.0,
        measured_bpe=0.406,
        ram_gate_gib=4.0,
    )
    assert b100_10x["canonical_equivalent_tokens"] == 10_000_000_000
    assert b100_10x["passes_ram_gate"] is True
    assert b100_10x["total_resident_ram_gib"] < 4.0
    assert b100_10x["fp16_effective_kv_pib"] > 1.8
    assert b100_10x["ram_compression_vs_fp16_x"] > 450_000.0
    assert b100_10x["nvme_savings_x"] > 8.5

    # Honest negative control: 1.0x dedup (unique i.i.d. random pages) MUST exceed 4.0 GiB gate!
    for eff_tok in (50_000_000_000, 100_000_000_000):
        b_neg = project_100b_dedup_context_budget(
            effective_target_tokens=eff_tok,
            dedup_ratio_x=1.0,
            measured_bpe=0.406,
            ram_gate_gib=4.0,
        )
        assert b_neg["passes_ram_gate"] is False
        assert b_neg["total_resident_ram_gib"] > 8.0

    # Fail-closed validation of invalid budget inputs
    for kwargs in (
        {"effective_target_tokens": 0},
        {"dedup_ratio_x": 0.0},
        {"dedup_ratio_x": float("nan")},
        {"measured_bpe": -0.5},
        {"ram_gate_gib": 0.0},
    ):
        with pytest.raises(ValueError):
            project_100b_dedup_context_budget(**kwargs)


def test_fail_closed_negative_control_iid_random_and_forced_hash_collisions() -> None:
    """Unique i.i.d. random pages honestly get ~1.0x dedup with 0 false links, even under forced collisions."""
    iid_pages = generate_iid_unique_kv_workload(
        num_pages=24,
        num_kv_heads=2,
        head_dim=128,
        page_tokens=DEFAULT_PAGE_TOKENS,
        seed=2040,
    )

    # Part A: Standard E8-SimHash LSH store
    store = E8SimHashDAGKVStore(DAGKVConfig(page_tokens=DEFAULT_PAGE_TOKENS))
    for item in iid_pages:
        res = store.put_page(item["k"], item["v"])
        assert res.kind == "canonical"
        k_hat, v_hat = store.reconstruct(res.page_ref_id)
        assert _cosine_sim(k_hat, item["k"]) >= 0.995
        assert _cosine_sim(v_hat, item["v"]) >= 0.995
        assert _joint_cosine(k_hat, v_hat, item["k"], item["v"]) >= 0.995

    st = store.stats()
    assert st["canonical_pages"] == 24
    assert st["exact_dup_pages"] == 0
    assert st["near_dup_pages"] == 0
    assert 0.99 <= st["dedup_ratio_x"] <= 1.01
    assert st["min_reconstructed_cosine"] >= 0.995

    # Part B: Adversarial forced hash-collision test (hamming_tau=128 forces EVERY page through verifier!)
    adv_store = E8SimHashDAGKVStore(DAGKVConfig(page_tokens=DEFAULT_PAGE_TOKENS, hamming_tau=128))
    for item in iid_pages[:12]:
        res = adv_store.put_page(item["k"], item["v"])
        assert res.kind == "canonical"
        k_hat, v_hat = adv_store.reconstruct(res.page_ref_id)
        assert _joint_cosine(k_hat, v_hat, item["k"], item["v"]) >= 0.995

    adv_st = adv_store.stats()
    assert adv_st["canonical_pages"] == 12
    assert adv_st["exact_dup_pages"] == 0
    assert adv_st["near_dup_pages"] == 0
    assert adv_st["dedup_ratio_x"] == 1.0
    assert adv_st["false_collisions_rejected"] > 0


def test_fail_closed_nan_inf_and_corrupted_ref_rejection() -> None:
    """Reject NaN/Inf/magnitude-spike pages and corrupted/missing/cyclic/tampered DAG refs fail-closed."""
    _, k0, v0 = generate_correlated_kv_sequence(
        num_q_heads=16,
        num_kv_heads=2,
        seq_len=DEFAULT_PAGE_TOKENS,
        head_dim=128,
        num_q_tokens=2,
        seed=2050,
    )
    gen = torch.Generator(device="cpu").manual_seed(2051)
    k1 = k0.clone()
    v1 = v0.clone()
    k1[:, 16:20, :] += torch.randn((2, 4, 128), generator=gen) * float(k0[:, 6:, :].std().item())
    v1[:, 16:20, :] += torch.randn((2, 4, 128), generator=gen) * float(v0[:, 6:, :].std().item())

    store = E8SimHashDAGKVStore(DAGKVConfig(page_tokens=DEFAULT_PAGE_TOKENS))
    r0 = store.put_page(k0, v0)
    r1 = store.put_page(k1, v1)
    r2 = store.put_page(k0.clone(), v0.clone())
    assert r0.kind == "canonical" and r1.kind == "near_dup" and r2.kind == "exact_dup"
    assert store.verify_ref_integrity(r0.page_ref_id) is True
    assert store.verify_ref_integrity(r1.page_ref_id) is True
    assert store.verify_ref_integrity(r2.page_ref_id) is True

    # 1. NaN, +Inf, -Inf, and magnitude spike rejected with zero store state mutation!
    pages_before = store.stats()["total_pages"]
    for bad_val in (float("nan"), float("inf"), float("-inf"), 1e9):
        k_bad = k0.clone()
        k_bad[0, 3, 7] = bad_val
        with pytest.raises(NonFiniteKVPageError):
            e8_simhash_kv_page(k_bad, v0)
        with pytest.raises(NonFiniteKVPageError):
            store.put_page(k_bad, v0)

        v_bad = v0.clone()
        v_bad[1, 5, 2] = bad_val
        with pytest.raises(NonFiniteKVPageError):
            store.put_page(k0, v_bad)

    assert store.stats()["total_pages"] == pages_before

    # 2. Invalid / missing / out-of-range page_ref_id -> CorruptedDAGRefError
    for bad_ref in (0, -1, 0xDEADBEEF12345678, 1 << 64, True, "bad_ref"):
        with pytest.raises(CorruptedDAGRefError):
            store.reconstruct(bad_ref)  # type: ignore[arg-type]
        with pytest.raises(CorruptedDAGRefError):
            store.get_node_info(bad_ref)  # type: ignore[arg-type]

    # 3. 1-byte tamper in canonical payload blob -> rejected EVEN WHEN cached in warm LRU!
    node0 = store._nodes[r0.page_ref_id]
    assert node0.canonical_pkg is not None
    orig_k_blob = node0.canonical_pkg.k_blob
    tampered_k = bytearray(orig_k_blob)
    tampered_k[len(tampered_k) // 2] ^= 0xFF
    node0.canonical_pkg.k_blob = bytes(tampered_k)
    with pytest.raises(CorruptedDAGRefError):
        store.reconstruct(r0.page_ref_id)
    with pytest.raises(CorruptedDAGRefError):
        store.reconstruct(r2.page_ref_id)  # exact dup pointing to tampered canonical also fails closed!
    with pytest.raises(CorruptedDAGRefError):
        store.verify_ref_integrity(r1.page_ref_id)
    node0.canonical_pkg.k_blob = orig_k_blob  # restore

    # 4. 1-byte tamper in sparse E8 delta codes -> rejected fail-closed!
    node1 = store._nodes[r1.page_ref_id]
    assert node1.delta_k is not None and len(node1.delta_k.codes_u8) > 0
    orig_delta_k = node1.delta_k
    tampered_codes = bytearray(orig_delta_k.codes_u8)
    tampered_codes[0] ^= 0xAA
    object.__setattr__(orig_delta_k, "codes_u8", bytes(tampered_codes))
    with pytest.raises(CorruptedDAGRefError):
        store.reconstruct(r1.page_ref_id)
    object.__setattr__(orig_delta_k, "codes_u8", bytes([tampered_codes[0] ^ 0xAA]) + bytes(tampered_codes[1:]))

    # 5. Tampered parent pointer metadata -> caught by node record CRC32
    orig_par = node1.parent_ref_id
    node1.parent_ref_id = 0x123456789ABCDEF0
    with pytest.raises(CorruptedDAGRefError):
        store.reconstruct(r1.page_ref_id)

    # 6. Forged self-cycle EVEN WITH recomputed record CRC32 -> caught by cycle detector!
    orig_crc = node1.record_crc32
    node1.parent_ref_id = r1.page_ref_id
    node1.record_crc32 = _compute_node_record_crc32(
        node1.page_ref_id,
        node1.kind,
        node1.parent_ref_id,
        node1.dag_depth,
        node1.fingerprint.digest_bytes,
        node1.orig_shape,
        node1.pointer_bytes,
        node1.payload_bytes,
    )
    with pytest.raises(CorruptedDAGRefError, match="Cycle detected"):
        store.reconstruct(r1.page_ref_id)

    # Restore node1 and confirm clean recovery
    node1.parent_ref_id = orig_par
    node1.record_crc32 = orig_crc
    assert store.verify_ref_integrity(r1.page_ref_id) is True


def test_end_to_end_benchmark_passes_all_gates() -> None:
    """Falsifiable end-to-end Wave 20C benchmark must pass all gates and serialize cleanly to JSON."""
    rep = benchmark_e8_simhash_dag_dedup(num_kv_heads=2, head_dim=128, page_tokens=DEFAULT_PAGE_TOKENS, seed=2026)
    encoded = json.dumps(rep)
    assert len(encoded) > 100
    assert rep["version"] == VERSION
    assert rep["all_gates_passed"] is True
    assert rep["workload_stats"]["dedup_ratio_x"] >= 5.0
    assert rep["exact_dup_min_fidelity_cosine"] == 1.0
    assert rep["exact_dup_stored_bytes_each"] == 8
    assert rep["near_dup_min_cosine"] >= 0.995
    assert rep["all_pages_min_cosine"] >= 0.995
    assert rep["budget_50b_measured_passes_4gib"] is True
    assert rep["budget_50b_measured_ram_gib"] < 4.0
    assert rep["budget_100b_10x_passes_4gib"] is True
    assert rep["budget_100b_10x_ram_gib"] < 4.0
    assert rep["iid_negative_control_stats"]["exact_dup_pages"] == 0
    assert rep["iid_negative_control_stats"]["near_dup_pages"] == 0
    assert 0.98 <= rep["iid_negative_control_stats"]["dedup_ratio_x"] <= 1.05
    assert rep["iid_negative_control_min_cosine"] >= 0.995
    assert rep["iid_50b_honest_fails_4gib"] is True
    assert math.isfinite(rep["elapsed_ms"])
