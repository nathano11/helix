"""Comprehensive tests for Wave 14C: Online Test-Time `Spin(8)` Sleep Consolidation."""
from __future__ import annotations

import subprocess
import sys

import pytest
import torch
import torch.nn.functional as F

from qwen_learning.online_test_time_e8_consolidator import (
    VERSION,
    ConsolidationConfig,
    OnlineTestTimeE8Consolidator,
    apply_block_rotors,
    benchmark_online_tta_consolidation,
    cayley_transform_spin8,
    inverse_cayley_spin8,
    pack_skew_symmetric_8x8,
    unpack_skew_symmetric_8x8,
    verify_spin8_orthogonality,
)


def test_lazy_torch_import_on_module_load() -> None:
    """Importing online_test_time_e8_consolidator must NOT eagerly import torch."""
    code = (
        "import sys; "
        "import qwen_learning.online_test_time_e8_consolidator as mod; "
        "assert 'torch' not in sys.modules, 'torch was eagerly imported!'; "
        "assert mod.VERSION.startswith('online-test-time-e8-consolidator')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Lazy import check failed: stdout={proc.stdout!r}, stderr={proc.stderr!r}"


def test_spin8_cayley_orthogonality_and_exact_inverse() -> None:
    """Verify Q = (I - A)(I + A)^{-1} satisfies ||Q^T Q - I|| < 1e-5, ||Q||_2 = 1, and Cayley(-A)Cayley(A) = I."""
    gen = torch.Generator(device="cpu").manual_seed(1401)
    raw = torch.randn((16, 8, 8), generator=gen, dtype=torch.float32) * 0.75
    skew = 0.5 * (raw - raw.transpose(-2, -1))

    tri = pack_skew_symmetric_8x8(skew)
    assert tri.shape == (16, 28)
    skew_rt = unpack_skew_symmetric_8x8(tri)
    assert float((skew_rt - skew).abs().max().item()) < 1e-6
    assert float((skew_rt + skew_rt.transpose(-2, -1)).abs().max().item()) == 0.0

    q = cayley_transform_spin8(skew_rt)
    orth = verify_spin8_orthogonality(q, atol=1e-5)
    assert orth["is_orthogonal"] is True
    assert orth["max_orthogonality_error"] < 1e-5
    assert orth["max_spectral_norm_error"] < 1e-5
    assert orth["min_det"] > 0.9999

    # Exact algebraic inverse: Cayley(-A) @ Cayley(A) == I
    q_inv = cayley_transform_spin8(-skew_rt)
    eye = torch.eye(8, dtype=torch.float32).unsqueeze(0).expand_as(q)
    prod_err = float(torch.linalg.matrix_norm(torch.matmul(q_inv, q) - eye, ord="fro").max().item())
    assert prod_err < 1e-5

    # Inverse Cayley recovers A
    a_rec = inverse_cayley_spin8(q)
    assert float((a_rec - skew_rt).abs().max().item()) < 1e-5

    # Block rotor preserves exact Euclidean norm
    x = torch.randn((10, 16 * 8), generator=gen, dtype=torch.float32)
    y = apply_block_rotors(x, q)
    norm_diff = float((torch.linalg.vector_norm(y, dim=-1) - torch.linalg.vector_norm(x, dim=-1)).abs().max().item())
    assert norm_diff < 1e-5


def test_salience_tracking_separates_hot_sharp_from_cold_flat_blocks() -> None:
    """High-frequency, low-entropy KV blocks cross threshold while cold/flat blocks stay un-evicted."""
    cfg = ConsolidationConfig(d_model=64, consolidation_threshold=0.55)
    consolidator = OnlineTestTimeE8Consolidator(cfg)
    gen = torch.Generator(device="cpu").manual_seed(1402)

    k_hot = torch.randn((8, 64), generator=gen)
    v_hot = torch.randn((8, 64), generator=gen)
    k_cold = torch.randn((8, 64), generator=gen)
    v_cold = torch.randn((8, 64), generator=gen)

    consolidator.ingest_kv_block("hot-block", k_hot, v_hot, session_id="s1")
    consolidator.ingest_kv_block("cold-block", k_cold, v_cold, session_id="s1")

    sharp = torch.tensor([0.93, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01], dtype=torch.float32)
    for _ in range(4):
        s_hot = consolidator.record_kv_access("hot-block", sharp)

    flat = torch.full((8,), 0.02, dtype=torch.float32)
    s_cold = consolidator.record_kv_access("cold-block", flat)

    assert s_hot >= cfg.consolidation_threshold
    assert s_cold < cfg.consolidation_threshold
    eligible = consolidator.eligible_blocks_for_consolidation(session_id="s1")
    assert eligible == ["hot-block"]


def test_eviction_recall_and_anchor_retention_multi_wave() -> None:
    """Verify >= 50% KV eviction, >= 98% post-eviction recall across sequential waves, and < 0.5% anchor forgetting."""
    d_model = 128
    gen = torch.Generator(device="cpu").manual_seed(1403)
    q_frame, _ = torch.linalg.qr(torch.randn((d_model, d_model), generator=gen))
    w_base, _ = torch.linalg.qr(torch.randn((d_model, d_model), generator=gen))

    anchor_k = q_frame[:, :24].t().contiguous()
    anchor_v = F.linear(anchor_k, w_base)

    cfg = ConsolidationConfig(d_model=d_model, consolidation_threshold=0.55)
    consolidator = OnlineTestTimeE8Consolidator(cfg, base_weight=w_base)
    consolidator.register_anchors(anchor_k, anchor_v)

    # Wave 1: 4 salient blocks (24 tokens) + Wave 2: 4 salient blocks (24 tokens) + 4 cold blocks (24 tokens)
    wave1_k, wave1_v = [], []
    wave2_k, wave2_v = [], []
    cursor = 24
    sharp = torch.tensor([0.95, 0.01, 0.01, 0.01, 0.01, 0.01], dtype=torch.float32)

    for b in range(4):
        k = q_frame[:, cursor : cursor + 6].t().contiguous()
        cursor += 6
        v = F.normalize(torch.randn((6, d_model), generator=gen), dim=-1) * 1.4
        consolidator.ingest_kv_block(f"w1-{b}", k, v, session_id="wave-1")
        for _ in range(4):
            consolidator.record_kv_access(f"w1-{b}", sharp)
        wave1_k.append(k)
        wave1_v.append(v)

    res1 = consolidator.consolidate_blocks(session_id="wave-1", evict_on_commit=True)
    assert res1.accepted is True
    assert res1.evicted_blocks == 4

    for b in range(4):
        k = q_frame[:, cursor : cursor + 6].t().contiguous()
        cursor += 6
        v = F.normalize(torch.randn((6, d_model), generator=gen), dim=-1) * 1.4
        consolidator.ingest_kv_block(f"w2-{b}", k, v, session_id="wave-2")
        for _ in range(4):
            consolidator.record_kv_access(f"w2-{b}", sharp)
        wave2_k.append(k)
        wave2_v.append(v)

    for b in range(4):
        k = F.normalize(torch.randn((6, d_model), generator=gen), dim=-1)
        v = F.normalize(torch.randn((6, d_model), generator=gen), dim=-1)
        consolidator.ingest_kv_block(f"cold-{b}", k, v, session_id="wave-2")
        consolidator.record_kv_access(f"cold-{b}", torch.full((6,), 0.02))

    res2 = consolidator.consolidate_blocks(session_id="wave-2", evict_on_commit=True)
    assert res2.accepted is True
    assert res2.evicted_blocks == 4

    # 8/12 blocks = 66.7% KV RAM evicted
    assert consolidator.kv_eviction_ratio >= 0.50
    orth = verify_spin8_orthogonality(consolidator.q_blocks, atol=1e-5)
    assert orth["is_orthogonal"] is True

    # Both Wave 1 and Wave 2 evicted facts retain >= 98% associative recall (covariant transport works!)
    all_k = torch.cat(wave1_k + wave2_k, dim=0)
    all_v = torch.cat(wave1_v + wave2_v, dim=0)
    pred_v = consolidator.forward(all_k)
    sim = F.normalize(pred_v, dim=-1) @ F.normalize(all_v, dim=-1).t()
    acc = float((sim.argmax(dim=-1) == torch.arange(all_v.shape[0])).float().mean().item())
    assert acc >= 0.98

    # Anchor forgetting < 0.5% (orthogonal_retention >= 0.995)
    anc_pred = consolidator.forward(anchor_k)
    anc_drift = float(
        (torch.linalg.vector_norm(anc_pred - anchor_v) / torch.linalg.vector_norm(anchor_v)).item()
    )
    assert anc_drift < 0.005
    assert (1.0 - anc_drift) >= 0.995


def test_bit_exact_zero_drift_poison_and_session_rollback() -> None:
    """Rolling back a poisoned session restores exact 0.0 bit drift via snapshot and session_id."""
    d_model = 64
    gen = torch.Generator(device="cpu").manual_seed(1404)
    q_frame, _ = torch.linalg.qr(torch.randn((d_model, d_model), generator=gen))
    cfg = ConsolidationConfig(d_model=d_model)
    consolidator = OnlineTestTimeE8Consolidator(cfg)
    consolidator.register_anchors(q_frame[:, :8].t().contiguous())

    # Clean commit
    k_clean = q_frame[:, 8:16].t().contiguous()
    v_clean = torch.randn((8, d_model), generator=gen)
    consolidator.ingest_kv_block("clean-0", k_clean, v_clean, session_id="clean")
    res_clean = consolidator.consolidate_blocks(["clean-0"], session_id="clean")
    assert res_clean.accepted

    snap = consolidator.snapshot("after-clean")
    skew_ref = consolidator.skew_tri.detach().clone()
    m_ref = consolidator.m_assoc.detach().clone()
    p_ref = consolidator.p_inv.detach().clone()
    sha_ref = consolidator.state_sha256()

    # Poisoned session commit
    k_poison = q_frame[:, 16:24].t().contiguous()
    v_poison = torch.randn((8, d_model), generator=gen) * 5.0
    consolidator.ingest_kv_block("poison-0", k_poison, v_poison, session_id="poison")
    res_poison = consolidator.consolidate_blocks(["poison-0"], session_id="poison")
    assert res_poison.accepted
    assert consolidator.state_sha256() != sha_ref

    # Rollback by session_id
    rb1 = consolidator.rollback(session_id="poison")
    assert rb1["bit_exact"] is True
    assert rb1["rolled_back_commits"] == 1
    assert consolidator.state_sha256() == sha_ref
    assert float((consolidator.skew_tri - skew_ref).abs().max().item()) == 0.0
    assert float((consolidator.m_assoc - m_ref).abs().max().item()) == 0.0
    assert float((consolidator.p_inv - p_ref).abs().max().item()) == 0.0

    # Re-apply poison and rollback via named snapshot
    res_poison2 = consolidator.consolidate_blocks(["poison-0"], session_id="poison")
    assert res_poison2.accepted
    rb2 = consolidator.rollback(snapshot=snap)
    assert rb2["bit_exact"] is True
    assert consolidator.state_sha256() == sha_ref
    assert float((consolidator.skew_tri - skew_ref).abs().max().item()) == 0.0
    assert float((consolidator.m_assoc - m_ref).abs().max().item()) == 0.0


def test_fail_closed_negative_controls_never_mutate_live_weights() -> None:
    """NaN/Inf tensors, corrupted gradients, norm spikes, and anchor collisions must fail closed."""
    d_model = 64
    gen = torch.Generator(device="cpu").manual_seed(1405)
    q_frame, _ = torch.linalg.qr(torch.randn((d_model, d_model), generator=gen))
    cfg = ConsolidationConfig(d_model=d_model, max_input_abs=100.0, max_grad_norm=50.0, max_skew_norm=2.0)
    consolidator = OnlineTestTimeE8Consolidator(cfg)
    anchor_k = q_frame[:, :16].t().contiguous()
    consolidator.register_anchors(anchor_k)

    sha_initial = consolidator.state_sha256()
    k_ok = q_frame[:, 16:20].t().contiguous()
    v_ok = torch.randn((4, d_model), generator=gen)

    # 1. NaN values
    v_nan = v_ok.clone()
    v_nan[0, 0] = float("nan")
    consolidator.ingest_kv_block("bad-nan-v", k_ok, v_nan)
    r1 = consolidator.consolidate_blocks(["bad-nan-v"])
    assert not r1.accepted
    assert consolidator.state_sha256() == sha_initial
    assert not consolidator.kv_blocks["bad-nan-v"].evicted

    # 2. Inf keys
    k_inf = k_ok.clone()
    k_inf[1, 3] = float("inf")
    consolidator.ingest_kv_block("bad-inf-k", k_inf, v_ok)
    r2 = consolidator.consolidate_blocks(["bad-inf-k"])
    assert not r2.accepted
    assert consolidator.state_sha256() == sha_initial

    # 3. Norm-violating value spike
    v_spike = torch.full((4, d_model), 500.0, dtype=torch.float32)
    consolidator.ingest_kv_block("bad-spike", k_ok, v_spike)
    r3 = consolidator.consolidate_blocks(["bad-spike"])
    assert not r3.accepted
    assert consolidator.state_sha256() == sha_initial

    # 4. NaN external gradient
    consolidator.ingest_kv_block("bad-grad-nan", k_ok, v_ok)
    grad_nan = torch.zeros((cfg.n_spin8_blocks, 8, 8), dtype=torch.float32)
    grad_nan[0, 1, 2] = float("nan")
    r4 = consolidator.consolidate_blocks(["bad-grad-nan"], external_grad=grad_nan)
    assert not r4.accepted
    assert consolidator.state_sha256() == sha_initial

    # 5. Norm-violating external gradient
    grad_huge = torch.full((cfg.n_spin8_blocks, 8, 8), 100.0, dtype=torch.float32)
    r5 = consolidator.consolidate_blocks(["bad-grad-nan"], external_grad=grad_huge)
    assert not r5.accepted
    assert consolidator.state_sha256() == sha_initial

    # 6. Anchor-subspace collision poison (keys strictly inside anchor subspace)
    consolidator.ingest_kv_block("bad-anchor-collision", anchor_k[:4], v_ok)
    r6 = consolidator.consolidate_blocks(["bad-anchor-collision"])
    assert not r6.accepted
    assert consolidator.state_sha256() == sha_initial


def test_integration_with_billion_token_kv_pyramid_and_live_spin8() -> None:
    """Verify clean integration with Wave 11C BillionTokenKVPyramid and Wave 6 #4 LiveSpin8PlasticLayer."""
    from qwen_learning.billion_token_kv_pyramid import BillionTokenKVConfig, BillionTokenKVPyramid
    from qwen_learning.live_spin8_plasticity import LiveSpin8PlasticLayer

    d_model = 32
    gen = torch.Generator(device="cpu").manual_seed(1406)

    # Wave 11C KV Pyramid hot window ingestion
    pyr_cfg = BillionTokenKVConfig(
        num_q_heads=4,
        num_kv_heads=2,
        head_dim=d_model,
        full_attn_layers=1,
        l3_l2_ratio=2,
        l2_block_size=8,
        l1_block_size=4,
        l0_hot_window_tokens=16,
        n_sinks=2,
    )
    with BillionTokenKVPyramid(pyr_cfg) as pyramid:
        k_seq = torch.randn((2, 16, d_model), generator=gen)
        v_seq = torch.randn((2, 16, d_model), generator=gen)
        pyramid.append_tokens(k_seq, v_seq)

        consolidator = OnlineTestTimeE8Consolidator(ConsolidationConfig(d_model=d_model))
        blk = consolidator.ingest_from_kv_pyramid_hot_window(pyramid, evict_warm_caches_after=True)
        assert blk.num_tokens > 0
        assert blk.d_model == d_model

    # Wave 6 #4 LiveSpin8PlasticLayer anchor basis sync
    w_dense = torch.randn((d_model, d_model), generator=gen) * 0.25
    live_layer = LiveSpin8PlasticLayer.from_dense_weight(w_dense, mode="e8_2bit", use_hadamard=False)
    anc_x = torch.randn((6, d_model), generator=gen)
    live_layer.register_anchors(anc_x)

    consolidator2 = OnlineTestTimeE8Consolidator(ConsolidationConfig(d_model=d_model))
    sync_info = consolidator2.sync_anchor_basis_from_live_spin8(live_layer)
    assert sync_info["anchor_subspace_rank"] == int(live_layer.anchor_basis.shape[1])
    assert sync_info["anchor_subspace_rank"] > 0


def test_benchmark_online_tta_consolidation_passes_all_gates() -> None:
    """End-to-end falsifiable benchmark must pass all Wave 14C acceptance gates."""
    report = benchmark_online_tta_consolidation(seed=2026)
    assert report["version"] == VERSION
    assert report["all_gates_passed"] is True
    assert report["evicted_confirmed"] is True
    assert report["kv_eviction_ratio"] >= 0.50
    assert report["associative_recall_accuracy"] >= 0.98
    assert report["anchor_forgetting"] < 0.005
    assert report["orthogonal_retention"] >= 0.995
    assert report["cayley_is_orthogonal"] is True
    assert report["cayley_orthogonality_error"] < 1e-5
    assert report["cayley_spectral_norm_error"] < 1e-5
    assert report["rollback_bit_exact"] is True
    assert report["rollback_max_abs_error"] == 0.0
    assert report["negative_controls_passed"] is True
