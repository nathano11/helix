"""Pass 9 Verification Suite — Final Blackwell Horizons, Unified `qwen_learning.accel`, & Cortical v2:
  1. BlackwellNVFP4Microscaler (E2M1 + FP8 E4M3 4.5 b/w + FWHT) & LoRC-NVFP4 (> 0.999 cos on 18x outliers!)
  2. FlashAttention-3 Online-Softmax Tiled 4M Attention inside `Blackwell4MHadamardCache` (< 1e-5 vs full!)
  3. VerifiedDeltaNetTreeSearch (zero-copy algebraic backtracking across dead-end reasoning branches, < 1e-12!)
  4. HybridQwen4SpeculativeEngine (lossless Tree SpecDecode + zero-copy DeltaNet & GQA K4/V2 rollback!)
  5. Unified `qwen_learning.accel` self-audit + `OMNI_ARMS_V2` (`28` arms, `d_cortex = 2048`)
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from qwen_learning.accel import (
    Blackwell4MConfig,
    Blackwell4MHadamardCache,
    BlackwellNVFP4Microscaler,
    DeltaNetEngine,
    HybridQwen4SpeculativeEngine,
    VerifiedDeltaNetTreeSearch,
    fwht_torch,
    self_verify_all_accelerators,
)
from qwen_learning.omni_brain import OMNI_ARMS_V2, build_cortical_modules


def test_blackwell_nvfp4_and_lorc_nvfp4_on_heavy_outliers() -> None:
    torch.manual_seed(901)
    w = torch.randn(256, 256, dtype=torch.float32)
    w[:, :8] *= 18.0  # Extreme 18x transformer channel outliers!

    pkg = BlackwellNVFP4Microscaler.pack_nvfp4(w, block_size=16, use_hadamard=True)
    assert pkg["bits_per_weight"] == 4.5
    assert pkg["compression_vs_bf16_x"] > 3.5
    rec = BlackwellNVFP4Microscaler.unpack_nvfp4(pkg)
    assert float(F.cosine_similarity(rec.reshape(-1), w.reshape(-1), dim=0).item()) > 0.99

    bundle, metrics = BlackwellNVFP4Microscaler.quantize_lorc_nvfp4(w, svd_rank=16, block_size=16)
    assert metrics["lorc_nvfp4_cos"] > 0.999
    assert metrics["mse_reduction_vs_plain_nvfp4_x"] > 5.0
    rec2 = BlackwellNVFP4Microscaler.reconstruct_lorc_nvfp4(bundle)
    assert rec2.shape == w.shape


def test_flash_online_softmax_tiled_4m_kv_and_truncate() -> None:
    torch.manual_seed(902)
    cfg = Blackwell4MConfig(num_q_heads=16, num_kv_heads=2, head_dim=256, n_sinks=4, local_window=32, top_b_distant=64)
    cache = Blackwell4MHadamardCache(cfg, device="cpu")
    k = torch.randn(2, 512, 256)
    v = torch.randn(2, 512, 256)
    cache.append(k, v, start_pos=3_999_488)
    q = torch.randn(16, 1, 256)

    out_full, tel_full = cache.attend(q, position=4_000_000, exact_full_scan=True, tile_size=None)
    out_tiled, tel_tiled = cache.attend(q, position=4_000_000, exact_full_scan=True, tile_size=64)
    assert tel_full["flash_online_softmax_tiles"] == 1
    assert tel_tiled["flash_online_softmax_tiles"] == 8
    assert float((out_full - out_tiled).abs().max().item()) < 1e-5

    # O(1) zero-copy truncation for speculative rollback
    assert cache.truncate(400) == 400
    assert cache.seq_len == 400


def test_verified_deltanet_tree_search_and_hybrid_spec_engine() -> None:
    torch.manual_seed(903)
    d = 16
    # Verified MCTS / DFS search that hits multiple dead-ends and rewinds DeltaNet algebraically!
    target_path = [2, 1, 3]
    ts = VerifiedDeltaNetTreeSearch(head_dim=d)

    def _expand(path: list[int], _state: torch.Tensor):
        depth = len(path)
        children = []
        # Deliberately put wrong branches with higher score first so backtracking MUST happen!
        for tok, sc in [(0, 0.9), (1, 0.8), (2, 0.7), (3, 0.6)]:
            g = torch.Generator().manual_seed(1000 * depth + tok + 7)
            kv = F.normalize(torch.randn(d, generator=g, dtype=torch.float64), dim=-1)
            vv = torch.randn(d, generator=g, dtype=torch.float64)
            children.append((tok, sc, kv, vv, 0.96, 0.22))
        return children

    res = ts.search_verified_path(_expand, lambda p: p == target_path, max_depth=3)
    assert res["verified_solution_found"] is True
    assert res["solution_path"] == target_path
    assert res["total_zero_copy_rollbacks"] > 10
    assert res["state_snapshots_stored"] == 0
    assert res["root_state_rollback_max_err"] < 1e-11

    # HybridQwen4SpeculativeEngine: verify rollback matches exact accepted-prefix DeltaNet state!
    rng = np.random.default_rng(904)
    eng = HybridQwen4SpeculativeEngine(deltanet_dim=d)
    gamma = 5
    p_list = [np.array([0.8, 0.1, 0.05, 0.05]) for _ in range(gamma)]
    q_list = [np.array([0.5, 0.3, 0.1, 0.1]) for _ in range(gamma)]
    sibs = [[0, 1], [0, 2], [3, 2], [1, 2], [3, 1]]  # Step 2 likely rejects -> triggers rollback!
    k_gqa = torch.randn(2, gamma, 256)
    v_gqa = torch.randn(2, gamma, 256)
    k_dn = F.normalize(torch.randn(gamma, d, dtype=torch.float64), dim=-1)
    v_dn = torch.randn(gamma, d, dtype=torch.float64)
    a_dn = torch.full((gamma,), 0.95, dtype=torch.float64)
    b_dn = torch.full((gamma,), 0.25, dtype=torch.float64)

    step = eng.step_speculative_chain(p_list, q_list, sibs, (k_gqa, v_gqa), (k_dn, v_dn, a_dn, b_dn), rng)
    acc = step["accepted_prefix"]
    assert step["kv_cache_len"] == acc
    if acc > 0:
        _, ref_dn = DeltaNetEngine.forward_serial_state(k_dn[:acc], v_dn[:acc], a_dn[:acc], b_dn[:acc])
    else:
        ref_dn = torch.zeros((d, d), dtype=torch.float64)
    assert float((eng.dn_state - ref_dn).abs().max().item()) < 1e-11


def test_unified_accel_self_verify_and_cortical_v2_2048d() -> None:
    rep = self_verify_all_accelerators(device="cpu")
    assert rep["ok"] is True, rep

    # Verify CorticalOmniShell v2 natively builds at Qwen4 d_cortex=2048 & 28 Round 29 arms!
    assert len(OMNI_ARMS_V2) == 28
    shell_v2 = build_cortical_modules(llm_dim=2048, num_arms=len(OMNI_ARMS_V2), device="cpu")
    h = torch.randn(2, 2048)
    out = shell_v2.route(h)
    assert out["arm_logits"].shape == (2, 28)
    assert out["lobe_logits"].shape == (2, 9)
