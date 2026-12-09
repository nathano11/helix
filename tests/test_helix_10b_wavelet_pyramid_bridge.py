"""Wave 16C tests: Unified 10-Billion-Token Lifelong Memory Engine (`HelixTenBillionMemoryEngine`).

Runs strictly on CPU (`CUDA_VISIBLE_DEVICES=""`) verifying:
  1. Zero eager `torch` import on module load and pure-Python `estimate_ten_billion_budget()`.
  2. Strict LF (`\\n`, zero `\\r`) endings and zero unregistered `HELIX_*` tokens.
  3. Exact `< 1.0 GiB` RAM @ `1B` tokens & `< 4.0 GiB` RAM @ `10B` tokens budget model
     (plus honest fail-closed rejection when b/elem is uncompressed).
  4. Lossless binary Wave 13A serialization & CRC32+SHA-256 checksummed NVMe stores
     (with fail-closed `CorruptedNVMePageError` on 1-byte disk corruption).
  5. Full end-to-end lifecycle: ingest -> Wave 13A cold compression -> `100%` cold needle
     retrieval across `L4 -> L3 -> L2 -> L1` -> Wave 14C `Spin(8)` sleep consolidation &
     `>= 50%` eviction -> `>= 98%` post-eviction recall (zero KV/NVMe) -> `< 0.5%` anchor
     forgetting -> bit-exact `0.0` rollback by `session_id` and `snapshot` -> auto-consolidation.
  6. Exact `serve_compressed_5090.py` (`--kv-tier 10b`) JSON-safe telemetry contract.
  7. Fail-closed negative controls (NaN/Inf ingest & query, norm spikes, corrupted gradients,
     and corrupted NVMe checksum during live retrieval).
  8. Falsifiable `benchmark_helix_10b_memory_engine` passing all gates for both `db4` and `haar`.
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
import torch.nn.functional as F

from qwen_learning.helix_10b_wavelet_pyramid_bridge import (
    COLD_PYRAMID_LEVELS,
    KV_ENGINE_NAME,
    KV_TIER_10B,
    MAX_CONTEXT_TOKENS_10B,
    VERSION,
    ChecksummedL2GroupNVMeStore,
    ChecksummedWaveletNVMeStore,
    CorruptedNVMePageError,
    HelixTenBillionConfig,
    HelixTenBillionMemoryEngine,
    _FRAME_HEADER_BYTES,
    benchmark_helix_10b_memory_engine,
    deserialize_packed_wavelet_kv,
    estimate_ten_billion_budget,
    serialize_packed_wavelet_kv,
)
from qwen_learning.online_test_time_e8_consolidator import verify_spin8_orthogonality
from qwen_learning.spectral_wavelet_kv_compressor import (
    SpectralWaveletKVCompressor,
    SpectralWaveletKVConfig,
    generate_correlated_kv_sequence,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_lazy_torch_import_and_pure_python_budget() -> None:
    """Importing the bridge and computing 10B budgets must NOT eagerly import torch."""
    code = (
        "import sys; "
        "import qwen_learning.helix_10b_wavelet_pyramid_bridge as mod; "
        "bud = mod.estimate_ten_billion_budget(target_tokens=10_000_000_000, measured_bpe=0.406); "
        "assert bud['passes_ram_gate'] is True; "
        "assert bud['total_resident_ram_gib'] < 4.0; "
        "assert 'torch' not in sys.modules, 'torch was eagerly imported!'; "
        "assert mod.VERSION.startswith('helix-10b-wavelet-pyramid-bridge')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Lazy import check failed: stdout={proc.stdout!r}, stderr={proc.stderr!r}"


def test_strict_lf_and_zero_unregistered_helix_tokens() -> None:
    """Both Wave 16C files must use strict LF (zero CR) and zero unregistered HELIX_* tokens."""
    from qwen_learning.settings import REGISTRY

    registered = {entry["env"] for entry in REGISTRY}
    pat = re.compile(r"HELIX_[A-Z0-9_]+")

    for rel in (
        "qwen_learning/helix_10b_wavelet_pyramid_bridge.py",
        "tests/test_helix_10b_wavelet_pyramid_bridge.py",
    ):
        raw = (REPO_ROOT / rel).read_bytes()
        assert b"\r" not in raw, f"CR byte found in {rel}"
        assert raw.endswith(b"\n"), f"Missing trailing LF in {rel}"

    bridge_text = (REPO_ROOT / "qwen_learning/helix_10b_wavelet_pyramid_bridge.py").read_text(encoding="utf-8")
    unregistered = sorted({tok for tok in pat.findall(bridge_text) if tok not in registered})
    assert unregistered == [], f"Unregistered tokens found in bridge: {unregistered}"


def test_ten_billion_and_one_billion_ram_budgets() -> None:
    """Verify < 1.0 GiB @ 1B tokens, < 4.0 GiB @ 10B tokens, and honest failure on uncompressed KV."""
    bud_1b = estimate_ten_billion_budget(
        target_tokens=1_000_000_000,
        measured_bpe=0.406,
        ram_gate_gib=1.0,
    )
    assert bud_1b["kv_tier"] == KV_TIER_10B
    assert bud_1b["kv_engine"] == KV_ENGINE_NAME
    assert bud_1b["max_context_tokens"] == MAX_CONTEXT_TOKENS_10B
    assert bud_1b["levels"] == COLD_PYRAMID_LEVELS
    assert bud_1b["passes_ram_gate"] is True
    assert bud_1b["total_resident_ram_gib"] < 1.0
    assert bud_1b["total_resident_ram_gib"] <= 0.85

    bud_10b = estimate_ten_billion_budget(
        target_tokens=10_000_000_000,
        measured_bpe=0.406,
        consolidation_eviction_ratio=0.60,
        ram_gate_gib=4.0,
    )
    assert bud_10b["passes_ram_gate"] is True
    assert bud_10b["total_resident_ram_gib"] < 4.0
    assert bud_10b["total_resident_ram_gib"] <= 3.55
    assert bud_10b["ram_compression_vs_fp16_x"] > 50_000.0
    assert bud_10b["nvme_post_consolidation_tib"] < bud_10b["nvme_total_tib"]

    # Honest negative control: uncompressed / white-noise b/elem exceeds 4.0 GiB gate!
    bud_bad = estimate_ten_billion_budget(
        target_tokens=10_000_000_000,
        measured_bpe=1.50,
        ram_gate_gib=4.0,
    )
    assert bud_bad["passes_ram_gate"] is False
    assert bud_bad["total_resident_ram_gib"] > 4.0


@pytest.mark.parametrize("wavelet", ["db4", "haar"])
def test_binary_wavelet_serialization_and_checksummed_nvme_stores(tmp_path: Path, wavelet: str) -> None:
    """Binary PackedSpectralWaveletKV serialization must be bit-exact and fail-closed on corruption."""
    _, k, v = generate_correlated_kv_sequence(
        num_q_heads=16,
        num_kv_heads=2,
        seq_len=64,
        head_dim=256,
        num_q_tokens=2,
        seed=1601,
    )
    wcfg = SpectralWaveletKVConfig(wavelet=wavelet, time_block=64, head_group=2, levels_t=5, levels_h=1)
    comp = SpectralWaveletKVCompressor(wcfg)
    pkg_k = comp.compress(k)
    pkg_v = comp.compress(v)

    k_rec_orig = comp.decompress(pkg_k)
    v_rec_orig = comp.decompress(pkg_v)

    blob_k = serialize_packed_wavelet_kv(pkg_k)
    pkg_k_rt = deserialize_packed_wavelet_kv(blob_k)
    k_rec_rt = comp.decompress(pkg_k_rt)
    assert float((k_rec_orig - k_rec_rt).abs().max().item()) == 0.0

    # ChecksummedWaveletNVMeStore write -> read -> verify -> 1-byte disk corruption rejected!
    cfg = HelixTenBillionConfig(num_q_heads=16, num_kv_heads=2, head_dim=256, wavelet=wavelet, l3_l2_ratio=2)
    l1_signs = torch.randint(0, 256, (2, cfg.l1_per_l2, 32), dtype=torch.uint8)
    with ChecksummedWaveletNVMeStore(cfg, path=tmp_path / f"wv_{wavelet}.nvme.bin") as wstore:
        entry = wstore.write_page(0, pkg_k, pkg_v, l1_signs)
        assert wstore.num_pages == 1
        assert wstore.verify_page_integrity(0) is True
        rk, rv, rs = wstore.read_page(0)
        assert torch.equal(rs, l1_signs)
        assert float((comp.decompress(rk) - k_rec_orig).abs().max().item()) == 0.0
        assert float((comp.decompress(rv) - v_rec_orig).abs().max().item()) == 0.0

        # Flip 1 byte inside the payload on disk -> CorruptedNVMePageError!
        corrupt_off = entry.offset + _FRAME_HEADER_BYTES + 8
        orig_b = wstore._pread_exact(corrupt_off, 1)
        wstore._pwrite_exact(corrupt_off, bytes([orig_b[0] ^ 0x5A]))
        with pytest.raises(CorruptedNVMePageError):
            wstore.read_page(0)
        with pytest.raises(CorruptedNVMePageError):
            wstore.verify_page_integrity(0)

    # ChecksummedL2GroupNVMeStore round-trip + corruption check
    with ChecksummedL2GroupNVMeStore(cfg, path=tmp_path / f"l2_{wavelet}.nvme.bin") as l2store:
        s_g = torch.randint(0, 256, (2, cfg.l3_l2_ratio, 32), dtype=torch.uint8)
        c_g = torch.randn((2, cfg.l3_l2_ratio, 256), dtype=torch.float16)
        l2store.write_group(0, s_g, c_g)
        rs_g, rc_g = l2store.read_group(0)
        assert torch.equal(rs_g, s_g)
        assert torch.equal(rc_g, c_g)

        off, _, _, _ = l2store._directory[0]
        b0 = l2store._pread_exact(off + _FRAME_HEADER_BYTES, 1)
        l2store._pwrite_exact(off + _FRAME_HEADER_BYTES, bytes([b0[0] ^ 0xFF]))
        with pytest.raises(CorruptedNVMePageError):
            l2store.read_group(0)


def test_end_to_end_ingest_cold_retrieval_consolidation_auto_and_dual_rollback(tmp_path: Path) -> None:
    """Verify full lifecycle: ingest -> cold retrieval -> Spin(8) consolidation -> 0.0 session & snapshot rollback."""
    gen = torch.Generator(device="cpu").manual_seed(1602)
    h_q, h_kv, d = 16, 2, 128
    gqa = h_q // h_kv
    page_sz = 64
    n_cold = 12
    n_total = (n_cold + 2) * page_sz

    q_frames = [torch.linalg.qr(torch.randn((d, d), generator=gen))[0] for _ in range(h_kv)]
    w_bases = [torch.linalg.qr(torch.randn((d, d), generator=gen))[0] for _ in range(h_kv)]
    n_anc = 16
    anc_k = torch.stack([qf[:, :n_anc].t().contiguous() for qf in q_frames], dim=0)
    anc_v = torch.stack([F.linear(anc_k[i], w_bases[i]) for i in range(h_kv)], dim=0)

    _, k_bg, v_bg = generate_correlated_kv_sequence(
        num_q_heads=h_q, num_kv_heads=h_kv, seq_len=n_total, head_dim=d, num_q_tokens=2, seed=1603
    )
    k_all = (k_bg * 0.35).clone()
    v_all = (v_bg * 0.35).clone()

    # Plant 8 needles across 8 cold pages (8/12 = 66.7% of cold pages)
    needle_pages = [0, 1, 3, 4, 6, 7, 9, 10]
    bg_pages = [2, 5, 8, 11]
    scale = 3.0 * math.sqrt(float(d))
    needle_pos: dict[int, int] = {}
    needle_k: dict[int, torch.Tensor] = {}
    needle_v: dict[int, torch.Tensor] = {}
    cur = n_anc
    for idx, pid in enumerate(needle_pages):
        g_pos = pid * page_sz + (10 + idx * 5)
        nk = torch.stack([qf[:, cur] * scale for qf in q_frames], dim=0)
        nv = torch.stack([F.normalize(torch.randn((d,), generator=gen), dim=-1) * scale for _ in range(h_kv)], dim=0)
        cur += 1
        k_all[:, g_pos, :] = nk
        v_all[:, g_pos, :] = nv
        needle_pos[pid] = g_pos
        needle_k[pid] = nk
        needle_v[pid] = nv

    cfg = HelixTenBillionConfig(
        num_q_heads=h_q,
        num_kv_heads=h_kv,
        head_dim=d,
        l0_hot_window_tokens=128,
        wavelet="haar",
        l2_block_size=page_sz,
        l1_block_size=4,
        l3_l2_ratio=2,
        l4_l3_ratio=2,
        l2_warm_max_groups=2,
        l1_warm_max_blocks=4,
        top_m_l4=4,
        top_m_l3=4,
        top_m_l2=4,
        top_m_l1=4,
        top_b_distant=16,
        auto_consolidate=True,
        auto_consolidate_interval=8,
    )

    with HelixTenBillionMemoryEngine(cfg, nvme_dir=tmp_path / "e2e_engine", base_weights=w_bases) as engine:
        engine.register_anchors(anc_k, anc_v)
        # Streaming chunked append across non-page-aligned chunk boundaries
        for s0 in range(0, n_total, 100):
            engine.append_tokens(k_all[:, s0 : s0 + 100, :], v_all[:, s0 : s0 + 100, :], session_id="main")
        engine.flush()
        assert engine.total_tokens == n_total
        assert engine.num_l2_blocks == n_cold + 2

        # 1. Cold needle retrieval (warm caches evicted) -> 100% recall + triggers auto_consolidate!
        for pid in needle_pages:
            q_vec = needle_k[pid].repeat_interleave(gqa, dim=0)
            engine.evict_all_warm_caches()
            out, tel = engine.retrieve_and_attend(q_vec, track_salience=True, session_id="main", force_torch=True)
            assert all(needle_pos[pid] in row for row in tel["selected_distant_global_ids"])
            assert float(F.cosine_similarity(out, needle_v[pid].repeat_interleave(gqa, dim=0), dim=-1).mean().item()) >= 0.95
            for _ in range(3):
                engine.retrieve_and_attend(q_vec, track_salience=True, session_id="main", force_torch=True)

        # Sweep any remaining eligible pages into Spin(8) adapters
        if engine.eligible_cold_pages(session_id="main"):
            res = engine.sleep_consolidate(session_id="main", evict_on_commit=True)
            assert res.accepted is True

        assert engine.consolidated_blocks == len(needle_pages)
        assert engine.cold_page_eviction_ratio >= 0.50
        for cons in engine.consolidators:
            assert verify_spin8_orthogonality(cons.q_blocks, atol=1e-5)["is_orthogonal"] is True

        # 2. Verify 100% post-eviction recall strictly from Spin(8) weights & < 0.5% anchor forgetting
        k_eval = torch.stack([needle_k[pid] for pid in needle_pages], dim=1)
        v_eval = torch.stack([needle_v[pid] for pid in needle_pages], dim=1)
        v_pred = engine.recall_consolidated(k_eval)
        for kv_i in range(h_kv):
            sim = F.normalize(v_pred[kv_i], dim=-1) @ F.normalize(v_eval[kv_i], dim=-1).t()
            acc = float((sim.argmax(dim=-1) == torch.arange(len(needle_pages))).float().mean().item())
            assert acc == 1.0

        anc_pred = engine.recall_consolidated(anc_k)
        for kv_i in range(h_kv):
            drift = float(
                (torch.linalg.vector_norm(anc_pred[kv_i] - anc_v[kv_i]) / torch.linalg.vector_norm(anc_v[kv_i])).item()
            )
            assert drift < 0.005

        # 3. Bit-exact 0.0 rollback via BOTH session_id AND named snapshot
        snap_clean = engine.snapshot("clean-ckpt")
        sha_clean = engine.state_sha256()
        skew_ref = [c.skew_tri.detach().clone() for c in engine.consolidators]
        m_ref = [c.m_assoc.detach().clone() for c in engine.consolidators]
        blocks_clean = engine.consolidated_blocks
        evicted_bytes_clean = engine.evicted_bytes

        poison_pid = bg_pages[0]
        p_k = torch.stack([qf[:, cur : cur + 1].t() * scale for qf in q_frames], dim=0)
        p_v = torch.randn((h_kv, 1, d), generator=gen) * 5.0
        for kv_i in range(h_kv):
            engine.consolidators[kv_i].ingest_kv_block(
                engine._block_key_for_page(poison_pid), p_k[kv_i], p_v[kv_i], session_id="poison-sess"
            )
        r_p1 = engine.sleep_consolidate([poison_pid], session_id="poison-sess", evict_on_commit=True)
        assert r_p1.accepted is True
        assert engine.state_sha256() != sha_clean
        assert engine.consolidated_blocks == blocks_clean + 1

        # Rollback by session_id
        rb_sess = engine.rollback(session_id="poison-sess")
        assert rb_sess["bit_exact"] is True
        assert engine.state_sha256() == sha_clean
        assert engine.consolidated_blocks == blocks_clean
        assert engine.evicted_bytes == evicted_bytes_clean
        assert poison_pid not in engine._evicted_page_ids
        for c, sr, mr in zip(engine.consolidators, skew_ref, m_ref):
            assert float((c.skew_tri - sr).abs().max().item()) == 0.0
            assert float((c.m_assoc - mr).abs().max().item()) == 0.0

        # Re-apply poison and rollback via named snapshot
        r_p2 = engine.sleep_consolidate([poison_pid], session_id="poison-sess", evict_on_commit=True)
        assert r_p2.accepted is True
        rb_snap = engine.rollback(snapshot=snap_clean)
        assert rb_snap["bit_exact"] is True
        assert engine.state_sha256() == sha_clean
        assert engine.consolidated_blocks == blocks_clean
        assert engine.evicted_bytes == evicted_bytes_clean
        for c, sr, mr in zip(engine.consolidators, skew_ref, m_ref):
            assert float((c.skew_tri - sr).abs().max().item()) == 0.0
            assert float((c.m_assoc - mr).abs().max().item()) == 0.0


def test_telemetry_contract_matches_serve_compressed_5090(tmp_path: Path) -> None:
    """Verify exact serve_compressed_5090.py (--kv-tier 10b) telemetry schema & JSON safety."""
    _, k, v = generate_correlated_kv_sequence(
        num_q_heads=16, num_kv_heads=2, seq_len=512, head_dim=256, num_q_tokens=2, seed=1604
    )
    cfg = HelixTenBillionConfig(
        num_q_heads=16,
        num_kv_heads=2,
        head_dim=256,
        l0_hot_window_tokens=128,
        l2_block_size=64,
        l3_l2_ratio=2,
        l4_l3_ratio=2,
    )
    with HelixTenBillionMemoryEngine(cfg, nvme_dir=tmp_path / "tel_test") as engine:
        engine.append_tokens(k, v, session_id="s-tel")
        engine.flush()
        tel = engine.telemetry()
        summary = engine.telemetry_summary()

        # Exact contract keys required by serve_compressed_5090.py (--kv-tier 10b)
        assert tel["version"] == VERSION
        assert tel["kv_tier"] == "10b"
        assert tel["max_context_tokens"] == 10_000_000_000
        assert tel["kv_engine"] == "HelixTenBillionMemoryEngine"
        assert tel["levels"] == 4
        assert tel["total_tokens_indexed"] == 512
        assert tel["ram_bytes"] > 0
        assert tel["consolidated_blocks"] == 0
        assert tel["evicted_bytes"] == 0
        assert tel["kv_pyramid"] == summary

        # Strict JSON serialization with allow_nan=False (matching serve_compressed_5090._json_bytes)
        raw_json = json.dumps(tel, allow_nan=False)
        assert len(raw_json) > 100

        # Engine-level budget projection on pure correlated KV must pass BOTH 1B < 1 GiB and 10B < 4 GiB!
        b1 = engine.estimate_ten_billion_budget(target_tokens=1_000_000_000, ram_gate_gib=1.0)
        b10 = engine.estimate_ten_billion_budget(target_tokens=10_000_000_000, ram_gate_gib=4.0)
        assert b1["passes_ram_gate"] is True and b1["total_resident_ram_gib"] < 1.0
        assert b10["passes_ram_gate"] is True and b10["total_resident_ram_gib"] < 4.0


def test_fail_closed_negative_controls_ingest_consolidation_and_live_nvme_corruption(tmp_path: Path) -> None:
    """NaN/Inf, norm spikes, corrupted gradients, and disk checksum tampering must ALL fail closed."""
    _, k, v = generate_correlated_kv_sequence(
        num_q_heads=16, num_kv_heads=2, seq_len=384, head_dim=128, num_q_tokens=2, seed=1605
    )
    cfg = HelixTenBillionConfig(
        num_q_heads=16,
        num_kv_heads=2,
        head_dim=128,
        l0_hot_window_tokens=128,
        l2_block_size=64,
        l3_l2_ratio=2,
        l4_l3_ratio=2,
        max_input_abs=200.0,
    )
    with HelixTenBillionMemoryEngine(cfg, nvme_dir=tmp_path / "neg_ctrl") as engine:
        engine.append_tokens(k, v)
        engine.flush()
        toks_before = engine.total_tokens
        sha_before = engine.state_sha256()

        # 1. NaN / Inf / norm-spike injection in append_tokens -> ValueError, zero state mutation
        k_nan = torch.zeros((2, 8, 128), dtype=torch.float32)
        v_ok = torch.zeros((2, 8, 128), dtype=torch.float32)
        k_nan[0, 3, 7] = float("nan")
        with pytest.raises(ValueError, match="Non-finite"):
            engine.append_tokens(k_nan, v_ok)
        assert engine.total_tokens == toks_before

        v_inf = torch.zeros((2, 8, 128), dtype=torch.float32)
        v_inf[1, 2, 4] = float("inf")
        with pytest.raises(ValueError, match="Non-finite"):
            engine.append_tokens(torch.zeros((2, 8, 128)), v_inf)
        assert engine.total_tokens == toks_before

        k_spike = torch.full((2, 8, 128), 500.0, dtype=torch.float32)
        with pytest.raises(ValueError, match="norm spike"):
            engine.append_tokens(k_spike, v_ok)
        assert engine.total_tokens == toks_before

        # 2. NaN query in retrieve_and_attend & recall_consolidated -> ValueError
        q_nan = torch.zeros((16, 128), dtype=torch.float32)
        q_nan[0, 0] = float("nan")
        with pytest.raises(ValueError, match="Non-finite"):
            engine.retrieve_and_attend(q_nan)
        with pytest.raises(ValueError, match="Non-finite"):
            engine.recall_consolidated(q_nan)

        # 3. Corrupted gradient during sleep_consolidate -> fail-closed atomic rollback
        engine.record_cold_page_access(
            0,
            torch.tensor([1.0, 0.0, 0.0, 0.0]),
            keys=k[:, :1, :],
            values=v[:, :1, :],
            session_id="neg",
        )
        bad_grad = torch.zeros((128 // 8, 8, 8), dtype=torch.float32)
        bad_grad[0, 1, 2] = float("nan")
        res = engine.sleep_consolidate([0], session_id="neg", external_grad=bad_grad)
        assert res.accepted is False
        assert res.rolled_back is True
        assert any("non_finite_gradient" in r for r in res.rejection_reasons)
        assert engine.state_sha256() == sha_before
        assert engine.consolidated_blocks == 0
        assert engine.evicted_bytes == 0

        # 4. Corrupt a cold NVMe wavelet page on disk -> live retrieve_and_attend raises CorruptedNVMePageError!
        for pid in range(4):
            entry = engine.nvme_wavelet.directory[pid]
            off = entry.offset + _FRAME_HEADER_BYTES + 4
            b = engine.nvme_wavelet._pread_exact(off, 1)
            engine.nvme_wavelet._pwrite_exact(off, bytes([b[0] ^ 0xFF]))
        engine.evict_all_warm_caches()
        q_clean = k[:, 5, :].repeat_interleave(8, dim=0)
        with pytest.raises(CorruptedNVMePageError):
            engine.retrieve_and_attend(q_clean, force_torch=True)


@pytest.mark.parametrize("wavelet", ["db4", "haar"])
def test_falsifiable_benchmark_helix_10b_memory_engine(tmp_path: Path, wavelet: str) -> None:
    """Falsifiable end-to-end Wave 16C benchmark must pass ALL gates for both db4 and haar."""
    rep = benchmark_helix_10b_memory_engine(
        wavelet=wavelet,
        nvme_dir=tmp_path / f"bench_{wavelet}",
    )
    assert rep["all_gates_passed"] is True, rep
    assert rep["measured_correlated_bpe"] < 0.65
    assert rep["wavelet_attention_cosine"] >= 0.995
    assert rep["budget_1b_passes_1gib_gate"] is True
    assert rep["budget_1b_ram_gib"] < 1.0
    assert rep["budget_10b_passes_4gib_gate"] is True
    assert rep["budget_10b_ram_gib"] < 4.0
    assert rep["cold_needle_recall"] == 1.0
    assert rep["cold_nvme_reads_verified"] is True
    assert rep["cold_needle_mean_value_cosine"] >= 0.98
    assert rep["cold_page_eviction_ratio"] >= 0.50
    assert rep["cold_byte_eviction_ratio"] >= 0.50
    assert rep["post_eviction_spin8_recall"] >= 0.98
    assert rep["post_eviction_spin8_cosine"] >= 0.98
    assert rep["post_eviction_zero_nvme_hits"] == "10/10"
    assert rep["max_anchor_forgetting"] < 0.005
    assert rep["min_orthogonal_retention"] >= 0.995
    assert rep["cayley_is_orthogonal"] is True
    assert rep["cayley_max_orthogonality_error"] < 1e-5
    assert rep["rollback_max_abs_error"] == 0.0
    assert rep["rollback_bit_exact"] is True
    assert rep["negative_controls_passed"] is True
    assert rep["telemetry"]["kv_tier"] == "10b"
    assert rep["telemetry"]["max_context_tokens"] == 10_000_000_000
    assert rep["telemetry"]["kv_engine"] == "HelixTenBillionMemoryEngine"
    assert rep["telemetry"]["levels"] == 4
    assert rep["telemetry"]["consolidated_blocks"] == 10
    assert rep["telemetry"]["evicted_bytes"] > 0
