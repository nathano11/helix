"""Rigorous CPU-verified pytest suite for Wave 14B: Blackwell Overdrive v3.

Covers all 4 pillars on CPU (`CUDA_VISIBLE_DEVICES=""`):
  - Lazy `torch` / `triton` import check (including pure-Python PDL scheduling without torch)
  - Pillar 1: Zero-Logit-HBM Fused E8 LM-Head + Online Top-K / Gumbel-Max 100.0% parity
  - Pillar 2: Zero-Sync Multi-Token Device Ring Buffer (`host_sync_calls == 0`, EOS masking)
  - Pillar 3: Blackwell PDL Producer/Consumer Schedule (0 RAW hazards, >= 1.35x speedup)
  - Pillar 4: `torch.library.custom_op` (`register_fake`), `torch.compile(fullgraph=True)`
              (0 graph breaks), roofline verifier, and fail-closed negative controls
"""
from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from qwen_learning.blackwell_async_wgmma_pdl_overdrive import (
    DEFAULT_QWEN_VOCAB_SIZE,
    BlackwellPDLSchedule,
    E8PackedLinearWeight,
    PDLKernelStage,
    ZeroSyncDecodeRingBuffer,
    benchmark_blackwell_overdrive_v3,
    build_blackwell_decode_pdl_pipeline,
    estimate_lmhead_sample_hbm_traffic,
    pack_e8_shell256_linear,
    reference_e8_lmhead_sample,
    register_helix_overdrive_v3_ops,
    triton_fused_e8_lmhead_sample,
)


def test_lazy_torch_and_triton_import() -> None:
    """Importing blackwell_async_wgmma_pdl_overdrive must NOT eagerly import torch or triton."""
    repo_root = Path(__file__).resolve().parents[1]
    code = (
        "import sys; "
        "import qwen_learning.blackwell_async_wgmma_pdl_overdrive as m; "
        "assert 'torch' not in sys.modules, 'torch was imported eagerly'; "
        "assert 'triton' not in sys.modules, 'triton was imported eagerly'; "
        "rep = m.build_blackwell_decode_pdl_pipeline().schedule_and_verify(); "
        "assert rep.valid and rep.hazards_detected == 0 and rep.speedup >= 1.35; "
        "assert 'torch' not in sys.modules, 'PDL scheduler imported torch'; "
        "print('LAZY_V3_OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "LAZY_V3_OK" in proc.stdout


def test_pillar1_zero_logit_hbm_argmax_topk_and_gumbel_parity() -> None:
    """Pillar 1: 100.0% bit-exact argmax, Top-K, and Gumbel-Max parity with 0 logit HBM bytes."""
    g = torch.Generator().manual_seed(1401)
    vocab_size, d_model, batch_size, top_k = 777, 64, 5, 12  # non-divisible V for tail tile coverage
    lm_head = pack_e8_shell256_linear(torch.randn((vocab_size, d_model), generator=g) * 0.25)
    h = torch.randn((batch_size, d_model), generator=g, dtype=torch.float32)

    # 1. Greedy argmax + Top-K parity across multiple vocab tile sizes
    ref_greedy = reference_e8_lmhead_sample(h, lm_head, top_k=top_k, temperature=0.0, seed=99)
    for v_tile in (32, 64, 128, 256):
        fused = triton_fused_e8_lmhead_sample(
            h, lm_head, top_k=top_k, temperature=0.0, seed=99, vocab_tile=v_tile
        )
        assert fused.materialized_logit_hbm_bytes == 0
        assert fused.output_token_hbm_bytes == batch_size * 4
        assert torch.equal(fused.sampled_tokens, ref_greedy.sampled_tokens)
        assert torch.equal(fused.topk_indices, ref_greedy.topk_indices)
        assert float((fused.topk_values - ref_greedy.topk_values).abs().max().item()) < 1e-5
        assert float((fused.sampled_logits - ref_greedy.sampled_logits).abs().max().item()) < 1e-5

    # 2. Online full-vocab Gumbel-Max (temperature > 0) 100.0% bit-exact parity
    ref_gumbel = reference_e8_lmhead_sample(
        h, lm_head, top_k=top_k, temperature=0.75, seed=2026, top_k_filter=False
    )
    fused_gumbel = triton_fused_e8_lmhead_sample(
        h, lm_head, top_k=top_k, temperature=0.75, seed=2026, top_k_filter=False, vocab_tile=96
    )
    assert fused_gumbel.materialized_logit_hbm_bytes == 0
    assert torch.equal(fused_gumbel.sampled_tokens, ref_gumbel.sampled_tokens)
    assert torch.equal(fused_gumbel.topk_indices, ref_gumbel.topk_indices)
    assert float((fused_gumbel.sampled_logits - ref_gumbel.sampled_logits).abs().max().item()) < 1e-5

    # 3. Online Top-K + Gumbel-Max (`top_k_filter=True`) 100.0% bit-exact parity
    ref_topk_g = reference_e8_lmhead_sample(
        h, lm_head, top_k=top_k, temperature=0.9, seed=77, top_k_filter=True
    )
    fused_topk_g = triton_fused_e8_lmhead_sample(
        h, lm_head, top_k=top_k, temperature=0.9, seed=77, top_k_filter=True, vocab_tile=64
    )
    assert torch.equal(fused_topk_g.sampled_tokens, ref_topk_g.sampled_tokens)

    # 4. 1D single-token decode vector parity
    h1d = h[0]
    ref1d = reference_e8_lmhead_sample(h1d, lm_head, top_k=4, temperature=0.0)
    fused1d = triton_fused_e8_lmhead_sample(h1d, lm_head, top_k=4, temperature=0.0, vocab_tile=100)
    assert fused1d.sampled_tokens.ndim == 0
    assert int(fused1d.sampled_tokens.item()) == int(ref1d.sampled_tokens.item())
    assert torch.equal(fused1d.topk_indices, ref1d.topk_indices)

    # 5. Qwen3.5 V=248,320 HBM write elimination accounting
    hbm_bf16 = estimate_lmhead_sample_hbm_traffic(
        batch_size=1, vocab_size=DEFAULT_QWEN_VOCAB_SIZE, d_model=4096, dtype_bytes=2
    )
    assert hbm_bf16["materialized_logit_hbm_bytes"] == 0
    assert hbm_bf16["fused_output_token_hbm_bytes"] == 4
    assert hbm_bf16["logit_hbm_write_reduction_pct"] == 100.0
    assert hbm_bf16["unfused_logit_write_hbm_bytes"] == 248_320 * 2
    assert hbm_bf16["output_write_compression_ratio"] == pytest.approx(124_160.0)


def test_pillar2_zero_sync_decode_ring_buffer_and_eos() -> None:
    """Pillar 2: M consecutive decode steps with host_sync_calls == 0, EOS masking, and M-fold sync cut."""
    batch_size = 4
    m_steps = 16
    eos_id = 99
    pad_id = 0

    ring = ZeroSyncDecodeRingBuffer(
        batch_size=batch_size,
        ring_capacity=m_steps,
        eos_token_id=eos_id,
        pad_token_id=pad_id,
        device="cpu",
    )

    def _step_fn(step_idx: int, prev_tok: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        nxt = prev_tok.to(torch.int32) + 1
        if step_idx == 3:
            nxt = nxt.clone()
            nxt[0] = eos_id  # lane 0 hits EOS at step 3
        if step_idx == 10:
            nxt = nxt.clone()
            nxt[2] = eos_id  # lane 2 hits EOS at step 10
        logits = torch.full((batch_size,), 2.0 + 0.1 * step_idx, dtype=torch.float32)
        return nxt, logits

    init_tok = torch.tensor([10, 20, 30, 40], dtype=torch.int32)
    res = ring.run_decode_window(m_steps, _step_fn, init_tok, flush_at_end=True)

    assert res["host_sync_calls_in_window"] == 0
    stats = res["stats"]
    assert stats.host_sync_calls_in_window == 0
    assert stats.total_host_sync_calls == 1
    assert stats.naive_host_sync_calls == m_steps
    assert stats.sync_reduction_factor == pytest.approx(float(m_steps))
    assert stats.eos_hit_batch_count == 2
    assert stats.ptr_stable is True

    flushed = res["flushed"]
    assert flushed is not None
    toks = flushed["tokens"]       # (4, 16)
    eos_flags = flushed["eos_flags"]  # (4, 16)
    assert tuple(toks.shape) == (batch_size, m_steps)

    # Lane 0: emits EOS at step 3, then pad_id (0) for steps 4..15
    assert int(toks[0, 3].item()) == eos_id
    assert bool(eos_flags[0, 2].item()) is False
    assert bool(eos_flags[0, 3].item()) is True
    assert torch.all(toks[0, 4:] == pad_id)
    assert torch.all(eos_flags[0, 3:])

    # Lane 2: emits EOS at step 10, then pad_id (0) for steps 11..15
    assert int(toks[2, 10].item()) == eos_id
    assert bool(eos_flags[2, 9].item()) is False
    assert bool(eos_flags[2, 10].item()) is True
    assert torch.all(toks[2, 11:] == pad_id)

    # Lanes 1 and 3 never hit EOS
    assert not bool(eos_flags[1].any().item())
    assert not bool(eos_flags[3].any().item())

    # Multi-window wrap-around test (second window of 8 steps)
    res2 = ring.run_decode_window(8, _step_fn, init_tok, flush_at_end=True)
    assert res2["host_sync_calls_in_window"] == 0
    assert res2["stats"].total_host_sync_calls == 2
    assert res2["stats"].naive_host_sync_calls == m_steps + 8
    assert res2["stats"].ptr_stable is True


def test_pillar3_blackwell_pdl_schedule_hazard_freedom_and_speedup() -> None:
    """Pillar 3: Blackwell PDL DAG achieves >= 1.35x latency collapse with 0 RAW hazards."""
    sched = build_blackwell_decode_pdl_pipeline()
    report = sched.schedule_and_verify()

    assert report.valid is True
    assert report.hazards_detected == 0
    assert report.topological_order == (
        "RMSNorm",
        "QKV",
        "FlashE8KV",
        "OProj",
        "GroupedMoE",
        "FusedLMHeadSample",
    )
    assert report.speedup >= 1.35, f"Expected >= 1.35x PDL speedup, got {report.speedup:.3f}x"
    assert report.overlap_saved_us > 0.0

    # Explicitly verify strict RAW barrier on every edge in the chain
    by_name = {t.name: t for t in report.stage_timings}
    chain = report.topological_order
    for u, v in zip(chain[:-1], chain[1:]):
        assert by_name[v].compute_start_us + 1e-9 >= by_name[u].epilogue_end_us
        assert by_name[v].prologue_start_us + 1e-9 >= by_name[u].pdl_trigger_us

    # Verify non-PDL schedule collapses to exact serialized latency (1.0x)
    no_pdl = BlackwellPDLSchedule(
        [
            PDLKernelStage("S0", 3.0, 6.0, 2.0, launch_overhead_us=2.5, pdl_enabled=False),
            PDLKernelStage("S1", 4.0, 8.0, 2.0, launch_overhead_us=2.5, depends_on=("S0",), pdl_enabled=False),
        ]
    ).schedule_and_verify()
    assert no_pdl.valid is True
    assert no_pdl.hazards_detected == 0
    assert no_pdl.speedup == pytest.approx(1.0)


def test_pillar4_custom_op_fake_tensor_and_fullgraph_compile() -> None:
    """Pillar 4: register_fake + torch.compile(fullgraph=True) with 0 graph breaks."""
    ops = register_helix_overdrive_v3_ops()
    assert "fused_e8_lmhead_sample" in ops

    g = torch.Generator().manual_seed(1404)
    v, d, b, k = 256, 32, 3, 6
    lm_head = pack_e8_shell256_linear(torch.randn((v, d), generator=g) * 0.2)
    h = torch.randn((b, d), generator=g, dtype=torch.float32)

    # 1. FakeTensorMode meta-kernel verification (2D and 1D)
    with FakeTensorMode():
        fh2 = torch.empty((b, d), dtype=torch.float32)
        fc = torch.zeros((v, d // 8), dtype=torch.uint8)
        fs = torch.ones((v,), dtype=torch.float32)
        fcb = torch.zeros((256, 8), dtype=torch.float32)
        ftok, flog, ftv, fti = ops["fused_e8_lmhead_sample"](fh2, fc, fs, fcb, k, 0.0, 0, False)
        assert tuple(ftok.shape) == (b,) and ftok.dtype == torch.int32
        assert tuple(flog.shape) == (b,) and flog.dtype == torch.float32
        assert tuple(ftv.shape) == (b, k) and ftv.dtype == torch.float32
        assert tuple(fti.shape) == (b, k) and fti.dtype == torch.int64

        fh1 = torch.empty((d,), dtype=torch.float32)
        ftok1, flog1, ftv1, fti1 = ops["fused_e8_lmhead_sample"](fh1, fc, fs, fcb, k, 0.5, 42, True)
        assert tuple(ftok1.shape) == ()
        assert tuple(ftv1.shape) == (k,)

    # 2. torch.compile(fullgraph=True) + dynamo.explain proving 0 graph breaks
    def _fn(inp: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return ops["fused_e8_lmhead_sample"](
            inp, lm_head.codes_u8, lm_head.scales, lm_head.codebook, k, 0.7, 123, False
        )

    explanation = torch._dynamo.explain(_fn)(h)
    assert explanation.graph_break_count == 0, f"Unexpected graph breaks: {explanation.break_reasons}"

    compiled = torch.compile(_fn, fullgraph=True, backend="eager")
    c_tok, c_log, c_tv, c_ti = compiled(h)
    ref = reference_e8_lmhead_sample(h, lm_head, top_k=k, temperature=0.7, seed=123, top_k_filter=False)
    assert torch.equal(c_tok, ref.sampled_tokens)
    assert torch.equal(c_ti, ref.topk_indices)
    assert float((c_tv - ref.topk_values).abs().max().item()) < 1e-5
    assert float((c_log - ref.sampled_logits).abs().max().item()) < 1e-5


def test_roofline_verifier_and_negative_controls() -> None:
    """End-to-end roofline verifier passes and all fail-closed negative controls reject bad inputs."""
    report = benchmark_blackwell_overdrive_v3(seed=2026, device="cpu")
    assert report["ok"] is True
    assert report["pillar1_zero_logit_hbm_lmhead"]["argmax_parity_pct"] == 100.0
    assert report["pillar1_zero_logit_hbm_lmhead"]["topk_index_parity_pct"] == 100.0
    assert report["pillar1_zero_logit_hbm_lmhead"]["gumbel_max_parity_pct"] == 100.0
    assert report["pillar1_zero_logit_hbm_lmhead"]["materialized_logit_hbm_bytes"] == 0
    assert report["pillar2_zero_sync_ring_buffer"]["host_sync_calls_in_window"] == 0
    assert report["pillar2_zero_sync_ring_buffer"]["sync_reduction_factor"] >= 16.0
    assert report["pillar3_blackwell_pdl_schedule"]["hazards_detected"] == 0
    assert report["pillar3_blackwell_pdl_schedule"]["speedup"] >= 1.35
    assert report["pillar4_fullgraph_custom_op"]["compile_fullgraph_parity"] is True
    assert report["pillar4_fullgraph_custom_op"]["graph_breaks"] == 0
    assert all(report["negative_controls"].values())

    # Additional explicit fail-closed negative controls
    g = torch.Generator().manual_seed(777)
    lm_head = pack_e8_shell256_linear(torch.randn((64, 32), generator=g) * 0.2)
    h = torch.randn((2, 32), generator=g)

    # NaN / Inf in hidden
    h_inf = h.clone()
    h_inf[0, 1] = float("inf")
    with pytest.raises(ValueError, match="non-finite"):
        triton_fused_e8_lmhead_sample(h_inf, lm_head, top_k=4, temperature=0.0)

    # Negative scale in E8 LM-head
    neg_sc = lm_head.scales.clone()
    neg_sc[0] = -0.5
    bad_lm = E8PackedLinearWeight(lm_head.codes_u8, neg_sc, lm_head.codebook, lm_head.out_features, lm_head.in_features)
    with pytest.raises(ValueError, match="negative"):
        triton_fused_e8_lmhead_sample(h, bad_lm, top_k=4, temperature=0.0)

    # Invalid top_k <= 0 and top_k > V
    with pytest.raises(ValueError, match="top_k"):
        triton_fused_e8_lmhead_sample(h, lm_head, top_k=0, temperature=0.0)
    with pytest.raises(ValueError, match="top_k"):
        triton_fused_e8_lmhead_sample(h, lm_head, top_k=65, temperature=0.0)

    # Invalid temperature < 0 and NaN temperature
    with pytest.raises(ValueError, match="temperature"):
        triton_fused_e8_lmhead_sample(h, lm_head, top_k=4, temperature=-1.0)
    with pytest.raises(ValueError, match="temperature"):
        triton_fused_e8_lmhead_sample(h, lm_head, top_k=4, temperature=float("nan"))

    # PDL dependency cycle (3-node cycle + self-loop + unknown stage)
    with pytest.raises(ValueError, match="cycle"):
        BlackwellPDLSchedule(
            [
                PDLKernelStage("A", 1.0, 2.0, 1.0, depends_on=("C",)),
                PDLKernelStage("B", 1.0, 2.0, 1.0, depends_on=("A",)),
                PDLKernelStage("C", 1.0, 2.0, 1.0, depends_on=("B",)),
            ]
        ).schedule_and_verify()

    with pytest.raises(ValueError, match="cycle"):
        BlackwellPDLSchedule([PDLKernelStage("Self", 1.0, 2.0, 1.0, depends_on=("Self",))])

    with pytest.raises(ValueError, match="unknown"):
        BlackwellPDLSchedule([PDLKernelStage("X", 1.0, 2.0, 1.0, depends_on=("Missing",))])

    # Ring buffer invalid params
    with pytest.raises(ValueError, match="ring_capacity"):
        ZeroSyncDecodeRingBuffer(batch_size=2, ring_capacity=0, eos_token_id=1)


def test_lf_line_endings_in_wave14b_files() -> None:
    """All Wave 14B files must use pure LF (zero CR bytes)."""
    repo_root = Path(__file__).resolve().parents[1]
    for rel in (
        "qwen_learning/blackwell_async_wgmma_pdl_overdrive.py",
        "tests/test_blackwell_async_wgmma_pdl_overdrive.py",
    ):
        raw = (repo_root / rel).read_bytes()
        assert b"\r" not in raw, f"CR byte found in {rel}"
