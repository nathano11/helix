"""Unit tests for Wave 11B: Blackwell CUDA-Graph Overdrive, Fused RMSNorm+RoPE+FWHT, and Custom Ops."""
from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from qwen_learning import blackwell_cuda_overdrive as bco
from qwen_learning.blackwell_cuda_overdrive import (
    BlackwellCUDAGraphDecoder,
    estimate_fused_hbm_traffic_bytes,
    reference_rmsnorm_rope_fwht,
    register_helix_blackwell_ops,
    triton_fused_rmsnorm_rope_fwht,
)


def _hadamard_matrix(n: int, dtype: torch.dtype = torch.float64) -> torch.Tensor:
    """Explicit O(n^2) Sylvester Walsh-Hadamard matrix normalized by 1/sqrt(n)."""
    h = torch.ones((1, 1), dtype=dtype)
    size = 1
    while size < n:
        top = torch.cat((h, h), dim=1)
        bot = torch.cat((h, -h), dim=1)
        h = torch.cat((top, bot), dim=0)
        size *= 2
    return h / math.sqrt(float(n))


def _unfused_naive_rmsnorm_rope_fwht(
    x: torch.Tensor,
    weight: torch.Tensor | None = None,
    cos: torch.Tensor | None = None,
    sin: torch.Tensor | None = None,
    signs: torch.Tensor | None = None,
    eps: float = 1e-6,
    apply_fwht: bool = True,
) -> torch.Tensor:
    """Independent 3-stage unfused fp64 oracle using explicit Sylvester matrix multiply."""
    orig_shape = x.shape
    orig_dtype = x.dtype
    d = int(x.shape[-1])
    x2d = x.reshape(-1, d).to(torch.float64)

    # 1. RMSNorm
    inv_rms = torch.rsqrt(x2d.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    h = x2d * inv_rms
    if weight is not None:
        h = h * weight.to(torch.float64).unsqueeze(0)

    # 2. RoPE (rotate-half on leading rotary_dim)
    if cos is not None and sin is not None:
        half_r = int(cos.shape[-1])
        rot_dim = 2 * half_r
        c = cos.to(torch.float64).reshape(-1, half_r)
        s = sin.to(torch.float64).reshape(-1, half_r)
        if c.shape[0] == 1:
            c = c.expand(h.shape[0], -1)
            s = s.expand(h.shape[0], -1)
        elif c.shape[0] != h.shape[0]:
            rep = h.shape[0] // c.shape[0]
            c = c.repeat_interleave(rep, dim=0)
            s = s.repeat_interleave(rep, dim=0)
        x1 = h[:, :half_r]
        x2 = h[:, half_r:rot_dim]
        y1 = x1 * c - x2 * s
        y2 = x1 * s + x2 * c
        h = torch.cat((y1, y2, h[:, rot_dim:]), dim=-1) if rot_dim < d else torch.cat((y1, y2), dim=-1)

    # 3. Signed FWHT via explicit Sylvester matrix
    if signs is not None:
        h = h * signs.to(torch.float64).unsqueeze(0)
    if apply_fwht:
        h_mat = _hadamard_matrix(d, dtype=torch.float64)
        h = h @ h_mat

    return h.reshape(orig_shape).to(dtype=orig_dtype)


def _make_rope_angles(
    batch_rows: int, half_r: int, seed: int = 0, dtype: torch.dtype = torch.float32
) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    theta = torch.randn((batch_rows, half_r), generator=g, dtype=dtype) * 3.14159
    return torch.cos(theta), torch.sin(theta)


def test_fused_rmsnorm_rope_fwht_full_and_partial_rope_parity() -> None:
    """Verify < 1e-5 parity against independent unfused fp64 oracle for full & partial RoPE."""
    g = torch.Generator().manual_seed(42)

    # Case A: Full RoPE (rotary_dim == head_dim == 64), 3D (B, H, D) with per-batch cos/sin
    x_full = torch.randn((3, 4, 64), generator=g, dtype=torch.float32)
    w_full = torch.randn((64,), generator=g, dtype=torch.float32) * 0.5 + 1.0
    signs_full = torch.where(torch.randn((64,), generator=g) >= 0, 1.0, -1.0)
    cos_full, sin_full = _make_rope_angles(3, 32, seed=11)

    out_full = triton_fused_rmsnorm_rope_fwht(
        x_full, weight=w_full, cos=cos_full, sin=sin_full, signs=signs_full, eps=1e-6
    )
    oracle_full = _unfused_naive_rmsnorm_rope_fwht(
        x_full, weight=w_full, cos=cos_full, sin=sin_full, signs=signs_full, eps=1e-6
    )
    max_err_full = float((out_full - oracle_full).abs().max().item())
    assert max_err_full < 1e-5, f"Full RoPE max_err={max_err_full}"

    # Case B: Partial RoPE matching Qwen4-35B-A3B (head_dim=256, rotary_dim=64 -> half_r=32)
    x_part = torch.randn((2, 8, 256), generator=g, dtype=torch.float32)
    w_part = torch.randn((256,), generator=g, dtype=torch.float32) * 0.25 + 1.0
    signs_part = torch.where(torch.randn((256,), generator=g) >= 0, 1.0, -1.0)
    cos_part, sin_part = _make_rope_angles(1, 32, seed=22)

    out_part = triton_fused_rmsnorm_rope_fwht(
        x_part, weight=w_part, cos=cos_part, sin=sin_part, signs=signs_part, eps=1e-6
    )
    oracle_part = _unfused_naive_rmsnorm_rope_fwht(
        x_part, weight=w_part, cos=cos_part, sin=sin_part, signs=signs_part, eps=1e-6
    )
    max_err_part = float((out_part - oracle_part).abs().max().item())
    assert max_err_part < 1e-5, f"Partial RoPE max_err={max_err_part}"

    # Case C: Orthogonal norm preservation (weight=None, eps=0 => RMSNorm sets ||v||_2 = sqrt(D),
    # RoPE and signed FWHT are both exact orthogonal maps!)
    x_orth = torch.randn((5, 128), generator=g, dtype=torch.float64)
    signs_orth = torch.where(torch.randn((128,), generator=g) >= 0, 1.0, -1.0).to(torch.float64)
    cos_orth, sin_orth = _make_rope_angles(5, 64, seed=33, dtype=torch.float64)
    out_orth = triton_fused_rmsnorm_rope_fwht(
        x_orth, cos=cos_orth, sin=sin_orth, signs=signs_orth, eps=0.0
    )
    norms = out_orth.norm(dim=-1)
    expected_norm = math.sqrt(128.0)
    assert float((norms - expected_norm).abs().max().item()) < 1e-10


def test_fused_rmsnorm_rope_fwht_optional_args_and_hbm_metrics() -> None:
    """Verify optional arg combinations, error checks, HBM reduction, and tl.int64 Triton kernel source."""
    g = torch.Generator().manual_seed(7)
    x = torch.randn((4, 128), generator=g, dtype=torch.float32)

    # No weight, no RoPE, no signs, apply_fwht=False -> pure RMSNorm
    out_rms = triton_fused_rmsnorm_rope_fwht(x, apply_fwht=False, eps=1e-5)
    oracle_rms = _unfused_naive_rmsnorm_rope_fwht(x, apply_fwht=False, eps=1e-5)
    assert float((out_rms - oracle_rms).abs().max().item()) < 1e-6

    # Validation checks
    with pytest.raises(ValueError, match="power of 2"):
        reference_rmsnorm_rope_fwht(torch.randn(2, 96))
    with pytest.raises(ValueError, match="together"):
        reference_rmsnorm_rope_fwht(x, cos=torch.ones(1, 32), sin=None)

    # Activation HBM traffic reduction: exact 3.0x vs 3-kernel, 4.0x vs 4-kernel
    hbm = estimate_fused_hbm_traffic_bytes(n_rows=4096, head_dim=256, rotary_dim=64, dtype_bytes=2)
    assert hbm["activation_reduction_vs_3kernel"] == pytest.approx(3.0)
    assert hbm["activation_reduction_vs_4kernel"] == pytest.approx(4.0)
    assert hbm["fused_activation_bytes"] == 2 * 4096 * 256 * 2

    # Structural check: Triton JIT kernel source uses tl.int64 pointer offsets (16M-token safe)
    src = Path(bco.__file__).read_text(encoding="utf-8")
    assert "@triton.jit" in src
    assert "def _triton_fused_rmsnorm_rope_fwht_impl(" in src
    assert "tl.int64" in src


def test_blackwell_cuda_graph_decoder_zero_malloc_ring_reuse_and_parity() -> None:
    """Verify 1-launch static buffer reuse (stable data_ptr, ring wrap) and exact eager parity."""
    ops = register_helix_blackwell_ops()
    head_dim = 64
    ring_cap = 8
    g = torch.Generator().manual_seed(123)

    weight = torch.randn((head_dim,), generator=g, dtype=torch.float32) * 0.2 + 1.0
    signs = torch.where(torch.randn((head_dim,), generator=g) >= 0, 1.0, -1.0)
    cos_tbl, sin_tbl = _make_rope_angles(1, head_dim // 2, seed=99)

    def decode_step(
        x: torch.Tensor,
        ring: torch.Tensor,
        slot: torch.Tensor,
        step_idx: torch.Tensor,
    ) -> torch.Tensor:
        rot = ops["fused_rmsnorm_rope_fwht"](x, weight, cos_tbl, sin_tbl, signs, 1e-6, True)
        ops["ring_buffer_write"](ring, slot, rot)
        # Read back rolling mean across the ring buffer + current rotated vector
        return rot + 0.1 * ring.mean(dim=0)

    sample = torch.randn((2, head_dim), generator=g, dtype=torch.float32)
    decoder = BlackwellCUDAGraphDecoder(decode_step, ring_capacity=ring_cap, force_cpu_replay=True)

    with pytest.raises(RuntimeError, match="capture"):
        decoder.step(sample)

    decoder.capture(sample, ring_slot_shape=(2, head_dim))
    st0 = decoder.stats()
    assert st0.captured is True
    assert st0.mode == "cpu_replay"
    assert st0.launches_per_step == 1
    assert st0.static_buffer_bytes > 0

    in_ptr = decoder.static_input.data_ptr()
    out_ptr = decoder.static_output.data_ptr()
    ring_ptr = decoder.static_ring.data_ptr()
    slot_ptr = decoder.static_slot.data_ptr()
    step_ptr = decoder.static_step.data_ptr()

    # Run 25 decode steps (> 3 full ring wrap-arounds) and verify zero buffer reallocations
    inputs = [torch.randn((2, head_dim), generator=g, dtype=torch.float32) for _ in range(25)]
    for i, x_t in enumerate(inputs):
        out = decoder.step(x_t)
        assert out.data_ptr() == out_ptr
        assert decoder.static_input.data_ptr() == in_ptr
        assert decoder.static_ring.data_ptr() == ring_ptr
        assert decoder.static_slot.data_ptr() == slot_ptr
        assert decoder.static_step.data_ptr() == step_ptr
        assert decoder.stats().replays == i + 1
        assert decoder.stats().ring_pos == (i + 1) % ring_cap

    # Shape mismatch guard
    with pytest.raises(ValueError, match="Static shape mismatch"):
        decoder.step(torch.randn((3, head_dim)))

    # Built-in eager parity verification across all 25 steps
    report = decoder.verify_parity(inputs, atol=1e-5, rtol=1e-5)
    assert report["ok"] is True, report
    assert report["max_abs_err"] < 1e-5
    assert report["ring_max_abs_err"] < 1e-5
    assert report["static_ptr_stable"] is True
    assert report["steps"] == 25

    # Reset preserves static addresses while zeroing ring state
    decoder.reset()
    assert decoder.static_ring.data_ptr() == ring_ptr
    assert float(decoder.static_ring.abs().max().item()) == 0.0
    assert decoder.stats().replays == 0


def test_register_helix_blackwell_ops_fake_meta_and_torch_compile_fullgraph() -> None:
    """Verify idempotent op registration, register_fake meta inference, and 0-graph-break torch.compile."""
    ops1 = register_helix_blackwell_ops()
    ops2 = register_helix_blackwell_ops()
    assert set(ops1.keys()) == {"fused_rmsnorm_rope_fwht", "signed_fwht", "ring_buffer_write"}
    assert set(ops2.keys()) == set(ops1.keys())

    # 1. FakeTensorMode meta shape/dtype inference (zero real data allocated)
    with FakeTensorMode():
        for dtype in (torch.float32, torch.bfloat16, torch.float16):
            fx = torch.empty((2, 4, 128), dtype=dtype)
            fw = torch.empty((128,), dtype=dtype)
            fcos = torch.empty((2, 32), dtype=torch.float32)
            fsin = torch.empty((2, 32), dtype=torch.float32)
            fsigns = torch.empty((128,), dtype=dtype)

            fy = torch.ops.helix_blackwell.fused_rmsnorm_rope_fwht(fx, fw, fcos, fsin, fsigns, 1e-6, True)
            assert fy.shape == fx.shape
            assert fy.dtype == fx.dtype

            frot = torch.ops.helix_blackwell.signed_fwht(fx, fsigns)
            assert frot.shape == fx.shape
            assert frot.dtype == fx.dtype

            fring = torch.empty((8, 2, 4, 128), dtype=dtype)
            fslot = torch.empty((1,), dtype=torch.int64)
            ret = torch.ops.helix_blackwell.ring_buffer_write(fring, fslot, fy)
            assert ret is None

        # Negative meta validation: non-power-of-2 dim rejected by register_fake
        with pytest.raises(Exception):
            torch.ops.helix_blackwell.fused_rmsnorm_rope_fwht(
                torch.empty((2, 96), dtype=torch.float32), None, None, None, None, 1e-6, True
            )

    # 2. torch.compile(fullgraph=True) with 0 graph breaks + eager parity
    g = torch.Generator().manual_seed(2026)
    x = torch.randn((2, 4, 64), generator=g, dtype=torch.float32)
    w = torch.randn((64,), generator=g, dtype=torch.float32) * 0.3 + 1.0
    signs = torch.where(torch.randn((64,), generator=g) >= 0, 1.0, -1.0)
    cos, sin = _make_rope_angles(2, 32, seed=55)

    def compiled_block(
        inp: torch.Tensor,
        wt: torch.Tensor,
        c: torch.Tensor,
        s: torch.Tensor,
        sg: torch.Tensor,
    ) -> torch.Tensor:
        y = torch.ops.helix_blackwell.fused_rmsnorm_rope_fwht(inp, wt, c, s, sg, 1e-6, True)
        # Apply inverse signed FWHT round-trip via custom op
        z = torch.ops.helix_blackwell.signed_fwht(y, None)
        return z

    explanation = torch._dynamo.explain(compiled_block)(x, w, cos, sin, signs)
    assert explanation.graph_break_count == 0, f"Unexpected graph breaks: {explanation}"
    assert explanation.graph_count == 1

    eager_out = compiled_block(x, w, cos, sin, signs)
    for backend in ("eager", "aot_eager"):
        fn_compiled = torch.compile(compiled_block, backend=backend, fullgraph=True)
        comp_out = fn_compiled(x, w, cos, sin, signs)
        max_diff = float((comp_out - eager_out).abs().max().item())
        assert max_diff < 1e-5, f"torch.compile({backend}) parity failed: max_diff={max_diff}"
