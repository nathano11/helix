"""Comprehensive parity, correctness, and speedup tests for Wave 35C `BlackwellTurboE8Codec`."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import pytest
import torch
import torch.nn.functional as F

from qwen_learning.blackwell_turbo_e8_codec import (
    DEFAULT_BLOCK_COLS,
    DEFAULT_EXPERT_BATCH_SIZE,
    VERSION,
    BlackwellTurboE8Codec,
    compress_e8_weights_batch_with_turbo_tans,
    emit_c99_turbo_codec_source,
    estimate_frontier_compression_wallclock,
    get_native_c99_status,
    reconstruct_turbo_cold_expert,
    should_enable_ldlq,
    turbo_compress_cold_experts_batch,
    turbo_ldlq_e8_quantize_batch,
    turbo_tans32_encode,
    turbo_tans32_encode_batch,
    verify_tans32_bit_exact_roundtrip,
)
from qwen_learning.e8_lattice_compressor import (
    ActivationWeightedE8Compressor,
    build_golden_angle_so8_rotation,
)
from qwen_learning.quality_boost_compression import (
    _eval_hessian_output_metrics,
    compute_damped_activation_hessian,
    ldlq_e8_quantize,
    prepare_ldlq_hessian_context,
)
from qwen_learning.tans_lattice_codec import (
    dequantize_tans_e8_weight,
    tans_decode_e8_codes,
    tans_encode_e8_codes,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


# =============================================================================
# 1. Lazy Import Hygiene & Native C99 Source Validation
# =============================================================================


def test_lazy_heavy_imports_in_fresh_subprocess() -> None:
    """Importing `blackwell_turbo_e8_codec` must NEVER eagerly load torch, triton, scipy, or heavy codec modules."""
    import ast

    # 1. Static AST audit: zero top-level imports of torch/numpy/triton/scipy outside `if TYPE_CHECKING:`
    mod_path = REPO_ROOT / "qwen_learning" / "blackwell_turbo_e8_codec.py"
    tree = ast.parse(mod_path.read_text(encoding="utf-8"))
    top_level_mods: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                top_level_mods.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            top_level_mods.add(node.module.split(".")[0])
    for heavy in ("torch", "numpy", "triton", "scipy"):
        assert heavy not in top_level_mods, f"Found eager top-level import of {heavy!r}"

    # 2. Fresh subprocess import check (note: qwen_learning.__init__ loads arms/numpy, never torch/triton/scipy!)
    probe = (
        "import json, sys; "
        "import qwen_learning.blackwell_turbo_e8_codec as m; "
        "print(json.dumps({"
        "'version': m.VERSION, "
        "'torch': 'torch' in sys.modules, "
        "'triton': 'triton' in sys.modules, "
        "'scipy': 'scipy' in sys.modules, "
        "'e8_comp': 'qwen_learning.e8_lattice_compressor' in sys.modules, "
        "'tans': 'qwen_learning.tans_lattice_codec' in sys.modules, "
        "'qboost': 'qwen_learning.quality_boost_compression' in sys.modules, "
        "'exports': len(m.__all__)"
        "}))"
    )
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    data = json.loads(proc.stdout.strip())
    assert data["version"] == VERSION
    assert data["torch"] is False
    assert data["triton"] is False
    assert data["scipy"] is False
    assert data["e8_comp"] is False
    assert data["tans"] is False
    assert data["qboost"] is False
    assert data["exports"] >= 15


def test_c99_source_and_capabilities_honest() -> None:
    src = emit_c99_turbo_codec_source()
    assert "turbo_e8_voronoi_snap_f32_c" in src
    assert "turbo_tans32_encode_single_c" in src
    assert "floor_div2_even" in src

    caps = BlackwellTurboE8Codec.backend_capabilities()
    assert caps["version"] == VERSION
    assert caps["numpy_turbo_available"] is True
    assert caps["recommended_block_cols"] == DEFAULT_BLOCK_COLS
    assert caps["recommended_batch_size"] == DEFAULT_EXPERT_BATCH_SIZE
    c99_status = get_native_c99_status(probe=True)
    assert "available" in c99_status and "compiler" in c99_status


# =============================================================================
# 2. 100% Bit-Exact 32-Way tANS Encoder Parity & Throughput Benchmarks
# =============================================================================


@pytest.mark.parametrize(
    "shape,kind,chunk_symbols,table_log",
    [
        ((1,), "constant", 0, 10),
        ((7,), "skewed", 0, 10),
        ((31,), "uniform", 0, 10),
        ((32,), "skewed", 0, 10),
        ((33,), "skewed", 0, 10),
        ((64, 32), "skewed", 0, 10),
        ((1000,), "constant", 0, 10),
        ((4097,), "skewed", 1024, 10),
        ((16384,), "uniform", 4096, 8),
        ((70001,), "skewed", 0, 10),
        ((70001,), "skewed", 8192, 12),
    ],
)
def test_turbo_tans32_bit_exact_roundtrip_and_python_ref_parity(
    shape: tuple[int, ...],
    kind: str,
    chunk_symbols: int,
    table_log: int,
) -> None:
    """Prove `decode(turbo_encode(x)) == x` AND bit-for-bit identical bitstream vs `python_ref`."""
    g = torch.Generator(device="cpu").manual_seed(1001 + sum(shape) + table_log)
    n_tot = 1
    for d in shape:
        n_tot *= d

    if kind == "constant":
        codes = torch.full(shape, 240, dtype=torch.uint8)
    elif kind == "uniform":
        codes = torch.randint(0, 256, shape, generator=g, dtype=torch.uint8)
    else:
        raw = torch.clamp((torch.randn(n_tot, generator=g).abs() * 20.0).long(), 0, 255)
        codes = raw.to(torch.uint8).reshape(shape)

    stream_turbo = turbo_tans32_encode(
        codes, num_lanes=32, table_log=table_log, chunk_symbols=chunk_symbols, backend="numpy_turbo"
    )
    stream_ref = tans_encode_e8_codes(
        codes, num_lanes=32, table_log=table_log, chunk_symbols=chunk_symbols, backend="python_ref"
    )

    # 1. Exact roundtrip via existing runtime decoder `tans_decode_e8_codes`
    audit = verify_tans32_bit_exact_roundtrip(codes, stream_turbo, decode_backend="cpu")
    assert audit["bit_exact"] is True
    assert audit["symbol_mismatches"] == 0
    assert audit["decode_table_rebuilt_exact"] is True

    # 2. Bit-for-bit identical stream layout vs canonical reference encoder!
    assert stream_turbo.payload_bits == stream_ref.payload_bits
    assert stream_turbo.num_chunks == stream_ref.num_chunks
    assert stream_turbo.max_steps_per_chunk == stream_ref.max_steps_per_chunk
    assert torch.equal(stream_turbo.bitstream_i32, stream_ref.bitstream_i32)
    assert torch.equal(stream_turbo.init_states_i32, stream_ref.init_states_i32)
    assert torch.equal(stream_turbo.lane_bit_offs_i64, stream_ref.lane_bit_offs_i64)
    assert torch.equal(stream_turbo.lane_sym_counts_i32, stream_ref.lane_sym_counts_i32)
    assert torch.equal(stream_turbo.chunk_out_offs_i64, stream_ref.chunk_out_offs_i64)
    assert torch.equal(stream_turbo.decode_table_i32, stream_ref.decode_table_i32)

    # Also test native C99 backend if a compiler is installed on this host
    if get_native_c99_status(probe=True)["available"]:
        stream_c99 = turbo_tans32_encode(
            codes, num_lanes=32, table_log=table_log, chunk_symbols=chunk_symbols, backend="c99"
        )
        assert verify_tans32_bit_exact_roundtrip(codes, stream_c99, decode_backend="cpu")["bit_exact"] is True
        assert torch.equal(stream_c99.bitstream_i32, stream_ref.bitstream_i32)
        assert torch.equal(stream_c99.init_states_i32, stream_ref.init_states_i32)


def test_turbo_tans32_encode_batch_heterogeneous_bit_exact() -> None:
    """Batch-encoding heterogeneous streams matches per-stream `python_ref` bit-for-bit."""
    g = torch.Generator(device="cpu").manual_seed(2026)
    streams_in = [
        torch.full((512,), 7, dtype=torch.uint8),
        torch.clamp((torch.randn(19, generator=g).abs() * 30).long(), 0, 255).to(torch.uint8),
        torch.randint(0, 256, (64, 64), generator=g, dtype=torch.uint8),
        torch.clamp((torch.randn(70_003, generator=g).abs() * 14).long(), 0, 255).to(torch.uint8),
    ]
    batched = turbo_tans32_encode_batch(streams_in, num_lanes=32, table_log=10, backend="auto")
    assert len(batched) == len(streams_in)
    for raw, st in zip(streams_in, batched):
        ref = tans_encode_e8_codes(raw, num_lanes=32, table_log=10, backend="python_ref")
        dec = tans_decode_e8_codes(st, backend="cpu")
        assert torch.equal(dec, raw)
        assert torch.equal(st.bitstream_i32, ref.bitstream_i32)
        assert torch.equal(st.init_states_i32, ref.init_states_i32)
        assert st.payload_bits == ref.payload_bits


def test_turbo_tans32_throughput_exceeds_1m_symbols_per_sec() -> None:
    """Verify real CPU throughput exceeds 1,000,000+ symbols/sec and beats scalar `python_ref`."""
    g = torch.Generator(device="cpu").manual_seed(777)
    # 16 realistic 512x2048 e8_1p6bit expert code streams = 3.35M uint8 symbols
    codes_batch = [
        torch.clamp((torch.randn(209_716, generator=g).abs() * 18.0).long(), 0, 255).to(torch.uint8)
        for _ in range(16)
    ]
    total_syms = sum(int(c.numel()) for c in codes_batch)

    # Warmup
    _ = turbo_tans32_encode_batch(codes_batch[:2], backend="auto")

    t0 = time.perf_counter()
    streams = turbo_tans32_encode_batch(codes_batch, backend="auto")
    dt_turbo = max(1e-9, time.perf_counter() - t0)
    turbo_sym_per_sec = total_syms / dt_turbo

    # Measure scalar python_ref on first 4 streams & scale proportionally
    t0 = time.perf_counter()
    ref_4 = [tans_encode_e8_codes(c, backend="python_ref") for c in codes_batch[:4]]
    dt_ref_scaled = max(1e-9, (time.perf_counter() - t0) * 4.0)
    speedup = dt_ref_scaled / dt_turbo

    # Spot-check bit-exact decode & bitstream equality
    for raw, st, ref in zip(codes_batch[:4], streams[:4], ref_4):
        assert torch.equal(tans_decode_e8_codes(st, backend="cpu"), raw)
        assert torch.equal(st.bitstream_i32, ref.bitstream_i32)

    assert turbo_sym_per_sec >= 1_000_000.0, f"Expected >= 1M sym/s, got {turbo_sym_per_sec:,.0f}"
    assert speedup >= 2.0, f"Expected turbo batch tANS32 to beat python_ref (>=2x), got {speedup:.2f}x"


def test_turbo_tans32_validation_errors() -> None:
    with pytest.raises(ValueError, match="uint8"):
        turbo_tans32_encode(torch.zeros((32,), dtype=torch.int32))
    with pytest.raises(ValueError, match="empty"):
        turbo_tans32_encode(torch.empty((0,), dtype=torch.uint8))
    with pytest.raises(ValueError, match="power of 2"):
        turbo_tans32_encode(torch.zeros((32,), dtype=torch.uint8), num_lanes=24)
    with pytest.raises(ValueError, match="table_log"):
        turbo_tans32_encode(torch.zeros((32,), dtype=torch.uint8), table_log=15)
    with pytest.raises(ValueError, match="Unsupported backend"):
        turbo_tans32_encode(torch.zeros((32,), dtype=torch.uint8), backend="bogus")
    assert turbo_tans32_encode_batch([]) == []


# =============================================================================
# 3. Batched Blocked Super-Block Cholesky LDLQ Parity, Guard & Speedup
# =============================================================================


def _make_correlated_activations(
    n_tokens: int,
    n_cols: int,
    *,
    rank: int = 32,
    seed: int = 123,
) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    r = min(rank, n_cols // 2)
    proj = torch.randn((r, n_cols), generator=g) / math.sqrt(float(r))
    # Inject realistic channel-scale anisotropy
    ch_scale = torch.linspace(0.5, 2.5, n_cols)
    cal = (torch.randn((n_tokens, r), generator=g) @ proj + torch.randn((n_tokens, n_cols), generator=g) * 0.15) * ch_scale
    ev = (torch.randn((64, r), generator=g) @ proj + torch.randn((64, n_cols), generator=g) * 0.15) * ch_scale
    return cal, ev


@pytest.mark.parametrize("mode", ["e8_1p6bit", "e8_1bit", "e8_2bit"])
def test_turbo_ldlq_matches_single_matrix_oos_cosine_and_dequant_parity(mode: str) -> None:
    """Prove `turbo_ldlq_e8_quantize_batch` matches single-matrix `ldlq_e8_quantize` (`max_cos_diff <= 1e-3`)."""
    g = torch.Generator(device="cpu").manual_seed(42)
    b_exp, m_rows, n_cols = 6, 48, 128
    ws = [torch.randn((m_rows, n_cols), generator=g) * 0.12 for _ in range(b_exp)]
    acts, eval_acts = _make_correlated_activations(128, n_cols, rank=24, seed=42)

    ref_pkgs = [
        ldlq_e8_quantize(w, activations=acts, mode=mode, seed=2026)[0]
        for w in ws
    ]
    turbo_pkgs, turbo_recs, ctx, report = turbo_ldlq_e8_quantize_batch(
        ws,
        activations=acts,
        mode=mode,
        block_cols=32,
        seed=2026,
        safe_ldlq_guard=True,
        monotone_guard=True,
        return_reconstructed=True,
    )
    assert ctx is not None
    assert turbo_recs is not None
    assert report.ldlq_enabled is True
    assert report.ldlq_guard_triggered is False
    assert report.num_experts == b_exp
    assert report.m_weights_per_sec > 0.0

    max_cos_diff = 0.0
    for w, p_ref, p_tur, rec_fast in zip(ws, ref_pkgs, turbo_pkgs, turbo_recs):
        w_ref = ActivationWeightedE8Compressor.dequantize(p_ref)
        w_tur_dec = ActivationWeightedE8Compressor.dequantize(p_tur)

        # Fast return_reconstructed must agree with canonical ActivationWeightedE8Compressor.dequantize!
        assert float((w_tur_dec - rec_fast).abs().max().item()) < 5e-4

        y_true = eval_acts @ w.t()
        y_ref = eval_acts @ w_ref.t()
        y_tur = eval_acts @ w_tur_dec.t()
        cos_ref = float(F.cosine_similarity(y_true.reshape(-1), y_ref.reshape(-1), dim=0).item())
        cos_tur = float(F.cosine_similarity(y_true.reshape(-1), y_tur.reshape(-1), dim=0).item())
        max_cos_diff = max(max_cos_diff, abs(cos_tur - cos_ref))

    assert max_cos_diff <= 1e-3, f"mode={mode}: max_cos_diff={max_cos_diff:.6f} > 1e-3"


@pytest.mark.parametrize("block_cols", [8, 16, 32, 64])
def test_turbo_ldlq_block_cols_algebraic_equivalence(block_cols: int) -> None:
    """Blocked super-block LDLQ (`block_cols = 8/16/32/64`) must be algebraically equivalent."""
    g = torch.Generator(device="cpu").manual_seed(99)
    ws = [torch.randn((32, 128), generator=g) * 0.1 for _ in range(4)]
    acts, eval_acts = _make_correlated_activations(128, 128, rank=16, seed=99)

    pkgs_8, recs_8, ctx, _ = turbo_ldlq_e8_quantize_batch(
        ws, activations=acts, mode="e8_1p6bit", block_cols=8, return_reconstructed=True
    )
    pkgs_b, recs_b, _, rep_b = turbo_ldlq_e8_quantize_batch(
        ws, hessian_ctx=ctx, mode="e8_1p6bit", block_cols=block_cols, return_reconstructed=True
    )
    assert rep_b.block_cols == block_cols
    assert recs_8 is not None and recs_b is not None
    for w, r8, rb in zip(ws, recs_8, recs_b):
        yt = eval_acts @ w.t()
        c8 = float(F.cosine_similarity(yt.reshape(-1), (eval_acts @ r8.t()).reshape(-1), dim=0).item())
        cb = float(F.cosine_similarity(yt.reshape(-1), (eval_acts @ rb.t()).reshape(-1), dim=0).item())
        assert abs(c8 - cb) <= 1e-4


def test_turbo_ldlq_real_cpu_speedup_at_least_5x_and_oos_parity() -> None:
    """Measure real CPU wall-clock speedup (>= 5x!) vs single-matrix LDLQ with <= 1e-3 OOS cosine parity."""
    g = torch.Generator(device="cpu").manual_seed(321)
    b_exp, m_rows, n_cols = 16, 128, 512
    ws = [torch.randn((m_rows, n_cols), generator=g) * 0.1 for _ in range(b_exp)]
    acts, eval_acts = _make_correlated_activations(256, n_cols, rank=48, seed=321)

    # Single-matrix baseline: run 4 real matrices & scale to 16 (keeps test runtime crisp & honest!)
    t0 = time.perf_counter()
    ref_4 = [ldlq_e8_quantize(w, activations=acts, mode="e8_1p6bit", seed=2026)[0] for w in ws[:4]]
    dt_single_est = (time.perf_counter() - t0) * (b_exp / 4.0)

    # Batched turbo LDLQ across ALL 16 matrices simultaneously!
    t0 = time.perf_counter()
    turbo_pkgs, turbo_recs, _, rep = turbo_ldlq_e8_quantize_batch(
        ws,
        activations=acts,
        mode="e8_1p6bit",
        block_cols=32,
        seed=2026,
        safe_ldlq_guard=True,
        monotone_guard=True,
        return_reconstructed=True,
    )
    dt_turbo = max(1e-9, time.perf_counter() - t0)
    speedup = dt_single_est / dt_turbo
    assert turbo_recs is not None

    max_cos_diff = 0.0
    for w, p_ref, rec_tur in zip(ws[:4], ref_4, turbo_recs[:4]):
        w_ref = ActivationWeightedE8Compressor.dequantize(p_ref)
        yt = eval_acts @ w.t()
        cr = float(F.cosine_similarity(yt.reshape(-1), (eval_acts @ w_ref.t()).reshape(-1), dim=0).item())
        ct = float(F.cosine_similarity(yt.reshape(-1), (eval_acts @ rec_tur.t()).reshape(-1), dim=0).item())
        max_cos_diff = max(max_cos_diff, abs(ct - cr))

    assert max_cos_diff <= 1e-3, f"Expected max_cos_diff <= 1e-3, got {max_cos_diff:.6f}"
    assert speedup >= 5.0, f"Expected >= 5x CPU speedup vs single-matrix LDLQ, got {speedup:.2f}x (turbo={dt_turbo*1000:.1f}ms, single_est={dt_single_est*1000:.1f}ms)"
    assert rep.m_weights_per_sec > 0.5


def test_safe_ldlq_guard_and_monotone_mse_guarantee() -> None:
    """Verify `safe_ldlq_guard` disables rank-deficient LDLQ cleanly & `monotone_guard` never worsens MSE."""
    assert should_enable_ldlq(use_ldlq=None, safe_ldlq_guard=True, n_cal_tokens=64, n_cols=256) is False
    assert should_enable_ldlq(use_ldlq=None, safe_ldlq_guard=True, n_cal_tokens=128, n_cols=256) is True
    assert should_enable_ldlq(use_ldlq=True, safe_ldlq_guard=True, n_cal_tokens=8, n_cols=256) is True
    assert should_enable_ldlq(use_ldlq=False, safe_ldlq_guard=False, n_cal_tokens=1024, n_cols=256) is False

    g = torch.Generator(device="cpu").manual_seed(555)
    ws = [torch.randn((32, 256), generator=g) * 0.1 for _ in range(4)]
    few_acts = torch.randn((32, 256), generator=g)  # 32 < 256 // 2 = 128 -> triggers safe_ldlq_guard!

    pkgs_guarded, recs_guarded, ctx_guarded, rep_guarded = turbo_ldlq_e8_quantize_batch(
        ws, activations=few_acts, mode="e8_1p6bit", safe_ldlq_guard=True, return_reconstructed=True
    )
    assert rep_guarded.ldlq_enabled is False
    assert rep_guarded.ldlq_guard_triggered is True
    assert ctx_guarded is None
    assert recs_guarded is not None
    for p, rec in zip(pkgs_guarded, recs_guarded):
        w_dec = ActivationWeightedE8Compressor.dequantize(p)
        assert float((w_dec - rec).abs().max().item()) < 5e-4

    # Strict monotone Hessian-MSE guarantee vs plain E8 (even with strong correlation!)
    cal_acts, _ = _make_correlated_activations(256, 256, rank=16, seed=555)
    h_spd = compute_damped_activation_hessian(cal_acts, damp_ratio=0.01)
    pkgs_ldlq, recs_ldlq, _, rep_ldlq = turbo_ldlq_e8_quantize_batch(
        ws, activations=cal_acts, mode="e8_1p6bit", safe_ldlq_guard=True, monotone_guard=True, return_reconstructed=True
    )
    pkgs_plain, recs_plain, _, _ = turbo_ldlq_e8_quantize_batch(
        ws, activations=cal_acts, mode="e8_1p6bit", use_ldlq=False, return_reconstructed=True
    )
    assert rep_ldlq.ldlq_enabled is True
    assert recs_ldlq is not None and recs_plain is not None
    for w, r_ldlq, r_plain in zip(ws, recs_ldlq, recs_plain):
        m_ldlq = _eval_hessian_output_metrics(w, r_ldlq, hessian=h_spd)
        m_plain = _eval_hessian_output_metrics(w, r_plain, hessian=h_spd)
        assert m_ldlq["out_mse"] <= m_plain["out_mse"] * (1.0 + 1e-4)


def test_turbo_ldlq_edge_cases_and_extensions() -> None:
    """Cover variable row counts, non-power-of-2 width, zero rows, extreme outliers, SO(8), cubic_gamma, orbit_radii."""
    g = torch.Generator(device="cpu").manual_seed(808)
    # Non-multiple-of-8 width N=100, variable row counts (16, 24), all-zero row, extreme outlier
    w0 = torch.randn((16, 100), generator=g) * 0.1
    w0[0].zero_()
    w0[1, :8] = 5000.0
    w1 = torch.randn((24, 100), generator=g) * 0.1
    acts = torch.randn((64, 100), generator=g)
    q_so8 = build_golden_angle_so8_rotation(device="cpu", dtype=torch.float32)

    pkgs, recs, _, rep = turbo_ldlq_e8_quantize_batch(
        [w0, w1],
        activations=acts,
        mode="e8_1p6bit",
        block_cols=16,
        so8_rot_q=q_so8,
        cubic_gamma=0.03,
        max_col_scale_ratio=2.0,
        return_reconstructed=True,
    )
    assert rep.total_rows == 40
    assert recs is not None
    for p, rec in zip(pkgs, recs):
        w_dec = ActivationWeightedE8Compressor.dequantize(p)
        assert torch.isfinite(w_dec).all()
        assert float((w_dec - rec).abs().max().item()) < 1e-3
    assert float(recs[0][0].abs().max().item()) == 0.0

    # e8_1bit with orbit_radii="auto" and use_hadamard=False
    pkgs_1b, recs_1b, _, _ = turbo_ldlq_e8_quantize_batch(
        torch.stack([w1, w1 * 0.8], dim=0),
        activations=acts,
        mode="e8_1bit",
        use_hadamard=False,
        orbit_radii="auto",
        return_reconstructed=True,
    )
    assert recs_1b is not None
    for p, rec in zip(pkgs_1b, recs_1b):
        w_dec = ActivationWeightedE8Compressor.dequantize(p)
        assert float((w_dec - rec).abs().max().item()) < 5e-4

    # Input validation guards
    with pytest.raises(ValueError, match="Unsupported E8 mode"):
        turbo_ldlq_e8_quantize_batch([w0], activations=acts, mode="invalid")
    with pytest.raises(ValueError, match="multiple of 8"):
        turbo_ldlq_e8_quantize_batch([w0], activations=acts, block_cols=12)
    with pytest.raises(ValueError, match="at least one"):
        turbo_ldlq_e8_quantize_batch([], activations=acts)
    with pytest.raises(ValueError, match="requires"):
        turbo_ldlq_e8_quantize_batch([w0], use_ldlq=True)


# =============================================================================
# 4. Fast Parallel Streaming Multi-Expert Driver (`turbo_compress_cold_experts_batch`)
# =============================================================================


@pytest.mark.parametrize("e8_mode,core_mode", [("e8_1p6bit", "diagonal"), ("e8_1bit", "tucker")])
def test_turbo_compress_cold_experts_batch_32_experts_and_runtime_decode_parity(
    e8_mode: str,
    core_mode: str,
) -> None:
    """Batch 32 Cold experts end-to-end and verify canonical `dequantize_tans_e8_weight` reconstruction."""
    g = torch.Generator(device="cpu").manual_seed(9001)
    n_experts, m_rows, n_cols = 32, 64, 128

    # Realistic Cold MoE structure: shared mean + shared low-rank factors + expert-specific residual
    w_mean_true = torch.randn((m_rows, n_cols), generator=g) * 0.20
    u_true = torch.randn((m_rows, 8), generator=g) * 0.35
    v_true = torch.randn((n_cols, 8), generator=g) * 0.35
    experts_dict: dict[int, torch.Tensor] = {}
    for eid in range(n_experts):
        core = torch.randn((8,), generator=g) * 0.6
        res = torch.randn((m_rows, n_cols), generator=g) * 0.04
        experts_dict[eid] = w_mean_true + (u_true * core.unsqueeze(0)) @ v_true.t() + res

    acts, eval_acts = _make_correlated_activations(128, n_cols, rank=24, seed=9001)

    codec = BlackwellTurboE8Codec(block_cols=32, batch_size=32, tans_backend="auto")
    result = codec.compress_cold_experts_batch(
        experts_dict,
        e8_mode=e8_mode,
        shared_rank=8,
        core_mode=core_mode,
        activations=acts,
        eval_activations=eval_acts,
        seed=2026,
    )

    assert len(result.experts) == n_experts
    assert result.used_ldlq is True
    assert result.batch_size == 32
    assert result.m_weights_per_sec > 0.0
    assert result.tans_m_symbols_per_sec > 0.5
    assert result.compression_vs_bf16_x > 5.0
    assert result.mean_activation_output_cosine >= 0.96
    assert set(result.stage_timings_ms.keys()) == {
        "mean_ms", "basis_ms", "hessian_ms", "ldlq_e8_ms", "tans_ms", "eval_ms"
    }

    # Verify canonical reconstruction matches reported expert cosines!
    for eid in (0, 15, 31):
        w_rec = codec.reconstruct_cold_expert(result, eid)
        assert w_rec.shape == (m_rows, n_cols)
        assert torch.isfinite(w_rec).all()
        yt = eval_acts @ experts_dict[eid].t()
        yr = eval_acts @ w_rec.t()
        obs_cos = float(F.cosine_similarity(yt.reshape(-1), yr.reshape(-1), dim=0).item())
        assert abs(obs_cos - result.experts[eid].activation_output_cosine) <= 5e-4

        # Verify direct dequantize_tans_e8_weight works on the packed residual!
        res_dec = dequantize_tans_e8_weight(result.experts[eid].residual_tans_e8, backend="cpu")
        assert res_dec.shape == (m_rows, n_cols)


def test_turbo_cold_driver_matches_streaming_reference_compressor() -> None:
    """Verify `turbo_compress_cold_experts_batch` matches `StreamingCrossExpertE8TANSLDLQCompressor` OOS cosine."""
    from scripts.stream_compress_hf_model import StreamingCrossExpertE8TANSLDLQCompressor

    g = torch.Generator(device="cpu").manual_seed(4242)
    n_experts, m_rows, n_cols = 8, 64, 128
    w_mean = torch.randn((m_rows, n_cols), generator=g) * 0.18
    weights = [w_mean + torch.randn((m_rows, n_cols), generator=g) * 0.05 for _ in range(n_experts)]
    acts, eval_acts = _make_correlated_activations(128, n_cols, rank=24, seed=4242)

    ref_grp = StreamingCrossExpertE8TANSLDLQCompressor.compress_experts(
        list(range(n_experts)),
        lambda eid: weights[eid],
        e8_mode="e8_1p6bit",
        shared_rank=8,
        core_mode="diagonal",
        activations=acts,
        eval_activations=eval_acts,
        safe_ldlq_guard=True,
        device="cpu",
        seed=2026,
    )
    tur_res = turbo_compress_cold_experts_batch(
        lambda eid: weights[eid],
        expert_ids=list(range(n_experts)),
        e8_mode="e8_1p6bit",
        shared_rank=8,
        core_mode="diagonal",
        batch_size=8,
        block_cols=32,
        activations=acts,
        eval_activations=eval_acts,
        safe_ldlq_guard=True,
        device="cpu",
        seed=2026,
    )

    assert abs(tur_res.mean_activation_output_cosine - ref_grp.mean_activation_output_cosine) <= 1e-3
    assert abs(tur_res.effective_bits_per_weight - ref_grp.effective_bits_per_weight) <= 0.05

    # Verify both reconstruct identically via their respective canonical decoders
    w_ref0 = StreamingCrossExpertE8TANSLDLQCompressor.reconstruct_expert(ref_grp, 0)
    w_tur0 = reconstruct_turbo_cold_expert(tur_res, 0)
    yt = eval_acts @ weights[0].t()
    c_ref = float(F.cosine_similarity(yt.reshape(-1), (eval_acts @ w_ref0.t()).reshape(-1), dim=0).item())
    c_tur = float(F.cosine_similarity(yt.reshape(-1), (eval_acts @ w_tur0.t()).reshape(-1), dim=0).item())
    assert abs(c_tur - c_ref) <= 1e-3


def test_frontier_wallclock_projection_model() -> None:
    proj = estimate_frontier_compression_wallclock(measured_m_weights_per_sec=3.5, gpu_roofline_multiplier=30.0)
    assert proj["effective_m_weights_per_sec"] == 105.0
    assert proj["qwen4_35b_a3b_cold_total_min"] < 10.0
    assert proj["kimi_1t_cold_total_hours"] < 4.0


def test_compress_e8_weights_batch_with_turbo_tans_roundtrip() -> None:
    g = torch.Generator(device="cpu").manual_seed(77)
    ws = [torch.randn((32, 128), generator=g) * 0.1 for _ in range(4)]
    pkgs = [ActivationWeightedE8Compressor.compress(w, mode="e8_1p6bit", seed=2026) for w in ws]
    tans_pkgs = compress_e8_weights_batch_with_turbo_tans(pkgs, backend="auto")
    assert len(tans_pkgs) == len(pkgs)
    for p, tp in zip(pkgs, tans_pkgs):
        w_orig_dec = ActivationWeightedE8Compressor.dequantize(p)
        w_tans_dec = dequantize_tans_e8_weight(tp, backend="cpu")
        assert torch.equal(w_orig_dec, w_tans_dec)
