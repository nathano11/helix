"""Wave 22B tests: 100% GPU-Resident `tANS + E8-1p6bit` + Shared-Basis Zero-Bounce Blackwell MoE
Megakernel & Hot-Expert VRAM LRU Cache.

Runs strictly on CPU (`CUDA_VISIBLE_DEVICES=""`) verifying:
  1. Lazy `torch` / `triton` / `numpy` imports (pure-Python roofline & VRAM budget calculators run
     without loading heavy dependencies).
  2. Strict LF (`\\n`, zero `\\r`) line endings and zero unregistered `HELIX_*` tokens.
  3. 100% device-resident 32-way `tANS` decode: 0 bit errors vs `tans_decode_e8_codes` across
     single-chunk and multi-chunk streams with `device_bounce_count == 0` and `host_sync_calls == 0`
     (plus non-vacuous positive control proving `track_device_bounces()` catches forbidden calls).
  4. Exact `< 1e-4` parity vs real `PackedColdTANSE8MoEGroup` (`e8_1p6bit` diagonal & Tucker,
     `e8_1bit` diagonal) across direct GEMV, raw group, `GPUResidentTANSMoEGroup`, `HotExpertGPULRUCache`
     (`voronoi_i16` & `packed_u8`), `forward_routed_experts`, 1D/2D/3D shapes, BF16/FP32, and bias.
  5. Exact `< 1e-4` parity on standalone `PackedTANSE8Weight` across `PackedE8Weight` extensions
     (`cubic_gamma`, `tower_rank`, `so8_alignment`, `col_scales`, non-mult-8 pad, `orbit_radii`,
     `Spin(8)` octonion rotors, 1-bit zero-tile skip, and dual-lattice `tANS`).
  6. `HotExpertGPULRUCache`: strict O(1) LRU eviction semantics, fixed `vram_budget_bytes` cap,
     `>= 75%` hit rate on Zipf-1.2 routing over 256 experts, `steady_state_allocations == 0`,
     invariant `data_ptr()` across evictions, and `device_bounce_count == 0`.
  7. Fail-closed negative controls: NaN/Inf inputs, bad shapes, unknown expert ID, out-of-range
     `tANS` `init_states`, bit-flipped/truncated/non-zero-padded `bitstream_i32`, single-bit
     word-0 tamper checksum detection, and corrupted `decode_table_i32` / `lane_bit_offs_i64` /
     `lane_sym_counts_i32`.
  8. Full end-to-end `benchmark_gpu_resident_tans_moe()` verifying all gates including
     `measured_speedup_x >= 10.0` and RTX 5090 projected tok/s jump.
"""
from __future__ import annotations

import ast
from dataclasses import replace as dc_replace
from pathlib import Path
import re
import subprocess
import sys

import pytest
import torch
import torch.nn.functional as F

from qwen_learning.e8_lattice_compressor import ActivationWeightedE8Compressor
from qwen_learning.gpu_resident_tans_moe_megakernel import (
    DEFAULT_VRAM_CACHE_BUDGET_BYTES,
    VERSION,
    GPUResidentTANSMoEGroup,
    HotExpertGPULRUCache,
    TANSValidationError,
    benchmark_gpu_resident_tans_moe,
    decode_tans_stream_device_resident,
    estimate_lru_cache_capacity,
    estimate_rtx5090_tans_moe_roofline,
    generate_zipf_expert_trace,
    prepare_tans_stream_on_device,
    track_device_bounces,
    triton_gpu_tans_e8_1p6bit_gemv,
    validate_tans_stream,
    verify_prepared_stream_checksum,
)
from qwen_learning.tans_lattice_codec import (
    compress_e8_weight_with_tans,
    dequantize_tans_e8_weight,
    tans_decode_e8_codes,
    tans_encode_e8_codes,
)
from scripts.stream_compress_hf_model import StreamingCrossExpertE8TANSLDLQCompressor

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_real_cold_tans_group(
    *,
    num_experts: int = 12,
    out_features: int = 32,
    in_features: int = 64,
    shared_rank: int = 4,
    e8_mode: str = "e8_1p6bit",
    core_mode: str = "diagonal",
    seed: int = 2026,
):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    w_base = torch.randn((out_features, in_features), generator=gen, dtype=torch.float32) * 0.18
    u_true = torch.randn((out_features, shared_rank), generator=gen, dtype=torch.float32) * 0.25
    v_true = torch.randn((in_features, shared_rank), generator=gen, dtype=torch.float32) * 0.25
    ws = {}
    for eid in range(num_experts):
        if core_mode == "diagonal":
            c = torch.randn((shared_rank,), generator=gen, dtype=torch.float32) * 0.30
            delta = (u_true * c.unsqueeze(0)) @ v_true.T
        else:
            c = torch.randn((shared_rank, shared_rank), generator=gen, dtype=torch.float32) * 0.20
            delta = (u_true @ c) @ v_true.T
        ws[eid] = w_base + delta + torch.randn((out_features, in_features), generator=gen) * 0.04
    acts = torch.randn((24, in_features), generator=gen, dtype=torch.float32)
    return StreamingCrossExpertE8TANSLDLQCompressor.compress_experts(
        list(range(num_experts)),
        lambda eid: ws[eid],
        e8_mode=e8_mode,
        shared_rank=shared_rank,
        core_mode=core_mode,
        activations=acts,
        device="cpu",
        seed=seed,
    )


def test_lazy_torch_and_triton_imports_and_pure_python_roofline() -> None:
    """Importing gpu_resident_tans_moe_megakernel and running pure-Python roofline must NOT load torch/triton."""
    src_path = REPO_ROOT / "qwen_learning/gpu_resident_tans_moe_megakernel.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in ("torch", "triton", "numpy"), f"Eager import: {alias.name}"
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            assert node.module.split(".")[0] not in ("torch", "triton", "numpy"), f"Eager import: {node.module}"

    code = (
        "import sys; "
        "import qwen_learning.gpu_resident_tans_moe_megakernel as m; "
        "assert 'torch' not in sys.modules, 'torch was imported eagerly'; "
        "assert 'triton' not in sys.modules, 'triton was imported eagerly'; "
        "cap = m.estimate_lru_cache_capacity(vram_budget_bytes=256*1024*1024, out_features=512, padded_in_features=2048); "
        "assert cap['max_projection_slots'] >= 900 and cap['slot_compression_vs_bf16_x'] >= 7.5; "
        "probs = m.zipf_probabilities(256, alpha=1.2); "
        "assert abs(sum(probs) - 1.0) < 1e-12 and sum(probs[:64]) >= 0.75; "
        "rf = m.estimate_rtx5090_tans_moe_roofline(lru_hit_rate=0.82); "
        "assert rf['wave22b_cached_tok_s'] > 120.0 and rf['end_to_end_tok_s_speedup_vs_cpu_bounce_x'] > 100.0; "
        "tr = m.generate_zipf_expert_trace(256, num_dispatches=200, alpha=1.2, seed=7); "
        "assert len(tr) == 200 and min(tr) >= 0 and max(tr) < 256; "
        "assert 'torch' not in sys.modules and 'triton' not in sys.modules; "
        "assert m.VERSION.startswith('wave22b-gpu-resident-tans-moe-megakernel')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Lazy import check failed: stdout={proc.stdout!r}, stderr={proc.stderr!r}"


def test_strict_lf_and_zero_unregistered_helix_tokens() -> None:
    """Both Wave 22B files must use strict LF (zero CR) and zero unregistered HELIX_* tokens."""
    from qwen_learning.settings import REGISTRY

    registered = {entry["env"] for entry in REGISTRY}
    pat = re.compile(r"HELIX_[A-Z0-9_]+")

    for rel in (
        "qwen_learning/gpu_resident_tans_moe_megakernel.py",
        "tests/test_gpu_resident_tans_moe_megakernel.py",
    ):
        raw = (REPO_ROOT / rel).read_bytes()
        assert b"\r" not in raw, f"CR byte found in {rel}"
        assert raw.endswith(b"\n"), f"Missing trailing LF in {rel}"

    src_text = (REPO_ROOT / "qwen_learning/gpu_resident_tans_moe_megakernel.py").read_text(encoding="utf-8")
    unregistered = sorted({tok for tok in pat.findall(src_text) if tok not in registered})
    assert unregistered == [], f"Unregistered HELIX_* tokens found: {unregistered}"


def test_bounce_tracker_positive_control() -> None:
    """Prove `track_device_bounces()` actually detects forbidden `.cpu()`, `.numpy()`, `from_numpy()`, `.item()`."""
    t = torch.arange(8, dtype=torch.float32)
    with track_device_bounces() as b:
        _ = t.cpu()
        arr = t.numpy()
        _ = torch.from_numpy(arr.copy())
        _ = float(t[0].item())
    assert b.cpu_calls >= 1
    assert b.numpy_calls >= 1
    assert b.from_numpy_calls >= 1
    assert b.host_sync_calls >= 1
    assert b.device_bounce_count >= 3


def test_device_resident_tans_decode_bit_exact_and_zero_bounce() -> None:
    """32-way device-resident tANS decode must be 100% bit-exact with 0 device bounces and 0 host syncs."""
    gen = torch.Generator(device="cpu").manual_seed(1337)
    for n_sym in (1, 7, 32, 33, 410, 1639, 70000):
        codes = torch.randint(0, 243, (n_sym,), generator=gen, dtype=torch.uint8)
        stream = tans_encode_e8_codes(codes, num_lanes=32, table_log=10)
        ref = tans_decode_e8_codes(stream, backend="cpu")
        assert torch.equal(ref, codes)

        prep = prepare_tans_stream_on_device(stream, validate=True)
        out_buf = torch.empty((n_sym,), dtype=torch.uint8)
        orig_ptr = int(out_buf.data_ptr())

        # Hot decode path: strictly zero device bounces AND zero host syncs!
        with track_device_bounces() as b:
            decoded = decode_tans_stream_device_resident(stream, out_buf=out_buf, prepared=prep, validate=False)

        assert b.device_bounce_count == 0, f"Unexpected device bounce for n={n_sym}: {b.to_dict()}"
        assert b.host_sync_calls == 0, f"Unexpected host sync for n={n_sym}: {b.to_dict()}"
        assert decoded.device == stream.bitstream_i32.device
        assert int(out_buf.data_ptr()) == orig_ptr
        assert torch.equal(decoded, ref), f"Bit mismatch at n={n_sym}"

        # Integrity-audited decode also passes with zero device bounces
        with track_device_bounces() as b_val:
            dec_val = decode_tans_stream_device_resident(
                stream, prepared=prep, validate=True, max_symbol_value=242
            )
        assert b_val.device_bounce_count == 0
        assert torch.equal(dec_val, ref)


@pytest.mark.parametrize(
    ("e8_mode", "core_mode", "slot_format"),
    [
        ("e8_1p6bit", "diagonal", "voronoi_i16"),
        ("e8_1p6bit", "diagonal", "packed_u8"),
        ("e8_1p6bit", "tucker", "voronoi_i16"),
        ("e8_1bit", "diagonal", "packed_u8"),
    ],
)
def test_exact_parity_real_packed_cold_tans_moe_group(
    e8_mode: str,
    core_mode: str,
    slot_format: str,
) -> None:
    """Verify `< 1e-4` parity & `device_bounce_count == 0` against real `PackedColdTANSE8MoEGroup`."""
    raw_group = _make_real_cold_tans_group(
        num_experts=8,
        out_features=32,
        in_features=64,
        shared_rank=4,
        e8_mode=e8_mode,
        core_mode=core_mode,
        seed=2026,
    )
    gpu_group = GPUResidentTANSMoEGroup.from_packed_group(
        raw_group, device="cpu", validate_streams=True, verify_stream_integrity=True
    )
    cache = HotExpertGPULRUCache.for_group(gpu_group, max_slots=4, slot_format=slot_format)

    gen = torch.Generator(device="cpu").manual_seed(99)
    x_2d = torch.randn((3, 64), generator=gen, dtype=torch.float32)
    x_1d = x_2d[0]
    x_3d = torch.randn((2, 3, 64), generator=gen, dtype=torch.float32)
    bias = torch.randn((32,), generator=gen, dtype=torch.float32)

    for eid in (0, 3, 7):
        w_ref = StreamingCrossExpertE8TANSLDLQCompressor.reconstruct_expert(raw_group, eid)
        y_ref_2d = F.linear(x_2d, w_ref)
        y_ref_1d = F.linear(x_1d, w_ref)
        y_ref_3d = F.linear(x_3d, w_ref)
        y_ref_bias = F.linear(x_2d, w_ref, bias=bias)

        # 1. Direct prepared group GEMV
        y_dir, tel_dir = triton_gpu_tans_e8_1p6bit_gemv(
            x_2d, gpu_group, eid, validate_inputs=False, return_telemetry=True
        )
        assert tel_dir["device_bounce_count"] == 0
        assert tel_dir["kernel_host_sync_count"] == 0
        assert y_dir.device == x_2d.device and y_dir.dtype == x_2d.dtype
        assert float((y_dir - y_ref_2d).abs().max().item()) < 1e-4

        # 2. Raw PackedColdTANSE8MoEGroup GEMV (without GPUResidentTANSMoEGroup wrapper)
        y_raw, tel_raw = triton_gpu_tans_e8_1p6bit_gemv(
            x_2d, raw_group, eid, validate_inputs=False, return_telemetry=True
        )
        assert tel_raw["device_bounce_count"] == 0
        assert tel_raw["kernel_host_sync_count"] == 0
        assert float((y_raw - y_ref_2d).abs().max().item()) < 1e-4

        # 3. Cached MISS + HIT parity (via lru_cache arg and direct cache call), 1D / 3D / bias / BF16
        y_miss, tel_m = triton_gpu_tans_e8_1p6bit_gemv(
            x_2d, gpu_group, eid, lru_cache=cache, validate_inputs=False, return_telemetry=True
        )
        assert tel_m["cache_hit"] is False
        assert tel_m["device_bounce_count"] == 0
        assert tel_m["kernel_host_sync_count"] == 0
        assert float((y_miss - y_ref_2d).abs().max().item()) < 1e-4

        y_hit, tel_h = cache.forward_expert(
            gpu_group, eid, x_2d, validate_inputs=False, return_telemetry=True
        )
        assert tel_h["cache_hit"] is True
        assert tel_h["device_bounce_count"] == 0
        assert tel_h["kernel_host_sync_count"] == 0
        assert float((y_hit - y_ref_2d).abs().max().item()) < 1e-4

        y_1d = cache.forward_expert(gpu_group, eid, x_1d, validate_inputs=False)
        assert y_1d.shape == (32,) and float((y_1d - y_ref_1d).abs().max().item()) < 1e-4

        y_3d = cache.forward_expert(gpu_group, eid, x_3d, validate_inputs=False)
        assert y_3d.shape == (2, 3, 32) and float((y_3d - y_ref_3d).abs().max().item()) < 1e-4

        y_b = cache.forward_expert(gpu_group, eid, x_2d, bias=bias, validate_inputs=False)
        assert float((y_b - y_ref_bias).abs().max().item()) < 1e-4

        y_bf16 = cache.forward_expert(gpu_group, eid, x_2d.to(torch.bfloat16), validate_inputs=False)
        assert y_bf16.dtype == torch.bfloat16
        assert float((y_bf16.float() - F.linear(x_2d.to(torch.bfloat16).float(), w_ref)).abs().max().item()) < 5e-2

    # 4. Multi-expert weighted routed forward parity
    routed_ids = [0, 3, 5, 7]
    routed_w = [0.40, 0.30, 0.20, 0.10]
    y_routed, tel_r = cache.forward_routed_experts(
        gpu_group, x_2d, routed_ids, routed_w, validate_inputs=False, return_telemetry=True
    )
    y_routed_ref = sum(
        rw * F.linear(x_2d, StreamingCrossExpertE8TANSLDLQCompressor.reconstruct_expert(raw_group, eid))
        for eid, rw in zip(routed_ids, routed_w)
    )
    assert tel_r["device_bounce_count"] == 0
    assert tel_r["kernel_host_sync_count"] == 0
    assert float((y_routed - y_routed_ref).abs().max().item()) < 1e-4
    assert cache.stats()["steady_state_allocations"] == 0
    assert cache.stats()["slot_data_ptrs_unchanged"] is True


def test_standalone_packed_tans_e8_weight_extensions_parity() -> None:
    """Standalone `PackedTANSE8Weight` parity across cubic, tower, SO(8), Spin(8), zero-tile, and dual-lattice."""
    gen = torch.Generator(device="cpu").manual_seed(777)

    # Case 1: e8_1p6bit + cubic_gamma + tower + SO(8) + Hessian col_scales + non-mult-8 width (70 -> 128)
    w1 = torch.randn((32, 70), generator=gen, dtype=torch.float32) * 0.2
    acts1 = torch.randn((16, 70), generator=gen, dtype=torch.float32)
    pkg1 = ActivationWeightedE8Compressor.compress(
        w1,
        mode="e8_1p6bit",
        tower_rank=4,
        activations=acts1,
        use_hadamard=True,
        use_so8_alignment=True,
        cubic_gamma=0.03,
        seed=777,
    )
    tpkg1 = compress_e8_weight_with_tans(pkg1)
    x1 = torch.randn((2, 70), generator=gen, dtype=torch.float32)
    y1_ref = F.linear(x1, dequantize_tans_e8_weight(tpkg1))
    y1, tel1 = triton_gpu_tans_e8_1p6bit_gemv(x1, tpkg1, validate_inputs=False, return_telemetry=True)
    assert tel1["device_bounce_count"] == 0 and tel1["kernel_host_sync_count"] == 0
    assert float((y1 - y1_ref).abs().max().item()) < 1e-4

    # Case 2: e8_1bit + Spin(8) octonion rotors + zero-tile skip + orbit_radii + dual_lattice
    w2 = torch.randn((32, 128), generator=gen, dtype=torch.float32) * 0.2
    pkg2 = ActivationWeightedE8Compressor.compress(
        w2,
        mode="e8_1bit",
        tower_rank=0,
        use_hadamard=True,
        use_spin8_rotors=True,
        spin8_row_group_size=16,
        zero_tile_skip_ratio=0.5,
        orbit_radii="auto",
        dual_lattice_mode="e8_1bit",
        seed=888,
    )
    tpkg2 = compress_e8_weight_with_tans(pkg2)
    x2 = torch.randn((2, 128), generator=gen, dtype=torch.float32)
    y2_ref = F.linear(x2, dequantize_tans_e8_weight(tpkg2))
    y2, tel2 = triton_gpu_tans_e8_1p6bit_gemv(x2, tpkg2, validate_inputs=False, return_telemetry=True)
    assert tel2["device_bounce_count"] == 0 and tel2["kernel_host_sync_count"] == 0
    assert float((y2 - y2_ref).abs().max().item()) < 1e-4


def test_hot_expert_lru_cache_eviction_budget_and_zipf_zero_reallocation() -> None:
    """Verify strict O(1) LRU eviction order, VRAM budget cap, >= 75% Zipf hit rate, and 0 reallocations."""
    raw_group = _make_real_cold_tans_group(num_experts=6, out_features=32, in_features=64, shared_rank=4, seed=55)
    gpu_group = GPUResidentTANSMoEGroup.from_packed_group(raw_group, device="cpu")
    cache = HotExpertGPULRUCache.for_group(gpu_group, max_slots=2)
    x = torch.randn((1, 64))

    # Populate 0, then 1 -> touch 0 (so 1 is LRU) -> insert 2 (must evict 1, keep 0!)
    _, t0 = cache.forward_expert(gpu_group, 0, x, return_telemetry=True)
    _, t1 = cache.forward_expert(gpu_group, 1, x, return_telemetry=True)
    _, t0_hit = cache.forward_expert(gpu_group, 0, x, return_telemetry=True)
    _, t2 = cache.forward_expert(gpu_group, 2, x, return_telemetry=True)
    _, t0_still = cache.forward_expert(gpu_group, 0, x, return_telemetry=True)
    _, t1_evicted = cache.forward_expert(gpu_group, 1, x, return_telemetry=True)

    assert t0["cache_hit"] is False and t1["cache_hit"] is False
    assert t0_hit["cache_hit"] is True
    assert t2["cache_hit"] is False
    assert t0_still["cache_hit"] is True
    assert t1_evicted["cache_hit"] is False

    st = cache.stats()
    assert st["evictions"] == 2
    assert st["steady_state_allocations"] == 0
    assert st["slot_data_ptrs_unchanged"] is True
    assert st["within_vram_budget"] is True
    assert st["device_bounce_count"] == 0

    # Budget-derived max_slots obeys strict vram_budget_bytes
    tight_budget = cache.bytes_per_slot * 3 + 128
    budget_cache = HotExpertGPULRUCache.for_group(gpu_group, vram_budget_bytes=tight_budget)
    assert budget_cache.max_slots == 3
    assert budget_cache.pool_bytes <= tight_budget + budget_cache.raw_code_bytes


def test_fail_closed_negative_controls() -> None:
    """NaN/Inf inputs, unknown expert ID, bad budgets, and corrupted tANS streams must fail closed."""
    raw_group = _make_real_cold_tans_group(num_experts=6, out_features=32, in_features=64, shared_rank=4, seed=42)
    gpu_group = GPUResidentTANSMoEGroup.from_packed_group(raw_group, device="cpu")
    cache = HotExpertGPULRUCache.for_group(gpu_group, max_slots=3)
    x = torch.randn((2, 64))

    # 1. NaN / Inf / shape errors
    x_nan = x.clone()
    x_nan[1, 3] = float("nan")
    with pytest.raises(ValueError, match="NaN|Inf"):
        triton_gpu_tans_e8_1p6bit_gemv(x_nan, gpu_group, 0, validate_inputs=True)
    with pytest.raises(ValueError, match="NaN|Inf"):
        cache.forward_expert(gpu_group, 0, x_nan, validate_inputs=True)

    x_inf = x.clone()
    x_inf[0, 0] = float("-inf")
    with pytest.raises(ValueError, match="NaN|Inf"):
        triton_gpu_tans_e8_1p6bit_gemv(x_inf, gpu_group, 0, validate_inputs=True)

    with pytest.raises(ValueError):
        triton_gpu_tans_e8_1p6bit_gemv(torch.randn((2, 32)), gpu_group, 0)
    with pytest.raises(ValueError):
        triton_gpu_tans_e8_1p6bit_gemv(torch.tensor(1.0), gpu_group, 0)

    # 2. Unknown expert ID
    with pytest.raises(KeyError):
        triton_gpu_tans_e8_1p6bit_gemv(x, gpu_group, 999)
    with pytest.raises(KeyError):
        cache.forward_expert(gpu_group, 999, x)
    with pytest.raises(KeyError):
        cache.forward_routed_experts(gpu_group, x, [0, 999])

    # 3. Corrupted tANS streams (init_states, bitstream flip, non-zero pad, truncated, decode_table, offsets, counts)
    pe0 = gpu_group.get_expert(0)
    st0 = pe0.tans_pkg.tans_stream

    # Out-of-range positive and negative init_states
    bad_init_hi = st0.init_states_i32.clone()
    bad_init_hi[0, 0] = 1 << st0.table_log
    with pytest.raises(TANSValidationError):
        validate_tans_stream(dc_replace(st0, init_states_i32=bad_init_hi))

    bad_init_lo = st0.init_states_i32.clone()
    bad_init_lo[0, 3] = -1
    with pytest.raises(TANSValidationError):
        validate_tans_stream(dc_replace(st0, init_states_i32=bad_init_lo))

    # Tail payload word bit flip
    bad_bs = st0.bitstream_i32.clone()
    bad_bs[int(bad_bs.numel()) - 3] ^= 0x12345678
    with pytest.raises(TANSValidationError):
        validate_tans_stream(dc_replace(st0, bitstream_i32=bad_bs), verify_integrity=True)

    # Non-zero trailing pad word
    bad_pad = st0.bitstream_i32.clone()
    bad_pad[-1] = 1
    with pytest.raises(TANSValidationError):
        validate_tans_stream(dc_replace(st0, bitstream_i32=bad_pad))

    # Truncated bitstream
    with pytest.raises(TANSValidationError):
        validate_tans_stream(dc_replace(st0, bitstream_i32=st0.bitstream_i32[:3].clone()))

    # Single-bit word-0 tamper detected by device-resident 64-bit checksum
    orig_w0 = int(st0.bitstream_i32[0].item())
    st0.bitstream_i32[0] = orig_w0 ^ 1
    try:
        with pytest.raises(TANSValidationError):
            verify_prepared_stream_checksum(pe0.prepared_stream)
    finally:
        st0.bitstream_i32[0] = orig_w0

    # Corrupted decode_table transition >= table_size
    bad_tbl = st0.decode_table_i32.clone()
    bad_tbl[5] = (0xFFF << 12) | (0xA << 8) | 0x07
    with pytest.raises(TANSValidationError):
        validate_tans_stream(dc_replace(st0, decode_table_i32=bad_tbl))

    # Corrupted lane_sym_counts sum != num_symbols
    bad_cnts = st0.lane_sym_counts_i32.clone()
    bad_cnts[0, 0] += 1
    with pytest.raises(TANSValidationError):
        validate_tans_stream(dc_replace(st0, lane_sym_counts_i32=bad_cnts))

    # Corrupted negative lane_bit_offs
    bad_offs = st0.lane_bit_offs_i64.clone()
    bad_offs[0, 1] = -5
    with pytest.raises(TANSValidationError):
        validate_tans_stream(dc_replace(st0, lane_bit_offs_i64=bad_offs))

    # 4. Invalid cache budget / slots
    with pytest.raises(ValueError):
        HotExpertGPULRUCache(out_features=32, padded_in_features=64, max_slots=0)
    with pytest.raises(ValueError):
        HotExpertGPULRUCache(out_features=32, padded_in_features=64, vram_budget_bytes=0)
    with pytest.raises(ValueError):
        HotExpertGPULRUCache(out_features=32, padded_in_features=64, max_slots=100, vram_budget_bytes=1024)


def test_benchmark_gpu_resident_tans_moe_all_gates() -> None:
    """Full end-to-end Wave 22B Roofline, Parity, Zipf-1.2 LRU (>= 75% hit, >= 10x speedup), & Negative Controls."""
    rep = benchmark_gpu_resident_tans_moe(
        num_experts=256,
        out_features=64,
        in_features=128,
        shared_rank=8,
        cache_slots=80,
        zipf_alpha=1.2,
        num_dispatches=512,
        warmup_dispatches=160,
        e8_mode="e8_1p6bit",
        seed=2026,
        device="cpu",
    )
    assert rep["version"] == VERSION
    assert rep["all_gates_passed"] is True, f"Failed gates: {rep['gates']}, report={rep}"
    assert rep["parity"]["device_bounce_count"] == 0
    assert rep["parity"]["kernel_host_sync_count"] == 0
    assert rep["parity"]["max_abs_err"] < 1e-4
    assert rep["lru_cache"]["hit_rate"] >= 0.75
    assert rep["lru_cache"]["steady_state_allocations"] == 0
    assert rep["lru_cache"]["slot_data_ptrs_unchanged"] is True
    assert rep["timing"]["measured_speedup_x"] >= 10.0
    assert rep["rtx5090_roofline"]["wave22b_cached_tok_s"] > 100.0
    assert rep["rtx5090_roofline"]["end_to_end_tok_s_speedup_vs_cpu_bounce_x"] > 100.0
    assert rep["negative_controls"]["all_negative_controls_passed"] is True
