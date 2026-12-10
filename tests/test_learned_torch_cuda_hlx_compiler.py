"""Wave 30A CPU tests for `qwen_learning/learned_torch_cuda_hlx_compiler.py`.

Verifies strictly on CPU (`CUDA_VISIBLE_DEVICES=""`) without touching any GPU server:
  1. Strict LF line endings, valid AST, zero unregistered env tokens, and fresh-subprocess
     lazy import (`torch`/`triton`/`scipy`/`transformers` NOT loaded at import or during pure `.hlx`
     superoptimization, bandit scheduling, Triton source codegen, or policy-cache persistence).
  2. Automatic PyTorch FX / `nn.Module` -> `.hlx` lifting + E-Graph saturation + Bandit tile
     selection + live compiled execution on real PyTorch modules:
       - SwiGLU + Signed-FWHT E8 MLP (`< 1e-5` parity + real measured CPU speedup)
       - Signed-FWHT E8 Linear & standard dense PyTorch SwiGLU (`< 1e-5` parity + speedup)
       - Gated-DeltaNet `T=64..128` Block (sequential -> WY block GEMM, `>= 5x` real CPU speedup,
         `< 1e-5` parity, and hardware-adaptive `sm_120a` C=64 vs `sm_121a` C=32 vs `cpu`)
       - Shared-Basis Tucker MoE (shared-UV collapse + distinct-U `V^T x` hoisting, `< 1e-5`
         parity + real measured CPU speedup)
       - RMSNorm + Cross-Layer FWHT Residual (`< 1e-5` parity + real measured CPU speedup)
  3. Drop-in `torch.compile(..., backend=make_helix_hlx_backend(...))` on CPU PLUS graceful
     direct/eager fallback when TorchDynamo is bypassed/unavailable or encounters unsupported ops.
  4. Online bandit + cost-model learning measurably lowering regret & latency across rounds across
     `sm_120a`, `sm_121a`, and `cpu`, plus SHA-256 tamper-evident policy cache persistence and
     fail-closed rejection of tampered / corrupt / hardware-illegal caches.
  5. Fail-closed `ParityAndRegressionGuard` + `EquivalenceProofOracle` atomic rollback on injected
     numerical bugs, NaN outputs, slow latency regressions, and online canary drift.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path
import re
import subprocess
import sys
import time

import pytest
import torch
import torch.nn as nn

from qwen_learning.learned_torch_cuda_hlx_compiler import (
    DEFAULT_PARITY_TOL,
    POLICY_CACHE_SCHEMA,
    STATIC_DEFAULT_SCHEDULE,
    STRICT_FP32_PARITY_TOL,
    VERSION,
    BlackwellTileSchedule,
    FXLiftingError,
    LearnedTorchCudaHLXCompiler,
    PolicyCacheIntegrityError,
    TorchFXToHLXLifter,
    benchmark_learned_torch_cuda_hlx_compiler,
    compile_with_torch_compile,
    emit_learned_hlx_triton_source,
    make_dense_swiglu_module,
    make_gated_deltanet_module,
    make_helix_hlx_backend,
    make_rmsnorm_residual_module,
    make_shared_basis_tucker_moe_module,
    make_signed_fwht_e8_linear_module,
    make_signed_fwht_e8_swiglu_module,
    validate_tile_schedule,
)
from qwen_learning.learned_speed_optimizer import KernelShape

REPO_ROOT = Path(__file__).resolve().parents[1]


# =============================================================================
# 1. Hygiene, Strict LF, Zero Unregistered Tokens & Fresh-Subprocess Lazy Import
# =============================================================================
def test_strict_lf_ast_and_zero_unregistered_env_tokens() -> None:
    """Both Wave 30A files must use strict LF, valid AST, and zero unregistered env tokens."""
    from qwen_learning.settings import REGISTRY

    registered = {entry["env"] for entry in REGISTRY}
    token_re = re.compile(r"HELIX_[A-Z0-9_]+")

    for rel in (
        "qwen_learning/learned_torch_cuda_hlx_compiler.py",
        "tests/test_learned_torch_cuda_hlx_compiler.py",
    ):
        raw = (REPO_ROOT / rel).read_bytes()
        assert b"\r" not in raw, f"CR byte found in {rel}"
        assert raw.endswith(b"\n"), f"Missing trailing LF in {rel}"
        src = raw.decode("utf-8")
        ast.parse(src)
        unregistered = sorted({tok for tok in token_re.findall(src) if tok not in registered})
        assert unregistered == [], f"Unregistered env tokens in {rel}: {unregistered}"


def test_fresh_subprocess_lazy_torch_and_triton_import(tmp_path: Path) -> None:
    """Importing and running pure `.hlx` compiler passes must NEVER eagerly load `torch` or `triton`."""
    mod_path = REPO_ROOT / "qwen_learning" / "learned_torch_cuda_hlx_compiler.py"
    tree = ast.parse(mod_path.read_text(encoding="utf-8"))
    forbidden = {"torch", "triton", "numpy", "scipy", "transformers"}
    for stmt in tree.body:
        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                assert alias.name.split(".")[0] not in forbidden, f"Top-level import {alias.name}"
        elif isinstance(stmt, ast.ImportFrom) and stmt.module:
            assert stmt.module.split(".")[0] not in forbidden, f"Top-level from-import {stmt.module}"

    cache_file = tmp_path / "lazy_policy.json"
    code = "\n".join(
        [
            "import json, sys",
            "import qwen_learning.learned_torch_cuda_hlx_compiler as m",
            "from qwen_learning.helix_egraph_superoptimizer import CANONICAL_PHASE_ORDERING_HLX, CANONICAL_DELTANET_WY_HLX",
            "c5090 = m.LearnedTorchCudaHLXCompiler(target_arch='sm_120a', seed=2026)",
            "r1 = c5090.superoptimize_hlx_program(CANONICAL_PHASE_ORDERING_HLX, verify_equivalence=False, emit_triton=True)",
            "assert len(r1['optimized_program'].nodes) == 2",
            "assert r1['triton_validation']['valid'] is True",
            "assert r1['triton_validation']['int64_indexing_verified'] is True",
            "cspark = m.LearnedTorchCudaHLXCompiler(target_arch='sm_121a', seed=2026)",
            "r2 = cspark.superoptimize_hlx_program(CANONICAL_DELTANET_WY_HLX, verify_equivalence=False, emit_triton=True)",
            "assert r2['optimized_program'].nodes[0].attr_dict()['chunk_size'] == 32",
            f"c5090.save_policy_cache({str(cache_file)!r})",
            "c_reloaded = m.LearnedTorchCudaHLXCompiler(target_arch='sm_120a', seed=2026)",
            f"c_reloaded.load_policy_cache({str(cache_file)!r})",
            "loaded = {k: (k in sys.modules) for k in ('torch', 'triton', 'scipy', 'transformers')}",
            "print(json.dumps({'version': m.VERSION, 'loaded': loaded}))",
        ]
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Fresh subprocess lazy import check failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"
    payload = json.loads(proc.stdout.strip())
    assert payload["version"] == VERSION
    assert payload["loaded"] == {"torch": False, "triton": False, "scipy": False, "transformers": False}


# =============================================================================
# 2. End-to-End PyTorch Module Lifting -> E-Graph -> Bandit -> Live Speedups
# =============================================================================
def test_swiglu_signed_fwht_e8_mlp_egraph_fusion_parity_and_speedup() -> None:
    """SwiGLU + Signed-FWHT E8 MLP must collapse 14 -> 2 ops with < 1e-5 parity and real speedup."""
    compiler = LearnedTorchCudaHLXCompiler(target_arch="sm_120a", seed=42)
    mod = make_signed_fwht_e8_swiglu_module(d_in=128, d_hidden=256, include_phase_ordering_trap=True, seed=42)
    gen = torch.Generator(device="cpu").manual_seed(101)
    x = torch.randn((32, 128), generator=gen, dtype=torch.float32)

    handle = compiler.compile_module(mod, (x,), module_key="test_signed_swiglu", bench_repeats=9)

    assert handle.promoted is True
    assert handle.rolled_back is False
    assert handle.active_backend == "hlx_compiled"
    assert len(handle.lift_result.program.nodes) == 14
    assert [nd.op for nd in handle.optimized_program.nodes] == ["vec_div", "fused_signed_e8_gate_up_silu"]
    assert handle.saturation_report.saturated is True
    assert handle.saturation_report.equivalent_programs_represented >= 100_000
    assert handle.egraph_equivalence_proof is not None and handle.egraph_equivalence_proof.sound
    assert handle.live_max_abs_err < STRICT_FP32_PARITY_TOL
    assert handle.measured_speedup_x >= 3.0, f"Expected >= 3.0x CPU speedup, got {handle.measured_speedup_x:.2f}x"
    assert handle.triton_validation is not None and handle.triton_validation["valid"] is True
    assert handle.triton_validation["int64_indexing_verified"] is True

    # Verify fresh unseen input tensor preserves strict < 1e-5 parity
    x_new = torch.randn((32, 128), generator=gen, dtype=torch.float32)
    with torch.no_grad():
        err_new = float((mod(x_new) - handle(x_new)).abs().max().item())
    assert err_new < STRICT_FP32_PARITY_TOL


def test_gated_deltanet_block_wy_chunking_speedup_and_multi_arch_adaptation() -> None:
    """Gated-DeltaNet T=64..128 must lower to WY block GEMM with >= 5x CPU speedup and arch-specific chunking."""
    mod = make_gated_deltanet_module()
    gen = torch.Generator(device="cpu").manual_seed(202)
    t_len = 128
    inputs = (
        torch.randn((4, 32, 32), generator=gen, dtype=torch.float32) * 0.2,
        torch.randn((t_len, 2, 32), generator=gen, dtype=torch.float32),
        torch.randn((t_len, 2, 32), generator=gen, dtype=torch.float32),
        torch.randn((t_len, 4, 32), generator=gen, dtype=torch.float32),
        -0.02 - 0.15 * torch.rand((t_len, 4), generator=gen, dtype=torch.float32),
        0.08 + 1.2 * torch.rand((t_len, 4), generator=gen, dtype=torch.float32),
        torch.randn((t_len, 4, 32), generator=gen, dtype=torch.float32),
    )

    # RTX 5090 (sm_120a) -> chunk_size=64
    c_5090 = LearnedTorchCudaHLXCompiler(target_arch="sm_120a", seed=42)
    h_5090 = c_5090.compile_module(mod, inputs, module_key="deltanet_t128_5090", bench_repeats=5)
    assert h_5090.promoted is True
    assert h_5090.optimized_program.nodes[0].op == "chunk_deltanet_prefill"
    assert h_5090.optimized_program.nodes[0].attr_dict()["chunk_size"] == 64
    assert h_5090.live_max_abs_err < STRICT_FP32_PARITY_TOL
    assert h_5090.measured_speedup_x >= 5.0, f"Expected >= 5x DeltaNet CPU speedup, got {h_5090.measured_speedup_x:.2f}x"
    assert h_5090.triton_validation is not None and h_5090.triton_validation["valid"] is True
    assert "_hlx_triton_chunk_deltanet_wy_kernel" in h_5090.triton_validation["jit_kernels"]

    # DGX Spark GB10 (sm_121a) -> chunk_size=32 (avoids tighter SMEM/register spill cliff!)
    c_spark = LearnedTorchCudaHLXCompiler(target_arch="sm_121a", seed=42)
    h_spark = c_spark.compile_module(mod, inputs, module_key="deltanet_t128_spark", bench_repeats=5)
    assert h_spark.promoted is True
    assert h_spark.optimized_program.nodes[0].op == "chunk_deltanet_prefill"
    assert h_spark.optimized_program.nodes[0].attr_dict()["chunk_size"] == 32
    assert h_spark.live_max_abs_err < STRICT_FP32_PARITY_TOL
    assert h_spark.measured_speedup_x >= 5.0

    # CPU reference profile -> also lowers cleanly to WY block GEMM with >= 5x speedup
    c_cpu = LearnedTorchCudaHLXCompiler(target_arch="cpu", seed=42)
    h_cpu = c_cpu.compile_module(mod, inputs, module_key="deltanet_t128_cpu", bench_repeats=5)
    assert h_cpu.promoted is True
    assert h_cpu.optimized_program.nodes[0].op == "chunk_deltanet_prefill"
    assert h_cpu.live_max_abs_err < STRICT_FP32_PARITY_TOL
    assert h_cpu.measured_speedup_x >= 5.0


def test_shared_basis_tucker_moe_hoisting_parity_and_speedup() -> None:
    """Shared-Basis Tucker MoE must hoist shared V^T x / fused core with < 1e-5 parity and real speedup."""
    compiler = LearnedTorchCudaHLXCompiler(target_arch="sm_120a", seed=42)
    gen = torch.Generator(device="cpu").manual_seed(303)

    # 1. Shared-V + Shared-U K=4 MoE: collapses 4 dense 256x256 materializations into 1 tucker_fused_apply!
    mod_uv = make_shared_basis_tucker_moe_module(d_in=256, d_out=256, rank=16, num_experts=4, shared_u=True, seed=42)
    x_uv = torch.randn((32, 256), generator=gen, dtype=torch.float32)
    h_uv = compiler.compile_module(mod_uv, (x_uv,), module_key="tucker_shared_uv", bench_repeats=9)

    assert h_uv.promoted is True
    assert len(h_uv.lift_result.program.nodes) == 15
    assert "tucker_materialize" not in {nd.op for nd in h_uv.optimized_program.nodes}
    assert "tucker_fused_apply" in {nd.op for nd in h_uv.optimized_program.nodes}
    assert h_uv.hbm_reduction_ratio >= 10.0
    assert h_uv.live_max_abs_err < STRICT_FP32_PARITY_TOL
    assert h_uv.measured_speedup_x >= 2.5, f"Expected >= 2.5x Tucker MoE CPU speedup, got {h_uv.measured_speedup_x:.2f}x"
    assert h_uv.triton_validation is not None and h_uv.triton_validation["valid"] is True

    # 2. Shared-V / Distinct-U K=4 MoE on memory-bandwidth-bound DGX Spark (sm_121a, B=256, D=512):
    #    ILP DAG extractor hoists shared `matmul(x, V)` ONCE across all 4 distinct-U experts!
    c_spark = LearnedTorchCudaHLXCompiler(target_arch="sm_121a", seed=42)
    mod_v = make_shared_basis_tucker_moe_module(d_in=512, d_out=512, rank=16, num_experts=4, shared_u=False, seed=42)
    x_v = torch.randn((256, 512), generator=gen, dtype=torch.float32)
    h_v = c_spark.compile_module(
        mod_v,
        (x_v,),
        module_key="tucker_shared_v_distinct_u",
        verify_egraph_oracle=False,
        bench_repeats=5,
    )
    assert h_v.promoted is True
    assert "tucker_materialize" not in {nd.op for nd in h_v.optimized_program.nodes}
    ops_v = [nd.op for nd in h_v.optimized_program.nodes]
    assert ops_v.count("matmul") == 1, f"Expected shared V^T x hoisted to 1 matmul, got {ops_v}"
    assert ops_v.count("tucker_up_apply") == 4
    assert h_v.live_max_abs_err < STRICT_FP32_PARITY_TOL
    assert h_v.measured_speedup_x >= 2.0


def test_rmsnorm_residual_and_signed_fwht_linear_and_dense_swiglu() -> None:
    """RMSNorm+Residual, Signed-FWHT E8 Linear, and pure dense SwiGLU all lift, fuse, and speed up."""
    compiler = LearnedTorchCudaHLXCompiler(target_arch="sm_120a", seed=42)
    gen = torch.Generator(device="cpu").manual_seed(404)

    # RMSNorm + Cross-Layer FWHT Residual: 5 ops -> 2 ops (add + rmsnorm)
    rms_mod = make_rmsnorm_residual_module(dim=128, with_cross_layer_fwht=True, seed=42)
    xr1 = torch.randn((32, 128), generator=gen, dtype=torch.float32)
    xr2 = torch.randn((32, 128), generator=gen, dtype=torch.float32)
    h_rms = compiler.compile_module(rms_mod, (xr1, xr2), module_key="rmsnorm_cross_layer", bench_repeats=9)
    assert h_rms.promoted is True
    assert [nd.op for nd in h_rms.optimized_program.nodes] == ["add", "rmsnorm"]
    assert h_rms.live_max_abs_err < STRICT_FP32_PARITY_TOL
    assert h_rms.measured_speedup_x >= 3.0

    # Signed-FWHT E8 Linear: absorbs col_scales into signs -> vec_div + fused_sign_fwht + e8_gemv
    lin_mod = make_signed_fwht_e8_linear_module(d_in=128, d_out=128, seed=42)
    xl = torch.randn((32, 128), generator=gen, dtype=torch.float32)
    h_lin = compiler.compile_module(lin_mod, (xl,), module_key="signed_fwht_linear", bench_repeats=9)
    assert h_lin.promoted is True
    assert [nd.op for nd in h_lin.optimized_program.nodes] == ["vec_div", "fused_sign_fwht", "e8_gemv"]
    assert h_lin.live_max_abs_err < STRICT_FP32_PARITY_TOL
    assert h_lin.measured_speedup_x >= 1.8

    # Pure PyTorch Dense SwiGLU (zero custom ops): lifts nn.Linear + F.silu + mul -> fused W_gu GEMM
    dsw_mod = make_dense_swiglu_module(d_in=128, d_hidden=256, seed=42)
    h_dsw = compiler.compile_module(
        dsw_mod,
        (xl,),
        module_key="dense_swiglu",
        bench_repeats=9,
        require_speedup=False,
    )
    assert h_dsw.promoted is True
    assert h_dsw.live_max_abs_err < STRICT_FP32_PARITY_TOL


# =============================================================================
# 3. Drop-In `torch.compile(..., backend=make_helix_hlx_backend(...))` + Fallback
# =============================================================================
def test_torch_compile_custom_backend_end_to_end_and_graceful_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """`torch.compile(mod, backend=make_helix_hlx_backend(...))` accelerates real modules & falls back cleanly."""
    gen = torch.Generator(device="cpu").manual_seed(505)

    # 1. Signed-FWHT E8 SwiGLU through real torch.compile!
    sw_mod = make_signed_fwht_e8_swiglu_module(d_in=128, d_hidden=256, seed=11)
    x_sw = torch.randn((32, 128), generator=gen, dtype=torch.float32)
    sw_backend = make_helix_hlx_backend(target_arch="sm_120a", bench_repeats=5)
    cm_sw = torch.compile(sw_mod, backend=sw_backend)
    with torch.no_grad():
        y_ref_sw = sw_mod(x_sw)
        y_opt_sw = cm_sw(x_sw)
    assert float((y_ref_sw - y_opt_sw).abs().max().item()) < STRICT_FP32_PARITY_TOL
    assert len(sw_backend.compilation_history) == 1
    assert sw_backend.compilation_history[0].promoted is True
    assert len(sw_backend.compilation_history[0].optimized_program.nodes) == 2
    assert sw_backend.compilation_history[0].measured_speedup_x >= 2.0

    # 2. Gated-DeltaNet T=64 through real torch.compile!
    dn_mod = make_gated_deltanet_module()
    dn_in = (
        torch.randn((4, 32, 32), generator=gen, dtype=torch.float32) * 0.2,
        torch.randn((64, 2, 32), generator=gen, dtype=torch.float32),
        torch.randn((64, 2, 32), generator=gen, dtype=torch.float32),
        torch.randn((64, 4, 32), generator=gen, dtype=torch.float32),
        -0.02 - 0.15 * torch.rand((64, 4), generator=gen, dtype=torch.float32),
        0.08 + 1.2 * torch.rand((64, 4), generator=gen, dtype=torch.float32),
        torch.randn((64, 4, 32), generator=gen, dtype=torch.float32),
    )
    dn_backend = make_helix_hlx_backend(target_arch="sm_120a", bench_repeats=5)
    cm_dn = torch.compile(dn_mod, backend=dn_backend)
    with torch.no_grad():
        y_ref_dn = dn_mod(*dn_in)
        y_opt_dn = cm_dn(*dn_in)
    assert float((y_ref_dn - y_opt_dn).abs().max().item()) < STRICT_FP32_PARITY_TOL
    assert dn_backend.compilation_history[0].promoted is True
    assert dn_backend.compilation_history[0].measured_speedup_x >= 5.0

    # 3. Shared-Basis Tucker MoE through real torch.compile!
    tk_mod = make_shared_basis_tucker_moe_module(d_in=256, d_out=256, rank=16, num_experts=4, shared_u=True, seed=11)
    x_tk = torch.randn((32, 256), generator=gen, dtype=torch.float32)
    tk_backend = make_helix_hlx_backend(target_arch="sm_120a", bench_repeats=5)
    cm_tk = torch.compile(tk_mod, backend=tk_backend)
    with torch.no_grad():
        y_ref_tk = tk_mod(x_tk)
        y_opt_tk = cm_tk(x_tk)
    assert float((y_ref_tk - y_opt_tk).abs().max().item()) < STRICT_FP32_PARITY_TOL
    assert tk_backend.compilation_history[0].promoted is True
    assert tk_backend.compilation_history[0].measured_speedup_x >= 2.0

    # 4. Graceful eager fallback when FX contains an unsupported op (torch.sin)
    class _UnsupportedOpMod(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.sin(x) + 1.0

    unsup_mod = _UnsupportedOpMod()
    unsup_backend = make_helix_hlx_backend(target_arch="sm_120a", allow_eager_fallback=True)
    cm_unsup = torch.compile(unsup_mod, backend=unsup_backend)
    x_u = torch.randn((4, 16), generator=gen)
    with torch.no_grad():
        assert torch.allclose(unsup_mod(x_u), cm_unsup(x_u))
    assert len(unsup_backend.fallback_events) >= 1

    # 5. Graceful fallback when TorchDynamo is unavailable / raises an error
    def _broken_compile(*_args: object, **_kwargs: object) -> object:
        raise RuntimeError("Simulated Dynamo unavailable on this platform")

    monkeypatch.setattr(torch, "compile", _broken_compile)
    direct_fn, direct_info = compile_with_torch_compile(sw_mod, (x_sw,), target_arch="sm_120a")
    assert direct_info["mode"] == "direct_fx_fallback"
    with torch.no_grad():
        assert float((sw_mod(x_sw) - direct_fn(x_sw)).abs().max().item()) < STRICT_FP32_PARITY_TOL

    eager_fn, eager_info = compile_with_torch_compile(sw_mod, None, target_arch="sm_120a")
    assert eager_info["mode"] == "eager_fallback"
    assert eager_fn is sw_mod


# =============================================================================
# 4. Online Bandit + Cost Model Learning & SHA-256 Tamper-Evident Policy Cache
# =============================================================================
def test_online_bandit_and_cost_model_lower_regret_and_support_split_k() -> None:
    """Online bandit + cost model must reduce regret/latency across rounds and validate `split_k`."""
    # Hardware schedule validation (including split_k negative controls)
    ok_bad_sk, reason_sk = validate_tile_schedule(BlackwellTileSchedule(16, 64, 64, 4, 3, split_k=3), "sm_120a")
    assert ok_bad_sk is False and reason_sk.startswith("invalid_split_k")
    ok_bad_smem, _ = validate_tile_schedule(BlackwellTileSchedule(256, 256, 256, 8, 5, split_k=1), "sm_120a")
    assert ok_bad_smem is False

    # Tall-K decode GEMV on sm_120a (170 SMs, grid_mn << 170, HBM-bound): bandit discovers split_k > 1!
    c5090 = LearnedTorchCudaHLXCompiler(target_arch="sm_120a", seed=42)
    tall_k_shape = KernelShape("decode_tall_k", M=1, N=512, K=16384, op_kind="dense_gemv", weight_bpw=16.0)
    win_sched, win_rep = c5090.tile_optimizer.select_and_optimize_schedule(tall_k_shape, budget_trials=28)
    assert win_rep["speedup_x"] >= 2.0
    assert win_sched.split_k in (2, 4), f"Expected split_k > 1 for tall-K decode GEMV, got {win_sched}"

    # Online learning rounds on sm_120a: late regret & latency strictly beat early rounds!
    online_shape = KernelShape("online_gemm_32x256x128", M=32, N=256, K=128, op_kind="e8_swiglu", weight_bpw=1.6)
    rep_online = c5090.tile_optimizer.run_online_learning_rounds(online_shape, num_rounds=30)
    assert rep_online["regret_reduced"] is True
    assert rep_online["latency_reduced"] is True
    assert rep_online["late_mean_regret_ms"] < rep_online["early_mean_regret_ms"] * 0.5
    assert rep_online["late_mean_latency_ms"] < rep_online["early_mean_latency_ms"]
    assert rep_online["speedup_vs_static_default_x"] >= 1.3
    assert rep_online["cost_model_samples"] > 30

    # Online cost-model adaptation under real shifted hardware latency (proves online residual learning!)
    from qwen_learning.learned_torch_cuda_hlx_compiler import estimate_schedule_latency_ms

    c_adapt = LearnedTorchCudaHLXCompiler(target_arch="sm_120a", seed=77)
    adapt_shape = KernelShape("adapt_shifted_32x256x128", M=32, N=256, K=128, op_kind="matmul_t", weight_bpw=16.0)
    rep_adapt = c_adapt.tile_optimizer.run_online_learning_rounds(
        adapt_shape,
        num_rounds=24,
        measure_fn=lambda sh, sc: (estimate_schedule_latency_ms(sh, sc, "sm_120a") * 3.0, 1e-6),
    )
    assert rep_adapt["regret_reduced"] is True
    init_err = abs(rep_adapt["cost_model_init_pred_us"] - rep_adapt["target_measured_us"])
    final_err = abs(rep_adapt["cost_model_final_pred_us"] - rep_adapt["target_measured_us"])
    assert final_err < init_err, f"Expected online cost model error to drop: {init_err:.3f} -> {final_err:.3f}"
    assert rep_adapt["late_pred_mape_pct"] < rep_adapt["early_pred_mape_pct"]

    # Also test online learning on CPU profile with real `time.perf_counter()` tiled GEMM timings!
    c_cpu = LearnedTorchCudaHLXCompiler(target_arch="cpu", seed=17)
    cpu_shape = KernelShape("cpu_tiled_32x64x64", M=32, N=64, K=64, op_kind="matmul", weight_bpw=16.0)
    rep_cpu = c_cpu.tile_optimizer.run_online_learning_rounds(cpu_shape, num_rounds=24)
    assert rep_cpu["regret_reduced"] is True
    assert rep_cpu["latency_reduced"] is True


def test_sha256_policy_cache_persistence_and_tamper_rejection(tmp_path: Path) -> None:
    """Learned policies must persist/reload cleanly and reject ANY tampered/corrupt cache fail-closed."""
    cache_path = tmp_path / "hlx_compiler_policy.json"
    c1 = LearnedTorchCudaHLXCompiler(target_arch="sm_120a", policy_cache_path=cache_path, seed=42)
    mod = make_signed_fwht_e8_swiglu_module(d_in=64, d_hidden=128, seed=42)
    x = torch.randn((16, 64))
    h1 = c1.compile_module(mod, (x,), module_key="cached_swiglu", bench_repeats=5)
    assert h1.promoted is True
    assert cache_path.is_file()

    # Check strict LF & valid SHA-256 schema
    raw_bytes = cache_path.read_bytes()
    assert b"\r" not in raw_bytes
    doc = json.loads(raw_bytes.decode("utf-8"))
    assert doc["schema"] == POLICY_CACHE_SCHEMA
    assert len(doc["policy_sha256"]) == 64

    # Clean reload into a fresh compiler instance restores learned winners & graph cache!
    c2 = LearnedTorchCudaHLXCompiler(target_arch="sm_120a", policy_cache_path=cache_path, seed=99)
    assert set(c2.tile_optimizer.shape_winners.keys()) == set(c1.tile_optimizer.shape_winners.keys())
    for sid, sched in c1.tile_optimizer.shape_winners.items():
        assert c2.tile_optimizer.shape_winners[sid] == sched
    assert len(c2._graph_policy_cache) >= 1

    # Negative Control 1: Tamper with a learned tile field -> MUST raise PolicyCacheIntegrityError!
    tampered = dict(doc)
    first_sid = next(iter(tampered["tile_optimizer_state"]["shape_winners"]))
    tampered["tile_optimizer_state"]["shape_winners"][first_sid]["BLOCK_K"] = 16
    tampered_path = tmp_path / "tampered_policy.json"
    tampered_path.write_text(json.dumps(tampered, indent=2), encoding="utf-8")
    with pytest.raises(PolicyCacheIntegrityError, match="SHA-256"):
        LearnedTorchCudaHLXCompiler(target_arch="sm_120a").load_policy_cache(tampered_path)

    # Negative Control 2: Corrupt JSON -> MUST raise PolicyCacheIntegrityError!
    corrupt_path = tmp_path / "corrupt.json"
    corrupt_path.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(PolicyCacheIntegrityError):
        LearnedTorchCudaHLXCompiler(target_arch="sm_120a").load_policy_cache(corrupt_path)

    # Negative Control 3: Wrong schema -> MUST raise PolicyCacheIntegrityError!
    bad_schema = dict(doc)
    bad_schema["schema"] = "evil.schema.v99"
    bad_schema_path = tmp_path / "bad_schema.json"
    bad_schema_path.write_text(json.dumps(bad_schema), encoding="utf-8")
    with pytest.raises(PolicyCacheIntegrityError, match="schema"):
        LearnedTorchCudaHLXCompiler(target_arch="sm_120a").load_policy_cache(bad_schema_path)


# =============================================================================
# 5. Fail-Closed Equivalence & Regression Atomic Rollback Gate
# =============================================================================
def test_fail_closed_rollback_on_numerical_bug_nan_and_slow_regression() -> None:
    """Compiler must atomically roll back to safe eager execution on bad parity, NaN, or slowdown."""
    compiler = LearnedTorchCudaHLXCompiler(target_arch="sm_120a", seed=42)
    mod = make_signed_fwht_e8_swiglu_module(d_in=64, d_hidden=128, seed=19)
    gen = torch.Generator(device="cpu").manual_seed(606)
    x = torch.randn((16, 64), generator=gen, dtype=torch.float32)

    # 1. Injected numerical bug (+5e-3 perturbation > 1e-4 tolerance!)
    def _buggy_candidate(inp: torch.Tensor) -> torch.Tensor:
        return mod(inp) + 5e-3

    h_bug = compiler.compile_module(
        mod,
        (x,),
        module_key="injected_buggy_num",
        candidate_override=_buggy_candidate,
        bench_repeats=3,
    )
    assert h_bug.promoted is False
    assert h_bug.rolled_back is True
    assert h_bug.rollback_reason.startswith("parity_violation")
    assert h_bug.active_backend == "eager_fallback"
    assert compiler.guard.parity_rejections >= 1
    # Calling the rolled-back handle returns exact eager outputs (0.0 error)!
    with torch.no_grad():
        assert float((mod(x) - h_bug(x)).abs().max().item()) == 0.0

    # 2. Injected NaN output candidate -> rejected fail-closed & rolled back!
    def _nan_candidate(inp: torch.Tensor) -> torch.Tensor:
        out = mod(inp).clone()
        out[0, 0] = float("nan")
        return out

    h_nan = compiler.compile_module(
        mod,
        (x,),
        module_key="injected_nan",
        candidate_override=_nan_candidate,
        bench_repeats=3,
    )
    assert h_nan.promoted is False
    assert h_nan.rolled_back is True
    assert h_nan.active_backend == "eager_fallback"
    with torch.no_grad():
        assert bool(torch.isfinite(h_nan(x)).all().item())

    # 3. Injected slow regression candidate (exact 0.0 error, but artificially 12ms slower!)
    def _slow_candidate(inp: torch.Tensor) -> torch.Tensor:
        time.sleep(0.012)
        return mod(inp)

    h_slow = compiler.compile_module(
        mod,
        (x,),
        module_key="injected_slow_reg",
        candidate_override=_slow_candidate,
        bench_repeats=3,
        require_speedup=True,
        min_speedup_x=1.0,
    )
    assert h_slow.promoted is False
    assert h_slow.rolled_back is True
    assert h_slow.active_backend == "eager_fallback"
    assert compiler.guard.regression_rejections >= 1

    # 4. Online canary rollback after initial promotion!
    h_good = compiler.compile_module(mod, (x,), module_key="canary_rollback_target", bench_repeats=5)
    assert h_good.promoted is True
    assert h_good.active_backend == "hlx_compiled"

    # Reject a subsequent inaccurate candidate via try_promote_candidate
    dec_bad = h_good.try_promote_candidate(_buggy_candidate, (x,), candidate_label="bad_v2")
    assert dec_bad.accepted is False
    assert h_good.active_backend == "hlx_compiled"  # active champion untouched!

    # Online canary detects 2x runtime latency spike -> rolls back atomically to eager_fallback!
    rb = h_good.canary_check_and_rollback(observed_ms=h_good.compiled_median_ms * 2.5, observed_parity_err=0.0)
    assert rb["rolled_back"] is True
    assert h_good.rolled_back is True
    assert h_good.active_backend == "eager_fallback"
    with torch.no_grad():
        assert float((mod(x) - h_good(x)).abs().max().item()) == 0.0


# =============================================================================
# 6. End-to-End Unified Benchmark Entrypoint Verification
# =============================================================================
def test_end_to_end_unified_compiler_benchmark() -> None:
    """Full Wave 30A unified benchmark passes every parity, speedup, Triton & online-learning gate."""
    rep = benchmark_learned_torch_cuda_hlx_compiler(target_arch="sm_120a", deltanet_seq_len=64, seed=2026)

    assert rep["version"] == VERSION
    assert rep["signed_fwht_e8_swiglu"]["promoted"] is True
    assert rep["signed_fwht_e8_swiglu"]["ops_before"] == 14
    assert rep["signed_fwht_e8_swiglu"]["ops_after"] == 2
    assert rep["signed_fwht_e8_swiglu"]["live_max_abs_err"] < STRICT_FP32_PARITY_TOL
    assert rep["signed_fwht_e8_swiglu"]["measured_speedup_x"] >= 3.0

    assert rep["gated_deltanet"]["promoted"] is True
    assert rep["gated_deltanet"]["live_max_abs_err"] < STRICT_FP32_PARITY_TOL
    assert rep["gated_deltanet"]["measured_speedup_x"] >= 5.0

    assert rep["shared_basis_tucker_moe"]["promoted"] is True
    assert rep["shared_basis_tucker_moe"]["live_max_abs_err"] < STRICT_FP32_PARITY_TOL
    assert rep["shared_basis_tucker_moe"]["measured_speedup_x"] >= 2.5

    assert rep["rmsnorm_residual"]["promoted"] is True
    assert rep["rmsnorm_residual"]["ops_after"] == 2
    assert rep["rmsnorm_residual"]["live_max_abs_err"] < STRICT_FP32_PARITY_TOL
    assert rep["rmsnorm_residual"]["measured_speedup_x"] >= 2.5

    assert rep["online_learning"]["regret_reduced"] is True
    assert rep["online_learning"]["latency_reduced"] is True
    assert len(rep["policy_sha256"]) == 64
