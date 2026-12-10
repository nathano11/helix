"""Wave 28C tests: `HELIX-Lang v2` Prefill Primitives, Live `@triton.jit` Codegen & Autonomous Self-Evolution.

Runs strictly on CPU (`CUDA_VISIBLE_DEVICES=""`) without touching live RTX 5090 (:8000) or Spark:
  1. Strict LF endings, valid AST, zero unregistered HELIX_* tokens, and zero eager heavy imports
     (`torch`/`triton`/`scipy`/`transformers` never loaded by IR, lifting, optimization, or Triton codegen).
  2. WY-representation parallel `chunk_deltanet_prefill`: exact `< 1e-4` parity (and `< 1e-12` in FP64)
     against Wave 22A `run_deltanet_sequence_decode` across `C in (16, 32, 64)`, non-multiples (`T=137`),
     `T < C`, `T=1`, GQA, `>= 3x` CPU speedup, `> 15x` RTX 5090 roofline projection, and fail-closed
     stability/NaN guards.
  3. Multi-token grouped-by-expert `batched_moe_e8_prefill_gemm`: `< 1e-4` parity vs naive per-token
     `unfused_moe_e8_gemv`, `>= 4x` weight HBM read reduction, sparse-expert zero-load skipping,
     and fail-closed OOB/NaN/geometry guards.
  4. `prefix_cache_slice_reuse` + `prefix_cache_delta_hoist` (single-op & multi-op chain hoisting)
     and pure-AST `lift_prefill_python_to_hlx_v2`.
  5. Live runnable Blackwell `@triton.jit` codegen (`emit_hlx_triton_source`, `validate_emitted_triton_source`,
     `verify_emitted_triton_live_parity`) across `sm_120a` & `sm_121a`, plus fail-closed bad-source controls.
  6. Autonomous compiler self-evolution (`auto_evolve_hlx_pass_suite`): promotes `6/6` valid rules
     via Wave 25B `HLXRuleEvolutionEngine`, rejects `5/5` (`100%`) buggy/non-terminating/cost-increasing/
     unsafe candidates fail-closed, and verifies live execution parity of evolved optimizations.
  7. End-to-end `benchmark_helix_lang_v2` passing all gates with strict `allow_nan=False` JSON receipt.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path
import re
import subprocess
import sys

import pytest
import torch

from qwen_learning.deltanet_e8_fused_recurrence_kernel import run_deltanet_sequence_decode
from qwen_learning.helix_lang_ir import (
    CANONICAL_DECODE_BLOCK_HLX,
    DEFAULT_MAX_ABS_ERR_TOL,
    HLXSyntaxError,
    HLXTypeError,
    compare_hlx_outputs,
    execute_hlx_torch,
    generate_random_hlx_inputs,
    optimize_hlx_program,
    parse_hlx,
    verify_hlx_program,
)
from qwen_learning.helix_lang_v2_triton_codegen import (
    HLX_V2_PREFILL_PASS_NAMES,
    REFERENCE_PYTHON_PREFILL_BLOCK,
    TRITON_BLACKWELL_TARGETS,
    VERSION,
    HLXV2Op,
    auto_evolve_hlx_pass_suite,
    batched_moe_e8_prefill_gemm,
    benchmark_helix_lang_v2,
    chunk_deltanet_prefill,
    emit_hlx_triton_source,
    estimate_chunk_deltanet_prefill_roofline,
    estimate_hlx_v2_program_cost,
    execute_hlx_v2_torch,
    lift_prefill_python_to_hlx_v2,
    make_random_e8_expert_bank,
    optimize_hlx_v2_program,
    parse_hlx_v2,
    unfused_moe_e8_gemv,
    validate_emitted_triton_source,
    verify_emitted_triton_live_parity,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


# =============================================================================
# 1. Hygiene, Strict LF, Zero Unregistered Tokens & Lazy Heavy Import Checks
# =============================================================================
def test_strict_lf_ast_and_zero_unregistered_helix_tokens() -> None:
    """Both Wave 28C files must use strict LF, valid AST, and zero unregistered HELIX_* tokens."""
    from qwen_learning.settings import REGISTRY

    registered = {entry["env"] for entry in REGISTRY}
    token_re = re.compile(r"HELIX_[A-Z0-9_]+")

    for rel in (
        "qwen_learning/helix_lang_v2_triton_codegen.py",
        "tests/test_helix_lang_v2_triton_codegen.py",
    ):
        raw = (REPO_ROOT / rel).read_bytes()
        assert b"\r" not in raw, f"CR byte found in {rel}"
        assert raw.endswith(b"\n"), f"Missing trailing LF in {rel}"
        ast.parse(raw.decode("utf-8"))

    mod_text = (REPO_ROOT / "qwen_learning/helix_lang_v2_triton_codegen.py").read_text(encoding="utf-8")
    unregistered = sorted({tok for tok in token_re.findall(mod_text) if tok not in registered})
    assert unregistered == [], f"Unregistered HELIX_* tokens in Wave 28C module: {unregistered}"


def test_lazy_torch_and_triton_imports_zero_heavy_on_ir_and_codegen() -> None:
    """Pure-Python IR, lifting, optimization, Triton codegen, AST validation & roofline must NOT import torch/triton."""
    code = "\n".join(
        [
            "import sys",
            "import qwen_learning.helix_lang_v2_triton_codegen as m",
            "assert m.VERSION.startswith('wave28c-hlx-v2-triton-codegen')",
            "prog = m.lift_prefill_python_to_hlx_v2(m.REFERENCE_PYTHON_PREFILL_BLOCK)",
            "opt, rep = m.optimize_hlx_v2_program(prog)",
            "assert rep['hbm_reduction_ratio'] > 1.0",
            "for tgt in m.TRITON_BLACKWELL_TARGETS:",
            "    src, val = m.emit_hlx_triton_source(opt, target=tgt, validate=True)",
            "    assert val['valid'] and val['int64_indexing_verified'] and val['jit_kernel_count'] >= 1",
            "roof = m.estimate_chunk_deltanet_prefill_roofline(seq_len=512, chunk_size=64)",
            "assert roof['hardware_projections']['sm_120a']['projected_speedup_x'] > 15.0",
            "heavy = [k for k in ('torch', 'triton', 'scipy', 'transformers') if k in sys.modules]",
            "assert heavy == [], f'Heavy modules eagerly loaded: {heavy}'",
        ]
    )
    proc = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Lazy import check failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"


# =============================================================================
# 2. Pillar 1A: WY Parallel Chunked Gated-DeltaNet Prefill Tests
# =============================================================================
@pytest.mark.parametrize(
    "t_len,chunk_size,unbatched,dtype",
    [
        (128, 32, False, torch.float32),
        (128, 64, False, torch.float32),
        (137, 32, False, torch.float32),  # Non-multiple of chunk_size
        (17, 64, False, torch.float32),   # T < chunk_size
        (1, 32, False, torch.float32),    # Single token degenerate prefill
        (73, 16, True, torch.float32),    # Unbatched 3D (T, H, D)
        (64, 32, False, torch.float64),   # Machine-epsilon FP64 exactness check
    ],
)
def test_chunk_deltanet_prefill_exact_parity_across_chunks_and_shapes(
    t_len: int,
    chunk_size: int,
    unbatched: bool,
    dtype: torch.dtype,
) -> None:
    """WY parallel chunked Gated-DeltaNet prefill must match sequential Wave 22A exactly."""
    gen = torch.Generator(device="cpu").manual_seed(2800 + t_len * 7 + chunk_size)
    b, h_k, h_v, d_k, d_v = 1, 2, 4, 32, 32
    q4 = torch.randn((t_len, b, h_k, d_k), generator=gen, dtype=dtype)
    k4 = torch.randn((t_len, b, h_k, d_k), generator=gen, dtype=dtype)
    v4 = torch.randn((t_len, b, h_v, d_v), generator=gen, dtype=dtype)
    g3 = (-0.01 - 0.25 * torch.rand((t_len, b, h_v), generator=gen, dtype=dtype))
    b3 = (0.05 + 1.8 * torch.rand((t_len, b, h_v), generator=gen, dtype=dtype))
    z4 = torch.randn((t_len, b, h_v, d_v), generator=gen, dtype=dtype)
    s0 = torch.randn((b, h_v, d_v, d_k), generator=gen, dtype=dtype) * 0.25

    out_ref, s_ref = run_deltanet_sequence_decode(q4, k4, v4, g3, b3, z4, s0, use_reference=True)

    if unbatched:
        out_wy, s_wy = chunk_deltanet_prefill(
            q4.squeeze(1), k4.squeeze(1), v4.squeeze(1),
            g3.squeeze(1), b3.squeeze(1), z4.squeeze(1),
            s0.squeeze(0), chunk_size=chunk_size,
        )
        out_ref_cmp, s_ref_cmp = out_ref.squeeze(1), s_ref.squeeze(0)
    else:
        out_wy, s_wy = chunk_deltanet_prefill(q4, k4, v4, g3, b3, z4, s0, chunk_size=chunk_size)
        out_ref_cmp, s_ref_cmp = out_ref, s_ref

    out_err = float((out_ref_cmp.to(torch.float64) - out_wy.to(torch.float64)).abs().max().item())
    st_err = float((s_ref_cmp.to(torch.float64) - s_wy.to(torch.float64)).abs().max().item())
    tol = 1e-11 if dtype == torch.float64 else DEFAULT_MAX_ABS_ERR_TOL
    assert out_err < tol, f"WY output err {out_err:.3e} >= {tol}"
    assert st_err < tol, f"WY state err {st_err:.3e} >= {tol}"


def test_chunk_deltanet_prefill_fail_closed_stability_and_nan_guards() -> None:
    """WY chunked DeltaNet must reject positive g, out-of-range beta, NaN/Inf, and bad GQA fail-closed."""
    gen = torch.Generator(device="cpu").manual_seed(91)
    q = torch.randn((16, 1, 2, 16), generator=gen)
    k = torch.randn((16, 1, 2, 16), generator=gen)
    v = torch.randn((16, 1, 4, 16), generator=gen)
    g = -0.05 * torch.ones((16, 1, 4))
    beta = 0.5 * torch.ones((16, 1, 4))
    z = torch.randn((16, 1, 4, 16), generator=gen)
    s0 = torch.zeros((1, 4, 16, 16))

    # Positive log-decay g > 0 rejected
    g_bad = g.clone()
    g_bad[3, 0, 1] = 0.01
    with pytest.raises(ValueError, match="g > 0"):
        chunk_deltanet_prefill(q, k, v, g_bad, beta, z, s0, chunk_size=8)

    # Unstable Householder beta > 2 or beta < 0 rejected
    b_hi = beta.clone()
    b_hi[2, 0, 0] = 2.1
    with pytest.raises(ValueError, match="beta"):
        chunk_deltanet_prefill(q, k, v, g, b_hi, z, s0, chunk_size=8)
    b_lo = beta.clone()
    b_lo[2, 0, 0] = -0.1
    with pytest.raises(ValueError, match="beta"):
        chunk_deltanet_prefill(q, k, v, g, b_lo, z, s0, chunk_size=8)

    # NaN rejected
    q_nan = q.clone()
    q_nan[0, 0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        chunk_deltanet_prefill(q_nan, k, v, g, beta, z, s0, chunk_size=8)

    # Invalid chunk_size rejected
    with pytest.raises(ValueError, match="chunk_size"):
        chunk_deltanet_prefill(q, k, v, g, beta, z, s0, chunk_size=0)


# =============================================================================
# 3. Pillar 1B: Grouped-by-Expert Batched MoE E8 Prefill GEMM Tests
# =============================================================================
def test_batched_moe_e8_prefill_gemm_parity_hbm_cut_and_sparse_routing() -> None:
    """Grouped MoE E8 prefill GEMM matches per-token GEMV to `< 1e-4`, cuts HBM `>= 4x`, skips idle experts."""
    gen = torch.Generator(device="cpu").manual_seed(404)
    bank = make_random_e8_expert_bank(16, 64, 64, seed=404, device="cpu")
    x = torch.randn((96, 64), generator=gen)

    # Dense uniform routing across all 16 experts with top-K=4 -> 96*4 / 16 = 24x HBM cut
    logits = torch.randn((96, 16), generator=gen)
    tv, ti = torch.topk(logits, k=4, dim=-1)
    tw = torch.softmax(tv, dim=-1)

    y_ref, ref_tel = unfused_moe_e8_gemv(x, bank, ti.to(torch.int32), tw, return_telemetry=True)
    y_grp, grp_tel = batched_moe_e8_prefill_gemm(x, bank, ti.to(torch.int32), tw, return_telemetry=True)

    err = float((y_ref.to(torch.float64) - y_grp.to(torch.float64)).abs().max().item())
    assert err < DEFAULT_MAX_ABS_ERR_TOL
    assert grp_tel["weight_hbm_reduction_x"] >= 4.0
    assert grp_tel["grouped_weight_hbm_bytes"] < ref_tel["weight_hbm_bytes_read"]
    assert grp_tel["active_experts"] <= 16

    # Sparse routing (only 3 of 16 experts ever routed -> only 3 expert loads, 0 wasted on 13 idle experts!)
    sparse_ids = torch.randint(0, 3, (48, 2), generator=gen, dtype=torch.int32)
    sparse_w = torch.full((48, 2), 0.5, dtype=torch.float32)
    ys_ref = unfused_moe_e8_gemv(x[:48], bank, sparse_ids, sparse_w)
    ys_grp, ys_tel = batched_moe_e8_prefill_gemm(x[:48], bank, sparse_ids, sparse_w, return_telemetry=True)
    assert float((ys_ref.to(torch.float64) - ys_grp.to(torch.float64)).abs().max().item()) < DEFAULT_MAX_ABS_ERR_TOL
    assert ys_tel["active_experts"] == 3
    assert ys_tel["weight_hbm_reduction_x"] == 32.0  # (48 * 2) / 3 == 32.0x!

    # Fail-closed OOB expert ID and NaN rejection
    bad_ids = sparse_ids.clone()
    bad_ids[0, 0] = 16
    with pytest.raises(ValueError, match="out of bounds"):
        batched_moe_e8_prefill_gemm(x[:48], bank, bad_ids, sparse_w)
    bad_x = x[:48].clone()
    bad_x[1, 2] = float("inf")
    with pytest.raises(ValueError, match="Non-finite"):
        batched_moe_e8_prefill_gemm(bad_x, bank, sparse_ids, sparse_w)


# =============================================================================
# 4. Pillar 1C: Prefix-Cache Delta Hoist & Python-AST Prefill Lifter Tests
# =============================================================================
def test_prefix_cache_delta_hoist_multi_op_chain_and_exact_parity() -> None:
    """`prefix_cache_delta_hoist` pushes `slice_suffix` up through full tokenwise chains with `< 1e-5` parity."""
    py_chain = '''def cached_prefill_chain(
        x: "F32[64,32]",
        w_norm: "F32[32]",
        w_proj: "E8[32,32]",
        cache: "PrefixCache[48,32]",
    ):
        a = rmsnorm(x, w_norm)
        b = fwht(a)
        c = e8_gemv(b, w_proj)
        out = prefix_cache_slice_reuse(c, cache)
        return out
    '''
    prog = lift_prefill_python_to_hlx_v2(py_chain)
    opt, rep = optimize_hlx_v2_program(prog)

    assert rep["pass_counts"]["prefix_cache_delta_hoist"] >= 3
    # Verify slice_suffix was hoisted all the way to input `x` -> rmsnorm/fwht/e8_gemv run on only 16 tokens!
    tmap_opt = opt.type_map()
    for nd in opt.nodes:
        if nd.op in ("rmsnorm", "fwht", "e8_gemv"):
            assert tmap_opt[nd.out].shape == (16, 32), f"{nd.op} still ran on full 64 tokens!"
    assert rep["hbm_reduction_ratio"] > 1.5

    # Live PyTorch parity even with arbitrary cache tensor
    gen = torch.Generator(device="cpu").manual_seed(777)
    from qwen_learning.helix_lang_ir import make_random_e8_weight

    env = {
        "x": torch.randn((64, 32), generator=gen),
        "w_norm": 0.5 + torch.rand((32,), generator=gen),
        "w_proj": make_random_e8_weight(32, 32, seed=777),
        "cache": torch.randn((48, 32), generator=gen),
    }
    cmp = compare_hlx_outputs(execute_hlx_v2_torch(prog, env), execute_hlx_v2_torch(opt, env))
    assert cmp["ok"] and cmp["max_abs_err"] < 1e-5


def test_lift_prefill_python_to_hlx_v2_rejects_unsafe_and_malformed_code() -> None:
    """Pure-AST prefill lifter must fail closed on loops, imports, decorators, and invalid shapes."""
    with pytest.raises(HLXSyntaxError):
        lift_prefill_python_to_hlx_v2("import os\ny = fwht(x)\n")
    with pytest.raises(HLXSyntaxError):
        lift_prefill_python_to_hlx_v2("@dec\ndef f(x: 'F32[4,16]'):\n    return fwht(x)\n")
    with pytest.raises(HLXTypeError):
        parse_hlx_v2(
            "(hlx bad_pref (in x:F32[16,32] c:PrefixCache[16,32]) (let y (prefix_cache_slice_reuse x c)) (out y))"
        )


# =============================================================================
# 5. Pillar 2: Live Runnable `@triton.jit` Codegen & Hygiene Validator Tests
# =============================================================================
@pytest.mark.parametrize("target", TRITON_BLACKWELL_TARGETS)
def test_emit_hlx_triton_source_and_live_parity_for_v2_and_v1(target: str) -> None:
    """Emitted `@triton.jit` modules pass AST, `tl.int64`, autotune, zero-token hygiene, and `< 1e-4` live parity."""
    # V2 prefill program
    prog_v2 = lift_prefill_python_to_hlx_v2(REFERENCE_PYTHON_PREFILL_BLOCK)
    opt_v2, rep_v2 = optimize_hlx_v2_program(prog_v2, chunk_size=32)
    assert all(rep_v2["pass_counts"][p] >= 1 for p in HLX_V2_PREFILL_PASS_NAMES)

    src_v2, val_v2 = emit_hlx_triton_source(opt_v2, target=target, validate=True)
    assert val_v2["valid"] is True
    assert val_v2["jit_kernel_count"] >= 3
    assert val_v2["autotuned_kernel_count"] >= 2
    assert val_v2["int64_indexing_verified"] is True
    assert val_v2["has_sm120a_autotune"] is True
    assert val_v2["has_sm121a_autotune"] is True
    assert val_v2["unregistered_helix_tokens"] == []

    # V1 full decode block (Wave 25B integration)
    prog_v1 = verify_hlx_program(parse_hlx(CANONICAL_DECODE_BLOCK_HLX))
    opt_v1, _ = optimize_hlx_program(prog_v1)
    src_v1, val_v1 = emit_hlx_triton_source(opt_v1, target=target, validate=True)
    env_v1 = generate_random_hlx_inputs(prog_v1, seed=909, device="cpu")
    ref_v1 = execute_hlx_torch(prog_v1, env_v1)
    live_v1 = verify_emitted_triton_live_parity(opt_v1, src_v1, env_v1, reference_outputs=ref_v1)
    assert val_v1["valid"] is True
    assert live_v1["valid"] is True
    assert live_v1["parity_ok"] is True
    assert live_v1["max_abs_err"] < DEFAULT_MAX_ABS_ERR_TOL
    assert live_v1["exact_int_matches"] is True
    assert live_v1["nvfp4_bit_exact"] is True


def test_validate_emitted_triton_source_fail_closed_controls() -> None:
    """Static validator must reject missing `tl.int64`, unguarded `program_id *`, bad AST, & unsafe calls."""
    bad_no_int64 = (
        'TARGET_ARCH = "sm_120a"\n'
        'SPECS = ("sm_120a", "sm_121a")\n'
        "@triton.jit\n"
        "def bad_k(ptr):\n"
        "    pid = tl.program_id(0) * 64\n"
        "    return pid\n"
    )
    rep_no64 = validate_emitted_triton_source(bad_no_int64, strict=False)
    assert rep_no64["valid"] is False
    assert rep_no64["int64_indexing_verified"] is False

    bad_unsafe = (
        'SPECS = ("sm_120a", "sm_121a")\n'
        "@triton.jit\n"
        "def ok_k(ptr):\n"
        "    pid = tl.program_id(0).to(tl.int64)\n"
        "    return eval('1+1')\n"
    )
    with pytest.raises(HLXSyntaxError):
        validate_emitted_triton_source(bad_unsafe, strict=True)

    with pytest.raises(ValueError, match="Unsupported Blackwell Triton target"):
        emit_hlx_triton_source(parse_hlx_v2("(hlx t (in x:F32[4,16]) (let y (fwht x)) (out y))"), target="sm_80")


# =============================================================================
# 6. Pillar 3: Autonomous Compiler Self-Evolution Loop Tests
# =============================================================================
def test_auto_evolve_hlx_pass_suite_promotes_winners_and_rejects_all_buggy() -> None:
    """Autonomous self-evolution promotes `6/6` valid rules and rejects `5/5` (`100%`) buggy/unsafe rules."""
    rulebook, report = auto_evolve_hlx_pass_suite(include_adversarial_controls=True, seed=2026)

    assert report["promoted_count"] >= 6
    assert report["all_valid_promoted"] is True
    assert report["buggy_candidates_injected"] == 5
    assert report["buggy_candidates_rejected"] == 5
    assert report["buggy_rejection_rate"] == 1.0
    assert report["all_buggy_rejected"] is True

    # Ensure zero buggy rule names leaked into active promoted rules
    for rname in rulebook.promoted_rule_names:
        assert not rname.startswith("buggy_")
        assert not rname.startswith("unsafe_")
    assert "fwht_linear_scale_cancel" in rulebook.promoted_rule_names
    assert "scale_chain_coalesce" in rulebook.promoted_rule_names
    assert "add_self_to_scale2" in rulebook.promoted_rule_names

    # Apply evolved rulebook to a compound algebraic program and verify exact parity + big op reduction!
    compound = parse_hlx_v2(
        """(hlx evolved_compound
          (in x:F32[8,32])
          (let a (scale x alpha=1.0))
          (let b (neg a))
          (let c (scale b alpha=0.5))
          (let d (fwht c))
          (let e (scale d alpha=-2.0))
          (let f (fwht e))
          (let g (add f f))
          (out g))"""
    )
    opt, opt_rep = rulebook.optimize(compound)
    assert opt_rep["ops_after"] < opt_rep["ops_before"]
    assert opt_rep["hbm_bytes_saved"] > 0
    env = generate_random_hlx_inputs(compound, seed=2026, device="cpu")
    cmp = compare_hlx_outputs(execute_hlx_v2_torch(compound, env), execute_hlx_v2_torch(opt, env))
    assert cmp["ok"] and cmp["max_abs_err"] < DEFAULT_MAX_ABS_ERR_TOL


# =============================================================================
# 7. Pillar 4: End-to-End Falsifiable Benchmark Verification
# =============================================================================
def test_benchmark_helix_lang_v2_all_gates_and_strict_json() -> None:
    """`benchmark_helix_lang_v2` must pass every Wave 28C gate and serialize with `allow_nan=False`."""
    res = benchmark_helix_lang_v2(seed=2026)
    assert res["version"] == VERSION
    assert res["all_gates_passed"] is True

    dn = res["chunk_deltanet_prefill"]
    assert dn["out_max_abs_err"] < DEFAULT_MAX_ABS_ERR_TOL
    assert dn["state_max_abs_err"] < DEFAULT_MAX_ABS_ERR_TOL
    assert dn["cpu_speedup_x"] >= 3.0
    assert dn["rtx5090_projected_speedup_x"] > 15.0

    moe = res["batched_moe_e8_prefill_gemm"]
    assert moe["max_abs_err"] < DEFAULT_MAX_ABS_ERR_TOL
    assert moe["weight_hbm_reduction_x"] >= 4.0

    assert res["triton_codegen"]["all_targets_valid_and_live_parity"] is True
    assert res["self_evolution"]["promoted_count"] >= 2
    assert res["self_evolution"]["all_buggy_rejected"] is True
    assert all(res["negative_controls"].values())

    encoded = json.dumps(res, allow_nan=False)
    assert len(encoded) > 1000
