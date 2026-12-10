"""Wave 29D tests: E-Graph Equality Saturation + Learned Hardware Cost Model Superoptimizer for `.hlx`.

Runs strictly on CPU (`CUDA_VISIBLE_DEVICES=""`) without touching any GPU server:
  1. Strict LF endings, valid AST, zero unregistered env tokens, and zero eager heavy imports
     (`torch`/`triton`/`numpy`/`scipy`/`transformers` never loaded by E-Graph, cost model, or extractors).
  2. Hashconsed `HelixEGraph` + Union-Find congruence closure invariants & exponential equivalence
     space representation in polynomial space, integrated with Wave 25B & Wave 28C `.hlx` IR.
  3. Phase-ordering problem solved: multi-step discovery (scale absorption + dead-scale folding +
     FWHT involution + shared-FWHT SwiGLU + hoisted Tucker + cross-layer residual) where greedy
     single-pass rewriters fail, plus exact permutation-invariance across rule orderings.
  4. Bottom-Up vs Beam-DAG vs Exact 0-1 ILP DAG extraction proving DAG sharing superiority
     (hoisting shared `V^T x` ONCE across K active MoE experts).
  5. Online `LearnedHardwareCostModel` (log-space Ridge + Residual MLP): clean adaptation between
     RTX 5090 (GDDR7) and DGX Spark (LPDDR5X) across DeltaNet WY, Signed-FWHT SwiGLU, and Tucker
     MoE, PLUS live CPU micro-benchmark calibration & measured CPU wall-clock speedup.
  6. Formal numerical equivalence (`max_abs_err < 1e-5` FP32, `< 1e-4` BF16-acc) across every
     algebraic identity family AND 100% fail-closed rejection of 6 injected bogus rewrite rules.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path
import random
import re
import subprocess
import sys
import time

import pytest
import torch

from qwen_learning.helix_egraph_superoptimizer import (
    CANONICAL_CROSS_LAYER_RESIDUAL_HLX,
    CANONICAL_DELTANET_WY_HLX,
    CANONICAL_MOE_SHARED_V_DISTINCT_U_HLX,
    CANONICAL_MOE_TUCKER_HLX,
    CANONICAL_PHASE_ORDERING_HLX,
    CPU_REFERENCE_PROFILE,
    DGX_SPARK_PROFILE,
    HLX_ALGEBRAIC_RULES,
    RTX_5090_PROFILE,
    STRICT_FP32_ERR_TOL,
    VERSION,
    BeamDAGExtractor,
    BottomUpExtractor,
    ENode,
    EquivalenceProofOracle,
    HelixEGraph,
    HelixEGraphSuperoptimizer,
    ILPDAGExtractor,
    LearnedHardwareCostModel,
    RewriteRule,
    UnsoundRewriteError,
    benchmark_egraph_superoptimizer,
    execute_hlx_superopt_torch,
    generate_random_superopt_inputs,
    greedy_single_pass_optimize,
    parse_hlx_superopt,
    pat,
    run_equality_saturation,
    verify_hlx_superopt_program,
)
from qwen_learning.helix_lang_ir import (
    CANONICAL_DECODE_BLOCK_HLX,
    HLXType,
    format_hlx,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


# =============================================================================
# 1. Hygiene: Strict LF, Valid AST, Zero Unregistered Tokens & Lazy Heavy Imports
# =============================================================================
def test_strict_lf_ast_and_zero_unregistered_env_tokens() -> None:
    """Both Wave 29D files must use strict LF (zero CR), valid AST, and zero unregistered env tokens."""
    from qwen_learning.settings import REGISTRY

    registered = {entry["env"] for entry in REGISTRY}
    token_re = re.compile(r"HELIX_[A-Z0-9_]+")

    for rel in (
        "qwen_learning/helix_egraph_superoptimizer.py",
        "tests/test_helix_egraph_superoptimizer.py",
    ):
        raw = (REPO_ROOT / rel).read_bytes()
        assert b"\r" not in raw, f"CR byte found in {rel}"
        assert raw.endswith(b"\n"), f"Missing trailing LF in {rel}"
        src = raw.decode("utf-8")
        ast.parse(src)
        unregistered = sorted({tok for tok in token_re.findall(src) if tok not in registered})
        assert unregistered == [], f"Unregistered env tokens in {rel}: {unregistered}"


def test_lazy_torch_import_zero_heavy_modules_for_egraph_and_extraction() -> None:
    """Importing, saturating, cost modeling, and extracting must NEVER eagerly load torch/triton/scipy/transformers."""
    # Static AST check: zero top-level torch/triton/numpy/scipy/transformers imports in our own module
    mod_tree = ast.parse((REPO_ROOT / "qwen_learning/helix_egraph_superoptimizer.py").read_text(encoding="utf-8"))
    for stmt in mod_tree.body:
        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                top = alias.name.split(".")[0]
                assert top not in ("torch", "triton", "numpy", "scipy", "transformers"), f"Top-level import {top}"
        elif isinstance(stmt, ast.ImportFrom) and stmt.module:
            top = stmt.module.split(".")[0]
            assert top not in ("torch", "triton", "numpy", "scipy", "transformers"), f"Top-level from-import {top}"

    code = "\n".join(
        [
            "import sys",
            "import qwen_learning.helix_egraph_superoptimizer as m",
            "assert m.VERSION.startswith('wave29d-hlx-egraph-superoptimizer')",
            "opt5 = m.HelixEGraphSuperoptimizer(hardware_profile=m.RTX_5090_PROFILE)",
            "opt_sp = m.HelixEGraphSuperoptimizer(hardware_profile=m.DGX_SPARK_PROFILE)",
            "r5 = opt5.superoptimize(m.CANONICAL_PHASE_ORDERING_HLX, extractor='ilp_dag', verify_equivalence=False)",
            "rs = opt_sp.superoptimize(m.CANONICAL_DELTANET_WY_HLX, extractor='beam_dag', verify_equivalence=False)",
            "assert r5.predicted_speedup_x > 4.0",
            "assert rs.optimized_program.nodes[0].attr_dict()['chunk_size'] == 32",
            "heavy = [k for k in ('torch', 'triton', 'scipy', 'transformers') if k in sys.modules]",
            "assert heavy == [], f'Heavy modules eagerly imported: {heavy}'",
        ]
    )
    proc = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Lazy import check failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"


# =============================================================================
# 2. Hashconsed E-Graph + Congruence Closure + Wave 25B/28C `.hlx` Integration
# =============================================================================
def test_egraph_hashcons_and_transitive_congruence_closure() -> None:
    """HelixEGraph must deduplicate identical e-nodes and propagate congruence closure transitively."""
    eg = HelixEGraph()
    t_act = HLXType("F32", (4, 64))
    t_w = HLXType("E8", (64, 64))

    x = eg.add_var("x", t_act)
    y = eg.add_var("y", t_act)
    w = eg.add_var("W", t_w)

    # Hashcons deduplication
    fx1 = eg.add(ENode("fwht", (x,)))
    fx2 = eg.add(ENode("fwht", (x,)))
    assert fx1 == fx2

    fy = eg.add(ENode("fwht", (y,)))
    gx = eg.add(ENode("e8_gemv", (fx1, w)))
    gy = eg.add(ENode("e8_gemv", (fy, w)))
    sx = eg.add(ENode("silu", (gx,)))
    sy = eg.add(ENode("silu", (gy,)))
    assert eg.find(sx) != eg.find(sy)

    # Merging x == y must transitively unify fwht(x)==fwht(y), e8_gemv(...)==e8_gemv(...), silu(...)==silu(...)
    eg.union(x, y)
    congruence_merges = eg.rebuild()
    assert congruence_merges >= 3
    assert eg.find(fx1) == eg.find(fy)
    assert eg.find(gx) == eg.find(gy)
    assert eg.find(sx) == eg.find(sy)
    inv = eg.verify_invariants()
    assert inv["ok"] is True


def test_exponential_equivalence_space_in_polynomial_egraph_size() -> None:
    """Equality saturation must pack exponentially many equivalent programs into polynomial e-nodes."""
    prog = parse_hlx_superopt(CANONICAL_PHASE_ORDERING_HLX, verify=True)
    eg = HelixEGraph()
    roots = eg.add_hlx_program(prog)
    sat = run_equality_saturation(eg, rules=HLX_ALGEBRAIC_RULES, roots=roots, max_iters=12, node_limit=4000)

    assert sat.saturated is True
    assert sat.num_enodes < 500
    assert sat.equivalent_programs_represented >= 100_000
    assert eg.verify_invariants()["ok"] is True


def test_wave25b_and_wave28c_hlx_ir_roundtrip_integration() -> None:
    """Superoptimizer must cleanly ingest, optimize, format, re-parse, and verify Wave 25B & 28C `.hlx` programs."""
    opt = HelixEGraphSuperoptimizer(hardware_profile=RTX_5090_PROFILE)

    # 1. Wave 25B canonical decode block (involution + spin8 compose + rmsnorm/fwht/nvfp4 + swiglu + tANS + lmhead)
    res_v1 = opt.superoptimize(CANONICAL_DECODE_BLOCK_HLX, extractor="ilp_dag", verify_equivalence=True, fp32_tol=STRICT_FP32_ERR_TOL)
    assert res_v1.equivalence_proof is not None and res_v1.equivalence_proof.sound
    assert res_v1.equivalence_proof.max_abs_err_fp32 < STRICT_FP32_ERR_TOL
    assert len(res_v1.optimized_program.nodes) < len(res_v1.original_program.nodes)
    ops_v1 = {nd.op for nd in res_v1.optimized_program.nodes}
    assert "fused_rmsnorm_fwht_nvfp4" in ops_v1
    assert "fused_e8_gate_up_silu" in ops_v1
    assert "fused_reg_shfl_tans_e8_gemv" in ops_v1
    assert "fused_e8_lmhead_sample" in ops_v1

    # Round-trip format -> parse -> verify
    reparsed = parse_hlx_superopt(format_hlx(res_v1.optimized_program), verify=True)
    assert format_hlx(reparsed, compact=True) == format_hlx(res_v1.optimized_program, compact=True)

    # 2. Wave 28C unfused MoE E8 GEMV -> batched MoE E8 prefill GEMM (T > 1)
    moe_v2_src = """
    (hlx moe_prefill_v2
      (in x:F32[16,64] experts:E8Experts[4,32,64] ids:I32[16,2] weights:F32[16,2])
      (let y (unfused_moe_e8_gemv x experts ids weights))
      (out y))
    """
    res_v2 = opt.superoptimize(moe_v2_src, extractor="ilp_dag", verify_equivalence=True, fp32_tol=STRICT_FP32_ERR_TOL)
    assert res_v2.optimized_program.nodes[0].op == "batched_moe_e8_prefill_gemm"
    assert res_v2.equivalence_proof is not None and res_v2.equivalence_proof.max_abs_err_fp32 < STRICT_FP32_ERR_TOL
    assert res_v2.predicted_speedup_x > 2.0


# =============================================================================
# 3. Solving the Phase-Ordering Problem (E-Graph Beats Greedy & Is Order-Invariant)
# =============================================================================
def test_equality_saturation_solves_phase_ordering_problem() -> None:
    """E-Graph discovers multi-step fusions that greedy single-pass rewriters miss, independent of rule order."""
    opt = HelixEGraphSuperoptimizer(hardware_profile=RTX_5090_PROFILE)
    prog = parse_hlx_superopt(CANONICAL_PHASE_ORDERING_HLX, verify=True)

    # Greedy single-pass rewriter in default order AND reversed order both miss the full fusion!
    greedy_fwd_prog, greedy_fwd = greedy_single_pass_optimize(prog, cost_model=opt.cost_model)
    greedy_rev_prog, greedy_rev = greedy_single_pass_optimize(
        prog,
        pass_order=tuple(reversed(("swiglu_shared_fwht_fuse", "swiglu_signed_fwht_fuse", "fwht_involution", "scale_absorb", "dead_scale_fold"))),
        cost_model=opt.cost_model,
    )

    res_eg = opt.superoptimize(prog, extractor="ilp_dag", verify_equivalence=True, fp32_tol=STRICT_FP32_ERR_TOL)
    opt_ops = [nd.op for nd in res_eg.optimized_program.nodes]

    # E-Graph collapses 14 ops -> 2 ops (vec_div + fused_signed_e8_gate_up_silu)!
    assert opt_ops == ["vec_div", "fused_signed_e8_gate_up_silu"]
    assert res_eg.cost_after["total_latency_us"] < greedy_fwd["cost_after"]["total_latency_us"] * 0.25
    assert res_eg.cost_after["total_latency_us"] < greedy_rev["cost_after"]["total_latency_us"] * 0.35
    assert len(res_eg.optimized_program.nodes) < len(greedy_fwd_prog.nodes)
    assert len(res_eg.optimized_program.nodes) < len(greedy_rev_prog.nodes)
    assert res_eg.equivalence_proof is not None and res_eg.equivalence_proof.max_abs_err_fp32 < STRICT_FP32_ERR_TOL

    # Phase-order independence: shuffling HLX_ALGEBRAIC_RULES yields the EXACT SAME optimal latency & op count!
    rng = random.Random(2904)
    for _ in range(3):
        shuffled = list(HLX_ALGEBRAIC_RULES)
        rng.shuffle(shuffled)
        res_shuf = opt.superoptimize(prog, extractor="ilp_dag", verify_equivalence=False, rules_override=shuffled)
        assert abs(res_shuf.cost_after["total_latency_us"] - res_eg.cost_after["total_latency_us"]) < 1e-6
        assert [nd.op for nd in res_shuf.optimized_program.nodes] == opt_ops


def test_tucker_shared_basis_hoisting_and_cross_layer_residual_fusion() -> None:
    """E-Graph hoists shared Tucker V^T x & U across K=4 MoE experts and eliminates 5 FWHTs + Spin(8) across layers."""
    opt = HelixEGraphSuperoptimizer(hardware_profile=RTX_5090_PROFILE)

    # 1. Shared-Basis Tucker K=4 MoE: collapses 4 materialized dense weights -> 1 fused Tucker apply!
    res_t = opt.superoptimize(CANONICAL_MOE_TUCKER_HLX, extractor="ilp_dag", verify_equivalence=True, fp32_tol=STRICT_FP32_ERR_TOL)
    t_ops = [nd.op for nd in res_t.optimized_program.nodes]
    assert "tucker_materialize" not in t_ops
    assert t_ops.count("tucker_fused_apply") == 1
    assert res_t.hbm_reduction_ratio > 10.0
    assert res_t.equivalence_proof is not None and res_t.equivalence_proof.max_abs_err_fp32 < STRICT_FP32_ERR_TOL

    # 2. Cross-Layer E8 Residual + Parseval + Spin(8) Q^T Q + cross-GEMV dead scales (13 ops -> 3 ops!)
    res_cl = opt.superoptimize(CANONICAL_CROSS_LAYER_RESIDUAL_HLX, extractor="ilp_dag", verify_equivalence=True, fp32_tol=STRICT_FP32_ERR_TOL)
    cl_ops = sorted(nd.op for nd in res_cl.optimized_program.nodes)
    assert cl_ops == ["add", "e8_gemv", "matmul_t"]
    assert "fwht" not in cl_ops
    assert "spin8" not in cl_ops
    assert "scale" not in cl_ops
    assert res_cl.predicted_speedup_x > 3.5
    assert res_cl.equivalence_proof is not None and res_cl.equivalence_proof.max_abs_err_fp32 < STRICT_FP32_ERR_TOL


# =============================================================================
# 4. Bottom-Up vs Beam-DAG vs Exact 0-1 ILP DAG Extraction (Shared V^T x Credit)
# =============================================================================
def test_beam_and_ilp_dag_extractors_beat_bottom_up_via_shared_v_hoisting() -> None:
    """BeamDAGExtractor & ILPDAGExtractor hoist shared V^T x ONCE across K=4 distinct-U experts, beating BottomUp."""
    opt_spark = HelixEGraphSuperoptimizer(hardware_profile=DGX_SPARK_PROFILE)
    res_bu = opt_spark.superoptimize(CANONICAL_MOE_SHARED_V_DISTINCT_U_HLX, extractor="bottom_up", verify_equivalence=False)
    res_beam = opt_spark.superoptimize(CANONICAL_MOE_SHARED_V_DISTINCT_U_HLX, extractor="beam_dag", verify_equivalence=False)
    res_ilp = opt_spark.superoptimize(
        CANONICAL_MOE_SHARED_V_DISTINCT_U_HLX,
        extractor="ilp_dag",
        verify_equivalence=True,
        fp32_tol=STRICT_FP32_ERR_TOL,
    )

    # BottomUp (tree cost) fails to share matmul(x, V), picking 4 separate tucker_fused_apply ops
    bu_ops = [nd.op for nd in res_bu.optimized_program.nodes]
    assert bu_ops.count("tucker_fused_apply") == 4
    assert res_bu.extraction.shared_eclasses_reused == 0

    # BeamDAG & ILPDAG price shared matmul(x, V) ONCE, beating BottomUp in BOTH latency and LPDDR5X HBM bytes!
    for res_dag in (res_beam, res_ilp):
        dag_ops = [nd.op for nd in res_dag.optimized_program.nodes]
        assert dag_ops.count("matmul") == 1
        assert dag_ops.count("tucker_up_apply") == 4
        assert res_dag.extraction.shared_eclasses_reused >= 1
        assert res_dag.cost_after["total_latency_us"] < res_bu.cost_after["total_latency_us"]
        assert res_dag.cost_after["total_hbm_bytes"] < res_bu.cost_after["total_hbm_bytes"]

    assert res_ilp.cost_after["total_latency_us"] <= res_beam.cost_after["total_latency_us"] + 1e-6
    assert res_ilp.equivalence_proof is not None and res_ilp.equivalence_proof.sound
    assert res_ilp.equivalence_proof.max_abs_err_fp32 < STRICT_FP32_ERR_TOL

    # Conversely, for K=1 single expert, ILP keeps single-kernel tucker_fused_apply (context-sensitive optimality!)
    single_tucker = """
    (hlx single_tucker_k1
      (in x:F32[256,1024] U:F32[1024,16] c:F32[16] V:F32[1024,16])
      (let W (tucker_materialize U c V))
      (let y (matmul_t x W))
      (out y))
    """
    res_k1 = opt_spark.superoptimize(single_tucker, extractor="ilp_dag", verify_equivalence=True, fp32_tol=STRICT_FP32_ERR_TOL)
    assert [nd.op for nd in res_k1.optimized_program.nodes] == ["tucker_fused_apply"]


# =============================================================================
# 5. Learned Hardware Cost Model Adaptation (RTX 5090 vs DGX Spark + Live CPU)
# =============================================================================
def test_learned_cost_model_adapts_cleanly_between_rtx5090_and_dgx_spark() -> None:
    """Switching RTX 5090 (GDDR7) <-> DGX Spark (LPDDR5X) adapts optimal extracted schedules on 3 workloads."""
    opt = HelixEGraphSuperoptimizer(hardware_profile=RTX_5090_PROFILE)
    assert opt.cost_model.fit_metrics["r2"] > 0.99
    assert opt.cost_model.fit_metrics["mape_pct"] < 5.0

    # 1. DeltaNet WY-chunking: 5090 chooses chunk_size=64; Spark adapts to chunk_size=32
    dn_5090 = opt.superoptimize(CANONICAL_DELTANET_WY_HLX, extractor="ilp_dag", verify_equivalence=True, fp32_tol=STRICT_FP32_ERR_TOL)
    assert dn_5090.optimized_program.nodes[0].op == "chunk_deltanet_prefill"
    assert dn_5090.optimized_program.nodes[0].attr_dict()["chunk_size"] == 64

    # 2. Signed-FWHT SwiGLU: 5090 chooses single mega-kernel (128 regs <= 192); Spark avoids register spill!
    po_5090 = opt.superoptimize(CANONICAL_PHASE_ORDERING_HLX, extractor="ilp_dag", verify_equivalence=False)
    assert [nd.op for nd in po_5090.optimized_program.nodes] == ["vec_div", "fused_signed_e8_gate_up_silu"]

    # 3. Shared-V Tucker MoE (B=256, D=1024): 5090 (1792 GB/s) chooses 4x tucker_fused_apply
    shv_5090 = opt.superoptimize(CANONICAL_MOE_SHARED_V_DISTINCT_U_HLX, extractor="ilp_dag", verify_equivalence=False)
    assert [nd.op for nd in shv_5090.optimized_program.nodes].count("tucker_fused_apply") == 4

    # Switch same superoptimizer instance cleanly to DGX Spark GB10 (LPDDR5X 273 GB/s, 164KB SMEM, 96 reg threshold)
    opt.switch_hardware_profile(DGX_SPARK_PROFILE)
    assert opt.cost_model.fit_metrics["r2"] > 0.99
    assert opt.cost_model.fit_metrics["mape_pct"] < 5.0

    dn_spark = opt.superoptimize(CANONICAL_DELTANET_WY_HLX, extractor="ilp_dag", verify_equivalence=True, fp32_tol=STRICT_FP32_ERR_TOL)
    assert dn_spark.optimized_program.nodes[0].op == "chunk_deltanet_prefill"
    assert dn_spark.optimized_program.nodes[0].attr_dict()["chunk_size"] == 32

    po_spark = opt.superoptimize(CANONICAL_PHASE_ORDERING_HLX, extractor="ilp_dag", verify_equivalence=True, fp32_tol=STRICT_FP32_ERR_TOL)
    # On DGX Spark (96-reg threshold), E-Graph automatically discovers the zero-spill 2-stage split:
    # vec_div -> fused_sign_fwht (64 regs) -> fused_gate_up_silu (84 regs), avoiding 128-reg spill!
    assert [nd.op for nd in po_spark.optimized_program.nodes] == ["vec_div", "fused_sign_fwht", "fused_gate_up_silu"]
    assert po_spark.cost_after["max_reg_pressure"] <= DGX_SPARK_PROFILE.register_spill_threshold
    assert [nd.op for nd in po_spark.optimized_program.nodes] != [nd.op for nd in po_5090.optimized_program.nodes]

    shv_spark = opt.superoptimize(CANONICAL_MOE_SHARED_V_DISTINCT_U_HLX, extractor="ilp_dag", verify_equivalence=False)
    assert [nd.op for nd in shv_spark.optimized_program.nodes].count("matmul") == 1
    assert [nd.op for nd in shv_spark.optimized_program.nodes].count("tucker_up_apply") == 4

    # Verify online timing update (`observe_timing`) works cleanly
    before_n = len(opt.cost_model.samples)
    metrics_after = opt.cost_model.observe_timing(
        "fwht",
        (HLXType("F32", (32, 128)),),
        HLXType("F32", (32, 128)),
        (),
        measured_latency_us=6.25,
    )
    assert len(opt.cost_model.samples) == before_n + 1
    assert metrics_after["r2"] > 0.99


def test_live_cpu_calibration_lowers_predicted_and_measured_cpu_latency() -> None:
    """Online cost model trained on real CPU micro-benchmarks lowers BOTH predicted and measured CPU latency."""
    cpu_cm = LearnedHardwareCostModel(CPU_REFERENCE_PROFILE, pretrain_profile_prior=False)
    cal = cpu_cm.calibrate_from_cpu_microbenchmarks(repeats=3, seed=2904)
    assert cal["num_benchmarks"] >= 12
    assert cal["fit_metrics"]["r2"] > 0.90

    opt_cpu = HelixEGraphSuperoptimizer(cost_model=cpu_cm)

    # Test on DeltaNet WY prefill (dramatic real CPU speedup from O(T) loop -> WY block GEMM!)
    res_dn = opt_cpu.superoptimize(CANONICAL_DELTANET_WY_HLX, extractor="ilp_dag", verify_equivalence=True, fp32_tol=STRICT_FP32_ERR_TOL)
    assert res_dn.predicted_speedup_x > 2.0
    assert res_dn.optimized_program.nodes[0].op == "chunk_deltanet_prefill"

    inp_dn = generate_random_superopt_inputs(res_dn.original_program, seed=2904)
    # Warmup
    execute_hlx_superopt_torch(res_dn.original_program, inp_dn)
    execute_hlx_superopt_torch(res_dn.optimized_program, inp_dn)

    orig_times: list[float] = []
    opt_times: list[float] = []
    for _ in range(5):
        t0 = time.perf_counter()
        execute_hlx_superopt_torch(res_dn.original_program, inp_dn)
        orig_times.append((time.perf_counter() - t0) * 1e6)
        t0 = time.perf_counter()
        execute_hlx_superopt_torch(res_dn.optimized_program, inp_dn)
        opt_times.append((time.perf_counter() - t0) * 1e6)

    orig_times.sort()
    opt_times.sort()
    measured_speedup = orig_times[2] / max(opt_times[2], 1e-6)
    assert measured_speedup > 2.0, f"Expected > 2.0x real CPU speedup on DeltaNet WY, got {measured_speedup:.2f}x"


# =============================================================================
# 6. Formal Numerical Equivalence (< 1e-5) & Fail-Closed Rejection of Bogus Rules
# =============================================================================
@pytest.mark.parametrize(
    "label,hlx_src",
    [
        (
            "fwht_involution_and_parseval",
            """
            (hlx eq_fwht
              (in a:F32[8,64] b:F32[12,64])
              (let a1 (fwht a))
              (let a2 (fwht a1))
              (let fa (fwht a2))
              (let fb (fwht b))
              (let y (matmul_t fa fb))
              (out y))
            """,
        ),
        (
            "spin8_equivariance_and_fused_e8",
            """
            (hlx eq_spin8
              (in x:F32[8,64] k:F32[12,64] q1:Spin8[8,8] q2:Spin8[8,8] W:E8[32,64])
              (let rx1 (spin8 x q1))
              (let rx2 (spin8 rx1 q2))
              (let y_gemv (e8_gemv rx2 W))
              (let qa (spin8 x q1))
              (let qb (spin8 k q1))
              (let y_dot (matmul_t qa qb))
              (out y_gemv y_dot))
            """,
        ),
        (
            "scale_absorption_and_signed_swiglu",
            CANONICAL_PHASE_ORDERING_HLX,
        ),
        (
            "tucker_k4_shared_basis",
            CANONICAL_MOE_TUCKER_HLX,
        ),
        (
            "deltanet_wy_prefill",
            CANONICAL_DELTANET_WY_HLX,
        ),
        (
            "cross_layer_residual_and_const_fold",
            CANONICAL_CROSS_LAYER_RESIDUAL_HLX,
        ),
    ],
)
def test_formal_numerical_equivalence_under_1e5_across_all_identities(label: str, hlx_src: str) -> None:
    """Every superoptimized algebraic identity must achieve FP32 max_abs_err < 1e-5 and BF16-acc < 1e-4."""
    opt = HelixEGraphSuperoptimizer(hardware_profile=RTX_5090_PROFILE)
    res = opt.superoptimize(hlx_src, extractor="ilp_dag", verify_equivalence=True, fp32_tol=STRICT_FP32_ERR_TOL)
    assert res.equivalence_proof is not None
    assert res.equivalence_proof.sound is True
    assert res.equivalence_proof.max_abs_err_fp32 < STRICT_FP32_ERR_TOL, (
        f"{label}: fp32 max_abs_err={res.equivalence_proof.max_abs_err_fp32:.3e} >= 1e-5"
    )
    assert res.equivalence_proof.max_abs_err_bf16_acc < 1e-4, (
        f"{label}: bf16_acc max_abs_err={res.equivalence_proof.max_abs_err_bf16_acc:.3e} >= 1e-4"
    )


def test_equivalence_oracle_rejects_all_injected_bogus_rules_fail_closed() -> None:
    """EquivalenceProofOracle and HelixEGraphSuperoptimizer must reject 100% of unsound bogus rules fail-closed."""
    oracle = EquivalenceProofOracle(fp32_tol=1e-4, num_fp32_trials=3, num_bf16_trials=1)
    opt = HelixEGraphSuperoptimizer(oracle=oracle)
    initial_rule_count = len(opt.rules)

    bogus_suite: list[tuple[RewriteRule, str]] = [
        (
            RewriteRule(
                name="bogus_drop_fwht",
                category="bogus",
                lhs=pat("(fwht ?x)"),
                rhs=pat("?x"),
                description="UNSOUND: drops Hadamard rotation",
            ),
            "(hlx w1 (in x:F32[4,64]) (let y (fwht x)) (out y))",
        ),
        (
            RewriteRule(
                name="bogus_scale_absorb_mul_instead_of_div",
                category="bogus",
                lhs=pat("(diag_mul (diag_div ?x ?c) ?s)"),
                rhs=pat("(diag_mul ?x (vec_mul ?s ?c))"),
                description="UNSOUND: multiplies col_scales instead of dividing",
            ),
            "(hlx w2 (in x:F32[4,64] c:F32[64] s:F32[64]) (let a (diag_div x c)) (let y (diag_mul a s)) (out y))",
        ),
        (
            RewriteRule(
                name="bogus_swiglu_drop_silu",
                category="bogus",
                lhs=pat("(mul (silu (e8_gemv ?x ?Wg)) (e8_gemv ?x ?Wu))"),
                rhs=pat("(mul (e8_gemv ?x ?Wg) (e8_gemv ?x ?Wu))"),
                description="UNSOUND: drops SiLU nonlinearity in SwiGLU",
            ),
            "(hlx w3 (in x:F32[4,64] Wg:E8[32,64] Wu:E8[32,64]) (let g (e8_gemv x Wg)) (let sg (silu g)) (let u (e8_gemv x Wu)) (let y (mul sg u)) (out y))",
        ),
        (
            RewriteRule(
                name="bogus_spin8_identity_drop",
                category="bogus",
                lhs=pat("(spin8 ?x ?q)"),
                rhs=pat("?x"),
                description="UNSOUND: drops SO(8) rotation",
            ),
            "(hlx w4 (in x:F32[4,64] q:Spin8[8,8]) (let y (spin8 x q)) (out y))",
        ),
        (
            RewriteRule(
                name="bogus_drop_nonunit_scale",
                category="bogus",
                lhs=pat("(scale ?x alpha=2.0)"),
                rhs=pat("?x"),
                description="UNSOUND: drops 2.0 scale factor",
            ),
            "(hlx w5 (in x:F32[4,64]) (let y (scale x alpha=2.0)) (out y))",
        ),
        (
            RewriteRule(
                name="bogus_tucker_drop_core",
                category="bogus",
                lhs=pat("(matmul_t ?x (tucker_materialize ?U ?c ?V))"),
                rhs=pat("(matmul_t (matmul ?x ?V) ?U)"),
                description="UNSOUND: drops diagonal core c in Tucker factorization",
            ),
            "(hlx w6 (in x:F32[4,64] U:F32[64,8] c:F32[8] V:F32[64,8]) (let W (tucker_materialize U c V)) (let y (matmul_t x W)) (out y))",
        ),
    ]

    for bogus_rule, witness_src in bogus_suite:
        # 1. Standalone rule verification must reject fail-closed
        proof = opt.verify_and_register_rule(bogus_rule, [witness_src])
        assert proof.sound is False, f"Bogus rule {bogus_rule.name} was erroneously accepted!"
        assert proof.max_abs_err_fp32 >= 1e-4
        assert len(opt.rules) == initial_rule_count  # Never promoted!

        # 2. End-to-end superoptimize with injected bogus rule must raise UnsoundRewriteError fail-closed
        with pytest.raises(UnsoundRewriteError):
            opt.superoptimize(
                witness_src,
                extractor="ilp_dag",
                verify_equivalence=True,
                fail_closed=True,
                rules_override=[bogus_rule],
            )


# =============================================================================
# 7. End-to-End Benchmark Receipt Test
# =============================================================================
def test_end_to_end_benchmark_egraph_superoptimizer() -> None:
    """End-to-end benchmark must pass every quantitative gate and serialize cleanly with allow_nan=False."""
    rep = benchmark_egraph_superoptimizer(seed=2904)
    serialized = json.dumps(rep, allow_nan=False)
    assert len(serialized) > 100

    assert rep["phase_ordering"]["egraph_ops_5090"] == 2
    assert rep["phase_ordering"]["egraph_ops_spark"] == 3
    assert rep["phase_ordering"]["greedy_ops"] > rep["phase_ordering"]["egraph_ops_5090"]
    assert rep["phase_ordering"]["equivalent_programs_5090"] >= 100_000
    assert rep["phase_ordering"]["max_abs_err_fp32"] < STRICT_FP32_ERR_TOL

    assert rep["moe_tucker_k4"]["hbm_reduction_ratio"] > 10.0
    assert rep["moe_tucker_k4"]["cpu_measured_speedup_x"] > 1.0
    assert rep["moe_tucker_k4"]["max_abs_err_fp32"] < STRICT_FP32_ERR_TOL

    assert rep["deltanet_wy_hw_adapt"]["rtx_5090_chosen_chunk_size"] == 64
    assert rep["deltanet_wy_hw_adapt"]["dgx_spark_chosen_chunk_size"] == 32
    assert rep["deltanet_wy_hw_adapt"]["max_abs_err_fp32"] < STRICT_FP32_ERR_TOL

    assert rep["cross_layer_residual_parseval"]["opt_ops"] == 3
    assert rep["cross_layer_residual_parseval"]["max_abs_err_fp32"] < STRICT_FP32_ERR_TOL
