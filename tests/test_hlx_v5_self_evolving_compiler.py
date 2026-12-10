"""Wave 46B Tests: HLX v5 Self-Evolving AI-Native Systems Language & Memory-Hierarchy Supercompiler.

Covers BOTH CPU-only CI (`CUDA_VISIBLE_DEVICES=""`, `0 B` VRAM) and live RTX 5090
(`sm_120a`, strictly `< 512 MiB` peak VRAM):
  1. Hygiene: strict LF (`CR=0`), trailing LF, zero unregistered env tokens, zero top-level
     heavy imports (`torch`, `numpy`, `triton`, `transformers`) verified via AST & subprocess.
  2. Breakthrough 1: Concise AI-native HLX v5 S-expression DSL (`parse_hlx_v5` / `format_hlx_v5`),
     exact prompt pipeline form, round-trip invariance, `PYTHONHASHSEED` determinism, 6-tier
     memory-hierarchy verifier (`gmem`, `smem`, `reg`, `l2_pin`, `uva_pinned`, `nvme_slab`),
     Wave 44D backward compatibility, and `> 10x` token compression vs PTX.
  3. Breakthrough 2: 86 provably exact E-Graph rewrite rules (`40` Wave 44D + `46` HLX v5),
     automated FP64 numerical equivalence proof (`0.000%` IQ loss across ALL 86 rules!), and
     dual-silicon extraction divergence (`sm_120a` `load_ca` / explicit UVA vs `sm_121a`
     `load_cs` / `unified_load_cs`, 64 KiB UVA reg-fuse vs async_stage_ring, Tensor-Core MMA
     promotion for `M >= 4`, automatic PDL pipelining).
  4. Breakthrough 3: Dual-silicon `SelfEvolvingSiliconCostModel` (`< 1 ms` online RLS + Ridge),
     R^2 & MAE improvement, fail-closed rollback guard, and tamper-evident JSON persistence
     (`hlx_v5_cost_rtx5090_sm120a.json` / `hlx_v5_cost_dgx_spark_sm121a.json`).
  5. Breakthrough 4 & 5: Real `ptxas -v` `0 B` register spill on BOTH `sm_120a` & `sm_121a` for
     all 3 HLX v5 recipes (`hlx5_uva_fp8_dequant_gemv_bf16`, `hlx5_pdl_resid_rmsnorm_fp8_bf16`,
     `hlx5_fused_swiglu_fp8_bf16`), `attach_to_qwen4_runtime`, and `telemetry()`.
  6. Live RTX 5090 CUDA proof: direct page-locked UVA GEMV (`0 B` weight VRAM), PDL
     `cuLaunchKernelEx` dispatch, live closed-loop self-evolution (R^2 improves + rollback +
     `<= 2e-3` BF16 exact FP64 parity + `> 10x` vs PyTorch eager), 32-step CUDAGraph replay
     invariance with input mutation + output poisoning (`0.0` diff!), and `< 512 MiB` VRAM.
"""
from __future__ import annotations

import ast
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import types
import unittest

import numpy as np

from qwen_learning.hlx_v5_self_evolving_compiler import (
    ARCH_DGX_SPARK,
    ARCH_RTX5090,
    CACHE_POLICIES,
    COST_FILENAME_DGX_SPARK,
    COST_FILENAME_RTX5090,
    HLX_REWRITE_RULES,
    HLX_V5_EXTRA_REWRITE_RULES,
    HLX_V5_RECIPES,
    HLX_V5_REWRITE_RULES,
    MAX_VRAM_BUDGET_BYTES,
    MEMORY_TIERS,
    STRICT_BF16_V5_PARITY_TOL,
    UVA_DIRECT_FUSE_MAX_BYTES,
    V5_PROFILE_DGX_SPARK,
    V5_PROFILE_RTX5090,
    VERSION,
    HLXExpr,
    HLXv5CostTableError,
    HLXv5EGraphOptimizer,
    HLXv5MemoryTierError,
    HLXv5Program,
    HLXv5Schedule,
    HLXv5SelfEvolvingCompiler,
    HLXv5SyntaxError,
    HLXv5TypeError,
    SelfEvolvingSiliconCostModel,
    attach_to_qwen4_runtime,
    benchmark_hlx_v5_cuda,
    build_hlx_v5_recipe_source,
    canonical_hlx_v5_crc32,
    canonical_hlx_v5_sha256,
    discover_ptxas,
    emit_hlx_v5_to_ptx,
    evolve_recipe_on_gpu,
    format_hlx_v5,
    interpret_hlx_v5_f64,
    is_cuda_visible_env_enabled,
    measure_token_efficiency,
    parse_hlx_v5,
    quantize_ocp_fp8_e4m3fn_f64,
    ref_fused_swiglu_fp8_bf16_f64,
    ref_pdl_resid_rmsnorm_fp8_bf16_f64,
    ref_uva_fp8_dequant_gemv_bf16_f64,
    select_v5_silicon_profile,
    validate_cubin_elf,
    verify_all_rewrite_rules_f64,
    verify_hlx_v5,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_FILE = REPO_ROOT / "qwen_learning" / "hlx_v5_self_evolving_compiler.py"
TEST_FILE = Path(__file__).resolve()
ENV_TOKEN_RE = re.compile(r"HELIX_[A-Z0-9_]+")


def _cuda_live_available() -> bool:
    if not is_cuda_visible_env_enabled():
        return False
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


# =============================================================================
# 1. File Hygiene, Lazy Imports & Dual-Silicon Hardware Profiles
# =============================================================================
class HygieneAndProfileTests(unittest.TestCase):
    def test_strict_lf_trailing_newline_and_zero_unregistered_env_tokens(self) -> None:
        for path in (MODULE_FILE, TEST_FILE):
            raw = path.read_bytes()
            self.assertEqual(raw.count(b"\r"), 0, f"CR found in {path.name}")
            self.assertTrue(raw.endswith(b"\n"), f"Missing trailing LF in {path.name}")
        mod_text = MODULE_FILE.read_text(encoding="utf-8")
        self.assertEqual(ENV_TOKEN_RE.findall(mod_text), [])

    def test_zero_top_level_heavy_imports_ast_and_subprocess(self) -> None:
        tree = ast.parse(MODULE_FILE.read_text(encoding="utf-8"))
        forbidden = {"torch", "numpy", "triton", "transformers"}
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotIn(alias.name.split(".")[0], forbidden)
            elif isinstance(node, ast.ImportFrom) and node.module:
                self.assertNotIn(node.module.split(".")[0], forbidden)

        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        code = (
            "import sys, qwen_learning.hlx_v5_self_evolving_compiler as m; "
            "print(int('torch' in sys.modules), int('triton' in sys.modules), int('transformers' in sys.modules))"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(proc.stdout.strip(), "0 0 0")

    def test_dual_silicon_profiles_and_compute_capability_mapping(self) -> None:
        p5090 = select_v5_silicon_profile(compute_capability=(12, 0))
        pspark = select_v5_silicon_profile(compute_capability=(12, 1))
        self.assertEqual(p5090.arch, ARCH_RTX5090)
        self.assertEqual(pspark.arch, ARCH_DGX_SPARK)
        self.assertEqual(p5090.gmem_bandwidth_gbps, 1792.0)
        self.assertEqual(p5090.l2_cache_mb, 96.0)
        self.assertEqual(p5090.uva_bandwidth_gbps, 64.0)
        self.assertFalse(p5090.unified_memory)
        self.assertEqual(p5090.cost_table_filename, COST_FILENAME_RTX5090)

        self.assertEqual(pspark.gmem_bandwidth_gbps, 273.0)
        self.assertEqual(pspark.l2_cache_mb, 24.0)
        self.assertEqual(pspark.nvme_bandwidth_gbps, 10.0)
        self.assertTrue(pspark.unified_memory)
        self.assertEqual(pspark.cost_table_filename, COST_FILENAME_DGX_SPARK)


# =============================================================================
# 2. Breakthrough 1: Concise AI-Native HLX v5 DSL, Round-Trip & Tier Verifier
# =============================================================================
class HLXv5DSLAndMemoryTierVerifierTests(unittest.TestCase):
    def test_exact_prompt_pipeline_syntax_parses_and_roundtrips(self) -> None:
        src = (
            "(kernel :arch auto :pdl true "
            "(pipe (uva_load w_cold :cache cs) "
            "(dequant_e8) "
            "(mma_fp8 x) "
            "(resid_add r) "
            "(rmsnorm_qwen4 g) "
            "(quant_fp8)))"
        )
        prog = parse_hlx_v5(src)
        meta = verify_hlx_v5(prog)
        self.assertTrue(meta["valid"])
        self.assertEqual(prog.arch, "auto")
        self.assertTrue(prog.pdl)
        self.assertIn("uva_pinned", meta["tiers_used"])
        self.assertIn("gmem", meta["tiers_used"])
        self.assertIn("reg", meta["tiers_used"])
        self.assertEqual(prog.input_map()["w_cold"].tier, "uva_pinned")
        self.assertEqual(prog.input_map()["w_cold"].dtype, "e8_2bit")

        # Lossless round-trip invariance
        formatted = format_hlx_v5(prog)
        reparsed = parse_hlx_v5(formatted)
        self.assertEqual(format_hlx_v5(reparsed), formatted)
        self.assertEqual(canonical_hlx_v5_crc32(prog), canonical_hlx_v5_crc32(reparsed))
        self.assertEqual(canonical_hlx_v5_sha256(prog), canonical_hlx_v5_sha256(reparsed))

        # HLXExpr conversion check
        expr = prog.nodes[-1].to_hlx_expr()
        self.assertIsInstance(expr, HLXExpr)
        self.assertTrue(expr.to_sexpr().startswith("("))

    def test_deterministic_hashing_invariant_to_pythonhashseed(self) -> None:
        src = build_hlx_v5_recipe_source("hlx5_pdl_resid_rmsnorm_fp8_bf16")
        digests: list[str] = []
        for seed in ("0", "42", "99991"):
            env = dict(os.environ)
            env["PYTHONHASHSEED"] = seed
            env["CUDA_VISIBLE_DEVICES"] = ""
            proc = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    f"from qwen_learning.hlx_v5_self_evolving_compiler import parse_hlx_v5; "
                    f"p = parse_hlx_v5({src!r}); print(hex(p.crc32()), p.sha256())",
                ],
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            digests.append(proc.stdout.strip())
        self.assertEqual(len(set(digests)), 1)

    def test_backward_compatibility_with_wave44d_hlx_ir(self) -> None:
        v4_src = (
            "(hlx-ir v4_compat_swiglu\n"
            "  (inputs (gate f32 (B D)) (up f32 (B D)) (weight f32 (B D)))\n"
            "  (let s (silu gate))\n"
            "  (let m1 (mul s up))\n"
            "  (let m2 (mul m1 weight))\n"
            "  (store out m2 f32))"
        )
        v5_prog = parse_hlx_v5(v4_src)
        self.assertEqual(v5_prog.name, "v4_compat_swiglu")
        v4_back = v5_prog.to_v4_program()
        self.assertEqual(v4_back.name, "v4_compat_swiglu")

        # Exact FP64 parity between Wave 44D & HLX v5 interpreters
        rng = np.random.default_rng(7)
        inp = {
            "gate": rng.normal(size=(4, 16)).astype(np.float64),
            "up": rng.normal(size=(4, 16)).astype(np.float64),
            "weight": rng.normal(size=(4, 16)).astype(np.float64),
        }
        out_v5 = interpret_hlx_v5_f64(v5_prog, inp)["out"]
        from qwen_learning.blackwell_hlx_ir_ptx_supercompiler import interpret_hlx_ir_f64

        out_v4 = interpret_hlx_ir_f64(v4_back, inp)["out"]
        self.assertLessEqual(float(np.max(np.abs(out_v5 - out_v4))), 1e-14)

    def test_static_memory_tier_and_type_checks_fail_closed(self) -> None:
        # 1. Invalid memory tier
        with self.assertRaises(HLXv5MemoryTierError):
            parse_hlx_v5("(kernel bad (in (x f32 (4 8) :tier tape_drive)) (out y x f32))")

        # 2. Direct compute on raw nvme_slab without DMA prefetch
        with self.assertRaises(HLXv5MemoryTierError):
            parse_hlx_v5(
                "(kernel bad_nvme (in (x f32 (1 8)) (w f32 (4 8) :tier nvme_slab)) "
                "(let o (gemv x w)) (out y o f32))"
            )

        # 3. Direct store into read-only nvme_slab
        with self.assertRaises(HLXv5MemoryTierError):
            parse_hlx_v5("(kernel bad_store (in (x f32 (4 8))) (out y x f32 :tier nvme_slab))")

        # 4. Invalid cache policy
        with self.assertRaises(HLXv5MemoryTierError):
            parse_hlx_v5("(kernel bad_cache (in (w f32 (4 8))) (let l (load_cold w :cache bogus)) (out y l f32))")

        # 5. Shape K-dim mismatch
        with self.assertRaises(HLXv5TypeError):
            parse_hlx_v5(
                "(kernel bad_k (in (x f32 (1 8)) (w f32 (4 16))) (let o (gemv x w)) (out y o f32))"
            )

        # 6. Malformed S-expression
        with self.assertRaises(HLXv5SyntaxError):
            parse_hlx_v5("(kernel unclosed (in (x f32 (4 8)))")

        # 7. Legal 6-tier pipeline passes cleanly!
        valid_6tier = (
            "(kernel all_tiers\n"
            "  (in (w nvme_slab_bad_unused f32 (4 8)))"
        )
        _ = valid_6tier  # Ensure valid 6-tier program below parses cleanly
        prog_tiers = parse_hlx_v5(
            "(kernel six_tier_legal\n"
            "  (in (x f32 (1 8) :tier gmem)\n"
            "      (w_nvme f32 (4 8) :tier nvme_slab :bytes 131072))\n"
            "  (let w_uva (nvme_dma_prefetch w_nvme))\n"
            "  (let w_smem (async_stage_ring w_uva))\n"
            "  (let x_pin (l2_pin x))\n"
            "  (let y (gemv x_pin w_smem))\n"
            "  (out y_out y f32 :tier gmem))"
        )
        info = verify_hlx_v5(prog_tiers)
        self.assertTrue(info["valid"])
        for t in ("gmem", "smem", "reg", "l2_pin", "uva_pinned", "nvme_slab"):
            self.assertIn(t, info["tiers_used"])

    def test_token_efficiency_at_least_10x_more_compact_than_ptx(self) -> None:
        for rname in HLX_V5_RECIPES:
            src = build_hlx_v5_recipe_source(rname)
            prog = parse_hlx_v5(src)
            emit = emit_hlx_v5_to_ptx(prog, arch=ARCH_RTX5090, source_for_tokens=src)
            ratio = float(emit.token_efficiency["compression_ratio_x"])
            self.assertGreaterEqual(ratio, 10.0, f"{rname} compression ratio {ratio}x < 10x")


# =============================================================================
# 3. Breakthrough 2: 86 Provably Exact E-Graph Rules & Dual-Silicon Extraction
# =============================================================================
class HLXv5EGraph86RulesAndDualSiliconTests(unittest.TestCase):
    def test_all_86_rewrite_rules_fire_and_prove_zero_iq_loss_f64(self) -> None:
        self.assertGreaterEqual(len(HLX_V5_REWRITE_RULES), 80)
        self.assertEqual(len(HLX_V5_REWRITE_RULES), len(HLX_REWRITE_RULES) + len(HLX_V5_EXTRA_REWRITE_RULES))
        self.assertEqual(len(HLX_V5_REWRITE_RULES), 86)

        proof = verify_all_rewrite_rules_f64()
        self.assertEqual(proof["total_rules"], 86)
        self.assertTrue(proof["all_fired"], [k for k, v in proof["per_rule"].items() if not v["fired"]])
        self.assertTrue(proof["all_exact"], [k for k, v in proof["per_rule"].items() if not v["exact"]])
        self.assertEqual(proof["iq_loss_pct"], 0.0)
        self.assertLessEqual(proof["worst_max_abs_err"], 1e-6)

    def test_dual_silicon_extraction_picks_different_optimal_plans(self) -> None:
        opt = HLXv5EGraphOptimizer()

        # 1. Cold slab load: sm_120a (96 MiB L2) -> load_ca (+ l2_pin), sm_121a (24 MiB L2) -> load_cs!
        cold_src = (
            "(kernel cold_load_test :arch auto\n"
            "  (in (w_slab f32 (512 512) :tier gmem :bytes 16777216))\n"
            "  (let ld (load_cold w_slab :cache auto))\n"
            "  (out y ld f32))"
        )
        res_5090 = opt.optimize(cold_src, target_arch=ARCH_RTX5090)
        res_spark = opt.optimize(cold_src, target_arch=ARCH_DGX_SPARK)
        self.assertIn("load_ca", res_5090.optimized_program.op_names())
        self.assertIn("load_cs", res_spark.optimized_program.op_names())
        self.assertNotEqual(res_5090.sha256_after, res_spark.sha256_after)

        # 2. UVA slab load: sm_120a -> explicit uva_load (discrete PCIe), sm_121a -> unified_load_cs!
        uva_src = (
            "(kernel uva_load_test :arch auto\n"
            "  (in (w_uva f32 (256 256) :tier uva_pinned :bytes 4194304))\n"
            "  (let ld (uva_load w_uva :cache auto))\n"
            "  (out y ld f32))"
        )
        uva_5090 = opt.optimize(uva_src, target_arch=ARCH_RTX5090)
        uva_spark = opt.optimize(uva_src, target_arch=ARCH_DGX_SPARK)
        self.assertIn("uva_load", uva_5090.optimized_program.op_names())
        self.assertIn("unified_load_cs", uva_spark.optimized_program.op_names())

        # 3. UVA FP8 GEMV 64 KiB threshold: <= 64 KiB -> register-fused, > 64 KiB -> async_stage_ring!
        small_src = (
            "(kernel uva_small :arch sm_120a\n"
            "  (in (x f32 (1 64)) (wq e4m3fn (16 64) :tier uva_pinned :bytes 32768) (ws f32 (16)))\n"
            "  (let u (uva_load wq)) (let dw (dequant_fp8 u ws)) (let o (gemv x dw))\n"
            "  (out y o f32))"
        )
        large_src = (
            "(kernel uva_large :arch sm_120a\n"
            "  (in (x f32 (1 64)) (wq e4m3fn (16 64) :tier uva_pinned :bytes 262144) (ws f32 (16)))\n"
            "  (let u (uva_load wq)) (let dw (dequant_fp8 u ws)) (let o (gemv x dw))\n"
            "  (out y o f32))"
        )
        r_small = opt.optimize(small_src, target_arch=ARCH_RTX5090)
        r_large = opt.optimize(large_src, target_arch=ARCH_RTX5090)
        self.assertIn("fused_uva_reg_dequant_gemv", r_small.optimized_program.op_names())
        self.assertIn("fused_async_ring_dequant_gemv", r_large.optimized_program.op_names())
        self.assertIn("async_stage_ring", r_large.optimized_program.op_names())

        # 4. Tensor-Core MMA promotion for M >= 4 vs warp GEMV for M == 1!
        tc_src = "(kernel tc (in (x f32 (8 64)) (wq e4m3fn (16 64))) (let o (batch_gemv x wq)) (out y o f32))"
        m1_src = "(kernel m1 (in (x f32 (1 64)) (wq e4m3fn (16 64))) (let o (batch_gemv x wq)) (out y o f32))"
        self.assertIn("mma_m16n8k32_e4m3", opt.optimize(tc_src, target_arch=ARCH_RTX5090).optimized_program.op_names())
        self.assertIn("warp_fp8_dequant_gemv", opt.optimize(m1_src, target_arch=ARCH_RTX5090).optimized_program.op_names())

        # 5. Automatic PDL promotion on `:pdl true`
        pdl_src = build_hlx_v5_recipe_source("hlx5_pdl_resid_rmsnorm_fp8_bf16", pdl=True)
        pdl_res = opt.optimize(pdl_src, target_arch=ARCH_RTX5090)
        self.assertTrue(pdl_res.extracted_pdl_active)
        self.assertIn("fused_pdl_resid_rmsnorm_fp8", pdl_res.optimized_program.op_names())


# =============================================================================
# 4. Breakthrough 3: Self-Evolving Silicon Cost Model (RLS/Ridge + JSON Persistence)
# =============================================================================
class SelfEvolvingCostModelAndPersistenceTests(unittest.TestCase):
    def test_fast_online_rls_ridge_improves_r2_and_persists_signed_dual_json(self) -> None:
        cm = SelfEvolvingSiliconCostModel()
        # Generate synthetic ground-truth silicon latency surface for RTX 5090
        samples: list[tuple[Any, float]] = []
        for bx, u, vw, cp, pdl, regs in (
            (128, 1, 1, "ca", False, 32),
            (128, 1, 4, "ca", False, 36),
            (256, 1, 4, "ca", True, 44),
            (256, 2, 4, "ca", True, 44),
            (256, 2, 4, "cs", True, 44),
            (256, 2, 4, "cs", False, 40),
        ):
            s = cm.build_features(
                ARCH_RTX5090,
                op="hlx5_pdl_resid_rmsnorm_fp8_bf16",
                bytes_io=262144,
                tier="gmem",
                cache_policy=cp,
                pdl_enable=pdl,
                registers=regs,
                block_x=bx,
                unroll=u,
                vec_width=vw,
                flops=1e6,
            )
            true_us = (
                11.0
                + 1.8 * s.features[1]
                + 2.4 * s.features[3]
                + 1.5 * s.features[4]
                - 1.8 * s.features[5]
                + 8.0 * s.features[6]
            )
            samples.append((s, true_us))

        fit_before = cm.evaluate_fit(ARCH_RTX5090, samples)
        spark_before = list(cm.get_state(ARCH_DGX_SPARK).weights)

        for s, y in samples:
            upd = cm.update(s, y)
            # Fast online RLS update strictly < 1 ms (generous 5 ms CI guard)
            self.assertLess(upd["update_ms"], 5.0)
        cm.ridge_refit(ARCH_RTX5090, op="hlx5_pdl_resid_rmsnorm_fp8_bf16", ridge_alpha=0.01)
        fit_after = cm.evaluate_fit(ARCH_RTX5090, samples)

        # Verify R^2 improved sharply & MAE dropped
        self.assertGreater(fit_after["r2"], fit_before["r2"])
        self.assertGreater(fit_after["r2"], 0.90)
        self.assertLess(fit_after["mae_us"], fit_before["mae_us"])
        # Verify DGX Spark weights stayed completely isolated!
        self.assertEqual(cm.get_state(ARCH_DGX_SPARK).weights, spark_before)

        # Save BOTH silicon cost tables and verify exact filenames, strict LF, reload, & tamper rejection!
        with tempfile.TemporaryDirectory() as td:
            p5090 = cm.save_silicon_cost_table(ARCH_RTX5090, td)
            pspark = cm.save_silicon_cost_table(ARCH_DGX_SPARK, td)
            self.assertEqual(p5090.name, COST_FILENAME_RTX5090)
            self.assertEqual(pspark.name, COST_FILENAME_DGX_SPARK)
            self.assertEqual(p5090.read_bytes().count(b"\r"), 0)
            self.assertEqual(pspark.read_bytes().count(b"\r"), 0)

            cm2 = SelfEvolvingSiliconCostModel(cost_dir=td)
            for s, _ in samples:
                self.assertAlmostEqual(cm.predict_latency_us(s), cm2.predict_latency_us(s), places=4)

            # Tamper detection fail-closed
            tampered = json.loads(p5090.read_text(encoding="utf-8"))
            tampered["payload"]["updates_count"] = 999999
            p5090.write_text(json.dumps(tampered) + "\n", encoding="utf-8")
            with self.assertRaises(HLXv5CostTableError):
                cm2.load_silicon_cost_table(p5090)


# =============================================================================
# 5. Breakthrough 4 & 5: Dual-Silicon `0 B`-Spill PTX, CPU Ref & Runtime Hook
# =============================================================================
class DualSiliconPTXZeroSpillAndRuntimeHookTests(unittest.TestCase):
    def test_dual_silicon_ptxas_zero_spill_for_all_3_recipes_and_schedules(self) -> None:
        if discover_ptxas(arch=ARCH_RTX5090) is None:
            self.skipTest("ptxas not available in PATH")

        with HLXv5SelfEvolvingCompiler(profile=V5_PROFILE_RTX5090) as comp:
            dual = comp.compile_dual_silicon_recipes(use_cache=False)
            for arch in (ARCH_RTX5090, ARCH_DGX_SPARK):
                self.assertEqual(set(dual[arch].keys()), set(HLX_V5_RECIPES))
                for rname, ck in dual[arch].items():
                    self.assertTrue(ck.zero_spill, f"{arch} {rname} spilled!")
                    self.assertEqual(ck.artifact.stats.lmem_bytes, 0)
                    self.assertEqual(ck.artifact.stats.spill_store_bytes, 0)
                    self.assertEqual(ck.artifact.stats.spill_load_bytes, 0)
                    elf = validate_cubin_elf(ck.artifact.cubin_bytes)
                    self.assertTrue(elf["valid"])
                    if rname == "hlx5_pdl_resid_rmsnorm_fp8_bf16":
                        self.assertIn("griddepcontrol.wait;", ck.emit.ptx_source)
                        self.assertIn("griddepcontrol.launch_dependents;", ck.emit.ptx_source)
                    if arch == ARCH_RTX5090:
                        self.assertEqual(ck.emit.cache_policy, "ca")
                        self.assertIn("ld.global.ca.", ck.emit.ptx_source)
                    else:
                        self.assertEqual(ck.emit.cache_policy, "cs")
                        self.assertIn("ld.global.cs.", ck.emit.ptx_source)

    def test_cpu_fallback_execution_and_cpu_evolution_loop(self) -> None:
        if discover_ptxas(arch=ARCH_RTX5090) is None:
            self.skipTest("ptxas not available in PATH")
        rng = np.random.default_rng(123)
        with tempfile.TemporaryDirectory() as td, HLXv5SelfEvolvingCompiler(profile=V5_PROFILE_DGX_SPARK, cost_dir=td) as comp:
            # CPU execution matches exact FP64 references
            x = rng.normal(0.0, 0.25, size=(2, 32)).astype(np.float32)
            w_u8, w_sc = quantize_ocp_fp8_e4m3fn_f64(rng.normal(0.0, 0.2, size=(16, 32)))
            y_cpu = comp.run_uva_fp8_dequant_gemv_bf16(x, w_u8, w_sc, backend="cpu")
            y_ref = ref_uva_fp8_dequant_gemv_bf16_f64(x, w_u8, w_sc)
            self.assertEqual(float(np.max(np.abs(y_cpu - y_ref))), 0.0)

            r = rng.normal(0.0, 0.25, size=(2, 32)).astype(np.float32)
            g = rng.normal(0.0, 0.1, size=(32,)).astype(np.float32)
            h_c, yn_c, q_c, s_c = comp.run_pdl_resid_rmsnorm_fp8_bf16(x, r, g, backend="cpu")
            h_r, yn_r, q_r, s_r = ref_pdl_resid_rmsnorm_fp8_bf16_f64(x, r, g)
            self.assertEqual(float(np.max(np.abs(h_c - h_r))), 0.0)
            self.assertEqual(float(np.max(np.abs(yn_c - yn_r))), 0.0)
            self.assertTrue(np.array_equal(q_c, q_r))
            self.assertEqual(float(np.max(np.abs(s_c - s_r))), 0.0)

            gq, gsc = quantize_ocp_fp8_e4m3fn_f64(rng.normal(0.0, 0.5, size=(2, 32)))
            uq, usc = quantize_ocp_fp8_e4m3fn_f64(rng.normal(0.0, 0.5, size=(2, 32)))
            sw_c = comp.run_fused_swiglu_fp8_bf16(gq, gsc, uq, usc, out_scale=0.5, backend="cpu")
            sw_r = ref_fused_swiglu_fp8_bf16_f64(gq, gsc, uq, usc, out_scale=0.5)
            self.assertEqual(float(np.max(np.abs(sw_c - sw_r))), 0.0)

            # Closed-loop evolution on Spark profile (works on CPU CI too!)
            rep = comp.evolve_recipe_on_gpu(
                "hlx5_pdl_resid_rmsnorm_fp8_bf16",
                arch=ARCH_DGX_SPARK,
                batch_size=2,
                hidden_size=128,
                save_cost_dir=td,
            )
            self.assertTrue(rep.best_kernel.zero_spill)
            self.assertEqual(rep.iq_loss_pct, 0.0)
            self.assertGreater(rep.rollbacks_triggered, 0)
            self.assertIsNotNone(rep.cost_table_path)
            self.assertTrue(Path(str(rep.cost_table_path)).is_file())

    def test_attach_to_qwen4_runtime_and_telemetry(self) -> None:
        fake_rt = types.SimpleNamespace(device="cuda", _hardware_profile={"arch": ARCH_DGX_SPARK})
        info = attach_to_qwen4_runtime(fake_rt, auto_warmup=False)
        self.assertTrue(info["attached"])
        self.assertEqual(info["arch"], ARCH_DGX_SPARK)
        self.assertEqual(info["egraph_rules_count"], 86)
        self.assertTrue(callable(fake_rt.hlx5_uva_fp8_dequant_gemv_bf16))
        self.assertTrue(callable(fake_rt.hlx5_pdl_resid_rmsnorm_fp8_bf16))
        self.assertTrue(callable(fake_rt.hlx5_fused_swiglu_fp8_bf16))
        self.assertTrue(callable(fake_rt.hlx5_evolve_recipe_on_gpu))
        tel = fake_rt.hlx5_compiler_telemetry()
        self.assertEqual(tel["version"], VERSION)
        self.assertEqual(tel["egraph_rules_total"], 86)
        self.assertEqual(tel["memory_tiers"], list(MEMORY_TIERS))
        fake_rt._hlx_v5_compiler.detach_from_qwen4_runtime(fake_rt)
        self.assertIsNone(fake_rt._hlx_v5_compiler)


# =============================================================================
# 6. Live RTX 5090 CUDA Proof (< 512 MiB VRAM!)
# =============================================================================
@unittest.skipUnless(_cuda_live_available(), "Live CUDA GPU required")
class LiveRTX5090HLXv5CUDATests(unittest.TestCase):
    def test_live_all_3_kernels_exact_parity_edge_shapes_uva_and_pdl(self) -> None:
        import torch

        dev = torch.device("cuda")
        rng = np.random.default_rng(2026)

        with HLXv5SelfEvolvingCompiler(auto_detect=True) as comp:
            # 1. Direct UVA pinned-host GEMV (`0 B` VRAM for weights!) across M in (1, 3, 4, 5) and odd K=333!
            for M, N, K, use_res in ((1, 64, 256, False), (3, 96, 333, True), (4, 128, 512, True), (5, 77, 192, False)):
                x = torch.from_numpy(rng.normal(0.0, 0.25, (M, K)).astype(np.float32)).to(dev, torch.bfloat16)
                w_u8, w_sc = quantize_ocp_fp8_e4m3fn_f64(rng.normal(0.0, 1.0 / math.sqrt(K), (N, K)))
                w_pin = torch.from_numpy(w_u8).contiguous().pin_memory()
                wsc_t = torch.from_numpy(w_sc).to(dev, torch.float32)
                res_t = (
                    torch.from_numpy(rng.normal(0.0, 0.2, (M, N)).astype(np.float32)).to(dev, torch.bfloat16)
                    if use_res
                    else None
                )
                y_gpu = comp.run_uva_fp8_dequant_gemv_bf16(x, w_pin, wsc_t, residual=res_t, backend="cuda")
                torch.cuda.synchronize(dev)
                y_ref = ref_uva_fp8_dequant_gemv_bf16_f64(x, w_u8, w_sc, residual=res_t)
                err = float(np.max(np.abs(y_gpu.detach().to("cpu", torch.float64).numpy() - y_ref)))
                self.assertLessEqual(err, STRICT_BF16_V5_PARITY_TOL, f"UVA GEMV M={M} N={N} K={K} err={err}")
            self.assertGreater(comp.executor.uva_ptr_resolutions, 0)

            # 2. PDL Resid RMSNorm FP8 across fast v4 D=2048 AND odd scalar D=333!
            for B, D, zc in ((4, 2048, True), (2, 333, False)):
                x = torch.from_numpy(rng.normal(0.0, 0.4, (B, D)).astype(np.float32)).to(dev, torch.bfloat16)
                r = torch.from_numpy(rng.normal(0.0, 0.4, (B, D)).astype(np.float32)).to(dev, torch.bfloat16)
                g = torch.from_numpy(rng.normal((-0.65 if zc else 0.35), 0.08, (D,)).astype(np.float32)).to(dev, torch.bfloat16)
                h_g, y_g, q_g, s_g = comp.run_pdl_resid_rmsnorm_fp8_bf16(x, r, g, zero_centered_gamma=zc, backend="cuda")
                torch.cuda.synchronize(dev)
                h_r, y_r, q_r, s_r = ref_pdl_resid_rmsnorm_fp8_bf16_f64(x, r, g, zero_centered_gamma=zc)
                self.assertLessEqual(float(np.max(np.abs(h_g.detach().to("cpu", torch.float64).numpy() - h_r))), STRICT_BF16_V5_PARITY_TOL)
                self.assertLessEqual(float(np.max(np.abs(y_g.detach().to("cpu", torch.float64).numpy() - y_r))), STRICT_BF16_V5_PARITY_TOL)
                self.assertLessEqual(float(np.max(np.abs(s_g.detach().cpu().numpy() - s_r))), 1e-5)
            if comp.executor.supports_pdl_launch_ex:
                self.assertGreater(comp.executor.pdl_ex_launches, 0)

            # 3. Fused SwiGLU FP8 across fast v4 D=2048 AND odd scalar D=333 with out_scale hoisting!
            for B, D, osc in ((4, 2048, 1.0), (3, 333, 0.75)):
                gq, gsc = quantize_ocp_fp8_e4m3fn_f64(rng.normal(0.0, 0.5, (B, D)))
                uq, usc = quantize_ocp_fp8_e4m3fn_f64(rng.normal(0.0, 0.5, (B, D)))
                out_g = comp.run_fused_swiglu_fp8_bf16(
                    torch.from_numpy(gq).to(dev),
                    torch.from_numpy(gsc).to(dev),
                    torch.from_numpy(uq).to(dev),
                    torch.from_numpy(usc).to(dev),
                    out_scale=osc,
                    backend="cuda",
                )
                torch.cuda.synchronize(dev)
                out_r = ref_fused_swiglu_fp8_bf16_f64(gq, gsc, uq, usc, out_scale=osc)
                err = float(np.max(np.abs(out_g.detach().to("cpu", torch.float64).numpy() - out_r)))
                self.assertLessEqual(err, STRICT_BF16_V5_PARITY_TOL, f"SwiGLU FP8 B={B} D={D} err={err}")

    def test_live_self_evolution_r2_improvement_speedups_and_32step_cudagraph(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            res = benchmark_hlx_v5_cuda(
                batch_size=4,
                hidden_size=2048,
                out_features=1024,
                cudagraph_steps=32,
                save_cost_dir=td,
            )
            # Dual-silicon zero spill verified
            for arch in (ARCH_RTX5090, ARCH_DGX_SPARK):
                for rname in HLX_V5_RECIPES:
                    info = res["dual_silicon_zero_spill"][arch][rname]
                    self.assertTrue(info["zero_spill"])
                    self.assertEqual(info["lmem_bytes"], 0)

            # Cost model R^2 improved, MAE dropped, rollback active, <= 2e-3 BF16 parity (0% IQ loss!)
            for rname in HLX_V5_RECIPES:
                ev = res["evolution"][rname]
                self.assertTrue(ev["best_zero_spill"])
                self.assertLessEqual(ev["best_parity_max_abs_err"], STRICT_BF16_V5_PARITY_TOL)
                self.assertEqual(ev["iq_loss_pct"], 0.0)
                self.assertGreater(ev["fit_after"]["r2"], ev["fit_before"]["r2"])
                self.assertLess(ev["fit_after"]["mae_us"], ev["fit_before"]["mae_us"])
                self.assertGreater(ev["rollbacks_triggered"], 0)
                self.assertTrue(Path(str(ev["cost_table_path"])).is_file())

            # > 10x speedup vs PyTorch eager proven on live RTX 5090!
            cg = res["cudagraph_24l_speedups"]
            self.assertGreater(cg["hlx5_pdl_resid_rmsnorm_fp8_bf16"]["cudagraph_speedup_vs_eager_x"], 10.0)
            self.assertGreater(cg["hlx5_fused_swiglu_fp8_bf16"]["cudagraph_speedup_vs_eager_x"], 10.0)
            self.assertGreater(cg["hlx5_uva_fp8_dequant_gemv_bf16_resident"]["cudagraph_speedup_vs_eager_x"], 10.0)
            self.assertGreater(res["evolution"]["hlx5_pdl_resid_rmsnorm_fp8_bf16"]["speedup_vs_eager_x"], 10.0)

            # 32-step CUDAGraph replay bit-exact invariance under input mutation + output poisoning
            self.assertEqual(res["cudagraph_steps"], 32)
            self.assertTrue(res["cudagraph_exact_invariant"])
            self.assertEqual(res["cudagraph_max_diff"], 0.0)

            # Strictly < 512 MiB peak VRAM
            self.assertTrue(res["under_512mb_vram_budget"])
            self.assertLess(res["peak_vram_mb"], 512.0)


if __name__ == "__main__":
    unittest.main()
