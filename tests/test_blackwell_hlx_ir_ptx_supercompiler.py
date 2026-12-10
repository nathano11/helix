"""Wave 44D Tests: HLX AI-Native IR -> E-Graph Algebraic Optimizer -> Zero-Spill
Blackwell PTX 8.7/8.8 Super-Compiler (`blackwell_hlx_ir_ptx_supercompiler.py`).

Covers BOTH CPU-only CI (`CUDA_VISIBLE_DEVICES=""`, `0 B` VRAM) and live RTX 5090
(`sm_120a`, strictly `< 512 MiB` peak VRAM):
  1. Hygiene: strict LF (`CR=0`), trailing LF, zero unregistered env tokens, zero top-level
     heavy imports (`torch`, `triton`, `transformers`, `numpy`) verified via AST & fresh subprocess.
  2. Dual-silicon profiles (`sm_120a` RTX 5090 / PTX 8.7 & `sm_121a` DGX Spark / PTX 8.8) and
     `torch.cuda.get_device_capability` auto-detection `(12, 1) -> sm_121a` vs `(12, 0) -> sm_120a`.
  3. HLX-IR S-expression DSL, `HLXIRBuilder`, static verifier, FP64 reference interpreter, and
     deterministic `zlib.crc32` / SHA-256 canonical hashing invariant to `PYTHONHASHSEED`.
  4. 40-rule deterministic E-Graph algebraic optimizer proving FMA fusion, `x/sqrt -> x*rsqrt`,
     scale collapse, `bf16->f32->bf16` round-trip elimination, Qwen4 zero-centered RMSNorm
     recognition, and single-pass fusion across all 5 Qwen4 recipes with exact FP64 parity.
  5. Real `ptxas -v` dual-silicon (`sm_120a` & `sm_121a`) compilation with `0 B` spill across
     all 5 built-in recipes (`f32`, `bf16`, `f16`) plus custom elementwise & reduction HLX-IR DAGs.
  6. Self-evolution schedule search (`{block_x, unroll, vec_width, fast_rsqrt}`), signed SHA-256
     receipt persistence + tamper-rejection, `attach_to_qwen4_runtime`, and `telemetry()`.
  7. Live RTX 5090 CUDA parity (`<= 1e-5` FP32, `<= 1e-2` BF16), 32-step `CUDAGraph` replay
     (`0.0` diff), real `3x-15x+` fused speedups, and `< 512 MiB` peak VRAM.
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
from unittest import mock

import numpy as np

from qwen_learning.blackwell_hlx_ir_ptx_supercompiler import (
    ARCH_DGX_SPARK,
    ARCH_RTX5090,
    BUILTIN_RECIPES,
    ELFCLASS64,
    EM_CUDA,
    FP8_E4M3_MAX,
    FP8_SCALE_FLOOR,
    HLX_IR_DTYPES,
    HLX_REWRITE_RULES,
    MAX_VRAM_BUDGET_BYTES,
    PROFILE_DGX_SPARK,
    PROFILE_RTX5090,
    STRICT_BF16_PARITY_TOL,
    STRICT_FP32_PARITY_TOL,
    VERSION,
    HLXBlackwellPTXSupercompiler,
    HLXEGraphOptimizer,
    HLXIRBuilder,
    HLXIRSyntaxError,
    HLXIRTypeError,
    HLXSchedule,
    HLXSupercompilerReceiptError,
    arch_for_compute_capability,
    attach_to_qwen4_runtime,
    benchmark_all_recipes_cuda,
    build_recipe_hlx_ir_source,
    canonical_ir_crc32,
    canonical_ir_sha256,
    dequantize_ocp_fp8_e4m3fn_f64,
    detect_blackwell_arch,
    discover_ptxas,
    eager_affine_resid_skip_torch,
    eager_gated_rmsnorm_torch,
    eager_resid_qwen4_rmsnorm_fp8_torch,
    eager_rope_pair_scale_torch,
    eager_swiglu_scale_torch,
    emit_hlx_ir_to_ptx,
    format_hlx_ir,
    interpret_hlx_ir_f64,
    is_cuda_visible_env_enabled,
    load_and_verify_receipt,
    parse_hlx_ir,
    save_signed_receipt,
    select_supercompiler_profile,
    sign_evolution_receipt,
    validate_cubin_elf,
    verify_evolution_receipt,
    verify_hlx_ir,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_FILE = REPO_ROOT / "qwen_learning" / "blackwell_hlx_ir_ptx_supercompiler.py"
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
# 1. File Hygiene, Lazy Imports & Dual-Silicon Auto-Detection Tests
# =============================================================================
class HygieneAndProfileTests(unittest.TestCase):
    def test_strict_lf_trailing_newline_and_zero_unregistered_env_tokens(self) -> None:
        for path in (MODULE_FILE, TEST_FILE):
            raw = path.read_bytes()
            self.assertEqual(raw.count(b"\r"), 0, f"CR found in {path.name}")
            self.assertTrue(raw.endswith(b"\n"), f"Missing trailing LF in {path.name}")
        mod_text = MODULE_FILE.read_text(encoding="utf-8")
        self.assertEqual(ENV_TOKEN_RE.findall(mod_text), [])

    def test_zero_heavy_imports_ast_and_fresh_subprocess(self) -> None:
        tree = ast.parse(MODULE_FILE.read_text(encoding="utf-8"))
        top_imports: set[str] = set()
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top_imports.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                top_imports.add(node.module.split(".")[0])
        for forbidden in ("torch", "triton", "transformers", "numpy", "scipy"):
            self.assertNotIn(forbidden, top_imports, f"Forbidden top-level import: {forbidden}")

        code = (
            "import json, sys; "
            "import qwen_learning; "
            "before = set(sys.modules); "
            "import qwen_learning.blackwell_hlx_ir_ptx_supercompiler as m; "
            "added = set(sys.modules) - before; "
            "bad_global = [k for k in ('torch', 'triton', 'transformers', 'scipy') if k in sys.modules]; "
            "bad_added = [k for k in ('torch', 'triton', 'transformers', 'numpy', 'scipy') if k in added]; "
            "print(json.dumps({'bad_global': bad_global, 'bad_added': bad_added, 'ver': m.VERSION, 'rules': len(m.HLX_REWRITE_RULES)}))"
        )
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )
        payload = json.loads(proc.stdout.strip().splitlines()[-1])
        self.assertEqual(payload["bad_global"], [], f"Heavy imports leaked globally: {payload['bad_global']}")
        self.assertEqual(payload["bad_added"], [], f"Heavy imports added by module: {payload['bad_added']}")
        self.assertEqual(payload["ver"], VERSION)
        self.assertGreaterEqual(payload["rules"], 30)

    def test_dual_silicon_profiles_and_capability_auto_detection(self) -> None:
        self.assertEqual(PROFILE_RTX5090.arch, ARCH_RTX5090)
        self.assertEqual(PROFILE_RTX5090.ptx_version, "8.7")
        self.assertEqual(PROFILE_RTX5090.sm_count, 170)
        self.assertEqual(PROFILE_DGX_SPARK.arch, ARCH_DGX_SPARK)
        self.assertEqual(PROFILE_DGX_SPARK.ptx_version, "8.8")
        self.assertEqual(PROFILE_DGX_SPARK.sm_count, 48)
        self.assertNotEqual(PROFILE_RTX5090.default_block_x, PROFILE_DGX_SPARK.default_block_x)

        self.assertEqual(arch_for_compute_capability((12, 0)), ARCH_RTX5090)
        self.assertEqual(arch_for_compute_capability((12, 1)), ARCH_DGX_SPARK)
        self.assertEqual(select_supercompiler_profile("sm_120a"), PROFILE_RTX5090)
        self.assertEqual(select_supercompiler_profile("sm_121a"), PROFILE_DGX_SPARK)
        self.assertEqual(select_supercompiler_profile(compute_capability=(12, 0)), PROFILE_RTX5090)
        self.assertEqual(select_supercompiler_profile(compute_capability=(12, 1)), PROFILE_DGX_SPARK)
        with self.assertRaises(ValueError):
            select_supercompiler_profile("unknown_silicon_xyz")

        # Verify `detect_blackwell_arch` maps mocked `torch.cuda.get_device_capability` cleanly
        fake_torch_121 = types.SimpleNamespace(
            cuda=types.SimpleNamespace(
                is_available=lambda: True,
                current_device=lambda: 0,
                get_device_capability=lambda _d=0: (12, 1),
            )
        )
        fake_torch_120 = types.SimpleNamespace(
            cuda=types.SimpleNamespace(
                is_available=lambda: True,
                current_device=lambda: 0,
                get_device_capability=lambda _d=0: (12, 0),
            )
        )
        with mock.patch("qwen_learning.blackwell_hlx_ir_ptx_supercompiler.is_cuda_visible_env_enabled", return_value=True):
            with mock.patch("qwen_learning.blackwell_hlx_ir_ptx_supercompiler._get_torch", return_value=fake_torch_121):
                self.assertEqual(detect_blackwell_arch(), ARCH_DGX_SPARK)
                self.assertEqual(select_supercompiler_profile(auto_detect=True), PROFILE_DGX_SPARK)
            with mock.patch("qwen_learning.blackwell_hlx_ir_ptx_supercompiler._get_torch", return_value=fake_torch_120):
                self.assertEqual(detect_blackwell_arch(), ARCH_RTX5090)
                self.assertEqual(select_supercompiler_profile(auto_detect=True), PROFILE_RTX5090)


# =============================================================================
# 2. HLX-IR DSL, Builder, Verifier, Interpreter & Hash Determinism Tests
# =============================================================================
class HLXIRDSLAndInterpreterTests(unittest.TestCase):
    def test_parse_format_roundtrip_and_canonical_hash_determinism(self) -> None:
        self.assertEqual(HLX_IR_DTYPES, ("f32", "bf16", "f16", "e4m3fn"))
        for rname in BUILTIN_RECIPES:
            for dt in ("f32", "bf16", "f16"):
                src = build_recipe_hlx_ir_source(rname, dtype=dt)
                prog1 = parse_hlx_ir(src)
                text1 = format_hlx_ir(prog1)
                prog2 = parse_hlx_ir(text1)
                self.assertEqual(format_hlx_ir(prog2), text1)
                self.assertEqual(canonical_ir_crc32(prog1), canonical_ir_crc32(prog2))
                self.assertEqual(canonical_ir_sha256(prog1), canonical_ir_sha256(prog2))
                self.assertTrue(verify_hlx_ir(prog1)["valid"])

    def test_cross_process_hash_determinism_independent_of_pythonhashseed(self) -> None:
        code = (
            "import json; "
            "from qwen_learning.blackwell_hlx_ir_ptx_supercompiler import ("
            "  HLXEGraphOptimizer, BUILTIN_RECIPES, build_recipe_hlx_ir_source"
            "); "
            "opt = HLXEGraphOptimizer(); "
            "out = {r: [opt.optimize(build_recipe_hlx_ir_source(r)).crc32_after, "
            "           opt.optimize(build_recipe_hlx_ir_source(r)).sha256_after] for r in BUILTIN_RECIPES}; "
            "print(json.dumps(out, sort_keys=True))"
        )
        digests = []
        for seed in ("1", "42", "999991"):
            env = dict(os.environ)
            env["PYTHONHASHSEED"] = seed
            env["CUDA_VISIBLE_DEVICES"] = ""
            proc = subprocess.run(
                [sys.executable, "-c", code],
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                check=True,
                timeout=30,
            )
            digests.append(proc.stdout.strip().splitlines()[-1])
        self.assertEqual(digests[0], digests[1])
        self.assertEqual(digests[1], digests[2])

    def test_builder_and_static_error_rejection(self) -> None:
        b = HLXIRBuilder("builder_demo")
        x = b.input("x", "f32", ("B", "D"))
        w = b.input("w", "f32", ("D",))
        y = b.emit("qwen4_rmsnorm", (x, w), attrs={"eps": 1e-6})
        s = b.emit("reduce_sum", (y,))
        b.store("out", s, dtype="f32")
        prog = b.build()
        self.assertEqual(len(prog.inputs), 2)
        self.assertEqual(prog.stores[0].shape, ("B", 1))

        with self.assertRaises(HLXIRSyntaxError):
            parse_hlx_ir("(hlx-ir bad")
        with self.assertRaises(HLXIRTypeError):
            parse_hlx_ir("(hlx-ir bad (inputs (x f32 (B D))) (let y (add x nope)) (store out y f32))")
        with self.assertRaises(HLXIRTypeError):
            parse_hlx_ir("(hlx-ir bad (inputs (x f32 (4 8)) (y f32 (4 7))) (let z (add x y)) (store out z f32))")
        with self.assertRaises(HLXIRTypeError):
            parse_hlx_ir("(hlx-ir bad (inputs (x bad_dt (4 8))) (store out x f32))")


# =============================================================================
# 3. 40-Rule E-Graph Algebraic Optimizer & Exact Equivalence Tests
# =============================================================================
class EGraphAlgebraicOptimizerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.opt = HLXEGraphOptimizer()

    def test_rule_catalog_has_at_least_30_unique_verified_rules(self) -> None:
        names = [r.name for r in HLX_REWRITE_RULES]
        self.assertGreaterEqual(len(names), 30)
        self.assertEqual(len(names), len(set(names)), "Duplicate E-Graph rule names")

    def test_fma_rsqrt_scale_collapse_and_identities_with_fp64_parity(self) -> None:
        src = """
        (hlx-ir algebra_stress
          (inputs (a f32 (4 16)) (b f32 (4 16)) (c f32 (4 16)) (y f32 (4 16)))
          (let a0 (add a (const 0.0)))
          (let a1 (mul a0 (const 1.0)))
          (let a2 (neg (neg a1)))
          (let s1 (mul a2 (const 0.25)))
          (let s2 (mul s1 (const 8.0)))
          (let prod (mul s2 b))
          (let fma_expr (add prod c))
          (let denom (sqrt (add (mul y y) (const 1.0))))
          (let normed (div fma_expr denom))
          (store out normed f32))
        """
        orig = parse_hlx_ir(src)
        res = self.opt.optimize(orig)
        opt_ops = set(res.optimized_program.op_names())
        self.assertIn("rsqrt", opt_ops)
        self.assertNotIn("sqrt", opt_ops)
        self.assertNotIn("div", opt_ops)
        self.assertNotIn("neg", opt_ops)
        self.assertIn("mul_const_collapse", res.rule_fire_counts)
        self.assertIn("div_sqrt_to_mul_rsqrt", res.rule_fire_counts)
        self.assertIn("fma_fuse_left", res.rule_fire_counts)
        self.assertIn("double_neg", res.rule_fire_counts)
        self.assertLess(res.cost_after, res.cost_before)

        rng = np.random.default_rng(123)
        inp = {k: rng.standard_normal((4, 16)).astype(np.float32) for k in ("a", "b", "c", "y")}
        ref_orig = interpret_hlx_ir_f64(orig, inp)["out"]
        ref_opt = interpret_hlx_ir_f64(res.optimized_program, inp)["out"]
        self.assertLessEqual(float(np.max(np.abs(ref_orig - ref_opt))), 1e-12)

    def test_bf16_and_f16_roundtrip_cast_elimination(self) -> None:
        for dt, rule_name in (("bf16", "cast_bf16_roundtrip_elim"), ("f16", "cast_f16_roundtrip_elim")):
            src = f"""
            (hlx-ir roundtrip_{dt}
              (inputs (x {dt} (4 32)) (y {dt} (4 32)))
              (let xf (cast x f32))
              (let xb (cast xf {dt}))
              (let out_v (add xb y))
              (store out out_v {dt}))
            """
            orig = parse_hlx_ir(src)
            res = self.opt.optimize(orig)
            self.assertIn(rule_name, res.rule_fire_counts)
            self.assertNotIn("cast", res.optimized_program.op_names())
            rng = np.random.default_rng(77)
            inp = {"x": rng.standard_normal((4, 32)).astype(np.float32), "y": rng.standard_normal((4, 32)).astype(np.float32)}
            ref_orig = interpret_hlx_ir_f64(orig, inp)["out"]
            ref_opt = interpret_hlx_ir_f64(res.optimized_program, inp)["out"]
            self.assertEqual(float(np.max(np.abs(ref_orig - ref_opt))), 0.0)

    def test_all_5_builtin_recipes_fuse_to_single_pass_with_exact_fp64_parity(self) -> None:
        expected_fused_op = {
            "hlx_ir_swiglu_scale": "fused_swiglu_scale",
            "hlx_ir_resid_qwen4_rmsnorm_fp8": "fused_resid_qwen4_rmsnorm_fp8",
            "hlx_ir_gated_rmsnorm": "fused_gated_rmsnorm",
            "hlx_ir_affine_resid_skip": "fused_affine_resid_skip",
            "hlx_ir_rope_pair_scale": "fused_rope_even_scale",
        }
        with HLXBlackwellPTXSupercompiler() as sc:
            for rname in BUILTIN_RECIPES:
                for dt in ("f32", "bf16"):
                    src = build_recipe_hlx_ir_source(rname, dtype=dt)
                    orig = parse_hlx_ir(src)
                    res = self.opt.optimize(orig)
                    self.assertIn(expected_fused_op[rname], res.optimized_program.op_names())
                    self.assertLess(res.cost_after, res.cost_before)
                    self.assertLess(res.hbm_passes_after, res.hbm_passes_before)
                    self.assertEqual(res.hbm_passes_after, 1, f"{rname}/{dt} did not fuse to 1 pass")

                    inp = sc._make_recipe_inputs_np(rname, batch_size=4, hidden_size=64, seed=2026)
                    ref_orig = interpret_hlx_ir_f64(orig, inp)
                    ref_opt = interpret_hlx_ir_f64(res.optimized_program, inp)
                    for k in ref_orig:
                        if k == "q_fp8":
                            self.assertTrue(np.array_equal(ref_orig[k], ref_opt[k]))
                        else:
                            self.assertLessEqual(float(np.max(np.abs(ref_orig[k] - ref_opt[k]))), 1e-12)


# =============================================================================
# 4. Real `ptxas -v` Dual-Silicon (`sm_120a` & `sm_121a`) Zero-Spill Tests
# =============================================================================
class DualSiliconPTXZeroSpillTests(unittest.TestCase):
    def test_all_5_recipes_compile_zero_spill_sm120a_and_sm121a_f32_bf16_f16(self) -> None:
        if discover_ptxas(arch=ARCH_RTX5090) is None:
            self.skipTest("ptxas not available on this host")
        with HLXBlackwellPTXSupercompiler() as sc:
            for dt in ("f32", "bf16", "f16"):
                dual = sc.compile_dual_silicon_recipes(dtype=dt, use_cache=False)
                for arch, expected_ver in ((ARCH_RTX5090, "8.7"), (ARCH_DGX_SPARK, "8.8")):
                    self.assertIn(arch, dual)
                    for rname in BUILTIN_RECIPES:
                        ck = dual[arch][rname]
                        art = ck.artifact
                        self.assertEqual(art.arch, arch)
                        self.assertEqual(art.ptx_version, expected_ver)
                        self.assertEqual(art.elf_class, ELFCLASS64)
                        self.assertEqual(art.elf_machine, EM_CUDA)
                        validate_cubin_elf(art.cubin_bytes)
                        st = art.stats
                        self.assertEqual(st.lmem_bytes, 0, f"{arch}/{rname}/{dt} spilled lmem={st.lmem_bytes}")
                        self.assertEqual(st.stack_frame_bytes, 0)
                        self.assertEqual(st.spill_store_bytes, 0)
                        self.assertEqual(st.spill_load_bytes, 0)
                        self.assertTrue(ck.zero_spill)
                        self.assertGreater(st.registers, 0)
                        # Verify key Blackwell PTX ISA idioms in emitted PTX
                        ptx = ck.emit.ptx_source
                        if dt == "f32":
                            self.assertIn("ld.global.v4.f32", ptx)
                        if rname == "hlx_ir_resid_qwen4_rmsnorm_fp8":
                            self.assertIn("shfl.sync.bfly.b32", ptx)
                            self.assertIn("cvt.rn.satfinite.e4m3x2.f32", ptx)
                        if rname == "hlx_ir_gated_rmsnorm":
                            self.assertIn("shfl.sync.bfly.b32", ptx)
                        if rname in ("hlx_ir_swiglu_scale", "hlx_ir_affine_resid_skip", "hlx_ir_rope_pair_scale"):
                            self.assertEqual(st.smem_bytes, 0)

            tel = sc.telemetry()
            self.assertTrue(tel["zero_spill_verified"])
            self.assertEqual(tel["egraph_rules_count"], len(HLX_REWRITE_RULES))

    def test_custom_elementwise_and_row_reduction_hlx_ir_compile_zero_spill_both_archs(self) -> None:
        if discover_ptxas(arch=ARCH_RTX5090) is None:
            self.skipTest("ptxas not available on this host")
        programs = [
            """
            (hlx-ir custom_gelu_rsqrt
              (inputs (x f32 (B D)) (y f32 (B D)))
              (let n (div x (sqrt (add (mul y y) (const 1.0)))))
              (let g (gelu n))
              (store out g f32))
            """,
            "(hlx-ir custom_red_sum (inputs (x f32 (B D))) (let r (reduce_sum x)) (store out r f32))",
            "(hlx-ir custom_red_max (inputs (x f32 (B D))) (let r (reduce_max (abs x))) (store out r f32))",
        ]
        with HLXBlackwellPTXSupercompiler() as sc:
            for src in programs:
                for arch in (ARCH_RTX5090, ARCH_DGX_SPARK):
                    ck = sc.compile(src, arch=arch, use_cache=False)
                    self.assertTrue(ck.zero_spill)
                    self.assertEqual(ck.artifact.stats.lmem_bytes, 0)
                    validate_cubin_elf(ck.artifact.cubin_bytes)


# =============================================================================
# 5. Self-Evolution Loop, Signed SHA-256 Receipts, CPU Fallback & Runtime Attach
# =============================================================================
class EvolutionReceiptAndAttachmentTests(unittest.TestCase):
    def test_self_evolution_receipt_persistence_and_tamper_rejection(self) -> None:
        if discover_ptxas(arch=ARCH_RTX5090) is None:
            self.skipTest("ptxas not available on this host")
        with tempfile.TemporaryDirectory() as td:
            with HLXBlackwellPTXSupercompiler(profile=PROFILE_DGX_SPARK, receipt_dir=td) as sc:
                rep = sc.evolve_recipe(
                    "hlx_ir_resid_qwen4_rmsnorm_fp8",
                    dtype="f32",
                    arch=ARCH_DGX_SPARK,
                    batch_size=8,
                    hidden_size=2048,
                )
                self.assertEqual(rep.arch, ARCH_DGX_SPARK)
                self.assertTrue(rep.best_kernel.zero_spill)
                self.assertEqual(rep.best_kernel.artifact.stats.lmem_bytes, 0)
                self.assertGreaterEqual(rep.candidates_verified, 4)
                self.assertIsNotNone(rep.receipt_path)
                loaded = load_and_verify_receipt(rep.receipt_path)
                self.assertEqual(loaded["recipe_name"], "hlx_ir_resid_qwen4_rmsnorm_fp8")
                self.assertEqual(loaded["arch"], ARCH_DGX_SPARK)
                self.assertTrue(loaded["zero_spill"])

                # Tamper detection tests (fail-closed!)
                tampered = json.loads(Path(rep.receipt_path).read_text(encoding="utf-8"))
                tampered["payload"]["registers"] = 999
                with self.assertRaises(HLXSupercompilerReceiptError):
                    verify_evolution_receipt(tampered)

                bad_sig = json.loads(Path(rep.receipt_path).read_text(encoding="utf-8"))
                bad_sig["hmac_sha256"] = "0" * 64
                with self.assertRaises(HLXSupercompilerReceiptError):
                    verify_evolution_receipt(bad_sig)

                bad_spill = sign_evolution_receipt(
                    {"zero_spill": False, "lmem_bytes": 16, "parity_max_abs_err": 0.0}
                )
                with self.assertRaises(HLXSupercompilerReceiptError):
                    verify_evolution_receipt(bad_spill)

                bad_parity = sign_evolution_receipt(
                    {"zero_spill": True, "lmem_bytes": 0, "parity_max_abs_err": 0.5}
                )
                with self.assertRaises(HLXSupercompilerReceiptError):
                    verify_evolution_receipt(bad_parity)

    def test_cpu_fallback_parity_and_qwen4_runtime_attachment(self) -> None:
        rng = np.random.default_rng(42)
        with HLXBlackwellPTXSupercompiler() as sc:
            # Verify all 5 recipes via CPU fallback against independent NumPy FP64 math
            g = rng.standard_normal((4, 64)).astype(np.float32)
            u = rng.standard_normal((4, 64)).astype(np.float32)
            w = rng.standard_normal((4, 64)).astype(np.float32)
            got1 = sc.run_swiglu_scale(g, u, w, backend="cpu")
            ref1 = (g.astype(np.float64) / (1.0 + np.exp(-g.astype(np.float64)))) * u * w
            self.assertLessEqual(float(np.max(np.abs(got1 - ref1))), 1e-5)

            x = rng.standard_normal((4, 64)).astype(np.float32)
            r = rng.standard_normal((4, 64)).astype(np.float32)
            gam = (rng.standard_normal((64,)) * 0.1).astype(np.float32)
            y_out, q_fp8, scale = sc.run_resid_qwen4_rmsnorm_fp8(x, r, gam, backend="cpu")
            h_ref = x.astype(np.float64) + r.astype(np.float64)
            y_ref = h_ref / np.sqrt(np.mean(h_ref**2, axis=-1, keepdims=True) + 1e-6) * (gam.astype(np.float64) + 1.0)
            self.assertLessEqual(float(np.max(np.abs(y_out - y_ref))), 1e-5)
            dq = dequantize_ocp_fp8_e4m3fn_f64(q_fp8, scale)
            self.assertLessEqual(float(np.mean(np.abs(dq - y_ref))), 0.08)

            z = rng.standard_normal((4, 64)).astype(np.float32)
            got3 = sc.run_gated_rmsnorm(x, gam + 1.0, z, backend="cpu")
            y3_ref = x.astype(np.float64) / np.sqrt(np.mean(x.astype(np.float64) ** 2, axis=-1, keepdims=True) + 1e-6) * (gam.astype(np.float64) + 1.0)
            silu_z = z.astype(np.float64) / (1.0 + np.exp(-z.astype(np.float64)))
            self.assertLessEqual(float(np.max(np.abs(got3 - y3_ref * silu_z))), 1e-5)

            alpha = rng.uniform(0.1, 0.9, size=(4, 64)).astype(np.float32)
            got4 = sc.run_affine_resid_skip(x, alpha, r, backend="cpu")
            self.assertLessEqual(float(np.max(np.abs(got4 - (x.astype(np.float64) + alpha * r)))), 1e-5)

            ang = rng.uniform(-math.pi, math.pi, size=(4, 64)).astype(np.float32)
            cs, sn = np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)
            oe, oo = sc.run_rope_pair_scale(x, r, cs, sn, alpha, backend="cpu")
            oe_ref = (x.astype(np.float64) * cs - r.astype(np.float64) * sn) * alpha
            oo_ref = (x.astype(np.float64) * sn + r.astype(np.float64) * cs) * alpha
            self.assertLessEqual(float(np.max(np.abs(oe - oe_ref))), 1e-5)
            self.assertLessEqual(float(np.max(np.abs(oo - oo_ref))), 1e-5)

        # Runtime attachment (module-level, classmethod, and instance) + telemetry + detach
        fake_rt = types.SimpleNamespace(
            device="cpu",
            _hardware_profile={"arch": ARCH_DGX_SPARK},
        )
        info = attach_to_qwen4_runtime(fake_rt, auto_warmup=False)
        self.assertTrue(info["attached"])
        self.assertEqual(info["arch"], ARCH_DGX_SPARK)
        self.assertEqual(info["ptx_version"], "8.8")
        self.assertTrue(callable(fake_rt.hlx_ir_swiglu_scale))
        self.assertTrue(callable(fake_rt.hlx_ir_resid_qwen4_rmsnorm_fp8))
        self.assertTrue(callable(fake_rt.hlx_ir_gated_rmsnorm))
        self.assertTrue(callable(fake_rt.hlx_ir_affine_resid_skip))
        self.assertTrue(callable(fake_rt.hlx_ir_rope_pair_scale))
        tel = fake_rt.hlx_ir_supercompiler_telemetry()
        self.assertEqual(tel["arch"], ARCH_DGX_SPARK)
        self.assertEqual(tel["attached_runtime"]["attached"], True)
        eng = fake_rt._hlx_ir_ptx_supercompiler
        eng.detach_from_qwen4_runtime(fake_rt)
        self.assertIsNone(fake_rt._hlx_ir_ptx_supercompiler)
        eng.close()


# =============================================================================
# 6. Live RTX 5090 CUDA Parity, Evolution, CUDAGraph & Speedup Tests (< 512 MiB)
# =============================================================================
@unittest.skipUnless(_cuda_live_available(), "Live CUDA GPU unavailable or CUDA_VISIBLE_DEVICES=''")
class LiveRTX5090SupercompilerTests(unittest.TestCase):
    def test_live_gpu_parity_all_5_recipes_f32_bf16_and_edge_shapes(self) -> None:
        import torch

        dev = torch.device("cuda")
        torch.cuda.reset_peak_memory_stats(dev)
        mem0 = int(torch.cuda.memory_allocated(dev))
        with HLXBlackwellPTXSupercompiler(auto_detect=True) as sc:
            for dt, tol in (("f32", STRICT_FP32_PARITY_TOL), ("bf16", STRICT_BF16_PARITY_TOL)):
                tdt = torch.float32 if dt == "f32" else torch.bfloat16
                for D in (131, 2048, 4096):
                    B = 4
                    g = torch.randn(B, D, device=dev, dtype=tdt)
                    u = torch.randn(B, D, device=dev, dtype=tdt)
                    w = torch.randn(B, D, device=dev, dtype=tdt)
                    out1 = sc.run_swiglu_scale(g, u, w, backend="cuda", synchronize=True)
                    ref1_eager = eager_swiglu_scale_torch(g, u, w).to(dtype=tdt)
                    ref1_ir = interpret_hlx_ir_f64(
                        parse_hlx_ir(build_recipe_hlx_ir_source("hlx_ir_swiglu_scale", dtype=dt)),
                        {"gate": g, "up": u, "weight": w},
                    )["out"]
                    self.assertLessEqual(float((out1.float() - ref1_eager.float()).abs().max()), tol)
                    self.assertLessEqual(float(np.max(np.abs(out1.detach().cpu().float().numpy() - ref1_ir))), tol)

                    x = torch.randn(B, D, device=dev, dtype=tdt)
                    r = torch.randn(B, D, device=dev, dtype=tdt)
                    gam = (torch.randn(D, device=dev, dtype=tdt) * 0.1).to(dtype=tdt)
                    h_out = torch.empty_like(x)
                    y2, q2, s2 = sc.run_resid_qwen4_rmsnorm_fp8(
                        x, r, gam, h_out=h_out, backend="cuda", synchronize=True
                    )
                    ye, qe, se = eager_resid_qwen4_rmsnorm_fp8_torch(x, r, gam)
                    ref2_ir = interpret_hlx_ir_f64(
                        parse_hlx_ir(build_recipe_hlx_ir_source("hlx_ir_resid_qwen4_rmsnorm_fp8", dtype=dt)),
                        {"x": x, "residual": r, "gamma": gam},
                    )
                    self.assertLessEqual(float((y2.float() - ye.float()).abs().max()), tol)
                    self.assertLessEqual(float((s2.float() - se.float()).abs().max()), tol)
                    self.assertLessEqual(float(np.max(np.abs(y2.detach().cpu().float().numpy() - ref2_ir["y_out"]))), tol)
                    self.assertLessEqual(float((h_out.float() - (x.float() + r.float()).to(tdt).float()).abs().max()), tol)
                    q_match = float((q2 == qe).float().mean().item())
                    self.assertGreaterEqual(q_match, 0.995, f"FP8 byte match too low ({q_match}) at D={D}, dt={dt}")

                    z = torch.randn(B, D, device=dev, dtype=tdt)
                    out3 = sc.run_gated_rmsnorm(x, gam + 1.0, z, backend="cuda", synchronize=True)
                    ref3 = eager_gated_rmsnorm_torch(x, gam + 1.0, z)
                    self.assertLessEqual(float((out3.float() - ref3.float()).abs().max()), tol)

                    alpha = torch.rand(B, D, device=dev, dtype=tdt)
                    out4 = sc.run_affine_resid_skip(x, alpha, r, backend="cuda", synchronize=True)
                    ref4 = eager_affine_resid_skip_torch(x, alpha, r)
                    self.assertLessEqual(float((out4.float() - ref4.float()).abs().max()), tol)

                    ang = torch.randn(B, D, device=dev, dtype=torch.float32)
                    cs = torch.cos(ang).to(dtype=tdt)
                    sn = torch.sin(ang).to(dtype=tdt)
                    oe, oo = sc.run_rope_pair_scale(x, r, cs, sn, alpha, backend="cuda", synchronize=True)
                    oe_e, oo_e = eager_rope_pair_scale_torch(x, r, cs, sn, alpha)
                    self.assertLessEqual(float((oe.float() - oe_e.float()).abs().max()), tol)
                    self.assertLessEqual(float((oo.float() - oo_e.float()).abs().max()), tol)

            # Custom arbitrary HLX-IR DAG & row reductions on live RTX 5090
            custom_src = """
            (hlx-ir live_custom_gelu
              (inputs (x f32 (B D)) (y f32 (B D)) (b f32 (B D)))
              (let s (mul (mul x (const 0.5)) (const 2.0)))
              (let d (div s (sqrt (add (mul y y) (const 1.0)))))
              (let out_v (gelu (add (mul d (const 1.25)) b)))
              (store out out_v f32))
            """
            ck = sc.compile(custom_src, arch=sc.resolve_device_arch(dev))
            self.assertTrue(ck.zero_spill)
            cx = torch.randn(4, 513, device=dev, dtype=torch.float32)
            cy = torch.randn(4, 513, device=dev, dtype=torch.float32)
            cb = torch.randn(4, 513, device=dev, dtype=torch.float32)
            c_out = sc.run_compiled(ck, {"x": cx, "y": cy, "b": cb}, backend="cuda", synchronize=True)["out"]
            c_ref = interpret_hlx_ir_f64(parse_hlx_ir(custom_src), {"x": cx, "y": cy, "b": cb})["out"]
            self.assertLessEqual(float(np.max(np.abs(c_out.cpu().numpy() - c_ref))), STRICT_FP32_PARITY_TOL)

        peak_bytes = max(0, int(torch.cuda.max_memory_allocated(dev)) - mem0)
        self.assertLess(peak_bytes, MAX_VRAM_BUDGET_BYTES)

    def test_live_gpu_self_evolution_and_speedup_benchmark_with_32step_cudagraph(self) -> None:
        with tempfile.TemporaryDirectory() as td, HLXBlackwellPTXSupercompiler(auto_detect=True, receipt_dir=td) as sc:
            # Self-evolution on live GPU for resid_qwen4_rmsnorm_fp8 and swiglu_scale
            for rname in ("hlx_ir_resid_qwen4_rmsnorm_fp8", "hlx_ir_swiglu_scale"):
                rep = sc.evolve_recipe(rname, dtype="f32", batch_size=16, hidden_size=2048)
                self.assertEqual(rep.measurement_mode, "cuda_live")
                self.assertTrue(rep.best_kernel.zero_spill)
                self.assertEqual(rep.best_kernel.artifact.stats.lmem_bytes, 0)
                self.assertLessEqual(rep.best_parity_max_abs_err, STRICT_FP32_PARITY_TOL)
                verified = load_and_verify_receipt(rep.receipt_path)
                self.assertTrue(verified["zero_spill"])

            # Live RTX 5090 speedup benchmark (BF16 & FP32) + 32-step CUDAGraph 0.0 diff!
            bench_bf16 = benchmark_all_recipes_cuda(
                sc, batch_size=8, hidden_size=2048, dtype="bf16", chain_layers=24, cudagraph_steps=32
            )
            self.assertTrue(bench_bf16["under_512mb_vram"])
            for rname, stats in bench_bf16["recipes"].items():
                self.assertTrue(stats["zero_spill"], f"{rname} spilled")
                self.assertEqual(stats["lmem_bytes"], 0)
                self.assertEqual(stats["cudagraph_32step_max_diff"], 0.0, f"{rname} CUDAGraph drift!")
                self.assertLessEqual(stats["parity_err_vs_f64_ir"], STRICT_BF16_PARITY_TOL)
                self.assertLessEqual(stats["parity_err_vs_eager"], STRICT_BF16_PARITY_TOL)
            self.assertGreaterEqual(bench_bf16["recipes"]["hlx_ir_resid_qwen4_rmsnorm_fp8"]["speedup_cubin_x"], 3.0)
            self.assertGreaterEqual(bench_bf16["recipes"]["hlx_ir_swiglu_scale"]["speedup_cubin_x"], 2.5)
            self.assertGreaterEqual(bench_bf16["recipes"]["hlx_ir_resid_qwen4_rmsnorm_fp8"]["speedup_cudagraph_x"], 15.0)
            self.assertGreaterEqual(bench_bf16["recipes"]["hlx_ir_swiglu_scale"]["speedup_cudagraph_x"], 15.0)


if __name__ == "__main__":
    unittest.main()
