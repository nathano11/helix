"""Wave 43A Tests: Fused Single-Chain Blackwell GatedDeltaNet Decode Mega-Kernel `.cubin`.

Covers:
  1. Hygiene: strictly lazy `torch`/`triton`/`transformers`/`numpy` imports, strict LF (`CR=0`),
     trailing newline, valid AST, and zero unregistered env tokens.
  2. Dual-silicon profiles (`select_deltanet_mega_profile("sm_120a")` vs `"sm_121a"`) and
     30-layer Qwen4 roofline model.
  3. Dual-arch `ptxas -v` `.cubin` assembly (`sm_120a` PTX 8.7 & `sm_121a` PTX 8.8) proving
     ELF64 `EM_CUDA`, SHA-256 disk caching, and STRICT `0 B` register spill across both
     `hlx_deltanet_conv_norm_gate_f32` and `hlx_deltanet_state_gatednorm_f32` (`w=8` & `w=16`).
  4. Exact FP64 CPU reference & CPU fallback parity across `H_k=16, H_v=32, D_k=128, D_v=128`,
     `d_conv=4`, extreme outlier inputs (`||x||=65`), standard `w` vs zero-centered `(1+w)`
     GatedRMSNorm, `M=1`, `M=8` sequential, and `M=8` branching non-mutating tree-verify.
  5. Drop-in `attach_to_qwen4_runtime(runtime)` (module/class/instance) & `/health` `telemetry()`.
  6. Live RTX 5090 (`sm_120a`, `< 512 MiB` VRAM!) CUDA verification:
     - `<= 1e-5` FP32 parity vs FP64 reference and eager `Qwen4MoeTextGatedDeltaNet` math
       (including `||x||=65` extreme outliers, `M=1`, `M=8` sequential, `M=8` tree-verify,
       standard `w` & zero-centered `(1+w)` norm, `B=2` odd `D_k=48, D_v=50`).
     - `<= 2e-2` BF16 & FP16 parity vs eager `Qwen4MoeTextGatedDeltaNet` math.
     - `CUDAGraph` capture & 32-step replay invariance (`0.0` bit-exact diff, zero host syncs!).
     - Real 30-layer RTX 5090 benchmark (`CUDAGraph` & eager launch vs 30-layer eager PyTorch).
"""
from __future__ import annotations

import ast
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
from typing import Any

import numpy as np

from qwen_learning import blackwell_fused_deltanet_decode_mega_cubin as mod
from qwen_learning.blackwell_fused_deltanet_decode_mega_cubin import (
    ARCH_DGX_SPARK,
    ARCH_RTX5090,
    DEFAULT_CONV_KERNEL_SIZE,
    DEFAULT_HEAD_K_DIM,
    DEFAULT_HEAD_V_DIM,
    DEFAULT_L2_EPS,
    DEFAULT_NORM_EPS,
    DEFAULT_NUM_K_HEADS,
    DEFAULT_NUM_V_HEADS,
    DELTANET_MEGA_CUBIN_KERNELS,
    PROFILE_DGX_SPARK,
    PROFILE_RTX5090,
    STATE_FLAG_GATE_SIGMOID,
    BlackwellFusedDeltaNetDecodeMegaEngine,
    attach_to_qwen4_runtime,
    discover_ptxas,
    estimate_deltanet_mega_roofline,
    is_cuda_visible_env_enabled,
    ref_deltanet_conv_norm_gate_f64,
    ref_deltanet_decode_mega_f64,
    ref_deltanet_state_gatednorm_f64,
    select_deltanet_mega_profile,
    validate_cubin_elf,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO_ROOT / "qwen_learning" / "blackwell_fused_deltanet_decode_mega_cubin.py"
TEST_PATH = Path(__file__).resolve()


def _has_live_blackwell_cuda() -> bool:
    if not is_cuda_visible_env_enabled():
        return False
    try:
        import torch

        if not torch.cuda.is_available():
            return False
        major, _ = torch.cuda.get_device_capability(0)
        return major >= 12
    except Exception:
        return False


def _live_blackwell_profile() -> Any:
    import torch

    cap = torch.cuda.get_device_capability(0)
    return select_deltanet_mega_profile(compute_capability=(int(cap[0]), int(cap[1])))


class _DummyQwen4Runtime:
    def __init__(self, *, arch: str = ARCH_RTX5090, device: str = "cuda:0") -> None:
        self.device = device
        self._hardware_profile = {"arch": arch}


def _eager_qwen4_deltanet_step_torch(
    mixed_qkv: Any,
    conv_state: Any,
    conv_weight: Any,
    a_raw: Any,
    b_raw: Any,
    a_log: Any,
    dt_bias: Any,
    recurrent_state: Any,
    z: Any,
    norm_weight: Any,
    *,
    num_k_heads: int = DEFAULT_NUM_K_HEADS,
    num_v_heads: int = DEFAULT_NUM_V_HEADS,
    head_k_dim: int = DEFAULT_HEAD_K_DIM,
    head_v_dim: int = DEFAULT_HEAD_V_DIM,
    conv_bias: Any | None = None,
    zero_centered_norm: bool = False,
    gate_activation: str = "silu",
) -> tuple[Any, Any, Any]:
    """Exact eager PyTorch `Qwen4MoeTextGatedDeltaNet` math (causal_conv1d_update -> GatedRMSNorm)."""
    import torch
    import torch.nn.functional as F

    b, m, c_dim = mixed_qkv.shape
    key_dim = num_k_heads * head_k_dim
    val_dim = num_v_heads * head_v_dim
    gqa = num_v_heads // num_k_heads
    tdt = mixed_qkv.dtype

    cs = conv_state.clone()
    x_t = mixed_qkv.transpose(1, 2)
    x_cat = torch.cat([cs, x_t], dim=-1).to(conv_weight.dtype)
    cs.copy_(x_cat[:, :, -DEFAULT_CONV_KERNEL_SIZE:])
    c_out = F.conv1d(x_cat, conv_weight.unsqueeze(1), conv_bias, padding=0, groups=c_dim)[:, :, -m:]
    c_out = F.silu(c_out).to(tdt).transpose(1, 2)

    q, k, v = torch.split(c_out, [key_dim, key_dim, val_dim], dim=-1)
    q = q.reshape(b, m, num_k_heads, head_k_dim)
    k = k.reshape(b, m, num_k_heads, head_k_dim)
    v = v.reshape(b, m, num_v_heads, head_v_dim)
    if num_k_heads != num_v_heads:
        q = q.repeat_interleave(gqa, dim=2)
        k = k.repeat_interleave(gqa, dim=2)

    qf = q.transpose(1, 2).float()
    kf = k.transpose(1, 2).float()
    vf = v.transpose(1, 2).float()
    qf = qf * torch.rsqrt((qf * qf).sum(dim=-1, keepdim=True) + DEFAULT_L2_EPS) / math.sqrt(float(head_k_dim))
    kf = kf * torch.rsqrt((kf * kf).sum(dim=-1, keepdim=True) + DEFAULT_L2_EPS)

    beta = b_raw.sigmoid().transpose(1, 2).float()
    g = (-a_log.float().exp() * F.softplus(a_raw.float() + dt_bias)).transpose(1, 2)

    st = recurrent_state.float().clone()
    outs = []
    for mi in range(m):
        st = st * g[:, :, mi].exp()[..., None, None]
        k_t, v_t, q_t = kf[:, :, mi], vf[:, :, mi], qf[:, :, mi]
        kv_mem = (st * k_t.unsqueeze(-1)).sum(dim=-2)
        delta = (v_t - kv_mem) * beta[:, :, mi].unsqueeze(-1)
        st = st + k_t.unsqueeze(-1) * delta.unsqueeze(-2)
        outs.append((st * q_t.unsqueeze(-1)).sum(dim=-2))
    y = torch.stack(outs, dim=2).transpose(1, 2).contiguous().to(tdt)

    y_f = y.float()
    y_norm = (y_f * torch.rsqrt(y_f.pow(2).mean(dim=-1, keepdim=True) + DEFAULT_NORM_EPS)).to(tdt)
    w_eff = (1.0 + norm_weight) if zero_centered_norm else norm_weight
    y_norm = w_eff * y_norm
    z_gate = torch.sigmoid(z.float()) if gate_activation == "sigmoid" else F.silu(z.float())
    out = (y_norm * z_gate).to(tdt)
    return out, cs, st


# =============================================================================
# 1. Hygiene, Profiles, and Roofline Model Tests
# =============================================================================
class TestHygieneAndProfiles(unittest.TestCase):
    def test_01_strict_zero_heavy_import_hygiene(self) -> None:
        code = (
            "import sys; "
            "import qwen_learning.blackwell_fused_deltanet_decode_mega_cubin as m; "
            "bad = [k for k in ('torch', 'triton', 'transformers') if k in sys.modules]; "
            "assert not bad, f'Unexpected eager imports: {bad}'; "
            "print('OK', m.VERSION)"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=f"stderr={proc.stderr}\nstdout={proc.stdout}")
        self.assertIn("OK", proc.stdout)

        # Also verify via AST that our own module has zero top-level eager heavy imports
        tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"), filename=str(MODULE_PATH))
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    self.assertNotIn(top, ("torch", "triton", "transformers", "numpy"))
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                self.assertNotIn(top, ("torch", "triton", "transformers", "numpy"))

    def test_02_strict_lf_ast_trailing_newline_and_zero_unregistered_tokens(self) -> None:
        tok_pat = re.compile("HELIX" + "_[A-Z0-9_]+")
        for path in (MODULE_PATH, TEST_PATH):
            with self.subTest(file=path.name):
                raw = path.read_bytes()
                self.assertEqual(raw.count(b"\r"), 0, f"{path.name} contains CR bytes")
                self.assertTrue(raw.endswith(b"\n"), f"{path.name} missing trailing LF")
                text = raw.decode("utf-8")
                ast.parse(text, filename=str(path))
                found = tok_pat.findall(text)
                self.assertEqual(found, [], f"Unexpected env tokens in {path.name}: {found}")

    def test_03_dual_silicon_profiles_and_roofline_model(self) -> None:
        p5090 = select_deltanet_mega_profile("sm_120a")
        pspark = select_deltanet_mega_profile("sm_121a")
        self.assertEqual(p5090, PROFILE_RTX5090)
        self.assertEqual(pspark, PROFILE_DGX_SPARK)
        self.assertEqual(select_deltanet_mega_profile("rtx5090"), PROFILE_RTX5090)
        self.assertEqual(select_deltanet_mega_profile("dgx_spark"), PROFILE_DGX_SPARK)
        self.assertEqual(select_deltanet_mega_profile(compute_capability=(12, 0)), PROFILE_RTX5090)
        self.assertEqual(select_deltanet_mega_profile(compute_capability=(12, 1)), PROFILE_DGX_SPARK)
        self.assertEqual(p5090.sm_count, 170)
        self.assertEqual(p5090.l2_cache_mb, 96.0)
        self.assertEqual(p5090.ptx_version, "8.7")
        self.assertEqual(pspark.sm_count, 48)
        self.assertEqual(pspark.l2_cache_mb, 24.0)
        self.assertEqual(pspark.ptx_version, "8.8")
        self.assertFalse(p5090.streaming_l2_state)
        self.assertTrue(pspark.streaming_l2_state)
        self.assertAlmostEqual(p5090.target_30l_decode_ms, 0.60, places=3)
        self.assertAlmostEqual(pspark.target_30l_decode_ms, 1.10, places=3)
        self.assertAlmostEqual(p5090.target_min_cudagraph_speedup_x, 15.0, places=3)
        self.assertAlmostEqual(pspark.target_min_cudagraph_speedup_x, 7.0, places=3)
        self.assertGreater(p5090.hbm_bandwidth_gb_s, pspark.hbm_bandwidth_gb_s)
        with self.assertRaises(ValueError):
            select_deltanet_mega_profile("invalid_gpu_xyz")

        r5090 = estimate_deltanet_mega_roofline(m_tokens=1, profile=p5090)
        rspark = estimate_deltanet_mega_roofline(m_tokens=1, profile=pspark)
        self.assertTrue(r5090["fits_in_l2"])
        self.assertFalse(rspark["fits_in_l2"])
        self.assertEqual(r5090["fused_launches_total"], 60)
        self.assertGreaterEqual(r5090["launch_reduction_x"], 8.0)
        self.assertLess(r5090["hbm_roofline_nl_ms"], 0.25)

        r_m8 = estimate_deltanet_mega_roofline(m_tokens=8, profile=p5090)
        self.assertGreater(r_m8["hbm_reduction_x"], 20.0)

        # Verify live CC auto-detection maps (12, 1) -> sm_121a GB10 & (12, 0) -> sm_120a 5090
        with mock.patch.object(mod, "detect_cuda_compute_capability", return_value=(12, 1)):
            self.assertEqual(select_deltanet_mega_profile(None), PROFILE_DGX_SPARK)
            self.assertEqual(select_deltanet_mega_profile("auto"), PROFILE_DGX_SPARK)
            eng_auto_gb10 = BlackwellFusedDeltaNetDecodeMegaEngine()
            self.assertEqual(eng_auto_gb10.profile, PROFILE_DGX_SPARK)
            self.assertEqual(eng_auto_gb10.profile.arch, ARCH_DGX_SPARK)
        with mock.patch.object(mod, "detect_cuda_compute_capability", return_value=(12, 0)):
            self.assertEqual(select_deltanet_mega_profile(None), PROFILE_RTX5090)
            self.assertEqual(select_deltanet_mega_profile("auto"), PROFILE_RTX5090)
            eng_auto_5090 = BlackwellFusedDeltaNetDecodeMegaEngine()
            self.assertEqual(eng_auto_5090.profile, PROFILE_RTX5090)
            self.assertEqual(eng_auto_5090.profile.arch, ARCH_RTX5090)


# =============================================================================
# 2. Dual-Arch `ptxas -v` Zero-Spill `.cubin` Assembly & Cache Tests
# =============================================================================
class TestDualArchZeroSpillCubin(unittest.TestCase):
    def test_04_dual_arch_ptxas_zero_spill_and_disk_cache(self) -> None:
        if discover_ptxas() is None:
            self.skipTest("ptxas not found on host")
        with tempfile.TemporaryDirectory(prefix="hlx_w43a_test_") as td:
            eng = BlackwellFusedDeltaNetDecodeMegaEngine(
                profile=PROFILE_RTX5090,
                cache_dir=td,
                strict_zero_spill=True,
            )
            summary = eng.compile_all(
                archs=(ARCH_RTX5090, ARCH_DGX_SPARK),
                state_warps=(8, 16),
                force_recompile=False,
            )
            expected_keys = [
                f"hlx_deltanet_conv_norm_gate_f32@{ARCH_RTX5090}",
                f"hlx_deltanet_conv_norm_gate_f32@{ARCH_DGX_SPARK}",
                f"hlx_deltanet_state_gatednorm_f32@{ARCH_RTX5090}:w8",
                f"hlx_deltanet_state_gatednorm_f32@{ARCH_RTX5090}:w16",
                f"hlx_deltanet_state_gatednorm_f32@{ARCH_DGX_SPARK}:w8",
                f"hlx_deltanet_state_gatednorm_f32@{ARCH_DGX_SPARK}:w16",
            ]
            for k in expected_keys:
                self.assertIn(k, summary)
                info = summary[k]
                self.assertTrue(info["zero_spill"], f"Spill violation on {k}: {info}")
                self.assertEqual(info["lmem_bytes"], 0, f"Non-zero lmem on {k}: {info}")
                self.assertEqual(info["stack_frame_bytes"], 0)
                self.assertEqual(info["spill_store_bytes"], 0)
                self.assertEqual(info["spill_load_bytes"], 0)
                self.assertGreater(info["registers"], 0)
                self.assertGreater(info["cubin_size_bytes"], 1024)

            # Verify valid ELF64 EM_CUDA binary on both archs
            for arch in (ARCH_RTX5090, ARCH_DGX_SPARK):
                for kname in DELTANET_MEGA_CUBIN_KERNELS:
                    art = eng.compile_kernel(kname, arch=arch)
                    elf = validate_cubin_elf(art.cubin_bytes)
                    self.assertTrue(elf["valid"])

            # Fresh engine against same cache dir must hit SHA-256 disk cache
            eng2 = BlackwellFusedDeltaNetDecodeMegaEngine(
                profile=PROFILE_DGX_SPARK,
                cache_dir=td,
                strict_zero_spill=True,
            )
            art_cached = eng2.compile_kernel("hlx_deltanet_conv_norm_gate_f32", arch=ARCH_DGX_SPARK)
            self.assertTrue(art_cached.cache_hit)
            self.assertEqual(art_cached.cache_layer, "disk")
            self.assertTrue(art_cached.stats.zero_spill)


# =============================================================================
# 3. Exact FP64 CPU Reference, Fallback & Runtime Attachment Tests
# =============================================================================
class TestCPUReferenceAndRuntimeAttach(unittest.TestCase):
    def _make_np_case(
        self,
        *,
        seed: int = 123,
        b: int = 1,
        m: int = 1,
        hk: int = DEFAULT_NUM_K_HEADS,
        hv: int = DEFAULT_NUM_V_HEADS,
        dk: int = DEFAULT_HEAD_K_DIM,
        dv: int = DEFAULT_HEAD_V_DIM,
    ) -> dict[str, np.ndarray]:
        rng = np.random.default_rng(seed)
        c_dim = 2 * hk * dk + hv * dv
        return {
            "mixed_qkv": (rng.standard_normal((b, m, c_dim)) * 0.4).astype(np.float32),
            "conv_state": (rng.standard_normal((b, c_dim, 4)) * 0.4).astype(np.float32),
            "conv_weight": (rng.standard_normal((c_dim, 4)) * 0.25).astype(np.float32),
            "conv_bias": (rng.standard_normal((c_dim,)) * 0.1).astype(np.float32),
            "a_raw": (rng.standard_normal((b, m, hv)) * 0.5).astype(np.float32),
            "b_raw": (rng.standard_normal((b, m, hv)) * 0.5).astype(np.float32),
            "a_log": rng.uniform(-2.0, 1.5, size=(hv,)).astype(np.float32),
            "dt_bias": (rng.standard_normal((hv,)) * 0.4).astype(np.float32),
            "recurrent_state": (rng.standard_normal((b, hv, dk, dv)) * 0.08).astype(np.float32),
            "z": (rng.standard_normal((b, m, hv, dv)) * 0.5).astype(np.float32),
            "norm_weight": (1.0 + rng.standard_normal((dv,)) * 0.08).astype(np.float32),
        }

    def test_05_cpu_m1_and_m8_sequential_consistency(self) -> None:
        eng = BlackwellFusedDeltaNetDecodeMegaEngine(profile=PROFILE_RTX5090)
        d = self._make_np_case(seed=4301, b=1, m=8, hk=4, hv=8, dk=32, dv=32)

        # Run M=8 sequential via engine CPU fallback
        cs_seq = d["conv_state"].copy()
        st_seq = d["recurrent_state"].copy()
        res_seq = eng.decode_mega(
            d["mixed_qkv"],
            cs_seq,
            d["conv_weight"],
            d["a_raw"],
            d["b_raw"],
            d["a_log"],
            d["dt_bias"],
            st_seq,
            z=d["z"],
            norm_weight=d["norm_weight"],
            conv_bias=d["conv_bias"],
            num_k_heads=4,
            num_v_heads=8,
            head_k_dim=32,
            head_v_dim=32,
            zero_centered_norm=True,
            in_place=True,
            backend="cpu",
        )

        # Run 8 independent M=1 steps
        cs_step = d["conv_state"].copy()
        st_step = d["recurrent_state"].copy()
        step_outs = []
        for mi in range(8):
            r1 = ref_deltanet_decode_mega_f64(
                d["mixed_qkv"][:, mi : mi + 1, :],
                cs_step,
                d["conv_weight"],
                d["a_raw"][:, mi : mi + 1, :],
                d["b_raw"][:, mi : mi + 1, :],
                d["a_log"],
                d["dt_bias"],
                st_step,
                z=d["z"][:, mi : mi + 1, :, :],
                norm_weight=d["norm_weight"],
                conv_bias=d["conv_bias"],
                num_k_heads=4,
                num_v_heads=8,
                head_k_dim=32,
                head_v_dim=32,
                zero_centered_norm=True,
                in_place=True,
            )
            step_outs.append(r1["out"])
        outs_cat = np.concatenate(step_outs, axis=1)
        self.assertLessEqual(float(np.max(np.abs(res_seq["out"] - outs_cat))), 1e-5)
        self.assertLessEqual(float(np.max(np.abs(cs_seq - cs_step))), 1e-6)
        self.assertLessEqual(float(np.max(np.abs(st_seq - st_step))), 1e-6)

    def test_06_cpu_m8_tree_verify_non_mutating_exact_paths(self) -> None:
        d = self._make_np_case(seed=4302, b=1, m=8, hk=2, hv=4, dk=16, dv=20)
        parent_idx = np.array([-1, 0, 0, 1, 1, 2, 2, 3], dtype=np.int32)
        cs_root = d["conv_state"].copy()
        st_root = d["recurrent_state"].copy()

        res_tree = ref_deltanet_decode_mega_f64(
            d["mixed_qkv"],
            cs_root,
            d["conv_weight"],
            d["a_raw"],
            d["b_raw"],
            d["a_log"],
            d["dt_bias"],
            st_root,
            z=d["z"],
            norm_weight=d["norm_weight"],
            num_k_heads=2,
            num_v_heads=4,
            head_k_dim=16,
            head_v_dim=20,
            tree_parent_idx=parent_idx,
            in_place=True,
        )
        # Root states MUST be strictly untouched in tree-verify mode
        self.assertEqual(float(np.max(np.abs(cs_root - d["conv_state"]))), 0.0)
        self.assertEqual(float(np.max(np.abs(st_root - d["recurrent_state"]))), 0.0)

        # Independently verify every node's root->node path
        for node in range(8):
            path = []
            cur = node
            while cur >= 0:
                path.append(cur)
                cur = int(parent_idx[cur])
            path.reverse()
            cs_p = d["conv_state"].copy()
            st_p = d["recurrent_state"].copy()
            last_out = None
            for idx in path:
                r = ref_deltanet_decode_mega_f64(
                    d["mixed_qkv"][:, idx : idx + 1, :],
                    cs_p,
                    d["conv_weight"],
                    d["a_raw"][:, idx : idx + 1, :],
                    d["b_raw"][:, idx : idx + 1, :],
                    d["a_log"],
                    d["dt_bias"],
                    st_p,
                    z=d["z"][:, idx : idx + 1, :, :],
                    norm_weight=d["norm_weight"],
                    num_k_heads=2,
                    num_v_heads=4,
                    head_k_dim=16,
                    head_v_dim=20,
                    in_place=True,
                )
                last_out = r["out"][:, 0]
            self.assertLessEqual(float(np.max(np.abs(res_tree["out"][:, node] - last_out))), 1e-5)
            self.assertLessEqual(float(np.max(np.abs(res_tree["conv_snapshots"][node] - cs_p))), 1e-6)
            self.assertLessEqual(float(np.max(np.abs(res_tree["state_snapshots"][node] - st_p))), 1e-6)

    def test_07_cpu_qwen4_full_shape_and_extreme_outliers_65(self) -> None:
        d = self._make_np_case(seed=4303, b=1, m=1, hk=16, hv=32, dk=128, dv=128)
        # Scale mixed_qkv norm to 65.0 + extreme gate logits
        x = d["mixed_qkv"]
        x = x / np.linalg.norm(x, axis=-1, keepdims=True) * 65.0
        x[0, 0, 0] = 65.0
        x[0, 0, 1] = -65.0
        res = ref_deltanet_decode_mega_f64(
            x,
            d["conv_state"].copy(),
            d["conv_weight"],
            d["a_raw"] * 25.0,
            d["b_raw"] * 25.0,
            d["a_log"],
            d["dt_bias"],
            d["recurrent_state"].copy(),
            z=d["z"],
            norm_weight=d["norm_weight"],
            in_place=False,
            return_intermediates=True,
        )
        for key in ("out", "q", "k", "v", "beta", "decay", "recurrent_state"):
            self.assertTrue(np.all(np.isfinite(res[key])), f"Non-finite values in {key}")
        self.assertEqual(res["out"].shape, (1, 1, 32, 128))
        # Verify q_scale = 1/sqrt(128) and unit L2-norm of k
        k_norms = np.linalg.norm(res["k"], axis=-1)
        self.assertTrue(np.all(k_norms <= 1.0 + 1e-5))
        q_norms = np.linalg.norm(res["q"], axis=-1)
        self.assertTrue(np.all(q_norms <= (1.0 / math.sqrt(128.0)) + 1e-5))

        # Verify gate_activation="sigmoid" vs "silu" exact ratio (silu(z) / sigmoid(z) == z) & fail-closed
        res_sig = ref_deltanet_decode_mega_f64(
            x,
            d["conv_state"].copy(),
            d["conv_weight"],
            d["a_raw"] * 25.0,
            d["b_raw"] * 25.0,
            d["a_log"],
            d["dt_bias"],
            d["recurrent_state"].copy(),
            z=d["z"],
            norm_weight=d["norm_weight"],
            gate_activation="sigmoid",
            in_place=False,
        )
        self.assertEqual(STATE_FLAG_GATE_SIGMOID, 1 << 12)
        self.assertLessEqual(float(np.max(np.abs(res_sig["out"] * d["z"] - res["out"]))), 1e-5)
        with self.assertRaises(ValueError):
            ref_deltanet_decode_mega_f64(
                x, d["conv_state"].copy(), d["conv_weight"], d["a_raw"], d["b_raw"],
                d["a_log"], d["dt_bias"], d["recurrent_state"].copy(),
                z=d["z"], norm_weight=d["norm_weight"], gate_activation="gelu", in_place=False,
            )

    def test_08_runtime_attach_detach_and_health_telemetry(self) -> None:
        rt_5090 = _DummyQwen4Runtime(arch=ARCH_RTX5090, device="cuda:0")
        info1 = attach_to_qwen4_runtime(rt_5090, auto_compile=False)
        self.assertTrue(info1["attached"])
        self.assertEqual(info1["profile"], PROFILE_RTX5090.name)
        self.assertTrue(hasattr(rt_5090, "deltanet_decode_mega"))
        self.assertTrue(hasattr(rt_5090, "deltanet_decode_mega_telemetry"))

        tele = rt_5090.deltanet_decode_mega_telemetry()
        encoded = json.dumps(tele)
        self.assertIn(mod.VERSION, encoded)
        self.assertEqual(tele["sm_count"], 170)
        self.assertEqual(tele["l2_cache_mb"], 96.0)

        eng_5090 = getattr(rt_5090, "_fused_deltanet_decode_mega")
        eng_5090.detach_from_qwen4_runtime(rt_5090)
        self.assertIsNone(getattr(rt_5090, "_fused_deltanet_decode_mega"))

        rt_spark = _DummyQwen4Runtime(arch=ARCH_DGX_SPARK, device="cuda:0")
        eng_spark = BlackwellFusedDeltaNetDecodeMegaEngine(profile=PROFILE_DGX_SPARK)
        info2 = eng_spark.attach_to_qwen4_runtime(rt_spark, auto_compile=False)
        self.assertTrue(info2["attached"])
        self.assertEqual(info2["profile"], PROFILE_DGX_SPARK.name)
        self.assertEqual(info2["state_warps_per_cta"], PROFILE_DGX_SPARK.state_warps_per_cta)
        tele_spark = rt_spark.deltanet_decode_mega_telemetry()
        self.assertTrue(tele_spark["streaming_l2_state"])
        self.assertFalse(tele["streaming_l2_state"])


# =============================================================================
# 4. Live RTX 5090 (`sm_120a`, < 512 MiB VRAM!) CUDA Parity, CUDAGraph & Bench
# =============================================================================
@unittest.skipUnless(_has_live_blackwell_cuda(), "Requires live Blackwell CUDA GPU (sm_120+)")
class TestLiveBlackwellCUDA(unittest.TestCase):
    def _make_cuda_inputs(
        self,
        *,
        seed: int = 4343,
        b: int = 1,
        m: int = 1,
        hk: int = DEFAULT_NUM_K_HEADS,
        hv: int = DEFAULT_NUM_V_HEADS,
        dk: int = DEFAULT_HEAD_K_DIM,
        dv: int = DEFAULT_HEAD_V_DIM,
        dtype_name: str = "fp32",
    ) -> dict[str, Any]:
        import torch

        dev = torch.device("cuda:0")
        dt = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[dtype_name]
        gen = torch.Generator(device=dev)
        gen.manual_seed(seed)
        c_dim = 2 * hk * dk + hv * dv
        return {
            "mixed_qkv": (torch.randn((b, m, c_dim), generator=gen, device=dev, dtype=dt) * 0.4).contiguous(),
            "conv_state": (torch.randn((b, c_dim, 4), generator=gen, device=dev, dtype=dt) * 0.4).contiguous(),
            "conv_weight": (torch.randn((c_dim, 4), generator=gen, device=dev, dtype=dt) * 0.25).contiguous(),
            "conv_bias": (torch.randn((c_dim,), generator=gen, device=dev, dtype=dt) * 0.1).contiguous(),
            "a_raw": (torch.randn((b, m, hv), generator=gen, device=dev, dtype=dt) * 0.5).contiguous(),
            "b_raw": (torch.randn((b, m, hv), generator=gen, device=dev, dtype=dt) * 0.5).contiguous(),
            "a_log": torch.empty((hv,), device=dev, dtype=torch.float32).uniform_(-2.0, 1.5, generator=gen),
            "dt_bias": (torch.randn((hv,), generator=gen, device=dev, dtype=torch.float32) * 0.4).contiguous(),
            "recurrent_state": (torch.randn((b, hv, dk, dv), generator=gen, device=dev, dtype=torch.float32) * 0.08).contiguous(),
            "z": (torch.randn((b, m, hv, dv), generator=gen, device=dev, dtype=dt) * 0.5).contiguous(),
            "norm_weight": (1.0 + torch.randn((dv,), generator=gen, device=dev, dtype=dt) * 0.08).contiguous(),
        }

    def test_09_cuda_fp32_exact_parity_qwen4_and_outliers(self) -> None:
        import torch

        live_prof = _live_blackwell_profile()
        eng = BlackwellFusedDeltaNetDecodeMegaEngine()
        self.assertEqual(eng.profile, live_prof)
        d = self._make_cuda_inputs(seed=4310, b=1, m=1, hk=16, hv=32, dk=128, dv=128, dtype_name="fp32")

        for warps in (16, 8):
            for zc_norm in (False, True):
                for use_bias in (False, True):
                    with self.subTest(warps=warps, zero_centered=zc_norm, bias=use_bias):
                        cb = d["conv_bias"] if use_bias else None
                        nw = (d["norm_weight"] - 1.0) if zc_norm else d["norm_weight"]
                        ref = ref_deltanet_decode_mega_f64(
                            d["mixed_qkv"],
                            d["conv_state"].clone(),
                            d["conv_weight"],
                            d["a_raw"],
                            d["b_raw"],
                            d["a_log"],
                            d["dt_bias"],
                            d["recurrent_state"].clone(),
                            z=d["z"],
                            norm_weight=nw,
                            conv_bias=cb,
                            zero_centered_norm=zc_norm,
                            in_place=True,
                        )
                        got = eng.decode_mega(
                            d["mixed_qkv"],
                            d["conv_state"].clone(),
                            d["conv_weight"],
                            d["a_raw"],
                            d["b_raw"],
                            d["a_log"],
                            d["dt_bias"],
                            d["recurrent_state"].clone(),
                            z=d["z"],
                            norm_weight=nw,
                            conv_bias=cb,
                            zero_centered_norm=zc_norm,
                            in_place=True,
                            warps_per_cta=warps,
                            backend="cuda",
                        )
                        torch.cuda.synchronize()
                        self.assertLessEqual(float((ref["out"] - got["out"]).abs().max()), 1e-5)
                        self.assertLessEqual(float((ref["conv_state"] - got["conv_state"]).abs().max()), 1e-6)
                        self.assertLessEqual(float((ref["recurrent_state"] - got["recurrent_state"]).abs().max()), 1e-5)

        # Direct comparison vs eager PyTorch `Qwen4MoeTextGatedDeltaNet` math
        o_eager, cs_eager, st_eager = _eager_qwen4_deltanet_step_torch(
            d["mixed_qkv"],
            d["conv_state"],
            d["conv_weight"],
            d["a_raw"],
            d["b_raw"],
            d["a_log"],
            d["dt_bias"],
            d["recurrent_state"],
            d["z"],
            d["norm_weight"],
        )
        got_e = eng.decode_mega(
            d["mixed_qkv"],
            d["conv_state"].clone(),
            d["conv_weight"],
            d["a_raw"],
            d["b_raw"],
            d["a_log"],
            d["dt_bias"],
            d["recurrent_state"].clone(),
            z=d["z"],
            norm_weight=d["norm_weight"],
            in_place=True,
            backend="cuda",
        )
        torch.cuda.synchronize()
        self.assertLessEqual(float((o_eager - got_e["out"]).abs().max()), 1e-5)
        self.assertEqual(float((cs_eager - got_e["conv_state"]).abs().max()), 0.0)
        self.assertLessEqual(float((st_eager - got_e["recurrent_state"]).abs().max()), 1e-5)

        # Extreme outlier test: ||x|| = 65 + individual +/-65 spikes + extreme gate logits
        x_out = d["mixed_qkv"] / d["mixed_qkv"].norm(dim=-1, keepdim=True) * 65.0
        x_out[0, 0, 0] = 65.0
        x_out[0, 0, 1] = -65.0
        x_out[0, 0, 2 * 16 * 128] = 65.0
        ref_o = ref_deltanet_decode_mega_f64(
            x_out,
            d["conv_state"].clone(),
            d["conv_weight"],
            d["a_raw"] * 25.0,
            d["b_raw"] * 25.0,
            d["a_log"],
            d["dt_bias"],
            d["recurrent_state"].clone(),
            z=d["z"],
            norm_weight=d["norm_weight"],
            in_place=True,
        )
        got_o = eng.decode_mega(
            x_out,
            d["conv_state"].clone(),
            d["conv_weight"],
            d["a_raw"] * 25.0,
            d["b_raw"] * 25.0,
            d["a_log"],
            d["dt_bias"],
            d["recurrent_state"].clone(),
            z=d["z"],
            norm_weight=d["norm_weight"],
            in_place=True,
            backend="cuda",
        )
        torch.cuda.synchronize()
        self.assertTrue(bool(torch.isfinite(got_o["out"]).all()))
        self.assertLessEqual(float((ref_o["out"] - got_o["out"]).abs().max()), 1e-5)
        self.assertLessEqual(float((ref_o["recurrent_state"] - got_o["recurrent_state"]).abs().max()), 1e-5)

        # Verify back-to-back decode_mega calls without explicit out/workspace do NOT alias output
        self.assertNotEqual(int(got_e["out"].data_ptr()), int(got_o["out"].data_ptr()))
        self.assertLessEqual(float((o_eager - got_e["out"]).abs().max()), 1e-5)

        # Non-multiple-of-4 dims & multi-batch B=2
        d_odd = self._make_cuda_inputs(seed=4311, b=2, m=3, hk=4, hv=8, dk=48, dv=50, dtype_name="fp32")
        ref_odd = ref_deltanet_decode_mega_f64(
            d_odd["mixed_qkv"],
            d_odd["conv_state"].clone(),
            d_odd["conv_weight"],
            d_odd["a_raw"],
            d_odd["b_raw"],
            d_odd["a_log"],
            d_odd["dt_bias"],
            d_odd["recurrent_state"].clone(),
            z=d_odd["z"],
            norm_weight=d_odd["norm_weight"],
            num_k_heads=4,
            num_v_heads=8,
            head_k_dim=48,
            head_v_dim=50,
            in_place=False,
        )
        cs_odd_orig = d_odd["conv_state"].clone()
        st_odd_orig = d_odd["recurrent_state"].clone()
        got_odd = eng.decode_mega(
            d_odd["mixed_qkv"],
            cs_odd_orig,
            d_odd["conv_weight"],
            d_odd["a_raw"],
            d_odd["b_raw"],
            d_odd["a_log"],
            d_odd["dt_bias"],
            st_odd_orig,
            z=d_odd["z"],
            norm_weight=d_odd["norm_weight"],
            num_k_heads=4,
            num_v_heads=8,
            head_k_dim=48,
            head_v_dim=50,
            in_place=False,
            backend="cuda",
        )
        torch.cuda.synchronize()
        # in_place=False must leave originals untouched while returning updated states
        self.assertEqual(float((cs_odd_orig - d_odd["conv_state"]).abs().max()), 0.0)
        self.assertEqual(float((st_odd_orig - d_odd["recurrent_state"]).abs().max()), 0.0)
        self.assertLessEqual(float((ref_odd["out"] - got_odd["out"]).abs().max()), 1e-5)
        self.assertLessEqual(float((ref_odd["conv_state"] - got_odd["conv_state"]).abs().max()), 1e-6)
        self.assertLessEqual(float((ref_odd["recurrent_state"] - got_odd["recurrent_state"]).abs().max()), 1e-5)
        self.assertTrue(len(eng._loaded) >= 2)
        for loaded_key in eng._loaded:
            self.assertEqual(loaded_key[1], live_prof.arch)

    def test_10_cuda_bf16_fp16_parity_and_m8_tree_verify(self) -> None:
        import torch

        eng = BlackwellFusedDeltaNetDecodeMegaEngine()
        self.assertEqual(eng.profile, _live_blackwell_profile())

        for dt_name in ("bf16", "fp16"):
            for m_tok in (1, 8):
                with self.subTest(dtype=dt_name, m=m_tok):
                    d = self._make_cuda_inputs(seed=4320 + m_tok, b=1, m=m_tok, dtype_name=dt_name)
                    o_eager, cs_eager, st_eager = _eager_qwen4_deltanet_step_torch(
                        d["mixed_qkv"],
                        d["conv_state"],
                        d["conv_weight"],
                        d["a_raw"],
                        d["b_raw"],
                        d["a_log"],
                        d["dt_bias"],
                        d["recurrent_state"],
                        d["z"],
                        d["norm_weight"],
                    )
                    got = eng.decode_mega(
                        d["mixed_qkv"],
                        d["conv_state"].clone(),
                        d["conv_weight"],
                        d["a_raw"],
                        d["b_raw"],
                        d["a_log"],
                        d["dt_bias"],
                        d["recurrent_state"].clone(),
                        z=d["z"],
                        norm_weight=d["norm_weight"],
                        in_place=True,
                        backend="cuda",
                    )
                    torch.cuda.synchronize()
                    self.assertLessEqual(float((o_eager.float() - got["out"].float()).abs().max()), 2e-2)
                    self.assertLessEqual(float((cs_eager.float() - got["conv_state"].float()).abs().max()), 1e-5)
                    self.assertLessEqual(float((st_eager.float() - got["recurrent_state"].float()).abs().max()), 2e-2)

        # M=8 Branching Tree-Verify non-mutating snapshot parity on RTX 5090
        d8 = self._make_cuda_inputs(seed=4330, b=1, m=8, dtype_name="fp32")
        par = torch.tensor([-1, 0, 0, 1, 1, 2, 2, 3], dtype=torch.int32, device="cuda:0")
        cs_root = d8["conv_state"].clone()
        st_root = d8["recurrent_state"].clone()
        ref8 = ref_deltanet_decode_mega_f64(
            d8["mixed_qkv"],
            cs_root.clone(),
            d8["conv_weight"],
            d8["a_raw"],
            d8["b_raw"],
            d8["a_log"],
            d8["dt_bias"],
            st_root.clone(),
            z=d8["z"],
            norm_weight=d8["norm_weight"],
            tree_parent_idx=par,
            in_place=False,
        )
        got8 = eng.decode_mega(
            d8["mixed_qkv"],
            cs_root,
            d8["conv_weight"],
            d8["a_raw"],
            d8["b_raw"],
            d8["a_log"],
            d8["dt_bias"],
            st_root,
            z=d8["z"],
            norm_weight=d8["norm_weight"],
            tree_parent_idx=par,
            in_place=False,
            backend="cuda",
        )
        torch.cuda.synchronize()
        self.assertEqual(float((cs_root - d8["conv_state"]).abs().max()), 0.0)
        self.assertEqual(float((st_root - d8["recurrent_state"]).abs().max()), 0.0)
        self.assertLessEqual(float((ref8["out"] - got8["out"]).abs().max()), 1e-5)
        self.assertEqual(float((ref8["conv_snapshots"] - got8["conv_snapshots"]).abs().max()), 0.0)
        self.assertLessEqual(float((ref8["state_snapshots"] - got8["state_snapshots"]).abs().max()), 1e-5)

    def test_11_cuda_graph_capture_and_32_step_replay_invariance(self) -> None:
        import torch

        eng = BlackwellFusedDeltaNetDecodeMegaEngine()
        self.assertEqual(eng.profile, _live_blackwell_profile())
        dev = torch.device("cuda:0")
        d = self._make_cuda_inputs(seed=4340, b=1, m=1, dtype_name="fp32")
        ws = eng.get_workspace(
            batch_size=1,
            m_tokens=1,
            num_k_heads=16,
            num_v_heads=32,
            head_k_dim=128,
            head_v_dim=128,
            out_dtype_code=0,
            device=dev,
        )

        # Fixed-address graph buffers
        g_mixed = d["mixed_qkv"].clone()
        g_a = d["a_raw"].clone()
        g_b = d["b_raw"].clone()
        g_z = d["z"].clone()
        g_cs = d["conv_state"].clone()
        g_st = d["recurrent_state"].clone()
        g_out = torch.empty_like(d["z"])

        # Warmup on side stream before capture
        s_cap = torch.cuda.Stream(device=dev)
        s_cap.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(s_cap):
            eng.decode_mega(
                g_mixed, g_cs, d["conv_weight"], g_a, g_b, d["a_log"], d["dt_bias"], g_st,
                z=g_z, norm_weight=d["norm_weight"], out=g_out, workspace=ws, in_place=True, backend="cuda",
            )
        torch.cuda.current_stream(dev).wait_stream(s_cap)

        # Capture CUDAGraph (zero host syncs!)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            eng.decode_mega(
                g_mixed, g_cs, d["conv_weight"], g_a, g_b, d["a_log"], d["dt_bias"], g_st,
                z=g_z, norm_weight=d["norm_weight"], out=g_out, workspace=ws, in_place=True, backend="cuda",
            )
        torch.cuda.synchronize(dev)

        # Prepare 32 distinct decode steps
        gen = torch.Generator(device=dev)
        gen.manual_seed(99932)
        c_dim = g_mixed.shape[-1]
        steps_x = [torch.randn((1, 1, c_dim), generator=gen, device=dev, dtype=torch.float32) * 0.35 for _ in range(32)]
        steps_a = [torch.randn((1, 1, 32), generator=gen, device=dev, dtype=torch.float32) * 0.4 for _ in range(32)]
        steps_b = [torch.randn((1, 1, 32), generator=gen, device=dev, dtype=torch.float32) * 0.4 for _ in range(32)]
        steps_z = [torch.randn((1, 1, 32, 128), generator=gen, device=dev, dtype=torch.float32) * 0.4 for _ in range(32)]

        # 1) Replay 32 steps via CUDAGraph
        g_cs.copy_(d["conv_state"])
        g_st.copy_(d["recurrent_state"])
        graph_outs = []
        for t in range(32):
            g_mixed.copy_(steps_x[t])
            g_a.copy_(steps_a[t])
            g_b.copy_(steps_b[t])
            g_z.copy_(steps_z[t])
            graph.replay()
            graph_outs.append(g_out.clone())
        torch.cuda.synchronize(dev)

        # 2) Run identical 32 steps via eager `.cubin` AND via FP64 reference
        e_cs = d["conv_state"].clone()
        e_st = d["recurrent_state"].clone()
        r_cs = d["conv_state"].clone()
        r_st = d["recurrent_state"].clone()
        worst_graph_vs_eager = 0.0
        worst_graph_vs_f64 = 0.0
        for t in range(32):
            eg = eng.decode_mega(
                steps_x[t], e_cs, d["conv_weight"], steps_a[t], steps_b[t], d["a_log"], d["dt_bias"], e_st,
                z=steps_z[t], norm_weight=d["norm_weight"], workspace=ws, in_place=True, backend="cuda",
            )
            torch.cuda.synchronize(dev)
            rf = ref_deltanet_decode_mega_f64(
                steps_x[t], r_cs, d["conv_weight"], steps_a[t], steps_b[t], d["a_log"], d["dt_bias"], r_st,
                z=steps_z[t], norm_weight=d["norm_weight"], in_place=True,
            )
            worst_graph_vs_eager = max(worst_graph_vs_eager, float((graph_outs[t] - eg["out"]).abs().max()))
            worst_graph_vs_f64 = max(worst_graph_vs_f64, float((graph_outs[t] - rf["out"]).abs().max()))

        # Strict 0.0 bit-exact invariance across all 32 steps & <= 1e-5 vs FP64 rollout!
        self.assertEqual(worst_graph_vs_eager, 0.0)
        self.assertEqual(float((g_cs - e_cs).abs().max()), 0.0)
        self.assertEqual(float((g_st - e_st).abs().max()), 0.0)
        self.assertLessEqual(worst_graph_vs_f64, 1e-5)

    def test_12_live_rtx5090_30l_benchmark_under_0p6ms_and_512mb(self) -> None:
        live_prof = _live_blackwell_profile()
        eng = BlackwellFusedDeltaNetDecodeMegaEngine()
        self.assertEqual(eng.profile, live_prof)
        bm = eng.benchmark_30l_vs_eager(
            num_layers=30,
            m_tokens=1,
            io_dtype="bf16",
            use_cuda_graph=True,
            warmup_iters=25,
            bench_iters=100,
        )
        self.assertLess(bm["peak_vram_delta_mb"], 512.0)
        self.assertLessEqual(bm["max_diff_vs_eager"], 2e-2)
        self.assertLess(
            bm["cubin_graph_30l_ms"],
            live_prof.target_30l_decode_ms,
            f"30L CUDAGraph exceeded {live_prof.target_30l_decode_ms} ms on {live_prof.name}: {bm}",
        )
        self.assertGreater(
            bm["speedup_cudagraph_x"],
            live_prof.target_min_cudagraph_speedup_x,
            f"Speedup below {live_prof.target_min_cudagraph_speedup_x}x on {live_prof.name}: {bm}",
        )

    def test_13_cuda_sigmoid_output_gate_qwen4_parity_m1_and_m8_tree(self) -> None:
        import torch

        live_prof = _live_blackwell_profile()
        eng = BlackwellFusedDeltaNetDecodeMegaEngine()
        self.assertEqual(eng.profile, live_prof)

        # M=1 FP32 & BF16 parity vs FP64 ref and eager Qwen4MoeTextRMSNormGated(activation="sigmoid")
        for dt_name, tol in (("fp32", 1e-5), ("bf16", 2e-2)):
            for warps in (16, 8):
                with self.subTest(dtype=dt_name, warps=warps):
                    d = self._make_cuda_inputs(seed=4350 + warps, b=1, m=1, dtype_name=dt_name)
                    ref = ref_deltanet_decode_mega_f64(
                        d["mixed_qkv"],
                        d["conv_state"].clone(),
                        d["conv_weight"],
                        d["a_raw"],
                        d["b_raw"],
                        d["a_log"],
                        d["dt_bias"],
                        d["recurrent_state"].clone(),
                        z=d["z"],
                        norm_weight=d["norm_weight"],
                        gate_activation="sigmoid",
                        in_place=True,
                    )
                    o_eager, _, _ = _eager_qwen4_deltanet_step_torch(
                        d["mixed_qkv"],
                        d["conv_state"],
                        d["conv_weight"],
                        d["a_raw"],
                        d["b_raw"],
                        d["a_log"],
                        d["dt_bias"],
                        d["recurrent_state"],
                        d["z"],
                        d["norm_weight"],
                        gate_activation="sigmoid",
                    )
                    got = eng.decode_mega(
                        d["mixed_qkv"],
                        d["conv_state"].clone(),
                        d["conv_weight"],
                        d["a_raw"],
                        d["b_raw"],
                        d["a_log"],
                        d["dt_bias"],
                        d["recurrent_state"].clone(),
                        z=d["z"],
                        norm_weight=d["norm_weight"],
                        gate_activation="sigmoid",
                        in_place=True,
                        warps_per_cta=warps,
                        backend="cuda",
                    )
                    torch.cuda.synchronize()
                    self.assertLessEqual(float((ref["out"].float() - got["out"].float()).abs().max()), tol)
                    self.assertLessEqual(float((o_eager.float() - got["out"].float()).abs().max()), tol)
                    self.assertLessEqual(float((ref["recurrent_state"] - got["recurrent_state"]).abs().max()), tol)

        # M=8 Branching Tree-Verify non-mutating snapshot parity with gate_activation="sigmoid"
        par = torch.tensor([-1, 0, 0, 1, 1, 2, 2, 3], dtype=torch.int32, device="cuda:0")
        for dt_name, tol in (("fp32", 1e-5), ("bf16", 2e-2)):
            with self.subTest(tree_dtype=dt_name):
                d8 = self._make_cuda_inputs(seed=4360, b=1, m=8, dtype_name=dt_name)
                cs_root = d8["conv_state"].clone()
                st_root = d8["recurrent_state"].clone()
                ref8 = ref_deltanet_decode_mega_f64(
                    d8["mixed_qkv"],
                    cs_root.clone(),
                    d8["conv_weight"],
                    d8["a_raw"],
                    d8["b_raw"],
                    d8["a_log"],
                    d8["dt_bias"],
                    st_root.clone(),
                    z=d8["z"],
                    norm_weight=d8["norm_weight"],
                    gate_activation="sigmoid",
                    tree_parent_idx=par,
                    in_place=False,
                )
                got8 = eng.decode_mega(
                    d8["mixed_qkv"],
                    cs_root,
                    d8["conv_weight"],
                    d8["a_raw"],
                    d8["b_raw"],
                    d8["a_log"],
                    d8["dt_bias"],
                    st_root,
                    z=d8["z"],
                    norm_weight=d8["norm_weight"],
                    gate_activation="sigmoid",
                    tree_parent_idx=par,
                    in_place=False,
                    backend="cuda",
                )
                torch.cuda.synchronize()
                self.assertEqual(float((cs_root - d8["conv_state"]).abs().max()), 0.0)
                self.assertEqual(float((st_root - d8["recurrent_state"]).abs().max()), 0.0)
                self.assertLessEqual(float((ref8["out"].float() - got8["out"].float()).abs().max()), tol)
                self.assertLessEqual(float((ref8["state_snapshots"] - got8["state_snapshots"]).abs().max()), tol)


if __name__ == "__main__":
    unittest.main()
