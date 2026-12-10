"""Wave 29B Verification Suite: Discrete E8 Voronoi Coordinate Flipping + K-FAC / MeZO KL Healing.

CPU-only deterministic tests covering:
  1. Hygiene: zero top-level heavy imports (lazy `torch`), strict LF (`\\n`), zero unregistered tokens.
  2. Exact E8 240-root geometry, integer generator offsets, Voronoi cell roundtrip, and linear adjoint.
  3. Stage 1 alone: zero-extra-byte discrete E8 Voronoi lattice flipping on `e8_1p6bit`, `e8_2bit`, `e8_1bit`.
  4. Full 3-stage healing (Stage 1 + Stage 2 K-FAC + Stage 3 OOS Gate) on Multi-Head Transformer & SwiGLU.
  5. Zero-autograd MeZO SPSA mode: monotonic KL reduction with zero autograd activation graph.
  6. Stage 3 fail-closed rollback on poisoned calibration / adversarial noisy validation + error guards.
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
import torch.nn as nn
import torch.nn.functional as F

from qwen_learning.e8_lattice_compressor import ActivationWeightedE8Compressor, is_valid_e8_point
from qwen_learning.lattice_voronoi_kl_healer import (
    E8_ROOT_COUNT,
    VERSION,
    DiscreteE8VoronoiFlipper,
    E8QuantizedLinear,
    KLHealingCertificate,
    LatticeVoronoiKLHealer,
    NaturalGradientE8Healer,
    NaturalGradientHealConfig,
    OOSGateConfig,
    VoronoiFlipConfig,
    activations_to_lattice_blocks,
    build_e8_240_roots,
    compress_model_to_e8,
    discover_e8_layers,
    e8_root_generator_offsets,
    estimate_healing_overhead,
    get_e8_quantized_linear_class,
    repack_e8_lattice_codes,
    split_train_val_indices,
    unpack_e8_lattice_state,
    verify_e8_voronoi_roundtrip,
    weight_grad_to_lattice_grad,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


# =============================================================================
# Shared Deterministic Teacher Architectures (SwiGLU MLP & Mini-Transformer)
# =============================================================================


class _SwiGLUBlock(nn.Module):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.gate = nn.Linear(d_model, d_ff, bias=False)
        self.up = nn.Linear(d_model, d_ff, bias=False)
        self.down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        return x + self.down(F.silu(self.gate(h)) * self.up(h))


class _MiniSwiGLULM(nn.Module):
    def __init__(self, d_model: int = 64, d_ff: int = 128, vocab_size: int = 32) -> None:
        super().__init__()
        self.b1 = _SwiGLUBlock(d_model, d_ff)
        self.b2 = _SwiGLUBlock(d_model, d_ff)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.norm(self.b2(self.b1(x))))


class _MiniTransformerLM(nn.Module):
    def __init__(self, d_model: int = 64, n_heads: int = 4, d_ff: int = 128, vocab_size: int = 32) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.n1 = nn.LayerNorm(d_model)
        self.q = nn.Linear(d_model, d_model, bias=False)
        self.k = nn.Linear(d_model, d_model, bias=False)
        self.v = nn.Linear(d_model, d_model, bias=False)
        self.o = nn.Linear(d_model, d_model, bias=False)
        self.n2 = nn.LayerNorm(d_model)
        self.gate = nn.Linear(d_model, d_ff, bias=False)
        self.up = nn.Linear(d_model, d_ff, bias=False)
        self.down = nn.Linear(d_ff, d_model, bias=False)
        self.nf = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        h = self.n1(x)
        q = self.q(h).view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        k = self.k(h).view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        v = self.v(h).view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        att = F.softmax((q @ k.transpose(-2, -1)) / (self.d_head ** 0.5), dim=-1)
        out = (att @ v).transpose(1, 2).contiguous().view(bsz, seq_len, dim)
        x = x + self.o(out)
        h2 = self.n2(x)
        x = x + self.down(F.silu(self.gate(h2)) * self.up(h2))
        return self.head(self.nf(x))


def _make_swiglu_benchmark(seed: int = 42, n_samples: int = 256) -> tuple[nn.Module, torch.Tensor]:
    torch.manual_seed(seed)
    teacher = _MiniSwiGLULM(d_model=64, d_ff=128, vocab_size=32).eval()
    with torch.no_grad():
        teacher.head.weight.mul_(2.2)
    gen = torch.Generator(device="cpu").manual_seed(seed + 101)
    lat = torch.randn((n_samples, 16), generator=gen)
    basis = torch.randn((16, 64), generator=gen) * 0.7
    x = lat @ basis + 0.25 * torch.randn((n_samples, 64), generator=gen)
    return teacher, x


def _make_transformer_benchmark(
    seed: int = 77,
    batch_size: int = 96,
    seq_len: int = 6,
) -> tuple[nn.Module, torch.Tensor]:
    torch.manual_seed(seed)
    teacher = _MiniTransformerLM(d_model=64, n_heads=4, d_ff=128, vocab_size=32).eval()
    with torch.no_grad():
        teacher.head.weight.mul_(2.2)
    gen = torch.Generator(device="cpu").manual_seed(seed + 202)
    lat = torch.randn((batch_size, seq_len, 16), generator=gen)
    basis = torch.randn((16, 64), generator=gen) * 0.7
    x = lat @ basis + 0.25 * torch.randn((batch_size, seq_len, 64), generator=gen)
    return teacher, x


# =============================================================================
# 1. Hygiene: Lazy Torch Import, Strict LF & Zero Unregistered Env Tokens
# =============================================================================


def test_lazy_torch_import_and_pure_python_overhead_estimator() -> None:
    """Module import + pure-Python estimators must NOT eagerly import torch/numpy/triton."""
    src = (REPO_ROOT / "qwen_learning/lattice_voronoi_kl_healer.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    forbidden = {"torch", "numpy", "triton", "scipy", "transformers"}
    top_imports: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                top_imports.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            top_imports.add(node.module.split(".")[0])
    assert top_imports.isdisjoint(forbidden), f"Forbidden top-level imports: {top_imports & forbidden}"

    code = (
        "import json, sys; "
        "import qwen_learning.lattice_voronoi_kl_healer as mod; "
        "est = mod.estimate_healing_overhead([(4096, 4096), (14336, 4096), (4096, 14336)], rank=4); "
        "assert est['stage1_extra_bytes'] == 0 and est['stage1_overhead_bpw'] == 0.0; "
        "assert est['stage2_overhead_bpw'] < 0.05; "
        "assert est['mezo_activation_memory_bytes'] == 0; "
        "tr, va = mod.split_train_val_indices(64, val_fraction=0.25, seed=7); "
        "assert len(tr) == 48 and len(va) == 16 and set(tr).isdisjoint(set(va)); "
        "json.dumps(est, allow_nan=False); "
        "heavy = [m for m in ('torch', 'triton', 'scipy', 'transformers') if m in sys.modules]; "
        "assert heavy == [], f'Heavy modules eagerly imported: {heavy}'; "
        "assert mod.VERSION.startswith('wave29b-lattice-voronoi-kl-healer')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Lazy import check failed: stdout={proc.stdout!r}, stderr={proc.stderr!r}"

    # Verify PEP 562 lazy nn.Module class
    assert E8QuantizedLinear is get_e8_quantized_linear_class()
    assert issubclass(E8QuantizedLinear, nn.Module)
    assert VERSION.startswith("wave29b-lattice-voronoi-kl-healer")


def test_strict_lf_and_zero_unregistered_helix_tokens() -> None:
    """Both Wave 29B files must use strict LF (zero CR) and zero unregistered env tokens."""
    from qwen_learning.settings import REGISTRY

    registered = {entry["env"] for entry in REGISTRY}
    pat = re.compile(r"HELIX_[A-Z0-9_]+")

    for rel in (
        "qwen_learning/lattice_voronoi_kl_healer.py",
        "tests/test_lattice_voronoi_kl_healer.py",
    ):
        raw = (REPO_ROOT / rel).read_bytes()
        assert b"\r" not in raw, f"CR byte found in {rel}"
        assert raw.endswith(b"\n"), f"Missing trailing LF in {rel}"
        txt = raw.decode("utf-8")
        unregistered = sorted({tok for tok in pat.findall(txt) if tok not in registered})
        assert unregistered == [], f"Unregistered tokens in {rel}: {unregistered}"


# =============================================================================
# 2. Exact E8 240-Root Geometry, Voronoi Roundtrip & Linear Adjoint Identities
# =============================================================================


def test_e8_240_roots_generator_offsets_and_voronoi_roundtrip() -> None:
    """Verify Phi(E8) has 240 unique exact norm^2=2 E8 roots with bit-exact Voronoi roundtrip."""
    roots = build_e8_240_roots(dtype=torch.float64)
    assert roots.shape == (E8_ROOT_COUNT, 8)
    assert torch.unique(roots, dim=0).shape[0] == 240
    assert torch.allclose(roots.pow(2).sum(dim=-1), torch.full((240,), 2.0, dtype=torch.float64), atol=1e-12)
    assert bool(is_valid_e8_point(roots).all().item())

    dk = e8_root_generator_offsets()
    assert dk.shape == (240, 8)
    assert dk.dtype == torch.int64

    # Verify flipping c_raw -> c_raw + r_i via modular integer addition (k_mod + dk) % M roundtrips exactly!
    torch.manual_seed(2910)
    w = torch.randn(16, 32)
    for mode, modulus in (("e8_1p6bit", 3), ("e8_2bit", 4)):
        pkg = ActivationWeightedE8Compressor.compress(w, mode=mode, use_hadamard=True, seed=2910)
        orig_bytes = pkg.total_bytes
        st = unpack_e8_lattice_state(pkg)
        k_mod = st["k_mod"].clone()
        c_raw = st["c_raw"].clone()

        # Check root neighbor flipping on first row's blocks
        flips_checked = 0
        for b in range(c_raw.shape[1]):
            c_prop = c_raw[0, b].unsqueeze(0) + roots  # (240, 8)
            valid = verify_e8_voronoi_roundtrip(c_prop, modulus)
            assert int(valid.sum().item()) > 0
            r_idx = int(torch.nonzero(valid, as_tuple=False)[0].item())
            k_mod[0, b] = torch.remainder(k_mod[0, b] + dk[r_idx], modulus)
            c_raw[0, b] = c_raw[0, b] + roots[r_idx]
            flips_checked += 1

        assert flips_checked == c_raw.shape[1]
        repack_e8_lattice_codes(pkg, k_mod)
        assert pkg.total_bytes == orig_bytes  # Strictly 0 extra bytes!
        st_after = unpack_e8_lattice_state(pkg)
        assert torch.allclose(st_after["c_raw"], c_raw, atol=1e-10)
        assert bool(is_valid_e8_point(st_after["c_raw"]).all().item())


@pytest.mark.parametrize("mode", ("e8_2bit", "e8_1p6bit", "e8_1bit"))
@pytest.mark.parametrize("use_hadamard", (True, False))
def test_exact_linear_adjoint_and_activation_lattice_identity(mode: str, use_hadamard: bool) -> None:
    """Verify `<G_W, Delta W_hat> == <g_lat, Delta c>` and `X @ Delta W_hat^T == s_r * <X_lat, Delta c>`."""
    torch.manual_seed(2911)
    # Include non-multiple-of-8 width (28 -> padded 32) AND activation Hessian col_scales_fp16!
    w = torch.randn(16, 28)
    x = torch.randn(24, 28)
    g_w = torch.randn(16, 28)

    pkg = ActivationWeightedE8Compressor.compress(
        w,
        mode=mode,
        activations=x,
        use_hadamard=use_hadamard,
        seed=2911,
    )
    w_before = ActivationWeightedE8Compressor.dequantize(pkg, backend="pytorch")
    st_before = unpack_e8_lattice_state(pkg)
    c_before = st_before["c_raw"].clone()

    # Apply a valid discrete lattice perturbation to several blocks
    if mode == "e8_1bit":
        new_codes = st_before["idx"].clone()
        new_codes[:, 0] = (new_codes[:, 0] + 17) % 256
    else:
        modulus = int(st_before["modulus"])
        roots = build_e8_240_roots(dtype=torch.float64)
        dk = e8_root_generator_offsets()
        new_codes = st_before["k_mod"].clone()
        for r in range(16):
            c_prop = c_before[r, 0].unsqueeze(0) + roots
            valid = verify_e8_voronoi_roundtrip(c_prop, modulus)
            r_id = int(torch.nonzero(valid, as_tuple=False)[0].item())
            new_codes[r, 0] = torch.remainder(new_codes[r, 0] + dk[r_id], modulus)

    repack_e8_lattice_codes(pkg, new_codes)
    w_after = ActivationWeightedE8Compressor.dequantize(pkg, backend="pytorch")
    c_after = unpack_e8_lattice_state(pkg)["c_raw"]

    dw = (w_after - w_before).to(torch.float64)
    dc = (c_after - c_before).to(torch.float64)

    # 1. Exact inner-product adjoint identity: <G_W, dW> == <g_lat, dc>
    g_lat = weight_grad_to_lattice_grad(g_w, pkg).to(torch.float64)
    lhs_ip = float((g_w.to(torch.float64) * dw).sum().item())
    rhs_ip = float((g_lat * dc).sum().item())
    assert abs(lhs_ip - rhs_ip) <= 1e-4 * max(1.0, abs(lhs_ip)), f"Adjoint mismatch: {lhs_ip} vs {rhs_ip}"

    # 2. Exact forward output delta identity: (X @ dW^T) == s_r * sum_b <X_lat_b, dc_b>
    x_lat = activations_to_lattice_blocks(x, pkg).to(torch.float64)  # (T, B, 8)
    row_s = pkg.row_scales.to(torch.float64)  # (M,)
    dy_direct = x.to(torch.float64) @ dw.t()  # (T, M)
    dy_lattice = torch.einsum("tbd,mbd->tm", x_lat, dc) * row_s.unsqueeze(0)
    assert torch.allclose(dy_direct, dy_lattice, atol=1e-4, rtol=1e-4)


def test_step0_adapter_exact_identity_and_byte_accounting() -> None:
    """Enabling Stage 2 spectral affine + rank-4 adapter must introduce 0.0 step-0 drift."""
    torch.manual_seed(2912)
    w = torch.randn(32, 64)
    x = torch.randn(20, 64)
    pkg = ActivationWeightedE8Compressor.compress(w, mode="e8_1p6bit", activations=x, seed=2912)
    layer = E8QuantizedLinear(pkg=pkg)
    with torch.no_grad():
        y0 = layer(x).clone()

    layer.enable_adapter(rank=4, calibration_inputs=x, seed=2912)
    with torch.no_grad():
        y1 = layer(x)
    assert float((y0 - y1).abs().max().item()) < 1e-6

    # Exact FP16 adapter byte accounting: delta_out(32) + delta_in(64) + bias_corr(32) + U(32*4) + V(4*64)
    expected_params = 32 + 64 + 32 + 32 * 4 + 4 * 64
    assert layer.adapter_bytes(dtype_bytes=2) == expected_params * 2
    assert abs(layer.adapter_bpw(dtype_bytes=2) - (8.0 * expected_params * 2) / (32 * 64)) < 1e-9


# =============================================================================
# 3. Stage 1 Alone — Zero-Extra-Byte Discrete E8 Voronoi Lattice Flipping
# =============================================================================


@pytest.mark.parametrize("mode", ("e8_1p6bit", "e8_2bit", "e8_1bit"))
def test_stage1_discrete_voronoi_flipping_alone_cuts_oos_kl_at_zero_bytes(mode: str) -> None:
    """Discrete E8 Voronoi flipping alone must cut held-out OOS KL strongly at 0.0 extra bytes."""
    teacher, x_all = _make_swiglu_benchmark(seed=42, n_samples=256)
    student = compress_model_to_e8(teacher, mode=mode, calibration_inputs=x_all[:64], use_hadamard=True, seed=2026)

    bytes_before = sum(m.base_total_bytes for _, m in discover_e8_layers(student))
    healer = LatticeVoronoiKLHealer(
        stage1_config=VoronoiFlipConfig(grad_mode="exact", num_rounds=2),
        stage2_config=NaturalGradientHealConfig(steps=0),
        oos_config=OOSGateConfig(val_fraction=0.25),
    )
    student, cert = healer.heal(student, x_all, teacher_model=teacher, run_stage1=True, run_stage2=False)
    bytes_after = sum(m.base_total_bytes for _, m in discover_e8_layers(student))

    assert isinstance(cert, KLHealingCertificate)
    assert cert.passed is True
    assert cert.stage1_extra_bytes == 0
    assert bytes_after == bytes_before  # Strictly 0.0 extra storage bytes!
    assert cert.stage2_adapter_bytes == 0
    assert cert.stage1_total_flips > 0
    assert cert.all_valid_e8_points is True
    assert cert.monotonic_oos_verified is True

    # Stage 1 discrete flipping alone slashes held-out OOS KL substantially!
    assert cert.stage1_kl_reduction_pct >= 45.0, f"{mode} Stage 1 KL drop too small: {cert.stage1_kl_reduction_pct}%"
    assert cert.final_val_kl < cert.baseline_val_kl
    assert cert.final_val_top1_agreement >= cert.baseline_val_top1_agreement
    assert cert.final_val_logit_cosine > cert.baseline_val_logit_cosine


# =============================================================================
# 4. Full 3-Stage Healing (Transformer + SwiGLU, `e8_1p6bit` & `e8_2bit`, K-FAC)
# =============================================================================


@pytest.mark.parametrize("mode", ("e8_1p6bit", "e8_2bit"))
def test_full_three_stage_kfac_healing_transformer_e8_1p6bit_and_e8_2bit(mode: str) -> None:
    """Full 3-stage pipeline on a Multi-Head Attention + SwiGLU Transformer breaks Wall #2."""
    teacher, x_seq = _make_transformer_benchmark(seed=77, batch_size=96, seq_len=6)
    student = compress_model_to_e8(teacher, mode=mode, calibration_inputs=x_seq[:24], use_hadamard=True, seed=2026)

    healer = LatticeVoronoiKLHealer(
        stage1_config=VoronoiFlipConfig(grad_mode="exact", num_rounds=2),
        stage2_config=NaturalGradientHealConfig(
            optimizer="kfac",
            rank=4,
            steps=24,
            lr=0.35,
            weight_decay=2e-2,
            eval_every=2,
        ),
        oos_config=OOSGateConfig(val_fraction=0.25),
    )
    student, cert = healer.heal(student, x_seq, teacher_model=teacher)

    # Core empirical proofs: >= 50-85% OOS KL reduction + sharp top-1 & cosine recovery!
    assert cert.passed is True
    assert cert.monotonic_oos_verified is True
    assert cert.stage1_extra_bytes == 0
    assert cert.all_valid_e8_points is True
    assert cert.stage1_kl_reduction_pct >= 50.0, f"{mode} S1 KL drop: {cert.stage1_kl_reduction_pct}%"
    assert cert.total_kl_reduction_pct >= 75.0, f"{mode} total KL drop: {cert.total_kl_reduction_pct}%"
    assert cert.final_val_kl < cert.stage1_val_kl  # Stage 2 K-FAC improves strictly on top of Stage 1!
    assert cert.top1_agreement_gain > 0.05, f"{mode} top1 gain too small: {cert.top1_agreement_gain}"
    assert cert.cosine_gain > 0.03, f"{mode} cosine gain too small: {cert.cosine_gain}"

    # Verify JSON certificate serialization & SHA-256 integrity
    parsed = json.loads(cert.to_json())
    assert parsed["version"] == VERSION
    assert len(cert.certificate_sha256) == 64


def test_stage2_kfac_alone_on_frozen_generic_quantized_weights() -> None:
    """Stage 2 K-FAC must heal frozen non-E8 quantized weights (NVFP4 E2M1) without mutating them."""
    teacher, x_all = _make_swiglu_benchmark(seed=99, n_samples=256)
    # Build a student with genuine NVFP4 E2M1 codebook quantization: {0, +-0.5, +-1, +-1.5, +-2, +-3, +-4, +-6}
    nvfp4_levels = torch.tensor(
        [-6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0],
        dtype=torch.float32,
    )
    student = _MiniSwiGLULM(d_model=64, d_ff=128, vocab_size=32).eval()
    student.load_state_dict(teacher.state_dict())

    frozen_snaps: dict[str, torch.Tensor] = {}
    for name, mod in list(student.named_modules()):
        if isinstance(mod, nn.Linear):
            w = mod.weight.detach()
            sc = w.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6) / 6.0
            wn = w / sc
            idx = (wn.unsqueeze(-1) - nvfp4_levels).abs().argmin(dim=-1)
            wq = nvfp4_levels[idx] * sc
            q_layer = E8QuantizedLinear(base_weight=wq, bias=mod.bias)
            frozen_snaps[name] = wq.clone()
            parts = name.split(".")
            parent = student
            for p in parts[:-1]:
                parent = getattr(parent, p)
            setattr(parent, parts[-1], q_layer)

    healer = LatticeVoronoiKLHealer(
        stage2_config=NaturalGradientHealConfig(
            optimizer="kfac",
            rank=4,
            steps=30,
            lr=0.45,
            kfac_damping=0.02,
            weight_decay=5e-3,
        ),
        oos_config=OOSGateConfig(val_fraction=0.25),
    )
    student, cert = healer.heal(student, x_all, teacher_model=teacher, run_stage1=False, run_stage2=True)

    assert cert.passed is True
    assert cert.total_kl_reduction_pct >= 50.0, f"Frozen NVFP4 K-FAC drop: {cert.total_kl_reduction_pct}%"
    assert cert.final_val_logit_cosine > cert.baseline_val_logit_cosine
    # Verify frozen base weights were NEVER modified
    for name, layer in discover_e8_layers(student):
        assert torch.equal(layer.weight_deq, frozen_snaps[name])


# =============================================================================
# 5. Zeroth-Order MeZO / SPSA Mode (Monotonic KL Reduction, Zero Autograd)
# =============================================================================


def test_mezo_zeroth_order_monotonic_kl_reduction_zero_autograd() -> None:
    """MeZO zeroth-order mode must achieve monotonic KL reduction with zero autograd graph."""
    teacher, x_all = _make_swiglu_benchmark(seed=42, n_samples=256)
    student = compress_model_to_e8(teacher, mode="e8_1p6bit", calibration_inputs=x_all[:64], use_hadamard=True, seed=2026)

    healer = LatticeVoronoiKLHealer(
        stage1_config=VoronoiFlipConfig(grad_mode="mezo", num_rounds=1, mezo_probes=48),
        stage2_config=NaturalGradientHealConfig(
            optimizer="mezo",
            rank=4,
            steps=60,
            mezo_probes_per_step=8,
            mezo_layerwise=True,
            eval_every=5,
        ),
        oos_config=OOSGateConfig(val_fraction=0.25),
    )
    student, cert = healer.heal(student, x_all, teacher_model=teacher)

    assert cert.passed is True
    assert cert.zero_autograd_stage1_verified is True
    assert cert.zero_autograd_stage2_verified is True
    assert cert.stage2_summary is not None
    assert cert.stage2_summary.monotonic_train_kl is True
    # Explicitly verify train_kl_history is strictly non-increasing at every single step
    hist = cert.stage2_summary.train_kl_history
    assert len(hist) == 61
    assert all(hist[i + 1] <= hist[i] + 1e-12 for i in range(len(hist) - 1))
    assert hist[-1] < hist[0]

    # Verify zero autograd grads on every student parameter
    for p in student.parameters():
        assert p.grad is None

    # Verify meaningful held-out OOS improvement under pure zero-autograd MeZO!
    assert cert.stage1_extra_bytes == 0
    assert cert.stage1_kl_reduction_pct >= 40.0
    assert cert.total_kl_reduction_pct >= 50.0
    assert cert.final_val_kl < cert.stage1_val_kl
    assert cert.final_val_top1_agreement >= cert.baseline_val_top1_agreement
    assert cert.final_val_logit_cosine > cert.baseline_val_logit_cosine


def test_mezo_stage2_alone_monotonic_and_zero_autograd() -> None:
    """Stage 2 MeZO alone must monotonically lower train KL and cut OOS KL with zero autograd."""
    teacher, x_seq = _make_transformer_benchmark(seed=77, batch_size=96, seq_len=6)
    student = compress_model_to_e8(teacher, mode="e8_1p6bit", calibration_inputs=x_seq[:24], seed=2026)

    healer = LatticeVoronoiKLHealer(
        stage2_config=NaturalGradientHealConfig(
            optimizer="mezo",
            rank=4,
            steps=40,
            mezo_probes_per_step=8,
            eval_every=5,
        ),
        oos_config=OOSGateConfig(val_fraction=0.25),
    )
    student, cert = healer.heal(student, x_seq, teacher_model=teacher, run_stage1=False, run_stage2=True)

    assert cert.passed is True
    assert cert.zero_autograd_stage2_verified is True
    assert cert.stage2_summary is not None
    assert cert.stage2_summary.monotonic_train_kl is True
    assert cert.total_kl_reduction_pct >= 15.0
    for p in student.parameters():
        assert p.grad is None


# =============================================================================
# 6. Stage 3 Fail-Closed Rollback & Input Validation Guards
# =============================================================================


def test_fail_closed_rollback_on_poisoned_train_and_adversarial_val() -> None:
    """Overfitting on poisoned/adversarial splits must trigger atomic rollback with zero OOS harm."""
    teacher, x_all = _make_swiglu_benchmark(seed=55, n_samples=160)
    x_tr, x_va = x_all[:120], x_all[120:]
    with torch.no_grad():
        t_tr_clean = teacher(x_tr)
        t_va_clean = teacher(x_va)

    # Control A: Poisoned calibration training logits (negated) vs clean held-out validation!
    # Every Stage 1 & Stage 2 update that fits poisoned train hurts clean val -> 100% atomic rollback!
    student_a = compress_model_to_e8(teacher, mode="e8_1p6bit", calibration_inputs=x_tr[:64], seed=2026)
    with torch.no_grad():
        logits_before_a = student_a(x_va).clone()

    healer_a = LatticeVoronoiKLHealer(
        stage1_config=VoronoiFlipConfig(grad_mode="exact", num_rounds=1),
        stage2_config=NaturalGradientHealConfig(optimizer="kfac", rank=4, steps=10, eval_every=2),
        oos_config=OOSGateConfig(val_fraction=0.25),
    )
    student_a, cert_a = healer_a.heal(
        student_a,
        x_tr,
        teacher_logits=-t_tr_clean,
        val_inputs=x_va,
        val_teacher_logits=t_va_clean,
    )
    with torch.no_grad():
        logits_after_a = student_a(x_va)

    assert cert_a.passed is False
    assert cert_a.accepted_steps == 0
    assert cert_a.rolled_back_steps > 0
    assert cert_a.final_val_kl == cert_a.baseline_val_kl
    assert cert_a.stage2_adapter_bytes == 0
    assert float((logits_before_a - logits_after_a).abs().max().item()) == 0.0  # Bit-exact rollback!

    # Control B: Adversarial/noisy validation targets (random Gaussian noise logits)!
    # Gate rolls back overfitting steps, never degrades OOS KL, and fails closed on reduction gate.
    gen = torch.Generator(device="cpu").manual_seed(999)
    t_va_noisy = torch.randn(t_va_clean.shape, generator=gen) * 4.0
    student_b = compress_model_to_e8(teacher, mode="e8_1p6bit", calibration_inputs=x_tr[:64], seed=2026)

    healer_b = LatticeVoronoiKLHealer(
        stage1_config=VoronoiFlipConfig(grad_mode="exact", num_rounds=1),
        stage2_config=NaturalGradientHealConfig(optimizer="kfac", rank=4, steps=10, eval_every=2),
        oos_config=OOSGateConfig(val_fraction=0.25, required_kl_reduction_pct=10.0),
    )
    student_b, cert_b = healer_b.heal(
        student_b,
        x_tr,
        teacher_logits=t_tr_clean,
        val_inputs=x_va,
        val_teacher_logits=t_va_noisy,
    )
    assert cert_b.passed is False
    assert cert_b.rolled_back_steps > 0
    assert cert_b.final_val_kl <= cert_b.baseline_val_kl + 1e-9
    assert cert_b.monotonic_oos_verified is True


def test_fail_closed_input_validation_errors() -> None:
    """Invalid configs, NaN/Inf tensors, tiny splits, and unquantized models must raise ValueError."""
    with pytest.raises(ValueError):
        VoronoiFlipConfig(grad_mode="invalid").validate()
    with pytest.raises(ValueError):
        NaturalGradientHealConfig(optimizer="sgd").validate()
    with pytest.raises(ValueError):
        OOSGateConfig(val_fraction=0.95).validate()
    with pytest.raises(ValueError):
        split_train_val_indices(4, val_fraction=0.25, min_val_samples=4)

    teacher, x_all = _make_swiglu_benchmark(seed=11, n_samples=32)
    student = compress_model_to_e8(teacher, mode="e8_1p6bit", seed=2026)
    healer = LatticeVoronoiKLHealer()

    x_nan = x_all.clone()
    x_nan[0, 0] = float("nan")
    with pytest.raises(ValueError, match="NaN|Inf"):
        healer.heal(student, x_nan, teacher_model=teacher)

    # Unquantized plain nn.Module must fail cleanly
    with pytest.raises(ValueError, match="no E8QuantizedLinear"):
        healer.heal(teacher, x_all, teacher_model=teacher)
