"""Tests for SIGILTorch (`qwen_learning/sigil_torch.py`): zero-PyTorch autograd + nn + optim.

CPU (always): static zero-torch/LF hygiene, fresh-subprocess `"torch" not in sys.modules`,
finite-difference gradient checks (<= 1e-4) for Linear / RMSNorm / SwiGLU / softmax /
cross_entropy / a 2-layer GQA+RoPE TransformerBlock stack, AdamW semantics, a tiny language
modelling run (> 80% loss drop) and a `.safetensors` save/reload roundtrip.

Live GPU (only when a CUDA device is visible, e.g. DGX Spark GB10 `sm_121a`): fused SIGIL
`.cubin` kernels compiled with `0 B` spill, GPU/CPU parity, Tier-2 UVA zero-overcommit FP8
weights, GPU AdamW and a GPU-fused training run.
"""
from __future__ import annotations

import ast
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

import qwen_learning.sigil_torch as st
from qwen_learning.sigil_lang_runtime import (
    ARCH_DGX_SPARK,
    ARCH_RTX5090,
    SigilWarpSafetyError,
    discover_ptxas,
    is_cuda_visible_enabled,
    verify_ptx_warp_safety,
)
from qwen_learning.sigil_torch import F, nn, optim

REPO = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO / "qwen_learning" / "sigil_torch.py"
HAS_PTXAS = discover_ptxas() is not None
CUDA_VISIBLE = is_cuda_visible_enabled()
GRAD_TOL = 1e-4


def _live_backend() -> st.SigilTorchBackend:
    if not CUDA_VISIBLE:
        pytest.skip("CUDA hidden (SIGIL_FORCE_CPU / CUDA_VISIBLE_DEVICES)")
    be = st.get_backend()
    if not be.gpu:
        pytest.skip("No live CUDA device for SIGIL runtime")
    return be


def _f64(*shape: int, requires_grad: bool = True, scale: float = 1.0) -> st.STensor:
    return st.STensor(st._rng().standard_normal(shape) * scale, requires_grad=requires_grad, dtype="float64")


class TinyLM(nn.Module):
    def __init__(self, vocab: int, d: int, layers: int, *, n_heads: int = 4, n_kv: int = 2) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab, d, std=0.5)
        self.blocks = nn.ModuleList([nn.TransformerBlock(d, n_heads, n_kv, 2 * d) for _ in range(layers)])
        self.norm = nn.RMSNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)

    def forward(self, idx: object) -> st.STensor:
        h = self.emb(idx)
        for blk in self.blocks:
            h = blk(h)
        return self.head(self.norm(h))


def _lm_batch(rng: np.random.Generator, vocab: int, t: int, b: int) -> np.ndarray:
    # Arithmetic progressions mod V with a per-sequence step in {1, 2, 3}: predicting the next
    # token requires attending to the previous tokens to infer the step.
    start = rng.integers(0, vocab, size=(b, 1))
    step = rng.integers(1, 4, size=(b, 1))
    return (start + step * np.arange(t + 1)[None, :]) % vocab


# =============================================================================
# 1. Hygiene: zero torch, lazy NumPy, strict LF, no new env vars
# =============================================================================
def test_static_zero_torch_lazy_numpy_and_lf_hygiene() -> None:
    for path in (MODULE_PATH, Path(__file__)):
        raw = path.read_bytes()
        assert raw.count(b"\r") == 0, f"{path.name} must be strict LF"
        assert raw.endswith(b"\n")
    src = MODULE_PATH.read_text(encoding="utf-8")
    assert ("HELIX" + "_") not in src
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] != "torch"
        if isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] != "torch"
    for node in tree.body:  # top-level imports: stdlib + sibling SIGIL runtime only
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in {"numpy", "torch", "triton", "cupy"}
        if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            assert node.module.split(".")[0] not in {"numpy", "torch", "triton", "cupy"}


def test_fresh_subprocess_never_imports_torch(tmp_path: Path) -> None:
    script = f"""
import sys
import qwen_learning
numpy_preloaded = "numpy" in sys.modules  # the package __init__ may load it; sigil_torch must not
import qwen_learning.sigil_torch as st
assert "torch" not in sys.modules
assert ("numpy" in sys.modules) == numpy_preloaded, "NumPy must be imported lazily"
from qwen_learning.sigil_torch import nn, F, optim
st.manual_seed(0)
m = nn.Sequential(nn.TransformerBlock(16, 4, 2, 32), nn.RMSNorm(16), nn.Linear(16, 8, fp8=False))
opt = optim.AdamW(m.parameters(), lr=1e-2, max_grad_norm=1.0)
import numpy as np
x = st.randn(2, 6, 16)
loss = F.cross_entropy(m(x), np.arange(12).reshape(2, 6) % 8)
loss.backward(); opt.step()
st.save_safetensors(m, r"{tmp_path / 'm.safetensors'}")
m.load_state_dict(st.load_safetensors(r"{tmp_path / 'm.safetensors'}", tier="uva"))
fp8 = nn.Linear(16, 8, fp8=True, weight_tier="uva")
fp8(x).sum().backward()
assert "torch" not in sys.modules, "PyTorch must NEVER be imported"
print("ZERO_TORCH_OK", float(loss.item()))
"""
    proc = subprocess.run(
        [sys.executable, "-c", script], cwd=str(REPO), capture_output=True, text=True, timeout=180, env=dict(os.environ)
    )
    assert proc.returncode == 0, proc.stderr[-4000:]
    assert "ZERO_TORCH_OK" in proc.stdout


def test_in_process_torch_absent() -> None:
    assert "torch" not in sys.modules
    assert st.get_backend().telemetry()["torch_loaded"] is False


# =============================================================================
# 2. Autograd engine semantics
# =============================================================================
def test_autograd_accumulation_broadcast_no_grad_detach() -> None:
    a = st.tensor([[1.0, 2.0, 3.0]], requires_grad=True)
    b = st.tensor([[1.0], [2.0]], requires_grad=True)
    y = (a * b + a / b - b).sum()
    y.backward()
    np.testing.assert_allclose(a.grad.data, [[3.0 + 1.5, 4.5, 4.5]], rtol=1e-6)
    np.testing.assert_allclose(b.grad.data, [[6.0 - 6.0 - 3.0], [6.0 - 1.5 - 3.0]], rtol=1e-6)

    # accumulation across two backward passes, then zero_grad
    (a * 2.0).sum().backward()
    np.testing.assert_allclose(a.grad.data, [[6.5, 6.5, 6.5]], rtol=1e-6)
    a.zero_grad()
    assert a.grad is None

    with st.no_grad():
        z = a * 3.0
    assert not z.requires_grad and z.is_leaf
    assert st.is_grad_enabled()

    d = (a * 3.0).detach()
    assert not d.requires_grad and d.is_leaf

    @st.no_grad()
    def f(t: st.STensor) -> st.STensor:
        return t * t

    assert not f(a).requires_grad

    with pytest.raises(RuntimeError):
        (a * 1.0).backward()  # non-scalar without gradient
    with pytest.raises(RuntimeError):
        st.tensor([1.0]).backward()


def test_backward_diamond_graph_and_retain_graph() -> None:
    x = st.tensor(1.5, requires_grad=True, dtype="float64")
    h = x * x
    y = h * h + h  # x^4 + x^2
    y.backward(retain_graph=True)
    assert math.isclose(x.grad.item(), 4 * 1.5**3 + 2 * 1.5, rel_tol=1e-12)
    y.backward()
    assert math.isclose(x.grad.item(), 2 * (4 * 1.5**3 + 2 * 1.5), rel_tol=1e-12)
    assert x.shape == () and y.shape == ()


def test_shape_ops_forward_values() -> None:
    x = st.tensor(np.arange(24, dtype=np.float32).reshape(2, 3, 4))
    assert x.transpose(0, 2).shape == (4, 3, 2)
    assert x.permute(2, 0, 1).shape == (4, 2, 3)
    assert x.reshape(6, 4).shape == (6, 4)
    np.testing.assert_array_equal(x.slice(2, 1, 3).data, x.data[:, :, 1:3])
    np.testing.assert_array_equal(x[0, 1].data, x.data[0, 1])
    np.testing.assert_array_equal(st.cat([x, x], 1).data, np.concatenate([x.data, x.data], 1))
    np.testing.assert_array_equal(st.stack([x, x], 0).data, np.stack([x.data, x.data], 0))
    assert x.mean().item() == pytest.approx(11.5)
    np.testing.assert_allclose(x.sum(dim=(0, 2)).data, x.data.sum(axis=(0, 2)))


# =============================================================================
# 3. Finite-difference gradient checks (<= 1e-4)
# =============================================================================
def test_gradcheck_linear() -> None:
    st.manual_seed(1)
    lin = nn.Linear(7, 5).double()
    x = _f64(2, 3, 7)
    w = _f64(2, 3, 5, requires_grad=False)
    err = st.gradcheck(lambda x, *_: (lin(x) * w).sum(), [x, lin.weight, lin.bias])
    assert err <= GRAD_TOL


def test_gradcheck_rmsnorm() -> None:
    st.manual_seed(2)
    norm = nn.RMSNorm(9).double()
    norm.weight.data = norm.weight.data + 0.3 * st._rng().standard_normal(9)
    x = _f64(4, 9)
    w = _f64(4, 9, requires_grad=False)
    assert st.gradcheck(lambda x, *_: (norm(x) * w).sum(), [x, norm.weight]) <= GRAD_TOL
    assert st.gradcheck(lambda x: (F.rmsnorm(x, None, 1e-5) * w).sum(), [x]) <= GRAD_TOL


def test_gradcheck_swiglu() -> None:
    st.manual_seed(3)
    mlp = nn.SwiGLU(6, 10).double()
    x = _f64(3, 6)
    w = _f64(3, 6, requires_grad=False)
    assert st.gradcheck(lambda x, *_: (mlp(x) * w).sum(), [x, *mlp.parameters()]) <= GRAD_TOL
    g, u = _f64(4, 5), _f64(4, 5)
    wg = _f64(4, 5, requires_grad=False)
    assert st.gradcheck(lambda g, u: (F.swiglu(g, u) * wg).sum(), [g, u]) <= GRAD_TOL


def test_gradcheck_softmax_log_softmax_layer_norm() -> None:
    st.manual_seed(4)
    x = _f64(3, 8, scale=2.0)
    w = _f64(3, 8, requires_grad=False)
    assert st.gradcheck(lambda x: (F.softmax(x, -1) * w).sum(), [x]) <= GRAD_TOL
    assert st.gradcheck(lambda x: (F.softmax(x, 0) * w).sum(), [x]) <= GRAD_TOL
    assert st.gradcheck(lambda x: (F.log_softmax(x, -1) * w).sum(), [x]) <= GRAD_TOL
    ln = nn.LayerNorm(8).double()
    ln.weight.data = ln.weight.data + 0.2 * st._rng().standard_normal(8)
    assert st.gradcheck(lambda x, *_: (ln(x) * w).sum(), [x, ln.weight, ln.bias]) <= GRAD_TOL


def test_gradcheck_cross_entropy_and_mse() -> None:
    st.manual_seed(5)
    logits = _f64(2, 4, 7, scale=2.0)
    tgt = np.array([[1, 6, 0, -100], [3, 3, 2, 5]])
    assert st.gradcheck(lambda z: F.cross_entropy(z, tgt), [logits]) <= GRAD_TOL
    assert st.gradcheck(lambda z: F.cross_entropy(z, tgt, label_smoothing=0.1, reduction="sum"), [logits]) <= GRAD_TOL
    wr = _f64(2, 4, requires_grad=False)
    assert st.gradcheck(lambda z: (F.cross_entropy(z, tgt, reduction="none") * wr).sum(), [logits]) <= GRAD_TOL
    y = _f64(2, 4, 7, requires_grad=False)
    assert st.gradcheck(lambda z: F.mse_loss(z, y), [logits]) <= GRAD_TOL
    # value check against a direct NumPy computation
    z = logits.data.reshape(-1, 7)
    t = tgt.reshape(-1)
    lse = np.log(np.exp(z - z.max(1, keepdims=True)).sum(1)) + z.max(1)
    keep = t != -100
    ref = np.mean((lse - z[np.arange(8), np.where(keep, t, 0)])[keep])
    assert F.cross_entropy(logits, tgt).item() == pytest.approx(ref, rel=1e-12)


def test_gradcheck_elementwise_and_shape_ops() -> None:
    st.manual_seed(6)
    x = _f64(3, 4)
    y = _f64(4, 2)
    v = _f64(4)

    def f(x: st.STensor, y: st.STensor, v: st.STensor) -> st.STensor:
        a = ((x.exp() + 1.0).log().sqrt() * x.gelu() + x.sigmoid() * x.relu() + x.silu() ** 2 - x.tanh() / (x * x + 1.0))
        b = (a @ y).sum() + (x @ v).sum() + (v @ v) + (v @ y).sum()
        c = st.cat([x, x * 2.0], 1)[:, 1:6].sum() + st.stack([x, x], 0).permute(2, 0, 1)[1].sum()
        d = x.transpose(0, 1).reshape(2, 6).max(dim=1).sum() + x.mean(dim=0).sum()
        e = x.pow(3).sum() + (2.0 - x / 3.0).sum() + st.repeat_interleave(x, 2, 0)[1:4].sum()
        return a.mean() + b + c + d + e

    assert st.gradcheck(f, [x, y, v]) <= GRAD_TOL


def test_gradcheck_embedding_rope_fp8_linear() -> None:
    st.manual_seed(7)
    emb = nn.Embedding(10, 6).double()
    idx = np.array([[1, 3, 3], [9, 0, 1]])
    w = _f64(2, 3, 6, requires_grad=False)
    assert st.gradcheck(lambda *_: (emb(idx) * w).sum(), [emb.weight]) <= GRAD_TOL

    cos, sin = st.rope_cos_sin(3, 6, dtype="float64")
    x = _f64(2, 3, 6)
    assert st.gradcheck(lambda x: (st.apply_rope(x, cos, sin) * w).sum(), [x]) <= GRAD_TOL

    lin = nn.Linear(6, 4, fp8=True)
    lin.bias.data = lin.bias.data.astype(np.float64)
    wo = _f64(2, 3, 4, requires_grad=False)
    assert st.gradcheck(lambda x, b: (lin(x) * wo).sum(), [x, lin.bias]) <= GRAD_TOL


def test_gradcheck_gqa_rope_causal_attention() -> None:
    st.manual_seed(8)
    mha = nn.MultiHeadAttention(16, 4, 2).double()
    x = _f64(2, 5, 16)
    w = _f64(2, 5, 16, requires_grad=False)
    err = st.gradcheck(lambda x, *_: (mha(x) * w).sum(), [x, *mha.parameters()], max_checks_per_input=12)
    assert err <= GRAD_TOL


def test_gradcheck_two_layer_transformer_block() -> None:
    st.manual_seed(9)
    model = nn.Sequential(nn.TransformerBlock(16, 4, 2, 32), nn.TransformerBlock(16, 4, 2, 32)).double()
    x = _f64(2, 5, 16)
    w = _f64(2, 5, 16, requires_grad=False)
    params = list(model.parameters())
    assert len(params) == 2 * (2 + 4 + 3)
    err = st.gradcheck(lambda x, *_: (model(x) * w).sum(), [x, *params], max_checks_per_input=8)
    assert err <= GRAD_TOL
    # full (every coordinate) check on the input as well
    assert st.gradcheck(lambda x: (model(x) * w).sum(), [x]) <= GRAD_TOL


# =============================================================================
# 4. Attention correctness (causality, GQA, RoPE)
# =============================================================================
def test_causal_mask_blocks_future_tokens() -> None:
    st.manual_seed(10)
    blk = nn.TransformerBlock(16, 4, 2, 32)
    x = st.randn(1, 6, 16)
    y1 = blk(x).data
    x2 = x.data.copy()
    x2[:, 4:] += 5.0
    y2 = blk(st.tensor(x2)).data
    np.testing.assert_allclose(y1[:, :4], y2[:, :4], atol=1e-5)
    assert np.max(np.abs(y1[:, 4:] - y2[:, 4:])) > 1e-3


def test_gqa_sdpa_matches_explicit_head_repeat() -> None:
    st.manual_seed(11)
    q, k, v = st.randn(2, 4, 5, 8), st.randn(2, 2, 5, 8), st.randn(2, 2, 5, 8)
    out = F.scaled_dot_product_attention(q, k, v, is_causal=True).data
    kr = np.repeat(k.data, 2, axis=1)
    vr = np.repeat(v.data, 2, axis=1)
    s = q.data @ kr.transpose(0, 1, 3, 2) / math.sqrt(8)
    s = np.where(np.triu(np.ones((5, 5), bool), 1), -np.inf, s)
    p = np.exp(s - s.max(-1, keepdims=True))
    p /= p.sum(-1, keepdims=True)
    np.testing.assert_allclose(out, p @ vr, rtol=1e-5, atol=1e-6)


def test_rope_is_relative_position_rotation() -> None:
    cos, sin = st.rope_cos_sin(16, 8, dtype="float64")
    rng = np.random.default_rng(0)
    q, k = rng.standard_normal(8), rng.standard_normal(8)
    qs = st.apply_rope(st.tensor(np.tile(q, (16, 1)), dtype="float64"), cos, sin).data
    ks = st.apply_rope(st.tensor(np.tile(k, (16, 1)), dtype="float64"), cos, sin).data
    np.testing.assert_allclose(np.linalg.norm(qs, axis=1), np.linalg.norm(q), rtol=1e-12)
    assert qs[5] @ ks[2] == pytest.approx(qs[10] @ ks[7], rel=1e-10)


# =============================================================================
# 5. Module API, tiers, FP8
# =============================================================================
def test_module_api_state_dict_and_tiers() -> None:
    st.manual_seed(12)
    model = TinyLM(12, 16, 2)
    names = [n for n, _ in model.named_parameters()]
    assert names[0] == "emb.weight" and names[1] == "blocks.0.attn_norm.weight"
    assert names[-1] == "head.weight" and len(names) == len(set(names))
    assert model.num_parameters() == sum(p.numel() for p in model.parameters())
    sd = model.state_dict()
    assert set(sd) == set(names)
    other = TinyLM(12, 16, 2)
    other.load_state_dict(sd)
    idx = np.arange(10).reshape(2, 5) % 12
    np.testing.assert_array_equal(model(idx).data, other(idx).data)
    with pytest.raises(KeyError):
        other.load_state_dict({k: v for k, v in sd.items() if k != "head.weight"})
    bad = dict(sd)
    bad["head.weight"] = st.zeros(3, 3)
    with pytest.raises(ValueError):
        other.load_state_dict(bad)

    model.eval()
    assert not model.blocks[0].training
    model.train()
    assert all(m.training for m in model.modules())

    ref = model(idx).data
    model.to("uva")
    assert all(p.tier == "uva" for p in model.parameters())
    assert all(p.physical_tier in {"cpu", "uva"} for p in model.parameters())
    np.testing.assert_allclose(model(idx).data, ref, rtol=1e-5, atol=1e-6)
    model.to("vram")
    assert all(p.tier == "vram" for p in model.parameters())
    np.testing.assert_allclose(model(idx).data, ref, rtol=1e-5, atol=1e-6)
    model.to("cpu")
    assert all(p.tier == "cpu" and p.physical_tier == "cpu" for p in model.parameters())
    with pytest.raises(ValueError):
        model.to("hbm9")
    assert "TransformerBlock" in repr(model)


def test_tensor_to_tier_is_differentiable() -> None:
    a = st.tensor([1.0, -2.0, 3.0], requires_grad=True)
    b = a.to("uva")
    assert b.tier == "uva" and b.requires_grad
    (b * b).sum().backward()
    np.testing.assert_allclose(a.grad.data, [2.0, -4.0, 6.0])


def test_fp8_linear_uva_weights() -> None:
    st.manual_seed(13)
    dense = nn.Linear(64, 48)
    w_fp32 = dense.weight.data.copy()
    dense.quantize_fp8_(tier="uva")
    assert dense.fp8 and "weight" not in dict(dense.named_parameters())
    assert dense.weight_fp8.dtype == np.uint8 and dense.weight_fp8.tier == "uva"
    rel = np.abs(dense.dequantized_weight() - w_fp32).max() / np.abs(w_fp32).max()
    assert rel < 0.07  # E4M3 has a 3-bit mantissa
    x = st.randn(5, 64)
    y = dense(x)
    np.testing.assert_allclose(y.data, x.data @ dense.dequantized_weight().T + dense.bias.data, rtol=1e-5, atol=1e-5)
    assert set(dense.state_dict()) == {"bias", "weight_fp8", "weight_scale"}


# =============================================================================
# 6. Optimizer semantics
# =============================================================================
def _adamw_reference(p: np.ndarray, grads: list[np.ndarray], lr: float, b1: float, b2: float, eps: float, wd: float) -> np.ndarray:
    m = np.zeros_like(p)
    v = np.zeros_like(p)
    for t, g in enumerate(grads, start=1):
        p = p * (1 - lr * wd)
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        p = p - (lr / (1 - b1**t)) * m / (np.sqrt(v) / math.sqrt(1 - b2**t) + eps)
    return p


def test_adamw_matches_reference_and_decoupled_decay() -> None:
    rng = np.random.default_rng(3)
    p0 = rng.standard_normal((4, 3))
    grads = [rng.standard_normal((4, 3)) for _ in range(5)]
    p = nn.Parameter(p0.copy(), dtype="float64")
    opt = optim.AdamW([p], lr=0.05, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1)
    for g in grads:
        p.grad = st.tensor(g, dtype="float64")
        opt.step()
    np.testing.assert_allclose(p.data, _adamw_reference(p0, grads, 0.05, 0.9, 0.95, 1e-8, 0.1), rtol=1e-12, atol=1e-12)

    # zero gradient -> pure decoupled decay
    q = nn.Parameter(np.full(3, 2.0), dtype="float64")
    o2 = optim.AdamW([q], lr=0.1, weight_decay=0.5)
    q.grad = st.zeros(3, dtype="float64")
    o2.step()
    np.testing.assert_allclose(q.data, 2.0 * (1 - 0.05))


def test_adamw_global_norm_clipping() -> None:
    p = nn.Parameter(np.zeros(4), dtype="float64")
    big = np.array([30.0, 40.0, 0.0, 0.0])
    p.grad = st.tensor(big, dtype="float64")
    opt = optim.AdamW([p], lr=0.1, weight_decay=0.0, max_grad_norm=1.0)
    opt.step()
    assert opt.last_grad_norm == pytest.approx(50.0)
    clipped = big * (1.0 / (50.0 + 1e-6))
    np.testing.assert_allclose(p.data, _adamw_reference(np.zeros(4), [clipped], 0.1, 0.9, 0.999, 1e-8, 0.0), atol=1e-12)
    q = nn.Parameter(np.zeros(2), dtype="float64")
    q.grad = st.tensor([3.0, 4.0], dtype="float64")
    assert nn.utils.clip_grad_norm_([q], 1.0) == pytest.approx(5.0)
    assert float(np.linalg.norm(q.grad.data)) == pytest.approx(1.0, rel=1e-5)


# =============================================================================
# 7. End-to-end training + safetensors roundtrip
# =============================================================================
def test_tiny_language_model_training_and_safetensors_roundtrip(tmp_path: Path) -> None:
    st.manual_seed(14)
    rng = np.random.default_rng(14)
    vocab, t, b = 16, 12, 16
    model = TinyLM(vocab, 32, 2)
    opt = optim.AdamW(model.parameters(), lr=1e-2, weight_decay=0.01, max_grad_norm=1.0)
    losses = []
    for _ in range(160):
        seq = _lm_batch(rng, vocab, t, b)
        loss = F.cross_entropy(model(seq[:, :-1]), seq[:, 1:])
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    first, last = losses[0], float(np.mean(losses[-10:]))
    assert first > 2.0
    assert last < 0.2 * first, f"loss only dropped {first:.3f} -> {last:.3f}"
    assert "torch" not in sys.modules

    path = tmp_path / "tiny_lm.safetensors"
    nbytes = st.save_safetensors(model, path)
    assert nbytes == path.stat().st_size and nbytes > 8
    header_len = int.from_bytes(path.read_bytes()[:8], "little")
    header = json.loads(path.read_bytes()[8 : 8 + header_len])
    assert set(header) == set(model.state_dict())

    seq = _lm_batch(rng, vocab, t, 4)
    ref = model(seq[:, :-1]).data
    st.manual_seed(999)
    fresh = TinyLM(vocab, 32, 2)
    assert not np.allclose(fresh(seq[:, :-1]).data, ref)
    for tier in ("cpu", "uva"):
        loaded = st.load_safetensors(path, tier=tier)
        assert all(v.tier == tier for v in loaded.values())
        fresh.load_state_dict(loaded)
        np.testing.assert_array_equal(fresh(seq[:, :-1]).data, ref)
    fresh_loss = F.cross_entropy(fresh(seq[:, :-1]), seq[:, 1:]).item()
    assert fresh_loss < 0.2 * first


# =============================================================================
# 8. SIGIL kernels: signatures, PTX warp safety, 0 B spill compile
# =============================================================================
def test_sigil_signatures_and_ptx_warp_safety() -> None:
    info = st.sigil_torch_program_info()
    assert set(info) == {"sgl_torch_rmsnorm", "sgl_torch_swiglu", "sgl_torch_adamw_step", "sgl_torch_fp8_linear"}
    assert info["sgl_torch_fp8_linear"]["chain"] == "@>~8>*m>+"
    assert info["sgl_torch_swiglu"]["chain"] == "@>s*"
    for arch in (ARCH_RTX5090, ARCH_DGX_SPARK):
        ptx = st.emit_sigil_torch_ptx(arch)
        for name, src in ptx.items():
            assert f".target {arch}" in src and f".visible .entry {name}(" in src
            assert ".local" not in src
        assert ".version 8.8" in ptx["sgl_torch_rmsnorm"] if arch == ARCH_DGX_SPARK else ".version 8.7" in ptx["sgl_torch_rmsnorm"]
        assert "ld.global.cs" in ptx["sgl_torch_fp8_linear"] if arch == ARCH_DGX_SPARK else "ld.global.ca" in ptx["sgl_torch_fp8_linear"]
    # negative mutation: a sub-warp tid branch skipping the full-warp butterfly must be rejected
    bad = st.emit_ptx_sgl_torch_rmsnorm(ARCH_DGX_SPARK).replace(
        "L_SQ_DONE:\n", "L_SQ_DONE:\n    setp.lt.u32 %p2, %r4, 16;\n    @%p2 bra L_EXIT;\n", 1
    )
    with pytest.raises(SigilWarpSafetyError):
        verify_ptx_warp_safety(bad, kernel_name="mutant")


@pytest.mark.skipif(not HAS_PTXAS, reason="ptxas not available")
def test_ptxas_zero_spill_dual_arch_compile() -> None:
    for arch in (ARCH_RTX5090, ARCH_DGX_SPARK):
        cubins, stats = st.compile_sigil_torch_kernels(arch)
        assert set(cubins) == set(st.SIGIL_TORCH_SOURCES)
        for name, s in stats.items():
            assert cubins[name][:4] == b"\x7fELF"
            assert s.zero_spill and s.spill_stores_bytes == 0 and s.spill_loads_bytes == 0, (arch, name, s)
            assert s.stack_frame_bytes == 0 and 0 < s.registers <= 64, (arch, name, s)


def test_cpu_backend_fallback_is_exact_mirror() -> None:
    be = st.get_backend()
    st.manual_seed(15)
    x = st.randn(6, 32)
    w = nn.Parameter(np.ones(32, dtype=np.float32) * 1.5)
    with st.gpu_fusion(False):
        ref = F.rmsnorm(x, w).data
    np.testing.assert_allclose(ref, x.data / np.sqrt((x.data**2).mean(-1, keepdims=True) + 1e-6) * 1.5, rtol=1e-6)
    if not be.gpu:
        with st.gpu_fusion(True):
            np.testing.assert_array_equal(F.rmsnorm(x, w).data, ref)
        assert sum(be.launches.values()) == 0


# =============================================================================
# 9. Live Blackwell GPU (DGX Spark GB10 sm_121a / RTX 5090 sm_120a)
# =============================================================================
@pytest.mark.skipif(not CUDA_VISIBLE, reason="Requires live CUDA GPU")
def test_live_gpu_kernels_zero_spill_and_parity() -> None:
    be = _live_backend()
    stats = be.ensure_kernels()
    assert be.arch in (ARCH_RTX5090, ARCH_DGX_SPARK)
    assert set(stats) == set(st.SIGIL_TORCH_SOURCES)
    assert all(s.zero_spill and s.arch == be.arch for s in stats.values())

    st.manual_seed(16)
    x = st.randn(37, 384)
    w = nn.Parameter(1.0 + 0.1 * st.randn(384).data)
    ref = F.rmsnorm(x, w).data
    before = dict(be.launches)
    with st.gpu_fusion():
        out = F.rmsnorm(x, w)
    np.testing.assert_allclose(out.data, ref, rtol=2e-5, atol=2e-6)
    assert be.launches["sgl_torch_rmsnorm"] == before["sgl_torch_rmsnorm"] + 1

    g, u = st.randn(5, 1000) * 4.0, st.randn(5, 1000)
    ref_s = F.swiglu(g, u).data
    with st.gpu_fusion():
        out_s = F.swiglu(g, u)
    np.testing.assert_allclose(out_s.data, ref_s, rtol=2e-5, atol=2e-6)
    assert be.launches["sgl_torch_swiglu"] == before["sgl_torch_swiglu"] + 1

    # vram-tier weight dispatches automatically (no forced fusion) and gradients still flow
    norm = nn.RMSNorm(384)
    norm.weight.data = w.data.copy()
    norm.to("vram")
    xg = st.STensor(x.data, requires_grad=True)
    y = norm(xg)
    np.testing.assert_allclose(y.data, ref, rtol=2e-5, atol=2e-6)
    (y * y).sum().backward()
    assert xg.grad is not None and norm.weight.grad is not None
    assert "torch" not in sys.modules


@pytest.mark.skipif(not CUDA_VISIBLE, reason="Requires live CUDA GPU")
def test_live_gpu_uva_tier2_zero_overcommit_fp8_weights() -> None:
    be = _live_backend()
    arena = be.rt.arena
    st.manual_seed(17)
    vram_before = arena.vram_used_bytes
    uva_before = arena.uva_allocated_bytes
    big = nn.Linear(4096, 4096, fp8=True, weight_tier="uva")  # 16 MiB FP8 codes in pinned UVA
    assert big.weight_fp8.physical_tier == "uva" and big.weight_fp8.device_ptr != 0
    assert arena.vram_used_bytes == vram_before, "UVA weights must cost 0 B of Tier-1 VRAM"
    assert arena.uva_allocated_bytes - uva_before >= 4096 * 4096
    x = st.randn(3, 4096)
    launches = be.launches["sgl_torch_fp8_linear"]
    y = big(x)  # automatic GPU dispatch: weights live on the uva tier
    assert be.launches["sgl_torch_fp8_linear"] == launches + 1
    ref = x.data.astype(np.float64) @ big.dequantized_weight().T.astype(np.float64) + big.bias.data
    rel = np.max(np.abs(y.data - ref)) / np.max(np.abs(ref))
    assert rel < 1e-5, rel
    assert arena.vram_used_bytes == vram_before, "scratch must be released after the op"
    # grads w.r.t. input / bias still flow through frozen FP8 weights
    xg = st.STensor(x.data[:, :], requires_grad=True)
    big(xg).sum().backward()
    np.testing.assert_allclose(xg.grad.data, np.tile(big.dequantized_weight().sum(0), (3, 1)), rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not CUDA_VISIBLE, reason="Requires live CUDA GPU")
def test_live_gpu_adamw_matches_cpu_for_vram_and_uva() -> None:
    be = _live_backend()
    rng = np.random.default_rng(18)
    p0 = rng.standard_normal((257, 33)).astype(np.float32)
    grads = [rng.standard_normal(p0.shape).astype(np.float32) for _ in range(6)]
    ref = nn.Parameter(p0.copy())
    ref_opt = optim.AdamW([ref], lr=3e-3, betas=(0.9, 0.95), weight_decay=0.1, max_grad_norm=50.0)
    for tier in ("vram", "uva"):
        p = nn.Parameter(p0.copy())
        p._rebind(tier)
        opt = optim.AdamW([p], lr=3e-3, betas=(0.9, 0.95), weight_decay=0.1, max_grad_norm=50.0)
        for g in grads:
            p.grad = st.tensor(g)
            opt.step()
        assert opt.gpu_steps == len(grads) and opt.cpu_steps == 0
        if tier == "vram":
            for g in grads:
                ref.grad = st.tensor(g)
                ref_opt.step()
        np.testing.assert_allclose(p.data, ref.data, rtol=1e-5, atol=2e-6)
        np.testing.assert_allclose(p._dev.to_numpy(), ref.data, rtol=1e-5, atol=2e-6)
    assert be.launches["sgl_torch_adamw_step"] >= 2 * len(grads)


@pytest.mark.skipif(not CUDA_VISIBLE, reason="Requires live CUDA GPU")
def test_live_gpu_fused_training_loop_decreases_loss() -> None:
    be = _live_backend()
    st.manual_seed(19)
    rng = np.random.default_rng(19)
    vocab, t, b = 16, 12, 16
    model = TinyLM(vocab, 32, 1)
    model.to("vram")  # RMSNorm + AdamW now run as fused SIGIL kernels on Tier-1 VRAM
    opt = optim.AdamW(model.parameters(), lr=1e-2, weight_decay=0.01, max_grad_norm=1.0)
    launches = dict(be.launches)
    losses = []
    for _ in range(120):
        seq = _lm_batch(rng, vocab, t, b)
        loss = F.cross_entropy(model(seq[:, :-1]), seq[:, 1:])
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert opt.gpu_steps > 0 and opt.cpu_steps == 0
    assert be.launches["sgl_torch_rmsnorm"] > launches["sgl_torch_rmsnorm"]
    assert float(np.mean(losses[-10:])) < 0.2 * losses[0]
    assert "torch" not in sys.modules


@pytest.mark.skipif(not CUDA_VISIBLE, reason="Requires live CUDA GPU")
def test_live_gpu_selftest_subprocess_zero_torch() -> None:
    _live_backend()
    script = (
        "import json, sys\n"
        "import qwen_learning.sigil_torch as st\n"
        "r = st.selftest(verbose=False)\n"
        "assert 'torch' not in sys.modules\n"
        "print('REPORT=' + json.dumps({k: r[k] for k in ('gpu_active', 'arch', 'rmsnorm_max_abs_err', 'fp8_linear_max_rel_err', 'torch_loaded')} | {'kernels': r['telemetry']['kernels']}))\n"
    )
    proc = subprocess.run([sys.executable, "-c", script], cwd=str(REPO), capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, proc.stderr[-4000:]
    line = next(ln for ln in proc.stdout.splitlines() if ln.startswith("REPORT="))
    rep = json.loads(line[len("REPORT="):])
    assert rep["gpu_active"] is True and rep["torch_loaded"] is False
    assert rep["rmsnorm_max_abs_err"] < 1e-4 and rep["fp8_linear_max_rel_err"] < 1e-5
    assert all(k["zero_spill"] for k in rep["kernels"].values()) and len(rep["kernels"]) == 4
