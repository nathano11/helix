"""Pass 8 Verification Suite — Four Tensor-Core-Native Mathematical Horizons:
  1. ChunkwiseWYDeltaNetEngine: exact < 1e-11 algebraic identity to serial Qwen4 GatedDeltaNet
  2. MuonNewtonSchulzOptimizer: SVD-free 5-step polar factor + train_dora_sft(optimizer="muon") +
     exact 0-leak Riemannian nullspace retraction!
  3. KroneckerFactorizedLinear: exact Van Loan-Pitsianis SVD, FULL RANK min(M,N), O(K*D^{1.5}) forward
  4. CayleyOrthogonalAdapter: exact SO(D) Woodbury-Cayley rotation (||R^T R - I|| < 1e-5,
     0.0% singular-value drift, step-0 identity, exact merge_into_base_!)
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from qwen_learning.advanced_matrix_barriers import OrthogonalNullspaceProjector
from qwen_learning.mathematical_horizons import (
    CayleyOrthogonalAdapter,
    ChunkwiseWYDeltaNetEngine,
    KroneckerFactorizedLinear,
    MuonNewtonSchulzOptimizer,
    newton_schulz_orthogonalize,
)
from qwen_learning.ultimate_adapters import DoRArsLoRALinear, train_dora_sft


def test_chunkwise_wy_deltanet_exact_identity() -> None:
    torch.manual_seed(202)
    t_len, d = 192, 32
    q = torch.randn(t_len, d, dtype=torch.float64)
    k = F.normalize(torch.randn(t_len, d, dtype=torch.float64), dim=-1)
    v = torch.randn(t_len, d, dtype=torch.float64)
    alpha = torch.empty(t_len, dtype=torch.float64).uniform_(0.90, 0.995)
    beta = torch.empty(t_len, dtype=torch.float64).uniform_(0.05, 0.35)
    s0 = torch.randn(d, d, dtype=torch.float64) * 0.1

    o_ser, s_ser = ChunkwiseWYDeltaNetEngine.forward_serial(q, k, v, alpha, beta, s0=s0)
    o_wy, s_wy, info = ChunkwiseWYDeltaNetEngine.forward_chunkwise_wy(q, k, v, alpha, beta, chunk_size=32, s0=s0)

    assert info["num_chunks"] == 6
    assert float((o_wy - o_ser).abs().max().item()) < 1e-11
    assert float((s_wy - s_ser).abs().max().item()) < 1e-11


def test_muon_polar_express_and_wired_dora_sft_nullspace() -> None:
    torch.manual_seed(303)
    g = torch.randn(64, 128, dtype=torch.float32)
    u, _, vh = torch.linalg.svd(g, full_matrices=False)
    polar_svd = u @ vh
    polar_ns = newton_schulz_orthogonalize(g, steps=5)
    cos = float(F.cosine_similarity(polar_ns.reshape(-1), polar_svd.reshape(-1), dim=0).item())
    assert cos > 0.98

    # Verify train_dora_sft(..., optimizer="muon", nullspace_projector=proj) maintains EXACT 0 nullspace leak!
    class TinyTok:
        eos_token = ""
        def __call__(self, text: str, add_special_tokens: bool = False, truncation: bool = False, max_length: int = 64):
            return {"input_ids": [1 + (ord(c) % 28) for c in text[:max_length]]}

    class TinyLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(32, 24)
            self.q_proj = nn.Linear(24, 24, bias=False)
            self.head = nn.Linear(24, 32, bias=False)

        def forward(self, input_ids: torch.Tensor, labels: torch.Tensor | None = None, use_cache: bool = False):
            logits = self.head(self.q_proj(self.emb(input_ids)))
            loss = F.cross_entropy(logits[:, :-1].reshape(-1, 32), labels[:, 1:].reshape(-1), ignore_index=-100) if labels is not None else None
            return type("Out", (), {"loss": loss, "logits": logits})()

    m = TinyLM()
    dora = DoRArsLoRALinear(m.q_proj, rank=4, alpha=8.0, dropout=0.0)
    m.q_proj = dora

    proj = OrthogonalNullspaceProjector(max_basis_rank=6, energy_threshold=0.999)
    proj.record_task_activations("q_proj", torch.randn(32, 6) @ torch.randn(6, 24))
    u_old = proj.bases["q_proj"]

    rep = train_dora_sft(
        m, TinyTok(), {"q_proj": dora},
        [{"prompt": "hi there", "completion": "general kenobi"}, {"prompt": "foo bar", "completion": "baz qux"}],
        epochs=2, lr=5e-3, grad_accum=1, optimizer="muon", nullspace_projector=proj,
    )
    assert rep["opt_steps"] >= 2
    leak = float(torch.linalg.vector_norm(dora.lora_A.detach().float() @ u_old.float()).item())
    assert leak < 1e-5


def test_kronecker_full_rank_van_loan_pitsianis_exact() -> None:
    torch.manual_seed(404)
    a = torch.randn(3, 16, 16) / 4.0
    b = torch.randn(3, 16, 16) / 4.0
    w_exact = torch.einsum("kac,kbd->abcd", a, b).reshape(256, 256)
    assert int(torch.linalg.matrix_rank(w_exact).item()) == 256  # FULL RANK!

    kl, info = KroneckerFactorizedLinear.from_linear_exact_svd(w_exact, 16, 16, 16, 16, kron_rank=3)
    assert info["relative_frobenius_err"] < 1e-5
    assert info["param_compression_x"] > 40.0
    assert info["flop_reduction_x"] > 2.5

    x = torch.randn(10, 256)
    y_ref = x @ w_exact.T
    y_got = kl(x)
    assert float((y_got - y_ref).abs().max().item()) < 1e-4


def test_woodbury_cayley_so_d_exact_spectral_preservation() -> None:
    torch.manual_seed(505)
    base = nn.Linear(128, 128, bias=True)
    sv0 = torch.linalg.svdvals(base.weight.detach().float())
    x = torch.randn(8, 128)
    y0 = base(x).detach()

    adapter = CayleyOrthogonalAdapter(base, rank=8)
    # Exact step-0 identity (V == 0 -> R == I)!
    assert float((adapter(x) - y0).abs().max().item()) < 1e-5

    # Activate non-trivial rotation on SO(128)
    with torch.no_grad():
        adapter.v_param.normal_(0.0, 0.15)
    r_mat = adapter.rotation_matrix()
    # Exact orthogonality R^T R == I AND det(R) == +1!
    assert float((r_mat.T @ r_mat - torch.eye(128)).abs().max().item()) < 1e-5
    assert abs(float(torch.linalg.det(r_mat).item()) - 1.0) < 1e-4

    # Verify Woodbury fast apply matches dense R @ W0 x + b AND gradients flow!
    y_fast = adapter(x)
    (y_fast ** 2).mean().backward()
    assert adapter.u_param.grad is not None and adapter.v_param.grad is not None

    y_dense = F.linear(x, r_mat @ base.weight, base.bias)
    assert float((y_fast.detach() - y_dense).abs().max().item()) < 1e-4

    # Merge permanently and verify ZERO singular-value drift!
    m_info = adapter.merge_into_base_()
    assert m_info["orthogonality_max_err"] < 1e-5
    sv1 = torch.linalg.svdvals(base.weight.detach().float())
    assert float((sv1 - sv0).abs().max().item()) < 1e-4
    assert float((base(x) - y_fast.detach()).abs().max().item()) < 1e-4
