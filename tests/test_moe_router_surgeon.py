"""Tests for Mathematical Qwen4-35B-A3B MoE Router Surgeon, Selective-Expert DoRA, GRPO, TIES & Corpus."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from qwen_learning.moe_router_surgeon import (
    ExpertAttributionProfiler,
    MoERouterGateSurgeon,
    PromptRouterSteeringSurgeon,
    SelectiveFusedExpertDoRA,
    SinkhornDualBalancer,
    fit_closed_form_router_surgeon,
    sinkhorn_knopp_routing,
    ties_merge_fused_experts_3d,
    train_qwen4_moe_grpo,
)
from qwen_learning.ultimate_adapters import (
    DoRArsLoRALinear,
    inject_ultimate_dora,
    save_dora_adapter,
    strip_dora_wrappers,
    ties_merge_dora_adapters,
)
from qwen_learning.ultimate_corpus import (
    generate_ultimate_corpus,
    verify_ultimate_task,
)


class _TinyTokenizer:
    eos_token = "<eos>"
    eos_token_id = 1
    pad_token_id = 0

    def __call__(self, text: str, return_tensors: str | None = None, **_kw):
        ids = [2 + (ord(c) % 28) for c in text[:24]] or [2]
        if return_tensors == "pt":
            t = torch.tensor([ids], dtype=torch.long)
            return _BatchEnc({"input_ids": t, "attention_mask": torch.ones_like(t)})
        return {"input_ids": ids}

    def decode(self, ids, **_kw) -> str:
        vals = ids.tolist() if isinstance(ids, torch.Tensor) else list(ids)
        # Deterministic parity so GRPO gets non-zero reward variance across sampled completions
        return "#### 42" if (sum(vals) % 2 == 0) else "#### 99"


class _BatchEnc(dict):
    def to(self, device):
        return _BatchEnc({k: v.to(device) for k, v in self.items()})


class _TinyQwen4MoeBlock(nn.Module):
    def __init__(self, d: int = 32, n_exp: int = 16, top_k: int = 4, d_ff: int = 24, is_linear: bool = True):
        super().__init__()
        self.top_k = top_k
        if is_linear:
            self.linear_attn = nn.Module()
            self.linear_attn.in_proj_qkv = nn.Linear(d, d, bias=False)
            self.linear_attn.out_proj = nn.Linear(d, d, bias=False)
        else:
            self.self_attn = nn.Module()
            self.self_attn.q_proj = nn.Linear(d, d, bias=False)
            self.self_attn.o_proj = nn.Linear(d, d, bias=False)
        self.mlp = nn.Module()
        self.mlp.gate = nn.Linear(d, n_exp, bias=False)
        self.mlp.shared_expert = nn.Module()
        self.mlp.shared_expert.gate_proj = nn.Linear(d, d_ff, bias=False)
        self.mlp.shared_expert.down_proj = nn.Linear(d_ff, d, bias=False)
        # 3D fused expert tensors matching exact Qwen4-35B-A3B layout!
        self.mlp.experts = nn.Module()
        self.mlp.experts.gate_up_proj = nn.Parameter(torch.randn(n_exp, d_ff, d) * 0.05)
        self.mlp.experts.down_proj = nn.Parameter(torch.randn(n_exp, d, d_ff) * 0.05)
        self.expert_dora_up: SelectiveFusedExpertDoRA | None = None
        self.expert_dora_dn: SelectiveFusedExpertDoRA | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if hasattr(self, "linear_attn"):
            h = x + self.linear_attn.out_proj(F.silu(self.linear_attn.in_proj_qkv(x)))
        else:
            h = x + self.self_attn.o_proj(F.silu(self.self_attn.q_proj(x)))
        bsz, seq, d = h.shape
        flat = h.reshape(-1, d)
        logits = self.mlp.gate(flat)
        probs = F.softmax(logits.float(), dim=-1)
        top_w, top_idx = torch.topk(probs, k=self.top_k, dim=-1)
        top_w = top_w / top_w.sum(dim=-1, keepdim=True).clamp_min(1e-6)

        if self.expert_dora_up is not None and self.expert_dora_dn is not None:
            mid = F.silu(self.expert_dora_up.forward_routed_batch(flat, top_idx, top_w))
            routed = self.expert_dora_dn.forward_routed_batch(mid, top_idx, top_w)
        else:
            routed = torch.zeros_like(flat)
            for k_i in range(self.top_k):
                for e_id in torch.unique(top_idx[:, k_i]).tolist():
                    m = top_idx[:, k_i] == e_id
                    mid = F.silu(F.linear(flat[m], self.mlp.experts.gate_up_proj[e_id]))
                    routed[m] += top_w[m, k_i].unsqueeze(-1) * F.linear(mid, self.mlp.experts.down_proj[e_id])

        shared = self.mlp.shared_expert.down_proj(F.silu(self.mlp.shared_expert.gate_proj(flat)))
        return h + (routed + shared).reshape(bsz, seq, d)


class _TinyQwen4MoeLM(nn.Module):
    def __init__(self, vocab: int = 32, d: int = 32, n_exp: int = 16, top_k: int = 4):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, d)
        self.layers = nn.ModuleList([
            _TinyQwen4MoeBlock(d=d, n_exp=n_exp, top_k=top_k, is_linear=True),
            _TinyQwen4MoeBlock(d=d, n_exp=n_exp, top_k=top_k, is_linear=False),
        ])
        self.lm_head = nn.Linear(d, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False):
        h = self.embed_tokens(input_ids)
        for blk in self.layers:
            h = blk(h)
        logits = self.lm_head(h)
        return type("Out", (), {"logits": logits})()

    @torch.no_grad()
    def generate(self, input_ids: torch.Tensor, max_new_tokens: int = 4, num_return_sequences: int = 4, **_kw):
        bsz = num_return_sequences
        cur = input_ids.expand(bsz, -1).clone()
        for step in range(max_new_tokens):
            lg = self.forward(cur).logits[:, -1, :]
            probs = F.softmax(lg, dim=-1)
            nxt = torch.multinomial(probs, num_samples=1)
            cur = torch.cat([cur, nxt], dim=1)
        return cur


class TestMoERouterSurgeon(unittest.TestCase):
    def test_dora_exact_identity_and_merge_equivalence(self) -> None:
        torch.manual_seed(7)
        lin = nn.Linear(24, 16, bias=True)
        x = torch.randn(5, 24)
        y_base = lin(x).detach()

        dora = DoRArsLoRALinear(lin, rank=4, alpha=8.0, dropout=0.0)
        # Step 0 must be bit-identical to base nn.Linear!
        self.assertLess(float((dora(x) - y_base).abs().max().item()), 1e-5)

        # After nonzero update, forward must match permanent merge_into_base_() identically!
        with torch.no_grad():
            dora.lora_B.normal_(0.0, 0.15)
            dora.magnitude.mul_(1.07)
        y_dora = dora(x).detach()
        dora.enabled = False
        self.assertLess(float((dora(x) - y_base).abs().max().item()), 1e-5)
        dora.enabled = True
        dora.merge_into_base_()
        y_merged = lin(x).detach()
        self.assertLess(float((y_dora - y_merged).abs().max().item()), 1e-5)

    def test_exact_rank_r_dora_norm_identity_and_router_preservation(self) -> None:
        torch.manual_seed(51)
        lin = nn.Linear(64, 48, bias=False)
        dora = DoRArsLoRALinear(lin, rank=8, alpha=16.0, dropout=0.0)
        with torch.no_grad():
            dora.lora_B.normal_(0.0, 0.25)
        # Verify rank-r algebraic norm identity matches dense ||W_0 + s * B @ A||_2 to < 1e-5!
        fast_norm = dora._detached_directional_norm(dora.scaling)
        dense_norm = torch.linalg.vector_norm(
            lin.weight.detach().float() + dora.scaling * (dora.lora_B.detach() @ dora.lora_A.detach()),
            ord=2,
            dim=1,
        )
        self.assertLess(float((fast_norm - dense_norm).abs().max().item()), 1e-5)
        # Second call with unchanged versions must hit the zero-FLOP _version cache!
        self.assertIs(dora._detached_directional_norm(dora.scaling), fast_norm)

        # Verify strip_dora_wrappers preserves MoERouterGateSurgeon.dora intact!
        model = _TinyQwen4MoeLM(vocab=32, d=32, n_exp=16, top_k=4)
        rs = MoERouterGateSurgeon(model.layers[0].mlp.gate, layer_idx=0, rank=4, alpha=8.0)
        model.layers[0].mlp.gate = rs
        inject_ultimate_dora(model, preset="language_fast", rank=4, alpha=8.0, dropout=0.0)
        strip_dora_wrappers(model, merge=False, preserve_router_gates=True)
        self.assertIsInstance(model.layers[0].mlp.gate, MoERouterGateSurgeon)
        self.assertIsInstance(model.layers[0].mlp.gate.dora, DoRArsLoRALinear)

    def test_attribution_profiler_discovers_heroes_and_saboteurs_with_spectral_diversity(self) -> None:
        rng = np.random.default_rng(123)
        n_layers, n_exp = 2, 32
        prof = ExpertAttributionProfiler(n_layers, n_exp)
        heroes = [3, 7, 11, 19]
        saboteurs = [0, 1]

        # Build gate weights where expert 4 is a near-clone of expert 3 (tests spectral diversity!)
        gw = rng.normal(0.0, 1.0, size=(n_exp, 64)).astype(np.float32)
        gw[4] = gw[3] + rng.normal(0.0, 0.01, size=64)

        for ep in range(40):
            success = ep < 20
            probs = {}
            for l in range(n_layers):
                p = rng.uniform(0.01, 0.03, size=n_exp)
                if success:
                    for h in heroes:
                        p[h] += 0.14
                    p[4] += 0.135  # clone of hero 3
                else:
                    for s in saboteurs:
                        p[s] += 0.16
                p /= p.sum()
                probs[l] = p
            prof.record_episode("math_frontier", 1.0 if success else 0.0, probs)

        # Also record a background domain so MI is well-defined
        for _ in range(20):
            p = np.full(n_exp, 1.0 / n_exp)
            prof.record_episode("general", 0.5, {0: p, 1: p})

        sel = prof.compute_attribution_and_select(
            "math_frontier", top_m=4, gate_weights_by_layer={0: gw, 1: gw}, redundancy_penalty=0.8,
        )
        # All 4 distinct hero experts should be chosen (NOT duplicate clone 4!)
        self.assertEqual(set(sel["selected_experts_by_layer"][0]), set(heroes))
        # Saboteurs must receive negative steering bias while heroes receive positive steering bias!
        sb = sel["steering_bias"][0]
        self.assertGreater(float(np.mean(sb[heroes])), 0.25)
        self.assertLess(float(np.mean(sb[saboteurs])), -0.25)

    def test_closed_form_router_surgery_and_sinkhorn_balancing(self) -> None:
        torch.manual_seed(11)
        h = torch.randn(48, 32)
        true_w = torch.randn(16, 32) * 0.25
        dz = h @ true_w.T
        fit = fit_closed_form_router_surgeon(h, dz, rank=8, l2_reg=0.1, device="cpu")
        self.assertLess(fit["rel_fit_err_full"], 0.15)
        self.assertGreater(fit["svd_energy_kept"], 0.65)

        gate = nn.Linear(32, 16, bias=False)
        surgeon = MoERouterGateSurgeon(gate, layer_idx=0, rank=8, alpha=16.0)
        y_before = gate(h).detach()
        surgeon.apply_closed_form_init_(h, dz, l2_reg=0.1)
        y_after = surgeon(h).detach()
        # Shift y_after - y_before must closely match target dz!
        corr = float(np.corrcoef((y_after - y_before).numpy().ravel(), dz.numpy().ravel())[0, 1])
        self.assertGreater(corr, 0.85)

        # Sinkhorn-Knopp must drastically balance a collapsed routing distribution!
        collapsed = torch.zeros(64, 16)
        collapsed[:, 0] = 6.0
        collapsed[:, 1] = 5.5
        raw_p = F.softmax(collapsed, dim=-1)
        bal_p = sinkhorn_knopp_routing(collapsed, iters=6)
        raw_cv = float(raw_p.mean(dim=0).std() / raw_p.mean(dim=0).mean())
        bal_cv = float(bal_p.mean(dim=0).std() / bal_p.mean(dim=0).mean())
        self.assertLess(bal_cv, raw_cv * 0.25)

        # Primal-dual balancer must dampen overloaded expert 0 and boost unused experts!
        bal = SinkhornDualBalancer(num_layers=1, num_experts=16, top_k=4, dual_lr=0.1)
        bal.update_layer(0, torch.zeros((32, 4), dtype=torch.long))
        self.assertLess(float(bal.dual_bias[0, 0]), -0.05)
        self.assertGreater(float(bal.dual_bias[0, 5]), 0.05)

    def test_selective_fused_3d_expert_dora_and_ties_merge(self) -> None:
        torch.manual_seed(19)
        base_3d = nn.Parameter(torch.randn(16, 24, 16) * 0.1)
        orig_copy = base_3d.detach().clone()

        sel_dora = SelectiveFusedExpertDoRA(base_3d, selected_experts=[2, 5, 9, 14], rank=4, alpha=8.0)
        with torch.no_grad():
            sel_dora.lora_B.normal_(0.0, 0.2)
            sel_dora.magnitude.mul_(1.05)

        x = torch.randn(10, 16)
        topk_idx = torch.tensor([[0, 2, 5, 7]] * 10, dtype=torch.long)
        topk_w = torch.full((10, 4), 0.25)
        y_batched = sel_dora.forward_routed_batch(x, topk_idx, topk_w)
        y_ref = sum(0.25 * sel_dora.forward_expert(e, x) for e in (0, 2, 5, 7))
        self.assertLess(float((y_batched - y_ref).abs().max().item()), 1e-5)

        # TIES-merge 2 specialists touching overlapping experts [2,5] and [5,9] -> 13/16 untouched!
        d1 = sel_dora.effective_deltas_fp32()
        d2 = {5: d1[5] * 0.8, 12: torch.randn(24, 16) * 0.05}
        rep = ties_merge_fused_experts_3d(base_3d, [(d1, 1.0), (d2, 1.0)], density=0.6)
        self.assertEqual(rep["merged_experts"], 5)
        self.assertEqual(rep["untouched_experts"], 11)
        # Untouched expert 0 must remain literally BIT-EXACT!
        self.assertEqual(float((base_3d[0] - orig_copy[0]).abs().max().item()), 0.0)

    def test_end_to_end_qwen4_moe_joint_router_and_expert_grpo_plus_prompt_surgeon(self) -> None:
        torch.manual_seed(33)
        model = _TinyQwen4MoeLM(vocab=32, d=32, n_exp=16, top_k=4)
        tok = _TinyTokenizer()

        # Inject DoRA on attention/DeltaNet/shared_expert + MoERouterGateSurgeon + SelectiveFusedExpertDoRA
        wrapped = inject_ultimate_dora(model, preset="language_fast", rank=4, alpha=8.0, dropout=0.0)
        router_surgeons = {}
        expert_doras = []
        for l_idx, blk in enumerate(model.layers):
            rs = MoERouterGateSurgeon(blk.mlp.gate, layer_idx=l_idx, rank=4, alpha=8.0)
            blk.mlp.gate = rs
            router_surgeons[l_idx] = rs
            ed_u = SelectiveFusedExpertDoRA(blk.mlp.experts.gate_up_proj, [0, 3, 7, 11], rank=4, alpha=8.0)
            ed_d = SelectiveFusedExpertDoRA(blk.mlp.experts.down_proj, [0, 3, 7, 11], rank=4, alpha=8.0)
            blk.expert_dora_up = ed_u
            blk.expert_dora_dn = ed_d
            expert_doras.extend([ed_u, ed_d])

        balancer = SinkhornDualBalancer(num_layers=2, num_experts=16, top_k=4)
        tasks = [
            {"verifier": "math_exact", "prompt": "Compute 6*7", "expected": "42"},
            {"verifier": "math_exact", "prompt": "Compute 21+21", "expected": "42"},
        ]
        rep = train_qwen4_moe_grpo(
            model, tok, wrapped, router_surgeons, expert_doras, balancer,
            tasks, verify_ultimate_task,
            top_k=4, group_size=4, lr=1e-3, max_new_tokens=4, seed=42,
        )
        self.assertEqual(rep["total_rollouts"], 8)
        self.assertGreaterEqual(rep["policy_updates"], 1)
        self.assertGreaterEqual(rep["mean_router_kl"], 0.0)
        # Zero VRAM autograd graph leaks: router telemetry buffers must be cleared after GRPO!
        for rs in router_surgeons.values():
            self.assertIsNone(rs.last_logits)
            self.assertIsNone(rs.last_hidden)

        # Also test saving DoRA adapter + TIES-merging + 64KB PromptRouterSteeringSurgeon + Zero-Leakage Corpus!
        with tempfile.TemporaryDirectory() as td:
            c_rep = generate_ultimate_corpus(td, per_domain_train=12, per_domain_val=4, per_domain_grpo=4)
            self.assertEqual(c_rep["contaminated_dropped"], 0)
            self.assertEqual(c_rep["domains"]["code_swe"]["train"], 12)

            # Verify exact deterministic verifiers
            self.assertEqual(verify_ultimate_task({"verifier": "math_exact", "expected": "12/5"}, "Answer\n#### 24/10"), 1.0)
            self.assertEqual(
                verify_ultimate_task(
                    {"verifier": "code_exec", "tests": "assert add(2,3)==5"},
                    "```python\ndef add(a,b): return a+b\n```",
                ),
                1.0,
            )
            self.assertEqual(
                verify_ultimate_task(
                    {"verifier": "helix_arm_json", "expected_json": {"arm": "frontier:spsc", "surgeon": "siqs_param_surgeon"}},
                    '{"arm": "frontier:spsc", "surgeon": "siqs_param_surgeon"}',
                ),
                1.0,
            )

            # Train 262k int2 PromptRouterSteeringSurgeon across all 4 domains
            tr_p, tr_d, va_p, va_d = [], [], [], []
            for dom in ("math_frontier", "code_swe", "helix_arms", "omni_cortex"):
                for line in (Path(td) / "ultimate-corpus" / f"{dom}_train.jsonl").read_text(encoding="utf-8").splitlines():
                    tr_p.append(json.loads(line)["prompt"])
                    tr_d.append(dom)
                for line in (Path(td) / "ultimate-corpus" / f"{dom}_val.jsonl").read_text(encoding="utf-8").splitlines():
                    va_p.append(json.loads(line)["prompt"])
                    va_d.append(dom)

            prs = PromptRouterSteeringSurgeon(td, ["math_frontier", "code_swe", "helix_arms", "omni_cortex"], num_layers=2, num_experts=16)
            fit_r = prs.fit(tr_p, tr_d, {d: np.zeros((2, 16), np.float32) for d in prs.domains}, va_p, va_d)
            self.assertEqual(fit_r["kb_per_expert"], 64.0)
            self.assertGreaterEqual(fit_r["val_acc"], 0.85)
            pred = prs.predict_steering("Factor a 190-bit semiprime using Kleinjung non-monic GNFS")
            self.assertEqual(pred["steering_bias"].shape, (2, 16))
            self.assertEqual(pred["primary_domain"], "helix_arms")

            # Test adapter save & TIES merge cleanly
            save_dora_adapter(wrapped, Path(td) / "ad1", expert_name="math", base_model="tiny", preset="language_fast", rank=4, alpha=8.0, also_export_int2=False)
            strip_dora_wrappers(model, merge=False)
            m_rep = ties_merge_dora_adapters(model, [{"dir": Path(td) / "ad1", "weight": 1.0}], density=0.5)
            self.assertGreater(m_rep["merged_layers"], 0)


if __name__ == "__main__":
    unittest.main()
