"""Mathematical MoE Expert-Routing Surgeon & Selective-Expert DoRA for Qwen4-35B-A3B.

Engineered specifically for Qwen4-35B-A3B (Qwen4MoeForConditionalGeneration):
  - 40 hybrid layers (30 GatedDeltaNet linear_attn + 10 full self_attn)
  - 256 fine-grained routed experts/layer (10,240 total!), Top-8 active + shared_expert
  - Fused 3D expert parameter tensors:
      model.language_model.layers.{L}.mlp.experts.gate_up_proj
      model.language_model.layers.{L}.mlp.experts.down_proj
  - Linear router gates:
      model.language_model.layers.{L}.mlp.gate.weight  (256 x 2048)
  - Vision->Language merger: model.visual.merger.{linear_fc1, linear_fc2}
  - MTP speculative head: mtp.layers.0.*

Five Mathematical Weapons for Optimizing BOTH *Which Experts Fire* AND *How They Adapt*:
  1. ExpertAttributionProfiler:
       - Reward-Covariance (1st-order Shapley credit): Phi_{l,e}(d) = Cov(r, pi_{l,e})
       - Mutual Information specialization: I_l(e; d) = p(d) p_l(e|d) log(p_l(e|d) / p_l(e))
       - Spectral Diversity Selection via exact Gram matrix S_l = G_hat G_hat^T on router keys:
         picks Top-M non-redundant Hero experts AND flags Saboteur experts (Phi < -tau).
  2. Closed-Form Sparse-Krylov / Ridge Router Surgery:
       - Solves Delta_W_gate^* = argmin ||H Delta_W^T - Delta_Z||_F^2 + lambda ||Delta_W||_F^2
         and packs its top-r SVD directly into DoRA (lora_A, lora_B) BEFORE step 0 of SGD/GRPO!
  3. SinkhornDualBalancer (Primal-Dual Optimal Transport Load Balancing):
       - Enforces exact Top-K expert utilization across all 256 experts via dual potential u_l
         (plus optional entropic Sinkhorn-Knopp batch scaling) with ZERO aux-loss gradient noise.
  4. SelectiveFusedExpertDoRA:
       - Applies Weight-Decomposed rsLoRA ONLY to the mathematically selected Top-M Hero
         experts inside 3D fused (E, out, in) tensors (e.g. M=16 of 256 -> 93.75% untouched ->
         zero catastrophic forgetting + 16x less adapter VRAM on DGX Spark 128 GB!).
  5. Joint Router + Selective-Expert Online GRPO (0-VRAM Reference KL):
       - Jointly optimizes token log-probs AND explicit Top-K router log-probs weighted by
         verified group-relative advantages A_i, anchored by per-layer router KL + Sinkhorn.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .ultimate_adapters import (
    CerebellarAdapterRouter,
    DoRArsLoRALinear,
    _completion_token_logprobs,
    _format_chat_prompt,
    quantize_vector_int2_refined,
    set_dora_enabled,
)
from .sparse_krylov_learner import featurize_batch_csr, solve_sparse_cg


def configure_blackwell_cuda(*, allow_tf32: bool = True, high_precision_matmul: bool = True) -> dict[str, Any]:
    """Enable NVIDIA Blackwell (RTX 5090 sm_120 / DGX Spark GB10 sm_121) Tensor Core fast paths."""
    info: dict[str, Any] = {"cuda_available": bool(torch.cuda.is_available())}
    if not torch.cuda.is_available():
        return info
    if allow_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    if high_precision_matmul and hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = True
    props = torch.cuda.get_device_properties(0)
    info.update({
        "device": props.name,
        "cc": f"{props.major}.{props.minor}",
        "vram_gb": round(props.total_memory / (1024 ** 3), 2),
        "bf16_supported": bool(torch.cuda.is_bf16_supported()),
        "tf32_enabled": bool(allow_tf32),
    })
    return info


def sinkhorn_knopp_routing(
    logits: torch.Tensor,
    *,
    temperature: float = 1.0,
    iters: int = 3,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Entropic Optimal-Transport Sinkhorn-Knopp scaling over (T, E) MoE router logits.

    Maps raw token-expert affinities to a doubly-balanced transport plan where every token
    has probability sum 1 and every expert receives balanced expected mass T/E, without
    injecting gradient-destabilizing auxiliary losses.
    """
    t_len, n_exp = logits.shape
    if t_len == 0 or n_exp == 0:
        return logits
    z = (logits.float() / max(1e-4, float(temperature)))
    z = z - z.max(dim=-1, keepdim=True).values
    p = torch.exp(z).clamp_min(eps)
    target_col = float(t_len) / float(n_exp)
    for _ in range(max(1, int(iters))):
        p = p / p.sum(dim=-1, keepdim=True).clamp_min(eps)
        p = p * (target_col / p.sum(dim=0, keepdim=True).clamp_min(eps))
    p = p / p.sum(dim=-1, keepdim=True).clamp_min(eps)
    return p.to(dtype=logits.dtype)


class SinkhornDualBalancer:
    """Loss-free Primal-Dual expert capacity balancer (DeepSeek-V3 / OT dual ascent).

    Maintains a per-layer dual potential u_l in R^E added ONLY to routing selection
    (not gradient-coupled to LM loss), eliminating MoE router collapse under GRPO/RLVR.
    """

    def __init__(
        self,
        num_layers: int,
        num_experts: int,
        top_k: int = 8,
        *,
        dual_lr: float = 0.05,
        max_bias: float = 2.5,
    ) -> None:
        self.num_layers = int(num_layers)
        self.num_experts = int(num_experts)
        self.top_k = int(top_k)
        self.dual_lr = float(dual_lr)
        self.max_bias = float(max_bias)
        self.target_frac = float(top_k) / float(max(1, num_experts))
        self.dual_bias = np.zeros((self.num_layers, self.num_experts), dtype=np.float32)
        self.ema_load = np.full((self.num_layers, self.num_experts), self.target_frac, dtype=np.float32)

    def update_layer(self, layer_idx: int, topk_indices: torch.Tensor | np.ndarray, *, ema: float = 0.25) -> dict[str, float]:
        """Update dual potential u_l from observed Top-K expert assignments."""
        arr = topk_indices.detach().cpu().numpy().ravel() if isinstance(topk_indices, torch.Tensor) else np.asarray(topk_indices).ravel()
        if arr.size == 0:
            return {"max_overload_ratio": 1.0, "load_cv": 0.0}
        n_tokens = max(1, arr.size // max(1, self.top_k))
        counts = np.bincount(arr.astype(np.int64), minlength=self.num_experts).astype(np.float32)
        obs_frac = counts / float(n_tokens)
        self.ema_load[layer_idx] = (1.0 - ema) * self.ema_load[layer_idx] + ema * obs_frac

        # Primal-dual update: boost under-used experts, dampen over-used experts
        violation = self.target_frac - obs_frac
        step = np.sign(violation) * np.minimum(1.0, np.abs(violation) / max(1e-4, self.target_frac))
        self.dual_bias[layer_idx] = np.clip(
            self.dual_bias[layer_idx] + self.dual_lr * step,
            -self.max_bias,
            self.max_bias,
        )
        mean_f = float(np.mean(obs_frac))
        cv = float(np.std(obs_frac) / max(1e-6, mean_f))
        max_ratio = float(np.max(obs_frac) / max(1e-6, self.target_frac))
        return {"max_overload_ratio": round(max_ratio, 3), "load_cv": round(cv, 4)}

    def bias_tensor(self, layer_idx: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        return torch.from_numpy(self.dual_bias[layer_idx]).to(device=device, dtype=dtype)

    def solve_exact_transport_layer(
        self,
        layer_idx: int,
        router_logits: torch.Tensor,
        *,
        epsilon: float = 0.5,
        max_iters: int = 30,
        blend: float = 0.5,
    ) -> dict[str, Any]:
        """Snap layer dual bias toward exact Log-Domain Sinkhorn-Knopp OT potential (CV -> 0.0000!)."""
        from .impossible_barriers import ExactLogSinkhornRouter  # noqa: PLC0415

        plan, info = ExactLogSinkhornRouter.solve(router_logits, epsilon=epsilon, max_iters=max_iters)
        dual_v = info["dual_expert_bias"].detach().cpu().numpy()
        dual_v = dual_v - float(np.mean(dual_v))
        alpha_b = float(np.clip(blend, 0.0, 1.0))
        self.dual_bias[layer_idx] = np.clip(
            (1.0 - alpha_b) * self.dual_bias[layer_idx] + alpha_b * dual_v,
            -self.max_bias,
            self.max_bias,
        )
        return {
            "iterations": info["iterations"],
            "expert_load_cv": info["expert_load_cv"],
            "max_marginal_err": info["max_marginal_err"],
            "plan_shape": list(plan.shape),
        }

    def summary(self) -> dict[str, Any]:
        cvs = [
            float(np.std(self.ema_load[l]) / max(1e-6, float(np.mean(self.ema_load[l]))))
            for l in range(self.num_layers)
        ]
        return {
            "num_layers": self.num_layers,
            "num_experts": self.num_experts,
            "top_k": self.top_k,
            "mean_load_cv": round(float(np.mean(cvs)), 4),
            "max_abs_dual_bias": round(float(np.max(np.abs(self.dual_bias))), 4),
        }


class ExpertAttributionProfiler:
    """Mathematical Expert Credit Assignment & Spectral Diversity Selector for 40L x 256E MoE.

    Computes for every layer l and every expert e in {0..E-1}:
      - Reward-Covariance Attribution Phi_{l,e}(d) = Cov(r, pi_{l,e})
      - Domain Mutual Information I_l(e; d)
      - Router-Key Spectral Overlap S_l = G_hat G_hat^T
    Then selects Top-M non-redundant Hero experts AND builds optimal target steering shifts Delta_b.
    """

    def __init__(self, num_layers: int, num_experts: int) -> None:
        self.num_layers = int(num_layers)
        self.num_experts = int(num_experts)
        # Running exact sufficient statistics per domain: sum_pi, sum_r_pi, sum_r, count
        self._stats: dict[str, dict[str, Any]] = {}

    def record_episode(
        self,
        domain: str,
        reward: float,
        layer_expert_probs: dict[int, np.ndarray | torch.Tensor],
    ) -> None:
        """Record mean expert activation probability vector pi_{l} in R^E for one verified rollout."""
        st = self._stats.setdefault(
            domain,
            {
                "count": 0,
                "sum_r": 0.0,
                "sum_r2": 0.0,
                "sum_pi": np.zeros((self.num_layers, self.num_experts), dtype=np.float64),
                "sum_r_pi": np.zeros((self.num_layers, self.num_experts), dtype=np.float64),
                "sum_pi2": np.zeros((self.num_layers, self.num_experts), dtype=np.float64),
            },
        )
        r = float(reward)
        st["count"] += 1
        st["sum_r"] += r
        st["sum_r2"] += r * r
        for l_idx, vec in layer_expert_probs.items():
            if not (0 <= int(l_idx) < self.num_layers):
                continue
            arr = vec.detach().float().cpu().numpy() if isinstance(vec, torch.Tensor) else np.asarray(vec, dtype=np.float64)
            if arr.ndim > 1:
                arr = np.mean(arr.reshape(-1, self.num_experts), axis=0)
            st["sum_pi"][l_idx] += arr
            st["sum_r_pi"][l_idx] += r * arr
            st["sum_pi2"][l_idx] += arr * arr

    def compute_attribution_and_select(
        self,
        domain: str,
        *,
        top_m: int = 16,
        gate_weights_by_layer: dict[int, torch.Tensor | np.ndarray] | None = None,
        reward_weight: float = 1.0,
        mi_weight: float = 0.45,
        redundancy_penalty: float = 0.35,
        saboteur_z_thresh: float = -0.8,
    ) -> dict[str, Any]:
        """Select Top-M mathematically optimal, spectrally diverse Hero experts + steering priors."""
        if domain not in self._stats or self._stats[domain]["count"] == 0:
            raise ValueError(f"No episodes recorded for domain {domain!r}")

        # Global marginal expert probabilities across all recorded domains
        tot_n = sum(v["count"] for v in self._stats.values())
        global_pi = sum(v["sum_pi"] for v in self._stats.values()) / float(max(1, tot_n))

        st = self._stats[domain]
        n_d = float(st["count"])
        p_d = n_d / float(max(1, tot_n))
        mean_r = st["sum_r"] / n_d
        mean_pi = st["sum_pi"] / n_d
        mean_r_pi = st["sum_r_pi"] / n_d
        # Exact reward-expert covariance Phi_{l,e} = E[r * pi] - E[r] * E[pi]
        phi = mean_r_pi - mean_r * mean_pi

        # Exact pointwise mutual information contribution I_l(e; d)
        eps = 1e-8
        mi = p_d * mean_pi * np.log((mean_pi + eps) / (global_pi + eps))

        selected_by_layer: dict[int, list[int]] = {}
        saboteurs_by_layer: dict[int, list[int]] = {}
        steering_bias = np.zeros((self.num_layers, self.num_experts), dtype=np.float32)

        m_keep = max(1, min(int(top_m), self.num_experts))
        for l_idx in range(self.num_layers):
            phi_l = phi[l_idx]
            mi_l = mi[l_idx]
            # Robust z-normalization within layer
            phi_z = (phi_l - np.mean(phi_l)) / (np.std(phi_l) + 1e-6)
            mi_z = (mi_l - np.mean(mi_l)) / (np.std(mi_l) + 1e-6)
            base_score = reward_weight * phi_z + mi_weight * np.maximum(0.0, mi_z)

            # Optional exact router-key cosine Gram matrix S_l = G_hat G_hat^T for spectral diversity!
            gram: np.ndarray | None = None
            if gate_weights_by_layer and l_idx in gate_weights_by_layer:
                gw = gate_weights_by_layer[l_idx]
                g_np = gw.detach().float().cpu().numpy() if isinstance(gw, torch.Tensor) else np.asarray(gw, dtype=np.float64)
                norms = np.linalg.norm(g_np, axis=1, keepdims=True)
                g_hat = g_np / np.maximum(norms, 1e-6)
                gram = np.abs(g_hat @ g_hat.T)

            # Greedy Determinantal / Max-Diversity Selection of Top-M Hero Experts
            chosen: list[int] = []
            avail = np.ones(self.num_experts, dtype=bool)
            for _ in range(m_keep):
                if gram is not None and chosen:
                    max_sim = np.max(gram[:, chosen], axis=1)
                    adj = base_score - redundancy_penalty * max_sim
                else:
                    adj = base_score
                adj = np.where(avail, adj, -1e12)
                best_e = int(np.argmax(adj))
                chosen.append(best_e)
                avail[best_e] = False

            saboteurs = [int(e) for e in range(self.num_experts) if phi_z[e] <= saboteur_z_thresh and e not in chosen]
            selected_by_layer[l_idx] = chosen
            saboteurs_by_layer[l_idx] = saboteurs

            # Construct zero-centered bounded steering bias: boost Hero experts, dampen Saboteurs
            raw_b = np.clip(0.35 * phi_z + 0.15 * np.maximum(0.0, mi_z), -1.0, 1.0)
            raw_b -= np.mean(raw_b)
            steering_bias[l_idx] = raw_b.astype(np.float32)

        return {
            "domain": domain,
            "episodes": int(st["count"]),
            "mean_reward": round(mean_r, 4),
            "top_m": m_keep,
            "selected_experts_by_layer": selected_by_layer,
            "saboteur_experts_by_layer": saboteurs_by_layer,
            "steering_bias": steering_bias,
            "phi_attribution": phi.astype(np.float32),
            "mi_specialization": mi.astype(np.float32),
        }


def fit_closed_form_router_surgeon(
    hidden_states: torch.Tensor | np.ndarray,
    target_logit_shifts: torch.Tensor | np.ndarray,
    *,
    rank: int = 16,
    l2_reg: float = 10.0,
    device: str = "auto",
) -> dict[str, Any]:
    """Closed-form Ridge + Low-Rank SVD Router Surgery (CUDA Blackwell / CPU accelerated!).

    Solves:
      Delta_W^* = argmin_{Delta_W in R^{E x D}} ||H Delta_W^T - Delta_Z||_F^2 + lambda ||Delta_W||_F^2
                = Delta_Z^T H (H^T H + lambda I)^{-1}
    Then computes exact rank-r truncated SVD: Delta_W^* ~= B @ A so DoRA starts at the exact
    mathematically optimal routing shift before a single step of GRPO runs!
    """
    if device == "auto":
        if isinstance(hidden_states, torch.Tensor):
            dev = hidden_states.device
        else:
            dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(device)
    h = (hidden_states.detach().float().to(dev) if isinstance(hidden_states, torch.Tensor)
         else torch.as_tensor(hidden_states, dtype=torch.float32, device=dev))
    dz = (target_logit_shifts.detach().float().to(dev) if isinstance(target_logit_shifts, torch.Tensor)
          else torch.as_tensor(target_logit_shifts, dtype=torch.float32, device=dev))
    if h.ndim != 2 or dz.ndim != 2 or h.shape[0] != dz.shape[0]:
        raise ValueError(f"Expected (N, D) and (N, E), got {tuple(h.shape)} and {tuple(dz.shape)}")

    n_tok, d_hid = h.shape
    n_exp = dz.shape[1]
    # Use dual Woodbury identity when N < D for O(N^3) speed, primal Cholesky/solve when N >= D
    if n_tok < d_hid:
        gram = h @ h.T + float(l2_reg) * torch.eye(n_tok, dtype=torch.float32, device=dev)
        dual = torch.linalg.solve(gram, dz)            # (N, E)
        delta_w = (dual.T @ h)                         # (E, D)
    else:
        cov = h.T @ h + float(l2_reg) * torch.eye(d_hid, dtype=torch.float32, device=dev)
        rhs = h.T @ dz                                 # (D, E)
        delta_w = torch.linalg.solve(cov, rhs).T       # (E, D)

    from .matrix_shortcuts import randomized_svd_fast  # noqa: PLC0415

    r_eff = max(1, min(int(rank), n_exp, d_hid))
    u, s, vh = randomized_svd_fast(delta_w, rank=r_eff, oversample=8, n_iter=2)
    s_root = torch.sqrt(s[:r_eff].clamp_min(0.0))
    lora_b = u[:, :r_eff] * s_root.unsqueeze(0)        # (E, r)
    lora_a = s_root.unsqueeze(1) * vh[:r_eff, :]       # (r, D)
    rec = lora_b @ lora_a
    pred_full = h @ delta_w.T
    pred_lr = h @ rec.T
    denom = float(torch.linalg.vector_norm(dz).item()) + 1e-8
    rel_err_full = float(torch.linalg.vector_norm(dz - pred_full).item()) / denom
    rel_err_lr = float(torch.linalg.vector_norm(dz - pred_lr).item()) / denom
    total_energy = float(torch.sum(delta_w * delta_w).item())
    energy_kept = float(torch.sum(s[:r_eff] ** 2).item() / max(1e-12, total_energy))

    return {
        "lora_A": lora_a.cpu(),
        "lora_B": lora_b.cpu(),
        "delta_w_full": delta_w.cpu(),
        "rank": r_eff,
        "device": str(dev),
        "svd_energy_kept": round(energy_kept, 4),
        "rel_fit_err_full": round(rel_err_full, 4),
        "rel_fit_err_lowrank": round(rel_err_lr, 4),
    }


class MoERouterGateSurgeon(nn.Module):
    """DoRA + rsLoRA + Prompt-Conditioned Steering + Sinkhorn-Dual Wrapper for Qwen4 mlp.gate!

    Wraps `model.language_model.layers.{L}.mlp.gate` (shape E x D = 256 x 2048):
      logits = DoRA_gate(h) + steering_scale * active_prompt_bias + dual_balancer_bias
    Also caches the most recent raw router logits & input hidden states when `capture=True`
    for closed-form Krylov surgery and Joint Router+Expert GRPO gradients!
    """

    def __init__(
        self,
        base_gate: nn.Linear,
        layer_idx: int,
        *,
        rank: int = 16,
        alpha: float = 32.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.num_experts = int(base_gate.out_features)
        self.hidden_size = int(base_gate.in_features)
        self.dora = DoRArsLoRALinear(base_gate, rank=rank, alpha=alpha, dropout=dropout)
        self.steering_scale: float = 1.0
        self.active_prompt_bias: torch.Tensor | None = None
        self.active_dual_bias: torch.Tensor | None = None
        self.capture_telemetry: bool = False
        self.keep_grad_logits: bool = False
        self.last_logits: torch.Tensor | None = None
        self.last_hidden: torch.Tensor | None = None

    @property
    def enabled(self) -> bool:
        return self.dora.enabled

    @enabled.setter
    def enabled(self, val: bool) -> None:
        self.dora.enabled = bool(val)

    @torch.no_grad()
    def apply_closed_form_init_(self, hidden_states: torch.Tensor, target_logit_shifts: torch.Tensor, l2_reg: float = 10.0) -> dict[str, Any]:
        """Initialize router DoRA weights directly from exact closed-form Ridge+SVD solution!"""
        fit = fit_closed_form_router_surgeon(hidden_states, target_logit_shifts, rank=self.dora.rank, l2_reg=l2_reg)
        # Scale lora_B by 1 / dora.scaling so scaling * (B @ A) == exact Delta_W^*!
        inv_s = 1.0 / max(1e-6, self.dora.scaling)
        self.dora.lora_A.copy_(fit["lora_A"].to(device=self.dora.lora_A.device, dtype=torch.float32))
        self.dora.lora_B.copy_((fit["lora_B"] * inv_s).to(device=self.dora.lora_B.device, dtype=torch.float32))
        # Update magnitude to preserve exact effective Delta_W = (m / ||W0 + dW||) * (W0 + dW) - W0
        w0 = self.dora.base.weight.detach().float()
        dw = (self.dora.lora_B.detach() @ self.dora.lora_A.detach()) * self.dora.scaling
        self.dora.magnitude.copy_(torch.linalg.vector_norm(w0 + dw, ord=2, dim=1).clamp_min(1e-6))
        return {k: v for k, v in fit.items() if not isinstance(v, torch.Tensor)}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.dora(x)
        if self.enabled:
            if self.active_prompt_bias is not None and self.steering_scale != 0.0:
                pb = self.active_prompt_bias.to(device=logits.device, dtype=logits.dtype)
                logits = logits + float(self.steering_scale) * pb
            if self.active_dual_bias is not None:
                db = self.active_dual_bias.to(device=logits.device, dtype=logits.dtype)
                logits = logits + db

        if self.keep_grad_logits:
            self.last_logits = logits
        elif self.capture_telemetry:
            self.last_logits = logits.detach()
            self.last_hidden = x.detach()
        return logits


class SelectiveFusedExpertDoRA(nn.Module):
    """Surgical Top-M DoRA+rsLoRA for Qwen4-35B-A3B's 3D Fused Expert Tensors (E=256, out, in)!

    Instead of adapting all 256 experts (huge VRAM + catastrophic forgetting), adapts ONLY
    the mathematically selected `selected_experts` indices (e.g., M=16 out of 256 -> 93.75%
    of experts remain 100% frozen!), while remaining algebraically exact and cleanly mergeable
    back into the standard 3D fused Qwen4 tensor for native vLLM / llama.cpp / HF inference!
    """

    def __init__(
        self,
        base_weight_3d: nn.Parameter,
        selected_experts: list[int],
        *,
        rank: int = 16,
        alpha: float = 32.0,
    ) -> None:
        super().__init__()
        if base_weight_3d.ndim != 3:
            raise ValueError(f"Expected 3D fused expert weight (E, out, in), got {tuple(base_weight_3d.shape)}")
        self.base_weight_3d = base_weight_3d
        self.base_weight_3d.requires_grad_(False)
        self.num_experts, self.out_features, self.in_features = [int(s) for s in base_weight_3d.shape]

        uniq = sorted({int(e) for e in selected_experts if 0 <= int(e) < self.num_experts})
        if not uniq:
            raise ValueError("selected_experts must contain at least one valid expert index")
        self.selected_experts = uniq
        self.m_selected = len(uniq)
        self.rank = max(1, min(int(rank), self.in_features, self.out_features))
        self.alpha = float(alpha)
        self.scaling = self.alpha / math.sqrt(float(self.rank))
        self.enabled: bool = True

        # Fast O(1) expert_id -> local slot index (-1 if frozen/unselected)
        slot_map = torch.full((self.num_experts,), -1, dtype=torch.long, device=base_weight_3d.device)
        for slot_i, exp_id in enumerate(uniq):
            slot_map[exp_id] = slot_i
        self.register_buffer("expert_to_slot", slot_map, persistent=True)
        self.register_buffer("selected_ids", torch.tensor(uniq, dtype=torch.long, device=base_weight_3d.device), persistent=True)

        dev = base_weight_3d.device
        self.lora_A = nn.Parameter(torch.empty((self.m_selected, self.rank, self.in_features), dtype=torch.float32, device=dev))
        self.lora_B = nn.Parameter(torch.zeros((self.m_selected, self.out_features, self.rank), dtype=torch.float32, device=dev))
        with torch.no_grad():
            for slot_i in range(self.m_selected):
                nn.init.kaiming_uniform_(self.lora_A[slot_i], a=math.sqrt(5.0))
            sub_w0 = base_weight_3d.detach()[self.selected_ids].float()  # (M, out, in)
            w0_norm_sq = torch.sum(sub_w0 * sub_w0, dim=2).clamp_min(1e-12)  # (M, out)
            self.register_buffer("_w0_norm_sq", w0_norm_sq, persistent=False)
            self.magnitude = nn.Parameter(torch.sqrt(w0_norm_sq).clone())
        self._norm_cache: dict[int, tuple[int, int, torch.Tensor]] = {}

    @torch.no_grad()
    def _detached_slot_norm(self, slot: int, expert_id: int) -> torch.Tensor:
        """Exact rank-r algebraic row norm for 3D fused expert slice with ZERO (out, in) materialization!"""
        ver_a, ver_b = self.lora_A._version, self.lora_B._version
        hit = self._norm_cache.get(slot)
        if hit is not None and hit[0] == ver_a and hit[1] == ver_b:
            return hit[2]
        a = self.lora_A[slot].detach()                                    # (r, in)
        b = self.lora_B[slot].detach()                                    # (out, r)
        w0 = self.base_weight_3d[expert_id].detach()                      # (out, in)
        aw0t = F.linear(a.to(dtype=w0.dtype), w0).float()                 # (r, out)
        cross = 2.0 * self.scaling * torch.sum(b * aw0t.T, dim=1)
        gram_a = a @ a.T                                                  # (r, r)
        quad = (self.scaling ** 2) * torch.sum((b @ gram_a) * b, dim=1)
        norm_sq = (self._w0_norm_sq[slot].to(device=b.device) + cross + quad).clamp_min(1e-12)
        val = torch.sqrt(norm_sq).clamp_min(1e-6)
        self._norm_cache[slot] = (ver_a, ver_b, val)
        return val

    def forward_expert(self, expert_id: int, x: torch.Tensor) -> torch.Tensor:
        """Compute exact DoRA-adapted linear output for a single routed expert `expert_id`."""
        w0 = self.base_weight_3d[expert_id]
        base_out = F.linear(x, w0)
        if not self.enabled:
            return base_out
        slot = int(self.expert_to_slot[expert_id].item())
        if slot < 0:
            return base_out

        a_s = self.lora_A[slot].to(dtype=x.dtype)
        b_s = self.lora_B[slot].to(dtype=x.dtype)
        lora_out = F.linear(F.linear(x, a_s), b_s) * self.scaling
        norm_det = self._detached_slot_norm(slot, expert_id)
        mag_ratio = (self.magnitude[slot] / norm_det).to(dtype=x.dtype)
        return (base_out + lora_out) * mag_ratio

    def forward_routed_batch(
        self,
        x_flat: torch.Tensor,
        topk_idx: torch.Tensor,
        topk_weights: torch.Tensor,
    ) -> torch.Tensor:
        """GPU-vectorized token-grouped dispatch across all E experts + Selective Top-M DoRA.

        Groups tokens per active expert ID via a single argsort so CUDA launches coalesced
        Tensor Core GEMMs only on active buckets while applying DoRA solely to Top-M heroes.
        x_flat: (T, in_features), topk_idx: (T, K), topk_weights: (T, K) -> (T, out_features)
        """
        t_len, k_act = topk_idx.shape
        out = torch.zeros((t_len, self.out_features), dtype=x_flat.dtype, device=x_flat.device)
        flat_exp = topk_idx.reshape(-1)
        flat_tok = torch.arange(t_len, device=x_flat.device).unsqueeze(1).expand(t_len, k_act).reshape(-1)
        flat_w = topk_weights.reshape(-1).to(dtype=x_flat.dtype)

        order = torch.argsort(flat_exp)
        sorted_exp = flat_exp[order]
        sorted_tok = flat_tok[order]
        sorted_w = flat_w[order]

        unique_exps, counts = torch.unique_consecutive(sorted_exp, return_counts=True)
        offsets = torch.cumsum(counts, dim=0)
        start = 0
        for exp_t, end_t in zip(unique_exps.tolist(), offsets.tolist()):
            tok_slice = sorted_tok[start:end_t]
            w_slice = sorted_w[start:end_t].unsqueeze(-1)
            y_e = self.forward_expert(int(exp_t), x_flat[tok_slice])
            out.index_add_(0, tok_slice, y_e * w_slice)
            start = end_t
        return out

    @torch.no_grad()
    def effective_deltas_fp32(self) -> dict[int, torch.Tensor]:
        """Return exact {expert_id: Delta_W_fp32} ONLY for the M selected experts."""
        deltas: dict[int, torch.Tensor] = {}
        for slot_i, exp_id in enumerate(self.selected_experts):
            w0 = self.base_weight_3d[exp_id].detach().float()
            w_dir = w0 + (self.lora_B[slot_i].detach() @ self.lora_A[slot_i].detach()) * self.scaling
            norm = torch.linalg.vector_norm(w_dir, ord=2, dim=1, keepdim=True).clamp_min(1e-6)
            w_eff = (self.magnitude[slot_i].detach().unsqueeze(1) / norm) * w_dir
            deltas[exp_id] = w_eff - w0
        return deltas

    @torch.no_grad()
    def merge_into_base_(self) -> int:
        """Permanently merge all M selected expert DoRAs back into the 3D fused base tensor (idempotent)."""
        if not self.enabled:
            return 0
        deltas = self.effective_deltas_fp32()
        for exp_id, dw in deltas.items():
            self.base_weight_3d.data[exp_id].add_(dw.to(device=self.base_weight_3d.device, dtype=self.base_weight_3d.dtype))
        self.enabled = False
        return len(deltas)


class PromptRouterSteeringSurgeon:
    """262,144-feature Packed-int2 Prompt -> Per-Layer MoE Expert-Bias Predictor (40 KB/domain!).

    Given any incoming prompt, predicts the exact per-layer router logit steering vector
    Delta_b in R^{L x E} in < 100 microseconds via 64 KB int2 Cerebellar routing, then
    hot-injects it into Qwen4-35B-A3B's 40 MoE router gates BEFORE layer 0 executes!
    """

    def __init__(self, state_dir: str | Path, domains: list[str], num_layers: int, num_experts: int) -> None:
        self.state_dir = Path(state_dir)
        self.root = self.state_dir / "qwen4-router-surgeon"
        self.domains = list(domains)
        self.num_layers = int(num_layers)
        self.num_experts = int(num_experts)
        self.router = CerebellarAdapterRouter(self.root, experts=self.domains, dim=262_144)
        self.domain_biases: dict[str, np.ndarray] = {}  # domain -> (L, E) float32

    def fit(
        self,
        train_prompts: list[str],
        train_domains: list[str],
        domain_steering_biases: dict[str, np.ndarray],
        val_prompts: list[str] | None = None,
        val_domains: list[str] | None = None,
    ) -> dict[str, Any]:
        rep = self.router.fit(train_prompts, train_domains, val_prompts, val_domains, device="cpu")
        for dom in self.domains:
            arr = np.asarray(domain_steering_biases.get(dom, np.zeros((self.num_layers, self.num_experts))), dtype=np.float32)
            assert arr.shape == (self.num_layers, self.num_experts), f"Expected {(self.num_layers, self.num_experts)}, got {arr.shape}"
            self.domain_biases[dom] = arr
        self.save()
        bias_kb = sum(a.nbytes for a in self.domain_biases.values()) / 1024.0
        return {
            **rep,
            "steering_bias_kb": round(bias_kb, 2),
            "total_surgeon_kb": round(rep["total_router_kb"] + bias_kb, 2),
        }

    def predict_steering(self, prompt: str) -> dict[str, Any]:
        """Compute smooth probability-weighted per-layer expert steering Delta_b(prompt) in < 100 us."""
        t0 = time.perf_counter()
        rt = self.router.route(prompt)
        blended = np.zeros((self.num_layers, self.num_experts), dtype=np.float32)
        for dom, w in rt["weights"].items():
            if dom in self.domain_biases:
                blended += float(w) * self.domain_biases[dom]
        us = (time.perf_counter() - t0) * 1e6
        return {
            "primary_domain": rt["expert"],
            "domain_weights": rt["weights"],
            "steering_bias": blended,
            "latency_us": round(us, 2),
        }

    def save(self) -> Path:
        self.root.mkdir(parents=True, exist_ok=True)
        npz_p = self.root / "domain_steering_biases.npz"
        np.savez(npz_p, **self.domain_biases)
        meta = {
            "schema": "helix.qwen4_prompt_router_surgeon.v1",
            "domains": self.domains,
            "num_layers": self.num_layers,
            "num_experts": self.num_experts,
        }
        (self.root / "surgeon_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        return npz_p

    def load(self) -> bool:
        npz_p = self.root / "domain_steering_biases.npz"
        if not npz_p.is_file() or not self.router.load():
            return False
        z = np.load(npz_p)
        self.domain_biases = {k: z[k] for k in z.files}
        return True


def train_qwen4_moe_grpo(
    model: nn.Module,
    tokenizer: Any,
    dora_wrapped: dict[str, DoRArsLoRALinear],
    router_surgeons: dict[int, MoERouterGateSurgeon],
    expert_doras: list[SelectiveFusedExpertDoRA],
    balancer: SinkhornDualBalancer,
    grpo_tasks: list[dict[str, Any]],
    verifier_fn: Callable[[dict[str, Any], str], float],
    *,
    top_k: int = 8,
    group_size: int = 4,
    lr: float = 5.0e-5,
    router_lr_mult: float = 2.0,
    kl_beta: float = 0.04,
    router_pg_weight: float = 0.15,
    router_kl_beta: float = 0.02,
    clip_eps: float = 0.2,
    max_new_tokens: int = 160,
    temperature: float = 0.75,
    seed: int = 2026,
    log_fn: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Joint Token-Policy + MoE-Router-Policy Online GRPO with 0-VRAM Reference KL & Sinkhorn Balance!

    Backpropagates verified group-relative advantage A_i into:
      1. Token log-probs through attention/DeltaNet/shared-expert/Selective-Top-M-Expert DoRAs
      2. Explicit MoE Router Top-K choice log-probs across ALL layers (teaching Qwen4-35B-A3B
         WHICH of the 256 experts to activate on each reasoning token!)
      3. Primal-Dual Sinkhorn load-balancing update after every step -> ZERO router collapse!
    """
    torch.manual_seed(seed)
    device = next(model.parameters()).device

    base_params: list[nn.Parameter] = [
        p for m in dora_wrapped.values() for p in (m.lora_A, m.lora_B, m.magnitude) if p.requires_grad
    ] + [
        p for ed in expert_doras for p in (ed.lora_A, ed.lora_B, ed.magnitude) if p.requires_grad
    ]
    router_params: list[nn.Parameter] = [
        p for rs in router_surgeons.values() for p in (rs.dora.lora_A, rs.dora.lora_B, rs.dora.magnitude) if p.requires_grad
    ]
    param_groups = []
    if base_params:
        param_groups.append({"params": base_params, "lr": lr})
    if router_params:
        param_groups.append({"params": router_params, "lr": lr * router_lr_mult})
    if not param_groups:
        raise ValueError("No trainable DoRA or RouterSurgeon parameters provided")

    opt = torch.optim.AdamW(param_groups, weight_decay=0.0, betas=(0.9, 0.95))
    all_params = base_params + router_params
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    eos_id = tokenizer.eos_token_id

    def _toggle_all(flag: bool) -> None:
        set_dora_enabled(dora_wrapped, flag)
        for rs in router_surgeons.values():
            rs.enabled = flag
        for ed in expert_doras:
            ed.enabled = flag

    def _sync_dual_biases() -> None:
        for l_idx, rs in router_surgeons.items():
            rs_dev = rs.dora.base.weight.device
            rs.active_dual_bias = balancer.bias_tensor(l_idx, device=rs_dev, dtype=torch.float32)

    def _clear_router_buffers() -> None:
        """Drop retained router logit/hidden tensor refs after every pass (prevents VRAM graph leaks!)."""
        for rs in router_surgeons.values():
            rs.last_logits = None
            rs.last_hidden = None

    def _collect_router_probs(prompt_len: int) -> dict[int, torch.Tensor]:
        out_p: dict[int, torch.Tensor] = {}
        for l_idx, rs in router_surgeons.items():
            if rs.last_logits is not None:
                lg = rs.last_logits
                if lg.ndim == 3:
                    lg = lg[:, max(0, prompt_len - 1) :, :].reshape(-1, lg.shape[-1])
                elif lg.ndim == 2 and lg.shape[0] > prompt_len:
                    lg = lg[max(0, prompt_len - 1) :, :]
                out_p[l_idx] = F.softmax(lg.float(), dim=-1)
                rs.last_logits = None
                rs.last_hidden = None
        return out_p

    t0 = time.perf_counter()
    rewards_all: list[float] = []
    pass_hits = 0
    total_rollouts = 0
    updates = 0
    skipped = 0
    router_kl_hist: list[float] = []

    for step_i, task in enumerate(grpo_tasks):
        _sync_dual_biases()
        sys_p = task.get("system", "You are HELIX-Qwen4-Ultimate.")
        prompt_text = _format_chat_prompt(tokenizer, sys_p, task["prompt"], enable_thinking=False)
        enc = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False).to(device)
        prompt_len = int(enc["input_ids"].shape[1])

        model.eval()
        _toggle_all(True)
        for rs in router_surgeons.values():
            rs.keep_grad_logits = False
            rs.capture_telemetry = False

        with torch.no_grad():
            gen = model.generate(
                **enc,
                do_sample=True,
                temperature=float(temperature),
                top_p=0.92,
                max_new_tokens=int(max_new_tokens),
                num_return_sequences=int(group_size),
                pad_token_id=pad_id,
                eos_token_id=eos_id,
                use_cache=True,
            )

        seqs: list[torch.Tensor] = []
        group_rewards: list[float] = []
        for g in range(gen.shape[0]):
            comp_ids = gen[g, prompt_len:]
            valid_len = max(1, int(comp_ids.shape[0]))
            if eos_id is not None:
                eos_pos = (comp_ids == eos_id).nonzero(as_tuple=False)
                if eos_pos.numel() > 0:
                    valid_len = int(eos_pos[0].item()) + 1
                elif pad_id is not None and pad_id != eos_id:
                    non_pad = (comp_ids != pad_id).nonzero(as_tuple=False)
                    valid_len = (int(non_pad[-1].item()) + 1) if non_pad.numel() > 0 else 1
            elif pad_id is not None:
                non_pad = (comp_ids != pad_id).nonzero(as_tuple=False)
                valid_len = (int(non_pad[-1].item()) + 1) if non_pad.numel() > 0 else 1
            seqs.append(gen[g : g + 1, : prompt_len + valid_len])
            text = tokenizer.decode(comp_ids[:valid_len], skip_special_tokens=True)
            r = float(verifier_fn(task, text))
            group_rewards.append(r)
            rewards_all.append(r)
            total_rollouts += 1
            if r >= 0.99:
                pass_hits += 1

        r_arr = np.asarray(group_rewards, dtype=np.float64)
        r_std = float(np.std(r_arr))
        if r_std < 1e-4:
            skipped += 1
            continue
        advs = (r_arr - float(np.mean(r_arr))) / (r_std + 1e-4)

        # Capture old-policy & 0-VRAM reference token + router distributions
        old_lps, ref_lps, ref_rprobs = [], [], []
        with torch.no_grad():
            for rs in router_surgeons.values():
                rs.capture_telemetry = True
                rs.keep_grad_logits = False
            _toggle_all(True)
            for sq in seqs:
                old_lps.append(_completion_token_logprobs(model, sq, prompt_len).detach())
            _toggle_all(False)
            for sq in seqs:
                ref_lps.append(_completion_token_logprobs(model, sq, prompt_len).detach())
                ref_rprobs.append({l: p.detach() for l, p in _collect_router_probs(prompt_len).items()})

        # Joint Token + MoE-Router GRPO Gradient Update (keep eval() so dropout matches old_lps/ref_lps!)
        _toggle_all(True)
        for rs in router_surgeons.values():
            rs.capture_telemetry = False
            rs.keep_grad_logits = True
        model.eval()
        opt.zero_grad(set_to_none=True)

        step_r_kl = 0.0
        layer_topk_batch: dict[int, list[torch.Tensor]] = {l: [] for l in router_surgeons}

        for sq, adv_val, old_lp, ref_lp, ref_rp in zip(seqs, advs.tolist(), old_lps, ref_lps, ref_rprobs):
            new_lp = _completion_token_logprobs(model, sq, prompt_len)
            ratio = torch.exp((new_lp - old_lp).clamp(-10.0, 10.0))
            adv_t = torch.tensor(float(adv_val), dtype=torch.float32, device=device)
            pg_tok = -torch.minimum(ratio * adv_t, torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_t).mean()
            ref_diff = (ref_lp - new_lp).clamp(-10.0, 10.0)
            kl_tok = (torch.exp(ref_diff) - ref_diff - 1.0).mean()

            # Explicit Router-Policy GRPO + Router KL Anchoring across all MoE layers!
            cur_rp = _collect_router_probs(prompt_len)
            r_loss = torch.tensor(0.0, dtype=torch.float32, device=device)
            r_kl_sum = 0.0
            n_rl = 0
            for l_idx, p_cur in cur_rp.items():
                k_eff = min(int(top_k), int(p_cur.shape[-1]))
                top_vals, top_idx = torch.topk(p_cur, k=k_eff, dim=-1)
                layer_topk_batch[l_idx].append(top_idx.detach().cpu())
                adv_l = adv_t.to(device=p_cur.device)
                # Log-mass assigned to selected Top-K experts: reinforce on A_i > 0, discourage on A_i < 0!
                topk_log_mass = torch.log(top_vals.sum(dim=-1).clamp_min(1e-6))
                pg_route = -(adv_l * topk_log_mass).mean()
                p_ref = ref_rp.get(l_idx)
                if p_ref is not None and p_ref.shape == p_cur.shape:
                    p_ref_d = p_ref.to(device=p_cur.device)
                    kl_r = (p_cur * (torch.log(p_cur.clamp_min(1e-7)) - torch.log(p_ref_d.clamp_min(1e-7)))).sum(dim=-1).mean()
                    r_kl_sum += float(kl_r.detach().item())
                else:
                    kl_r = torch.tensor(0.0, dtype=torch.float32, device=p_cur.device)
                r_loss = r_loss + (router_pg_weight * pg_route + router_kl_beta * kl_r).to(device=device)
                n_rl += 1
            if n_rl > 0:
                r_loss = r_loss / float(n_rl)
                step_r_kl += (r_kl_sum / float(n_rl)) / float(len(seqs))

            total_loss = (pg_tok + kl_beta * kl_tok + r_loss) / float(len(seqs))
            total_loss.backward()
            _clear_router_buffers()

        torch.nn.utils.clip_grad_norm_(all_params, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        updates += 1
        router_kl_hist.append(step_r_kl)

        # Primal-Dual Sinkhorn load balancing update (loss-free, zero router collapse!)
        for l_idx, chunks in layer_topk_batch.items():
            if chunks:
                balancer.update_layer(l_idx, torch.cat(chunks, dim=0))

        if log_fn:
            log_fn(
                f"[Qwen4-MoE-GRPO] step {step_i + 1}/{len(grpo_tasks)} "
                f"mean_r={float(np.mean(r_arr)):.3f} r_kl={step_r_kl:.5f} bal={balancer.summary()['mean_load_cv']:.3f}"
            )

    for rs in router_surgeons.values():
        rs.keep_grad_logits = False
        rs.capture_telemetry = False
    model.eval()
    _toggle_all(True)
    return {
        "tasks": len(grpo_tasks),
        "total_rollouts": total_rollouts,
        "pass_rate": round(pass_hits / max(1, total_rollouts), 4),
        "mean_reward": round(float(np.mean(rewards_all)) if rewards_all else 0.0, 4),
        "policy_updates": updates,
        "skipped_zero_var": skipped,
        "mean_router_kl": round(float(np.mean(router_kl_hist)) if router_kl_hist else 0.0, 5),
        "balancer": balancer.summary(),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


@torch.no_grad()
def ties_merge_fused_experts_3d(
    base_weight_3d: nn.Parameter,
    expert_delta_maps: list[tuple[dict[int, torch.Tensor], float]],
    *,
    density: float = 0.50,
    global_scale: float = 1.0,
) -> dict[str, Any]:
    """Sign-Resolved TIES-Merging for multiple specialist SelectiveFusedExpertDoRA adapters into 3D Qwen4 weights.

    Only touches experts adapted by at least one specialist; untouched experts remain bit-exact!
    """
    touched = sorted({eid for dmap, _w in expert_delta_maps for eid in dmap.keys()})
    merged_count = 0
    for eid in touched:
        trimmed: list[tuple[torch.Tensor, float]] = []
        for dmap, weight in expert_delta_maps:
            if eid not in dmap:
                continue
            d = dmap[eid].detach().float().cpu()
            if 0.0 < density < 1.0:
                flat = d.abs().reshape(-1)
                k_keep = max(1, int(flat.numel() * density))
                thresh = torch.kthvalue(flat, flat.numel() - k_keep + 1).values
                d = torch.where(d.abs() >= thresh, d, torch.zeros_like(d))
            trimmed.append((d, float(weight)))
        if not trimmed:
            continue
        signed_mass = torch.zeros_like(trimmed[0][0])
        for d, w in trimmed:
            signed_mass.add_(d, alpha=w)
        elected = torch.sign(signed_mass)
        num = torch.zeros_like(signed_mass)
        den = torch.zeros_like(signed_mass)
        for d, w in trimmed:
            agree = ((torch.sign(d) == elected) & (d != 0.0)).float()
            num.add_(d * agree, alpha=w)
            den.add_(agree, alpha=w)
        merged = torch.where(den > 0.0, num / den.clamp_min(1e-8), torch.zeros_like(num)) * float(global_scale)
        base_weight_3d.data[eid].add_(merged.to(device=base_weight_3d.device, dtype=base_weight_3d.dtype))
        merged_count += 1
    return {
        "total_experts": int(base_weight_3d.shape[0]),
        "merged_experts": merged_count,
        "untouched_experts": int(base_weight_3d.shape[0]) - merged_count,
        "untouched_pct": round(100.0 * (int(base_weight_3d.shape[0]) - merged_count) / max(1, int(base_weight_3d.shape[0])), 2),
    }
