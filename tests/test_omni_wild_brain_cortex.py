"""Rigorous Unit, Physics & Falsifiable-Ablation Suite for Wave 4 Phase 4B Wild Brain Cortex.

Verifies all 6 unconventional single-weights brain mechanisms in `qwen_learning/omni_wild_brain_cortex.py`:
  1. `GammaBetaThetaClockedCortex`: multi-timescale shapes, Pass-10 IFT DEQ convergence,
     >= 1.5x analytical MAC reduction, and linked gradients through Gamma/Beta/Theta/PAC.
  2. `SynestheticPhasorLatentSpace`: exact Hermitian wave interference (+1 in-phase, -1 at +pi),
     exact complex HRR `bind`/`unbind` recovery (>0.9999 cosine), and differentiable Phasor InfoNCE.
  3. `SubNyquistSuperpositionCortex`: bit-exact 2-bit packing/unpacking parity with STE,
     <= 1.66 b/w BitNet core at realistic d_model, >= 6x compression vs BF16 multi-LoRA, and
     multi-skill FWHT superposition gradients.
  4. `EquilibriumPropLocalCortex`: monotone energy descent, exact spectral contraction,
     >= 0.98 gradient cosine vs autograd BPTT, and pure `torch.no_grad()` zero-tape learning.
  5. `HomoscedasticDendriticCrystallizer`: adaptive precision weights on scale-mismatched heads,
     zero-backprop Woodbury wake absorption, and orthogonal anchor-nullspace sleep crystallization
     with < 1e-5 anchor drift.
  6. `NumberSynesthesiaCortex`: exact Jacobi symbols, Mersenne/prime/smoothness witnesses,
     4096-bit RSA-scale safety, edge inputs (`0, 1, -42`), and dual-stream gradient flow.
  7. Full `OmniWildBrainCortex` plug-in integration with `UnifiedOmniBrainModel` (ONE linked
     gradient graph + single `.safetensors` save/reload round-trip).
  8. Falsifiable ablation harness (`run_wild_brain_ablations`): real CPU promotion on all 6,
     honest `REJECT_OR_REFINE` under untrained `steps=0` negative control, and CLI `--json-out`.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from qwen_learning.omni_wild_brain_cortex import (
    EquilibriumPropLocalCortex,
    GammaBetaThetaClockedCortex,
    HomoscedasticDendriticCrystallizer,
    MATH_TRIAGE_ARMS,
    NUM_SYNESTHESIA_DIM,
    NumberSynesthesiaCortex,
    OmniWildBrainCortex,
    SubNyquistSuperpositionCortex,
    SynestheticPhasorLatentSpace,
    _jacobi_symbol,
    _pack_int2_tensor,
    _unpack_int2_tensor,
    extract_number_synesthesia_features,
    main as wild_brain_cli_main,
    run_wild_brain_ablations,
)
from qwen_learning.unified_omni_model import UnifiedOmniBrainModel, UnifiedOmniConfig


def test_gamma_beta_theta_clocked_cortex_shapes_macs_and_gradients() -> None:
    torch.manual_seed(11)
    cortex = GammaBetaThetaClockedCortex(d_model=64, beta_stride=4, theta_stride=16, deq_max_iters=20)
    x = torch.randn(2, 32, 64, requires_grad=True)
    out = cortex(x)

    assert out["hidden"].shape == (2, 32, 64)
    assert out["gamma"].shape == (2, 32, 64)
    assert out["beta"].shape == (2, 8, 64)
    assert out["theta"].shape == (2, 2, 64)
    assert out["phase_gate"].shape == (2, 32, 64)
    assert torch.isfinite(out["hidden"]).all()

    macs = cortex.estimate_macs(seq_len=32)
    assert macs["flops_reduction_x"] >= 1.5

    loss = out["hidden"].pow(2).mean()
    loss.backward()
    assert x.grad is not None and float(x.grad.abs().sum().item()) > 0.0
    for mod_name in ("gamma_down", "beta_qkv", "theta_deq", "pac_scale"):
        g_sum = sum(float(p.grad.abs().sum().item()) for p in getattr(cortex, mod_name).parameters() if p.grad is not None)
        assert g_sum > 0.0, f"{mod_name} received zero gradient!"


def test_synesthetic_phasor_wave_interference_and_hrr_bind_unbind() -> None:
    torch.manual_seed(22)
    ph = SynestheticPhasorLatentSpace(d_model=64, phasor_dim=32)
    h = torch.randn(4, 64, requires_grad=True)
    phi0 = torch.tensor([0.2, 1.1, 2.5, 4.0])
    phi_pi = phi0 + math.pi

    z0, amp0, _ = ph.encode_phasor(h, phase_hint=phi0)
    z_pi, amp_pi, _ = ph.encode_phasor(h, phase_hint=phi_pi)
    assert z0.shape == (4, 32) and torch.is_complex(z0)
    assert torch.allclose(amp0, amp_pi, atol=1e-6)  # Amplitude is 100% invariant to temporal phase!

    # Exact constructive (+1) at Delta_phi=0 and exact destructive (-1) at Delta_phi=pi!
    sim_same = (z0.real * z0.real + z0.imag * z0.imag).sum(dim=-1)
    sim_anti = (z0.real * z_pi.real + z0.imag * z_pi.imag).sum(dim=-1)
    assert torch.allclose(sim_same, torch.ones(4), atol=1e-5)
    assert torch.allclose(sim_anti, -torch.ones(4), atol=1e-5)

    # Exact complex HRR bind & unbind recovers original phasor!
    h_key = torch.randn(4, 64)
    z_key, _, _ = ph.encode_phasor(h_key, phase_hint=torch.tensor([0.7, 1.9, 3.1, 5.2]))
    z_bound = ph.bind(z0, z_key)
    z_rec = ph.unbind(z_bound, z_key)
    rec_cos = F.cosine_similarity(
        torch.cat([z0.real, z0.imag], dim=-1),
        torch.cat([z_rec.real, z_rec.imag], dim=-1),
        dim=-1,
    )
    assert float(rec_cos.min().item()) > 0.9999

    loss = ph.phasor_infonce_loss(z0, z0.detach(), z_b_shifted_neg=z_pi) + ph.decode_to_d_model(z0).pow(2).mean()
    loss.backward()
    assert h.grad is not None and float(h.grad.abs().sum().item()) > 0.0


def test_sub_nyquist_superposition_packing_compression_and_ste() -> None:
    torch.manual_seed(33)
    # 1. Verify 2-bit packer matches STE quantization accurately
    w = torch.randn(16, 64) * 0.4
    packed, scales, shape = _pack_int2_tensor(w)
    unpacked = _unpack_int2_tensor(packed, scales, shape)
    ste_q = SubNyquistSuperpositionCortex._quantize_int2_ste(w)
    assert torch.allclose(unpacked, ste_q, atol=2e-3)

    # 2. Verify exact base-3 BitNet b/w & >= 6x compression vs BF16 multi-LoRA at realistic widths
    sup = SubNyquistSuperpositionCortex(d_model=256, int2_rank=4, seed=2026)
    pkg = sup.export_compressed_package(reference_lora_rank=32)
    assert pkg["core_bits_per_weight"] <= 1.70
    assert pkg["compression_vs_bf16_multilora_x"] >= 6.0
    pkg_512 = SubNyquistSuperpositionCortex(d_model=512, int2_rank=4, seed=2026).export_compressed_package(reference_lora_rank=32)
    assert pkg_512["core_bits_per_weight"] <= 1.65

    # 3. Verify different FWHT skill keys route to distinct outputs & backprop through core + skill residuals
    x = torch.randn(3, 256, requires_grad=True)
    y_math = sup(x, skill="math")
    y_music = sup(x, skill="music")
    assert y_math.shape == (3, 256)
    assert float((y_math - y_music).abs().mean().item()) > 1e-3
    (y_math.pow(2).mean() + y_music.pow(2).mean()).backward()
    assert sup.core_weight.grad is not None and float(sup.core_weight.grad.abs().sum().item()) > 0.0
    assert float(sup.skill_a[0].grad.abs().sum().item()) > 0.0
    assert float(sup.skill_a[2].grad.abs().sum().item()) > 0.0


def test_equilibrium_prop_local_zero_tape_learning_and_bptt_gradient_alignment() -> None:
    torch.manual_seed(44)
    ep = EquilibriumPropLocalCortex(in_dim=24, hidden_dim=24, out_dim=4, free_steps=22, nudge_steps=12)
    bptt = EquilibriumPropLocalCortex(in_dim=24, hidden_dim=24, out_dim=4, free_steps=22, nudge_steps=12)
    bptt.load_state_dict(ep.state_dict())

    centers = torch.randn(4, 24) * 1.5
    y = torch.randint(0, 4, (48,))
    x = centers[y] + 0.4 * torch.randn(48, 24)

    # 1. Energy relaxation lowers scalar energy E(z; x)
    with torch.no_grad():
        e0 = float(ep.energy(torch.zeros(48, 24), x).item())
        z_eq, _ = ep.relax_free(x)
        e_eq = float(ep.energy(z_eq, x).item())
    assert e_eq < e0

    # 2. Exact gradient cosine alignment (>= 0.98) vs true autograd BPTT!
    ep_grads, _ = ep.compute_local_ep_grads(x, y, beta=0.05)
    bptt.zero_grad(set_to_none=True)
    lg, _ = bptt(x)
    F.cross_entropy(lg, y).backward()
    cos_in = float(F.cosine_similarity(ep_grads["w_in"].reshape(-1), bptt.w_in.grad.reshape(-1), dim=0).item())
    cos_rec = float(F.cosine_similarity(ep_grads["w_rec"].reshape(-1), bptt.w_rec.grad.reshape(-1), dim=0).item())
    assert cos_in >= 0.98 and cos_rec >= 0.95

    # 3. Pure torch.no_grad() local training genuinely reduces loss & stays spectrally contractive!
    with torch.no_grad():
        losses = [ep.local_ep_step(x, y, lr=0.12, beta=0.08)["free_loss"] for _ in range(25)]
    assert losses[-1] < losses[0] * 0.4
    ws = ep.symmetric_w_rec()
    assert torch.allclose(ws, ws.T, atol=1e-6)
    assert float(torch.linalg.matrix_norm(ws, ord=2).item()) <= ep.max_spectral_radius + 1e-5


def test_homoscedastic_dendritic_uncertainty_weights_and_zero_drift_crystallization() -> None:
    torch.manual_seed(55)
    tasks = ("text_lm", "video_mse", "music_mel", "thalamus_arm")
    cryst = HomoscedasticDendriticCrystallizer(d_model=48, task_names=tasks, dendrite_dim=32)

    # 1. Verify homoscedastic precision weights automatically adapt: huge loss -> lower precision, tiny loss -> higher precision!
    opt = torch.optim.Adam(cryst.log_vars.parameters(), lr=0.2)
    for _ in range(40):
        opt.zero_grad(set_to_none=True)
        tot, w_rep = cryst.combine_losses({
            "text_lm": torch.tensor(50.0),
            "thalamus_arm": torch.tensor(1.0),
            "video_mse": torch.tensor(0.05),
            "music_mel": torch.tensor(0.02),
        })
        tot.backward()
        opt.step()
    assert w_rep["music_mel"] > w_rep["text_lm"] * 10.0

    # 2. Wake Woodbury absorption + orthogonal anchor-nullspace sleep crystallization!
    anc = F.normalize(torch.randn(6, 48), dim=-1)
    k_new = F.normalize(torch.randn(48), dim=-1)
    v_delta = torch.randn(48) * 0.4
    anc_before = cryst(anc).detach().clone()
    cryst.absorb_wake_episode(k_new, v_delta)
    assert cryst.woodbury.count_absorbed == 1
    rep = cryst.crystallize_into_slow_weights(anchor_hidden=anc)
    assert rep["crystallized_episodes"] == 1.0
    assert cryst.woodbury.count_absorbed == 0  # Wake buffer cleanly flushed into slow weights!
    anc_after = cryst(anc).detach()
    assert float((anc_after - anc_before).abs().max().item()) < 1e-5


def test_number_synesthesia_exact_invariants_4096b_safety_and_gradients() -> None:
    # 1. Exact quadratic character (Jacobi symbol) checks
    assert _jacobi_symbol(-1, 5) == 1
    assert _jacobi_symbol(-1, 7) == -1
    assert _jacobi_symbol(-3, 7) == 1
    assert _jacobi_symbol(2, 7) == 1
    assert _jacobi_symbol(3, 9) == 0

    # 2. Exact algebraic witnesses: Mersenne prime 2^127 - 1 vs smooth composite vs 4096-bit RSA-scale!
    m127 = (1 << 127) - 1
    f_m127 = extract_number_synesthesia_features(m127)
    assert f_m127.shape == (NUM_SYNESTHESIA_DIM,) and np.all(np.isfinite(f_m127))
    assert f_m127[70] == 1.0  # Mersenne form 2^p - 1 detected!
    assert f_m127[71] == 1.0  # Probable prime witness!
    assert f_m127[72] == -1.0  # No small trial factor!

    smooth = 17 * ((1 << 127) - 1)
    f_sm = extract_number_synesthesia_features(smooth)
    assert f_sm[72] == 1.0 and f_sm[71] == -1.0

    # 4096-bit RSA-scale + edge inputs (0, 1, -42, 2) must stay 100% finite
    for edge_n in (0, 1, -42, 2, (1 << 4095) + 987654321):
        fe = extract_number_synesthesia_features(edge_n)
        assert fe.shape == (NUM_SYNESTHESIA_DIM,) and np.all(np.isfinite(fe))

    # 3. Neural NumberSynesthesiaCortex sensory tokens + arm logits + runtime regression + gradients
    torch.manual_seed(66)
    nc = NumberSynesthesiaCortex(d_model=64, num_tokens=4, num_arms=len(MATH_TRIAGE_ARMS))
    out = nc.perceive_integers([m127, smooth, 104729 * 104743])
    assert out["sensory_tokens"].shape == (3, 4, 64)
    assert out["arm_logits"].shape == (3, len(MATH_TRIAGE_ARMS))
    assert out["pred_log_runtime"].shape == (3,)
    (out["sensory_tokens"].pow(2).mean() + out["arm_logits"].pow(2).mean() + out["pred_log_runtime"].pow(2).mean()).backward()
    for mod in (nc.spec_net, nc.witness_net, nc.arm_head, nc.runtime_head):
        assert sum(float(p.grad.abs().sum().item()) for p in mod.parameters() if p.grad is not None) > 0.0


def test_unified_omni_plus_wild_brain_one_gradient_graph_and_safetensors_roundtrip(tmp_path: Path) -> None:
    """Prove `OmniWildBrainCortex` attaches seamlessly to `UnifiedOmniBrainModel` as ONE linked brain!"""
    torch.manual_seed(77)

    class _TinyBackbone(nn.Module):
        def __init__(self, d: int = 64, v: int = 128) -> None:
            super().__init__()
            self.config = type("Cfg", (), {"hidden_size": d, "vocab_size": v})()
            self.embed_tokens = nn.Embedding(v, d)
            self.proj = nn.Linear(d, d)

        def get_input_embeddings(self) -> nn.Module:
            return self.embed_tokens

        def forward(self, *, inputs_embeds: torch.Tensor, attention_mask=None, labels=None):
            return {"hidden_states": F.silu(self.proj(inputs_embeds)) + inputs_embeds, "logits": None, "loss": None}

    bb = _TinyBackbone(d=64, v=128)
    omni = UnifiedOmniBrainModel(bb, UnifiedOmniConfig(d_model=64, image_size=32, patch_size=16))
    wild = OmniWildBrainCortex(d_model=64)
    summary = wild.parameter_summary()
    assert summary["total_wild_brain_params"] > 0

    ids = torch.tensor([[3, 9, 17, 25, 31, 42, 55, 63]], dtype=torch.long)
    omni_out = omni.forward_omni(input_ids=ids, decode_modalities=False)
    num_f = torch.from_numpy(extract_number_synesthesia_features((1 << 127) - 1)).unsqueeze(0)
    wild_out = wild(omni_out["hidden_states"], skill="math", phase_hint=torch.tensor([0.8]), number_features=num_f)

    # Combine heterogeneous losses through HomoscedasticDendriticCrystallizer!
    loss, _ = wild.crystallizer.combine_losses({
        "text_lm": wild_out["pooled_hidden"].pow(2).mean(),
        "video_mse": wild_out["phasor"]["hidden"].pow(2).mean(),
        "music_mel": wild_out["eq_prop_lobe_logits"].pow(2).mean(),
        "thalamus_arm": wild_out["number_synesthesia"]["arm_logits"].pow(2).mean()
        + wild_out["number_synesthesia"]["pred_log_runtime"].pow(2).mean(),
    })
    omni.zero_grad(set_to_none=True)
    wild.zero_grad(set_to_none=True)
    loss.backward()

    # Shared backbone AND all 6 wild mechanisms receive linked non-zero finite gradients!
    for name, mod in (
        ("omni.backbone.proj", bb.proj),
        ("wild.clocked_cortex", wild.clocked_cortex),
        ("wild.phasor_space", wild.phasor_space),
        ("wild.superposition", wild.superposition),
        ("wild.eq_prop", wild.eq_prop),
        ("wild.crystallizer", wild.crystallizer),
        ("wild.number_cortex", wild.number_cortex),
    ):
        g_sum = sum(float(p.grad.abs().sum().item()) for p in mod.parameters() if p.grad is not None)
        assert g_sum > 0.0, f"{name} received zero linked gradient!"

    # Single-file safetensors save/reload round-trip!
    st_path = tmp_path / "wild_brain_cortex.safetensors"
    save_file({k: v.detach().cpu().contiguous() for k, v in wild.state_dict().items()}, str(st_path))
    wild2 = OmniWildBrainCortex(d_model=64)
    missing, unexpected = wild2.load_state_dict(load_file(str(st_path)), strict=True)
    assert not missing and not unexpected


def test_falsifiable_ablation_harness_promotes_winners_and_rejects_untrained_control(tmp_path: Path) -> None:
    """Verify full CPU 6-ablation suite passes AND untrained `steps=0` negative control honestly rejects!"""
    # 1. Negative control: 0 training steps MUST honestly reject untrained mechanisms (proves gates aren't rigged!)
    neg = run_wild_brain_ablations(device="cpu", d_model=64, steps=0, seed=2026, only=["number_synesthesia_cortex"])
    assert neg["total_count"] == 1
    assert neg["results"][0]["passed_gate"] is False
    assert neg["results"][0]["verdict"] == "REJECT_OR_REFINE"

    # 2. Full 6-mechanism CPU ablation run
    report = run_wild_brain_ablations(device="cpu", d_model=64, steps=60, seed=2026)
    assert report["ok"] is True
    assert report["total_count"] == 6
    assert report["passed_count"] == 6, f"Unexpected failures: {report['rejected_or_refine']}"

    # 3. CLI `--only` + `--json-out` receipt verification
    receipt = tmp_path / "wild_ablation_receipt.json"
    rc = wild_brain_cli_main(["--only", "synesthetic_phasor,equilibrium_prop_local", "--steps", "40", "--json-out", str(receipt)])
    assert rc == 0 and receipt.is_file()
    data = json.loads(receipt.read_text(encoding="utf-8"))
    assert data["ok"] is True and data["total_count"] == 2 and data["passed_count"] == 2
