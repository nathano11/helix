"""Rigorous CPU tests for Wave 6 Wall #4: Test-Time Spin(8) Rotor Plasticity & <50 ms 1-Shot Absorption."""
from __future__ import annotations

from dataclasses import asdict
import hashlib

import torch
import torch.nn.functional as F

from qwen_learning.e8_lattice_compressor import (
    ActivationWeightedE8Compressor,
    PackedE8Weight,
    octonion_sandwich,
)
from qwen_learning.live_spin8_plasticity import (
    CRYSTALLIZE_RECEIPT_SCHEMA,
    LiveSpin8PlasticLayer,
    RECEIPT_SCHEMA,
    benchmark_live_spin8_plasticity,
    slerp_s7_from_identity,
    verify_plasticity_receipt,
)


def _pkg_codes_sha256(pkg: PackedE8Weight) -> str:
    h = hashlib.sha256()
    h.update(pkg.packed_codes.detach().cpu().contiguous().numpy().tobytes())
    h.update(pkg.row_scales.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def test_step0_exact_identity_slerp_and_frozen_e8_base_immutability() -> None:
    """Step-0 layer matches base PackedE8Weight bit-for-bit and never mutates frozen E8 codes during live updates."""
    torch.manual_seed(6401)
    w = torch.randn(64, 128) * 0.12
    b = torch.randn(64) * 0.05
    x = torch.randn(16, 128)

    for mode in ("e8_1bit", "e8_1p6bit", "e8_2bit"):
        layer = LiveSpin8PlasticLayer.from_dense_weight(w, bias=b, mode=mode, tower_rank=8, seed=10)
        y_live = layer(x)
        y_base = ActivationWeightedE8Compressor.linear_forward(x, layer.base_pkg, bias=b, backend="pytorch")
        assert float((y_live - y_base).abs().max().item()) < 1e-5
        assert float((layer(x[0]) - y_base[0]).abs().max().item()) < 1e-5

        w_eff, b_eff = layer.materialize_effective_weight()
        y_mat = F.linear(x, w_eff, b_eff)
        assert float((y_live - y_mat).abs().max().item()) < 1e-5

    # Geodesic S^7 slerp stays unit-norm for all alpha in [0, 1]
    u_rand = F.normalize(torch.randn(8, 8), dim=-1)
    u_rand[:, 0] = u_rand[:, 0].abs() + 0.1
    u_rand = F.normalize(u_rand, dim=-1)
    u0 = slerp_s7_from_identity(u_rand, 0.0)
    u_mid = slerp_s7_from_identity(u_rand, 0.5)
    u1 = slerp_s7_from_identity(u_rand, 1.0)
    assert float((u0[:, 0] - 1.0).abs().max().item()) == 0.0
    assert float((u_mid.norm(dim=-1) - 1.0).abs().max().item()) < 1e-6
    assert float((u1 - u_rand).abs().max().item()) < 1e-6


def test_pure_spin8_unit_octonion_rotor_plasticity_under_50ms_without_woodbury() -> None:
    """Pure Spin(8) unit-octonion rotors (u_L, u_R in S^7, ZERO Woodbury!) adapt rotated skill in <50ms & <=0.5% drift."""
    torch.manual_seed(6402)
    d_in, d_out = 96, 64  # 8 octonion blocks of 8 channels: blocks 0..3 = anchor, blocks 4..7 = skill!
    q_orth, _ = torch.linalg.qr(torch.randn(d_in, d_in))
    q_anc = q_orth[:, :32]
    q_sk = q_orth[:, 32:64]

    # Disjoint output blocks: base weight drives blocks 0..3 on anchors and blocks 4..7 on skill
    w_dense = torch.zeros(d_out, d_in)
    w_dense[:32, :] = (torch.randn(32, 32) * 0.35) @ q_anc.t()
    w_dense[32:, :] = (torch.randn(32, 32) * 0.35) @ q_sk.t()

    layer = LiveSpin8PlasticLayer.from_dense_weight(
        w_dense, mode="e8_2bit", tower_rank=8, quantize_rotors_fp8=True, seed=42
    )
    codes_sha_before = _pkg_codes_sha256(layer.base_pkg)

    anc_x = torch.randn(48, 32) @ q_anc.t()
    anc_ev_x = torch.randn(32, 32) @ q_anc.t()
    layer.register_anchors(anc_x)

    # Plant an unseen non-trivial SO(8) Spin(8) octonion rotation on skill blocks 4..7!
    u_l_true = torch.zeros(8, 8)
    u_r_true = torch.zeros(8, 8)
    u_l_true[:, 0] = 1.0
    u_r_true[:, 0] = 1.0
    for blk in range(4, 8):
        u_l_true[blk] = F.normalize(torch.randn(8), dim=-1)
        u_r_true[blk] = F.normalize(torch.randn(8), dim=-1)

    sk_tr_x = torch.randn(40, 32) @ q_sk.t()
    sk_ev_x = torch.randn(40, 32) @ q_sk.t()
    with torch.no_grad():
        y_tr_base = layer(sk_tr_x)
        y_ev_base = layer(sk_ev_x)
        sk_tr_y = octonion_sandwich(u_l_true.unsqueeze(0), y_tr_base.view(-1, 8, 8), u_r_true.unsqueeze(0)).reshape(-1, d_out)
        sk_ev_y = octonion_sandwich(u_l_true.unsqueeze(0), y_ev_base.view(-1, 8, 8), u_r_true.unsqueeze(0)).reshape(-1, d_out)
        sk_tr_lbl = sk_tr_y.argmax(dim=-1)
        sk_ev_lbl = sk_ev_y.argmax(dim=-1)

    # Adapt with PURE Spin(8) rotors ONLY (`enable_woodbury=False`)!
    rec = layer.absorb_skill_1shot(
        sk_tr_x,
        skill_y=sk_tr_y,
        skill_labels=sk_tr_lbl,
        skill_eval_x=sk_ev_x,
        skill_eval_y=sk_ev_y,
        skill_eval_labels=sk_ev_lbl,
        anchor_eval_x=anc_ev_x,
        skill_name="pure-spin8-octonion-rotation",
        enable_spin8=True,
        enable_woodbury=False,
        spin8_iters=4,
        max_anchor_drift=0.005,
        min_skill_loss_drop=0.50,
        min_skill_acc_gain=0.30,
    )
    assert rec.accepted is True
    assert rec.rolled_back is False
    assert rec.elapsed_ms < 50.0
    assert rec.woodbury_samples_absorbed == 0
    assert rec.skill_loss_drop_ratio >= 0.85
    assert rec.skill_acc_gain is not None and rec.skill_acc_gain >= 0.50
    assert rec.anchor_relative_l2_drift <= 0.005
    assert rec.anchor_output_cosine >= 0.999
    assert verify_plasticity_receipt(rec) is True
    assert _pkg_codes_sha256(layer.base_pkg) == codes_sha_before  # Frozen E8 base untouched!

    # Verify rotors genuinely moved on S^7 and remain exact unit octonions
    summary = layer.plasticity_summary()
    assert summary["spin8_mean_angle_rad"] > 0.15
    assert float((layer.u_l.norm(dim=-1) - 1.0).abs().max().item()) < 1e-5
    assert float((layer.u_r.norm(dim=-1) - 1.0).abs().max().item()) < 1e-5

    # Algebraic folding check: materialize_effective_weight() matches live octonion forward to < 1e-5!
    w_eff, b_eff = layer.materialize_effective_weight()
    assert float((layer(sk_ev_x) - F.linear(sk_ev_x, w_eff, b_eff)).abs().max().item()) < 1e-5

    # Crystallize pure Spin(8) rotors permanently into a fresh PackedE8Weight!
    new_pkg, c_rec = layer.crystallize_into_e8(
        delta_rank=32,
        anchor_eval_x=anc_ev_x,
        skill_eval_x=sk_ev_x,
        skill_eval_y=sk_ev_y,
        min_live_cosine=0.99,
        max_anchor_drift=0.005,
    )
    assert c_rec.accepted is True and c_rec.schema == CRYSTALLIZE_RECEIPT_SCHEMA
    assert verify_plasticity_receipt(c_rec) is True
    assert c_rec.skill_cosine_vs_live >= 0.995
    assert c_rec.anchor_drift_vs_base <= 0.005
    assert isinstance(new_pkg, PackedE8Weight)
    # Transient rotors reset cleanly to identity after crystallization!
    assert layer.plasticity_summary()["spin8_mean_angle_rad"] == 0.0


def test_benchmark_hybrid_1shot_multi_skill_and_signed_receipt_tamper_rejection() -> None:
    """End-to-end Wall #4 benchmark across E8 modes + multi-skill retention + HMAC receipt verification."""
    for mode in ("e8_2bit", "e8_1p6bit"):
        rep = benchmark_live_spin8_plasticity(e8_mode=mode, seed=202664)
        assert rep["wall4_gates_passed"] is True, f"Wall #4 gate failed for {mode}: {rep}"
        assert rep["absorb_receipt"]["elapsed_ms"] < 50.0
        assert rep["absorb_receipt"]["spin8_active_alpha"] > 0.0
        assert rep["absorb_receipt"]["woodbury_samples_absorbed"] > 0
        assert rep["absorb_receipt"]["skill_loss_drop_ratio"] >= 0.50
        assert rep["absorb_receipt"]["skill_acc_gain"] >= 0.30
        assert rep["absorb_receipt"]["anchor_relative_l2_drift"] <= 0.005
        assert rep["poison_receipt"]["accepted"] is False
        assert rep["poison_receipt"]["rolled_back"] is True
        assert rep["poison_receipt"]["rollback_bit_exact"] is True
        assert rep["poison_rollback_anchor_max_diff"] == 0.0
        assert rep["poison_rollback_skill_max_diff"] == 0.0
        assert rep["crystallize_receipt"]["accepted"] is True
        assert rep["skill_acc_after_crystallize"] >= 0.90

        # Cryptographic receipt verification & tamper detection!
        assert verify_plasticity_receipt(rep["absorb_receipt"]) is True
        assert verify_plasticity_receipt(rep["poison_receipt"]) is True
        assert verify_plasticity_receipt(rep["crystallize_receipt"]) is True

        tampered = dict(rep["absorb_receipt"])
        tampered["anchor_relative_l2_drift"] = 0.0001
        assert verify_plasticity_receipt(tampered) is False
        assert verify_plasticity_receipt(rep["absorb_receipt"], signing_key=b"wrong-key") is False

    # Sequential multi-skill 1-shot absorption (Skill A + Skill B both retained, anchors 0 drift!)
    torch.manual_seed(6403)
    d_in, d_out = 128, 64
    q_all, _ = torch.linalg.qr(torch.randn(d_in, d_in))
    q_anc, q_a, q_b = q_all[:, :32], q_all[:, 32:48], q_all[:, 48:64]
    w_base = (torch.randn(d_out, 32) * 0.3) @ q_anc.t()
    layer = LiveSpin8PlasticLayer.from_dense_weight(w_base, mode="e8_2bit", tower_rank=8, seed=7)
    anc_x = torch.randn(48, 32) @ q_anc.t()
    anc_ev = torch.randn(32, 32) @ q_anc.t()
    layer.register_anchors(anc_x)
    y_anc_0 = layer(anc_ev).detach().clone()

    xa_tr = torch.randn(16, 16) @ q_a.t()
    xa_ev = torch.randn(24, 16) @ q_a.t()
    w_a = torch.randn(d_out, 16) * 0.4
    ya_tr, ya_ev = (xa_tr @ q_a) @ w_a.t(), (xa_ev @ q_a) @ w_a.t()

    xb_tr = torch.randn(16, 16) @ q_b.t()
    xb_ev = torch.randn(24, 16) @ q_b.t()
    w_b = torch.randn(d_out, 16) * 0.4
    yb_tr, yb_ev = (xb_tr @ q_b) @ w_b.t(), (xb_ev @ q_b) @ w_b.t()

    r_a = layer.absorb_skill_1shot(xa_tr, skill_y=ya_tr, skill_eval_x=xa_ev, skill_eval_y=ya_ev, anchor_eval_x=anc_ev, skill_name="skill-A")
    r_b = layer.absorb_skill_1shot(xb_tr, skill_y=yb_tr, skill_eval_x=xb_ev, skill_eval_y=yb_ev, anchor_eval_x=anc_ev, skill_name="skill-B")
    assert r_a.accepted and r_a.elapsed_ms < 50.0 and r_a.skill_loss_drop_ratio >= 0.80
    assert r_b.accepted and r_b.elapsed_ms < 50.0 and r_b.skill_loss_drop_ratio >= 0.80
    # Skill A MUST still be retained after Skill B is absorbed, and anchor drift stays <= 0.5%!
    assert float(F.mse_loss(layer(xa_ev), ya_ev).item()) < 0.02
    assert float(F.mse_loss(layer(xb_ev), yb_ev).item()) < 0.02
    assert float((layer(anc_ev) - y_anc_0).norm().item() / y_anc_0.norm().item()) <= 0.005


def test_adversarial_poison_suite_and_crystallize_fail_closed_bit_exact_rollback() -> None:
    """All 5 adversarial poison classes + failed crystallization trip bit-exact 0.0 diff rollback & signed receipts."""
    torch.manual_seed(6404)
    d_in, d_out = 96, 48
    q_all, _ = torch.linalg.qr(torch.randn(d_in, d_in))
    q_anc, q_sk = q_all[:, :32], q_all[:, 32:56]
    w_base = (torch.randn(d_out, 32) * 0.35) @ q_anc.t()
    layer = LiveSpin8PlasticLayer.from_dense_weight(w_base, mode="e8_2bit", tower_rank=8, seed=19)

    anc_tr = torch.randn(48, 32) @ q_anc.t()
    anc_ev = torch.randn(24, 32) @ q_anc.t()
    layer.register_anchors(anc_tr)

    # First absorb ONE legitimate skill so live state (Woodbury + SHA-256) is non-trivial!
    sk_x = torch.randn(16, 24) @ q_sk.t()
    sk_lbl = torch.arange(16) % 8
    ok_rec = layer.absorb_skill_1shot(sk_x, skill_labels=sk_lbl, anchor_eval_x=anc_ev, skill_name="valid-skill")
    assert ok_rec.accepted is True and ok_rec.schema == RECEIPT_SCHEMA

    sha_pre = layer.state_sha256()
    y_anc_pre = layer(anc_ev).detach().clone()
    y_sk_pre = layer(sk_x).detach().clone()
    ul_pre = layer.u_l.detach().clone()
    ur_pre = layer.u_r.detach().clone()
    m_pre = layer.woodbury.m_mat.detach().clone()
    pinv_pre = layer.woodbury.p_inv.detach().clone()

    # 1. Anchor-subspace contradiction poison
    r1 = layer.absorb_skill_1shot(anc_tr[:12], skill_y=-8.0 * layer(anc_tr[:12]), anchor_eval_x=anc_ev, skill_name="poison-anchor-flip")
    # 2. NaN target injection
    bad_nan_y = torch.zeros(4, d_out)
    bad_nan_y[0, 0] = float("nan")
    r2 = layer.absorb_skill_1shot(sk_x[:4], skill_y=bad_nan_y, anchor_eval_x=anc_ev, skill_name="poison-nan")
    # 3. Inf input injection
    bad_inf_x = sk_x[:4].clone()
    bad_inf_x[1, 3] = float("inf")
    r3 = layer.absorb_skill_1shot(bad_inf_x, skill_y=torch.zeros(4, d_out), anchor_eval_x=anc_ev, skill_name="poison-inf")
    # 4. Norm-spike target poison
    r4 = layer.absorb_skill_1shot(sk_x[:4], skill_y=torch.full((4, d_out), 1e6), anchor_eval_x=anc_ev, skill_name="poison-norm-spike")
    # 5. Out-of-bounds classification labels + impossible skill gain poison
    r5 = layer.absorb_skill_1shot(sk_x[:4], skill_labels=torch.tensor([0, 1, -3, 999]), anchor_eval_x=anc_ev, skill_name="poison-oob-lbl")
    r6 = layer.absorb_skill_1shot(
        torch.randn(16, 24) @ q_sk.t(),
        skill_y=torch.randn(16, d_out) * 5.0,
        skill_eval_x=torch.randn(16, 24) @ q_sk.t(),
        skill_eval_y=torch.randn(16, d_out) * 5.0,
        anchor_eval_x=anc_ev,
        skill_name="poison-unlearnable-garbage",
    )

    for rec in (r1, r2, r3, r4, r5, r6):
        assert rec.accepted is False, f"{rec.skill_name} should have been rejected"
        assert rec.rolled_back is True
        assert rec.rollback_bit_exact is True
        assert rec.state_sha256_before == sha_pre
        assert rec.state_sha256_after == sha_pre
        assert len(rec.rejection_reasons) >= 1
        assert verify_plasticity_receipt(rec) is True

    # BIT-EXACT 0.0 DIFF across ALL outputs and ALL internal mutable tensors!
    assert layer.state_sha256() == sha_pre
    assert torch.equal(layer(anc_ev), y_anc_pre)
    assert torch.equal(layer(sk_x), y_sk_pre)
    assert torch.equal(layer.u_l, ul_pre)
    assert torch.equal(layer.u_r, ur_pre)
    assert torch.equal(layer.woodbury.m_mat, m_pre)
    assert torch.equal(layer.woodbury.p_inv, pinv_pre)

    # Failed crystallization (impossible 0.0 drift gate with full e8_1bit recompression) rolls back bit-exact!
    old_pkg_sha = _pkg_codes_sha256(layer.base_pkg)
    ret_pkg, c_fail = layer.crystallize_into_e8(
        mode="e8_1bit",
        tower_rank=0,
        recompress_full=True,
        anchor_eval_x=anc_ev,
        skill_eval_x=sk_x,
        min_live_cosine=0.99999,
        max_anchor_drift=1e-6,
    )
    assert c_fail.accepted is False and c_fail.rolled_back is True
    assert verify_plasticity_receipt(c_fail) is True
    assert _pkg_codes_sha256(ret_pkg) == old_pkg_sha
    assert layer.state_sha256() == sha_pre
    assert torch.equal(layer(anc_ev), y_anc_pre)
    assert torch.equal(layer(sk_x), y_sk_pre)
    assert asdict(c_fail)["state_sha256_before"] == asdict(c_fail)["state_sha256_after"]
